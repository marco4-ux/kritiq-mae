from flask import Flask, request, jsonify
import os
import tempfile
import subprocess
import json
import time
import requests as http_requests
import logging
import gc
import hashlib

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s:%(name)s:%(message)s")
logger = logging.getLogger(__name__)

app = Flask(__name__)

REPLICATE_API_TOKEN = os.environ.get("REPLICATE_API_TOKEN", "")
REPLICATE_MODEL = "cjwbw/demucs"
REPLICATE_VERSION = "25a173108cff36ef9f80f854c162d01df9e6528be175794b81158fa03836d953"

SUPABASE_URL = os.environ.get("SUPABASE_URL", "")
SUPABASE_SERVICE_KEY = os.environ.get("SUPABASE_SERVICE_KEY", "")
SUPABASE_JWT_SECRET = os.environ.get("SUPABASE_JWT_SECRET", "")
OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY", "")

import jwt as pyjwt

# ─── Phase 4.5: Song Critique Mode mapping ───────────────────────────
SONG_CRITIQUE_MODE_MAP = {
    "Cover Band Mode":     {"reference_weighting": "Strict",   "scoring_mode": "strict"},
    "New Cover Mode":      {"reference_weighting": "Creative", "scoring_mode": "creative"},
    "Original Track Mode": {"reference_weighting": "None",     "scoring_mode": "creative"},
}

LEGACY_STYLE_TO_CRITIQUE_MODE = {
    "Original Style": "Cover Band Mode",
    "Interpretation": "New Cover Mode",
    "Original Song":  "Original Track Mode",
}

DEFAULT_CRITIQUE_MODE = "Cover Band Mode"


def resolve_song_critique_mode(form) -> str:
    """
    Read the song critique mode from the request form, with backward-compat
    fallback to the legacy `style` field.
    """
    new_value = form.get("song_critique_mode", "").strip()
    if new_value in SONG_CRITIQUE_MODE_MAP:
        return new_value

    legacy_style = form.get("style", "").strip()
    if legacy_style in SONG_CRITIQUE_MODE_MAP:
        return legacy_style
    if legacy_style in LEGACY_STYLE_TO_CRITIQUE_MODE:
        mapped = LEGACY_STYLE_TO_CRITIQUE_MODE[legacy_style]
        logger.info(f"Mapped legacy style '{legacy_style}' to critique mode '{mapped}'")
        return mapped

    logger.info(f"No valid song_critique_mode or style found, defaulting to {DEFAULT_CRITIQUE_MODE}")
    return DEFAULT_CRITIQUE_MODE


def parse_audio_only_flag(form) -> bool:
    """Return True if the submission is an audio-only upload (no video)."""
    val = form.get("audio_only", "false").strip().lower()
    return val in ("true", "1", "yes", "on")


@app.after_request
def after_request(response):
    response.headers.add('Access-Control-Allow-Origin', '*')
    response.headers.add('Access-Control-Allow-Headers', 'Content-Type,Authorization')
    response.headers.add('Access-Control-Allow-Methods', 'GET,POST,OPTIONS')
    return response

# ─── Health ───────────────────────────────────────────────────────────

@app.route("/health", methods=["GET"])
def health():
    return jsonify({
        "status": "ok",
        "message": "MAE server running",
        "replicate_configured": bool(REPLICATE_API_TOKEN),
    })

@app.route("/warmup", methods=["GET", "POST"])
def warmup():
    """
    Pre-warm the Replicate Demucs GPU.
    """
    if not REPLICATE_API_TOKEN:
        return jsonify({"status": "error", "message": "REPLICATE_API_TOKEN not set"}), 500
    
    try:
        import base64
        import struct
        import io
        
        sample_rate = 8000
        num_samples = sample_rate
        wav_buf = io.BytesIO()
        data_size = num_samples * 2
        wav_buf.write(b'RIFF')
        wav_buf.write(struct.pack('<I', 36 + data_size))
        wav_buf.write(b'WAVE')
        wav_buf.write(b'fmt ')
        wav_buf.write(struct.pack('<IHHIIHH', 16, 1, 1, sample_rate, sample_rate * 2, 2, 16))
        wav_buf.write(b'data')
        wav_buf.write(struct.pack('<I', data_size))
        wav_buf.write(b'\x00' * data_size)
        
        audio_data = base64.b64encode(wav_buf.getvalue()).decode("utf-8")
        audio_url = f"data:audio/wav;base64,{audio_data}"
        
        headers = {
            "Authorization": f"Bearer {REPLICATE_API_TOKEN}",
            "Content-Type": "application/json",
        }
        payload = {
            "version": REPLICATE_VERSION,
            "input": {
                "audio": audio_url,
                "model_name": "htdemucs",
            }
        }
        
        resp = http_requests.post(
            "https://api.replicate.com/v1/predictions",
            headers=headers,
            json=payload,
            timeout=15,
        )
        resp.raise_for_status()
        prediction = resp.json()
        
        return jsonify({
            "status": "ok",
            "message": "Warmup request sent - GPU will be ready in ~30-60s",
            "prediction_id": prediction.get("id"),
            "prediction_status": prediction.get("status"),
        })
    
    except Exception as e:
        logger.exception("Warmup failed")
        return jsonify({"status": "error", "message": str(e)}), 500

# ─── Helper: Extract audio from video via FFmpeg ─────────────────────

def extract_audio(input_path, sr=44100, mono=True, max_duration=None):
    """Extract audio from video/audio file, return path to WAV.
    Works on both video and audio inputs — FFmpeg transcodes either to WAV.
    """
    wav_path = input_path + ".wav"
    cmd = ["ffmpeg", "-i", input_path, "-ar", str(sr)]
    if mono:
        cmd += ["-ac", "1"]
    if max_duration:
        cmd += ["-t", str(max_duration)]
    cmd += ["-y", wav_path]
    
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    if result.returncode != 0:
        raise RuntimeError(f"FFmpeg failed: {result.stderr[:500]}")
    return wav_path

# ─── Helper: Upload file to tmpfiles.org for Replicate input ────────

def upload_for_replicate(file_path):
    """Upload a file and return a public URL for Replicate to consume."""
    import base64
    
    file_size = os.path.getsize(file_path)
    
    if file_size < 20 * 1024 * 1024:
        with open(file_path, "rb") as f:
            data = base64.b64encode(f.read()).decode("utf-8")
        return f"data:audio/wav;base64,{data}"
    
    raise RuntimeError(f"File too large for data URI ({file_size} bytes). Need external hosting.")

# ─── Helper: Deezer reference lookup + analysis ──────────────────────

def fetch_deezer_reference(song_title: str, song_artist: str, deezer_id: str = None) -> dict:
    """
    Build the reference from the exact Deezer track the user picked
    (deezer_id). Falls back to a title+artist search only when no id was sent.
    Downloads the 30s preview and runs Librosa on it.
    """
    query = f"{song_title} {song_artist}".strip()
    if not query and not deezer_id:
        return None

    try:
        track = None
        if deezer_id:
            logger.info(f"Deezer reference lookup: track {deezer_id}")
            tr_resp = http_requests.get(
                f"https://api.deezer.com/track/{deezer_id}", timeout=15,
            )
            tr_resp.raise_for_status()
            tr_data = tr_resp.json()
            if tr_data.get("id") and not tr_data.get("error"):
                track = tr_data
            else:
                logger.info(f"Deezer track {deezer_id} not found, falling back to search")

        if track is None:
            if not query:
                return None
            logger.info(f"Deezer reference lookup: {query}")
            search_resp = http_requests.get(
                "https://api.deezer.com/search",
                params={"q": query},
                timeout=15,
            )
            search_resp.raise_for_status()
            search_data = search_resp.json()

            if not search_data.get("data"):
                logger.info(f"No Deezer results for: {query}")
                return None

            track = search_data["data"][0]
            logger.info(f"No Deezer results for: {query}")
            return None
        
        track = search_data["data"][0]
        preview_url = track.get("preview")
        if not preview_url:
            logger.info(f"Deezer track found but no preview URL")
            return None
        
        track_info = {
            "title": track.get("title"),
            "artist": track.get("artist", {}).get("name"),
            "album": track.get("album", {}).get("title"),
            "deezer_id": track.get("id"),
            "duration": track.get("duration"),
            "preview_url": preview_url,
        }
        
        dl_resp = http_requests.get(preview_url, timeout=30)
        dl_resp.raise_for_status()
        
        preview_path = tempfile.mktemp(suffix=".mp3")
        with open(preview_path, "wb") as f:
            f.write(dl_resp.content)
        
        wav_path = preview_path + ".wav"
        subprocess.run(
            ["ffmpeg", "-i", preview_path, "-ar", "22050", "-ac", "1", "-y", wav_path],
            capture_output=True, text=True, timeout=30,
        )
        
        ref_analysis = analyze_stem(wav_path, lightweight=True)
        
        if os.path.exists(preview_path):
            os.unlink(preview_path)
        if os.path.exists(wav_path):
            os.unlink(wav_path)
        
        logger.info(f"Deezer reference ready: {track_info['title']} by {track_info['artist']} - key: {ref_analysis.get('detected_key')}")
        
        return {
            "track": track_info,
            "analysis": ref_analysis,
        }
    
    except Exception as e:
        logger.warning(f"Deezer reference lookup failed: {e}")
        return None

# ─── Helper: Supabase operations ─────────────────────────────────────

def _supabase_headers():
    return {
        "apikey": SUPABASE_SERVICE_KEY,
        "Authorization": f"Bearer {SUPABASE_SERVICE_KEY}",
        "Content-Type": "application/json",
        "Prefer": "return=representation",
    }

def get_cached_reference(song_title: str, song_artist: str, deezer_id: str = None) -> dict:

    """Look up cached song reference from Supabase."""
    if not SUPABASE_URL or not SUPABASE_SERVICE_KEY:
        return None
    
    try:
        # Exact track when the user picked one (per-track table);
        # otherwise the legacy title+artist row in songs.
        resp = http_requests.get(
            f"{SUPABASE_URL}/rest/v1/{'song_references' if deezer_id else 'songs'}",
            headers=_supabase_headers(),
            params={
                **({"deezer_id": f"eq.{deezer_id}"} if deezer_id
                   else {"title": f"eq.{song_title}", "artist": f"eq.{song_artist}"}),
                "select": "reference_analysis,deezer_id",
                "limit": "1",
            },
            timeout=10,
        )
        resp.raise_for_status()
        rows = resp.json()
        
        if rows and rows[0].get("reference_analysis"):
            logger.info(f"Cache HIT: {song_title} by {song_artist}")
            return rows[0]["reference_analysis"]
        
        logger.info(f"Cache MISS: {song_title} by {song_artist}")
        return None
    except Exception as e:
        logger.warning(f"Supabase cache lookup failed: {e}")
        return None

def cache_song_reference(track_info: dict, reference_analysis: dict) -> None:
    """Save song reference to Supabase for future lookups."""
    if not SUPABASE_URL or not SUPABASE_SERVICE_KEY:
        return
    
    try:
        from datetime import datetime, timezone
        
        payload = {
            "title": track_info.get("title", ""),
            "artist": track_info.get("artist", ""),
            "deezer_id": track_info.get("deezer_id"),
            "deezer_preview_url": track_info.get("preview_url"),
            "album": track_info.get("album"),
            "duration_seconds": track_info.get("duration"),
            "reference_analysis": reference_analysis,
            "reference_source": "deezer",
            "reference_analyzed_at": datetime.now(timezone.utc).isoformat(),
        }

        # Per-track cache: one row per exact Deezer version, kept apart from
        # songs (one row per song = leaderboard identity).
        if track_info.get("deezer_id"):
            r2 = http_requests.post(
                f"{SUPABASE_URL}/rest/v1/song_references",
                headers={**_supabase_headers(), "Prefer": "resolution=merge-duplicates,return=minimal"},
                params={"on_conflict": "deezer_id"},
                json={
                    "deezer_id": track_info["deezer_id"],
                    "title": track_info.get("title", ""),
                    "artist": track_info.get("artist", ""),
                    "album": track_info.get("album"),
                    "reference_analysis": reference_analysis,
                },
                timeout=10,
            )
            if r2.status_code >= 400:
                logger.warning(f"Per-track cache save HTTP {r2.status_code}: {r2.text[:300]}")
        
        resp = http_requests.post(
            f"{SUPABASE_URL}/rest/v1/songs",
            headers={**_supabase_headers(), "Prefer": "resolution=merge-duplicates,return=representation"},
            json=payload,
            timeout=10,
        )
        
        if resp.status_code >= 400:
            logger.warning(f"Supabase cache save HTTP {resp.status_code}: {resp.text[:500]}")
        else:
            logger.info(f"Cached reference: {track_info.get('title')} by {track_info.get('artist')}")
    except Exception as e:
        logger.warning(f"Supabase cache save failed: {e}")

def upsert_song(song_title: str, song_artist: str) -> str:
    """Ensure a song exists in the `songs` table and return its UUID."""
    if not SUPABASE_URL or not SUPABASE_SERVICE_KEY or not song_title:
        return None
    
    try:
        resp = http_requests.get(
            f"{SUPABASE_URL}/rest/v1/songs",
            headers=_supabase_headers(),
            params={
                # Case- and whitespace-insensitive match. "Same boat",
                # "same boat" and "Same Boat " are one song, and each songs
                # row is its own set of 6 leaderboards -- fragmenting titles
                # fragments the boards. % and _ are escaped so titles
                # containing them are not treated as wildcards.
                "title": "ilike." + song_title.strip().replace("%", r"\%").replace("_", r"\_"),
                "artist": "ilike." + song_artist.strip().replace("%", r"\%").replace("_", r"\_"),
                "select": "id",
                "limit": "1",
            },
            timeout=10,
        )
        resp.raise_for_status()
        rows = resp.json()
        if rows:
            return rows[0].get("id")
        
        payload = {
            "title": song_title.strip(),
            "artist": song_artist.strip(),
        }
        resp = http_requests.post(
            f"{SUPABASE_URL}/rest/v1/songs",
            headers={**_supabase_headers(), "Prefer": "resolution=merge-duplicates,return=representation"},
            json=payload,
            timeout=10,
        )
        resp.raise_for_status()
        rows = resp.json()
        if rows:
            return rows[0].get("id")
        return None
    except Exception as e:
        logger.warning(f"Supabase song upsert failed: {e}")
        return None


# ─── Phase 5: Gate 1 helpers (hashing + duplicate detection) ─────────

def compute_file_hash(file_path: str) -> str:
    """SHA-256 of the uploaded file, streamed (files can be ~100MB)."""
    h = hashlib.sha256()
    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


# ─── Phase 8: same-performance detection (Chromaprint) ──────────────
# A re-export/trim of the same recording has a different SHA-256 but the
# same audio fingerprint. Raw fingerprints are ~8 ints/second.
SAME_PERFORMANCE_SIM = 0.75  # tune from logged similarities on real takes


# ─── Lyrics transcription: self-hosted Whisper (faster-whisper) ─────
# Replaces OpenAI's hosted Whisper: no API key to steal, no per-call bill.
# The model is baked into the image at build time (see Dockerfile).
import threading
WHISPER_MODEL_NAME = os.environ.get("WHISPER_MODEL", "small")
LOCAL_WHISPER_ENABLED = os.environ.get("LOCAL_WHISPER", "1") != "0"
_whisper_model = None
_whisper_lock = threading.Lock()


def transcribe_vocals(wav_path: str):
    """Transcribe sung vocals locally. Returns text, or None on any failure.
    One transcription at a time (lock) so concurrent uploads don't
    oversubscribe the CPU or load the model twice."""
    global _whisper_model
    try:
        with _whisper_lock:
            if _whisper_model is None:
                from faster_whisper import WhisperModel
                _whisper_model = WhisperModel(WHISPER_MODEL_NAME, device="cpu", compute_type="int8")
            segments, _info = _whisper_model.transcribe(
                wav_path, beam_size=1, vad_filter=False, condition_on_previous_text=False,
            )
            # Keep each sung line's start time so vocal feedback can only be
            # anchored where singing was actually detected.
            parts = []
            for s in segments:
                t = s.text.strip()
                if t:
                    parts.append(f"[{int(s.start // 60)}:{int(s.start % 60):02d}] {t}")
            text = " ".join(parts).strip()
        # A handful of words from a full vocal take is junk, not lyrics:
        # treat it as no transcript rather than letting it be critiqued.
        if sum(len(p.split()) - 1 for p in parts) < 4:
            return None
        return text or None
    except Exception as e:
        logger.warning(f"Local Whisper failed (continuing without lyrics): {e}")
        return None


def compute_audio_fingerprint(path: str, max_seconds: int = 120):
    """Raw Chromaprint fingerprint (list of ints), or None on any failure."""
    try:
        out = subprocess.run(["fpcalc", "-raw", "-length", str(max_seconds), path],
                             capture_output=True, text=True, timeout=60)
        for line in out.stdout.splitlines():
            if line.startswith("FINGERPRINT="):
                return [int(x) for x in line.split("=", 1)[1].split(",") if x]
        logger.warning(f"fpcalc returned no fingerprint: {out.stderr[:200]}")
    except Exception as e:
        logger.warning(f"Fingerprint failed (continuing without): {e}")
    return None


def fingerprint_similarity(a: list, b: list, max_offset: int = 80) -> float:
    """Best fraction of matching bits across offsets (handles trims ~10s).
    1.0 = same audio, ~0.5 = unrelated."""
    best = 0.0
    for off in range(-max_offset, max_offset + 1):
        pa, pb = (a[off:], b) if off >= 0 else (a, b[-off:])
        n = min(len(pa), len(pb))
        if n < 50:
            continue
        diff = sum(((x ^ y) & 0xFFFFFFFF).bit_count() for x, y in zip(pa[:n], pb[:n]))
        best = max(best, 1 - diff / (32 * n))
    return best


def check_duplicate_submission(file_hash: str, skill_level: str, user_id: str) -> bool:
    """
    Gate 1 (anti-clone): a submission is a duplicate only if BOTH the file
    hash AND the declared skill level match an existing submission.
    Same hash at a DIFFERENT skill level is allowed by spec.

    Phase 5 behavior: duplicates still receive full feedback — they are only
    marked leaderboard-ineligible (leaderboards ship in 5.5).
    """
    if not SUPABASE_URL or not SUPABASE_SERVICE_KEY or not file_hash:
        return False
    try:
        resp = http_requests.get(
            f"{SUPABASE_URL}/rest/v1/submissions",
            headers=_supabase_headers(),
            params={
                "file_hash": f"eq.{file_hash}",
                "skill_level": f"eq.{skill_level}",
                "select": "id",
                "limit": "1",
            },
            timeout=10,
        )
        resp.raise_for_status()
        return len(resp.json()) > 0
    except Exception as e:
        logger.warning(f"Gate 1 duplicate check failed (allowing submission): {e}")
        return False  # fail open — never block feedback on an infra error


def ensure_display_name(user_id: str, user_email: str) -> None:
    """
    Phase 5.5: leaderboards show usernames, and the signup screen promises
    an editable one. The signup trigger creates the profile row but leaves
    display_name NULL, so fill it from the email prefix on first submission
    -- matching the convention already used in the public archive.

    Deliberately NOT done in the auth trigger: modifying the signup path
    risks breaking account creation. Nobody reaches a leaderboard without
    submitting, so this runs early enough.

    Only ever fills a NULL. A user who has set their own name is never
    overwritten. Fails silently -- a missing name must not fail a submission.
    """
    if not SUPABASE_URL or not SUPABASE_SERVICE_KEY or not user_id or not user_email:
        return
    try:
        resp = http_requests.get(
            f"{SUPABASE_URL}/rest/v1/profiles",
            headers=_supabase_headers(),
            params={"id": f"eq.{user_id}", "select": "display_name", "limit": "1"},
            timeout=10,
        )
        resp.raise_for_status()
        rows = resp.json()
        if rows and rows[0].get("display_name"):
            return  # already set (default or user-chosen) -- leave it alone

        candidate = (user_email.split("@")[0] or "").strip()
        if not candidate:
            return

        # display_name is uniquely indexed (case-insensitive). On collision,
        # suffix with a short slice of the user id rather than failing.
        patch = http_requests.patch(
            f"{SUPABASE_URL}/rest/v1/profiles",
            headers=_supabase_headers(),
            params={"id": f"eq.{user_id}"},
            json={"display_name": candidate},
            timeout=10,
        )
        if patch.status_code >= 400:
            fallback = f"{candidate}_{str(user_id)[:4]}"
            logger.info(f"display_name '{candidate}' unavailable, trying '{fallback}'")
            http_requests.patch(
                f"{SUPABASE_URL}/rest/v1/profiles",
                headers=_supabase_headers(),
                params={"id": f"eq.{user_id}"},
                json={"display_name": fallback},
                timeout=10,
            )
    except Exception as e:
        logger.warning(f"ensure_display_name failed (non-fatal): {e}")


def get_prior_submissions(user_id: str, song_id: str, limit: int = 3, exclude_hash: str = None) -> list:
    """
    Phase 5.5 (feedback callbacks): this user's previous submissions of the
    SAME song, most recent first, so feedback can reference real movement
    instead of starting from scratch every time.

    Returns [] for anonymous users, unknown songs, or any infra error --
    callbacks are an enhancement, never a reason to fail a submission.
    """
    if not SUPABASE_URL or not SUPABASE_SERVICE_KEY or not user_id or not song_id:
        return []
    try:
        params = {
            "user_id": f"eq.{user_id}",
            "song_id": f"eq.{song_id}",
            "select": "scores,skill_level,style,created_at,audio_fp",
            "order": "created_at.desc",
            "limit": str(limit),
        }
        if exclude_hash:
            # A re-upload of the same file is not a new take: never compare a
            # recording with itself. Older rows have no hash; keep those.
            params["or"] = f"(file_hash.is.null,file_hash.neq.{exclude_hash})"
        resp = http_requests.get(
            f"{SUPABASE_URL}/rest/v1/submissions",
            headers=_supabase_headers(),
            params=params,
            timeout=10,
        )
        resp.raise_for_status()
        return resp.json() or []
    except Exception as e:
        logger.warning(f"Prior-submission lookup failed (continuing without callbacks): {e}")
        return []


def log_rejection(account_id, reason, song_title, song_artist, file_hash,
                  skill_level, submission_id=None) -> None:
    """Write a permanent Gate 1 rejection record. Never raises."""
    if not SUPABASE_URL or not SUPABASE_SERVICE_KEY:
        return
    try:
        payload = {
            "account_id": account_id,
            "reason": reason,
            "song_title": song_title,
            "song_artist": song_artist,
            "file_hash": file_hash,
            "skill_level": skill_level,
            "submission_id": submission_id,
        }
        resp = http_requests.post(
            f"{SUPABASE_URL}/rest/v1/rejection_logs",
            headers=_supabase_headers(),
            json=payload,
            timeout=10,
        )
        if resp.status_code >= 400:
            logger.warning(f"Rejection log write HTTP {resp.status_code}: {resp.text[:300]}")
        else:
            logger.info(f"Gate 1 rejection logged: {reason} for hash {file_hash[:12]}...")
    except Exception as e:
        logger.warning(f"Rejection log write failed: {e}")


def save_submission(data: dict) -> str:
    """Save a submission record to Supabase. Returns an ID or None.
    
    Always writes to `performances` (public ledger).
    If data contains a user_id, also writes to `submissions` (user's tracked library).
    Returns the submissions.id when authenticated, else the performances.id.
    """
    if not SUPABASE_URL or not SUPABASE_SERVICE_KEY:
        return None
    
    user_id = data.pop("user_id", None)
    submitter_name = data.pop("submitter_name", "Anonymous")
    song_title = data.pop("song_title", "")
    song_artist = data.pop("song_artist", "")
    
    # Write to performances (always, anonymous-compatible)
    performance_id = None
    try:
        # Bundle scores + visual_analysis into feedback for the public archive
        # so the modal can render the full breakdown without a join.
        bundled_feedback = dict(data.get("feedback") or {})
        if data.get("scores"):
            bundled_feedback["scores"] = data.get("scores")
        if data.get("visual_analysis"):
            bundled_feedback["visual_analysis"] = data.get("visual_analysis")
        if data.get("performance_analysis"):
            bundled_feedback["analysis"] = data.get("performance_analysis")

        performance_payload = {
            "song_title": song_title,
            "artist_name": song_artist,
            "feedback": bundled_feedback,
            "overall_score": data.get("scores", {}).get("overall") if data.get("scores") else None,
            "processed": True,
            "submitter_name": submitter_name,
            "file_hash": data.get("file_hash"),  # Phase 5
        }
        resp = http_requests.post(
            f"{SUPABASE_URL}/rest/v1/performances",
            headers=_supabase_headers(),
            json=performance_payload,
            timeout=10,
        )
        resp.raise_for_status()
        rows = resp.json()
        if rows:
            performance_id = rows[0].get("id")
    except Exception as e:
        logger.warning(f"Supabase performances save failed: {e}")
    
    # Write to submissions only if authenticated
    if user_id:
        song_id = upsert_song(song_title, song_artist)
        if not song_id:
            logger.warning("Could not resolve song_id for authenticated submission, skipping submissions write")
            return performance_id
        
        try:
            # NOTE: column names retained for back-compat with existing 193 rows.
            #   - DB column `style` holds the song_critique_mode value.
            #   - DB column `intentional_choices` holds the creative_choices value.
            #   - DB column `harshness` is hardcoded to "Unified" post-Phase 4.5.
            #   - DB column `influence` is no longer populated (UI removed).
            submission_payload = {
                "user_id": user_id,
                "song_id": song_id,
                "skill_level": data.get("skill_level"),
                "harshness": data.get("harshness", "Unified"),
                "style": data.get("song_critique_mode") or data.get("style"),
                "genre": data.get("genre"),
                "environment": data.get("environment"),
                "intentional_choices": data.get("creative_choices") or data.get("intentional_choices"),
                "influence": None,
                "reference_weighting": data.get("reference_weighting"),
                "stems": data.get("stems"),
                "performance_analysis": data.get("performance_analysis"),
                "visual_analysis": data.get("visual_analysis"),
                "scores": data.get("scores"),
                "feedback": data.get("feedback"),
                "pipeline_timing": data.get("pipeline_timing"),
                "status": data.get("status", "completed"),
                "completed_at": data.get("completed_at"),
                # Phase 5 columns
                "file_hash": data.get("file_hash"),
                "leaderboard_eligible": data.get("leaderboard_eligible", True),
                "visual_kind": data.get("visual_kind"),
                # Phase 5.5: leaderboards display instrument per Andy's spec.
                # Historical rows are NULL -- the board UI must tolerate that.
                "instrument": data.get("instrument"),
                "audio_fp": data.get("audio_fp"),
            }
            resp = http_requests.post(
                f"{SUPABASE_URL}/rest/v1/submissions",
                headers=_supabase_headers(),
                json=submission_payload,
                timeout=10,
            )
            resp.raise_for_status()
            rows = resp.json()
            if rows:
                return rows[0].get("id")
        except Exception as e:
            logger.warning(f"Supabase submissions save failed: {e}")
    
    return performance_id

from jwt import PyJWKClient

_jwks_client = None

def _get_jwks_client():
    global _jwks_client
    if _jwks_client is None and SUPABASE_URL:
        _jwks_client = PyJWKClient(f"{SUPABASE_URL}/auth/v1/.well-known/jwks.json", cache_keys=True)
    return _jwks_client


def verify_supabase_jwt(auth_header: str) -> tuple:
    """Returns (user_id, email, error). email may be None if not in token."""
    if not auth_header:
        return (None, None, None)

    parts = auth_header.split()
    if len(parts) != 2 or parts[0].lower() != "bearer":
        return (None, None, "Invalid Authorization header format")

    token = parts[1]

    try:
        alg = pyjwt.get_unverified_header(token).get("alg", "").upper()

        if alg == "HS256":
            if not SUPABASE_JWT_SECRET:
                return (None, None, "SUPABASE_JWT_SECRET not configured")
            payload = pyjwt.decode(token, SUPABASE_JWT_SECRET, algorithms=["HS256"], options={"verify_aud": False})
        elif alg in ("RS256", "ES256"):
            jwks_client = _get_jwks_client()
            if not jwks_client:
                return (None, None, "JWKS client could not be initialized")
            signing_key = jwks_client.get_signing_key_from_jwt(token).key
            payload = pyjwt.decode(token, signing_key, algorithms=[alg], options={"verify_aud": False})
        else:
            return (None, None, f"Unsupported signing algorithm: {alg}")

        user_id = payload.get("sub")
        if not user_id:
            return (None, None, "JWT missing sub claim")
        email = payload.get("email")
        return (user_id, email, None)

    except pyjwt.ExpiredSignatureError:
        return (None, None, "Token expired")
    except pyjwt.InvalidTokenError as e:
        return (None, None, f"Invalid token: {str(e)}")

# ─── Helper: Call Replicate Demucs API ───────────────────────────────

def separate_stems_replicate(audio_url):
    """Send audio to Replicate Demucs, return dict of stem URLs."""
    if not REPLICATE_API_TOKEN:
        raise RuntimeError("REPLICATE_API_TOKEN not set")
    
    headers = {
        "Authorization": f"Bearer {REPLICATE_API_TOKEN}",
        "Content-Type": "application/json",
        "Prefer": "wait",
    }
    
    payload = {
        "version": REPLICATE_VERSION,
        "input": {
            "audio": audio_url,
            "model_name": "htdemucs",
        }
    }
    
    logger.info("Sending to Replicate Demucs (sync mode)...")
    resp = http_requests.post(
        "https://api.replicate.com/v1/predictions",
        headers=headers,
        json=payload,
        timeout=120,
    )
    resp.raise_for_status()
    result = resp.json()
    
    if result.get("status") not in ("succeeded", "failed", "canceled"):
        result = _poll_prediction(result["id"])
    
    if result.get("status") == "failed":
        raise RuntimeError(f"Replicate Demucs failed: {result.get('error')}")
    
    output = result.get("output")
    predict_time = result.get("metrics", {}).get("predict_time", 0)
    logger.info(f"Demucs completed in {predict_time:.1f}s")
    
    return output, predict_time

def _poll_prediction(prediction_id, max_wait=300, interval=5):
    """Poll a Replicate prediction until terminal state."""
    headers = {"Authorization": f"Bearer {REPLICATE_API_TOKEN}"}
    url = f"https://api.replicate.com/v1/predictions/{prediction_id}"
    
    start = time.time()
    while time.time() - start < max_wait:
        resp = http_requests.get(url, headers=headers, timeout=30)
        resp.raise_for_status()
        result = resp.json()
        status = result.get("status")
        if status in ("succeeded", "failed", "canceled"):
            return result
        logger.info(f"Polling Demucs... status={status}")
        time.sleep(interval)
    
    raise RuntimeError(f"Replicate prediction timed out after {max_wait}s")

# ─── Helper: Download a stem from Replicate URL ─────────────────────

def download_stem(url, output_path):
    """Download a stem audio file from Replicate output URL."""
    headers = {"Authorization": f"Bearer {REPLICATE_API_TOKEN}"}
    resp = http_requests.get(url, headers=headers, timeout=60, stream=True)
    resp.raise_for_status()
    with open(output_path, "wb") as f:
        for chunk in resp.iter_content(chunk_size=8192):
            f.write(chunk)
    return output_path

# ─── Helper: PYIN pitch analysis ─────────────────────────────────────

def _pyin_analysis(y, sr):
    """
    Run PYIN on the audio signal to extract f0 contour, pitch stability,
    drift, off-pitch segments, vibrato, and voiced ratio.
    """
    import librosa
    import numpy as np
    
    try:
        f0, voiced_flag, voiced_prob = librosa.pyin(
            y,
            fmin=librosa.note_to_hz('C2'),
            fmax=librosa.note_to_hz('C7'),
            sr=sr,
            frame_length=2048,
            hop_length=512,
        )
    except Exception as e:
        logger.warning(f"PYIN failed: {e}")
        return _empty_pitch_analysis()
    
    hop_length = 512
    frames_per_second = sr / hop_length
    
    CONF_THRESHOLD = 0.7
    
    reliable_mask = np.array([
        bool(vf) and vp >= CONF_THRESHOLD and f is not None and not np.isnan(f)
        for vf, vp, f in zip(voiced_flag, voiced_prob, f0)
    ])
    voiced_ratio = float(np.mean(reliable_mask)) if len(reliable_mask) > 0 else 0.0
    
    if voiced_ratio < 0.05:
        return _empty_pitch_analysis(voiced_ratio=voiced_ratio)
    
    contour = []
    step = max(1, int(frames_per_second / 10))
    for i in range(0, len(f0), step):
        hz = f0[i]
        conf = float(voiced_prob[i])
        voiced = bool(voiced_flag[i])
        time_s = i / frames_per_second
        if hz is not None and not np.isnan(hz) and voiced and conf >= CONF_THRESHOLD:
            contour.append({
                "time": round(float(time_s), 2),
                "hz": round(float(hz), 1),
                "confidence": round(conf, 3),
                "voiced": True,
            })
    
    reliable_f0 = np.array([f for f, m in zip(f0, reliable_mask) if m])
    reliable_times = np.array([
        i / frames_per_second for i, m in enumerate(reliable_mask) if m
    ])
    
    stability_score = 0.5
    if len(reliable_f0) > 10:
        cents = 1200 * np.log2(reliable_f0 / 440.0)
        diffs = np.abs(np.diff(cents))
        note_transitions = diffs > 200
        jitter_diffs = diffs[~note_transitions]
        if len(jitter_diffs) > 0:
            mean_jitter = float(np.mean(jitter_diffs))
            stability_score = max(0.0, min(1.0, 1.0 - mean_jitter / 50.0))
    
    drift_cents = 0.0
    if len(reliable_f0) > 0:
        cents = 1200 * np.log2(reliable_f0 / 440.0)
        nearest_semi = np.round(cents / 100.0) * 100.0
        deviations = cents - nearest_semi
        drift_cents = round(float(np.mean(deviations)), 1)
    
    off_pitch_segments = _detect_off_pitch_segments(
        f0, voiced_flag, voiced_prob,
        frames_per_second=frames_per_second,
        deviation_threshold_cents=25,
        min_duration_s=0.2,
        conf_threshold=CONF_THRESHOLD,
    )
    
    vibrato = _detect_vibrato(
        f0, voiced_flag, voiced_prob,
        frames_per_second=frames_per_second,
        conf_threshold=CONF_THRESHOLD,
    )
    
    return {
        "f0_contour": contour,
        "voiced_ratio": round(voiced_ratio, 3),
        "stability_score": round(stability_score, 3),
        "drift_cents": drift_cents,
        "off_pitch_segments": off_pitch_segments,
        "vibrato": vibrato,
    }


def _empty_pitch_analysis(voiced_ratio=0.0):
    """Return an empty pitch_analysis dict when PYIN can't get a clean signal."""
    return {
        "f0_contour": [],
        "voiced_ratio": round(float(voiced_ratio), 3),
        "stability_score": None,
        "drift_cents": None,
        "off_pitch_segments": [],
        "vibrato": {
            "detected": False,
            "rate_hz": None,
            "extent_cents": None,
            "segments": [],
        },
    }


def _detect_off_pitch_segments(f0, voiced_flag, voiced_prob, frames_per_second,
                                deviation_threshold_cents=25, min_duration_s=0.2,
                                conf_threshold=0.7):
    """Find continuous segments where the performer sustained a note off-pitch."""
    import numpy as np
    
    min_frames = int(min_duration_s * frames_per_second)
    segments = []
    current_start = None
    current_devs = []
    current_confs = []
    
    for i, (hz, vf, vp) in enumerate(zip(f0, voiced_flag, voiced_prob)):
        if hz is None or np.isnan(hz) or not vf or vp < conf_threshold:
            if current_start is not None and len(current_devs) >= min_frames:
                _flush_segment(segments, current_start, current_devs, current_confs, frames_per_second)
            current_start = None
            current_devs = []
            current_confs = []
            continue
        
        cents = 1200 * np.log2(hz / 440.0)
        nearest_semi = round(cents / 100.0) * 100.0
        deviation = cents - nearest_semi
        
        if abs(deviation) >= deviation_threshold_cents:
            if current_start is None:
                current_start = i
            current_devs.append(deviation)
            current_confs.append(float(vp))
        else:
            if current_start is not None and len(current_devs) >= min_frames:
                _flush_segment(segments, current_start, current_devs, current_confs, frames_per_second)
            current_start = None
            current_devs = []
            current_confs = []
    
    if current_start is not None and len(current_devs) >= min_frames:
        _flush_segment(segments, current_start, current_devs, current_confs, frames_per_second)
    
    return segments[:15]


def _flush_segment(segments, start_frame, devs, confs, frames_per_second):
    """Append a segment entry from the accumulated deviation data."""
    import numpy as np
    start_time = start_frame / frames_per_second
    duration = len(devs) / frames_per_second
    mean_dev = float(np.mean(devs))
    mean_conf = float(np.mean(confs))
    segments.append({
        "time": round(start_time, 2),
        "duration": round(duration, 2),
        "deviation_cents": round(mean_dev, 1),
        "confidence": round(mean_conf, 3),
    })


def _detect_vibrato(f0, voiced_flag, voiced_prob, frames_per_second,
                     conf_threshold=0.7, min_sustained_s=0.4):
    """Detect vibrato in sustained notes."""
    import numpy as np
    
    min_frames = int(min_sustained_s * frames_per_second)
    sustained_regions = []
    current_start = None
    
    for i, (hz, vf, vp) in enumerate(zip(f0, voiced_flag, voiced_prob)):
        if hz is not None and not np.isnan(hz) and vf and vp >= conf_threshold:
            if current_start is None:
                current_start = i
        else:
            if current_start is not None and (i - current_start) >= min_frames:
                sustained_regions.append((current_start, i))
            current_start = None
    
    if current_start is not None and (len(f0) - current_start) >= min_frames:
        sustained_regions.append((current_start, len(f0)))
    
    if not sustained_regions:
        return {
            "detected": False,
            "rate_hz": None,
            "extent_cents": None,
            "segments": [],
        }
    
    segments = []
    rates = []
    extents = []
    
    for start, end in sustained_regions:
        region_f0 = np.array([f0[i] for i in range(start, end) if f0[i] is not None and not np.isnan(f0[i])])
        if len(region_f0) < min_frames:
            continue
        
        mean_hz = np.mean(region_f0)
        if mean_hz <= 0:
            continue
        cents = 1200 * np.log2(region_f0 / mean_hz)
        
        cents_detrended = cents - np.mean(cents)
        
        extent_cents = float((np.max(cents_detrended) - np.min(cents_detrended)) / 2.0)
        
        if extent_cents < 10:
            continue
        
        rate_hz = _estimate_oscillation_rate(cents_detrended, frames_per_second)
        
        if rate_hz is None or rate_hz < 3.0 or rate_hz > 9.0:
            continue
        
        segment_start_time = start / frames_per_second
        segment_duration = (end - start) / frames_per_second
        
        segments.append({
            "time": round(float(segment_start_time), 2),
            "duration": round(float(segment_duration), 2),
            "rate_hz": round(float(rate_hz), 2),
            "extent_cents": round(extent_cents, 1),
        })
        rates.append(rate_hz)
        extents.append(extent_cents)
    
    if not segments:
        return {
            "detected": False,
            "rate_hz": None,
            "extent_cents": None,
            "segments": [],
        }
    
    return {
        "detected": True,
        "rate_hz": round(float(np.mean(rates)), 2),
        "extent_cents": round(float(np.mean(extents)), 1),
        "segments": segments[:10],
    }


def _estimate_oscillation_rate(signal, frames_per_second):
    """Estimate dominant oscillation rate via autocorrelation."""
    import numpy as np
    
    if len(signal) < 20:
        return None
    
    sig = signal - np.mean(signal)
    if np.std(sig) == 0:
        return None
    
    acf = np.correlate(sig, sig, mode='full')
    acf = acf[len(acf) // 2:]
    acf = acf / acf[0] if acf[0] != 0 else acf
    
    min_lag = int(frames_per_second / 9.0)
    max_lag = int(frames_per_second / 3.0)
    
    if max_lag >= len(acf):
        max_lag = len(acf) - 1
    if min_lag >= max_lag:
        return None
    
    search_region = acf[min_lag:max_lag]
    if len(search_region) == 0:
        return None
    
    peak_lag = int(np.argmax(search_region)) + min_lag
    peak_val = float(acf[peak_lag])
    
    if peak_val < 0.3:
        return None
    
    return frames_per_second / peak_lag


# ─── Helper: Librosa analysis on a stem ──────────────────────────────

def analyze_stem(wav_path, lightweight=False):
    """Run Librosa analysis on an audio file. Returns structured metrics."""
    import librosa
    import numpy as np
    
    y, sr = librosa.load(wav_path, sr=22050)
    duration = librosa.get_duration(y=y, sr=sr)
    
    chroma = librosa.feature.chroma_stft(y=y, sr=sr, hop_length=512)
    pitch_classes = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B']
    
    hop_length = 512
    frames_per_second = sr / hop_length
    
    pitches_per_second = []
    for i in range(0, chroma.shape[1], max(1, int(frames_per_second))):
        dominant_idx = int(np.argmax(chroma[:, i]))
        timestamp = i / frames_per_second
        pitches_per_second.append({
            "time": round(float(timestamp), 2),
            "note": pitch_classes[dominant_idx],
            "confidence": round(float(chroma[dominant_idx, i]), 3),
        })
    
    # ─── Krumhansl-Schmuckler key detection ─────────────────────────
    chroma_mean = np.mean(chroma, axis=1)
    
    major_profile = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
    minor_profile = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])
    
    best_correlation = -np.inf
    best_key = pitch_classes[0]
    best_mode = "major"
    
    for tonic_idx in range(12):
        major_rotated = np.roll(major_profile, tonic_idx)
        minor_rotated = np.roll(minor_profile, tonic_idx)
        
        major_corr = float(np.corrcoef(chroma_mean, major_rotated)[0, 1])
        minor_corr = float(np.corrcoef(chroma_mean, minor_rotated)[0, 1])
        
        if major_corr > best_correlation:
            best_correlation = major_corr
            best_key = pitch_classes[tonic_idx]
            best_mode = "major"
        if minor_corr > best_correlation:
            best_correlation = minor_corr
            best_key = pitch_classes[tonic_idx]
            best_mode = "minor"
    
    detected_key = f"{best_key} {best_mode}"
    key_confidence = round(max(0.0, best_correlation), 3)
    
    onset_frames = librosa.onset.onset_detect(y=y, sr=sr, hop_length=512)
    onset_times = librosa.frames_to_time(onset_frames, sr=sr, hop_length=512)
    
    tempo, beat_frames = librosa.beat.beat_track(y=y, sr=sr, hop_length=512)
    avg_bpm = round(float(tempo) if not hasattr(tempo, '__len__') else float(tempo[0]), 1)
    
    if len(beat_frames) > 1:
        beat_times = librosa.frames_to_time(beat_frames, sr=sr, hop_length=512)
        beat_intervals = np.diff(beat_times)
        timing_consistency = round(1.0 - min(float(np.std(beat_intervals) / (np.mean(beat_intervals) + 1e-6)), 1.0), 3)
    elif len(onset_times) > 1:
        intervals = np.diff(onset_times)
        timing_consistency = round(1.0 - min(float(np.std(intervals) / (np.mean(intervals) + 1e-6)), 1.0), 3)
    else:
        timing_consistency = 0.0
    
    rms = librosa.feature.rms(y=y, hop_length=512)[0]
    avg_rms = round(float(np.mean(rms)), 4)
    dynamic_range = round(float(np.max(rms) - np.min(rms)), 4)
    
    if avg_bpm > 150 and avg_rms < 0.02:
        avg_bpm = round(avg_bpm / 2, 1)
    
    spectral_centroid = librosa.feature.spectral_centroid(y=y, sr=sr, hop_length=512)[0]
    avg_brightness = round(float(np.mean(spectral_centroid)), 1)
    
    onset_env = librosa.onset.onset_strength(y=y, sr=sr, hop_length=512)
    
    spectral_bandwidth = librosa.feature.spectral_bandwidth(y=y, sr=sr, hop_length=512)[0]
    avg_bandwidth = float(np.mean(spectral_bandwidth))
    
    if len(onset_frames) > 0:
        onset_strengths = onset_env[onset_frames] if len(onset_frames) <= len(onset_env) else onset_env[:len(onset_frames)]
        avg_onset_strength = float(np.mean(onset_strengths)) if len(onset_strengths) > 0 else 0
    else:
        avg_onset_strength = 0
    
    spectral_rolloff = librosa.feature.spectral_rolloff(y=y, sr=sr, hop_length=512)[0]
    avg_rolloff = float(np.mean(spectral_rolloff))
    
    bandwidth_threshold = 1800
    strength_threshold = 1.5
    
    if avg_bandwidth > bandwidth_threshold:
        if avg_onset_strength > strength_threshold:
            technique = "strumming (pick)"
        else:
            technique = "strumming (fingers)"
    else:
        if avg_onset_strength > strength_threshold:
            technique = "single notes (pick)"
        else:
            technique = "fingerpicking"
    
    mel_spec = librosa.feature.melspectrogram(y=y, sr=sr, hop_length=512, n_mels=128)
    mel_db = librosa.power_to_db(mel_spec, ref=np.max)
    
    vocal_energy = np.mean(mel_db[5:40, :], axis=0)
    instrument_energy = np.mean(mel_db[40:, :], axis=0)
    
    vocal_ratio = float(np.mean(vocal_energy)) / (float(np.mean(instrument_energy)) + 1e-6)
    has_vocals = vocal_ratio > 0.8
    
    if has_vocals:
        if len(vocal_energy) > 1 and len(instrument_energy) > 1:
            min_len = min(len(vocal_energy), len(instrument_energy))
            correlation = float(np.corrcoef(vocal_energy[:min_len], instrument_energy[:min_len])[0, 1])
            coordination_score = round(max(0, min(1, (correlation + 1) / 2)), 3)
        else:
            coordination_score = 0.5
    else:
        coordination_score = None
    
    # --- PYIN pitch analysis ---
    if lightweight:
        pitch_analysis = _empty_pitch_analysis()
    else:
        pitch_analysis = _pyin_analysis(y, sr)
    
    return {
        "duration_seconds": round(duration, 2),
        "detected_key": detected_key,
        "key_confidence": key_confidence,
        "avg_bpm": avg_bpm,
        "timing_consistency": timing_consistency,
        "onset_count": len(onset_times),
        "onset_timestamps": [round(float(t), 2) for t in onset_times[:50]],
        "avg_rms": avg_rms,
        "dynamic_range": dynamic_range,
        "avg_brightness": avg_brightness,
        "pitches_per_second": pitches_per_second[:60],
        "technique": technique,
        "technique_details": {
            "avg_spectral_bandwidth": round(avg_bandwidth, 1),
            "avg_onset_strength": round(avg_onset_strength, 3),
            "avg_spectral_rolloff": round(avg_rolloff, 1),
        },
        "has_vocals": has_vocals,
        "coordination_score": coordination_score,
        "pitch_analysis": pitch_analysis,
    }


# ─── Endpoints ────────────────────────────────────────────────────────

@app.route("/test-ffmpeg", methods=["POST", "OPTIONS"])
def test_ffmpeg():
    if request.method == "OPTIONS":
        return '', 200
    if "file" not in request.files:
        return jsonify({"error": "No file uploaded"}), 400
    
    file = request.files["file"]
    with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tmp:
        file.save(tmp.name)
        input_path = tmp.name
    
    try:
        wav_path = extract_audio(input_path)
        file_size = os.path.getsize(wav_path)
        return jsonify({"status": "ok", "message": "FFmpeg working", "output_size_bytes": file_size})
    except Exception as e:
        return jsonify({"error": str(e)}), 500
    finally:
        if os.path.exists(input_path): os.unlink(input_path)
        wav = input_path + ".wav"
        if os.path.exists(wav): os.unlink(wav)


@app.route("/test-replicate", methods=["POST", "OPTIONS"])
def test_replicate():
    """Test Replicate Demucs integration end-to-end."""
    if request.method == "OPTIONS":
        return '', 200
    if "file" not in request.files:
        return jsonify({"error": "No file uploaded"}), 400
    
    file = request.files["file"]
    with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tmp:
        file.save(tmp.name)
        input_path = tmp.name
    
    try:
        wav_path = extract_audio(input_path, sr=44100, mono=False)
        audio_url = upload_for_replicate(wav_path)
        output, predict_time = separate_stems_replicate(audio_url)
        
        return jsonify({
            "status": "ok",
            "message": "Replicate Demucs working",
            "predict_time_seconds": predict_time,
            "output": output,
        })
    except Exception as e:
        logger.exception("test-replicate failed")
        return jsonify({"error": str(e)}), 500
    finally:
        if os.path.exists(input_path): os.unlink(input_path)
        wav = input_path + ".wav"
        if os.path.exists(wav): os.unlink(wav)


@app.route("/test-pitch", methods=["POST", "OPTIONS"])
def test_pitch():
    """Test Librosa analysis on raw audio (no stem separation)."""
    if request.method == "OPTIONS":
        return '', 200
    if "file" not in request.files:
        return jsonify({"error": "No file uploaded"}), 400
    
    file = request.files["file"]
    with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tmp:
        file.save(tmp.name)
        input_path = tmp.name
    
    try:
        wav_path = extract_audio(input_path, sr=22050, mono=True)
        metrics = analyze_stem(wav_path)
        return jsonify({"status": "ok", "message": "Pitch analysis complete", **metrics})
    except Exception as e:
        logger.exception("test-pitch failed")
        return jsonify({"error": str(e)}), 500
    finally:
        if os.path.exists(input_path): os.unlink(input_path)
        wav = input_path + ".wav"
        if os.path.exists(wav): os.unlink(wav)


@app.route("/test-ytdlp", methods=["GET", "POST", "OPTIONS"])
def test_ytdlp():
    """Test if yt-dlp can download audio from YouTube on Railway."""
    if request.method == "OPTIONS":
        return '', 200
    
    if request.method == "POST":
        data = request.get_json(silent=True) or {}
        query = data.get("query", "Hey There Delilah Plain White T's")
    else:
        query = request.args.get("query", "Hey There Delilah Plain White T's")
    
    output_path = f"/tmp/ytdlp_test_{int(time.time())}"
    
    try:
        t0 = time.time()
        
        cmd = [
            "yt-dlp",
            "-x",
            "--audio-format", "wav",
            "--audio-quality", "0",
            "-o", f"{output_path}.%(ext)s",
            "--no-playlist",
            "--match-filter", "duration < 600",
            "--postprocessor-args", "ffmpeg:-t 30",
            f"ytsearch1:{query}",
        ]
        
        logger.info(f"Running yt-dlp with query: {query}")
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
        t1 = time.time()
        
        wav_path = f"{output_path}.wav"
        if not os.path.exists(wav_path):
            import glob
            matches = glob.glob(f"{output_path}.*")
            return jsonify({
                "status": "error",
                "message": "yt-dlp did not produce expected output",
                "stdout": result.stdout[-1000:] if result.stdout else "",
                "stderr": result.stderr[-1000:] if result.stderr else "",
                "returncode": result.returncode,
                "files_found": matches,
                "elapsed_seconds": round(t1 - t0, 2),
            }), 500
        
        file_size = os.path.getsize(wav_path)
        
        import librosa
        import numpy as np
        
        y, sr = librosa.load(wav_path, sr=22050, duration=30)
        duration = librosa.get_duration(y=y, sr=sr)
        chroma = librosa.feature.chroma_stft(y=y, sr=sr)
        pitch_classes = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B']
        chroma_mean = np.mean(chroma, axis=1)
        detected_key = pitch_classes[int(np.argmax(chroma_mean))]
        
        return jsonify({
            "status": "ok",
            "message": "yt-dlp download and analysis working",
            "query": query,
            "file_size_bytes": file_size,
            "duration_seconds": round(duration, 2),
            "detected_key": detected_key,
            "elapsed_seconds": round(t1 - t0, 2),
            "stdout_tail": result.stdout[-500:] if result.stdout else "",
        })
    
    except subprocess.TimeoutExpired:
        return jsonify({"status": "error", "message": "yt-dlp timed out after 120s"}), 500
    except Exception as e:
        logger.exception("test-ytdlp failed")
        return jsonify({"status": "error", "message": str(e)}), 500
    finally:
        import glob
        for f in glob.glob(f"{output_path}*"):
            try: os.unlink(f)
            except: pass


@app.route("/test-deezer", methods=["GET", "POST", "OPTIONS"])
def test_deezer():
    """Test Deezer API: search for a song, download 30s preview, run Librosa."""
    if request.method == "OPTIONS":
        return '', 200
    
    if request.method == "POST":
        data = request.get_json(silent=True) or {}
        query = data.get("query", "Hey There Delilah Plain White T's")
    else:
        query = request.args.get("query", "Hey There Delilah Plain White T's")
    
    preview_path = None
    wav_path = None
    
    try:
        t0 = time.time()
        
        logger.info(f"Searching Deezer for: {query}")
        search_resp = http_requests.get(
            "https://api.deezer.com/search",
            params={"q": query},
            timeout=15,
        )
        search_resp.raise_for_status()
        search_data = search_resp.json()
        
        if not search_data.get("data"):
            return jsonify({"status": "error", "message": "No results found on Deezer", "query": query}), 404
        
        track = search_data["data"][0]
        track_info = {
            "title": track.get("title"),
            "artist": track.get("artist", {}).get("name"),
            "album": track.get("album", {}).get("title"),
            "duration": track.get("duration"),
            "deezer_id": track.get("id"),
            "preview_url": track.get("preview"),
        }
        
        preview_url = track.get("preview")
        if not preview_url:
            return jsonify({
                "status": "error",
                "message": "Track found but no preview URL available",
                "track": track_info,
            }), 404
        
        t1 = time.time()
        
        logger.info(f"Downloading preview: {preview_url}")
        preview_path = f"/tmp/deezer_preview_{int(time.time())}.mp3"
        dl_resp = http_requests.get(preview_url, timeout=30)
        dl_resp.raise_for_status()
        with open(preview_path, "wb") as f:
            f.write(dl_resp.content)
        
        preview_size = os.path.getsize(preview_path)
        t2 = time.time()
        
        wav_path = preview_path + ".wav"
        subprocess.run(
            ["ffmpeg", "-i", preview_path, "-ar", "22050", "-ac", "1", "-y", wav_path],
            capture_output=True, text=True, timeout=30,
        )
        
        metrics = analyze_stem(wav_path)
        t3 = time.time()
        
        return jsonify({
            "status": "ok",
            "message": "Deezer preview download and analysis working",
            "track": track_info,
            "preview_size_bytes": preview_size,
            "timing": {
                "search_seconds": round(t1 - t0, 2),
                "download_seconds": round(t2 - t1, 2),
                "analysis_seconds": round(t3 - t2, 2),
                "total_seconds": round(t3 - t0, 2),
            },
            "analysis": metrics,
        })
    
    except Exception as e:
        logger.exception("test-deezer failed")
        return jsonify({"status": "error", "message": str(e)}), 500
    finally:
        if preview_path and os.path.exists(preview_path):
            os.unlink(preview_path)
        if wav_path and os.path.exists(wav_path):
            os.unlink(wav_path)

# ─── Song Search (Deezer proxy for frontend autocomplete) ────────

@app.route("/search-songs", methods=["GET", "OPTIONS"])
def search_songs():
    """Proxy Deezer search for frontend autocomplete (avoids CORS)."""
    if request.method == "OPTIONS":
        return '', 200
    
    query = request.args.get("q", "").strip()
    if len(query) < 2:
        return jsonify({"results": []})
    
    try:
        resp = http_requests.get(
            "https://api.deezer.com/search",
            params={"q": query, "limit": 25},
            timeout=5,
        )
        resp.raise_for_status()
        data = resp.json()

        # Deezer's relevance ordering buries the original under covers: a
        # search for "smells like teen spirit" returned five cover versions
        # and a live 1991 recording, with the studio original absent. Sorting
        # by popularity puts the recording most people mean at the top.
        # Stable sort -- if the field is missing, Deezer's order is kept.
        # Deezer's own ordering is by `rank` (global popularity), which puts
        # covers above originals -- a cover of "Smells Like Teen Spirit"
        # ranks 729278 vs Nirvana's 676966 -- and scatters live/remaster
        # variants through the list. `title_version` is empty on primary
        # studio recordings and populated on every variant ("(Live)",
        # "(Remastered 2021)", "(Rehearsal)"), so sort primary recordings
        # first, then by popularity within each group.
        # This does NOT decide original-vs-cover: both are primary
        # recordings, and only the performer knows which they covered.
        # It exists so the live version stops outranking the studio take.
        # Keep Deezer's own order (relevance): it lists Ray Charles' "Hit the
        # Road Jack" first, while re-sorting by `rank` (global popularity)
        # pushed it to 8th behind covers. Only demote real variants
        # (remix/live/karaoke...); remasters count as originals.
        tracks = sorted(
            data.get("data", []),
            key=lambda t: 1 if _HUM_VARIANT_RE.search(
                f"{t.get('title') or ''} {t.get('title_version') or ''}") else 0,
        )

        results = []
        seen = set()
        for track in tracks:
            title = track.get("title", "")
            artist = track.get("artist", {}).get("name", "")
            album = (track.get("album") or {}).get("title", "")
            # Album in the key: a studio and a live release with the same
            # title are different versions and must both be pickable.
            key = f"{title.lower()}|{artist.lower()}|{album.lower()}"
            if key not in seen:
                seen.add(key)
                results.append({
                    "title": title,
                    "artist": artist,
                    "id": track.get("id"),
                    "album": album,
                })
        
        return jsonify({"results": results})
    except Exception as e:
        logger.warning(f"Song search failed: {e}")
        return jsonify({"results": []})

# ─── Phase 5.5: leaderboards + public profile cards ──────────────────
# Boards are COMPUTED, never stored: each request sorts live and takes the
# top 100. Displacement, capping and silent bumping fall out of the query
# for free -- there is no ranking table to maintain and no bump event.
#
# These go through the backend rather than direct Supabase reads because
# `profiles` RLS is view-own-only: a browser can never read another user's
# display name. The service key can, and this endpoint returns ONLY public
# fields -- never email, never user_id.

LEADERBOARD_LIMIT = 100

# Visual analysis (presence + technique cards) disabled at Andy's request:
# the output was dominated by camera/framing notes rather than musical
# coaching. Set True to restore -- all the code paths remain intact.
VISUAL_ANALYSIS_ENABLED = True

# Launch prep: /analyze requires a signed-in user. Without this, anyone
# calling the endpoint directly gets free analysis on Andy's API budget,
# whatever the frontend shows. Mirror of REQUIRE_LOGIN in App.tsx.
REQUIRE_LOGIN = True

# Dual visual (presence + technique on sing-and-play) disabled at Andy's
# request -- he wants the presence card only. Set True to restore.
DUAL_VISUAL_ENABLED = False

# Progress callbacks ("cleaner than your last take") are OFF until the app can
# tell a re-exported copy of the same performance from a new take: a different
# file of the same video measured 7 points apart, so any progress claim can be
# false. Feedback then describes each upload on its own.
CALLBACKS_ENABLED = True   # Phase 8: re-enabled with fingerprint matching + code-labeled changes
PROGRESS_THRESHOLD = 0.03  # min change on pitch/timing/chords to count; tune on real takes


def _fetch_display_names(user_ids: list) -> dict:
    """Map user_id -> display_name for a batch of ids. Missing names are
    omitted; the caller decides the fallback."""
    if not user_ids:
        return {}
    try:
        resp = http_requests.get(
            f"{SUPABASE_URL}/rest/v1/profiles",
            headers=_supabase_headers(),
            params={
                "id": f"in.({','.join(user_ids)})",
                "select": "id,display_name",
            },
            timeout=10,
        )
        resp.raise_for_status()
        return {
            r["id"]: r.get("display_name")
            for r in resp.json() or []
            if r.get("display_name")
        }
    except Exception as e:
        logger.warning(f"Display-name lookup failed: {e}")
        return {}


@app.route("/leaderboard", methods=["GET", "OPTIONS"])
def leaderboard():
    """
    Top 100 for one silo. Query params:
      song_id      (required) uuid
      mode         (required) "Cover Band Mode" | "New Cover Mode"
      skill_level  (required) "Beginner" | "Intermediate" | "Advanced"

    Original Track submissions compete in New Cover Mode, per spec.
    """
    if request.method == "OPTIONS":
        return '', 200
    if not SUPABASE_URL or not SUPABASE_SERVICE_KEY:
        return jsonify({"error": "Server not configured"}), 500

    song_id = request.args.get("song_id", "").strip()
    mode = request.args.get("mode", "").strip()
    skill_level = request.args.get("skill_level", "").strip()
    if not song_id or not mode or not skill_level:
        return jsonify({"error": "song_id, mode and skill_level are required"}), 400

    # Original Track competes in the New Cover division.
    mode_filter = ["New Cover Mode", "Original Track Mode"] if mode == "New Cover Mode" else [mode]
    style_param = (
        f"in.({','.join(chr(34) + m + chr(34) for m in mode_filter)})"
        if len(mode_filter) > 1 else f"eq.{mode_filter[0]}"
    )

    try:
        resp = http_requests.get(
            f"{SUPABASE_URL}/rest/v1/submissions",
            headers=_supabase_headers(),
            params={
                "song_id": f"eq.{song_id}",
                "style": style_param,
                "skill_level": f"eq.{skill_level}",
                "leaderboard_eligible": "eq.true",
                "status": "eq.completed",
                "select": "id,user_id,scores,instrument,style,created_at",
                "order": "scores->>overall.desc.nullslast",
                # Over-fetch: one entry per user is applied below, so the
                # raw row count must exceed the final board size. PostgREST
                # cannot express DISTINCT ON, so dedupe happens in Python.
                # Fine at current scale; revisit with a DB view if a single
                # silo ever exceeds this many rows.
                "limit": "1000",
            },
            timeout=15,
        )
        resp.raise_for_status()
        rows = resp.json() or []
    except Exception as e:
        logger.warning(f"Leaderboard query failed: {e}")
        return jsonify({"error": "Could not load leaderboard"}), 502

    names = _fetch_display_names(list({r["user_id"] for r in rows if r.get("user_id")}))

    # One entry per user per board: their best score in this silo.
    # Gate 1 only blocks identical files, so without this a single user can
    # fill the board with repeated takes of the same song and crowd everyone
    # else out -- fatal for a prize competition.
    best_by_user = {}
    for r in rows:
        scores = r.get("scores") or {}
        if isinstance(scores, str):
            try:
                scores = json.loads(scores)
            except Exception:
                scores = {}
        overall = scores.get("overall")
        if overall is None:
            continue  # unscored rows never rank
        uid = r.get("user_id")
        if uid is None:
            continue  # anonymous submissions never reach submissions/boards
        prev = best_by_user.get(uid)
        if prev is None or overall > prev["score"]:
            best_by_user[uid] = {
                "user_id": uid,
                "username": names.get(uid) or "Anonymous",
                "score": overall,
                "instrument": r.get("instrument"),  # NULL on pre-5.5 rows
                "mode": r.get("style"),
                "date": (r.get("created_at") or "")[:10],
            }

    entries = sorted(best_by_user.values(), key=lambda e: e["score"], reverse=True)
    entries = entries[:LEADERBOARD_LIMIT]
    for i, e in enumerate(entries, start=1):
        e["rank"] = i

    logger.info(
        f"Leaderboard: song={song_id[:8]} mode={mode} tier={skill_level} "
        f"-> {len(entries)} entries"
    )
    return jsonify({
        "song_id": song_id,
        "mode": mode,
        "skill_level": skill_level,
        "count": len(entries),
        "entries": entries,
    })


# ─── Phase 6: admin view ─────────────────────────────────────────────
# Andy should not need the Supabase dashboard to run his own product.
# These back an admin tab inside the app.
#
# Every endpoint checks is_admin SERVER-SIDE. Hiding the tab in the
# frontend is cosmetic; this guard is what actually protects the data.
# Unlike Gate 1 (which fails open so infra errors never block feedback),
# these fail CLOSED -- an unverifiable admin check denies access.

ADMIN_ROLLING_WINDOW_DAYS = 7
ADMIN_AUTOFLAG_THRESHOLD = 3


# ─── Welcome email (Resend) ──────────────────────────────────────
RESEND_API_KEY = os.environ.get("RESEND_API_KEY", "")
SITE_URL = os.environ.get("SITE_URL", "https://www.kritiqmusic.com")
WELCOME_FROM = "Kritiq <noreply@kritiqmusic.com>"

WELCOME_TEXT = (
    "Welcome to Kritiq\n\n"
    "Your account is ready. Here's what you can do:\n\n"
    "- Upload a performance (a cover or an original) and get detailed feedback on your playing.\n"
    "- Track your progress across submissions.\n"
    "- Compete on the leaderboards for each song, style and skill level.\n"
    "- Can't remember a song's name? Hum it in the HUM tab.\n\n"
    f"Upload your first performance: {SITE_URL}\n\n"
    "Kritiq - kritiqmusic.com"
)

WELCOME_HTML = f"""<div style="background:#0a1f1c;padding:40px 20px;font-family:Arial,Helvetica,sans-serif;">
  <table role="presentation" width="100%" style="max-width:480px;margin:0 auto;background:#0f2b27;border:1px solid #1d4a43;border-radius:8px;">
    <tr><td style="padding:32px;">
      <p style="margin:0 0 4px;color:#2dd4bf;font-size:13px;letter-spacing:3px;">KRITIQ</p>
      <h1 style="margin:0 0 20px;color:#ffffff;font-size:22px;">Welcome to Kritiq</h1>
      <p style="margin:0 0 16px;color:#c7d9d6;font-size:15px;line-height:1.5;">Your account is ready. Here's what you can do:</p>
      <ul style="margin:0 0 16px;padding-left:20px;color:#c7d9d6;font-size:15px;line-height:1.6;">
        <li>Upload a performance (a cover or an original) and get detailed feedback on your playing.</li>
        <li>Track your progress across submissions.</li>
        <li>Compete on the leaderboards for each song, style and skill level.</li>
        <li>Can't remember a song's name? Hum it in the HUM tab.</li>
      </ul>
      <p style="margin:24px 0;">
        <a href="{SITE_URL}" style="display:inline-block;background:#2dd4bf;color:#0a1f1c;text-decoration:none;font-weight:bold;padding:12px 24px;border-radius:6px;">Upload your first performance</a>
      </p>
      <p style="margin:24px 0 0;color:#5f7f7a;font-size:12px;">Kritiq &middot; kritiqmusic.com</p>
    </td></tr>
  </table>
</div>"""


@app.route("/welcome", methods=["POST", "OPTIONS"])
def send_welcome():
    """
    One-time welcome email. The frontend calls this on sign-in; repeat calls
    are no-ops. The profile row is claimed atomically (welcome_sent
    false -> true) BEFORE sending, so concurrent calls can't double-send.
    If Resend fails, the flag is reset so the next sign-in retries.
    """
    if request.method == "OPTIONS":
        return '', 200
    user_id, user_email, auth_error = verify_supabase_jwt(request.headers.get("Authorization", ""))
    if auth_error or not user_id or not user_email:
        return jsonify({"error": "Authentication required"}), 401
    if not RESEND_API_KEY or not SUPABASE_URL or not SUPABASE_SERVICE_KEY:
        return jsonify({"sent": False, "reason": "not_configured"}), 200

    profile_url = f"{SUPABASE_URL}/rest/v1/profiles"
    try:
        claim = http_requests.patch(
            profile_url,
            headers={**_supabase_headers(), "Prefer": "return=representation"},
            params={"id": f"eq.{user_id}", "welcome_sent": "eq.false"},
            json={"welcome_sent": True},
            timeout=10,
        )
        claim.raise_for_status()
        if not claim.json():
            return jsonify({"sent": False, "reason": "already_sent"}), 200
    except Exception as e:
        logger.warning(f"Welcome: claim failed: {e}")
        return jsonify({"sent": False, "reason": "claim_failed"}), 200

    try:
        r = http_requests.post(
            "https://api.resend.com/emails",
            headers={"Authorization": f"Bearer {RESEND_API_KEY}"},
            json={
                "from": WELCOME_FROM,
                "to": [user_email],
                "subject": "Welcome to Kritiq",
                "html": WELCOME_HTML,
                "text": WELCOME_TEXT,
            },
            timeout=10,
        )
        r.raise_for_status()
        logger.info(f"Welcome: sent to user {user_id}")
        return jsonify({"sent": True}), 200
    except Exception as e:
        logger.warning(f"Welcome: send failed: {e}")
        try:
            http_requests.patch(
                profile_url,
                headers=_supabase_headers(),
                params={"id": f"eq.{user_id}"},
                json={"welcome_sent": False},
                timeout=10,
            )
        except Exception:
            pass
        return jsonify({"sent": False, "reason": "send_failed"}), 200


def _require_admin(auth_header: str):
    """Returns (user_id, None) for an admin, else (None, (response, status))."""
    user_id, user_email, auth_error = verify_supabase_jwt(auth_header)
    if auth_error or not user_id:
        return None, (jsonify({"error": "Authentication required"}), 401)
    if not SUPABASE_URL or not SUPABASE_SERVICE_KEY:
        return None, (jsonify({"error": "Server not configured"}), 500)
    try:
        resp = http_requests.get(
            f"{SUPABASE_URL}/rest/v1/profiles",
            headers=_supabase_headers(),
            params={"id": f"eq.{user_id}", "select": "is_admin", "limit": "1"},
            timeout=10,
        )
        resp.raise_for_status()
        rows = resp.json() or []
    except Exception as e:
        logger.warning(f"Admin check failed: {e}")
        return None, (jsonify({"error": "Could not verify admin access"}), 502)
    if not rows or not rows[0].get("is_admin"):
        return None, (jsonify({"error": "Not authorized"}), 403)
    return user_id, None


@app.route("/admin/rejections", methods=["GET", "OPTIONS"])
def admin_rejections():
    """Gate 1 rejection log, newest first, with usernames resolved."""
    if request.method == "OPTIONS":
        return '', 200
    _admin, err = _require_admin(request.headers.get("Authorization", ""))
    if err:
        return err
    try:
        resp = http_requests.get(
            f"{SUPABASE_URL}/rest/v1/rejection_logs",
            headers=_supabase_headers(),
            params={
                "select": "id,account_id,created_at,reason,song_title,song_artist,file_hash,skill_level",
                "order": "created_at.desc",
                "limit": "200",
            },
            timeout=15,
        )
        resp.raise_for_status()
        rows = resp.json() or []
    except Exception as e:
        logger.warning(f"Admin rejections query failed: {e}")
        return jsonify({"error": "Could not load rejection logs"}), 502

    names = _fetch_display_names(
        list({r["account_id"] for r in rows if r.get("account_id")})
    )
    for r in rows:
        r["username"] = names.get(r.get("account_id")) or "Unknown"
        r["file_hash_short"] = (r.get("file_hash") or "")[:12]

    logger.info(f"Admin: rejection log requested ({len(rows)} rows)")
    return jsonify({"count": len(rows), "rejections": rows})


@app.route("/admin/activity", methods=["GET", "OPTIONS"])
def admin_activity():
    """Submission totals per day, per song and per account.

    PostgREST cannot GROUP BY, so rows are fetched and aggregated here.
    Capped at 5000 -- fine at current volume; revisit with a database
    view if submissions ever exceed that.
    """
    if request.method == "OPTIONS":
        return '', 200
    _admin, err = _require_admin(request.headers.get("Authorization", ""))
    if err:
        return err
    try:
        resp = http_requests.get(
            f"{SUPABASE_URL}/rest/v1/submissions",
            headers=_supabase_headers(),
            params={
                "select": "user_id,created_at,song_id,songs(title,artist)",
                "order": "created_at.desc",
                "limit": "5000",
            },
            timeout=20,
        )
        resp.raise_for_status()
        rows = resp.json() or []
    except Exception as e:
        logger.warning(f"Admin activity query failed: {e}")
        return jsonify({"error": "Could not load activity"}), 502

    per_day, per_song, per_account = {}, {}, {}
    for r in rows:
        day = (r.get("created_at") or "")[:10]
        if day:
            per_day[day] = per_day.get(day, 0) + 1
        song = r.get("songs") or {}
        if song.get("title"):
            label = f"{song['title']} - {song.get('artist') or 'Unknown'}"
            per_song[label] = per_song.get(label, 0) + 1
        uid = r.get("user_id")
        if uid:
            per_account[uid] = per_account.get(uid, 0) + 1

    names = _fetch_display_names(list(per_account.keys()))

    return jsonify({
        "total_submissions": len(rows),
        "per_day": [
            {"date": d, "count": c}
            for d, c in sorted(per_day.items(), reverse=True)[:30]
        ],
        "per_song": [
            {"song": s, "count": c}
            for s, c in sorted(per_song.items(), key=lambda kv: kv[1], reverse=True)[:50]
        ],
        "per_account": [
            {"user_id": u, "username": names.get(u) or "Unknown", "count": c}
            for u, c in sorted(per_account.items(), key=lambda kv: kv[1], reverse=True)[:50]
        ],
    })


@app.route("/admin/accounts", methods=["GET", "OPTIONS"])
def admin_accounts():
    """Accounts with rolling-window rejection counts and flag status.

    Per spec: 3+ gate rejections in a rolling 7-day window surfaces an
    account for review. That condition is COMPUTED on every request --
    the window moves daily, so a stored flag would go stale within a day.
    Cleared status does NOT exempt an account; the counter keeps running.
    Nothing here bans automatically.
    """
    if request.method == "OPTIONS":
        return '', 200
    _admin, err = _require_admin(request.headers.get("Authorization", ""))
    if err:
        return err

    # Local import so this does not depend on the module-level import list.
    from datetime import datetime, timedelta, timezone
    cutoff = (
        datetime.now(timezone.utc) - timedelta(days=ADMIN_ROLLING_WINDOW_DAYS)
    ).isoformat()

    try:
        rej = http_requests.get(
            f"{SUPABASE_URL}/rest/v1/rejection_logs",
            headers=_supabase_headers(),
            params={
                "created_at": f"gte.{cutoff}",
                "select": "account_id",
                "limit": "5000",
            },
            timeout=15,
        )
        rej.raise_for_status()
        recent = rej.json() or []

        prof = http_requests.get(
            f"{SUPABASE_URL}/rest/v1/profiles",
            headers=_supabase_headers(),
            params={
                "select": "id,display_name,flag_status,flag_note,flagged_at",
                "limit": "1000",
            },
            timeout=15,
        )
        prof.raise_for_status()
        profiles = prof.json() or []
    except Exception as e:
        logger.warning(f"Admin accounts query failed: {e}")
        return jsonify({"error": "Could not load accounts"}), 502

    counts = {}
    for r in recent:
        uid = r.get("account_id")
        if uid:
            counts[uid] = counts.get(uid, 0) + 1

    accounts = []
    for p in profiles:
        uid = p.get("id")
        n = counts.get(uid, 0)
        accounts.append({
            "user_id": uid,
            "username": p.get("display_name") or "Unknown",
            "recent_rejections": n,
            "auto_flagged": n >= ADMIN_AUTOFLAG_THRESHOLD,
            "flag_status": p.get("flag_status"),
            "flag_note": p.get("flag_note"),
            "flagged_at": p.get("flagged_at"),
        })

    accounts.sort(key=lambda a: (-a["recent_rejections"], a["username"].lower()))
    return jsonify({
        "window_days": ADMIN_ROLLING_WINDOW_DAYS,
        "threshold": ADMIN_AUTOFLAG_THRESHOLD,
        "count": len(accounts),
        "accounts": accounts,
    })


@app.route("/admin/flag", methods=["POST", "OPTIONS"])
def admin_flag():
    """Set an account's flag status. Manual only, per spec -- no automatic bans."""
    if request.method == "OPTIONS":
        return '', 200
    admin_id, err = _require_admin(request.headers.get("Authorization", ""))
    if err:
        return err

    from datetime import datetime, timezone

    body = request.get_json(silent=True) or {}
    target = (body.get("user_id") or "").strip()
    status = (body.get("flag_status") or "").strip()
    note = body.get("flag_note")

    if not target:
        return jsonify({"error": "user_id is required"}), 400
    if status not in ("Pending Review", "Cleared", "Banned", ""):
        return jsonify({
            "error": "flag_status must be 'Pending Review', 'Cleared', 'Banned', or empty to clear"
        }), 400

    payload = {
        "flag_status": status or None,
        "flag_note": note,
        "flagged_at": datetime.now(timezone.utc).isoformat() if status else None,
    }
    try:
        resp = http_requests.patch(
            f"{SUPABASE_URL}/rest/v1/profiles",
            headers=_supabase_headers(),
            params={"id": f"eq.{target}"},
            json=payload,
            timeout=10,
        )
        resp.raise_for_status()
    except Exception as e:
        logger.warning(f"Admin flag update failed: {e}")
        return jsonify({"error": "Could not update flag status"}), 502

    logger.info(f"Admin {admin_id[:8]} set flag_status={status or 'none'} on {target[:8]}")
    return jsonify({"status": "ok", "user_id": target, "flag_status": status or None})


@app.route("/leaderboard/songs", methods=["GET", "OPTIONS"])
def leaderboard_songs():
    """Songs that have at least one eligible entry, so the frontend can
    populate its picker instead of hardcoding a list."""
    if request.method == "OPTIONS":
        return '', 200
    if not SUPABASE_URL or not SUPABASE_SERVICE_KEY:
        return jsonify({"error": "Server not configured"}), 500
    try:
        resp = http_requests.get(
            f"{SUPABASE_URL}/rest/v1/submissions",
            headers=_supabase_headers(),
            params={
                "leaderboard_eligible": "eq.true",
                "status": "eq.completed",
                "select": "song_id,songs(title,artist)",
                "limit": "1000",
            },
            timeout=15,
        )
        resp.raise_for_status()
        seen, songs = set(), []
        for r in resp.json() or []:
            sid = r.get("song_id")
            song = r.get("songs") or {}
            if not sid or sid in seen or not song.get("title"):
                continue
            seen.add(sid)
            songs.append({
                "song_id": sid,
                "title": song.get("title"),
                "artist": song.get("artist"),
            })
        songs.sort(key=lambda s: (s["title"] or "").lower())
        return jsonify({"songs": songs})
    except Exception as e:
        logger.warning(f"Leaderboard song list failed: {e}")
        return jsonify({"songs": []})


@app.route("/profile/<user_id>", methods=["GET", "OPTIONS"])
def public_profile(user_id):
    """Public profile card opened by tapping a leaderboard username.
    Returns display name and outside-music links ONLY -- never email."""
    if request.method == "OPTIONS":
        return '', 200
    if not SUPABASE_URL or not SUPABASE_SERVICE_KEY:
        return jsonify({"error": "Server not configured"}), 500
    try:
        resp = http_requests.get(
            f"{SUPABASE_URL}/rest/v1/profiles",
            headers=_supabase_headers(),
            params={
                "id": f"eq.{user_id}",
                "select": "display_name,skill_level,spotify_url,youtube_url,"
                          "instagram_url,tiktok_url,website_url",
                "limit": "1",
            },
            timeout=10,
        )
        resp.raise_for_status()
        rows = resp.json() or []
        if not rows:
            return jsonify({"error": "Profile not found"}), 404
        p = rows[0]
        return jsonify({
            "username": p.get("display_name") or "Anonymous",
            "skill_level": p.get("skill_level"),
            "links": {
                "spotify": p.get("spotify_url"),
                "youtube": p.get("youtube_url"),
                "instagram": p.get("instagram_url"),
                "tiktok": p.get("tiktok_url"),
                "website": p.get("website_url"),
            },
        })
    except Exception as e:
        logger.warning(f"Public profile lookup failed: {e}")
        return jsonify({"error": "Could not load profile"}), 502


# ─── Launch prep: hum-to-search (ACRCloud) ───────────────────────────
# The browser records ~10s of humming; we normalize it with FFmpeg (phone
# browsers record in different formats), sign the request per ACRCloud's
# Identify Protocol V1, and return up to 5 candidate songs.
# Credentials live in Railway env vars, billed to Andy's ACRCloud account.

ACRCLOUD_HOST = os.environ.get("ACRCLOUD_HOST", "")
ACRCLOUD_ACCESS_KEY = os.environ.get("ACRCLOUD_ACCESS_KEY", "")
ACRCLOUD_ACCESS_SECRET = os.environ.get("ACRCLOUD_ACCESS_SECRET", "")
HUM_MAX_SECONDS = 15
HUM_KEEP_ARTIST_RATIO = 0.2  # keep ACRCloud's artist if >= 20% of top version's popularity

# A hum matches the melody, so ACRCloud often returns a cover/remix of the
# right song. Swap each match for the most popular primary recording of the
# same title on Deezer. Exact-title guard: if Deezer has no track with the
# same (cleaned) title, keep ACRCloud's result rather than risk a
# different song that merely shares words.
import re as _re
_HUM_VERSION_WORDS = (
    r"remix|mix|live|version|remaster(?:ed)?|edit|acoustic|instrumental|"
    r"ao vivo|en vivo|cover|karaoke|demo|mono|stereo|radio|extended|sped up|slowed"
)
_HUM_PAREN_RE = _re.compile(
    rf"\s*[(\[][^)\]]*\b(?:{_HUM_VERSION_WORDS})\b[^)\]]*[)\]]\s*$", _re.IGNORECASE
)
_HUM_DASH_RE = _re.compile(
    rf"\s+-\s+[^-]*\b(?:{_HUM_VERSION_WORDS})\b.*$", _re.IGNORECASE
)


_HUM_VARIANT_RE = _re.compile(
    r"\b(?:remix|live|acoustic|instrumental|ao vivo|en vivo|cover|karaoke|"
    r"demo|sped up|slowed|tribute)\b",
    _re.IGNORECASE,
)


def _clean_hum_title(title: str) -> str:
    t = _HUM_PAREN_RE.sub("", title or "")
    t = _HUM_DASH_RE.sub("", t)
    return t.strip()


def _canonical_version(title: str, acr_artist: str = ""):
    """
    Version to show for a hum match. Default: the most popular primary
    Deezer recording with the same title. Exception: if ACRCloud's own
    artist has that title on Deezer with at least HUM_KEEP_ARTIST_RATIO of
    the top version's popularity, keep that artist -- it's a real version
    (Spice Girls' "Too Much"), not an obscure cover act.
    """
    clean = _clean_hum_title(title)
    if not clean:
        return None
    try:
        resp = http_requests.get(
            "https://api.deezer.com/search",
            params={"q": clean, "limit": 25},
            timeout=5,
        )
        resp.raise_for_status()
        items = resp.json().get("data") or []
    except Exception as e:
        logger.warning(f"Hum: Deezer lookup failed for {clean!r}: {e}")
        return None
    target = clean.lower()
    same = [
        d for d in items
        if _clean_hum_title(d.get("title_short") or d.get("title") or "").lower() == target
    ]
    if not same:
        return None
    # Demote real variants (remix/live/cover...) but NOT remasters or new
    # mixes: "Ticket To Ride (Remastered 2015)" IS the Beatles original.
    def _is_variant(d):
        # Check the title too: some covers put "(Cover Ver.)" there.
        text = f"{d.get('title') or ''} {d.get('title_version') or ''}"
        return bool(_HUM_VARIANT_RE.search(text))

    def _pick(items):
        return sorted(items, key=lambda d: (_is_variant(d), -(d.get("rank") or 0)))[0]

    def _as_match(d):
        return {
            "title": d.get("title_short") or d.get("title") or clean,
            "artist": (d.get("artist") or {}).get("name", ""),
        }

    top = _pick(same)

    # Does ACRCloud's own artist have this title, and is it a real version?
    primary_artist = _re.split(r",|&| feat\.? | ft\.? ", acr_artist or "", maxsplit=1)[0].strip().lower()
    if primary_artist:
        own = [d for d in same if primary_artist in (d.get("artist") or {}).get("name", "").lower()]
        if not own:
            # Not in the title-only results; search title + artist directly.
            try:
                r2 = http_requests.get(
                    "https://api.deezer.com/search",
                    params={"q": f"{clean} {primary_artist}", "limit": 25},
                    timeout=5,
                )
                r2.raise_for_status()
                own = [
                    d for d in (r2.json().get("data") or [])
                    if _clean_hum_title(d.get("title_short") or d.get("title") or "").lower() == target
                    and primary_artist in (d.get("artist") or {}).get("name", "").lower()
                ]
            except Exception as e:
                logger.warning(f"Hum: Deezer artist lookup failed for {clean!r}/{primary_artist!r}: {e}")
                own = []
        if own:
            own_best = _pick(own)
            if (own_best.get("rank") or 0) >= HUM_KEEP_ARTIST_RATIO * (top.get("rank") or 0):
                return _as_match(own_best)

    return _as_match(top)


@app.route("/identify-hum", methods=["POST", "OPTIONS"])
def identify_hum():
    # Local imports on purpose: don't depend on module-level import order.
    import base64, hashlib, hmac, subprocess, tempfile, time as _time

    if request.method == "OPTIONS":
        return '', 200

    auth_header = request.headers.get("Authorization", "")
    user_id, _email, auth_error = verify_supabase_jwt(auth_header)
    if (auth_header and auth_error) or (REQUIRE_LOGIN and not user_id):
        return jsonify({"error": "Please sign in to use hum search."}), 401

    host = ACRCLOUD_HOST.replace("https://", "").replace("http://", "").strip("/")
    if not (host and ACRCLOUD_ACCESS_KEY and ACRCLOUD_ACCESS_SECRET):
        return jsonify({"error": "Hum search isn't set up yet."}), 503
    if "file" not in request.files:
        return jsonify({"error": "No recording received."}), 400

    raw_path = tempfile.mktemp(suffix=".upload")
    wav_path = tempfile.mktemp(suffix=".wav")
    try:
        request.files["file"].save(raw_path)
        conv = subprocess.run(
            ["ffmpeg", "-y", "-i", raw_path, "-t", str(HUM_MAX_SECONDS),
             "-ac", "1", "-ar", "8000", wav_path],
            capture_output=True, timeout=30,
        )
        if conv.returncode != 0 or not os.path.exists(wav_path):
            logger.warning(f"Hum: FFmpeg conversion failed: {conv.stderr[-300:]!r}")
            return jsonify({"error": "Couldn't read that recording. Try again."}), 400
        with open(wav_path, "rb") as f:
            sample = f.read()

        http_method, http_uri = "POST", "/v1/identify"
        data_type, signature_version = "audio", "1"
        timestamp = str(int(_time.time()))
        string_to_sign = "\n".join([
            http_method, http_uri, ACRCLOUD_ACCESS_KEY,
            data_type, signature_version, timestamp,
        ])
        signature = base64.b64encode(
            hmac.new(
                ACRCLOUD_ACCESS_SECRET.encode("ascii"),
                string_to_sign.encode("ascii"),
                digestmod=hashlib.sha1,
            ).digest()
        ).decode("ascii")

        resp = http_requests.post(
            f"https://{host}{http_uri}",
            files={"sample": ("hum.wav", sample, "audio/wav")},
            data={
                "access_key": ACRCLOUD_ACCESS_KEY,
                "sample_bytes": str(len(sample)),
                "timestamp": timestamp,
                "signature": signature,
                "data_type": data_type,
                "signature_version": signature_version,
            },
            timeout=20,
        )
        resp.raise_for_status()
        # ACRCloud sends UTF-8 without declaring a charset; requests then
        # falls back to Latin-1 and mangles accents/non-Latin titles.
        resp.encoding = "utf-8"
        result = resp.json()
    except Exception as e:
        logger.warning(f"Hum: identify request failed: {e}")
        return jsonify({"error": "Hum search is unavailable right now. Try again."}), 502
    finally:
        for p in (raw_path, wav_path):
            try:
                if os.path.exists(p):
                    os.unlink(p)
            except Exception:
                pass

    status = result.get("status") or {}
    code = status.get("code")
    metadata = result.get("metadata") or {}
    # Always logged: the first live test tells us exactly where ACRCloud
    # puts humming results, instead of trusting an assumption.
    logger.info(
        f"Hum: ACRCloud status={code} msg={status.get('msg')!r} "
        f"metadata_keys={list(metadata.keys())}"
    )
    if code != 0:
        # Non-zero = no match or an ACRCloud-side error; the log line says which.
        return jsonify({"matches": []})

    candidates = metadata.get("humming") or metadata.get("music") or []
    matches, seen = [], set()
    for c in candidates:
        title = (c.get("title") or "").strip()
        artist = ", ".join(
            a.get("name", "") for a in (c.get("artists") or []) if a.get("name")
        )
        if not title:
            continue
        key = (title.lower(), artist.lower())
        if key in seen:
            continue
        seen.add(key)
        matches.append({"title": title, "artist": artist or "Unknown", "score": c.get("score")})
        if len(matches) >= 5:
            break

    # Swap to the most popular version, then de-duplicate: a remix and the
    # original often both resolve to the same canonical track.
    resolved, resolved_seen = [], set()
    for m in matches:
        canon = _canonical_version(m.get("title", ""), m.get("artist", ""))
        if canon:
            logger.info(f"Hum: {m.get('title')!r} / {m.get('artist')!r} -> {canon['title']!r} / {canon['artist']!r}")
            m = {**m, **canon}
        key = (m.get("title", "").lower(), m.get("artist", "").lower())
        if key in resolved_seen:
            continue
        resolved_seen.add(key)
        resolved.append(m)

    return jsonify({"matches": resolved})


@app.route("/analyze", methods=["POST", "OPTIONS"])
def analyze():
    """
    Phase 5 MAE pipeline:
    1. Resolve song_critique_mode (backward-compat fallback to legacy `style`)
    2. Derive scoring mode from critique mode
    3. Hash upload + Gate 1 duplicate detection (Phase 5)
    4. FFmpeg audio extraction → Librosa analysis
    5. Reference comparison (Cover Band / New Cover only)
    6. Scoring + Whisper (vocals only)
    7. Visual analysis: presence (vocals) or technique (instrument-only) —
       skipped entirely for audio-only submissions (Phase 5 toggle)
    8. Claude feedback
    9. Save submission (with file_hash / leaderboard_eligible / visual_kind)

    Auth behavior:
    - No Authorization header: anonymous, writes to `performances` only
    - Valid JWT: authenticated, writes to both `performances` and `submissions`
    - Invalid JWT: 401 (no silent fallback to anonymous)
    """
    if request.method == "OPTIONS":
        return '', 200
    
    # Verify JWT if provided (optional auth)
    auth_header = request.headers.get("Authorization", "")
    user_id, user_email, auth_error = verify_supabase_jwt(auth_header)
    if auth_header and auth_error:
        return jsonify({"error": f"Authentication failed: {auth_error}"}), 401
    if REQUIRE_LOGIN and not user_id:
        return jsonify({"error": "Please sign in to submit a performance."}), 401
    
    if "file" not in request.files:
        return jsonify({"error": "No file uploaded"}), 400

    # ─── Phase 4.5: resolve mode + audio-only flag up front ─────────
    song_critique_mode = resolve_song_critique_mode(request.form)
    mode_config = SONG_CRITIQUE_MODE_MAP[song_critique_mode]
    ref_mode = mode_config["scoring_mode"]
    reference_weighting_db = mode_config["reference_weighting"]

    audio_only = parse_audio_only_flag(request.form)

    logger.info(
        f"Submission: critique_mode={song_critique_mode}, "
        f"scoring_mode={ref_mode}, audio_only={audio_only}, user_id={user_id}"
    )
    
    file = request.files["file"]
    with tempfile.NamedTemporaryFile(suffix=".upload", delete=False) as tmp:
        file.save(tmp.name)
        input_path = tmp.name
    
    temp_files = [input_path]

    # ─── Phase 5 Gate 1: hash + duplicate detection ──────────────────
    # Hash every upload. Duplicate = same hash AND same declared skill level.
    # Duplicates still get full feedback; they're only leaderboard-ineligible.
    file_hash = None
    is_duplicate = False
    try:
        file_hash = compute_file_hash(input_path)
        skill_level_early = request.form.get("skill_level", "Intermediate")
        is_duplicate = check_duplicate_submission(file_hash, skill_level_early, user_id)
        if is_duplicate:
            logger.info(f"Gate 1: duplicate detected (hash={file_hash[:12]}..., skill={skill_level_early})")
            log_rejection(
                account_id=user_id,
                reason="duplicate_hash_and_skill",
                song_title=request.form.get("song_title", ""),
                song_artist=request.form.get("song_artist", ""),
                file_hash=file_hash,
                skill_level=skill_level_early,
            )
    except Exception as e:
        logger.warning(f"Gate 1 hashing failed (continuing without): {e}")

    # ─── Phase 8: identical re-upload returns the stored result ─────────
    # Same user + same file + same skill level, mode, instrument and song:
    # nothing that drives the analysis changed, so return the saved result
    # instead of re-running it. Same video -> word-for-word same feedback,
    # zero API cost. Only scoring v2 rows are reused. Any problem here
    # falls through to the full pipeline.
    _fp_t = time.time()
    _fp_t = time.time()
    audio_fp = compute_audio_fingerprint(input_path)
    logger.info(f"Upload: {os.path.getsize(input_path) / 1e6:.1f} MB, fingerprint {time.time() - _fp_t:.1f}s")
    logger.info(f"Upload: {os.path.getsize(input_path) / 1e6:.1f} MB, fingerprint {time.time() - _fp_t:.1f}s")
    if user_id and file_hash and SUPABASE_URL and SUPABASE_SERVICE_KEY:
        try:
            _song_id = upsert_song(request.form.get("song_title", ""), request.form.get("song_artist", ""))
            _inst = request.form.get("instrument", "")
            _genre = request.form.get("genre") or ""
            _env = request.form.get("environment", "Bedroom Tape") or ""
            _choices = (request.form.get("creative_choices")
                        or request.form.get("intentional_choices") or "")
            _params = {
                "user_id": f"eq.{user_id}",
                "skill_level": f"eq.{skill_level_early}",
                "style": f"eq.{song_critique_mode}",
                "song_id": f"eq.{_song_id}",
                "instrument": f"eq.{_inst}" if _inst else "is.null",
                # Genre, environment and creative choices change the feedback,
                # so a reuse must match them too.
                "genre": f"eq.{_genre}" if _genre else "is.null",
                "environment": f"eq.{_env}" if _env else "is.null",
                "intentional_choices": f"eq.{_choices}" if _choices else "is.null",
                "status": "eq.completed",
                "scores->>scoring_version": "eq.2",
                "select": "id,style,stems,performance_analysis,scores,feedback,visual_analysis,visual_kind,file_hash,audio_fp",
                "order": "created_at.desc",
                "limit": "10",
            }
            _r = http_requests.get(f"{SUPABASE_URL}/rest/v1/submissions",
                                   headers=_supabase_headers(), params=_params, timeout=10)
            _r.raise_for_status()
            _rows = _r.json() or []
            _prev, _why = None, ""
            for _row in _rows:
                if not (_row.get("feedback") and _row.get("scores")):
                    continue
                if _row.get("file_hash") == file_hash:
                    _prev, _why = _row, "identical file"
                    break
                if audio_fp and _row.get("audio_fp"):
                    _sim = fingerprint_similarity(audio_fp, _row["audio_fp"])
                    logger.info(f"Reuse: fingerprint similarity {_sim:.3f} vs submission {_row['id']}")
                    if _sim >= SAME_PERFORMANCE_SIM:
                        _prev, _why = _row, f"same performance (similarity {_sim:.2f})"
                        break
            if _prev:
                logger.info(f"Reuse: {_why}, returning stored submission {_prev['id']}")
                try:
                    os.unlink(input_path)
                except Exception:
                    pass
                return jsonify({
                    "status": "ok",
                    "submission_id": _prev["id"],
                    "song_critique_mode": _prev.get("style"),
                    "audio_only": _prev.get("visual_kind") is None,
                    "leaderboard_eligible": False,
                    "pipeline_timing": {"total_seconds": 0, "reused": True},
                    "stems": _prev.get("stems") or {},
                    "analysis": _prev.get("performance_analysis"),
                    "scores": _prev.get("scores"),
                    "reference": None,
                    "visual_analysis": _prev.get("visual_analysis"),
                    "feedback": _prev.get("feedback"),
                    "reused_result": True,
                })
        except Exception as e:
            logger.warning(f"Reuse lookup failed (running full analysis): {e}")
    
    try:
        t0 = time.time()
        
        logger.info("Step 1: Extracting audio with FFmpeg (max 60s)...")
        wav_path = extract_audio(input_path, sr=44100, mono=False, max_duration=60)
        temp_files.append(wav_path)
        t1 = time.time()
        
        solo_performance = request.form.get("solo_performance", "true").lower() in ("true", "1", "yes")
        
        vocals_url = None
        bass_url = None
        drums_url = None
        other_url = None
        guitar_url = None
        demucs_time = 0
        
        if solo_performance:
            logger.info("Step 2: Solo performance - skipping Demucs, analyzing raw audio...")
            
            analysis_wav = wav_path + ".analysis.wav"
            temp_files.append(analysis_wav)
            subprocess.run(
                ["ffmpeg", "-i", wav_path, "-ar", "22050", "-ac", "1", "-y", analysis_wav],
                capture_output=True, text=True, timeout=30
            )
            t2 = time.time()
        else:
            logger.info("Step 2: Uploading to Replicate Demucs...")
            audio_url = upload_for_replicate(wav_path)
            stems_output, demucs_time = separate_stems_replicate(audio_url)
            t2 = time.time()
            
            logger.info(f"Step 3: Demucs output: {stems_output}")
            
            vocals_url = stems_output.get("vocals") if isinstance(stems_output, dict) else None
            bass_url = stems_output.get("bass") if isinstance(stems_output, dict) else None
            drums_url = stems_output.get("drums") if isinstance(stems_output, dict) else None
            other_url = stems_output.get("other") if isinstance(stems_output, dict) else None
            guitar_url = stems_output.get("guitar") if isinstance(stems_output, dict) else None
            
            instrument_url = other_url
            if not instrument_url:
                return jsonify({
                    "error": "Could not identify instrument stem from Demucs output",
                    "demucs_output": str(stems_output),
                }), 500
            
            logger.info("Step 4: Downloading instrument stem for Librosa analysis...")
            stem_path = tempfile.mktemp(suffix=".wav")
            temp_files.append(stem_path)
            download_stem(instrument_url, stem_path)
            
            analysis_wav = stem_path + ".analysis.wav"
            temp_files.append(analysis_wav)
            subprocess.run(
                ["ffmpeg", "-i", stem_path, "-ar", "22050", "-ac", "1", "-y", analysis_wav],
                capture_output=True, text=True, timeout=30
            )
        
        logger.info("Step 5: Running Librosa analysis...")
        metrics = analyze_stem(analysis_wav)
        gc.collect()
        t3 = time.time()

        # Input sanity gate (Phase 5.5): reject unusable audio BEFORE the paid
        # calls (visual, Whisper, Claude). Deliberately narrow — this catches
        # silence, dead mics and corrupt/truncated files only. It is NOT a
        # quality gate; bedroom recordings must pass. Reference: a real bedroom
        # guitar+vocal take measured avg_rms 0.0159, ~16x above this floor.
        # Fails open: if a metric is missing, the pipeline continues.
        _rms = metrics.get("avg_rms")
        _dur = metrics.get("duration_seconds")

        if isinstance(_dur, (int, float)) and _dur < 3.0:
            logger.info(f"Input check: rejected — duration {_dur}s below 3s minimum")
            return jsonify({
                "error": "This clip is too short to analyze. Upload at least 3 seconds of audio.",
                "reason": "duration_too_short",
            }), 400

        if isinstance(_rms, (int, float)) and _rms < 0.001:
            logger.info(f"Input check: rejected — avg_rms {_rms} below 0.001 (silent/dead mic)")
            return jsonify({
                "error": "We couldn't hear anything in this recording. Check that your mic was on and the audio isn't muted, then try again.",
                "reason": "no_audio_detected",
            }), 400

        logger.info(f"Input check: passed (avg_rms={_rms}, duration={_dur})")
        
        # ─── Step 6: Reference comparison ───────────────────────────
        logger.info(f"Step 6: Resolving reference (critique_mode={song_critique_mode})...")
        from scoring import calculate_scores
        
        song_title = request.form.get("song_title", "")
        song_artist = request.form.get("song_artist", "")
        # Exact Deezer track picked in the dropdown (digits only, else ignored).
        song_deezer_id = (request.form.get("song_deezer_id") or "").strip()
        song_deezer_id = song_deezer_id if song_deezer_id.isdigit() else None

        reference_analysis = None
        reference_track = None

        if song_critique_mode == "Original Track Mode":
            if "reference_file" in request.files:
                logger.info("Original Track Mode — using user-uploaded reference for context only")
                ref_file = request.files["reference_file"]
                ref_path = tempfile.mktemp(suffix=".upload_ref")
                ref_file.save(ref_path)
                temp_files.append(ref_path)

                ref_wav = ref_path + ".wav"
                temp_files.append(ref_wav)
                subprocess.run(
                    ["ffmpeg", "-i", ref_path, "-ar", "22050", "-ac", "1", "-y", ref_wav],
                    capture_output=True, text=True, timeout=30,
                )
                reference_analysis = analyze_stem(ref_wav, lightweight=True)
                gc.collect()
                reference_track = {"title": song_title, "artist": song_artist, "source": "user_upload"}
            else:
                logger.info("Original Track Mode — no reference uploaded, scoring purely on internal consistency")
        elif ref_mode == "strict" and song_title:
            if "reference_file" in request.files:
                logger.info("Using user-uploaded reference track...")
                ref_file = request.files["reference_file"]
                ref_path = tempfile.mktemp(suffix=".upload_ref")
                ref_file.save(ref_path)
                temp_files.append(ref_path)
                
                ref_wav = ref_path + ".wav"
                temp_files.append(ref_wav)
                subprocess.run(
                    ["ffmpeg", "-i", ref_path, "-ar", "22050", "-ac", "1", "-y", ref_wav],
                    capture_output=True, text=True, timeout=30,
                )
                reference_analysis = analyze_stem(ref_wav, lightweight=True)
                gc.collect()
                reference_track = {"title": song_title, "artist": song_artist, "source": "user_upload"}
            else:
                cached = get_cached_reference(song_title, song_artist, song_deezer_id)
                if cached:
                    reference_analysis = cached
                    reference_track = {"title": song_title, "artist": song_artist, "source": "cache"}
                else:
                    logger.info("Fetching Deezer reference for strict mode scoring...")
                    deezer_ref = fetch_deezer_reference(song_title, song_artist, song_deezer_id)
                    if deezer_ref:
                        reference_analysis = deezer_ref["analysis"]
                        reference_track = deezer_ref["track"]
                        cache_song_reference(reference_track, reference_analysis)
                    else:
                        logger.info("No Deezer reference found, falling back to creative mode")
                        ref_mode = "creative"
        elif ref_mode == "creative" and song_title:
            cached = get_cached_reference(song_title, song_artist, song_deezer_id)
            if cached:
                reference_analysis = cached
                reference_track = {"title": song_title, "artist": song_artist, "source": "cache"}
            else:
                logger.info("Fetching Deezer reference for New Cover context...")
                deezer_ref = fetch_deezer_reference(song_title, song_artist, song_deezer_id)
                if deezer_ref:
                    reference_analysis = deezer_ref["analysis"]
                    reference_track = deezer_ref["track"]
                    cache_song_reference(reference_track, reference_analysis)

        skill_level = request.form.get("skill_level", "Intermediate")
        scores = calculate_scores(metrics, reference_analysis=reference_analysis, mode=ref_mode, skill_level=skill_level)
        t4 = time.time()
        
        # ─── Step 7: Visual analysis (Phase 5 toggle) ───────────────
        # Skipped entirely for audio-only submissions.
        # Vocals selected → presence analysis (original behavior).
        # No vocals selected → technique-only analysis.
        visual_analysis = None
        instrument = request.form.get("instrument", "")
        visual_kind = None

        if not VISUAL_ANALYSIS_ENABLED:
            logger.info("Step 7: Visual analysis disabled - skipping")
            t_visual = t4
        elif audio_only:
            logger.info("Step 7: Audio-only submission — skipping visual analysis")
            t_visual = t4
        else:
            from visual import analyze_video
            _sings = "vocal" in instrument.lower()
            _plays = any(
                _i in instrument.lower()
                for _i in ("guitar", "piano", "keyboard", "bass", "ukulele", "banjo",
                           "mandolin", "violin", "cello", "harmonica", "saxophone",
                           "trumpet", "brass", "drum", "percussion")
            )

            if DUAL_VISUAL_ENABLED and _sings and _plays:
                # Phase 5.5 item 5: sing-and-play gets BOTH cards. Two separate
                # Vision calls rather than one combined prompt -- the technique
                # card's value is its specificity, and sharing a token budget
                # would dilute both. Costs ~12s and one extra API call.
                visual_kind = "both"
                logger.info("Step 7: Running DUAL visual analysis (presence + technique)...")
                visual_analysis = analyze_video(input_path, instrument=instrument, mode="presence")
                _technique = analyze_video(input_path, instrument=instrument, mode="technique")
                if visual_analysis and _technique:
                    # Nested rather than a new column: the 193 existing rows
                    # simply lack this key and render exactly as before.
                    visual_analysis["secondary_analysis"] = _technique
                    logger.info("Step 7: Dual visual complete (both cards attached)")
                elif _technique and not visual_analysis:
                    # Presence failed, technique succeeded -- ship what we have.
                    visual_analysis = _technique
                    visual_kind = "technique"
                    logger.warning("Step 7: Presence analysis failed, falling back to technique only")
                elif visual_analysis:
                    visual_kind = "presence"
                    logger.warning("Step 7: Technique analysis failed, presence only")
            else:
                visual_kind = "presence"  # Andy: presence card only, for every upload
                logger.info(f"Step 7: Running visual analysis (mode={visual_kind})...")
                visual_analysis = analyze_video(input_path, instrument=instrument, mode=visual_kind)

            t_visual = time.time()

        # ─── Step 7b: Whisper transcription (vocals only) ───────────
        lyrics_transcript = None
        if LOCAL_WHISPER_ENABLED and "vocal" in instrument.lower():
            logger.info(f"Step 7b: Transcribing vocals with local Whisper ({WHISPER_MODEL_NAME})...")
            _tw = time.time()
            lyrics_transcript = transcribe_vocals(analysis_wav)
            logger.info(f"Step 7b: transcript in {time.time() - _tw:.1f}s: {(lyrics_transcript or '')[:100]}")
        
        # ─── Step 8: Claude feedback ─────────────────────────────────
        feedback = None
        from feedback import generate_feedback, ANTHROPIC_API_KEY as _ak
        if _ak:
            logger.info("Step 8: Generating Claude feedback...")
            song_context = {
                "title": song_title or "Unknown",
                "artist": song_artist or "Unknown",
            }
            creative_choices = (
                request.form.get("creative_choices")
                or request.form.get("intentional_choices", "")  # legacy fallback
            )
            artist_context = {
                "skill_level": skill_level,
                "instrument": instrument,
                "capo": request.form.get("capo", "none"),
                "genre": request.form.get("genre", ""),
                "environment": request.form.get("environment", "Bedroom Tape"),
                "creative_choices": creative_choices,
            }
            # --- Phase 5.5: feedback callbacks --------------------------
            # song_id is otherwise resolved at Step 9; upsert_song is
            # idempotent (lookup-then-insert), so calling it here is safe.
            progress_context = None
            _cb_song_id = upsert_song(song_title, song_artist) if user_id else None
            _prior = get_prior_submissions(user_id, _cb_song_id, limit=100, exclude_hash=file_hash) if (_cb_song_id and CALLBACKS_ENABLED) else []
            # Phase 8: only genuine, comparable takes count as history.
            _comparable = []
            for _row in _prior:
                _s = _row.get("scores") or {}
                if isinstance(_s, str):
                    try:
                        _s = json.loads(_s)
                    except Exception:
                        _s = {}
                if _row.get("skill_level") != skill_level or _row.get("style") != song_critique_mode:
                    continue
                if _s.get("scoring_version") != 2:
                    continue
                if audio_fp and _row.get("audio_fp"):
                    _sim = fingerprint_similarity(audio_fp, _row["audio_fp"])
                    if _sim >= SAME_PERFORMANCE_SIM:
                        logger.info(f"Callbacks: skipping same performance (similarity {_sim:.2f})")
                        continue
                _comparable.append((_row, _s))
            logger.info(f"Callbacks: {len(_comparable)} comparable take(s) of {len(_prior)} prior for this user+song")
            if _comparable:
                def _verdicts(_ref):
                    _out = {}
                    for _k, _label in (("pitch_accuracy", "pitch"), ("timing_consistency", "timing"),
                                       ("chord_accuracy", "chords")):
                        _now, _was = scores.get(_k), _ref.get(_k)
                        if _now is None or _was is None:
                            continue
                        _d = round(_now - _was, 3)
                        _out[_label] = {
                            "previous": _was, "now": _now, "change": _d,
                            "verdict": ("IMPROVED" if _d >= PROGRESS_THRESHOLD
                                        else "DECLINED" if _d <= -PROGRESS_THRESHOLD else "STEADY"),
                        }
                    return _out

                # _comparable is newest first: [0] = last take, [-1] = first take.
                _last_row, _last = _comparable[0]
                _first_row, _first = _comparable[-1]
                _changes = _verdicts(_last)
                _since_first = _verdicts(_first) if len(_comparable) > 1 else None
                logger.info(f"Callbacks: take {len(_comparable) + 1}; vs last {_changes}; vs first {_since_first}")
                progress_context = {
                    "previous_submissions": len(_comparable),
                    "previous_scores": {
                        "take_number": len(_comparable) + 1,
                        "last_comparable_take": (_last_row.get("created_at") or "")[:10],
                        "measured_changes": _changes,
                        "first_comparable_take": (_first_row.get("created_at") or "")[:10],
                        "changes_since_first_take": _since_first,
                    },
                    "current_skill_level": skill_level,
                }

            feedback = generate_feedback(
                scores=scores,
                analysis=metrics,
                song_context=song_context,
                artist_context=artist_context,
                song_critique_mode=song_critique_mode,
                progress_context=progress_context,
                visual_analysis=visual_analysis,
                lyrics_transcript=lyrics_transcript,
            )
        # Andy: no timestamps before 0:05. Safety net in case the model still
        # produces one: clears the badge (the prompt rules cover the text).
        if isinstance(feedback, dict):
            for _sec in ("what_worked", "needs_improvement"):
                for _item in feedback.get(_sec) or []:
                    _ts = str(_item.get("timestamp") or "")
                    try:
                        _m, _s = _ts.split(":")
                        if int(_m) * 60 + int(_s) < 5:
                            _item["timestamp"] = None
                    except ValueError:
                        pass
        t5 = time.time()
        
        # ─── Step 9: Save submission ─────────────────────────────────
        submission_id = None
        try:
            from datetime import datetime, timezone
            submission_data = {
                "user_id": user_id,
                "submitter_name": (user_email.split("@")[0] if user_email else "Anonymous"),
                "song_title": song_title,
                "song_artist": song_artist,
                "skill_level": skill_level,
                "harshness": "Unified",  # Phase 4.5 — persona system removed
                "song_critique_mode": song_critique_mode,
                "genre": request.form.get("genre"),
                "environment": request.form.get("environment", "Bedroom Tape"),
                "creative_choices": creative_choices,
                "reference_weighting": reference_weighting_db,
                "stems": {
                    "vocals": vocals_url, "bass": bass_url,
                    "drums": drums_url, "other": other_url, "guitar": guitar_url,
                },
                "performance_analysis": metrics,
                "scores": scores,
                "feedback": feedback,
                "visual_analysis": visual_analysis,
                "pipeline_timing": {
                    "ffmpeg": round(t1 - t0, 2), "demucs": round(t2 - t1, 2),
                    "librosa": round(t3 - t2, 2), "scoring": round(t4 - t3, 2),
                    "visual": round(t_visual - t4, 2), "feedback": round(t5 - t_visual, 2),
                    "total": round(t5 - t0, 2),
                },
                "status": "completed",
                "completed_at": datetime.now(timezone.utc).isoformat(),
                # Phase 5 fields
                "file_hash": file_hash,
                "leaderboard_eligible": not is_duplicate,
                "visual_kind": visual_kind,
                # Phase 5.5 fields
                "instrument": instrument or None,
                "audio_fp": audio_fp,
            }
            ensure_display_name(user_id, user_email)
            submission_id = save_submission(submission_data)
        except Exception as e:
            logger.warning(f"Failed to save submission: {e}")
        
        return jsonify({
            "status": "ok",
            "submission_id": submission_id,
            "song_critique_mode": song_critique_mode,
            "audio_only": audio_only,
            "leaderboard_eligible": not is_duplicate,
            "pipeline_timing": {
                "ffmpeg_seconds": round(t1 - t0, 2),
                "demucs_seconds": round(t2 - t1, 2),
                "demucs_predict_seconds": round(demucs_time, 2),
                "librosa_seconds": round(t3 - t2, 2),
                "scoring_seconds": round(t4 - t3, 2),
                "visual_seconds": round(t_visual - t4, 2),
                "feedback_seconds": round(t5 - t_visual, 2),
                "total_seconds": round(t5 - t0, 2),
            },
            "stems": {
                "vocals": vocals_url,
                "bass": bass_url,
                "drums": drums_url,
                "other": other_url,
                "guitar": guitar_url,
            },
            "analysis": metrics,
            "scores": scores,
            "reference": {
                "track": reference_track,
                "key": reference_analysis.get("detected_key") if reference_analysis else None,
                "source": reference_track.get("source", "deezer") if reference_track else None,
            } if reference_track else None,
            "visual_analysis": visual_analysis,
            "feedback": feedback,
        })
    
    except Exception as e:
        logger.exception("analyze failed")
        return jsonify({"error": str(e)}), 500
    finally:
        for f in temp_files:
            try:
                if os.path.exists(f): os.unlink(f)
            except:
                pass


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8080))
    app.run(host="0.0.0.0", port=port)
