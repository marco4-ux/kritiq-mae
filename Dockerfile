FROM python:3.11-slim

# Install FFmpeg and libsndfile (for soundfile/librosa)
RUN apt-get update && apt-get install -y ffmpeg libsndfile1 libchromaprint-tools && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Bake the Whisper model into the image so the first upload doesn't download it.
ARG WHISPER_MODEL=small
RUN python -c "from faster_whisper import WhisperModel; WhisperModel('${WHISPER_MODEL}', device='cpu', compute_type='int8')"

COPY . .

ENV PORT=8080
EXPOSE 8080

CMD ["gunicorn", "--bind", "0.0.0.0:8080", "--timeout", "600", "--workers", "1", "--worker-class", "gthread", "--threads", "4", "app:app"]
