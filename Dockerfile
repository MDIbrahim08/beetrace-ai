FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HOST=0.0.0.0 \
    PORT=8502

WORKDIR /app

# System dependencies for OpenCV, librosa/soundfile, and video decoding
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    libsndfile1 \
    ffmpeg \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt \
    && pip install --no-cache-dir requests python-dotenv

COPY src ./src
# models/ is gitignored; mount a volume or download weights at runtime if needed
RUN mkdir -p /app/models

EXPOSE 8502

CMD ["python", "-m", "src.web.server"]
