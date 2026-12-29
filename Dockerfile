FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MALLOC_ARENA_MAX=2 \
    OMP_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 \
    LIGHTWEIGHT_MODE=1 \
    HOST=0.0.0.0 \
    PORT=8502

WORKDIR /app

# System dependencies for audio/video decoding and headless OpenCV
RUN apt-get update && apt-get install -y --no-install-recommends \
    libglib2.0-0 \
    libsndfile1 \
    ffmpeg \
    && rm -rf /var/lib/apt/lists/*

# Lightweight CPU-only PyTorch + server-only dependencies (fits Render free tier)
COPY requirements-server.txt ./
RUN pip install --no-cache-dir -r requirements-server.txt

COPY src ./src
RUN mkdir -p /app/models /app/data/samples

EXPOSE 8502

CMD ["python", "-m", "src.web.server"]
