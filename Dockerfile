FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PORT=8000 \
    WEB_CONCURRENCY=1

# Install system FFmpeg (fallback/primary alongside imageio-ffmpeg) and curl for healthchecks
RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Create non-root application user
RUN groupadd --system clipflow && useradd --system --gid clipflow --create-home clipflow

WORKDIR /app

COPY requirements.txt ./
RUN pip install --upgrade pip && pip install -r requirements.txt

COPY --chown=clipflow:clipflow app ./app
COPY --chown=clipflow:clipflow scripts ./scripts
COPY --chown=clipflow:clipflow n8n ./n8n
COPY --chown=clipflow:clipflow sample_data ./sample_data
COPY --chown=clipflow:clipflow pyproject.toml LICENSE README.md ./

RUN mkdir -p /app/data/uploads /app/data/clips /app/data/thumbnails /app/data/subtitles /app/data/dlq /app/data/audio_tmp \
    && chown -R clipflow:clipflow /app/data /app/sample_data

USER clipflow

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=10s --start-period=25s --retries=3 \
    CMD curl -fsS "http://127.0.0.1:${PORT:-8000}/health" || exit 1

CMD ["sh", "-c", "exec uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000} --workers ${WEB_CONCURRENCY:-1}"]
