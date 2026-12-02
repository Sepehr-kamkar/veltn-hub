FROM python:3.12-slim

LABEL version="1.1.3" \
      org.opencontainers.image.title="Veltn Core" \
      org.opencontainers.image.version="1.1.3"

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONUTF8=1 \
    HOME=/home/omniedge \
    VELTN_ALLOW_REMOTE_BIND=1 \
    VELTN_DATA_DIR=/app/data \
    VELTN_HOST=0.0.0.0 \
    VELTN_PORT=8787

WORKDIR /app

# Install C compiler for Veltn-C SIMD native kernel + basic build tools
RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc \
    libc6-dev \
    curl \
    git \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt ./
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

COPY . .

RUN useradd -m -u 10001 -d /home/omniedge omniedge && \
    mkdir -p /app/data /app/dist /home/omniedge/.cache /home/omniedge/.local && \
    chown -R omniedge:omniedge /app /home/omniedge

USER omniedge

EXPOSE 8787
VOLUME ["/app/data"]

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
  CMD curl -fsS http://127.0.0.1:8787/api/status || exit 1

CMD ["python", "-m", "cli.main", "--host", "0.0.0.0", "--port", "8787"]
