ARG BASE_IMAGE=nvidia/cuda:12.4.1-cudnn-runtime-ubuntu22.04
FROM ${BASE_IMAGE}

ARG TORCH_INDEX_URL=https://download.pytorch.org/whl/cu124

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PATH="/opt/venv/bin:${PATH}" \
    MODEL_DIR=/models \
    YOLO_CONFIG_DIR=/models/.config \
    FASTSAM_MODEL=FastSAM-s.pt \
    FASTSAM_DEVICE=auto \
    FASTSAM_IMGSZ=1024 \
    FASTSAM_CONF=0.4 \
    FASTSAM_IOU=0.9 \
    FASTSAM_RETINA_MASKS=true \
    FASTSAM_CACHE_SIZE=4 \
    FASTSAM_SINGLE_MASK_ON_POINT=true \
    LOG_LEVEL=INFO

RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates \
    curl \
    libgl1 \
    libglib2.0-0 \
    python3 \
    python3-pip \
    && rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:0.6 /uv /usr/local/bin/uv

WORKDIR /app

RUN uv venv --python 3.11 /opt/venv

COPY requirements.txt .
RUN uv pip install --no-cache --index-url "${TORCH_INDEX_URL}" torch torchvision && \
    uv pip install --no-cache -r requirements.txt

COPY fastsam_engine.py model.py _wsgi.py ./

RUN mkdir -p /models

EXPOSE 9090

HEALTHCHECK --interval=30s --timeout=10s --start-period=120s --retries=3 \
    CMD sh -c 'u="${ML_SERVER_BASIC_AUTH_USER:-${BASIC_AUTH_USER:-}}"; p="${ML_SERVER_BASIC_AUTH_PASS:-${BASIC_AUTH_PASS:-}}"; if [ -n "$u" ] && [ -n "$p" ]; then curl -fsS -u "$u:$p" http://localhost:9090/health; else curl -fsS http://localhost:9090/health; fi' || exit 1

CMD ["gunicorn", "--preload", "--bind", "0.0.0.0:9090", "--workers", "1", "--threads", "2", "--timeout", "180", "_wsgi:app"]
