ARG BASE_IMAGE=nvidia/cuda:12.4.1-cudnn-runtime-ubuntu22.04
FROM ${BASE_IMAGE}

ARG ORT_PACKAGE=onnxruntime-gpu

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PATH="/opt/venv/bin:${PATH}" \
    MODEL_REPO=moonbox-dev/sam3.1-onnx \
    MODEL_DIR=/models \
    ORT_DEVICE=cuda \
    GPU_MEM_LIMIT_GB=3.2 \
    ORT_CPU_THREADS=4 \
    EMBEDDING_CACHE_SIZE=8 \
    TEXT_CACHE_SIZE=64 \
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
RUN uv pip install --no-cache -r requirements.txt "${ORT_PACKAGE}"

COPY sam3_engine.py model.py _wsgi.py ./

RUN mkdir -p /models

EXPOSE 9090

HEALTHCHECK --interval=30s --timeout=10s --start-period=120s --retries=3 \
    CMD curl -fsS http://localhost:9090/health || exit 1

CMD ["gunicorn", "--preload", "--bind", "0.0.0.0:9090", "--workers", "1", "--threads", "2", "--timeout", "180", "_wsgi:app"]
