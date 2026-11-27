# Production container for serving hebrew-simplify on GPU or CPU.
# Build (CUDA 12.x runtime example):
#   docker build --build-arg USE_GPU=1 -t hebsimp-prod .
# Run:
#   docker run --gpus all -p 8000:8000 \
#     -v "$PWD/models:/app/models:ro" \
#     -v "$PWD/data:/app/data" \
#     -e HEBSIMP_API_KEY="change-me" \
#     hebsimp-prod

FROM nvidia/cuda:12.6.3-runtime-ubuntu22.04

ARG USE_GPU=1
ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    UV_NO_SYNC=1 \
    HOST=0.0.0.0 \
    PORT=8000

RUN apt-get update && apt-get install -y --no-install-recommends \
    python3.11 python3.11-venv curl ca-certificates build-essential \
    && rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv

WORKDIR /app
COPY pyproject.toml uv.lock README.md ./
COPY src ./src
COPY scripts ./scripts
COPY prompts ./prompts
COPY docs ./docs

RUN if [ "$USE_GPU" = "1" ]; then \
      uv sync --no-group cpu --group gpu && \
      uv pip install --no-cache-dir llama-cpp-python \
        --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cu124; \
    else \
      uv sync && \
      uv pip install --no-cache-dir llama-cpp-python; \
    fi

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
  CMD curl -fsS http://127.0.0.1:${PORT}/health || exit 1

CMD ["uv", "run", "python", "scripts/serve.py", "--online"]
