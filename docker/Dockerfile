# Stage 1: Builder
FROM python:3.11-slim-bookworm AS builder

COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy

WORKDIR /app

# Install locked runtime dependencies with CPU-only PyTorch (no CUDA wheels)
COPY pyproject.toml uv.lock README.md ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv venv /app/.venv && \
    uv export --frozen --no-dev --no-hashes --no-emit-project --prune torch -o /tmp/requirements.txt && \
    uv pip install --python /app/.venv/bin/python -r /tmp/requirements.txt && \
    uv pip install --python /app/.venv/bin/python --index-url https://download.pytorch.org/whl/cpu "torch>=2.15.0" && \
    rm -f /tmp/requirements.txt

# Install the application package into the virtual environment
COPY src/ ./src/
RUN --mount=type=cache,target=/root/.cache/uv \
    uv pip install --python /app/.venv/bin/python --no-deps .

# Stage 2: Runtime
FROM python:3.11-slim-bookworm AS runtime

# Install Tesseract OCR for scanned PDF extraction (no build tools)
RUN apt-get update && \
    apt-get install -y --no-install-recommends tesseract-ocr && \
    rm -rf /var/lib/apt/lists/*

RUN groupadd -r appuser && \
    useradd -r -g appuser -d /app -s /sbin/nologin appuser && \
    mkdir -p /app/data/uploads /app/data/indexes /app/.cache/huggingface && \
    chown -R appuser:appuser /app

WORKDIR /app

COPY --from=builder --chown=appuser:appuser /app/.venv /app/.venv
COPY --chown=appuser:appuser alembic.ini ./
COPY --chown=appuser:appuser alembic/ ./alembic/

ENV PATH="/app/.venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    HF_HOME="/app/.cache/huggingface"

USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')" || exit 1

CMD ["uvicorn", "rag.main:create_app", "--factory", "--host", "0.0.0.0", "--port", "8000"]
