# Deployment Guide

This guide covers running the RAG Platform stack with Docker Compose on macOS (Apple Silicon `linux/arm64`) and Linux (`linux/amd64` / `linux/arm64`).

## Architecture and Services

`docker-compose.yml` defines three default services plus one optional profile service:

1. **`postgres`** (`postgres:16`, multi-arch)
   - Stores document metadata, chunks, ingestion jobs, and query logs in the `pgdata` named volume.
   - Healthcheck runs `pg_isready`.
2. **`migrate`** (one-shot job using the API image)
   - Runs `alembic upgrade head` once `postgres` is healthy, then exits.
3. **`api`** (multi-stage `python:3.11-slim-bookworm` image)
   - Starts after `postgres` is healthy and `migrate` completes successfully.
   - Runs as non-root `appuser` with CPU-only PyTorch and `tesseract-ocr` for scanned PDF OCR.
   - Restores the persisted vector store from `VECTOR_INDEX_DIR` and rebuilds the in-memory BM25 index from PostgreSQL on startup.
   - Exposes `http://localhost:8000` with a Python `HEALTHCHECK` against `GET /health`.
4. **`ollama`** (optional `ollama` profile)
   - `ollama/ollama:latest` for Linux hosts that want Ollama inside Compose. Not started by default.

## Quickstart

1. **Create your `.env` file** (optional for local dev; Compose has safe dev defaults):
   ```bash
   cp .env.example .env
   ```
2. **Build and start the stack** (waits until `/health` is green and prints the API URL):
   ```bash
   make up
   ```
3. **Run the end-to-end smoke test**:
   ```bash
   make smoke
   ```
4. **Inspect logs or stop the stack**:
   ```bash
   make logs
   make down
   ```
5. **Delete all containers and persistent volumes** (destructive):
   ```bash
   make clean
   ```

## CPU vs. GPU Notes

- **macOS (Apple Silicon):** Docker Desktop runs containers inside a Linux VM and **cannot access the Apple GPU (Metal/MPS)**. Inside Docker, PyTorch falls back to CPU (`resolve_embedding_device` / `resolve_reranker_device`: `cuda` -> `mps` -> `cpu`).
- **Docker image PyTorch build:** `docker/Dockerfile` intentionally installs the **CPU-only PyTorch wheels** from `https://download.pytorch.org/whl/cpu` (no CUDA or NVIDIA packages) to keep the multi-arch image small and portable.
- **Native macOS development:** When running the API or benchmarks directly on macOS via `uv run`, PyTorch detects `mps` automatically for Apple GPU acceleration.
- **Linux with NVIDIA GPUs:** The default Compose API image uses CPU PyTorch. For GPU inference on Linux, run embeddings/LLM natively or build a CUDA-enabled variant.

## Ollama Setup

### macOS (Recommended: Native Ollama)

Do **not** run Ollama in Docker on macOS — Docker cannot access the Apple GPU, so containerized LLM inference will be CPU-bound and slow.

1. Install and start Ollama natively on your Mac (`ollama serve`).
2. Pull your configured model (default `llama3.2`):
   ```bash
   ollama pull llama3.2
   ```
3. The Compose `api` service defaults `OLLAMA_BASE_URL` to `http://host.docker.internal:11434`, reaching your host Ollama directly.

### Linux (Host Ollama or Compose Profile)

- **Host Ollama:** Compose sets `extra_hosts: ["host.docker.internal:host-gateway"]`. Ensure Ollama listens on the host interface (`OLLAMA_HOST=0.0.0.0:11434`) or override `OLLAMA_BASE_URL`.
- **Containerized Ollama (optional profile):**
  ```bash
  docker compose --profile ollama up -d
  docker compose exec ollama ollama pull llama3.2
  ```
  Set `OLLAMA_BASE_URL=http://ollama:11434` in `.env` when using the `ollama` profile.

## Persistent Volumes and Backups

All state lives in Docker **named volumes** (no host bind mounts):

| Volume | Container Path | Contents |
| :--- | :--- | :--- |
| `pgdata` | `/var/lib/postgresql/data` | PostgreSQL database (documents, chunks, jobs, query logs) |
| `uploads_data` | `/app/data/uploads` | Original uploaded files |
| `indexes_data` | `/app/data/indexes` | Persisted FAISS/Chroma index and embedding cache |
| `hf_cache` | `/app/.cache/huggingface` | Cached Hugging Face tokenizer/embedding models |
| `ollama_data` | `/root/.ollama` | Pulled Ollama models (only when `--profile ollama` is used) |

### Restart Resilience

Restarting the `api` container preserves uploaded files, database rows, and vector indexes across restarts. On startup, the API restores the vector index from `indexes_data` and rebuilds the in-memory BM25 index from PostgreSQL `chunks` rows.

### Backups

Back up PostgreSQL logically with `pg_dump`:
```bash
docker compose exec -T postgres pg_dump -U postgres -d rag > backup_$(date +%Y%m%d).sql
```

Back up a named volume (e.g., `indexes_data` or `uploads_data`) using a temporary Alpine container:
```bash
docker run --rm -v rag-platform_indexes_data:/data -v "$(pwd)":/backup alpine \
  tar czf /backup/indexes_backup.tar.gz -C /data .
```

Restore PostgreSQL:
```bash
cat backup_YYYYMMDD.sql | docker compose exec -T postgres psql -U postgres -d rag
```

## Production Configuration

Before deploying with `APP_ENV=prod`:
- Replace `API_KEY=dev-secret-key` and `API_KEYS` with strong random keys. `Settings.validate_production_api_key` raises a validation error and refuses to start if `dev-secret-key` is present when `APP_ENV=prod`.
- Never bake `.env` or secrets into the Docker image (`.dockerignore` excludes `.env` and `.env.*`).
- Place TLS termination and external rate-limiting/auth controls in front of port `8000` (e.g., Caddy, Nginx, or a cloud load balancer).

## Troubleshooting

- **First startup is slow:** The `api` container downloads the default Hugging Face model (`BAAI/bge-small-en-v1.5`) on first use into `hf_cache`. Subsequent starts reuse `hf_cache`.
- **`make smoke` returns 503 on `/v1/query`:** If retrieval finds chunks and Ollama is not running on `OLLAMA_BASE_URL`, `POST /v1/query` returns HTTP `503` (`service_unavailable`). Start Ollama and pull `llama3.2` for full answers, or note that `scripts/smoke.py` accepts `503 service_unavailable` / refusal when no LLM is reachable.
- **Database connection refused during `migrate` or `api` startup:** Compose uses `postgres` as the database hostname inside the container network (`COMPOSE_DATABASE_URL`). If running `alembic` or `uvicorn` natively on the host, `.env` should keep `localhost`.
- **Permission errors on volumes:** `docker/Dockerfile` pre-creates `/app/data/uploads`, `/app/data/indexes`, and `/app/.cache/huggingface` owned by `appuser`. If upgrading from an older root-owned volume, clear volumes with `make clean` or `chown` them to `appuser`.

## Honest Limitations

- **Startup BM25 rebuild:** Because `Bm25Index` is in-memory, startup time scales linearly with the total number of `READY` chunks in PostgreSQL (batched via `STARTUP_REBUILD_BATCH_SIZE`).
- **Single-process vector store:** The default FAISS backend persists files inside `indexes_data` and is designed for a single API container instance, not horizontally scaled multi-writer replicas.
- **CPU inference in Docker on Mac:** Without host GPU passthrough in Docker Desktop, embedding large uploads and running cross-encoder reranking inside the container are slower than native MPS execution.
