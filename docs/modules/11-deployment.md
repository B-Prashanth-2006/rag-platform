# Module 11: Docker and Deployment

## Objective
One command (make up) starts the full system: API and Postgres, with persistent
indexes and uploads, migrations applied automatically, and a documented path to a
local LLM. Runs on macOS Apple Silicon (linux/arm64) and on x86 Linux.

## Scope (may touch)
docker/, docker-compose.yml, .dockerignore, Makefile, .env.example, scripts/ (smoke test),
src/rag/main.py and src/rag/api/deps.py (startup wiring only), src/rag/config.py
(deployment settings only), .github/workflows/ (one docker build job),
tests/unit/api/, docs/deployment.md

## Requirements
1. Dockerfile (multi-stage): builder stage installs dependencies with uv from the
   lockfile; runtime stage is python:3.11-slim, non-root user, no build tools, no tests,
   no .git. Only multi-arch base images. torch must be the CPU build (no CUDA wheels).
   Tesseract is installed in the runtime image for OCR. HEALTHCHECK uses Python (no curl)
   against /health.
2. .dockerignore excludes .venv, .git, data/, eval/corpus/, caches, tests, docs.
3. docker-compose.yml services:
   - postgres: postgres:16, healthcheck, named volume.
   - migrate: one-shot service running alembic upgrade head, depends_on postgres healthy.
   - api: depends_on migrate completed and postgres healthy; env from .env; port 8000;
     named volumes for data/uploads, data/indexes and the Hugging Face cache; healthcheck.
   - Ollama is NOT a compose service on Mac. OLLAMA_BASE_URL defaults to
     http://host.docker.internal:11434; document running Ollama natively. An optional
     compose profile "ollama" may add an Ollama container for Linux or NVIDIA.
4. Startup rebuild: on startup the API restores the vector store from its persisted
   directory and rebuilds the in-memory BM25 index from the chunks table (batched, with a
   log line giving chunk count and duration). A document missing from the vector store
   but present in Postgres is logged as a warning. Test with fakes: a restart simulation
   (new app instance, same stores) still retrieves via BM25.
5. Configuration: every setting from env; DATABASE_URL in compose uses the service
   hostname; secrets never baked into the image; .env.example lists every variable with
   safe placeholders. The placeholder API key is rejected when Settings.app_env == "prod".
6. Makefile targets: build, up (build, start detached, wait for healthy, print API URL),
   down, logs, smoke, clean (down -v, with a warning).
7. Smoke test (scripts/smoke.sh or smoke.py): against the running stack check /health,
   upload a small text file, poll the job until succeeded, run a query and expect a
   well-formed response (a refusal is acceptable when no LLM is reachable), delete the
   document. Exit non-zero on failure.
8. CI: one job that builds the image (no push) with buildx cache and fails if the image
   runs as root. No registry, no secrets.
9. docs/deployment.md: CPU vs GPU notes (Docker on Mac cannot use the Apple GPU), Ollama
   setup, volumes and backups, troubleshooting, honest limitations.

## Acceptance criteria
- docker build succeeds and the image size is reported in the summary.
- make up reaches healthy and make smoke passes; restarting the api container keeps
  documents, indexes and answers working (BM25 included).
- Unit tests (no Docker, no database) cover the startup rebuild logic and the prod-mode
  key check.
- Run exactly: uv run ruff format . && uv run ruff check . && uv run ruff format --check .
  && uv run mypy src tests && uv run pytest

## Constraints
- No new Python dependencies. Do not change existing Protocols, models or repositories.
- Do not weaken existing tests. Write tests first for the Python changes.
- Finish with a summary of design decisions and anything unfinished.
SPEC_EOF 