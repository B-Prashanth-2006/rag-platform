# RAG Platform

A grounded document intelligence platform built in Python with strict `Protocol`-based boundaries, hybrid dense + BM25 retrieval, optional cross-encoder reranking, citation-enforced generation with refusal handling, regression-gated evaluation, and a Streamlit UI backed solely by the FastAPI HTTP API.

<!-- TODO: Replace with a recorded demo GIF showing upload -> indexing -> streaming Q&A -> citation inspection -->
> **Demo GIF (TODO):** _Placeholder — add a screen recording of `make up` + `make ui` (document upload, streaming answer, citation inspection, and debug trace)._

---

## Why It Stands Out

- **Strict layered architecture:** Domain entities and `@runtime_checkable` Protocols live in [`src/rag/domain/`](src/rag/domain/interfaces.py) with zero framework imports; API routes stay thin; SQLAlchemy stays isolated inside [`src/rag/db/repositories/`](src/rag/db/repositories/).
- **Idempotent ingestion & resilient persistence:** SHA-256 content deduplication prevents duplicate indexing, PostgreSQL tracks documents, chunks, jobs, and query logs, and the API restores persisted vector indexes while rebuilding its in-memory BM25 index from PostgreSQL on startup.
- **Scale-invariant hybrid retrieval:** Combines dense vector search (FAISS Flat/HNSW or ChromaDB) and sparse BM25 via Reciprocal Rank Fusion (RRF), with optional `CrossEncoderReranker` support.
- **Grounded answers & explicit failures:** Enforces passage citations, supports Server-Sent Events (SSE) token streaming, refuses when evidence is missing/below threshold, and maps domain errors to structured `{error: {code, message, request_id}}` JSON envelopes.
- **Measured quality & reproducibility:** Includes offline evaluation metrics, a CI regression gate (`eval/baseline.json`), Docker Compose deployment with Alembic auto-migrations, and an offline `MockTransport` test suite.

---

## Architecture

```mermaid
flowchart TB
    UI["Streamlit UI (ui/app.py + ui/client.py)"] -->|HTTP / SSE + X-API-Key| API["FastAPI API (src/rag/api/)"]

    subgraph Ingestion["Ingestion Pipeline"]
        EX["Extractors (PDF+OCR, DOCX, HTML, MD, TXT)"] --> CH["Chunker (Fixed / Structure)"]
        CH --> EM["Embedder (HuggingFace / Cached)"]
    end

    subgraph Retrieval["Query Pipeline"]
        RET["Hybrid Retriever (Dense + BM25 + RRF)"] --> RER["CrossEncoder Reranker (optional)"]
        RER --> CTX["Context Builder + Refusal Gate"]
        CTX --> LLM["LLM Provider (Ollama / OpenAI-compatible)"]
    end

    API -->|BackgroundTasks| Ingestion
    API --> Retrieval

    EM --> VS["VectorStore (FAISS / ChromaDB)"]
    CH --> BM25["Bm25Index (in-memory)"]
    API --> PG[("PostgreSQL 16 (docs, chunks, jobs, query_logs)")]
    VS --> RET
    BM25 --> RET
    PG -->|Startup BM25 rebuild| BM25
```

---

## Quick Start

### Docker Compose Stack (Recommended)

1. Copy the environment template (optional for local dev; Compose ships with safe dev defaults):
   ```bash
   cp .env.example .env
   ```
2. Start PostgreSQL, run Alembic migrations, build/start the API, and wait until `/health` is green:
   ```bash
   make up
   ```
3. Run the end-to-end API smoke test (health, upload, job poll, query, delete):
   ```bash
   make smoke
   ```
4. Start the Streamlit UI in another terminal (connects to `http://localhost:8000` by default):
   ```bash
   make ui
   ```
5. Stop the stack when finished (`make clean` also removes persistent Docker volumes):
   ```bash
   make down
   ```

> [!NOTE]
> On macOS, run Ollama natively (`ollama serve` + `ollama pull llama3.2`) rather than in Docker so Ollama can use the Apple GPU; the Compose `api` service defaults `OLLAMA_BASE_URL` to `http://host.docker.internal:11434`. See [docs/deployment.md](docs/deployment.md) for Linux `--profile ollama` and backup details.

### Native Development & Tests

```bash
make install     # uv sync --all-groups (add --extra ui if launching Streamlit)
make lint        # uv run ruff check . && uv run ruff format --check .
make typecheck   # uv run mypy src tests
make test        # uv run pytest (unit + testcontainers Postgres integration)
```

---

## Configuration

All backend settings are loaded from environment variables or `.env` via [`Settings`](src/rag/config.py); see [`.env.example`](.env.example) for the complete list.

| Variable | Default | Description |
| :--- | :--- | :--- |
| `APP_ENV` | `dev` | Environment name (`prod` rejects placeholder `dev-secret-key`) |
| `DATABASE_URL` | `postgresql+psycopg://postgres:postgres@localhost:5432/rag` | PostgreSQL DSN (Compose overrides host to `postgres`) |
| `API_KEY` / `API_KEYS` | `dev-secret-key` | Accepted `X-API-Key` credentials |
| `MAX_UPLOAD_MB` | `50` | Maximum upload file size in MiB |
| `CHUNKER_STRATEGY` | `fixed` | Chunking strategy (`fixed` or `structure`) |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | `256` / `32` | Chunk window size and overlap in tokens |
| `EMBEDDING_MODEL` | `BAAI/bge-small-en-v1.5` | Hugging Face embedding model (`mps` / `cuda` / `cpu` auto-selected) |
| `VECTOR_STORE_BACKEND` | `faiss` | Vector backend (`faiss` or `chroma`) |
| `FAISS_INDEX_TYPE` | `flat` | FAISS index type (`flat` or `hnsw`) |
| `RETRIEVAL_MODE` | `hybrid` | Retrieval strategy (`hybrid`, `dense`, or `sparse`) |
| `USE_RERANKER` | `false` | Enable `CrossEncoderReranker` (`BAAI/bge-reranker-base`) |
| `RRF_K` | `60` | Reciprocal Rank Fusion smoothing constant |
| `LLM_PROVIDER` | `ollama` | LLM backend (`ollama`, `openai_compatible`, or `fake`) |
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Ollama endpoint (`http://host.docker.internal:11434` in Compose) |
| `OLLAMA_MODEL` | `llama3.2` | Ollama model name |
| `MIN_SCORE_RERANKED` / `MIN_SCORE_DENSE` | `0.5` / `0.0` | Refusal thresholds (placeholders until calibrated) |
| `RAG_API_URL` / `RAG_API_KEY` | `http://localhost:8000` / `dev-secret-key` | Streamlit UI connection defaults (`ui/app.py`) |

---

## API Overview

All `/v1/*` endpoints require the `X-API-Key` header and are rate-limited per key (`RATE_LIMIT_PER_MINUTE`).

| Method & Path | Purpose | Response |
| :--- | :--- | :--- |
| `GET /health` | Public health check | `200 {status, version}` |
| `GET /metrics` | Prometheus text exposition metrics | `200 text/plain` (auth required unless `METRICS_PUBLIC=true`) |
| `POST /v1/documents` | Multipart upload + async indexing job | `202 {job_id, document_id, duplicate}` (`413` too large, `415` unsupported type) |
| `GET /v1/documents` | Paginated document list (`limit`, `offset`, `status`) | `200 {items, total, limit, offset}` |
| `DELETE /v1/documents/{id}` | Delete DB rows, vectors, BM25 entries, and uploaded file | `204` (`404` if missing) |
| `GET /v1/jobs/{id}` | Poll background ingestion job status and timings | `200 {id, document_id, status, error, started_at, finished_at}` |
| `POST /v1/query` | Grounded RAG query (`stream=false` JSON or `stream=true` SSE) | `200 {query_log_id, answer, refused, citations, trace, cached}` or SSE `token`/`citations`/`done`/`error` |
| `POST /v1/feedback` | Record `up` / `down` feedback on a `query_log_id` | `200 {status: "ok"}` |

---

## Evaluation

### Metric Definitions

Implemented in [`src/rag/evaluation/metrics.py`](src/rag/evaluation/metrics.py):

- **Precision@k:** Fraction of top-$k$ retrieved chunks that belong to the ground-truth relevant set.
- **Recall@k:** Fraction of all ground-truth relevant chunks retrieved within the top-$k$.
- **Hit Rate@k:** `1.0` if at least one relevant chunk appears in the top-$k$, else `0.0`.
- **Mean Reciprocal Rank (MRR):** Mean of $1 / \text{rank}$ of the first relevant chunk across queries.
- **nDCG@k:** Normalized Discounted Cumulative Gain at rank cutoff $k$ with binary relevance.
- **Citation Accuracy & Coverage:** Fraction of cited passages that are relevant (`citation_accuracy`) and fraction of relevant passages cited (`citation_coverage`).
- **Refusal Accuracy:** Fraction of queries where `refused == (not answerable)`.

### CI Regression Gate

`make eval-check` runs [`scripts/eval_check.py`](scripts/eval_check.py) on the committed fixture corpus (`eval/fixtures/corpus`, `eval/datasets/sample.jsonl`) using `FakeEmbedder`, failing if `Recall@5` or `MRR` drops by more than `0.03` below [`eval/baseline.json`](eval/baseline.json) (`recall_at_5: 1.0`, `mrr: 1.0`). See [`eval/README.md`](eval/README.md) for dataset curation rules.

### Retrieval & Chunking Ablation

<!-- TODO: Run `make eval-ablation` on a verified domain evaluation dataset with real embeddings and paste the generated comparison table here. -->
> **Ablation Table (TODO):** _Placeholder — run `make eval-ablation` against a verified domain dataset (`eval/datasets/*_verified.jsonl`) and replace this block with the measured comparison table across chunk sizes and retrieval modes (`dense`, `sparse`, `hybrid`, `hybrid + rerank`)._

---

## Benchmarks

### Embedding Throughput (`scripts/benchmark_embeddings.py`)

Measured on Apple Silicon (`mps`, batch size `32`):

| Device | Batch Size | Throughput | p95 Latency |
| :--- | :--- | :--- | :--- |
| `mps` | `32` | `557.5 texts/sec` | `62.64 ms` |

### Vector Store Comparison (`scripts/benchmark_vectorstore.py`)

Measured by running `uv run python scripts/benchmark_vectorstore.py` (`N=20000`, `dim=384`, `queries=200`, `k=10`):

| Dataset | Backend / Index | Build Time (s) | Mean Latency (ms) | p95 Latency (ms) | Recall@10 |
| --- | --- | --- | --- | --- | --- |
| Random Vectors | FAISS-Flat | 0.13 | 0.61 | 0.66 | 100.0% |
| Random Vectors | FAISS-HNSW (efSearch=16) | 1.70 | 0.17 | 0.21 | 16.3% |
| Random Vectors | FAISS-HNSW (efSearch=64) | 1.70 | 0.38 | 0.46 | 42.0% |
| Random Vectors | FAISS-HNSW (efSearch=128) | 1.70 | 0.61 | 0.72 | 61.2% |
| Random Vectors | FAISS-HNSW (efSearch=256) | 1.70 | 1.22 | 1.41 | 81.7% |
| Random Vectors | Chroma (efSearch=64, efConst=64) | 8.56 | 1.70 | 1.89 | 26.2% |
| Clustered Vectors (200 Clusters) | FAISS-Flat | 0.13 | 0.46 | 0.50 | 100.0% |
| Clustered Vectors (200 Clusters) | FAISS-HNSW (efSearch=16) | 0.81 | 0.12 | 0.16 | 96.1% |
| Clustered Vectors (200 Clusters) | FAISS-HNSW (efSearch=64) | 0.81 | 0.19 | 0.27 | 100.0% |
| Clustered Vectors (200 Clusters) | FAISS-HNSW (efSearch=128) | 0.81 | 0.32 | 0.47 | 100.0% |
| Clustered Vectors (200 Clusters) | FAISS-HNSW (efSearch=256) | 0.81 | 0.64 | 0.84 | 100.0% |
| Clustered Vectors (200 Clusters) | Chroma (efSearch=64, efConst=64) | 4.62 | 1.22 | 1.38 | 100.0% |

---

## Design Decisions

Key architectural trade-offs are recorded in [`docs/decisions/`](docs/decisions/):

- [ADR 0001: Hybrid Retrieval and Reciprocal Rank Fusion (RRF)](docs/decisions/0001-hybrid-retrieval-and-rrf.md)
- [ADR 0002: Synchronous SQLAlchemy 2.0 with psycopg 3](docs/decisions/0002-sync-sqlalchemy.md)
- [ADR 0003: FAISS and ChromaDB Behind One `VectorStore` Interface](docs/decisions/0003-faiss-and-chroma-behind-one-interface.md)
- [ADR 0004: Refusal Thresholds (Placeholders Pending Calibration)](docs/decisions/0004-refusal-thresholds.md)
- [ADR 0005: macOS Apple Silicon OpenMP Workaround](docs/decisions/0005-macos-openmp-workaround.md)

---

## Known Limitations

- **Uncalibrated refusal thresholds:** Default `min_score_reranked` (`0.5`) and `min_score_dense` (`0.0`) are placeholders pending domain calibration via `make eval-calibrate`, and fused RRF scores (`source="fused"` when `use_reranker=false`) are not thresholded pre-generation.
- **In-memory BM25 rebuild on startup:** `Bm25Index` is reconstructed from PostgreSQL `chunks` on every API startup, so startup latency grows linearly with indexed chunk count.
- **Single-process FAISS index:** The default FAISS backend persists local index files and assumes a single API writer instance rather than horizontally scaled replicas.
- **CPU inference inside Docker on macOS:** Docker Desktop on Apple Silicon cannot expose Metal/MPS to Linux containers, so in-container PyTorch embeddings and reranking run on CPU (use native execution for `mps`).
- **Streamed SSE trace omission:** `POST /v1/query` with `stream=true` emits `token`, `citations`, `done`, and `error` events without a `trace` object; inspecting per-stage trace latencies in the Streamlit UI triggers a non-streaming query on demand.
