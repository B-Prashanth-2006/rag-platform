# ADR 0002: Synchronous SQLAlchemy 2.0 with psycopg 3

## Context

The platform persists documents, chunks, ingestion jobs, and query logs in PostgreSQL while executing CPU/MPS-bound ML stages (PDF extraction, tokenization, PyTorch embedding inference, FAISS/Chroma search, BM25 scoring, and cross-encoder reranking) inside the same API process. FastAPI executes synchronous (`def`) endpoints in AnyIO's worker threadpool, whereas an async SQLAlchemy stack (`asyncpg` + `AsyncSession`) introduces `greenlet` dependencies, detached-object lifecycle pitfalls, and mismatched sync/async session boundaries across Alembic migrations, CLI scripts, and background tasks.

## Decision

Use **synchronous SQLAlchemy 2.0** with the **`psycopg` (v3) binary driver** (`postgresql+psycopg://...`):

- Module-level `engine` and `SessionLocal` (`expire_on_commit=False`) in `src/rag/db/engine.py` and `src/rag/db/session.py`, configured from `Settings` (`db_pool_size`, `db_max_overflow`).
- Explicit transaction boundaries via the `get_session()` context manager (commit on clean exit, rollback on exception) and FastAPI's `get_db_session` dependency (`src/rag/api/deps.py`).
- All SQLAlchemy ORM usage is isolated inside `src/rag/db/repositories/`, returning plain domain dataclasses (`src/rag/domain/entities.py`).

## Consequences

- **Pros:** One uniform DB layer shared by FastAPI routes, background indexing tasks, Alembic (`alembic/env.py`), and integration tests; explicit transaction control; simpler debugging and mypy strict typing.
- **Cons:** Concurrent DB capacity is bounded by the FastAPI threadpool and SQLAlchemy connection pool (`db_pool_size + db_max_overflow`), rather than single-threaded async I/O multiplexing. Migrating to async later would require updating repository implementations and session wiring, though domain `Protocol` signatures remain insulated.
