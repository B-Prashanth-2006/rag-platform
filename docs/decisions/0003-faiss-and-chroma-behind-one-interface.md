# ADR 0003: FAISS and ChromaDB Behind One `VectorStore` Interface

## Context

Local vector search requirements span two different trade-offs: ultra-low-latency in-process indexes (FAISS Flat exact search and HNSW approximate search) versus an embedded persistent database with native metadata filtering (ChromaDB). Binding retrieval or ingestion services directly to either library would lock the codebase into one backend's quirks (for example, FAISS requiring manual `int64` ID mapping and HNSW tombstones, versus ChromaDB's cosine distance convention).

## Decision

Place both backends behind a single `@runtime_checkable` `VectorStore` Protocol (`src/rag/domain/interfaces.py`) selected via `VectorStoreFactory` (`Settings.vector_store_backend` in `{"faiss", "chroma"}`):

- **`FaissVectorStore`** (`src/rag/vectorstore/faiss_store.py`): Uses `faiss-cpu` with inner-product indexes (`IndexFlatIP` / `IndexHNSWFlat`) over L2-normalized embeddings, an explicit UUID-to-`int64` ID map, tombstones + `compact()` for HNSW deletions, over-fetch + post-filtering, and atomic disk persistence (`persist()`).
- **`ChromaVectorStore`** (`src/rag/vectorstore/chroma_store.py`): Uses ChromaDB `PersistentClient` with `cosine` space, converting distances to cosine similarity (`1 - distance`) and pushing metadata filters into `where` clauses.
- **Contract enforcement:** One parametrized contract test suite (`tests/unit/vectorstore/test_contract.py`) verifies identical behavior (upsert semantics, empty search, score ordering, metadata filtering, deletion, persistence) across FAISS-Flat, FAISS-HNSW, and ChromaDB.

## Consequences

- **Pros:** Callers (`PipelineIndexer`, `DenseRetriever`, `DocumentDeleter`) are completely backend-agnostic, and benchmarks can compare recall/latency under identical conditions.
- **Cons:** Maintaining feature parity across both implementations adds surface area (e.g., FAISS metadata filtering and HNSW tombstones), and FAISS file persistence assumes a single writer process.
