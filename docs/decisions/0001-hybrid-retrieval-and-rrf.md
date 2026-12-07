# ADR 0001: Hybrid Retrieval and Reciprocal Rank Fusion (RRF)

## Context

Purely semantic (dense) retrieval captures paraphrases and conceptual similarity well, while lexical (BM25) retrieval excels on exact identifiers, acronyms, error codes, and proper nouns. Relying on a single branch drops recall on queries that fall into the other's blind spot. In addition, raw dense cosine similarities (`[-1, 1]`) and unbounded BM25 scores (`[0, ∞)`) sit on incompatible scales, so combining them via raw score sums is brittle and sensitive to corpus statistics.

## Decision

Combine `DenseRetriever` (vector store) and `SparseRetriever` (`Bm25Index`) in `HybridRetriever` (`src/rag/retrieval/hybrid.py`) using **Reciprocal Rank Fusion (RRF)** (`src/rag/retrieval/fusion.py`):

$$\text{score}(d) = \sum_{i} \frac{w_i}{k + \text{rank}_i(d)}$$

- Each branch fetches `candidate_k` (default `50`) candidates, which are fused with `rrf_k = 60` (`Settings.rrf_k`) and truncated to `fusion_k` (default `10`).
- Ties are broken deterministically by `chunk_id` ascending, and fused chunks are tagged `source="fused"`.
- `RetrievalPipeline` (`src/rag/retrieval/pipeline.py`) optionally passes the top candidates through `CrossEncoderReranker` (`use_reranker`, `rerank_candidates=20`) when enabled.

## Consequences

- **Pros:** Rank-based fusion is scale-invariant (no score normalization needed across dense and BM25), deterministic, and captures both semantic and exact-match evidence.
- **Cons:** Both retrieval branches execute on every hybrid query, increasing per-query work compared to single-branch retrieval, and `Bm25Index` must be kept in sync in memory (rebuilt from PostgreSQL on startup). Fused RRF scores are small (`<= 2 / (60 + 1)`) and are not directly comparable to cosine or cross-encoder probabilities.
