# ADR 0004: Refusal Thresholds (Placeholders Pending Calibration)

## Context

A grounded RAG system must refuse to answer when retrieved evidence is missing or too weak, rather than letting the LLM hallucinate. However, similarity scores differ across embedding models, cross-encoder rerankers, and corpora, and the repository currently ships only a small fixture corpus (`eval/fixtures/corpus`) without a calibrated domain evaluation set.

## Decision

Gate generation in `GenerationService._should_refuse` (`src/rag/generation/service.py`) using configurable thresholds in `Settings` (`src/rag/config.py`):

- Always refuse when `retrieval.chunks` is empty (`text = Settings.generation_refusal_text`, `refused = True`, `citations = []`).
- When the top chunk comes from the reranker (`source == "reranked"`), refuse if `score < Settings.min_score_reranked` (default `0.5`).
- When the top chunk comes directly from dense search (`source == "dense"`), refuse if `score < Settings.min_score_dense` (default `0.0`).
- **Placeholder status:** These defaults (`min_score_reranked = 0.5`, `min_score_dense = 0.0`) are explicit **placeholders** until calibrated on a verified domain dataset (with `>= 10%` unanswerable questions) via `scripts/calibrate_thresholds.py` (`make eval-calibrate`).
- Note that when `retrieval_mode = "hybrid"` and `use_reranker = False`, fused RRF chunks carry `source == "fused"`, for which score-based thresholding is skipped (only empty retrieval triggers refusal) because RRF rank scores are not calibrated probabilities.

## Consequences

- **Pros:** Refusal behavior is explicit, testable, and decoupled from model code via `Settings`, and a calibration workflow (`src/rag/evaluation/calibration.py`) is ready once a domain dataset exists.
- **Cons:** Until domain calibration is run (and/or the reranker is enabled), unanswerable queries that still return weak lexical/dense matches will pass through to the LLM rather than being refused pre-generation.
