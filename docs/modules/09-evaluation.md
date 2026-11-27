# Module 9: Evaluation

## Objective
Measure retrieval and generation quality reproducibly, compare configurations in an
ablation table, calibrate refusal thresholds, and fail CI on regressions.

## Scope (may touch)
src/rag/evaluation/, src/rag/domain/entities.py (additions only), src/rag/config.py
(evaluation settings only), eval/, scripts/, Makefile (eval targets), .github/workflows/
(one eval job), tests/unit/evaluation/, README.md (results section only)

## Requirements
1. Dataset format (eval/datasets/*.jsonl): {id, question, reference_answer,
   relevant_chunk_keys, document, answerable: bool}. Chunks are identified by a stable
   key (document filename + page + chunk text hash), not random UUIDs, so results survive
   re-ingestion. At least 10 percent of questions are unanswerable.
2. Dataset builder (scripts/build_eval_dataset.py): generates candidate questions from
   chunks with an LLM, writes them to a JSONL file marked "unverified". A separate
   verified file holds the manually checked subset (target 50 or more). Verification is a
   human step, documented in eval/README.md.
3. Retrieval metrics (evaluation/metrics.py, pure functions): Recall@k, Precision@k, MRR,
   nDCG@k, hit rate. Unanswerable questions are excluded from retrieval metrics.
4. Generation metrics: citation accuracy, citation coverage, refusal accuracy (refuses
   unanswerable, answers answerable), faithfulness and answer relevance via an LLM judge
   with a fixed prompt and temperature 0, with documented caveats. Judge calls are
   optional and skipped when no LLM is configured.
5. Runner (evaluation/runner.py): takes a config (retrieval mode, reranker on/off, chunk
   size and overlap, k), builds an isolated in-memory index (FAISS flat on a temp dir,
   in-memory BM25, no Postgres), runs the dataset, records per-stage latency, and writes a
   JSON report plus a markdown table to eval/reports/.
6. Ablation (make eval-ablation): fixed grid of dense only, sparse only, hybrid, hybrid
   plus reranker; chunk sizes 128, 256, 512; structure vs fixed chunker. Output is one
   markdown table: Config, Recall@5, MRR, nDCG@10, p50 and p95 latency, plus faithfulness
   when a judge is available.
7. Threshold calibration: sweep the refusal threshold for reranked and dense scores,
   report precision and recall of refusal, and write recommended values to the report
   (never edit settings automatically).
8. Regression gate: eval/baseline.json stores accepted metrics; make eval-check fails
   when Recall@5 or MRR drops more than a configurable tolerance (default 0.03). A CI job
   runs it on a small committed fixture corpus using FakeEmbedder.

## Acceptance criteria
- Metric functions have hand-computed unit tests, including edge cases (no relevant
  items, k larger than results, ties).
- Runner test on a tiny synthetic corpus with FakeEmbedder produces a deterministic report.
- Gate test: a degraded config fails eval-check, the baseline passes.
- Reports are reproducible: fixed seeds, model and settings versions in the report header.
- Run this exact sequence and it passes: uv run ruff format . && uv run ruff check . &&
  uv run ruff format --check . && uv run mypy src tests && uv run pytest
- Unit tests need no database, network or Docker.

## Constraints
- No new dependencies unless unavoidable; ask first.
- Do not change existing Protocols, models or repositories.
- When editing pyproject.toml, add to existing config; never replace entries.
- Write tests first, then implementation.
- Finish with a summary of design decisions and anything unfinished.
SPEC_EOF