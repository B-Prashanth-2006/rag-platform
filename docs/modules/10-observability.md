# Module 10: Observability and Robustness

## Objective
Make the system measurable and resilient: Prometheus metrics, per-stage timing,
graceful failure handling and a small response cache.

## Scope (may touch)
src/rag/observability/, src/rag/api/ (wiring only), src/rag/config.py (settings only),
pyproject.toml (listed deps only), tests/unit/observability/, tests/unit/api/

## Requirements
1. Metrics (observability/metrics.py) using prometheus-client with a dedicated registry
   (no global state leaking between tests): counters for requests (labels method, route
   template, status), errors (label code), refusals; histograms for stage latency (label
   stage: retrieve, rerank, context, generate) and request latency; gauge for indexed
   chunks. Route labels use the route template, never raw paths with ids.
2. GET /metrics in Prometheus text format, protected by the API key unless
   Settings.metrics_public is true.
3. Stage timing: the existing StageTrace latencies are recorded into the histograms by
   the API layer; no changes to GenerationService or retrievers.
4. Response cache (observability/cache.py): in-memory LRU with TTL (Settings.cache_ttl_s,
   cache_max_entries), keyed by (normalized question, k, document filter, index version).
   The index version changes on any upload or delete so stale answers are never served.
   Refused answers are not cached. Streaming requests bypass the cache. A cache hit is
   counted in a metric and flagged in the response.
5. Graceful failures: a corrupt or empty upload ends the job as failed with a short
   message and does not crash the worker; an LLM timeout or outage returns the mapped
   503 or 504 and increments the error counter; an empty index returns a refusal, not a
   500. Each case has a test.
6. Logging: every log line carries request_id; the API key and document text are never
   logged. Add a test that scans captured logs for the key.

## Acceptance criteria
- Unit tests need no database, network or Docker, and use a fresh registry per test.
- Tests: /metrics output contains the expected metric names after a request; route label
  is the template; cache hit, miss, TTL expiry and invalidation on upload and delete;
  refused answers not cached; streaming bypasses cache; each graceful-failure case.
- Run exactly: uv run ruff format . && uv run ruff check . && uv run ruff format --check .
  && uv run mypy src tests && uv run pytest

## Constraints
- Allowed new dependency: prometheus-client. Nothing else.
- Do not change existing Protocols, models, repositories or GenerationService.
- Add to pyproject.toml, never replace entries. Write tests first.
- Finish with a summary of design decisions and anything unfinished.
SPEC_EOF