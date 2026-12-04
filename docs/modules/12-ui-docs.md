# Module 12: Demo UI and Documentation

## Objective
A small Streamlit UI that talks only to the HTTP API, plus a README that lets a
stranger understand, run and evaluate the project in ten minutes.

## Scope (may touch)
ui/, pyproject.toml (optional dependency group ui only), Makefile (ui target),
docker-compose.yml (optional ui profile), README.md, docs/ (architecture diagram,
decisions), tests/unit/ui/

## Requirements
1. UI (ui/app.py) uses only the HTTP API (X-API-Key, base URL from env). No imports
   from rag internals.
2. Sidebar: API URL, API key, retrieval options (k, document filter).
3. Upload page: multi-file upload, job progress by polling GET /jobs/{id}, duplicate
   and failure messages.
4. Documents page: table with status, delete button.
5. Chat page: streams tokens from POST /query (stream=true) over SSE, shows numbered
   citations; selecting a citation shows document name, page, section and chunk text;
   thumbs up/down posts to /feedback; refusals are shown clearly.
6. Debug expander: per-stage latency and retrieved chunks from the trace.
7. API client (ui/client.py): plain module with unit tests using httpx.MockTransport:
   SSE parsing (token, citations, done, error), auth header, error mapping.
8. README.md: what it is and why it stands out, architecture diagram (Mermaid), quick
   start (make up, make ui), configuration table, API overview, evaluation section with
   the real ablation table and metric definitions, benchmark tables (embeddings, vector
   store), design decisions (links to ADRs), known limitations, demo GIF placeholder.
9. docs/decisions/: at least 5 short ADRs (hybrid retrieval and RRF, sync SQLAlchemy,
   FAISS plus Chroma behind one interface, refusal thresholds, macOS OpenMP workaround).

## Acceptance criteria
- Client tests need no network. make ui starts the app against a running API.
- Every number in the README comes from a committed report or a command shown.
- Run exactly: uv run ruff format . && uv run ruff check . && uv run ruff format --check .
  && uv run mypy src tests && uv run pytest

## Constraints
- Allowed new dependency: streamlit (optional group). Nothing else.
- Do not change the API or any existing module.
- Write client tests first. Finish with a summary and anything unfinished.
SPEC_EOF