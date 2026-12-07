.PHONY: install lint format typecheck test ui build up down logs smoke clean migrate migrate-down migrate-history eval eval-ablation eval-calibrate eval-check build-eval-dataset

install:
	uv sync --all-groups

lint:
	uv run ruff check .
	uv run ruff format --check .

format:
	uv run ruff check --fix .
	uv run ruff format .

typecheck:
	uv run mypy src tests

test:
	uv run pytest

ui:
	uv run --extra ui streamlit run ui/app.py

# ── Docker & deployment ────────────────────────────────────────────────────────

build:
	docker compose build

up:
	docker compose up -d --build --wait --wait-timeout 300
	@echo "API is healthy at http://localhost:8000"

down:
	docker compose down

logs:
	docker compose logs -f

smoke:
	uv run python scripts/smoke.py

clean:
	@echo "WARNING: Stopping stack and deleting all persistent Docker volumes (Postgres, uploads, indexes, HF cache)..."
	docker compose down -v

# ── Alembic helpers ────────────────────────────────────────────────────────────

migrate:
	uv run alembic upgrade head

migrate-down:
	uv run alembic downgrade base

migrate-history:
	uv run alembic history --verbose

# ── Evaluation helpers ─────────────────────────────────────────────────────────

eval:
	uv run python scripts/run_eval.py

eval-ablation:
	uv run python scripts/run_ablation.py

eval-calibrate:
	uv run python scripts/calibrate_thresholds.py

# Regression gate: compare current run against eval/baseline.json.
# Tolerance is configurable: make eval-check TOLERANCE=0.05
TOLERANCE ?= 0.03
eval-check:
	uv run python scripts/eval_check.py \
		--corpus eval/fixtures/corpus \
		--dataset eval/datasets/sample.jsonl \
		--baseline eval/baseline.json \
		--tolerance $(TOLERANCE)

# Generate an unverified candidate dataset (requires --fake-llm for CI / no LLM).
# Example: make build-eval-dataset FAKE_LLM=--fake-llm
FAKE_LLM ?=
build-eval-dataset:
	uv run python scripts/build_eval_dataset.py \
		--corpus eval/fixtures/corpus \
		--output eval/datasets/fixture_unverified.jsonl \
		$(FAKE_LLM)
