"""Unit tests for the regression gate (eval/gate.py).

Tests are written first per project rules.  Gate test cases:
  - baseline config passes the gate
  - degraded Recall@5 (drop > tolerance) fails the gate
  - degraded MRR (drop > tolerance) fails the gate
  - exactly at the tolerance boundary → still passes
  - save/load baseline round-trips correctly
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from rag.evaluation.gate import BaselineMetrics, check_regression, load_baseline, save_baseline

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_baseline(recall5: float = 1.0, mrr: float = 1.0) -> BaselineMetrics:
    return BaselineMetrics(recall_at_5=recall5, mrr=mrr)


def _make_result_metrics(recall5: float, mrr: float) -> dict[str, float]:
    """Minimal metrics dict as check_regression expects."""
    return {"recall_at_5": recall5, "mrr": mrr}


# ---------------------------------------------------------------------------
# check_regression
# ---------------------------------------------------------------------------


def test_gate_passes_when_metrics_match_baseline() -> None:
    baseline = _make_baseline(recall5=1.0, mrr=1.0)
    result = _make_result_metrics(recall5=1.0, mrr=1.0)
    failures = check_regression(result, baseline, tolerance=0.03)
    assert failures == [], f"Expected no failures but got: {failures}"


def test_gate_passes_when_metrics_improve() -> None:
    baseline = _make_baseline(recall5=0.8, mrr=0.7)
    result = _make_result_metrics(recall5=0.9, mrr=0.85)
    failures = check_regression(result, baseline, tolerance=0.03)
    assert failures == []


def test_gate_passes_at_tolerance_boundary() -> None:
    """Drop exactly equal to tolerance is still passing (strict <)."""
    baseline = _make_baseline(recall5=1.0, mrr=1.0)
    result = _make_result_metrics(recall5=0.97, mrr=0.97)
    failures = check_regression(result, baseline, tolerance=0.03)
    assert failures == [], f"Boundary drop (exactly 0.03) should pass; got: {failures}"


def test_gate_fails_when_recall_drops_beyond_tolerance() -> None:
    baseline = _make_baseline(recall5=1.0, mrr=1.0)
    # Drop of 0.04 > tolerance 0.03
    result = _make_result_metrics(recall5=0.96, mrr=1.0)
    failures = check_regression(result, baseline, tolerance=0.03)
    assert len(failures) == 1
    assert "recall_at_5" in failures[0].lower()


def test_gate_fails_when_mrr_drops_beyond_tolerance() -> None:
    baseline = _make_baseline(recall5=1.0, mrr=1.0)
    result = _make_result_metrics(recall5=1.0, mrr=0.95)
    failures = check_regression(result, baseline, tolerance=0.03)
    assert len(failures) == 1
    assert "mrr" in failures[0].lower()


def test_gate_fails_on_both_metrics() -> None:
    baseline = _make_baseline(recall5=0.9, mrr=0.9)
    result = _make_result_metrics(recall5=0.8, mrr=0.8)
    failures = check_regression(result, baseline, tolerance=0.03)
    assert len(failures) == 2


def test_gate_uses_custom_tolerance() -> None:
    baseline = _make_baseline(recall5=1.0, mrr=1.0)
    # Drop of 0.04 passes when tolerance is 0.05
    result = _make_result_metrics(recall5=0.96, mrr=0.97)
    failures = check_regression(result, baseline, tolerance=0.05)
    assert failures == []


def test_gate_fails_with_zero_result_against_nonzero_baseline() -> None:
    baseline = _make_baseline(recall5=0.9, mrr=0.9)
    result = _make_result_metrics(recall5=0.0, mrr=0.0)
    failures = check_regression(result, baseline, tolerance=0.03)
    assert len(failures) == 2


# ---------------------------------------------------------------------------
# save_baseline / load_baseline
# ---------------------------------------------------------------------------


def test_save_and_load_baseline_roundtrip(tmp_path: Path) -> None:
    baseline = _make_baseline(recall5=0.95, mrr=0.88)
    path = tmp_path / "baseline.json"
    save_baseline(baseline, path)

    assert path.exists()
    loaded = load_baseline(path)
    assert loaded.recall_at_5 == pytest.approx(0.95)
    assert loaded.mrr == pytest.approx(0.88)


def test_load_baseline_missing_file_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_baseline(tmp_path / "nonexistent.json")


def test_load_baseline_missing_key_raises(tmp_path: Path) -> None:
    path = tmp_path / "bad.json"
    path.write_text(json.dumps({"recall_at_5": 0.9}))
    with pytest.raises(KeyError):
        load_baseline(path)


def test_save_baseline_creates_parent_dirs(tmp_path: Path) -> None:
    baseline = _make_baseline()
    path = tmp_path / "nested" / "dir" / "baseline.json"
    save_baseline(baseline, path)
    assert path.exists()


# ---------------------------------------------------------------------------
# End-to-end gate test with EvaluationRunner + FakeEmbedder
# ---------------------------------------------------------------------------

_REPO_ROOT = Path(__file__).parents[3]
_FIXTURE_CORPUS = _REPO_ROOT / "eval" / "fixtures" / "corpus"
_FIXTURE_DATASET = _REPO_ROOT / "eval" / "datasets" / "sample.jsonl"
_BASELINE_PATH = _REPO_ROOT / "eval" / "baseline.json"


def _load_fixture_corpus() -> dict[str, str]:
    return {
        p.name: p.read_text(encoding="utf-8")
        for p in sorted(_FIXTURE_CORPUS.iterdir())
        if p.is_file() and not p.name.startswith(".")
    }


def test_end_to_end_baseline_passes_and_degraded_config_fails() -> None:
    """Baseline config (hybrid) passes the committed baseline; degraded config fails."""
    from rag.embeddings.fake import FakeEmbedder
    from rag.evaluation.dataset import load_eval_dataset
    from rag.evaluation.runner import EvaluationConfig, EvaluationRunner

    baseline = load_baseline(_BASELINE_PATH)
    corpus = _load_fixture_corpus()
    dataset = load_eval_dataset(_FIXTURE_DATASET)

    # 1. Baseline config: hybrid retrieval with chunk_size=512, k=5, seed=42
    baseline_cfg = EvaluationConfig(
        retrieval_mode="hybrid",
        use_reranker=False,
        chunk_size=512,
        k=5,
        seed=42,
    )
    baseline_runner = EvaluationRunner(config=baseline_cfg, embedder=FakeEmbedder())
    baseline_runner.index_corpus(corpus)
    baseline_result = baseline_runner.run(dataset)

    baseline_metrics = {
        "recall_at_5": baseline_result.retrieval_metrics.recall_at_k.get(5, 0.0),
        "mrr": baseline_result.retrieval_metrics.mrr,
    }
    assert check_regression(baseline_metrics, baseline, tolerance=0.03) == []

    # 2. Degraded config: tiny chunk_size=4 breaks chunk keys / retrieval quality
    degraded_cfg = EvaluationConfig(
        retrieval_mode="hybrid",
        use_reranker=False,
        chunker_strategy="fixed",
        chunk_size=4,
        chunk_overlap=0,
        k=5,
        seed=42,
    )
    degraded_runner = EvaluationRunner(config=degraded_cfg, embedder=FakeEmbedder())
    degraded_runner.index_corpus(corpus)
    degraded_result = degraded_runner.run(dataset)

    degraded_metrics = {
        "recall_at_5": degraded_result.retrieval_metrics.recall_at_k.get(5, 0.0),
        "mrr": degraded_result.retrieval_metrics.mrr,
    }
    failures = check_regression(degraded_metrics, baseline, tolerance=0.03)
    assert len(failures) >= 1, (
        f"Expected degraded config to fail gate, but got no failures: {degraded_metrics}"
    )
