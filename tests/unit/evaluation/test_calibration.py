"""Unit tests for refusal threshold calibration."""

from __future__ import annotations

import pytest

from rag.evaluation.calibration import CalibrationResult, calibrate_thresholds


def test_calibrate_thresholds_exact_split() -> None:
    # 4 samples: 2 answerable (high scores), 2 unanswerable (low scores)
    # Refusal decision: score < threshold => refused
    # True Positive (TP): unanswerable AND refused
    samples = [
        (0.8, True),  # answerable
        (0.6, True),  # answerable
        (0.4, False),  # unanswerable
        (0.2, False),  # unanswerable
    ]

    result = calibrate_thresholds(
        samples,
        mode="dense",
        candidate_thresholds=[0.1, 0.3, 0.5, 0.7, 0.9],
    )

    assert isinstance(result, CalibrationResult)
    assert result.mode == "dense"
    # At threshold 0.5:
    # 0.8: not refused (TN)
    # 0.6: not refused (TN)
    # 0.4: refused (TP)
    # 0.2: refused (TP)
    # TP=2, FP=0, FN=0, TN=2 => Precision=1.0, Recall=1.0, F1=1.0
    assert result.recommended_threshold == 0.5
    assert result.best_f1 == 1.0
    assert result.best_precision == 1.0
    assert result.best_recall == 1.0


def test_calibrate_thresholds_suboptimal_tradeoffs() -> None:
    samples = [
        (0.9, True),  # answerable
        (0.7, True),  # answerable
        (0.5, False),  # unanswerable
        (0.3, True),  # answerable (low score answerable anomaly)
    ]

    result = calibrate_thresholds(
        samples,
        mode="reranked",
        candidate_thresholds=[0.4, 0.6, 0.8],
    )

    assert result.mode == "reranked"
    assert len(result.sweep_table) == 3
    # Check that each row has threshold, precision, recall, f1, tp, fp, fn, tn
    row = result.sweep_table[0]
    assert "threshold" in row
    assert "precision" in row
    assert "recall" in row
    assert "f1" in row


def test_calibrate_thresholds_handles_none_scores() -> None:
    # None score implies empty retrieval, should always be treated as refused
    samples = [
        (0.8, True),
        (None, False),
        (0.2, False),
    ]

    result = calibrate_thresholds(
        samples,
        mode="dense",
        candidate_thresholds=[0.5],
    )

    assert result.recommended_threshold == 0.5
    assert result.best_recall == 1.0
    assert result.best_precision == 1.0


def test_calibrate_thresholds_empty_raises() -> None:
    with pytest.raises(ValueError, match="cannot be empty"):
        calibrate_thresholds([], mode="dense")


def test_calibrate_thresholds_markdown_rendering() -> None:
    samples = [
        (0.8, True),
        (0.3, False),
    ]
    result = calibrate_thresholds(samples, mode="dense", candidate_thresholds=[0.5])
    md = result.to_markdown()
    assert "Threshold Calibration (dense)" in md
    assert "Recommended Threshold" in md
    assert "| Threshold | Precision | Recall | F1 |" in md
