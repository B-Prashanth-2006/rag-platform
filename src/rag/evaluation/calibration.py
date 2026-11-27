"""Refusal score threshold calibration and optimization."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any


@dataclass
class CalibrationResult:
    """Outcome of sweeping refusal thresholds over retrieval/reranker scores."""

    mode: str
    recommended_threshold: float
    best_f1: float
    best_precision: float
    best_recall: float
    sweep_table: list[dict[str, Any]]

    def to_markdown(self) -> str:
        """Format the calibration outcome as a Markdown section."""
        lines = [
            f"## Threshold Calibration ({self.mode})",
            "",
            f"- **Recommended Threshold**: `{self.recommended_threshold:.3f}`",
            f"- **Best F1**: `{self.best_f1:.4f}`",
            f"- **Precision at Best F1**: `{self.best_precision:.4f}`",
            f"- **Recall at Best F1**: `{self.best_recall:.4f}`",
            "",
            "| Threshold | Precision | Recall | F1 | TP | FP | FN | TN |",
            "|---|---|---|---|---|---|---|---|",
        ]
        for row in self.sweep_table:
            t = row["threshold"]
            p = row["precision"]
            r = row["recall"]
            f1 = row["f1"]
            tp = row["tp"]
            fp = row["fp"]
            fn = row["fn"]
            tn = row["tn"]
            lines.append(f"| {t:.3f} | {p:.4f} | {r:.4f} | {f1:.4f} | {tp} | {fp} | {fn} | {tn} |")

        return "\n".join(lines)


def calibrate_thresholds(
    samples: Sequence[tuple[float | None, bool]],
    mode: str = "dense",
    candidate_thresholds: Sequence[float] | None = None,
) -> CalibrationResult:
    """Sweep refusal thresholds and select the optimal value maximizing refusal F1.

    A question is correctly refused (True Positive) if it is unanswerable
    (``answerable == False``) and its retrieval score is below threshold or absent
    (``score < threshold`` or ``score is None``).
    """
    if not samples:
        raise ValueError("Samples cannot be empty for threshold calibration.")

    if candidate_thresholds is not None:
        thresholds = sorted(set(candidate_thresholds))
    else:
        observed_scores = [s[0] for s in samples if s[0] is not None]
        if observed_scores:
            min_score = min(observed_scores)
            max_score = max(observed_scores)
            step = max((max_score - min_score) / 20.0, 0.01)
            raw_thresholds = [min_score + i * step for i in range(21)]
            thresholds = sorted({round(t, 4) for t in raw_thresholds})
        else:
            thresholds = [0.1, 0.3, 0.5, 0.7, 0.9]

    sweep_table: list[dict[str, Any]] = []
    best_threshold = thresholds[0]
    best_f1 = -1.0
    best_prec = 0.0
    best_rec = 0.0

    for thresh in thresholds:
        tp = 0  # unanswerable and refused
        fp = 0  # answerable and refused
        fn = 0  # unanswerable and NOT refused
        tn = 0  # answerable and NOT refused

        for score, answerable in samples:
            refused = (score is None) or (score < thresh)
            if not answerable:
                if refused:
                    tp += 1
                else:
                    fn += 1
            else:
                if refused:
                    fp += 1
                else:
                    tn += 1

        precision = tp / float(tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / float(tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (
            (2.0 * precision * recall) / (precision + recall) if (precision + recall) > 0.0 else 0.0
        )

        sweep_table.append(
            {
                "threshold": thresh,
                "precision": precision,
                "recall": recall,
                "f1": f1,
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "tn": tn,
            }
        )

        # Select optimal: higher F1, breaking ties by higher precision then threshold
        if f1 > best_f1 or (abs(f1 - best_f1) < 1e-9 and precision > best_prec):
            best_f1 = f1
            best_threshold = thresh
            best_prec = precision
            best_rec = recall

    return CalibrationResult(
        mode=mode,
        recommended_threshold=best_threshold,
        best_f1=best_f1,
        best_precision=best_prec,
        best_recall=best_rec,
        sweep_table=sweep_table,
    )
