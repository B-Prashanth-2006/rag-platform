"""Regression gate for evaluation metrics.

Pure functions only — no I/O except load/save helpers.

Usage::

    baseline = load_baseline(Path("eval/baseline.json"))
    failures = check_regression(result_metrics, baseline, tolerance=0.03)
    if failures:
        sys.exit("\\n".join(failures))
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass
class BaselineMetrics:
    """Accepted metric thresholds stored in ``eval/baseline.json``."""

    recall_at_5: float
    mrr: float


def check_regression(
    result_metrics: dict[str, float],
    baseline: BaselineMetrics,
    tolerance: float = 0.03,
) -> list[str]:
    """Compare *result_metrics* against *baseline* and return a list of failure messages.

    A metric fails when it drops by more than *tolerance* below the baseline value.
    An empty list means all checks passed.

    Args:
        result_metrics: Mapping of metric name → value from the current run.
                        Required keys: ``"recall_at_5"``, ``"mrr"``.
        baseline:       Accepted metric values loaded from ``eval/baseline.json``.
        tolerance:      Maximum allowed drop before the gate fails (default 0.03).

    Returns:
        List of human-readable failure reasons.  Empty ⟹ pass.
    """
    failures: list[str] = []

    checks: list[tuple[str, float, float]] = [
        ("recall_at_5", result_metrics["recall_at_5"], baseline.recall_at_5),
        ("mrr", result_metrics["mrr"], baseline.mrr),
    ]

    for name, current, accepted in checks:
        drop = accepted - current
        if drop > tolerance + 1e-12:
            failures.append(
                f"REGRESSION: {name} dropped by {drop:.4f} "
                f"(baseline={accepted:.4f}, current={current:.4f}, tolerance={tolerance:.4f})"
            )

    return failures


def load_baseline(path: Path | str) -> BaselineMetrics:
    """Load accepted metrics from a JSON file.

    Args:
        path: Path to the baseline JSON file.

    Returns:
        :class:`BaselineMetrics` populated from the file.

    Raises:
        FileNotFoundError: When *path* does not exist.
        KeyError: When a required key is absent from the file.
    """
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"Baseline file not found: {file_path}")

    data = json.loads(file_path.read_text(encoding="utf-8"))
    return BaselineMetrics(
        recall_at_5=float(data["recall_at_5"]),
        mrr=float(data["mrr"]),
    )


def save_baseline(baseline: BaselineMetrics, path: Path | str) -> None:
    """Persist *baseline* to a JSON file.

    Parent directories are created automatically.

    Args:
        baseline: Metric values to commit.
        path:     Destination JSON path.
    """
    file_path = Path(path)
    file_path.parent.mkdir(parents=True, exist_ok=True)
    file_path.write_text(
        json.dumps(asdict(baseline), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
