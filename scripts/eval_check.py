"""CLI regression gate: runs the evaluator on the fixture corpus and compares
against the committed baseline (eval/baseline.json).

Exit code 0  → all metrics within tolerance (gate passes).
Exit code 1  → at least one metric regressed beyond tolerance.

Usage::

    uv run python scripts/eval_check.py

    # Custom baseline or tolerance:
    uv run python scripts/eval_check.py \\
        --baseline eval/baseline.json \\
        --tolerance 0.05

    # Full options:
    uv run python scripts/eval_check.py \\
        --corpus eval/fixtures/corpus \\
        --dataset eval/datasets/sample.jsonl \\
        --baseline eval/baseline.json \\
        --tolerance 0.03

Called by ``make eval-check`` and the CI eval job.
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")

_SRC = Path(__file__).parent.parent / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from rag.embeddings.fake import FakeEmbedder  # noqa: E402
from rag.evaluation.dataset import load_eval_dataset  # noqa: E402
from rag.evaluation.gate import check_regression, load_baseline  # noqa: E402
from rag.evaluation.runner import EvaluationConfig, EvaluationRunner  # noqa: E402

logger = logging.getLogger(__name__)


def _load_corpus(corpus_dir: Path) -> dict[str, str]:
    texts: dict[str, str] = {}
    for path in sorted(corpus_dir.iterdir()):
        if path.is_file() and not path.name.startswith("."):
            try:
                texts[path.name] = path.read_text(encoding="utf-8")
            except UnicodeDecodeError:
                logger.warning("Skipping non-UTF-8 file: %s", path.name)
    return texts


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the eval regression gate against a committed baseline."
    )
    parser.add_argument(
        "--corpus",
        type=Path,
        default=Path("eval/fixtures/corpus"),
        help="Corpus directory (default: eval/fixtures/corpus)",
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=Path("eval/datasets/sample.jsonl"),
        help="Evaluation JSONL dataset (default: eval/datasets/sample.jsonl)",
    )
    parser.add_argument(
        "--baseline",
        type=Path,
        default=Path("eval/baseline.json"),
        help="Path to baseline JSON (default: eval/baseline.json)",
    )
    parser.add_argument(
        "--tolerance",
        type=float,
        default=0.03,
        help="Maximum acceptable metric drop (default: 0.03)",
    )
    parser.add_argument(
        "--retrieval-mode",
        type=str,
        default="hybrid",
        choices=["dense", "sparse", "hybrid"],
        help="Retrieval mode (default: hybrid)",
    )
    parser.add_argument(
        "--k",
        type=int,
        default=5,
        help="Retrieval cutoff k (default: 5)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed (default: 42)",
    )
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    args = _parse_args()

    # --- Load baseline ---
    logger.info("Loading baseline from %s ...", args.baseline)
    baseline = load_baseline(args.baseline)
    logger.info("  Baseline: recall_at_5=%.4f  mrr=%.4f", baseline.recall_at_5, baseline.mrr)

    # --- Load dataset ---
    logger.info("Loading evaluation dataset from %s ...", args.dataset)
    dataset = load_eval_dataset(args.dataset)
    logger.info("  %d samples loaded", len(dataset))

    # --- Load corpus ---
    logger.info("Loading corpus from %s ...", args.corpus)
    corpus = _load_corpus(args.corpus)
    if not corpus:
        logger.error("No corpus documents found in %s", args.corpus)
        sys.exit(1)
    logger.info("  %d documents in corpus", len(corpus))

    # --- Run evaluation ---
    logger.info(
        "Running evaluation (mode=%s, k=%d, seed=%d) ...",
        args.retrieval_mode,
        args.k,
        args.seed,
    )
    config = EvaluationConfig(
        retrieval_mode=args.retrieval_mode,
        use_reranker=False,
        chunk_size=512,
        k=args.k,
        seed=args.seed,
    )
    embedder = FakeEmbedder()
    runner = EvaluationRunner(config=config, embedder=embedder)
    runner.index_corpus(corpus)
    result = runner.run(dataset)

    recall5 = result.retrieval_metrics.recall_at_k.get(5, 0.0)
    mrr_val = result.retrieval_metrics.mrr
    logger.info("  Current: recall_at_5=%.4f  mrr=%.4f", recall5, mrr_val)

    # --- Gate check ---
    result_metrics: dict[str, float] = {"recall_at_5": recall5, "mrr": mrr_val}
    failures = check_regression(result_metrics, baseline, tolerance=args.tolerance)

    if failures:
        logger.error("Gate FAILED (tolerance=%.3f):", args.tolerance)
        for msg in failures:
            logger.error("  %s", msg)
        sys.exit(1)
    else:
        logger.info(
            "Gate PASSED — all metrics within tolerance (%.3f) of baseline.", args.tolerance
        )


if __name__ == "__main__":
    main()
