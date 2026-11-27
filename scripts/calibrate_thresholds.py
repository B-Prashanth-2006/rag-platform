"""CLI script to sweep refusal score thresholds and write recommendations to reports."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")

from rag.config import get_settings
from rag.domain.interfaces import Embedder
from rag.embeddings.factory import EmbedderFactory
from rag.embeddings.fake import FakeEmbedder
from rag.evaluation.calibration import calibrate_thresholds
from rag.evaluation.dataset import load_eval_dataset
from rag.evaluation.runner import EvaluationConfig, EvaluationRunner


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Sweep refusal score thresholds")
    parser.add_argument(
        "--dataset",
        type=str,
        default="eval/datasets/sample.jsonl",
        help="Path to evaluation JSONL dataset",
    )
    parser.add_argument(
        "--corpus",
        type=str,
        default="eval/fixtures/corpus",
        help="Path to corpus directory or file",
    )
    parser.add_argument(
        "--mode",
        type=str,
        choices=["dense", "reranked"],
        default="dense",
        help="Score type to calibrate",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="eval/reports",
        help="Directory to write reports",
    )
    parser.add_argument(
        "--fake-embedder",
        action="store_true",
        help="Use FakeEmbedder for fast offline evaluation",
    )
    return parser.parse_args()


def get_eval_embedder(use_fake: bool) -> Embedder:
    if use_fake:
        return FakeEmbedder(dimension=384)
    try:
        settings = get_settings()
        return EmbedderFactory.create(settings)
    except Exception:
        print("Notice: Real embedder initialization failed, falling back to FakeEmbedder.")
        return FakeEmbedder(dimension=384)


def main() -> int:
    args = parse_args()
    dataset_path = Path(args.dataset)
    corpus_path = Path(args.corpus)

    if not dataset_path.exists():
        print(f"Error: Dataset not found at {dataset_path}", file=sys.stderr)
        return 1
    if not corpus_path.exists():
        print(f"Error: Corpus not found at {corpus_path}", file=sys.stderr)
        return 1

    samples = load_eval_dataset(dataset_path)
    embedder = get_eval_embedder(args.fake_embedder)

    use_rerank = args.mode == "reranked"
    config = EvaluationConfig(
        retrieval_mode="dense" if not use_rerank else "hybrid",
        use_reranker=use_rerank,
        k=5,
    )

    runner = EvaluationRunner(config=config, embedder=embedder)
    print(f"Indexing corpus from {corpus_path}...")
    runner.index_corpus(corpus_path)

    print(f"Gathering retrieval scores for {len(samples)} samples...")
    eval_result = runner.run(samples)

    # Collect pairs of (top_score, answerable)
    score_samples: list[tuple[float | None, bool]] = [
        (s["top_score"], bool(s["answerable"])) for s in eval_result.sample_details
    ]

    print(f"Sweeping refusal thresholds for mode '{args.mode}'...")
    calibration = calibrate_thresholds(score_samples, mode=args.mode)

    out_p = Path(args.output_dir)
    out_p.mkdir(parents=True, exist_ok=True)
    base = f"calibration_{args.mode}_{int(time.time())}"

    json_data = {
        "mode": calibration.mode,
        "recommended_threshold": calibration.recommended_threshold,
        "best_f1": calibration.best_f1,
        "best_precision": calibration.best_precision,
        "best_recall": calibration.best_recall,
        "sweep_table": calibration.sweep_table,
    }
    (out_p / f"{base}.json").write_text(json.dumps(json_data, indent=2), encoding="utf-8")
    (out_p / f"{base}.md").write_text(calibration.to_markdown(), encoding="utf-8")

    print(f"Saved calibration report to {out_p / f'{base}.md'}\n")
    print(calibration.to_markdown())
    return 0


if __name__ == "__main__":
    sys.exit(main())
