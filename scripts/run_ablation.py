"""CLI script to run ablation grid benchmarks across configurations."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")

from rag.config import get_settings
from rag.domain.interfaces import Embedder
from rag.embeddings.factory import EmbedderFactory
from rag.embeddings.fake import FakeEmbedder
from rag.evaluation.ablation import run_ablation_grid
from rag.evaluation.dataset import load_eval_dataset


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run RAG ablation grid benchmark")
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
        "--output-dir",
        type=str,
        default="eval/reports",
        help="Directory to write reports",
    )
    parser.add_argument(
        "--report-name",
        type=str,
        default=None,
        help="Base report name (default: ablation_<timestamp>)",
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

    print(
        f"Starting ablation grid over corpus ({corpus_path}) "
        f"and dataset ({len(samples)} samples)..."
    )
    result = run_ablation_grid(
        corpus=corpus_path,
        dataset=samples,
        embedder=embedder,
        output_dir=args.output_dir,
        report_name=args.report_name,
    )

    print("\nAblation Grid Results:\n")
    print(result.to_markdown())
    return 0


if __name__ == "__main__":
    sys.exit(main())
