"""CLI script to run evaluation benchmark on a dataset and corpus."""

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
from rag.evaluation.dataset import load_eval_dataset
from rag.evaluation.runner import EvaluationConfig, EvaluationRunner


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run RAG evaluation benchmark")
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
        choices=["dense", "sparse", "hybrid"],
        default="hybrid",
        help="Retrieval mode",
    )
    parser.add_argument(
        "--use-reranker",
        action="store_true",
        help="Enable cross-encoder reranker",
    )
    parser.add_argument(
        "--chunker",
        type=str,
        choices=["structure", "fixed"],
        default="structure",
        help="Chunker strategy",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=512,
        help="Chunk size in tokens",
    )
    parser.add_argument(
        "--chunk-overlap",
        type=int,
        default=50,
        help="Chunk overlap in tokens",
    )
    parser.add_argument(
        "--k",
        type=int,
        default=10,
        help="Number of retrieved chunks",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed",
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

    config = EvaluationConfig(
        retrieval_mode=args.mode,
        use_reranker=args.use_reranker,
        chunker_strategy=args.chunker,
        chunk_size=args.chunk_size,
        chunk_overlap=args.chunk_overlap,
        k=args.k,
        seed=args.seed,
    )

    runner = EvaluationRunner(config=config, embedder=embedder)
    print(f"Indexing corpus from {corpus_path}...")
    runner.index_corpus(corpus_path)

    print(f"Running evaluation on {len(samples)} samples...")
    result = runner.run(samples)

    json_path, md_path = runner.write_report(result, output_dir=args.output_dir)
    print(f"Reports saved:\n  - JSON: {json_path}\n  - Markdown: {md_path}\n")
    print(result.to_markdown())
    return 0


if __name__ == "__main__":
    sys.exit(main())
