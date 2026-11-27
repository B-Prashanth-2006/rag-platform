"""Unit tests for evaluation ablation grid."""

from __future__ import annotations

from pathlib import Path

import pytest

from rag.domain.entities import EvalSample
from rag.embeddings.fake import FakeEmbedder
from rag.evaluation.ablation import AblationResult, run_ablation_grid
from rag.evaluation.key import make_chunk_key
from rag.evaluation.runner import EvaluationConfig


@pytest.fixture
def small_corpus() -> dict[str, str]:
    return {"textbook.txt": "Neural search combines sparse and dense retrieval for optimal recall."}


@pytest.fixture
def small_dataset(small_corpus: dict[str, str]) -> list[EvalSample]:
    key = make_chunk_key("textbook.txt", None, small_corpus["textbook.txt"])
    return [
        EvalSample(
            id="s1",
            question="What does neural search combine?",
            reference_answer="Sparse and dense retrieval.",
            relevant_chunk_keys=[key],
            document="textbook.txt",
            answerable=True,
        ),
        EvalSample(
            id="s2",
            question="What is the capital of Mars?",
            reference_answer="Mars has no capital.",
            relevant_chunk_keys=[],
            document="textbook.txt",
            answerable=False,
        ),
    ]


def test_run_ablation_grid_minimal(
    small_corpus: dict[str, str],
    small_dataset: list[EvalSample],
    tmp_path: Path,
) -> None:
    embedder = FakeEmbedder(dimension=4)
    custom_grid = [
        EvaluationConfig(
            retrieval_mode="dense",
            chunker_strategy="structure",
            chunk_size=128,
            chunk_overlap=20,
            k=5,
        ),
        EvaluationConfig(
            retrieval_mode="sparse",
            chunker_strategy="fixed",
            chunk_size=128,
            chunk_overlap=20,
            k=5,
        ),
    ]

    result = run_ablation_grid(
        corpus=small_corpus,
        dataset=small_dataset,
        configs=custom_grid,
        embedder=embedder,
        output_dir=tmp_path,
        report_name="test_ablation",
    )

    assert isinstance(result, AblationResult)
    assert len(result.rows) == 2

    # Check markdown table
    md_table = result.to_markdown()
    assert (
        "| Config | Recall@5 | MRR | nDCG@10 | p50 Latency (ms) | p95 Latency (ms) | Faithfulness |"
        in md_table
    )
    assert "dense-structure-128" in md_table
    assert "sparse-fixed-128" in md_table

    # Check written files
    assert (tmp_path / "test_ablation.md").exists()
    assert (tmp_path / "test_ablation.json").exists()
