"""Unit tests for EvaluationRunner with isolated in-memory index."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from rag.domain.entities import EvalSample
from rag.embeddings.fake import FakeEmbedder
from rag.evaluation.key import make_chunk_key
from rag.evaluation.runner import EvaluationConfig, EvaluationResult, EvaluationRunner


@pytest.fixture
def sample_corpus() -> dict[str, str]:
    return {
        "doc1.txt": (
            "Vector databases enable efficient similarity search. "
            "FAISS provides flat and HNSW index implementations for dense vectors."
        ),
        "doc2.txt": (
            "BM25 is a ranking function used by search engines for keyword retrieval. "
            "Sparse retrieval uses inverted indexes and token frequencies."
        ),
    }


@pytest.fixture
def sample_dataset(sample_corpus: dict[str, str]) -> list[EvalSample]:
    # We construct matching keys using make_chunk_key
    # With chunk_size=512, each doc will be page=None (or page=1) chunk
    text1 = sample_corpus["doc1.txt"]
    key1 = make_chunk_key("doc1.txt", None, text1)

    return [
        EvalSample(
            id="q1",
            question="What index implementations does FAISS provide?",
            reference_answer="FAISS provides flat and HNSW index implementations.",
            relevant_chunk_keys=[key1],
            document="doc1.txt",
            answerable=True,
        ),
        EvalSample(
            id="q2",
            question="What is the quantum superposition principle?",
            reference_answer="Not answered in document.",
            relevant_chunk_keys=[],
            document="doc2.txt",
            answerable=False,
        ),
    ]


def test_evaluation_runner_isolated_in_memory_run(
    sample_corpus: dict[str, str],
    sample_dataset: list[EvalSample],
    tmp_path: Path,
) -> None:
    embedder = FakeEmbedder(dimension=4)
    config = EvaluationConfig(
        retrieval_mode="dense",
        use_reranker=False,
        chunker_strategy="structure",
        chunk_size=512,
        chunk_overlap=50,
        k=5,
        seed=42,
    )

    runner = EvaluationRunner(config=config, embedder=embedder)
    runner.index_corpus(sample_corpus)

    result = runner.run(sample_dataset)

    assert isinstance(result, EvaluationResult)
    assert result.config.retrieval_mode == "dense"
    assert result.config.seed == 42

    # Verify retrieval metrics computed
    assert 5 in result.retrieval_metrics.recall_at_k
    assert result.retrieval_metrics.mrr >= 0.0

    # Verify report header
    assert result.report_header["seed"] == 42
    assert "embedder_model" in result.report_header
    assert result.report_header["retrieval_mode"] == "dense"

    # Verify reports can be written
    json_path, md_path = runner.write_report(result, output_dir=tmp_path, base_name="test_report")
    assert json_path.exists()
    assert md_path.exists()

    md_content = md_path.read_text(encoding="utf-8")
    assert "# Evaluation Report" in md_content
    assert "**Seed**: 42" in md_content
    assert "Recall@5" in md_content
    assert "## Latency (ms)" in md_content
    assert "| Stage | p50 | p95 | Mean |" in md_content


def test_evaluation_runner_unanswerable_excluded_from_retrieval_metrics(
    sample_corpus: dict[str, str],
    tmp_path: Path,
) -> None:
    embedder = FakeEmbedder(dimension=4)
    config = EvaluationConfig(retrieval_mode="dense", k=5)
    runner = EvaluationRunner(config=config, embedder=embedder)
    runner.index_corpus(sample_corpus)

    # Only unanswerable sample
    dataset = [
        EvalSample(
            id="unans_1",
            question="Completely irrelevant question?",
            reference_answer="N/A",
            relevant_chunk_keys=[],
            document="doc1.txt",
            answerable=False,
        )
    ]

    result = runner.run(dataset)
    # When no answerable samples exist, retrieval metrics return 0.0 without divide by zero
    assert result.retrieval_metrics.recall_at_k[5] == 0.0
    assert result.retrieval_metrics.mrr == 0.0


def test_evaluation_runner_determinism(
    sample_corpus: dict[str, str],
    sample_dataset: list[EvalSample],
    tmp_path: Path,
) -> None:
    config = EvaluationConfig(
        retrieval_mode="dense",
        use_reranker=False,
        chunker_strategy="structure",
        chunk_size=512,
        chunk_overlap=50,
        k=5,
        seed=42,
    )
    embedder1 = FakeEmbedder(dimension=4)
    embedder2 = FakeEmbedder(dimension=4)

    runner1 = EvaluationRunner(config=config, embedder=embedder1)
    runner1.index_corpus(sample_corpus)
    result1 = runner1.run(sample_dataset)

    runner2 = EvaluationRunner(config=config, embedder=embedder2)
    runner2.index_corpus(sample_corpus)
    result2 = runner2.run(sample_dataset)

    # 1. Assert retrieval metrics are identical
    assert result1.retrieval_metrics == result2.retrieval_metrics

    # 2. Assert generation metrics are identical
    assert result1.generation_metrics == result2.generation_metrics

    # 3. Assert per-query rankings are identical
    assert len(result1.sample_details) == len(result2.sample_details)
    for s1, s2 in zip(result1.sample_details, result2.sample_details, strict=True):
        assert s1["id"] == s2["id"]
        assert s1["retrieved_keys"] == s2["retrieved_keys"]
        assert s1["refused"] == s2["refused"]
        assert s1["top_score"] == s2["top_score"]

    # 4. Compare report content excluding timestamps and latency values
    json_path1, md_path1 = runner1.write_report(
        result1, output_dir=tmp_path / "run1", base_name="rep"
    )
    json_path2, md_path2 = runner2.write_report(
        result2, output_dir=tmp_path / "run2", base_name="rep"
    )

    data1 = json.loads(json_path1.read_text(encoding="utf-8"))
    data2 = json.loads(json_path2.read_text(encoding="utf-8"))
    data1.pop("created_at", None)
    data2.pop("created_at", None)
    data1.pop("latencies_ms", None)
    data2.pop("latencies_ms", None)
    for s in data1.get("sample_details", []):
        s.pop("latency_ms", None)
    for s in data2.get("sample_details", []):
        s.pop("latency_ms", None)
    assert data1 == data2

    def clean_md(md_text: str) -> list[str]:
        cleaned: list[str] = []
        skip_latency = False
        for line in md_text.splitlines():
            if line.startswith("- **Timestamp**:"):
                continue
            if line.startswith("## Latency (ms)"):
                skip_latency = True
                continue
            if skip_latency and line.startswith("## "):
                skip_latency = False
            if skip_latency:
                continue
            cleaned.append(line)
        return cleaned

    assert clean_md(md_path1.read_text(encoding="utf-8")) == clean_md(
        md_path2.read_text(encoding="utf-8")
    )
