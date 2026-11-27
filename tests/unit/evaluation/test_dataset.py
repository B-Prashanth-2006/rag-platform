"""Unit tests for evaluation dataset loading, saving, and validation."""

from __future__ import annotations

from pathlib import Path

import pytest

from rag.domain.entities import EvalSample
from rag.evaluation.dataset import (
    load_eval_dataset,
    save_eval_dataset,
    validate_eval_dataset,
)


def _sample(sample_id: str, answerable: bool = True) -> EvalSample:
    return EvalSample(
        id=sample_id,
        question=f"Question {sample_id}?",
        reference_answer=f"Answer {sample_id}." if answerable else "I cannot answer this.",
        relevant_chunk_keys=[f"doc.pdf:1:hash{sample_id}"] if answerable else [],
        document="doc.pdf",
        answerable=answerable,
    )


def test_save_and_load_eval_dataset(tmp_path: Path) -> None:
    dataset_file = tmp_path / "test_dataset.jsonl"

    # 10 samples: 9 answerable, 1 unanswerable (10% unanswerable)
    samples = [_sample(str(i), answerable=(i != 9)) for i in range(10)]

    save_eval_dataset(samples, dataset_file)
    assert dataset_file.exists()

    loaded = load_eval_dataset(dataset_file)
    assert len(loaded) == 10
    assert loaded == samples
    assert loaded[9].answerable is False
    assert loaded[9].relevant_chunk_keys == []


def test_validate_eval_dataset_success() -> None:
    # Exactly 10% unanswerable
    samples = [_sample(str(i), answerable=(i != 9)) for i in range(10)]
    # Should not raise
    validate_eval_dataset(samples)

    # 20% unanswerable
    samples2 = [_sample(str(i), answerable=(i < 8)) for i in range(10)]
    validate_eval_dataset(samples2)


def test_validate_eval_dataset_fails_when_unanswerable_below_ten_percent() -> None:
    # 0 unanswerable out of 10 (0% < 10%)
    samples = [_sample(str(i), answerable=True) for i in range(10)]
    with pytest.raises(ValueError, match="At least 10 percent of questions must be unanswerable"):
        validate_eval_dataset(samples)

    # 1 unanswerable out of 20 (5% < 10%)
    samples20 = [_sample(str(i), answerable=(i != 19)) for i in range(20)]
    with pytest.raises(ValueError, match="At least 10 percent of questions must be unanswerable"):
        validate_eval_dataset(samples20)


def test_validate_eval_dataset_empty_fails() -> None:
    with pytest.raises(ValueError, match="Dataset must not be empty"):
        validate_eval_dataset([])


def test_load_eval_dataset_corrupt_line(tmp_path: Path) -> None:
    dataset_file = tmp_path / "corrupt.jsonl"
    dataset_file.write_text("not json\n")
    with pytest.raises(ValueError, match="Invalid JSON on line 1"):
        load_eval_dataset(dataset_file)


def test_load_eval_dataset_missing_key(tmp_path: Path) -> None:
    dataset_file = tmp_path / "missing_key.jsonl"
    # Missing 'question'
    dataset_file.write_text('{"id": "1", "reference_answer": "ans", "document": "d.pdf"}\n')
    with pytest.raises(ValueError, match="Missing required field"):
        load_eval_dataset(dataset_file)
