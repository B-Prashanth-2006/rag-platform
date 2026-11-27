"""Evaluation dataset loading, persistence, and schema validation."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from rag.domain.entities import EvalSample


def load_eval_dataset(path: Path | str) -> list[EvalSample]:
    """Load an evaluation dataset from a JSONL file."""
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"Evaluation dataset file not found: {file_path}")

    samples: list[EvalSample] = []
    required_keys = {
        "id",
        "question",
        "reference_answer",
        "relevant_chunk_keys",
        "document",
        "answerable",
    }

    with file_path.open("r", encoding="utf-8") as f:
        for line_num, line in enumerate(f, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                data: dict[str, Any] = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON on line {line_num} of {file_path}: {exc}") from exc

            missing = required_keys - set(data.keys())
            if missing:
                raise ValueError(
                    f"Missing required fields {sorted(missing)} on line {line_num} of {file_path}"
                )

            samples.append(
                EvalSample(
                    id=str(data["id"]),
                    question=str(data["question"]),
                    reference_answer=str(data["reference_answer"]),
                    relevant_chunk_keys=list(data["relevant_chunk_keys"]),
                    document=str(data["document"]),
                    answerable=bool(data["answerable"]),
                )
            )

    return samples


def save_eval_dataset(samples: Sequence[EvalSample], path: Path | str) -> None:
    """Persist evaluation samples to a JSONL file."""
    file_path = Path(path)
    file_path.parent.mkdir(parents=True, exist_ok=True)

    with file_path.open("w", encoding="utf-8") as f:
        for sample in samples:
            payload = {
                "id": sample.id,
                "question": sample.question,
                "reference_answer": sample.reference_answer,
                "relevant_chunk_keys": sample.relevant_chunk_keys,
                "document": sample.document,
                "answerable": sample.answerable,
            }
            f.write(json.dumps(payload, ensure_ascii=False) + "\n")


def validate_eval_dataset(samples: Sequence[EvalSample]) -> None:
    """Validate evaluation dataset invariants.

    Invariants:
    1. Must contain at least one sample.
    2. At least 10% of samples must be unanswerable.
    3. Each sample must have non-empty ID and question.
    """
    if not samples:
        raise ValueError("Dataset must not be empty.")

    for sample in samples:
        if not sample.id.strip():
            raise ValueError("Sample id must not be empty.")
        if not sample.question.strip():
            raise ValueError(f"Question for sample {sample.id!r} must not be empty.")

    unanswerable_count = sum(1 for s in samples if not s.answerable)
    unanswerable_ratio = unanswerable_count / float(len(samples))
    if unanswerable_ratio < 0.10:
        raise ValueError(
            f"At least 10 percent of questions must be unanswerable. "
            f"Got {unanswerable_count}/{len(samples)} ({unanswerable_ratio:.1%})."
        )
