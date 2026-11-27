"""Unit tests for scripts/build_eval_dataset.py.

Uses --fake-llm mode exclusively; no network, no LLM, no Docker required.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

# Path to the fixture corpus bundled with the repo
FIXTURE_CORPUS = Path(__file__).parents[3] / "eval" / "fixtures" / "corpus"
SCRIPT = Path(__file__).parents[3] / "scripts" / "build_eval_dataset.py"


def _run_builder(args: list[str], tmp_path: Path) -> Path:
    """Run the builder script with --fake-llm and return the output JSONL path."""
    out = tmp_path / "out_unverified.jsonl"
    cmd = [
        sys.executable,
        str(SCRIPT),
        "--corpus",
        str(FIXTURE_CORPUS),
        "--output",
        str(out),
        "--fake-llm",
        *args,
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    assert result.returncode == 0, (
        f"Builder script failed:\nstdout: {result.stdout}\nstderr: {result.stderr}"
    )
    return out


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def test_builder_creates_output_file(tmp_path: Path) -> None:
    out = _run_builder([], tmp_path)
    assert out.exists(), "Output JSONL file should be created"


def test_builder_output_is_valid_jsonl(tmp_path: Path) -> None:
    out = _run_builder([], tmp_path)
    lines = _read_jsonl(out)
    assert len(lines) > 0, "Output must contain at least one line"
    for i, data in enumerate(lines):
        assert "id" in data, f"Line {i} missing 'id'"
        assert "question" in data, f"Line {i} missing 'question'"
        assert "reference_answer" in data, f"Line {i} missing 'reference_answer'"
        assert "relevant_chunk_keys" in data, f"Line {i} missing 'relevant_chunk_keys'"
        assert "document" in data, f"Line {i} missing 'document'"
        assert "answerable" in data, f"Line {i} missing 'answerable'"
        assert "verified" in data, f"Line {i} missing 'verified'"
        assert data["verified"] is False, (
            f"Line {i}: 'verified' must be False for unverified output"
        )


def test_builder_unanswerable_ratio_at_least_10_pct(tmp_path: Path) -> None:
    out = _run_builder([], tmp_path)
    lines = _read_jsonl(out)
    unanswerable = sum(1 for d in lines if not d["answerable"])
    ratio = unanswerable / len(lines)
    assert ratio >= 0.10, (
        f"At least 10% of questions must be unanswerable; "
        f"got {unanswerable}/{len(lines)} ({ratio:.1%})"
    )


def test_builder_chunk_keys_are_stable(tmp_path: Path) -> None:
    """Running twice with --fake-llm produces identical chunk keys (deterministic)."""
    out1_dir = tmp_path / "run1"
    out1_dir.mkdir()
    out1 = _run_builder([], out1_dir)

    out2_dir = tmp_path / "run2"
    out2_dir.mkdir()
    shutil.copy(out1, out2_dir / "out_unverified.jsonl")  # pre-seed for parity
    out2 = _run_builder([], out2_dir)

    keys1 = sorted(k for d in _read_jsonl(out1) for k in list(d["relevant_chunk_keys"]))
    keys2 = sorted(k for d in _read_jsonl(out2) for k in list(d["relevant_chunk_keys"]))
    assert keys1 == keys2, "Chunk keys must be deterministic across runs"


def test_builder_dataset_passes_schema_validation(tmp_path: Path) -> None:
    """Output passes load_eval_dataset without error (schema-compatible)."""
    from rag.evaluation.dataset import load_eval_dataset

    out = _run_builder([], tmp_path)
    # load_eval_dataset expects the same fields (minus 'verified' which it ignores via extra keys)
    samples = load_eval_dataset(out)
    assert len(samples) > 0


def test_builder_respects_corpus_docs(tmp_path: Path) -> None:
    """Every answerable sample references a document file from the corpus."""
    corpus_docs = {f.name for f in FIXTURE_CORPUS.iterdir() if f.is_file()}
    out = _run_builder([], tmp_path)
    for item in _read_jsonl(out):
        if item["answerable"]:
            assert item["document"] in corpus_docs, (
                f"Sample {item['id']!r} references unknown document: {item['document']!r}"
            )


def test_builder_num_questions_flag(tmp_path: Path) -> None:
    """--num-questions limits the number of answerable questions generated."""
    out = _run_builder(["--num-questions", "2"], tmp_path)
    lines = _read_jsonl(out)
    # Total = num_questions + unanswerable padding; answerable <= 2
    answerable = [d for d in lines if d["answerable"]]
    assert len(answerable) <= 2
