"""Build an unverified evaluation dataset from a corpus directory.

This script chunks every document in a corpus directory and uses an LLM
(or a deterministic fake in ``--fake-llm`` mode) to generate candidate
evaluation questions.  Every output row is marked ``"verified": false``;
human review is required before promoting rows to a verified dataset.

Usage — fake LLM (tests / CI)::

    uv run python scripts/build_eval_dataset.py \\
        --corpus eval/fixtures/corpus \\
        --output eval/datasets/fixture_unverified.jsonl \\
        --fake-llm

Usage — real LLM::

    uv run python scripts/build_eval_dataset.py \\
        --corpus eval/fixtures/corpus \\
        --output eval/datasets/fixture_unverified.jsonl

See eval/README.md for the manual verification step.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging

# Silence heavy import side-effects before anything else
import os
import sys
import uuid
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")

# ---------------------------------------------------------------------------
# Project imports (after env setup)
# ---------------------------------------------------------------------------
# Insert src/ so the script works both from repo root and via uv run
_SRC = Path(__file__).parent.parent / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from rag.chunking.fixed import FixedWindowChunker  # noqa: E402
from rag.chunking.tokenizer import WhitespaceTokenCounter  # noqa: E402
from rag.domain.entities import ChunkDraft, ExtractedDocument, ExtractedPage  # noqa: E402
from rag.evaluation.key import make_chunk_key  # noqa: E402

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Fake LLM helpers (deterministic, no network)
# ---------------------------------------------------------------------------

_FAKE_QUESTIONS: list[str] = [
    "What does this passage primarily describe?",
    "Which key concept is introduced in this section?",
    "What technique or approach is explained here?",
    "What problem does the described method solve?",
    "What are the main characteristics mentioned?",
    "What outcome or result is discussed in this passage?",
    "Which component or element is highlighted?",
    "How is the described process structured?",
]

_UNANSWERABLE_QUESTIONS: list[str] = [
    "What is the boiling point of tungsten?",
    "Who invented the printing press?",
    "What year did the Berlin Wall fall?",
    "What is the speed of light in vacuum?",
    "How many bones are in the human body?",
    "What is the chemical formula for caffeine?",
    "Who wrote the Iliad?",
    "What is the capital of Mongolia?",
    "What is the half-life of carbon-14?",
    "How deep is the Mariana Trench?",
]


def _fake_question_for_chunk(text: str, index: int) -> str:
    """Pick a deterministic question from the template list."""
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
    slot = int(digest[:4], 16) % len(_FAKE_QUESTIONS)
    return _FAKE_QUESTIONS[(slot + index) % len(_FAKE_QUESTIONS)]


def _fake_answer_for_chunk(text: str) -> str:
    """Generate a minimal synthetic reference answer."""
    snippet = text[:120].rstrip()
    return f"{snippet}..." if len(text) > 120 else text


def _llm_question_for_chunk(text: str, llm: object) -> tuple[str, str]:
    """Call the real LLM to generate a question/answer pair.

    Returns (question, reference_answer).
    """
    from rag.domain.entities import LLMMessage
    from rag.domain.interfaces import LLM

    assert isinstance(llm, LLM)
    prompt = (
        "Given the following passage, write ONE factual question whose answer "
        "can be found verbatim in the passage, then write the answer. "
        'Respond in JSON: {"question": "...", "answer": "..."}\n\n'
        f"PASSAGE:\n{text}"
    )
    messages = [LLMMessage(role="user", content=prompt)]
    raw = llm.generate(messages)
    # Parse JSON from response
    # Strip markdown code blocks if present
    raw = raw.strip()
    if raw.startswith("```"):
        raw = "\n".join(raw.split("\n")[1:])
    if raw.endswith("```"):
        raw = raw[: raw.rfind("```")]
    data = json.loads(raw)
    return str(data["question"]), str(data["answer"])


# ---------------------------------------------------------------------------
# Corpus loading
# ---------------------------------------------------------------------------


def _load_corpus_texts(corpus_dir: Path) -> dict[str, str]:
    """Return {filename: text} for every plain-text file in *corpus_dir*."""
    texts: dict[str, str] = {}
    for path in sorted(corpus_dir.iterdir()):
        if path.is_file() and not path.name.startswith("."):
            try:
                texts[path.name] = path.read_text(encoding="utf-8")
            except UnicodeDecodeError:
                logger.warning("Skipping non-UTF-8 file: %s", path.name)
    return texts


def _chunk_text(filename: str, text: str, chunk_size: int, chunk_overlap: int) -> list[ChunkDraft]:
    """Chunk *text* using the fixed-window chunker (no model downloads)."""
    counter = WhitespaceTokenCounter()
    chunker = FixedWindowChunker(
        token_counter=counter,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    # Build a minimal ExtractedDocument
    page = ExtractedPage(number=1, text=text, headings=[], tables=[])
    doc = ExtractedDocument(pages=[page], metadata={})
    return chunker.chunk(doc)


# ---------------------------------------------------------------------------
# Dataset builder
# ---------------------------------------------------------------------------


def build_dataset(
    corpus_dir: Path,
    output_path: Path,
    *,
    fake_llm: bool,
    num_questions: int | None,
    chunk_size: int,
    chunk_overlap: int,
    unanswerable_ratio: float,
    llm: object | None = None,
) -> int:
    """Generate an unverified evaluation dataset.

    Returns the number of rows written.
    """
    texts = _load_corpus_texts(corpus_dir)
    if not texts:
        raise ValueError(f"No readable text files found in corpus directory: {corpus_dir}")

    # Gather all chunks from all documents
    all_chunks: list[tuple[str, ChunkDraft]] = []  # (filename, chunk_draft)
    for filename, text in texts.items():
        drafts = _chunk_text(filename, text, chunk_size, chunk_overlap)
        for draft in drafts:
            all_chunks.append((filename, draft))

    if not all_chunks:
        raise ValueError("Corpus produced zero chunks after chunking.")

    # Cap to num_questions if specified
    target_answerable = num_questions if num_questions is not None else len(all_chunks)
    target_answerable = min(target_answerable, len(all_chunks))

    rows: list[dict[str, object]] = []

    for idx, (filename, draft) in enumerate(all_chunks[:target_answerable]):
        chunk_key = make_chunk_key(filename, draft.page, draft.text)

        if fake_llm:
            question = _fake_question_for_chunk(draft.text, idx)
            reference_answer = _fake_answer_for_chunk(draft.text)
        else:
            assert llm is not None, "LLM must be provided in non-fake mode"
            question, reference_answer = _llm_question_for_chunk(draft.text, llm)

        rows.append(
            {
                "id": str(uuid.uuid4()),
                "question": question,
                "reference_answer": reference_answer,
                "relevant_chunk_keys": [chunk_key],
                "document": filename,
                "answerable": True,
                "verified": False,
            }
        )

    # --- Inject unanswerable questions to meet the ≥10% ratio ---
    n_answerable = len(rows)
    # We need: n_unanswerable / (n_answerable + n_unanswerable) >= unanswerable_ratio
    # Solving: n_unanswerable >= n_answerable * ratio / (1 - ratio)
    min_unanswerable = max(
        1,
        int(n_answerable * unanswerable_ratio / (1 - unanswerable_ratio) + 0.9999),  # ceiling
    )

    for i in range(min_unanswerable):
        q = _UNANSWERABLE_QUESTIONS[i % len(_UNANSWERABLE_QUESTIONS)]
        rows.append(
            {
                "id": str(uuid.uuid4()),
                "question": q,
                "reference_answer": "This information is not present in the provided documents.",
                "relevant_chunk_keys": [],
                "document": list(texts.keys())[i % len(texts)],
                "answerable": False,
                "verified": False,
            }
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    return len(rows)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate an unverified evaluation dataset from a corpus."
    )
    parser.add_argument(
        "--corpus",
        type=Path,
        default=Path("eval/fixtures/corpus"),
        help="Directory containing plain-text corpus files.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("eval/datasets/fixture_unverified.jsonl"),
        help="Destination JSONL file (marked unverified).",
    )
    parser.add_argument(
        "--fake-llm",
        action="store_true",
        help="Use a deterministic fake LLM (no network; for tests and CI).",
    )
    parser.add_argument(
        "--num-questions",
        type=int,
        default=None,
        help="Maximum number of answerable questions to generate (default: one per chunk).",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=256,
        help="Chunk size in tokens (default: 256).",
    )
    parser.add_argument(
        "--chunk-overlap",
        type=int,
        default=32,
        help="Chunk overlap in tokens (default: 32).",
    )
    parser.add_argument(
        "--unanswerable-ratio",
        type=float,
        default=0.15,
        help="Target fraction of unanswerable questions (default: 0.15).",
    )
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    args = _parse_args()

    if not args.corpus.is_dir():
        logger.error("Corpus directory does not exist: %s", args.corpus)
        sys.exit(1)

    llm: object | None = None
    if not args.fake_llm:
        try:
            from rag.config import get_settings
            from rag.generation.factory import LLMFactory

            settings = get_settings()
            llm = LLMFactory.build(settings)
            logger.info("Using real LLM: %s/%s", settings.llm_provider, settings.ollama_model)
        except Exception as exc:
            logger.error("Failed to initialize LLM (use --fake-llm for tests): %s", exc)
            sys.exit(1)

    logger.info("Building evaluation dataset from %s ...", args.corpus)
    n = build_dataset(
        corpus_dir=args.corpus,
        output_path=args.output,
        fake_llm=args.fake_llm,
        num_questions=args.num_questions,
        chunk_size=args.chunk_size,
        chunk_overlap=args.chunk_overlap,
        unanswerable_ratio=args.unanswerable_ratio,
        llm=llm,
    )
    logger.info("Wrote %d rows to %s", n, args.output)
    logger.info(
        "Next step: manually review and verify questions, then copy verified rows "
        "to eval/datasets/<name>_verified.jsonl (see eval/README.md)."
    )


if __name__ == "__main__":
    main()
