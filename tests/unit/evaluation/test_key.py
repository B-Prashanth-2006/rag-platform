"""Unit tests for stable chunk key generation."""

from __future__ import annotations

import uuid

from rag.domain.entities import Chunk, Citation, RetrievedChunk
from rag.evaluation.key import chunk_to_key, make_chunk_key


def test_make_chunk_key_deterministic() -> None:
    key1 = make_chunk_key("report.pdf", 1, "This is chunk text.")
    key2 = make_chunk_key("report.pdf", 1, "This is chunk text.")
    assert key1 == key2
    assert key1.startswith("report.pdf:1:")
    # Key should be composed of 3 colon-delimited parts
    parts = key1.split(":")
    assert len(parts) == 3
    assert parts[0] == "report.pdf"
    assert parts[1] == "1"
    assert len(parts[2]) == 16  # 16-char hex digest


def test_make_chunk_key_page_none() -> None:
    key = make_chunk_key("doc.txt", None, "Sample plain text.")
    assert key.startswith("doc.txt:none:")


def test_make_chunk_key_sensitivity() -> None:
    # Different filename
    k1 = make_chunk_key("a.pdf", 1, "Same text")
    k2 = make_chunk_key("b.pdf", 1, "Same text")
    assert k1 != k2

    # Different page
    k3 = make_chunk_key("a.pdf", 1, "Same text")
    k4 = make_chunk_key("a.pdf", 2, "Same text")
    assert k3 != k4

    # Different text
    k5 = make_chunk_key("a.pdf", 1, "Text one")
    k6 = make_chunk_key("a.pdf", 1, "Text two")
    assert k5 != k6


def test_chunk_to_key_chunk_entity() -> None:
    chunk = Chunk(
        id=uuid.uuid4(),
        document_id=uuid.uuid4(),
        index=0,
        text="Content of chunk",
        page=3,
        section="Intro",
        token_count=10,
        embedding_model_version=None,
    )
    # Using document_name override since Chunk only has document_id
    key = chunk_to_key(chunk, document_name="manual.pdf")
    expected = make_chunk_key("manual.pdf", 3, "Content of chunk")
    assert key == expected


def test_chunk_to_key_retrieved_chunk() -> None:
    retrieved = RetrievedChunk(
        chunk_id=uuid.uuid4(),
        document_id=uuid.uuid4(),
        text="Retrieved evidence",
        page=5,
        section=None,
        score=0.9,
        source="dense",
    )
    key = chunk_to_key(retrieved, document_name="source.pdf")
    expected = make_chunk_key("source.pdf", 5, "Retrieved evidence")
    assert key == expected


def test_chunk_to_key_citation() -> None:
    citation = Citation(
        index=1,
        chunk_id=uuid.uuid4(),
        document_id=uuid.uuid4(),
        document_name="cited_doc.pdf",
        page=2,
        section="Methods",
        text="Cited passage",
    )
    # Citation already carries document_name
    key = chunk_to_key(citation)
    expected = make_chunk_key("cited_doc.pdf", 2, "Cited passage")
    assert key == expected
