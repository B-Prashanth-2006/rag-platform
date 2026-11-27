"""Deterministic, stable chunk key generation surviving re-ingestion."""

from __future__ import annotations

import hashlib
from typing import Any

from rag.domain.entities import Chunk, Citation, RetrievedChunk


def make_chunk_key(filename: str, page: int | None, text: str) -> str:
    """Generate a stable chunk identifier from document filename, page, and chunk text hash.

    Format: ``{filename}:{page}:{sha256(text)[:16]}``
    """
    text_hash = hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]
    page_str = str(page) if page is not None else "none"
    return f"{filename}:{page_str}:{text_hash}"


def chunk_to_key(chunk: Any, document_name: str | None = None) -> str:
    """Extract metadata and text from a chunk/citation object and produce a stable key."""
    if isinstance(chunk, Citation):
        doc = document_name or chunk.document_name
        return make_chunk_key(doc, chunk.page, chunk.text)

    if isinstance(chunk, (Chunk, RetrievedChunk)):
        if document_name is None:
            raise ValueError(
                f"document_name must be provided for {type(chunk).__name__} without filename"
            )
        return make_chunk_key(document_name, chunk.page, chunk.text)

    raise TypeError(f"Unsupported chunk type for key generation: {type(chunk).__name__}")
