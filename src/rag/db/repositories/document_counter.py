"""Document counting repository and in-memory fake."""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from rag.db.models import DocumentOrm
from rag.domain.entities import Document, DocumentStatus


@runtime_checkable
class DocumentCounter(Protocol):
    """Protocol for counting stored documents."""

    def count(self, status: DocumentStatus | None = None) -> int:
        """Return the count of documents, optionally filtered by status."""
        ...


class SqlDocumentCounter:
    """SQLAlchemy implementation of DocumentCounter."""

    def __init__(self, session: Session) -> None:
        self._session = session

    def count(self, status: DocumentStatus | None = None) -> int:
        stmt = select(func.count()).select_from(DocumentOrm)
        if status is not None:
            stmt = stmt.where(DocumentOrm.status == status)
        return int(self._session.scalar(stmt) or 0)


class InMemoryDocumentCounter:
    """In-memory fake implementation of DocumentCounter for testing."""

    def __init__(self, documents: list[Document] | None = None) -> None:
        self._documents: list[Document] = list(documents) if documents else []

    def add(self, doc: Document) -> None:
        self._documents.append(doc)

    def remove(self, doc_id: str | object) -> None:
        self._documents = [d for d in self._documents if str(d.id) != str(doc_id)]

    def count(self, status: DocumentStatus | None = None) -> int:
        if status is None:
            return len(self._documents)
        return sum(1 for d in self._documents if d.status == status)
