"""Unit tests for DocumentDeleter service."""

from __future__ import annotations

import logging
import uuid
from datetime import UTC, datetime
from pathlib import Path

import pytest

from rag.api.deleter import DocumentDeleter
from rag.domain.entities import Document, DocumentStatus
from rag.domain.errors import DocumentNotFoundError
from rag.retrieval.bm25 import Bm25Index
from rag.vectorstore.faiss_store import FaissVectorStore


class FakeDocRepo:
    def __init__(self) -> None:
        self.docs: dict[uuid.UUID, Document] = {}
        self.deleted: list[uuid.UUID] = []

    def add(self, doc: Document) -> None:
        self.docs[doc.id] = doc

    def get(self, doc_id: uuid.UUID) -> Document | None:
        return self.docs.get(doc_id)

    def delete(self, doc_id: uuid.UUID) -> None:
        self.deleted.append(doc_id)
        self.docs.pop(doc_id, None)

    def get_by_hash(self, content_hash: str) -> Document | None:
        return None

    def update_status(self, doc_id: uuid.UUID, status: DocumentStatus) -> None:
        if doc_id in self.docs:
            self.docs[doc_id].status = status

    def list(self, limit: int, offset: int, status: DocumentStatus | None = None) -> list[Document]:
        return list(self.docs.values())[offset : offset + limit]


class SpyVectorStore(FaissVectorStore):
    def __init__(self, index_dir: Path) -> None:
        super().__init__(dimension=16, index_dir=index_dir, index_type="flat")
        self.deleted_docs: list[uuid.UUID] = []

    def delete_document(self, document_id: uuid.UUID) -> None:
        self.deleted_docs.append(document_id)
        super().delete_document(document_id)


class SpySparseIndex(Bm25Index):
    def __init__(self) -> None:
        super().__init__()
        self.deleted_docs: list[uuid.UUID] = []

    def delete_document(self, document_id: uuid.UUID) -> None:
        self.deleted_docs.append(document_id)
        super().delete_document(document_id)


def _create_sample_doc(doc_id: uuid.UUID) -> Document:
    now = datetime.now(tz=UTC)
    return Document(
        id=doc_id,
        filename="test.txt",
        content_hash="abc123hash",
        status=DocumentStatus.READY,
        metadata={},
        created_at=now,
        updated_at=now,
    )


def test_document_deleter_success(tmp_path: Path) -> None:
    doc_id = uuid.uuid4()
    doc_repo = FakeDocRepo()
    doc_repo.add(_create_sample_doc(doc_id))

    vector_store = SpyVectorStore(tmp_path / "vs")
    sparse_index = SpySparseIndex()

    # Create associated upload file
    upload_dir = tmp_path / "uploads"
    upload_dir.mkdir(parents=True, exist_ok=True)
    sample_file = upload_dir / f"{doc_id}_test.txt"
    sample_file.write_text("sample content")
    assert sample_file.exists()

    deleter = DocumentDeleter(
        doc_repo=doc_repo,
        vector_store=vector_store,
        sparse_index=sparse_index,
        upload_dir=upload_dir,
    )

    deleter.delete(doc_id)

    assert doc_id in vector_store.deleted_docs
    assert doc_id in sparse_index.deleted_docs
    assert not sample_file.exists()
    assert doc_repo.get(doc_id) is None
    assert doc_id in doc_repo.deleted


def test_document_deleter_raises_not_found_for_missing_doc(tmp_path: Path) -> None:
    doc_id = uuid.uuid4()
    doc_repo = FakeDocRepo()
    vector_store = SpyVectorStore(tmp_path / "vs")
    sparse_index = SpySparseIndex()

    deleter = DocumentDeleter(
        doc_repo=doc_repo,
        vector_store=vector_store,
        sparse_index=sparse_index,
        upload_dir=tmp_path,
    )

    with pytest.raises(DocumentNotFoundError) as exc_info:
        deleter.delete(doc_id)

    assert exc_info.value.doc_id == doc_id
    assert vector_store.deleted_docs == []
    assert sparse_index.deleted_docs == []
    assert doc_repo.deleted == []


def test_document_deleter_oserror_logs_warning_and_continues(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    doc_id = uuid.uuid4()
    doc_repo = FakeDocRepo()
    doc_repo.add(_create_sample_doc(doc_id))

    vector_store = SpyVectorStore(tmp_path / "vs")
    sparse_index = SpySparseIndex()

    upload_dir = tmp_path / "uploads"
    upload_dir.mkdir(parents=True, exist_ok=True)
    sample_file = upload_dir / f"{doc_id}_locked.txt"
    sample_file.write_text("locked file content")

    def _failing_unlink(self: Path, missing_ok: bool = False) -> None:
        raise OSError("Permission denied")

    monkeypatch.setattr(Path, "unlink", _failing_unlink)

    deleter = DocumentDeleter(
        doc_repo=doc_repo,
        vector_store=vector_store,
        sparse_index=sparse_index,
        upload_dir=upload_dir,
    )

    with caplog.at_level(logging.WARNING):
        deleter.delete(doc_id)

    # Logged warning on OSError
    assert any(
        record.levelno == logging.WARNING and "Failed to delete document file" in record.message
        for record in caplog.records
    )

    # Deletion of vector store, sparse index, and DB row still occurred
    assert doc_id in vector_store.deleted_docs
    assert doc_id in sparse_index.deleted_docs
    assert doc_repo.get(doc_id) is None


def test_document_deleter_execution_order(tmp_path: Path) -> None:
    doc_id = uuid.uuid4()
    doc_repo = FakeDocRepo()
    doc_repo.add(_create_sample_doc(doc_id))

    vector_store = SpyVectorStore(tmp_path / "vs")
    sparse_index = SpySparseIndex()

    upload_dir = tmp_path / "uploads"
    upload_dir.mkdir(parents=True, exist_ok=True)
    sample_file = upload_dir / f"{doc_id}_order.txt"
    sample_file.write_text("order check")

    call_order: list[str] = []

    def tracked_vs_delete(document_id: uuid.UUID) -> None:
        call_order.append("vector_store")

    def tracked_sparse_delete(document_id: uuid.UUID) -> None:
        call_order.append("sparse_index")

    original_delete = doc_repo.delete

    def tracked_repo_delete(doc_id: uuid.UUID) -> None:
        call_order.append("doc_repo")
        original_delete(doc_id)

    vector_store.delete_document = tracked_vs_delete  # type: ignore[method-assign]
    sparse_index.delete_document = tracked_sparse_delete  # type: ignore[method-assign]
    doc_repo.delete = tracked_repo_delete  # type: ignore[method-assign]

    deleter = DocumentDeleter(
        doc_repo=doc_repo,
        vector_store=vector_store,
        sparse_index=sparse_index,
        upload_dir=upload_dir,
    )

    deleter.delete(doc_id)

    assert call_order == ["vector_store", "sparse_index", "doc_repo"]
    assert not sample_file.exists()
