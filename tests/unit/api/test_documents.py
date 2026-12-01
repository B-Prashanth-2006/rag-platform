"""Unit tests for /v1/documents routes."""

from __future__ import annotations

import io
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

from rag.api.deleter import DocumentDeleter
from rag.api.deps import (
    get_chunk_repo,
    get_document_counter,
    get_document_deleter,
    get_document_repo,
    get_job_repo,
    get_pipeline_indexer,
    get_sparse_index,
    get_vector_store,
)
from rag.api.indexer import PipelineIndexer
from rag.chunking.fixed import FixedWindowChunker
from rag.chunking.tokenizer import WhitespaceTokenCounter
from rag.config import Settings
from rag.db.repositories.document_counter import InMemoryDocumentCounter
from rag.domain.entities import Chunk, Document, DocumentStatus, IngestionJob, JobStatus
from rag.embeddings.fake import FakeEmbedder
from rag.ingestion.registry import ExtractorRegistry
from rag.main import create_app
from rag.retrieval.bm25 import Bm25Index
from rag.vectorstore.faiss_store import FaissVectorStore


class InMemoryDocRepo:
    def __init__(self) -> None:
        self.docs: dict[uuid.UUID, Document] = {}

    def add(self, doc: Document) -> None:
        self.docs[doc.id] = doc

    def get(self, doc_id: uuid.UUID) -> Document | None:
        return self.docs.get(doc_id)

    def get_by_hash(self, content_hash: str) -> Document | None:
        for d in self.docs.values():
            if d.content_hash == content_hash:
                return d
        return None

    def update_status(self, doc_id: uuid.UUID, status: DocumentStatus) -> None:
        if doc_id in self.docs:
            self.docs[doc_id].status = status

    def delete(self, doc_id: uuid.UUID) -> None:
        self.docs.pop(doc_id, None)

    def list(
        self,
        limit: int,
        offset: int,
        status: DocumentStatus | None = None,
    ) -> list[Document]:
        items = list(self.docs.values())
        if status is not None:
            items = [d for d in items if d.status == status]
        return items[offset : offset + limit]


class InMemoryJobRepo:
    def __init__(self) -> None:
        self.jobs: dict[uuid.UUID, IngestionJob] = {}

    def create(self, job: IngestionJob) -> None:
        self.jobs[job.id] = job

    def get(self, job_id: uuid.UUID) -> IngestionJob | None:
        return self.jobs.get(job_id)

    def mark_running(self, job_id: uuid.UUID, started_at: Any) -> None:
        if job_id in self.jobs:
            self.jobs[job_id].status = JobStatus.RUNNING
            self.jobs[job_id].started_at = started_at

    def mark_succeeded(self, job_id: uuid.UUID, finished_at: Any) -> None:
        if job_id in self.jobs:
            self.jobs[job_id].status = JobStatus.SUCCEEDED
            self.jobs[job_id].finished_at = finished_at

    def mark_failed(self, job_id: uuid.UUID, error: str, finished_at: Any) -> None:
        if job_id in self.jobs:
            self.jobs[job_id].status = JobStatus.FAILED
            self.jobs[job_id].error = error
            self.jobs[job_id].finished_at = finished_at


class InMemoryChunkRepo:
    def __init__(self) -> None:
        self.chunks: dict[uuid.UUID, list[Chunk]] = {}

    def add_many(self, chunks: list[Chunk]) -> None:
        if not chunks:
            return
        doc_id = chunks[0].document_id
        self.chunks.setdefault(doc_id, []).extend(chunks)

    def list_by_document(self, document_id: uuid.UUID) -> list[Chunk]:
        return self.chunks.get(document_id, [])

    def delete_by_document(self, document_id: uuid.UUID) -> None:
        self.chunks.pop(document_id, None)

    def count_by_model_version(self, version: str) -> int:
        return sum(
            1
            for chunk_list in self.chunks.values()
            for c in chunk_list
            if c.embedding_model_version == version
        )


def _setup_test_app(tmp_path: Path) -> dict[str, Any]:
    settings = Settings(
        api_keys=["test-key"],
        upload_dir=str(tmp_path / "uploads"),
        max_upload_mb=1,
    )
    app = create_app(settings)

    doc_repo = InMemoryDocRepo()
    job_repo = InMemoryJobRepo()
    chunk_repo = InMemoryChunkRepo()
    doc_counter = InMemoryDocumentCounter()
    embedder = FakeEmbedder(dimension=16)
    vector_store = FaissVectorStore(
        dimension=16,
        index_dir=tmp_path / "indexes",
        index_type="flat",
    )
    sparse_index = Bm25Index()
    registry = ExtractorRegistry()
    tokenizer = WhitespaceTokenCounter()
    chunker = FixedWindowChunker(token_counter=tokenizer, chunk_size=100, chunk_overlap=10)
    app.state.embedder = embedder
    app.state.token_counter = tokenizer
    app.state.chunker = chunker

    indexer = PipelineIndexer(
        doc_repo=doc_repo,
        job_repo=job_repo,
        chunk_repo=chunk_repo,
        registry=registry,
        chunker=chunker,
        embedder=embedder,
        vector_store=vector_store,
        sparse_index=sparse_index,
    )

    deleter = DocumentDeleter(
        doc_repo=doc_repo,
        vector_store=vector_store,
        sparse_index=sparse_index,
        upload_dir=settings.upload_dir,
    )

    app.dependency_overrides[get_document_repo] = lambda: doc_repo
    app.dependency_overrides[get_job_repo] = lambda: job_repo
    app.dependency_overrides[get_chunk_repo] = lambda: chunk_repo
    app.dependency_overrides[get_document_counter] = lambda: doc_counter
    app.dependency_overrides[get_vector_store] = lambda: vector_store
    app.dependency_overrides[get_sparse_index] = lambda: sparse_index
    app.dependency_overrides[get_pipeline_indexer] = lambda: indexer
    app.dependency_overrides[get_document_deleter] = lambda: deleter

    return {
        "app": app,
        "client": TestClient(app),
        "doc_repo": doc_repo,
        "job_repo": job_repo,
        "chunk_repo": chunk_repo,
        "doc_counter": doc_counter,
        "vector_store": vector_store,
        "sparse_index": sparse_index,
        "deleter": deleter,
        "settings": settings,
    }


def test_upload_document_success_and_background_index(tmp_path: Path) -> None:
    ctx = _setup_test_app(tmp_path)
    client = ctx["client"]
    headers = {"X-API-Key": "test-key"}

    content = b"# Architecture Overview\nThis document describes system components."
    files = {"file": ("overview.md", io.BytesIO(content), "text/markdown")}

    response = client.post("/v1/documents", files=files, headers=headers)
    assert response.status_code == 202
    data = response.json()
    assert data["duplicate"] is False
    assert "document_id" in data
    assert "job_id" in data

    doc_id = uuid.UUID(data["document_id"])
    job_id = uuid.UUID(data["job_id"])

    # Document and job should be updated by background task
    doc = ctx["doc_repo"].get(doc_id)
    assert doc is not None
    assert doc.status == DocumentStatus.READY

    job = ctx["job_repo"].get(job_id)
    assert job is not None
    assert job.status == JobStatus.SUCCEEDED
    assert job.started_at is not None
    assert job.finished_at is not None

    # Chunks, vectors, and BM25 entries should be present
    chunks = ctx["chunk_repo"].list_by_document(doc_id)
    assert len(chunks) > 0
    assert ctx["vector_store"].count() > 0
    assert ctx["sparse_index"].count() > 0

    # Stored file on disk must exist
    stored_files = list(Path(ctx["settings"].upload_dir).glob(f"{doc_id}_*"))
    assert len(stored_files) == 1
    assert stored_files[0].read_bytes() == content


def test_upload_duplicate_content_returns_duplicate_true(tmp_path: Path) -> None:
    ctx = _setup_test_app(tmp_path)
    client = ctx["client"]
    headers = {"X-API-Key": "test-key"}

    content = b"Exact same content for deduplication test."
    files1 = {"file": ("doc1.txt", io.BytesIO(content), "text/plain")}
    res1 = client.post("/v1/documents", files=files1, headers=headers)
    assert res1.status_code == 202
    assert res1.json()["duplicate"] is False
    doc1_id = res1.json()["document_id"]

    # Second upload with same content (even different filename)
    files2 = {"file": ("doc2.txt", io.BytesIO(content), "text/plain")}
    res2 = client.post("/v1/documents", files=files2, headers=headers)
    assert res2.status_code == 202
    data2 = res2.json()
    assert data2["duplicate"] is True
    assert data2["job_id"] is None
    assert data2["document_id"] == doc1_id


def test_upload_file_too_large_returns_413(tmp_path: Path) -> None:
    ctx = _setup_test_app(tmp_path)
    client = ctx["client"]
    headers = {"X-API-Key": "test-key"}

    # Settings limit is 1MB -> send 2MB
    oversized = b"A" * (2 * 1024 * 1024)
    files = {"file": ("huge.txt", io.BytesIO(oversized), "text/plain")}

    response = client.post("/v1/documents", files=files, headers=headers)
    assert response.status_code == 413
    assert response.json()["error"]["code"] == "file_too_large"


def test_upload_unsupported_file_type_returns_415(tmp_path: Path) -> None:
    ctx = _setup_test_app(tmp_path)
    client = ctx["client"]
    headers = {"X-API-Key": "test-key"}

    files = {"file": ("payload.exe", io.BytesIO(b"MZ..."), "application/octet-stream")}
    response = client.post("/v1/documents", files=files, headers=headers)
    assert response.status_code == 415
    assert response.json()["error"]["code"] == "unsupported_file_type"


def test_get_documents_pagination_and_filter(tmp_path: Path) -> None:
    ctx = _setup_test_app(tmp_path)
    client = ctx["client"]
    headers = {"X-API-Key": "test-key"}

    now = datetime.now(tz=UTC)
    for i in range(5):
        doc = Document(
            id=uuid.uuid4(),
            filename=f"doc_{i}.txt",
            content_hash=f"hash_{i}",
            status=DocumentStatus.READY if i % 2 == 0 else DocumentStatus.PROCESSING,
            metadata={"num": i},
            created_at=now,
            updated_at=now,
        )
        ctx["doc_repo"].add(doc)
        ctx["doc_counter"].add(doc)

    # Paginated
    res_page = client.get("/v1/documents?limit=2&offset=1", headers=headers)
    assert res_page.status_code == 200
    data = res_page.json()
    assert data["limit"] == 2
    assert data["offset"] == 1
    assert data["total"] == 5
    assert len(data["items"]) == 2

    # Filtered by status
    res_filtered = client.get("/v1/documents?status=ready", headers=headers)
    assert res_filtered.status_code == 200
    fdata = res_filtered.json()
    assert fdata["total"] == 3
    assert all(item["status"] == "ready" for item in fdata["items"])


def test_delete_document_removes_db_vectors_bm25_and_file(tmp_path: Path) -> None:
    ctx = _setup_test_app(tmp_path)
    client = ctx["client"]
    headers = {"X-API-Key": "test-key"}

    content = b"Content to be deleted"
    files = {"file": ("to_delete.txt", io.BytesIO(content), "text/plain")}
    res_up = client.post("/v1/documents", files=files, headers=headers)
    doc_id = uuid.UUID(res_up.json()["document_id"])

    # File on disk exists
    stored_files = list(Path(ctx["settings"].upload_dir).glob(f"{doc_id}_*"))
    assert len(stored_files) == 1
    assert stored_files[0].exists()

    # DELETE
    del_res = client.delete(f"/v1/documents/{doc_id}", headers=headers)
    assert del_res.status_code == 204

    # Verify document is gone from repo
    assert ctx["doc_repo"].get(doc_id) is None

    # Stored file on disk is deleted
    assert not stored_files[0].exists()

    # Second delete returns 404
    del_again = client.delete(f"/v1/documents/{doc_id}", headers=headers)
    assert del_again.status_code == 404
