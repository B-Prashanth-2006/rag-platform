"""Unit tests for PipelineIndexer."""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from rag.api.indexer import PipelineIndexer
from rag.chunking.fixed import FixedWindowChunker
from rag.chunking.tokenizer import HuggingFaceTokenCounter
from rag.domain.entities import (
    Chunk,
    Document,
    DocumentStatus,
    IngestionJob,
    JobStatus,
)
from rag.embeddings.fake import FakeEmbedder
from rag.ingestion.registry import ExtractorRegistry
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
        return None

    def update_status(self, doc_id: uuid.UUID, status: DocumentStatus) -> None:
        if doc_id in self.docs:
            self.docs[doc_id].status = status

    def delete(self, doc_id: uuid.UUID) -> None:
        self.docs.pop(doc_id, None)

    def list(self, limit: int, offset: int, status: DocumentStatus | None = None) -> list[Document]:
        return list(self.docs.values())[offset : offset + limit]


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
        for c in chunks:
            self.chunks.setdefault(c.document_id, []).append(c)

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


class FailingEmbedder(FakeEmbedder):
    def embed_passages(self, texts: list[str]) -> list[list[float]]:
        raise RuntimeError("Embedding model inference failed mid-index")


def _setup_indexer(tmp_path: Path) -> dict[str, Any]:
    doc_repo = InMemoryDocRepo()
    job_repo = InMemoryJobRepo()
    chunk_repo = InMemoryChunkRepo()
    vector_store = FaissVectorStore(
        dimension=16,
        index_dir=tmp_path / "faiss",
        index_type="flat",
    )
    sparse_index = Bm25Index()
    registry = ExtractorRegistry()
    token_counter = HuggingFaceTokenCounter()
    chunker = FixedWindowChunker(token_counter=token_counter, chunk_size=100, chunk_overlap=10)
    embedder = FakeEmbedder(dimension=16)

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

    return {
        "indexer": indexer,
        "doc_repo": doc_repo,
        "job_repo": job_repo,
        "chunk_repo": chunk_repo,
        "vector_store": vector_store,
        "sparse_index": sparse_index,
        "embedder": embedder,
    }


def _create_doc_and_job(
    doc_repo: InMemoryDocRepo,
    job_repo: InMemoryJobRepo,
    doc_id: uuid.UUID,
    job_id: uuid.UUID,
) -> None:
    now = datetime.now(tz=UTC)
    doc = Document(
        id=doc_id,
        filename="sample.txt",
        content_hash="hash123",
        status=DocumentStatus.PROCESSING,
        metadata={},
        created_at=now,
        updated_at=now,
    )
    doc_repo.add(doc)

    job = IngestionJob(
        id=job_id,
        document_id=doc_id,
        status=JobStatus.QUEUED,
        error=None,
        started_at=None,
        finished_at=None,
    )
    job_repo.create(job)


def test_pipeline_indexer_success(tmp_path: Path) -> None:
    ctx = _setup_indexer(tmp_path)
    indexer: PipelineIndexer = ctx["indexer"]
    doc_repo: InMemoryDocRepo = ctx["doc_repo"]
    job_repo: InMemoryJobRepo = ctx["job_repo"]
    chunk_repo: InMemoryChunkRepo = ctx["chunk_repo"]
    vector_store: FaissVectorStore = ctx["vector_store"]
    sparse_index: Bm25Index = ctx["sparse_index"]

    doc_id = uuid.uuid4()
    job_id = uuid.uuid4()
    _create_doc_and_job(doc_repo, job_repo, doc_id, job_id)

    indexer.index_document(
        document_id=doc_id,
        job_id=job_id,
        filename="sample.txt",
        data=b"This is a valid document that will be extracted and indexed.",
    )

    job = job_repo.get(job_id)
    assert job is not None
    assert job.status == JobStatus.SUCCEEDED
    assert job.error is None
    assert job.started_at is not None
    assert job.finished_at is not None

    doc = doc_repo.get(doc_id)
    assert doc is not None
    assert doc.status == DocumentStatus.READY

    chunks = chunk_repo.list_by_document(doc_id)
    assert len(chunks) > 0
    assert vector_store.count() == len(chunks)
    assert sparse_index.count() == len(chunks)


def test_pipeline_indexer_embedder_raises_mid_index(tmp_path: Path) -> None:
    ctx = _setup_indexer(tmp_path)
    doc_repo: InMemoryDocRepo = ctx["doc_repo"]
    job_repo: InMemoryJobRepo = ctx["job_repo"]
    chunk_repo: InMemoryChunkRepo = ctx["chunk_repo"]
    vector_store: FaissVectorStore = ctx["vector_store"]
    sparse_index: Bm25Index = ctx["sparse_index"]

    failing_embedder = FailingEmbedder(dimension=16)
    indexer: PipelineIndexer = ctx["indexer"]
    indexer.embedder = failing_embedder

    doc_id = uuid.uuid4()
    job_id = uuid.uuid4()
    _create_doc_and_job(doc_repo, job_repo, doc_id, job_id)

    indexer.index_document(
        document_id=doc_id,
        job_id=job_id,
        filename="sample.txt",
        data=b"Document content that will fail during embedding stage.",
    )

    # Job ends failed
    job = job_repo.get(job_id)
    assert job is not None
    assert job.status == JobStatus.FAILED
    assert "Embedding model inference failed mid-index" in (job.error or "")
    assert job.finished_at is not None

    # Document ends failed
    doc = doc_repo.get(doc_id)
    assert doc is not None
    assert doc.status == DocumentStatus.FAILED

    # Nothing half-indexed
    assert chunk_repo.list_by_document(doc_id) == []
    assert vector_store.count() == 0
    assert sparse_index.count() == 0


def test_pipeline_indexer_extraction_failure(tmp_path: Path) -> None:
    ctx = _setup_indexer(tmp_path)
    indexer: PipelineIndexer = ctx["indexer"]
    doc_repo: InMemoryDocRepo = ctx["doc_repo"]
    job_repo: InMemoryJobRepo = ctx["job_repo"]
    chunk_repo: InMemoryChunkRepo = ctx["chunk_repo"]
    vector_store: FaissVectorStore = ctx["vector_store"]
    sparse_index: Bm25Index = ctx["sparse_index"]

    doc_id = uuid.uuid4()
    job_id = uuid.uuid4()
    _create_doc_and_job(doc_repo, job_repo, doc_id, job_id)

    indexer.index_document(
        document_id=doc_id,
        job_id=job_id,
        filename="unsupported.xyz",
        data=b"invalid format",
    )

    job = job_repo.get(job_id)
    assert job is not None
    assert job.status == JobStatus.FAILED
    assert "Unsupported file type" in (job.error or "")

    doc = doc_repo.get(doc_id)
    assert doc is not None
    assert doc.status == DocumentStatus.FAILED

    assert chunk_repo.list_by_document(doc_id) == []
    assert vector_store.count() == 0
    assert sparse_index.count() == 0
