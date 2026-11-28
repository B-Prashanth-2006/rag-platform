"""Unit tests for graceful failure handling and log hygiene."""

from __future__ import annotations

import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Any

import structlog
from fastapi import FastAPI
from fastapi.testclient import TestClient

from rag.api.deps import get_generation_service
from rag.api.indexer import PipelineIndexer
from rag.chunking.fixed import FixedWindowChunker
from rag.chunking.tokenizer import WhitespaceTokenCounter
from rag.config import Settings
from rag.domain.entities import (
    Document,
    DocumentStatus,
    IngestionJob,
    JobStatus,
    LLMMessage,
    RetrievalFilter,
    RetrievalResult,
    RetrievedChunk,
    StageTrace,
)
from rag.domain.errors import LLMTimeoutError, LLMUnavailableError
from rag.embeddings.fake import FakeEmbedder
from rag.generation.context import ContextBuilder
from rag.generation.fake import FakeLLM
from rag.generation.fakes import InMemoryDocumentLookup
from rag.generation.service import GenerationService
from rag.ingestion.registry import ExtractorRegistry
from rag.observability.metrics import Metrics
from rag.retrieval.bm25 import Bm25Index
from rag.vectorstore.faiss_store import FaissVectorStore


class _MemoryDocRepo:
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


class _MemoryJobRepo:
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


class _MemoryChunkRepo:
    def add_many(self, chunks: list[Any]) -> None:
        pass

    def get_by_document(self, document_id: uuid.UUID) -> list[Any]:
        return []

    def list_by_document(self, document_id: uuid.UUID) -> list[Any]:
        return []

    def count_by_model_version(self, version: str) -> int:
        return 0

    def delete_by_document(self, document_id: uuid.UUID) -> None:
        pass


class _StubRetriever:
    def __init__(self, chunks: list[RetrievedChunk] | None = None) -> None:
        self.chunks = chunks or []

    def retrieve(
        self,
        query: str,
        k: int,
        filter: RetrievalFilter | None = None,
    ) -> RetrievalResult:
        return RetrievalResult(
            chunks=self.chunks[:k],
            trace=[StageTrace(stage="dense", latency_ms=1.0, results=[])],
        )


class _ErrorLLM:
    def __init__(self, exc: Exception) -> None:
        self.exc = exc

    def generate(self, messages: list[LLMMessage]) -> str:
        raise self.exc

    def stream(self, messages: list[LLMMessage]) -> Any:
        raise self.exc


def test_corrupt_or_empty_upload_marks_job_failed_with_short_message(tmp_path: Path) -> None:
    """Corrupt PDF or empty file should mark job failed with a short error and not crash."""
    doc_repo = _MemoryDocRepo()
    job_repo = _MemoryJobRepo()
    doc_id = uuid.uuid4()
    job_id = uuid.uuid4()
    job_repo.create(
        IngestionJob(
            id=job_id,
            document_id=doc_id,
            status=JobStatus.QUEUED,
            error=None,
            started_at=None,
            finished_at=None,
        )
    )

    indexer = PipelineIndexer(
        doc_repo=doc_repo,
        job_repo=job_repo,
        chunk_repo=_MemoryChunkRepo(),
        registry=ExtractorRegistry(),
        chunker=FixedWindowChunker(token_counter=WhitespaceTokenCounter()),
        embedder=FakeEmbedder(dimension=16),
        vector_store=FaissVectorStore(dimension=16, index_dir=tmp_path / "idx"),
        sparse_index=Bm25Index(),
    )

    # Empty text file
    indexer.index_document(document_id=doc_id, job_id=job_id, filename="empty.txt", data=b"   ")
    job = job_repo.get(job_id)
    assert job is not None
    assert job.status == JobStatus.FAILED
    assert job.error is not None
    assert 0 < len(job.error) <= 300


def test_llm_timeout_returns_504_and_increments_error_counter(
    app_factory: Callable[..., FastAPI],
) -> None:
    settings = Settings(api_keys=["test-key"], metrics_public=True, min_score_dense=0.1)
    app = app_factory(settings)
    app.state.metrics = Metrics()

    doc_id = uuid.uuid4()
    chunks = [
        RetrievedChunk(
            chunk_id=uuid.uuid4(),
            document_id=doc_id,
            text="Evidence text.",
            score=0.9,
            source="dense",
            page=1,
            section="S1",
        )
    ]
    svc = GenerationService(
        retriever=_StubRetriever(chunks),
        llm=_ErrorLLM(LLMTimeoutError("timed out")),
        context_builder=ContextBuilder(token_counter=WhitespaceTokenCounter(), token_budget=500),
        document_lookup=InMemoryDocumentLookup({doc_id: "doc.txt"}),
        settings=settings,
    )
    app.dependency_overrides[get_generation_service] = lambda: svc

    client = TestClient(app)
    resp = client.post(
        "/v1/query",
        json={"question": "Hello?", "k": 5},
        headers={"X-API-Key": "test-key"},
    )
    assert resp.status_code == 504
    assert resp.json()["error"]["code"] == "gateway_timeout"

    metrics_text = client.get("/metrics").text
    assert 'rag_errors_total{code="gateway_timeout"} 1.0' in metrics_text


def test_llm_unavailable_returns_503_and_increments_error_counter(
    app_factory: Callable[..., FastAPI],
) -> None:
    settings = Settings(api_keys=["test-key"], metrics_public=True, min_score_dense=0.1)
    app = app_factory(settings)
    app.state.metrics = Metrics()

    doc_id = uuid.uuid4()
    chunks = [
        RetrievedChunk(
            chunk_id=uuid.uuid4(),
            document_id=doc_id,
            text="Evidence text.",
            score=0.9,
            source="dense",
            page=1,
            section="S1",
        )
    ]
    svc = GenerationService(
        retriever=_StubRetriever(chunks),
        llm=_ErrorLLM(LLMUnavailableError("connection refused")),
        context_builder=ContextBuilder(token_counter=WhitespaceTokenCounter(), token_budget=500),
        document_lookup=InMemoryDocumentLookup({doc_id: "doc.txt"}),
        settings=settings,
    )
    app.dependency_overrides[get_generation_service] = lambda: svc

    client = TestClient(app)
    resp = client.post(
        "/v1/query",
        json={"question": "Hello?", "k": 5},
        headers={"X-API-Key": "test-key"},
    )
    assert resp.status_code == 503
    assert resp.json()["error"]["code"] == "service_unavailable"

    metrics_text = client.get("/metrics").text
    assert 'rag_errors_total{code="service_unavailable"} 1.0' in metrics_text


def test_empty_index_returns_refusal_not_500(app_factory: Callable[..., FastAPI]) -> None:
    settings = Settings(api_keys=["test-key"], min_score_dense=0.1)
    app = app_factory(settings)

    svc = GenerationService(
        retriever=_StubRetriever([]),
        llm=FakeLLM(responses=["unused"]),
        context_builder=ContextBuilder(token_counter=WhitespaceTokenCounter(), token_budget=500),
        document_lookup=InMemoryDocumentLookup({}),
        settings=settings,
    )
    app.dependency_overrides[get_generation_service] = lambda: svc

    client = TestClient(app)
    resp = client.post(
        "/v1/query",
        json={"question": "Any docs?", "k": 5},
        headers={"X-API-Key": "test-key"},
    )
    assert resp.status_code == 200
    assert resp.json()["refused"] is True


def test_api_key_is_never_logged(app_factory: Callable[..., FastAPI]) -> None:
    """Captured logs must never contain the API key value."""
    secret_key = "super-secret-api-key-99999"
    settings = Settings(api_keys=[secret_key])
    app = app_factory(settings)
    client = TestClient(app)

    with structlog.testing.capture_logs(
        processors=[structlog.contextvars.merge_contextvars]
    ) as captured:
        resp = client.get(
            "/v1/documents",
            headers={"X-API-Key": secret_key, "X-Request-ID": "req-log-scan-1"},
        )
        assert resp.status_code == 200

    assert len(captured) > 0
    for entry in captured:
        assert secret_key not in repr(entry)
        assert entry.get("request_id") == "req-log-scan-1"
