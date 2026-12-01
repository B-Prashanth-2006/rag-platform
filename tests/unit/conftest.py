"""Pytest fixtures and configuration for unit tests."""

from __future__ import annotations

import os
import uuid
from collections.abc import Callable, Generator
from typing import Any

# Ensure tests run fully offline without HuggingFace network calls
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import pytest
import sqlalchemy
from fastapi import FastAPI
from sqlalchemy import Engine

from rag.api.deps import (
    get_chunk_lookup,
    get_chunk_repo,
    get_db_session,
    get_document_counter,
    get_document_lookup,
    get_document_repo,
    get_job_repo,
    get_query_log_repo,
    get_token_counter,
)
from rag.chunking.fixed import FixedWindowChunker
from rag.chunking.tokenizer import WhitespaceTokenCounter
from rag.config import Settings
from rag.db.repositories.document_counter import DocumentCounter, InMemoryDocumentCounter
from rag.domain.entities import Chunk, Document, DocumentStatus, IngestionJob, JobStatus, QueryLog
from rag.domain.errors import QueryLogNotFoundError
from rag.domain.interfaces import (
    ChunkLookup,
    ChunkRepository,
    DocumentLookup,
    DocumentRepository,
    JobRepository,
    QueryLogRepository,
)
from rag.embeddings.fake import FakeEmbedder
from rag.generation.fake import FakeLLM
from rag.generation.fakes import InMemoryDocumentLookup
from rag.ingestion.registry import ExtractorRegistry
from rag.main import create_app
from rag.retrieval.bm25 import Bm25Index
from rag.retrieval.fakes import InMemoryChunkLookup
from rag.vectorstore.faiss_store import FaissVectorStore


@pytest.fixture(autouse=True)
def block_db_access(monkeypatch: pytest.MonkeyPatch) -> None:
    """Guard ensuring unit tests never attempt to create a real engine or open a DB connection."""

    def _fail_db(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("unit tests must not touch a database")

    import sys

    monkeypatch.setattr(Engine, "connect", _fail_db)
    monkeypatch.setattr(Engine, "raw_connection", _fail_db)
    monkeypatch.setattr(sqlalchemy, "create_engine", _fail_db)

    engine_mod = sys.modules.get("rag.db.engine")
    if engine_mod is not None:
        monkeypatch.setattr(engine_mod, "create_engine", _fail_db)

    session_mod = sys.modules.get("rag.db.session")
    if session_mod is not None:
        monkeypatch.setattr(session_mod, "SessionLocal", _fail_db)
        monkeypatch.setattr(session_mod, "get_session", _fail_db)
    try:
        import psycopg

        monkeypatch.setattr(psycopg, "connect", _fail_db)
        monkeypatch.setattr(psycopg.Connection, "connect", _fail_db)
    except (ImportError, AttributeError):
        pass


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


class InMemoryQueryLogRepo:
    def __init__(self) -> None:
        self.logs: dict[uuid.UUID, QueryLog] = {}

    def add(self, log: QueryLog) -> None:
        self.logs[log.id] = log

    def add_feedback(self, log_id: uuid.UUID, feedback: str) -> None:
        if log_id not in self.logs:
            raise QueryLogNotFoundError(log_id)
        log = self.logs[log_id]
        log.feedback = feedback

    def list_recent(self, limit: int) -> list[QueryLog]:
        logs = sorted(self.logs.values(), key=lambda entry: entry.created_at, reverse=True)
        return logs[:limit]


@pytest.fixture
def fake_doc_repo() -> InMemoryDocRepo:
    return InMemoryDocRepo()


@pytest.fixture
def fake_job_repo() -> InMemoryJobRepo:
    return InMemoryJobRepo()


@pytest.fixture
def fake_chunk_repo() -> InMemoryChunkRepo:
    return InMemoryChunkRepo()


@pytest.fixture
def fake_doc_counter() -> InMemoryDocumentCounter:
    return InMemoryDocumentCounter()


@pytest.fixture
def fake_query_log_repo() -> InMemoryQueryLogRepo:
    return InMemoryQueryLogRepo()


@pytest.fixture
def fake_chunk_lookup() -> InMemoryChunkLookup:
    return InMemoryChunkLookup()


@pytest.fixture
def fake_doc_lookup() -> InMemoryDocumentLookup:
    return InMemoryDocumentLookup()


def fake_db_session_dependency() -> Generator[None, None, None]:
    yield None


@pytest.fixture
def app_factory(
    fake_doc_repo: InMemoryDocRepo,
    fake_job_repo: InMemoryJobRepo,
    fake_chunk_repo: InMemoryChunkRepo,
    fake_doc_counter: InMemoryDocumentCounter,
    fake_query_log_repo: InMemoryQueryLogRepo,
    fake_chunk_lookup: InMemoryChunkLookup,
    fake_doc_lookup: InMemoryDocumentLookup,
    tmp_path_factory: pytest.TempPathFactory,
) -> Callable[..., FastAPI]:
    """Factory fixture returning a FastAPI app configured with in-memory fakes."""

    def _create(
        settings: Settings | None = None,
        *,
        doc_repo: DocumentRepository | None = None,
        job_repo: JobRepository | None = None,
        chunk_repo: ChunkRepository | None = None,
        doc_counter: DocumentCounter | None = None,
        query_log_repo: QueryLogRepository | None = None,
        chunk_lookup: ChunkLookup | None = None,
        doc_lookup: DocumentLookup | None = None,
    ) -> FastAPI:
        app = create_app(settings)

        # Pre-populate state with in-memory fakes so lifespan does not invoke HuggingFace/downloads
        # and dependencies resolving from app.state never fail with KeyError
        if not hasattr(app.state, "embedder"):
            app.state.embedder = FakeEmbedder()
        if not hasattr(app.state, "vector_store"):
            vs_dir = tmp_path_factory.mktemp("unit_vs")
            app.state.vector_store = FaissVectorStore(
                dimension=16, index_dir=vs_dir, index_type="flat"
            )
        if not hasattr(app.state, "sparse_index"):
            app.state.sparse_index = Bm25Index()
        if not hasattr(app.state, "reranker"):
            app.state.reranker = None
        if not hasattr(app.state, "llm"):
            app.state.llm = FakeLLM()
        if not hasattr(app.state, "token_counter"):
            app.state.token_counter = WhitespaceTokenCounter()
        if not hasattr(app.state, "chunker"):
            app.state.chunker = FixedWindowChunker(
                token_counter=WhitespaceTokenCounter(),
                chunk_size=100,
                chunk_overlap=10,
            )
        if not hasattr(app.state, "extractor_registry"):
            app.state.extractor_registry = ExtractorRegistry()

        app.dependency_overrides[get_db_session] = fake_db_session_dependency
        app.dependency_overrides[get_document_repo] = lambda: doc_repo or fake_doc_repo
        app.dependency_overrides[get_job_repo] = lambda: job_repo or fake_job_repo
        app.dependency_overrides[get_chunk_repo] = lambda: chunk_repo or fake_chunk_repo
        app.dependency_overrides[get_document_counter] = lambda: doc_counter or fake_doc_counter
        app.dependency_overrides[get_query_log_repo] = lambda: query_log_repo or fake_query_log_repo
        app.dependency_overrides[get_chunk_lookup] = lambda: chunk_lookup or fake_chunk_lookup
        app.dependency_overrides[get_document_lookup] = lambda: doc_lookup or fake_doc_lookup
        app.dependency_overrides[get_token_counter] = lambda: app.state.token_counter
        return app

    return _create
