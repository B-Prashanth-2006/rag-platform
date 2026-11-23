"""Pytest fixtures and configuration for unit tests."""

from __future__ import annotations

import uuid
from collections.abc import Callable, Generator
from typing import Any

import pytest
import sqlalchemy
from fastapi import FastAPI
from sqlalchemy import Engine

from rag.api.deps import (
    get_chunk_repo,
    get_db_session,
    get_document_counter,
    get_document_repo,
    get_job_repo,
)
from rag.config import Settings
from rag.db.repositories.document_counter import DocumentCounter, InMemoryDocumentCounter
from rag.domain.entities import Chunk, Document, DocumentStatus, IngestionJob, JobStatus
from rag.domain.interfaces import ChunkRepository, DocumentRepository, JobRepository
from rag.main import create_app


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


def fake_db_session_dependency() -> Generator[None, None, None]:
    yield None


@pytest.fixture
def app_factory(
    fake_doc_repo: InMemoryDocRepo,
    fake_job_repo: InMemoryJobRepo,
    fake_chunk_repo: InMemoryChunkRepo,
    fake_doc_counter: InMemoryDocumentCounter,
) -> Callable[..., FastAPI]:
    """Factory fixture returning a FastAPI app configured with in-memory fakes."""

    def _create(
        settings: Settings | None = None,
        *,
        doc_repo: DocumentRepository | None = None,
        job_repo: JobRepository | None = None,
        chunk_repo: ChunkRepository | None = None,
        doc_counter: DocumentCounter | None = None,
    ) -> FastAPI:
        app = create_app(settings)
        app.dependency_overrides[get_db_session] = fake_db_session_dependency
        app.dependency_overrides[get_document_repo] = lambda: doc_repo or fake_doc_repo
        app.dependency_overrides[get_job_repo] = lambda: job_repo or fake_job_repo
        app.dependency_overrides[get_chunk_repo] = lambda: chunk_repo or fake_chunk_repo
        app.dependency_overrides[get_document_counter] = lambda: doc_counter or fake_doc_counter
        return app

    return _create
