"""Unit tests for query response caching and index-version invalidation."""

from __future__ import annotations

import uuid
from collections.abc import Callable
from datetime import UTC, datetime

from fastapi import FastAPI
from fastapi.testclient import TestClient
from tests.unit.conftest import InMemoryDocRepo

from rag.api.deps import get_generation_service
from rag.chunking.tokenizer import WhitespaceTokenCounter
from rag.config import Settings
from rag.domain.entities import (
    Document,
    DocumentStatus,
    RetrievalFilter,
    RetrievalResult,
    RetrievedChunk,
    StageTrace,
)
from rag.generation.context import ContextBuilder
from rag.generation.fake import FakeLLM
from rag.generation.fakes import InMemoryDocumentLookup
from rag.generation.service import GenerationService
from rag.observability.cache import ResponseCache
from rag.observability.metrics import Metrics


class _CountingRetriever:
    def __init__(self, chunks: list[RetrievedChunk]) -> None:
        self.chunks = chunks
        self.calls = 0

    def retrieve(
        self,
        query: str,
        k: int,
        filter: RetrievalFilter | None = None,
    ) -> RetrievalResult:
        self.calls += 1
        return RetrievalResult(
            chunks=self.chunks[:k],
            trace=[StageTrace(stage="dense", latency_ms=1.0, results=[])],
        )


def _setup_query_app(
    app_factory: Callable[..., FastAPI],
    chunks: list[RetrievedChunk],
) -> tuple[FastAPI, _CountingRetriever]:
    settings = Settings(
        api_keys=["test-key"],
        metrics_public=True,
        min_score_dense=0.1,
        cache_ttl_s=300.0,
        cache_max_entries=32,
    )
    app = app_factory(settings)
    app.state.metrics = Metrics()
    app.state.response_cache = ResponseCache(
        max_entries=settings.cache_max_entries,
        ttl_seconds=settings.cache_ttl_s,
    )

    retriever = _CountingRetriever(chunks)
    doc_ids = {c.document_id: "doc.txt" for c in chunks}
    svc = GenerationService(
        retriever=retriever,
        llm=FakeLLM(responses=["Cached answer [1].", "Second answer [1].", "Third answer [1]."]),
        context_builder=ContextBuilder(token_counter=WhitespaceTokenCounter(), token_budget=500),
        document_lookup=InMemoryDocumentLookup(doc_ids),
        settings=settings,
    )
    app.dependency_overrides[get_generation_service] = lambda: svc
    return app, retriever


def test_query_cache_hit_miss_and_metrics(app_factory: Callable[..., FastAPI]) -> None:
    doc_id = uuid.uuid4()
    chunks = [
        RetrievedChunk(
            chunk_id=uuid.uuid4(),
            document_id=doc_id,
            text="Some grounded text.",
            score=0.9,
            source="dense",
            page=1,
            section="S1",
        )
    ]
    app, retriever = _setup_query_app(app_factory, chunks)
    client = TestClient(app)

    r1 = client.post(
        "/v1/query",
        json={"question": "What is this?", "k": 5},
        headers={"X-API-Key": "test-key"},
    )
    assert r1.status_code == 200
    assert r1.json()["cached"] is False
    assert retriever.calls == 1

    r2 = client.post(
        "/v1/query",
        json={"question": "  what is this? ", "k": 5},
        headers={"X-API-Key": "test-key"},
    )
    assert r2.status_code == 200
    assert r2.json()["cached"] is True
    assert r2.json()["answer"] == r1.json()["answer"]
    assert retriever.calls == 1

    metrics_text = client.get("/metrics").text
    assert "rag_cache_hits_total 1.0" in metrics_text
    assert "rag_cache_misses_total 1.0" in metrics_text


def test_refused_answers_are_not_cached(app_factory: Callable[..., FastAPI]) -> None:
    app, retriever = _setup_query_app(app_factory, chunks=[])
    client = TestClient(app)

    r1 = client.post(
        "/v1/query",
        json={"question": "Anything?", "k": 5},
        headers={"X-API-Key": "test-key"},
    )
    r2 = client.post(
        "/v1/query",
        json={"question": "Anything?", "k": 5},
        headers={"X-API-Key": "test-key"},
    )
    assert r1.status_code == 200
    assert r1.json()["refused"] is True
    assert r1.json()["cached"] is False
    assert r2.json()["refused"] is True
    assert r2.json()["cached"] is False
    assert retriever.calls == 2


def test_streaming_bypasses_cache(app_factory: Callable[..., FastAPI]) -> None:
    doc_id = uuid.uuid4()
    chunks = [
        RetrievedChunk(
            chunk_id=uuid.uuid4(),
            document_id=doc_id,
            text="Streaming text.",
            score=0.9,
            source="dense",
            page=1,
            section="S1",
        )
    ]
    app, retriever = _setup_query_app(app_factory, chunks)
    client = TestClient(app)

    # Populate cache first
    r1 = client.post(
        "/v1/query",
        json={"question": "Stream test?", "k": 5, "stream": False},
        headers={"X-API-Key": "test-key"},
    )
    assert r1.status_code == 200
    assert retriever.calls == 1

    # Streaming request must bypass cache and invoke retriever again
    r_stream = client.post(
        "/v1/query",
        json={"question": "Stream test?", "k": 5, "stream": True},
        headers={"X-API-Key": "test-key"},
    )
    assert r_stream.status_code == 200
    assert "event: done" in r_stream.text
    assert retriever.calls == 2


def test_cache_invalidated_on_upload_and_delete(
    app_factory: Callable[..., FastAPI],
    fake_doc_repo: InMemoryDocRepo,
) -> None:
    doc_id = uuid.uuid4()
    chunks = [
        RetrievedChunk(
            chunk_id=uuid.uuid4(),
            document_id=doc_id,
            text="Grounded text.",
            score=0.9,
            source="dense",
            page=1,
            section="S1",
        )
    ]
    app, retriever = _setup_query_app(app_factory, chunks)
    client = TestClient(app)

    # Warm cache
    r1 = client.post(
        "/v1/query",
        json={"question": "What?", "k": 5},
        headers={"X-API-Key": "test-key"},
    )
    assert r1.json()["cached"] is False
    assert retriever.calls == 1

    # Upload invalidates cache
    upload_resp = client.post(
        "/v1/documents",
        files={"file": ("hello.txt", b"Hello world content for testing.", "text/plain")},
        headers={"X-API-Key": "test-key"},
    )
    assert upload_resp.status_code == 202

    r2 = client.post(
        "/v1/query",
        json={"question": "What?", "k": 5},
        headers={"X-API-Key": "test-key"},
    )
    assert r2.json()["cached"] is False
    assert retriever.calls == 2

    # Seed a doc in the fake repo and delete it -> invalidates cache again
    del_doc_id = uuid.uuid4()
    now = datetime.now(tz=UTC)
    fake_doc_repo.add(
        Document(
            id=del_doc_id,
            filename="del.txt",
            content_hash="abc123",
            status=DocumentStatus.READY,
            metadata={},
            created_at=now,
            updated_at=now,
        )
    )
    del_resp = client.delete(
        f"/v1/documents/{del_doc_id}",
        headers={"X-API-Key": "test-key"},
    )
    assert del_resp.status_code == 204

    r3 = client.post(
        "/v1/query",
        json={"question": "What?", "k": 5},
        headers={"X-API-Key": "test-key"},
    )
    assert r3.json()["cached"] is False
    assert retriever.calls == 3
