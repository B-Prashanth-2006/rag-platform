"""Unit tests for GET /metrics endpoint and API metric recording."""

from __future__ import annotations

import uuid
from collections.abc import Callable

from fastapi import FastAPI
from fastapi.testclient import TestClient

from rag.api.deps import get_generation_service
from rag.chunking.tokenizer import WhitespaceTokenCounter
from rag.config import Settings
from rag.domain.entities import (
    RetrievalFilter,
    RetrievalResult,
    RetrievedChunk,
    StageTrace,
)
from rag.generation.context import ContextBuilder
from rag.generation.fake import FakeLLM
from rag.generation.fakes import InMemoryDocumentLookup
from rag.generation.service import GenerationService
from rag.observability.metrics import Metrics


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
            trace=[
                StageTrace(stage="dense", latency_ms=2.5, results=[]),
                StageTrace(stage="reranked", latency_ms=1.5, results=[]),
            ],
        )


def test_metrics_endpoint_requires_api_key_when_not_public(
    app_factory: Callable[..., FastAPI],
) -> None:
    settings = Settings(api_keys=["secret-key"], metrics_public=False)
    app = app_factory(settings)
    client = TestClient(app)

    unauth = client.get("/metrics")
    assert unauth.status_code == 401

    auth = client.get("/metrics", headers={"X-API-Key": "secret-key"})
    assert auth.status_code == 200
    assert "text/plain" in auth.headers["content-type"]
    assert "rag_requests_total" in auth.text


def test_metrics_endpoint_public_when_configured(
    app_factory: Callable[..., FastAPI],
) -> None:
    settings = Settings(api_keys=["secret-key"], metrics_public=True)
    app = app_factory(settings)
    client = TestClient(app)

    resp = client.get("/metrics")
    assert resp.status_code == 200
    assert "rag_requests_total" in resp.text


def test_metrics_use_route_template_and_record_stage_latencies(
    app_factory: Callable[..., FastAPI],
) -> None:
    settings = Settings(api_keys=["test-key"], metrics_public=True, min_score_dense=0.1)
    app = app_factory(settings)
    app.state.metrics = Metrics()

    doc_id = uuid.uuid4()
    chunk_id = uuid.uuid4()
    chunks = [
        RetrievedChunk(
            chunk_id=chunk_id,
            document_id=doc_id,
            text="FastAPI is a Python web framework.",
            score=0.9,
            source="dense",
            page=1,
            section="Intro",
        )
    ]
    doc_lookup = InMemoryDocumentLookup({doc_id: "guide.txt"})
    svc = GenerationService(
        retriever=_StubRetriever(chunks),
        llm=FakeLLM(responses=["FastAPI is a Python web framework [1]."]),
        context_builder=ContextBuilder(token_counter=WhitespaceTokenCounter(), token_budget=500),
        document_lookup=doc_lookup,
        settings=settings,
    )
    app.dependency_overrides[get_generation_service] = lambda: svc

    client = TestClient(app)

    # Hit a parameterized route with a UUID -> label must be template, not raw UUID
    missing_job_id = uuid.uuid4()
    job_resp = client.get(f"/v1/jobs/{missing_job_id}", headers={"X-API-Key": "test-key"})
    assert job_resp.status_code == 404

    # Hit /v1/query to populate stage latency histograms
    query_resp = client.post(
        "/v1/query",
        json={"question": "What is FastAPI?", "k": 5},
        headers={"X-API-Key": "test-key"},
    )
    assert query_resp.status_code == 200

    metrics_text = client.get("/metrics").text
    assert 'route="/v1/jobs/{job_id}"' in metrics_text
    assert str(missing_job_id) not in metrics_text
    assert 'rag_errors_total{code="not_found"} 1.0' in metrics_text
    assert 'rag_stage_latency_seconds_count{stage="retrieve"} 1.0' in metrics_text
    assert 'rag_stage_latency_seconds_count{stage="rerank"} 1.0' in metrics_text
    assert 'rag_stage_latency_seconds_count{stage="context"} 1.0' in metrics_text
    assert 'rag_stage_latency_seconds_count{stage="generate"} 1.0' in metrics_text


def test_metrics_increment_refusals_counter(
    app_factory: Callable[..., FastAPI],
) -> None:
    settings = Settings(api_keys=["test-key"], metrics_public=True, min_score_dense=0.5)
    app = app_factory(settings)
    app.state.metrics = Metrics()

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
        json={"question": "Unknown topic?", "k": 5},
        headers={"X-API-Key": "test-key"},
    )
    assert resp.status_code == 200
    assert resp.json()["refused"] is True

    metrics_text = client.get("/metrics").text
    assert "rag_refusals_total 1.0" in metrics_text
