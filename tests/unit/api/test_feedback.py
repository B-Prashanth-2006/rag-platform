"""Unit tests for POST /v1/feedback."""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from typing import Any

from fastapi.testclient import TestClient
from tests.unit.conftest import InMemoryQueryLogRepo

from rag.config import Settings
from rag.domain.entities import QueryLog


def test_feedback_success_without_comment(
    app_factory: Any,
    fake_query_log_repo: InMemoryQueryLogRepo,
) -> None:
    settings = Settings(api_keys=["test-key"])
    app = app_factory(settings, query_log_repo=fake_query_log_repo)
    client = TestClient(app)

    log_id = uuid.uuid4()
    log = QueryLog(
        id=log_id,
        query="What is RAG?",
        retrieved_chunk_ids=[uuid.uuid4()],
        latency_ms=120,
        answer="RAG is Retrieval-Augmented Generation.",
        feedback=None,
        created_at=datetime.now(UTC),
    )
    fake_query_log_repo.add(log)

    response = client.post(
        "/v1/feedback",
        headers={"X-API-Key": "test-key"},
        json={"query_log_id": str(log_id), "feedback": "up"},
    )
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}
    assert fake_query_log_repo.logs[log_id].feedback == "up"


def test_feedback_success_with_comment(
    app_factory: Any,
    fake_query_log_repo: InMemoryQueryLogRepo,
) -> None:
    settings = Settings(api_keys=["test-key"])
    app = app_factory(settings, query_log_repo=fake_query_log_repo)
    client = TestClient(app)

    log_id = uuid.uuid4()
    log = QueryLog(
        id=log_id,
        query="What is RAG?",
        retrieved_chunk_ids=[uuid.uuid4()],
        latency_ms=120,
        answer="RAG is Retrieval-Augmented Generation.",
        feedback=None,
        created_at=datetime.now(UTC),
    )
    fake_query_log_repo.add(log)

    response = client.post(
        "/v1/feedback",
        headers={"X-API-Key": "test-key"},
        json={"query_log_id": str(log_id), "feedback": "down", "comment": "Too brief"},
    )
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}
    assert fake_query_log_repo.logs[log_id].feedback == "down: Too brief"


def test_feedback_unknown_log_id_returns_404(app_factory: Any) -> None:
    settings = Settings(api_keys=["test-key"])
    app = app_factory(settings)
    client = TestClient(app)

    response = client.post(
        "/v1/feedback",
        headers={"X-API-Key": "test-key"},
        json={"query_log_id": str(uuid.uuid4()), "feedback": "up"},
    )
    assert response.status_code == 404
    data = response.json()
    assert data["error"]["code"] == "not_found"


def test_feedback_invalid_payload_returns_422(app_factory: Any) -> None:
    settings = Settings(api_keys=["test-key"])
    app = app_factory(settings)
    client = TestClient(app)

    # Invalid feedback value (not up or down)
    response = client.post(
        "/v1/feedback",
        headers={"X-API-Key": "test-key"},
        json={"query_log_id": str(uuid.uuid4()), "feedback": "neutral"},
    )
    assert response.status_code == 422
    data = response.json()
    assert data["error"]["code"] == "validation_error"
