"""Unit tests for in-memory rate limiting."""

from __future__ import annotations

from collections.abc import Callable

from fastapi import FastAPI
from fastapi.testclient import TestClient

from rag.config import Settings


def test_rate_limit_allows_under_threshold(app_factory: Callable[..., FastAPI]) -> None:
    settings = Settings(api_keys=["test-key"], rate_limit_per_minute=5)
    app = app_factory(settings)
    client = TestClient(app)

    headers = {"X-API-Key": "test-key"}
    for _ in range(5):
        response = client.get("/v1/documents", headers=headers)
        assert response.status_code != 429


def test_rate_limit_blocks_above_threshold_with_retry_after(
    app_factory: Callable[..., FastAPI],
) -> None:
    settings = Settings(api_keys=["test-key"], rate_limit_per_minute=3)
    app = app_factory(settings)
    client = TestClient(app)

    headers = {"X-API-Key": "test-key"}
    for _ in range(3):
        res = client.get("/v1/documents", headers=headers)
        assert res.status_code != 429

    # 4th request must be rate limited
    blocked_res = client.get("/v1/documents", headers=headers)
    assert blocked_res.status_code == 429
    assert "Retry-After" in blocked_res.headers
    retry_after = int(blocked_res.headers["Retry-After"])
    assert retry_after >= 1

    data = blocked_res.json()
    assert data["error"]["code"] == "rate_limit_exceeded"
    assert "request_id" in data["error"]


def test_rate_limit_separate_per_api_key(app_factory: Callable[..., FastAPI]) -> None:
    settings = Settings(api_keys=["key-a", "key-b"], rate_limit_per_minute=2)
    app = app_factory(settings)
    client = TestClient(app)

    # Exhaust key-a
    client.get("/v1/documents", headers={"X-API-Key": "key-a"})
    client.get("/v1/documents", headers={"X-API-Key": "key-a"})
    res_a = client.get("/v1/documents", headers={"X-API-Key": "key-a"})
    assert res_a.status_code == 429

    # key-b should still be allowed
    res_b = client.get("/v1/documents", headers={"X-API-Key": "key-b"})
    assert res_b.status_code != 429
