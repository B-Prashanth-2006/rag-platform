"""Unit tests for API authentication."""

from __future__ import annotations

from collections.abc import Callable

from fastapi import FastAPI
from fastapi.testclient import TestClient

from rag.config import Settings


def test_health_check_is_public_without_api_key(app_factory: Callable[..., FastAPI]) -> None:
    settings = Settings(api_keys=["secret-key-1"])
    app = app_factory(settings)
    client = TestClient(app)

    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_missing_api_key_returns_401(app_factory: Callable[..., FastAPI]) -> None:
    settings = Settings(api_keys=["secret-key-1"])
    app = app_factory(settings)
    client = TestClient(app)

    response = client.get("/v1/documents")
    assert response.status_code == 401
    data = response.json()
    assert "error" in data
    assert data["error"]["code"] == "unauthorized"
    assert "request_id" in data["error"]
    assert response.headers.get("X-Request-ID") == data["error"]["request_id"]


def test_invalid_api_key_returns_401(app_factory: Callable[..., FastAPI]) -> None:
    settings = Settings(api_keys=["secret-key-1"])
    app = app_factory(settings)
    client = TestClient(app)

    response = client.get("/v1/documents", headers={"X-API-Key": "wrong-key"})
    assert response.status_code == 401
    data = response.json()
    assert "error" in data
    assert data["error"]["code"] == "unauthorized"
    assert "request_id" in data["error"]


def test_valid_api_key_allows_access(app_factory: Callable[..., FastAPI]) -> None:
    settings = Settings(api_keys=["secret-key-1", "secret-key-2"])
    app = app_factory(settings)
    client = TestClient(app)

    response = client.get("/v1/documents", headers={"X-API-Key": "secret-key-2"})
    # Status code should not be 401
    assert response.status_code != 401
