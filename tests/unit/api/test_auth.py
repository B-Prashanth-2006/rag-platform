"""Unit tests for API authentication."""

from __future__ import annotations

from fastapi.testclient import TestClient

from rag.config import Settings
from rag.main import create_app


def test_health_check_is_public_without_api_key() -> None:
    settings = Settings(api_keys=["secret-key-1"])
    app = create_app(settings)
    client = TestClient(app)

    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_missing_api_key_returns_401() -> None:
    settings = Settings(api_keys=["secret-key-1"])
    app = create_app(settings)
    client = TestClient(app)

    response = client.get("/v1/documents")
    assert response.status_code == 401
    data = response.json()
    assert "error" in data
    assert data["error"]["code"] == "unauthorized"
    assert "request_id" in data["error"]
    assert response.headers.get("X-Request-ID") == data["error"]["request_id"]


def test_invalid_api_key_returns_401() -> None:
    settings = Settings(api_keys=["secret-key-1"])
    app = create_app(settings)
    client = TestClient(app)

    response = client.get("/v1/documents", headers={"X-API-Key": "wrong-key"})
    assert response.status_code == 401
    data = response.json()
    assert "error" in data
    assert data["error"]["code"] == "unauthorized"
    assert "request_id" in data["error"]


def test_valid_api_key_allows_access() -> None:
    settings = Settings(api_keys=["secret-key-1", "secret-key-2"])
    app = create_app(settings)
    client = TestClient(app)

    response = client.get("/v1/documents", headers={"X-API-Key": "secret-key-2"})
    # Status code should not be 401
    assert response.status_code != 401
