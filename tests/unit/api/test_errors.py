"""Unit tests for consistent API error responses."""

from __future__ import annotations

import uuid
from collections.abc import Callable

from fastapi import APIRouter, FastAPI
from fastapi.testclient import TestClient

from rag.config import Settings
from rag.domain.errors import (
    DocumentNotFoundError,
    FileTooLargeError,
    JobNotFoundError,
    LLMTimeoutError,
    LLMUnavailableError,
    UnsupportedFileTypeError,
)


def test_error_envelope_for_not_found(app_factory: Callable[..., FastAPI]) -> None:
    settings = Settings(api_keys=["test-key"])
    app = app_factory(settings)
    client = TestClient(app)

    missing_id = uuid.uuid4()
    response = client.get(f"/v1/jobs/{missing_id}", headers={"X-API-Key": "test-key"})
    assert response.status_code == 404
    data = response.json()
    assert "error" in data
    assert data["error"]["code"] == "not_found"
    assert "request_id" in data["error"]
    assert len(data["error"]["request_id"]) > 0


def test_error_envelope_for_validation_error(app_factory: Callable[..., FastAPI]) -> None:
    settings = Settings(api_keys=["test-key"])
    app = app_factory(settings)
    client = TestClient(app)

    # Invalid query parameter type
    response = client.get("/v1/documents?limit=invalid", headers={"X-API-Key": "test-key"})
    assert response.status_code == 422
    data = response.json()
    assert "error" in data
    assert data["error"]["code"] == "validation_error"
    assert "request_id" in data["error"]


def test_error_envelope_for_domain_exceptions(app_factory: Callable[..., FastAPI]) -> None:
    settings = Settings(api_keys=["test-key"])
    app = app_factory(settings)

    # Create dummy routes to test exception handling for domain exceptions
    dummy_router = APIRouter(prefix="/v1/test-errors")

    @dummy_router.get("/file-too-large")
    def raise_large() -> None:
        raise FileTooLargeError(size_bytes=1000, max_bytes=500)

    @dummy_router.get("/unsupported-type")
    def raise_type() -> None:
        raise UnsupportedFileTypeError(filename="test.exe")

    @dummy_router.get("/doc-not-found")
    def raise_not_found() -> None:
        raise DocumentNotFoundError(doc_id=uuid.uuid4())

    @dummy_router.get("/job-not-found")
    def raise_job_not_found() -> None:
        raise JobNotFoundError(job_id=uuid.uuid4())

    @dummy_router.get("/llm-unavailable")
    def raise_llm_unavail() -> None:
        raise LLMUnavailableError("Ollama connection refused")

    @dummy_router.get("/llm-timeout")
    def raise_llm_timeout() -> None:
        raise LLMTimeoutError("Ollama generation timed out")

    @dummy_router.get("/internal-crash")
    def raise_crash() -> None:
        raise RuntimeError("Database connection string leaked: secret_pwd")

    app.include_router(dummy_router)
    client = TestClient(app, raise_server_exceptions=False)
    headers = {"X-API-Key": "test-key"}

    # 413
    res_413 = client.get("/v1/test-errors/file-too-large", headers=headers)
    assert res_413.status_code == 413
    assert res_413.json()["error"]["code"] == "file_too_large"

    # 415
    res_415 = client.get("/v1/test-errors/unsupported-type", headers=headers)
    assert res_415.status_code == 415
    assert res_415.json()["error"]["code"] == "unsupported_file_type"

    # 404
    res_404_doc = client.get("/v1/test-errors/doc-not-found", headers=headers)
    assert res_404_doc.status_code == 404
    assert res_404_doc.json()["error"]["code"] == "not_found"

    res_404_job = client.get("/v1/test-errors/job-not-found", headers=headers)
    assert res_404_job.status_code == 404
    assert res_404_job.json()["error"]["code"] == "not_found"

    # 503
    res_503 = client.get("/v1/test-errors/llm-unavailable", headers=headers)
    assert res_503.status_code == 503
    assert res_503.json()["error"]["code"] == "service_unavailable"

    # 504
    res_504 = client.get("/v1/test-errors/llm-timeout", headers=headers)
    assert res_504.status_code == 504
    assert res_504.json()["error"]["code"] == "gateway_timeout"

    # 500 without internal leak
    res_500 = client.get("/v1/test-errors/internal-crash", headers=headers)
    assert res_500.status_code == 500
    assert res_500.json()["error"]["code"] == "internal_error"
    assert "secret_pwd" not in res_500.text
    assert "RuntimeError" not in res_500.text
