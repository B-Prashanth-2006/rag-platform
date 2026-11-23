"""Unit tests for /v1/jobs routes."""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from typing import Any

from fastapi.testclient import TestClient

from rag.api.deps import get_job_repo
from rag.config import Settings
from rag.domain.entities import IngestionJob, JobStatus
from rag.main import create_app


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


def test_get_job_success() -> None:
    settings = Settings(api_keys=["test-key"])
    app = create_app(settings)
    job_repo = InMemoryJobRepo()
    app.dependency_overrides[get_job_repo] = lambda: job_repo

    now = datetime.now(tz=UTC)
    job_id = uuid.uuid4()
    doc_id = uuid.uuid4()
    job = IngestionJob(
        id=job_id,
        document_id=doc_id,
        status=JobStatus.SUCCEEDED,
        error=None,
        started_at=now,
        finished_at=now,
    )
    job_repo.create(job)

    client = TestClient(app)
    response = client.get(f"/v1/jobs/{job_id}", headers={"X-API-Key": "test-key"})
    assert response.status_code == 200
    data = response.json()
    assert data["id"] == str(job_id)
    assert data["document_id"] == str(doc_id)
    assert data["status"] == "succeeded"
    assert data["error"] is None
    assert data["started_at"] is not None
    assert data["finished_at"] is not None


def test_get_job_not_found_returns_404() -> None:
    settings = Settings(api_keys=["test-key"])
    app = create_app(settings)
    job_repo = InMemoryJobRepo()
    app.dependency_overrides[get_job_repo] = lambda: job_repo

    client = TestClient(app)
    missing_id = uuid.uuid4()
    response = client.get(f"/v1/jobs/{missing_id}", headers={"X-API-Key": "test-key"})
    assert response.status_code == 404
    data = response.json()
    assert data["error"]["code"] == "not_found"
    assert "request_id" in data["error"]
