"""Ingestion jobs routes."""

from __future__ import annotations

import uuid
from typing import Annotated

from fastapi import APIRouter, Depends

from rag.api.deps import get_job_repo
from rag.api.rate_limit import check_rate_limit
from rag.api.schemas import JobResponse
from rag.domain.errors import JobNotFoundError
from rag.domain.interfaces import JobRepository

router = APIRouter(
    prefix="/jobs",
    tags=["jobs"],
    dependencies=[Depends(check_rate_limit)],
)


@router.get(
    "/{job_id}",
    response_model=JobResponse,
    summary="Get ingestion job status",
    description="Retrieve status, timings, and possible errors for an ingestion job.",
)
def get_job(
    job_id: uuid.UUID,
    job_repo: Annotated[JobRepository, Depends(get_job_repo)],
) -> JobResponse:
    job = job_repo.get(job_id)
    if job is None:
        raise JobNotFoundError(job_id)

    return JobResponse(
        id=job.id,
        document_id=job.document_id,
        status=job.status.value,
        error=job.error,
        started_at=job.started_at,
        finished_at=job.finished_at,
    )
