"""Pydantic schemas for API request and response bodies."""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class DocumentUploadResponse(BaseModel):
    """Response returned upon uploading a document."""

    model_config = ConfigDict(extra="forbid")

    job_id: uuid.UUID | None = Field(
        default=None,
        description="ID of the background ingestion job, or None if duplicate.",
    )
    document_id: uuid.UUID = Field(description="ID of the created or existing document.")
    duplicate: bool = Field(description="True if identical content hash was already ingested.")


class JobResponse(BaseModel):
    """Response containing status and timing for an ingestion job."""

    model_config = ConfigDict(extra="forbid")

    id: uuid.UUID
    document_id: uuid.UUID
    status: str
    error: str | None = None
    started_at: datetime | None = None
    finished_at: datetime | None = None


class DocumentItemResponse(BaseModel):
    """Item representation in document listing."""

    model_config = ConfigDict(extra="forbid")

    id: uuid.UUID
    filename: str
    content_hash: str
    status: str
    metadata: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime
    updated_at: datetime


class DocumentListResponse(BaseModel):
    """Paginated list of documents."""

    model_config = ConfigDict(extra="forbid")

    items: list[DocumentItemResponse]
    total: int
    limit: int
    offset: int
