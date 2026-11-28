"""Pydantic schemas for API request and response bodies."""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator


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


class CitationResponse(BaseModel):
    """A source passage cited in an answer."""

    model_config = ConfigDict(extra="forbid")

    index: int
    document_id: uuid.UUID
    document_name: str
    page: int | None = None
    section: str | None = None
    text: str


class StageTraceResponse(BaseModel):
    """Diagnostic trace of an individual pipeline stage."""

    model_config = ConfigDict(extra="forbid")

    stage: str
    latency_ms: float
    results: list[tuple[uuid.UUID, float]] = Field(default_factory=list)
    invalid_citations: int = 0


class QueryRequest(BaseModel):
    """Request payload for answering a question."""

    model_config = ConfigDict(extra="forbid")

    question: str = Field(..., min_length=1, description="Question text to answer.")
    k: int = Field(default=5, ge=1, description="Number of retrieved chunks to consider.")
    document_ids: list[uuid.UUID] | None = Field(
        default=None,
        description="Optional list of document IDs to restrict retrieval to.",
    )
    stream: bool = Field(default=False, description="Whether to stream response tokens via SSE.")

    @field_validator("question")
    @classmethod
    def validate_question_non_whitespace(cls, v: str) -> str:
        stripped = v.strip()
        if not stripped:
            raise ValueError("question must not be empty or whitespace-only.")
        return stripped


class QueryResponse(BaseModel):
    """Response payload for a non-streaming query."""

    model_config = ConfigDict(extra="forbid")

    query_log_id: uuid.UUID
    answer: str
    refused: bool
    citations: list[CitationResponse]
    trace: list[StageTraceResponse]
    cached: bool = False


class FeedbackRequest(BaseModel):
    """Request payload for submitting feedback on a query log."""

    model_config = ConfigDict(extra="forbid")

    query_log_id: uuid.UUID
    feedback: str = Field(..., pattern=r"^(up|down)$", description="User rating: up or down.")
    comment: str | None = Field(default=None, description="Optional text comment.")


class FeedbackResponse(BaseModel):
    """Confirmation response for recorded feedback."""

    model_config = ConfigDict(extra="forbid")

    status: str = "ok"
