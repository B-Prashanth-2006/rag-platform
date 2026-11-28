"""Document management routes."""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated

from fastapi import (
    APIRouter,
    BackgroundTasks,
    Depends,
    File,
    Query,
    UploadFile,
    status,
)

from rag.api.deleter import DocumentDeleter
from rag.api.deps import (
    get_app_settings,
    get_document_counter,
    get_document_deleter,
    get_document_repo,
    get_extractor_registry,
    get_job_repo,
    get_pipeline_indexer,
    get_response_cache,
)
from rag.api.indexer import PipelineIndexer
from rag.api.rate_limit import check_rate_limit
from rag.api.schemas import (
    DocumentItemResponse,
    DocumentListResponse,
    DocumentUploadResponse,
)
from rag.config import Settings
from rag.db.repositories.document_counter import DocumentCounter
from rag.domain.entities import Document, DocumentStatus, IngestionJob, JobStatus
from rag.domain.errors import FileTooLargeError
from rag.domain.interfaces import DocumentRepository, JobRepository
from rag.ingestion.cleaning import compute_content_hash
from rag.ingestion.registry import ExtractorRegistry
from rag.observability.cache import ResponseCache

router = APIRouter(
    prefix="/documents",
    tags=["documents"],
    dependencies=[Depends(check_rate_limit)],
)


@router.post(
    "",
    status_code=status.HTTP_202_ACCEPTED,
    response_model=DocumentUploadResponse,
    summary="Upload and ingest a document",
    description="Validates and uploads a document, queuing background extraction and indexing.",
)
async def upload_document(
    background_tasks: BackgroundTasks,
    file: Annotated[UploadFile, File(...)],
    doc_repo: Annotated[DocumentRepository, Depends(get_document_repo)],
    job_repo: Annotated[JobRepository, Depends(get_job_repo)],
    indexer: Annotated[PipelineIndexer, Depends(get_pipeline_indexer)],
    registry: Annotated[ExtractorRegistry, Depends(get_extractor_registry)],
    settings: Annotated[Settings, Depends(get_app_settings)],
    response_cache: Annotated[ResponseCache | None, Depends(get_response_cache)],
) -> DocumentUploadResponse:
    filename = file.filename or "unknown"
    registry.get(filename)

    data = await file.read()
    max_bytes = settings.max_upload_mb * 1024 * 1024
    if len(data) > max_bytes:
        raise FileTooLargeError(size_bytes=len(data), max_bytes=max_bytes)

    content_hash = compute_content_hash(data)
    existing_doc = doc_repo.get_by_hash(content_hash)

    if existing_doc is not None and existing_doc.status != DocumentStatus.FAILED:
        return DocumentUploadResponse(
            job_id=None,
            document_id=existing_doc.id,
            duplicate=True,
        )

    now = datetime.now(tz=UTC)
    if existing_doc is not None and existing_doc.status == DocumentStatus.FAILED:
        doc_id = existing_doc.id
        doc_repo.update_status(doc_id, DocumentStatus.PROCESSING)
    else:
        doc_id = uuid.uuid4()
        new_doc = Document(
            id=doc_id,
            filename=filename,
            content_hash=content_hash,
            status=DocumentStatus.PROCESSING,
            metadata={},
            created_at=now,
            updated_at=now,
        )
        doc_repo.add(new_doc)

    job_id = uuid.uuid4()
    job = IngestionJob(
        id=job_id,
        document_id=doc_id,
        status=JobStatus.QUEUED,
        error=None,
        started_at=None,
        finished_at=None,
    )
    job_repo.create(job)

    # Store file to disk
    upload_dir = Path(settings.upload_dir)
    upload_dir.mkdir(parents=True, exist_ok=True)
    file_path = upload_dir / f"{doc_id}_{filename}"
    file_path.write_bytes(data)

    # Enqueue background task
    if response_cache is not None:
        response_cache.bump_index_version()

    background_tasks.add_task(
        indexer.index_document,
        document_id=doc_id,
        job_id=job_id,
        filename=filename,
        data=data,
    )

    return DocumentUploadResponse(
        job_id=job_id,
        document_id=doc_id,
        duplicate=False,
    )


@router.get(
    "",
    response_model=DocumentListResponse,
    summary="List documents",
    description="Return a paginated list of ingested documents, optionally filtered by status.",
)
def list_documents(
    doc_repo: Annotated[DocumentRepository, Depends(get_document_repo)],
    counter: Annotated[DocumentCounter, Depends(get_document_counter)],
    limit: Annotated[int, Query(ge=1, le=100)] = 10,
    offset: Annotated[int, Query(ge=0)] = 0,
    status: Annotated[DocumentStatus | None, Query()] = None,
) -> DocumentListResponse:
    docs = doc_repo.list(limit=limit, offset=offset, status=status)
    total = counter.count(status=status)

    items = [
        DocumentItemResponse(
            id=d.id,
            filename=d.filename,
            content_hash=d.content_hash,
            status=d.status.value,
            metadata=d.metadata,
            created_at=d.created_at,
            updated_at=d.updated_at,
        )
        for d in docs
    ]
    return DocumentListResponse(
        items=items,
        total=total,
        limit=limit,
        offset=offset,
    )


@router.delete(
    "/{document_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Delete a document",
    description="Remove a document and its associated chunks, vectors, BM25 entries, and file.",
)
def delete_document(
    document_id: uuid.UUID,
    deleter: Annotated[DocumentDeleter, Depends(get_document_deleter)],
) -> None:
    deleter.delete(document_id)
