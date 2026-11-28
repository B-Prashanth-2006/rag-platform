"""Pipeline indexer coordinating background ingestion, chunking, embedding, and indexing."""

from __future__ import annotations

import contextlib
import logging
import uuid
from datetime import UTC, datetime

from rag.domain.entities import (
    Chunk,
    DocumentStatus,
    VectorRecord,
)
from rag.domain.errors import ExtractionError
from rag.domain.interfaces import (
    Chunker,
    ChunkRepository,
    DocumentRepository,
    Embedder,
    JobRepository,
    SparseIndex,
    VectorStore,
)
from rag.ingestion.cleaning import clean_document
from rag.ingestion.registry import ExtractorRegistry
from rag.observability.cache import ResponseCache
from rag.observability.metrics import Metrics

logger = logging.getLogger(__name__)


class PipelineIndexer:
    """Coordinates background document extraction, chunking, embedding, and indexing."""

    def __init__(
        self,
        doc_repo: DocumentRepository,
        job_repo: JobRepository,
        chunk_repo: ChunkRepository,
        registry: ExtractorRegistry,
        chunker: Chunker,
        embedder: Embedder,
        vector_store: VectorStore,
        sparse_index: SparseIndex,
        metrics: Metrics | None = None,
        response_cache: ResponseCache | None = None,
    ) -> None:
        self.doc_repo = doc_repo
        self.job_repo = job_repo
        self.chunk_repo = chunk_repo
        self.registry = registry
        self.chunker = chunker
        self.embedder = embedder
        self.vector_store = vector_store
        self.sparse_index = sparse_index
        self.metrics = metrics
        self.response_cache = response_cache

    def index_document(
        self,
        document_id: uuid.UUID,
        job_id: uuid.UUID,
        filename: str,
        data: bytes,
    ) -> None:
        """Process document through extraction, chunking, embedding, and indexing stages."""
        started_at = datetime.now(tz=UTC)
        self.job_repo.mark_running(job_id, started_at=started_at)

        try:
            raw_doc = self.registry.extract(data, filename)
            cleaned_doc = clean_document(raw_doc)
            drafts = self.chunker.chunk(cleaned_doc)
            if not drafts:
                raise ExtractionError("Document contains no extractable text.")

            chunks: list[Chunk] = []
            for d in drafts:
                chunks.append(
                    Chunk(
                        id=uuid.uuid4(),
                        document_id=document_id,
                        index=d.index,
                        text=d.text,
                        page=d.page,
                        section=d.section,
                        token_count=d.token_count,
                        embedding_model_version=self.embedder.info.version,
                    )
                )

            if chunks:
                vectors = self.embedder.embed_passages([c.text for c in chunks])
                self.chunk_repo.add_many(chunks)

                records = [
                    VectorRecord(
                        chunk_id=c.id,
                        vector=v,
                        document_id=document_id,
                        metadata={"document_id": str(document_id)},
                    )
                    for c, v in zip(chunks, vectors, strict=True)
                ]
                self.vector_store.add(records)
                self.sparse_index.add(chunks)

            finished_at = datetime.now(tz=UTC)
            self.job_repo.mark_succeeded(job_id, finished_at=finished_at)
            self.doc_repo.update_status(document_id, DocumentStatus.READY)
            if self.metrics is not None and chunks:
                self.metrics.set_indexed_chunks(self.vector_store.count())
            if self.response_cache is not None:
                self.response_cache.bump_index_version()
        except Exception as exc:
            finished_at = datetime.now(tz=UTC)
            logger.exception("Pipeline indexing failed for document %s: %s", document_id, exc)
            with contextlib.suppress(Exception):
                self.vector_store.delete_document(document_id)
            with contextlib.suppress(Exception):
                self.sparse_index.delete_document(document_id)
            with contextlib.suppress(Exception):
                self.chunk_repo.delete_by_document(document_id)
            short_error = (str(exc).strip() or type(exc).__name__)[:300]
            self.job_repo.mark_failed(job_id, error=short_error, finished_at=finished_at)
            self.doc_repo.update_status(document_id, DocumentStatus.FAILED)
