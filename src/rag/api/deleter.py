"""Document deletion service coordinating vector store, sparse index, disk, and database cleanup."""

from __future__ import annotations

import logging
import uuid
from pathlib import Path

from rag.domain.errors import DocumentNotFoundError
from rag.domain.interfaces import DocumentRepository, SparseIndex, VectorStore
from rag.observability.cache import ResponseCache
from rag.observability.metrics import Metrics

logger = logging.getLogger(__name__)


class DocumentDeleter:
    """Service responsible for deleting documents and their associated artifacts."""

    def __init__(
        self,
        doc_repo: DocumentRepository,
        vector_store: VectorStore,
        sparse_index: SparseIndex,
        upload_dir: str | Path,
        metrics: Metrics | None = None,
        response_cache: ResponseCache | None = None,
    ) -> None:
        self.doc_repo = doc_repo
        self.vector_store = vector_store
        self.sparse_index = sparse_index
        self.upload_dir = Path(upload_dir)
        self.metrics = metrics
        self.response_cache = response_cache

    def delete(self, document_id: uuid.UUID) -> None:
        """Delete a document and all related vectors, sparse index entries, files, and DB record.

        Execution order:
        1. Existence check (raises DocumentNotFoundError if missing)
        2. Vector store deletion
        3. Sparse index deletion
        4. File cleanup (logs a warning on OSError)
        5. Database row deletion
        """
        doc = self.doc_repo.get(document_id)
        if doc is None:
            raise DocumentNotFoundError(document_id)

        self.vector_store.delete_document(document_id)
        self.sparse_index.delete_document(document_id)

        for p in self.upload_dir.glob(f"{document_id}_*"):
            try:
                p.unlink()
            except OSError as exc:
                logger.warning("Failed to delete document file %s: %s", p, exc)

        self.doc_repo.delete(document_id)
        if self.metrics is not None:
            self.metrics.set_indexed_chunks(self.vector_store.count())
        if self.response_cache is not None:
            self.response_cache.bump_index_version()
