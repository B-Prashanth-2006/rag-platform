"""Document deletion service coordinating vector store, sparse index, disk, and database cleanup."""

from __future__ import annotations

import logging
import uuid
from pathlib import Path

from rag.domain.errors import DocumentNotFoundError
from rag.domain.interfaces import DocumentRepository, SparseIndex, VectorStore

logger = logging.getLogger(__name__)


class DocumentDeleter:
    """Service responsible for deleting documents and their associated artifacts."""

    def __init__(
        self,
        doc_repo: DocumentRepository,
        vector_store: VectorStore,
        sparse_index: SparseIndex,
        upload_dir: str | Path,
    ) -> None:
        self.doc_repo = doc_repo
        self.vector_store = vector_store
        self.sparse_index = sparse_index
        self.upload_dir = Path(upload_dir)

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
