"""Integration test for document upload and lifecycle against Postgres."""

from __future__ import annotations

import io
import uuid
from collections.abc import Generator
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient
from sqlalchemy import Engine
from sqlalchemy.orm import Session

from rag.api.deps import (
    get_chunker,
    get_db_session,
    get_embedder,
    get_sparse_index,
    get_vector_store,
)
from rag.chunking.fixed import FixedWindowChunker
from rag.chunking.tokenizer import WhitespaceTokenCounter
from rag.config import Settings
from rag.domain.entities import DocumentStatus, JobStatus
from rag.embeddings.fake import FakeEmbedder
from rag.main import create_app
from rag.retrieval.bm25 import Bm25Index
from rag.vectorstore.faiss_store import FaissVectorStore


def test_document_api_lifecycle_with_postgres(
    engine: Engine,
    tmp_path: Path,
) -> None:
    settings = Settings(
        api_keys=["integration-key"],
        upload_dir=str(tmp_path / "uploads"),
    )
    app = create_app(settings)

    # Provide DB sessions pointing to the testcontainer Postgres
    def _override_db_session() -> Generator[Any, None, None]:
        with Session(engine) as s:
            yield s
            s.commit()

    embedder = FakeEmbedder(dimension=16)
    vector_store = FaissVectorStore(
        dimension=16,
        index_dir=tmp_path / "faiss",
        index_type="flat",
    )
    sparse_index = Bm25Index()
    tokenizer = WhitespaceTokenCounter()
    chunker = FixedWindowChunker(token_counter=tokenizer, chunk_size=100, chunk_overlap=10)
    app.state.embedder = embedder
    app.state.token_counter = tokenizer
    app.state.chunker = chunker

    app.dependency_overrides[get_db_session] = _override_db_session
    app.dependency_overrides[get_embedder] = lambda: embedder
    app.dependency_overrides[get_vector_store] = lambda: vector_store
    app.dependency_overrides[get_sparse_index] = lambda: sparse_index
    app.dependency_overrides[get_chunker] = lambda: chunker

    client = TestClient(app)
    headers = {"X-API-Key": "integration-key"}

    content = b"# Postgres Document\nThis markdown file tests real DB persistence."
    files = {"file": ("pg_test.md", io.BytesIO(content), "text/markdown")}

    # 1. Upload
    res_upload = client.post("/v1/documents", files=files, headers=headers)
    assert res_upload.status_code == 202
    up_data = res_upload.json()
    assert up_data["duplicate"] is False
    doc_id = uuid.UUID(up_data["document_id"])
    job_id = uuid.UUID(up_data["job_id"])

    # 2. Check Job status
    res_job = client.get(f"/v1/jobs/{job_id}", headers=headers)
    assert res_job.status_code == 200
    job_data = res_job.json()
    assert job_data["status"] == JobStatus.SUCCEEDED.value
    assert job_data["error"] is None
    assert job_data["started_at"] is not None
    assert job_data["finished_at"] is not None

    # 3. Check document list
    res_list = client.get("/v1/documents", headers=headers)
    assert res_list.status_code == 200
    list_data = res_list.json()
    assert list_data["total"] == 1
    assert len(list_data["items"]) == 1
    assert list_data["items"][0]["id"] == str(doc_id)
    assert list_data["items"][0]["status"] == DocumentStatus.READY.value

    # Vectors and BM25 index must be populated
    assert vector_store.count() > 0
    assert sparse_index.count() > 0

    # 4. Check duplicate upload
    files_dup = {"file": ("pg_test_dup.md", io.BytesIO(content), "text/markdown")}
    res_dup = client.post("/v1/documents", files=files_dup, headers=headers)
    assert res_dup.status_code == 202
    dup_data = res_dup.json()
    assert dup_data["duplicate"] is True
    assert dup_data["job_id"] is None
    assert dup_data["document_id"] == str(doc_id)

    # 5. Delete document
    res_del = client.delete(f"/v1/documents/{doc_id}", headers=headers)
    assert res_del.status_code == 204

    # 6. Verify deleted from DB, vectors, and BM25
    res_list_after = client.get("/v1/documents", headers=headers)
    assert res_list_after.status_code == 200
    assert res_list_after.json()["total"] == 0
    assert vector_store.count() == 0
    assert sparse_index.count() == 0
