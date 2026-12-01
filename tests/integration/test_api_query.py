"""Integration test for document upload then query against Postgres."""

from __future__ import annotations

import io
import json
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
    get_llm,
    get_sparse_index,
    get_token_counter,
    get_vector_store,
)
from rag.chunking.fixed import FixedWindowChunker
from rag.chunking.tokenizer import WhitespaceTokenCounter
from rag.config import Settings
from rag.db.models import QueryLogOrm
from rag.domain.entities import JobStatus
from rag.embeddings.fake import FakeEmbedder
from rag.generation.fake import FakeLLM
from rag.main import create_app
from rag.retrieval.bm25 import Bm25Index
from rag.vectorstore.faiss_store import FaissVectorStore


def test_upload_then_query_integration(
    engine: Engine,
    tmp_path: Path,
) -> None:
    settings = Settings(
        api_keys=["integration-key"],
        upload_dir=str(tmp_path / "uploads"),
        min_score_dense=-1.0,  # Ensure fake embeddings pass score threshold
    )
    app = create_app(settings)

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
    llm = FakeLLM(responses=["According to [1], Apple Silicon is ARM based."])

    app.state.embedder = embedder
    app.state.token_counter = tokenizer
    app.state.chunker = chunker
    app.state.llm = llm

    app.dependency_overrides[get_db_session] = _override_db_session
    app.dependency_overrides[get_embedder] = lambda: embedder
    app.dependency_overrides[get_vector_store] = lambda: vector_store
    app.dependency_overrides[get_sparse_index] = lambda: sparse_index
    app.dependency_overrides[get_chunker] = lambda: chunker
    app.dependency_overrides[get_token_counter] = lambda: tokenizer
    app.dependency_overrides[get_llm] = lambda: llm

    client = TestClient(app)
    headers = {"X-API-Key": "integration-key"}

    # 1. Upload a document
    content = (
        b"# Apple Silicon\nApple Silicon processors are ARM-based microchips designed by Apple."
    )
    files = {"file": ("apple_silicon.md", io.BytesIO(content), "text/markdown")}
    res_upload = client.post("/v1/documents", files=files, headers=headers)
    assert res_upload.status_code == 202
    up_data = res_upload.json()
    doc_id = uuid.UUID(up_data["document_id"])
    job_id = uuid.UUID(up_data["job_id"])

    # 2. Check job status is succeeded
    res_job = client.get(f"/v1/jobs/{job_id}", headers=headers)
    assert res_job.status_code == 200
    assert res_job.json()["status"] == JobStatus.SUCCEEDED.value

    # 3. Non-streaming Query
    res_query = client.post(
        "/v1/query",
        headers=headers,
        json={"question": "What is Apple Silicon?", "k": 3, "stream": False},
    )
    assert res_query.status_code == 200
    query_data = res_query.json()

    assert "query_log_id" in query_data
    log_id = uuid.UUID(query_data["query_log_id"])
    assert query_data["answer"] == "According to [1], Apple Silicon is ARM based."
    assert query_data["refused"] is False
    assert len(query_data["citations"]) > 0
    assert query_data["citations"][0]["document_id"] == str(doc_id)
    assert query_data["citations"][0]["document_name"] == "apple_silicon.md"

    # 4. Verify query_logs row in Postgres
    with Session(engine) as s:
        db_log = s.get(QueryLogOrm, log_id)
        assert db_log is not None
        assert db_log.query == "What is Apple Silicon?"
        assert db_log.answer == query_data["answer"]
        assert len(db_log.retrieved_chunk_ids) > 0
        assert db_log.feedback is None

    # 5. Submit feedback
    res_fb = client.post(
        "/v1/feedback",
        headers=headers,
        json={"query_log_id": str(log_id), "feedback": "up", "comment": "Great answer"},
    )
    assert res_fb.status_code == 200
    assert res_fb.json() == {"status": "ok"}

    # Verify feedback persisted in Postgres
    with Session(engine) as s:
        db_log = s.get(QueryLogOrm, log_id)
        assert db_log is not None
        assert db_log.feedback == "up: Great answer"

    # 6. Streaming Query
    llm_stream = FakeLLM(stream_chunks=[["Apple ", "Silicon [1] ", "is fast."]])
    app.dependency_overrides[get_llm] = lambda: llm_stream

    res_stream = client.post(
        "/v1/query",
        headers=headers,
        json={"question": "Is it fast?", "stream": True},
    )
    assert res_stream.status_code == 200
    assert "text/event-stream" in res_stream.headers["content-type"]

    lines = res_stream.text.strip().split("\n")
    events: list[tuple[str, str]] = []
    current_event = ""
    for line in lines:
        if line.startswith("event: "):
            current_event = line.replace("event: ", "").strip()
        elif line.startswith("data: "):
            data_str = line.replace("data: ", "").strip()
            events.append((current_event, data_str))

    kinds = [k for k, _ in events]
    assert "token" in kinds
    assert "citations" in kinds
    assert "done" in kinds

    done_data = json.loads([d for k, d in events if k == "done"][0])
    stream_log_id = uuid.UUID(done_data["query_log_id"])
    with Session(engine) as s:
        s_log = s.get(QueryLogOrm, stream_log_id)
        assert s_log is not None
        assert s_log.answer == "Apple Silicon [1] is fast."
