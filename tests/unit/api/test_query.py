"""Unit tests for POST /v1/query (non-streaming and streaming SSE)."""

from __future__ import annotations

import json
import logging
import uuid
from collections.abc import Iterator
from datetime import UTC, datetime
from typing import Any

import pytest
from fastapi.testclient import TestClient
from tests.unit.conftest import InMemoryDocRepo, InMemoryQueryLogRepo

from rag.api.deleter import DocumentDeleter
from rag.api.deps import (
    get_embedder,
    get_generation_service,
    get_sparse_index,
    get_vector_store,
)
from rag.chunking.tokenizer import WhitespaceTokenCounter
from rag.config import Settings
from rag.domain.entities import (
    Chunk,
    Document,
    DocumentStatus,
    LLMMessage,
    RetrievalFilter,
    RetrievalResult,
    RetrievedChunk,
    StageTrace,
)
from rag.domain.errors import LLMTimeoutError, LLMUnavailableError
from rag.embeddings.fake import FakeEmbedder
from rag.generation.context import ContextBuilder
from rag.generation.fake import FakeLLM
from rag.generation.fakes import InMemoryDocumentLookup
from rag.generation.service import GenerationService
from rag.retrieval.bm25 import Bm25Index
from rag.vectorstore.faiss_store import FaissVectorStore


class _StubRetriever:
    def __init__(self, chunks: list[RetrievedChunk] | None = None) -> None:
        self.chunks = chunks or []

    def retrieve(
        self,
        query: str,
        k: int,
        filter: RetrievalFilter | None = None,
    ) -> RetrievalResult:
        selected = self.chunks
        if filter and filter.document_ids:
            selected = [c for c in selected if c.document_id in filter.document_ids]
        return RetrievalResult(
            chunks=selected[:k],
            trace=[
                StageTrace(
                    stage="dense",
                    latency_ms=1.5,
                    results=[(c.chunk_id, c.score) for c in selected[:k]],
                )
            ],
        )


class _FailingStreamLLM:
    def generate(self, messages: list[LLMMessage]) -> str:
        return "Not called"

    def stream(self, messages: list[LLMMessage]) -> Iterator[str]:
        yield "token1 "
        raise RuntimeError("LLM connection died mid-stream")


def _build_test_service(
    chunks: list[RetrievedChunk],
    llm: Any,
    doc_lookup: InMemoryDocumentLookup,
) -> GenerationService:
    settings = Settings(
        min_score_dense=0.5,
        generation_refusal_text="I cannot answer this question.",
    )
    context_builder = ContextBuilder(
        token_counter=WhitespaceTokenCounter(),
        token_budget=500,
    )
    return GenerationService(
        retriever=_StubRetriever(chunks),
        llm=llm,
        context_builder=context_builder,
        document_lookup=doc_lookup,
        settings=settings,
    )


def test_query_non_streaming_success(
    app_factory: Any,
    fake_query_log_repo: InMemoryQueryLogRepo,
) -> None:
    doc_id = uuid.uuid4()
    chunk_id = uuid.uuid4()
    doc_lookup = InMemoryDocumentLookup({doc_id: "Guide.pdf"})
    chunk = RetrievedChunk(
        chunk_id=chunk_id,
        document_id=doc_id,
        text="RAG architecture combines retrieval and generation.",
        page=1,
        section="Intro",
        score=0.9,
        source="dense",
    )
    llm = FakeLLM(responses=["According to [1], RAG combines retrieval and generation."])
    service = _build_test_service([chunk], llm, doc_lookup)

    settings = Settings(api_keys=["test-key"])
    app = app_factory(settings, query_log_repo=fake_query_log_repo)
    app.dependency_overrides[get_generation_service] = lambda: service

    client = TestClient(app)
    response = client.post(
        "/v1/query",
        headers={"X-API-Key": "test-key"},
        json={"question": "What is RAG?", "k": 3, "stream": False},
    )
    assert response.status_code == 200
    data = response.json()

    assert "query_log_id" in data
    log_id = uuid.UUID(data["query_log_id"])
    assert data["answer"] == "According to [1], RAG combines retrieval and generation."
    assert data["refused"] is False
    assert len(data["citations"]) == 1
    assert data["citations"][0]["index"] == 1
    assert data["citations"][0]["document_id"] == str(doc_id)
    assert data["citations"][0]["document_name"] == "Guide.pdf"
    assert data["citations"][0]["page"] == 1
    assert data["citations"][0]["section"] == "Intro"
    assert data["citations"][0]["text"] == chunk.text
    assert len(data["trace"]) > 0

    # Verify query_logs row written
    assert log_id in fake_query_log_repo.logs
    log = fake_query_log_repo.logs[log_id]
    assert log.query == "What is RAG?"
    assert log.retrieved_chunk_ids == [chunk_id]
    assert log.answer == data["answer"]
    assert log.latency_ms >= 0


def test_query_empty_question_returns_422(app_factory: Any) -> None:
    settings = Settings(api_keys=["test-key"])
    app = app_factory(settings)
    client = TestClient(app)

    # Empty string
    res1 = client.post(
        "/v1/query",
        headers={"X-API-Key": "test-key"},
        json={"question": ""},
    )
    assert res1.status_code == 422
    assert res1.json()["error"]["code"] == "validation_error"

    # Whitespace-only string
    res2 = client.post(
        "/v1/query",
        headers={"X-API-Key": "test-key"},
        json={"question": "   \n\t  "},
    )
    assert res2.status_code == 422
    assert res2.json()["error"]["code"] == "validation_error"


def test_query_llm_unavailable_returns_503(app_factory: Any) -> None:
    doc_id = uuid.uuid4()
    doc_lookup = InMemoryDocumentLookup({doc_id: "Doc.pdf"})
    chunk = RetrievedChunk(
        chunk_id=uuid.uuid4(),
        document_id=doc_id,
        text="Sample text",
        page=1,
        section=None,
        score=0.95,
        source="dense",
    )
    llm = FakeLLM(error=LLMUnavailableError("LLM server is down"))
    service = _build_test_service([chunk], llm, doc_lookup)

    settings = Settings(api_keys=["test-key"])
    app = app_factory(settings)
    app.dependency_overrides[get_generation_service] = lambda: service

    client = TestClient(app)
    response = client.post(
        "/v1/query",
        headers={"X-API-Key": "test-key"},
        json={"question": "What is this?"},
    )
    assert response.status_code == 503
    data = response.json()
    assert data["error"]["code"] == "service_unavailable"
    assert "unavailable" in data["error"]["message"].lower()


def test_query_llm_timeout_returns_504(app_factory: Any) -> None:
    doc_id = uuid.uuid4()
    doc_lookup = InMemoryDocumentLookup({doc_id: "Doc.pdf"})
    chunk = RetrievedChunk(
        chunk_id=uuid.uuid4(),
        document_id=doc_id,
        text="Sample text",
        page=1,
        section=None,
        score=0.95,
        source="dense",
    )
    llm = FakeLLM(error=LLMTimeoutError("LLM call timed out"))
    service = _build_test_service([chunk], llm, doc_lookup)

    settings = Settings(api_keys=["test-key"])
    app = app_factory(settings)
    app.dependency_overrides[get_generation_service] = lambda: service

    client = TestClient(app)
    response = client.post(
        "/v1/query",
        headers={"X-API-Key": "test-key"},
        json={"question": "What is this?"},
    )
    assert response.status_code == 504
    data = response.json()
    assert data["error"]["code"] == "gateway_timeout"


def test_query_refused_answer(
    app_factory: Any,
    fake_query_log_repo: InMemoryQueryLogRepo,
) -> None:
    # No chunks retrieved -> refusal
    doc_lookup = InMemoryDocumentLookup({})
    llm = FakeLLM(responses=["Irrelevant answer"])
    service = _build_test_service([], llm, doc_lookup)

    settings = Settings(api_keys=["test-key"])
    app = app_factory(settings, query_log_repo=fake_query_log_repo)
    app.dependency_overrides[get_generation_service] = lambda: service

    client = TestClient(app)
    response = client.post(
        "/v1/query",
        headers={"X-API-Key": "test-key"},
        json={"question": "Unknown facts?"},
    )
    assert response.status_code == 200
    data = response.json()
    assert data["refused"] is True
    assert data["citations"] == []
    assert data["answer"] == "I cannot answer this question."

    # Query log was still written
    log_id = uuid.UUID(data["query_log_id"])
    assert log_id in fake_query_log_repo.logs


def test_query_streaming_events_order_and_done(
    app_factory: Any,
    fake_query_log_repo: InMemoryQueryLogRepo,
) -> None:
    doc_id = uuid.uuid4()
    chunk_id = uuid.uuid4()
    doc_lookup = InMemoryDocumentLookup({doc_id: "Doc.pdf"})
    chunk = RetrievedChunk(
        chunk_id=chunk_id,
        document_id=doc_id,
        text="Evidence content here.",
        page=2,
        section="Sec1",
        score=0.9,
        source="dense",
    )
    llm = FakeLLM(stream_chunks=[["Evidence ", "shows [1] ", "is true."]])
    service = _build_test_service([chunk], llm, doc_lookup)

    settings = Settings(api_keys=["test-key"])
    app = app_factory(settings, query_log_repo=fake_query_log_repo)
    app.dependency_overrides[get_generation_service] = lambda: service

    client = TestClient(app)
    response = client.post(
        "/v1/query",
        headers={"X-API-Key": "test-key"},
        json={"question": "What is true?", "stream": True},
    )
    assert response.status_code == 200
    assert "text/event-stream" in response.headers["content-type"]

    lines = response.text.strip().split("\n")
    events: list[tuple[str, str]] = []
    current_event = ""
    for line in lines:
        if line.startswith("event: "):
            current_event = line.replace("event: ", "").strip()
        elif line.startswith("data: "):
            data_str = line.replace("data: ", "").strip()
            events.append((current_event, data_str))

    kinds = [kind for kind, _ in events]
    # Events order: token, ..., citations, done
    assert "token" in kinds
    assert "citations" in kinds
    assert "done" in kinds

    # Verify order of events: all tokens first, then citations, then done
    token_indices = [i for i, (k, _) in enumerate(events) if k == "token"]
    citations_indices = [i for i, (k, _) in enumerate(events) if k == "citations"]
    done_indices = [i for i, (k, _) in enumerate(events) if k == "done"]

    assert max(token_indices) < min(citations_indices)
    assert max(citations_indices) < min(done_indices)

    # Check citations payload
    citations_data = json.loads(events[citations_indices[0]][1])
    assert len(citations_data) == 1
    assert citations_data[0]["document_id"] == str(doc_id)

    # Check done payload includes query_log_id
    done_data = json.loads(events[done_indices[0]][1])
    assert "query_log_id" in done_data
    log_id = uuid.UUID(done_data["query_log_id"])
    assert log_id in fake_query_log_repo.logs
    log = fake_query_log_repo.logs[log_id]
    assert log.answer == "Evidence shows [1] is true."


def test_query_streaming_error_is_generic_and_logged(
    app_factory: Any,
    caplog: pytest.LogCaptureFixture,
) -> None:
    doc_id = uuid.uuid4()
    doc_lookup = InMemoryDocumentLookup({doc_id: "Doc.pdf"})
    chunk = RetrievedChunk(
        chunk_id=uuid.uuid4(),
        document_id=doc_id,
        text="Sample text",
        page=1,
        section=None,
        score=0.9,
        source="dense",
    )
    llm = _FailingStreamLLM()
    service = _build_test_service([chunk], llm, doc_lookup)

    settings = Settings(api_keys=["test-key"])
    app = app_factory(settings)
    app.dependency_overrides[get_generation_service] = lambda: service

    logging.getLogger().addHandler(caplog.handler)
    client = TestClient(app)
    with caplog.at_level(logging.ERROR):
        response = client.post(
            "/v1/query",
            headers={"X-API-Key": "test-key"},
            json={"question": "Will this fail?", "stream": True},
        )
        response_text = response.text
    assert response.status_code == 200

    lines = response_text.strip().split("\n")
    events: list[tuple[str, str]] = []
    current_event = ""
    for line in lines:
        if line.startswith("event: "):
            current_event = line.replace("event: ", "").strip()
        elif line.startswith("data: "):
            data_str = line.replace("data: ", "").strip()
            events.append((current_event, data_str))

    error_events = [(k, d) for k, d in events if k == "error"]
    assert len(error_events) == 1
    error_payload = json.loads(error_events[0][1])
    # Spec requirement: SSE error events must carry a generic message
    # ("The request could not be completed.")
    assert error_payload.get("message") == "The request could not be completed."
    # The real error must NEVER be sent to the client
    assert "LLM connection died mid-stream" not in response.text
    # But it must be logged
    assert any("LLM connection died mid-stream" in record.message for record in caplog.records)


def test_deleted_document_cannot_be_cited(
    app_factory: Any,
    fake_doc_repo: InMemoryDocRepo,
    fake_query_log_repo: InMemoryQueryLogRepo,
    tmp_path: Any,
) -> None:
    # Setup document, vector store, sparse index, and document deleter
    now = datetime.now(UTC)
    doc_id = uuid.uuid4()
    doc = Document(
        id=doc_id,
        filename="secret.pdf",
        content_hash="abc123hash",
        status=DocumentStatus.READY,
        metadata={},
        created_at=now,
        updated_at=now,
    )
    fake_doc_repo.add(doc)

    vector_store = FaissVectorStore(
        dimension=4,
        index_dir=tmp_path / "faiss",
        index_type="flat",
    )
    sparse_index = Bm25Index()

    # Add chunk to vector store and sparse index
    chunk_id = uuid.uuid4()
    from rag.domain.entities import VectorRecord

    vector_store.add(
        [
            VectorRecord(
                chunk_id=chunk_id,
                vector=[1.0, 0.0, 0.0, 0.0],
                document_id=doc_id,
                metadata={},
            )
        ]
    )
    chunk = Chunk(
        id=chunk_id,
        document_id=doc_id,
        index=0,
        text="secret blueprint information",
        page=1,
        section=None,
        token_count=4,
        embedding_model_version=None,
    )
    sparse_index.add([chunk])

    deleter = DocumentDeleter(
        doc_repo=fake_doc_repo,
        vector_store=vector_store,
        sparse_index=sparse_index,
        upload_dir=str(tmp_path / "uploads"),
    )

    # Delete the document
    deleter.delete(doc_id)

    # Now verify vector_store and sparse_index no longer contain it
    assert vector_store.count() == 0
    assert sparse_index.count() == 0

    # Retriever backed by this empty store cannot find chunks
    embedder = FakeEmbedder(dimension=4)
    app = app_factory(Settings(api_keys=["test-key"]), query_log_repo=fake_query_log_repo)
    app.dependency_overrides[get_embedder] = lambda: embedder
    app.dependency_overrides[get_vector_store] = lambda: vector_store
    app.dependency_overrides[get_sparse_index] = lambda: sparse_index

    client = TestClient(app)
    response = client.post(
        "/v1/query",
        headers={"X-API-Key": "test-key"},
        json={"question": "Tell me about secret blueprint?"},
    )
    assert response.status_code == 200
    data = response.json()
    # It must not cite the deleted document
    assert not any(c["document_id"] == str(doc_id) for c in data["citations"])
