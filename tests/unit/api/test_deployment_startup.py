"""Unit tests for deployment startup index rebuild and production configuration."""

from __future__ import annotations

import logging
import uuid
from datetime import UTC, datetime
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError
from tests.unit.conftest import InMemoryChunkRepo, InMemoryDocRepo, InMemoryQueryLogRepo

from rag.api.deps import (
    get_chunk_repo,
    get_document_lookup,
    get_document_repo,
    get_generation_service,
    get_query_log_repo,
)
from rag.chunking.tokenizer import WhitespaceTokenCounter
from rag.config import Settings
from rag.domain.entities import (
    Chunk,
    Document,
    DocumentStatus,
    VectorRecord,
)
from rag.embeddings.fake import FakeEmbedder
from rag.generation.context import ContextBuilder
from rag.generation.fake import FakeLLM
from rag.generation.fakes import InMemoryDocumentLookup
from rag.generation.service import GenerationService
from rag.main import create_app
from rag.retrieval.bm25 import Bm25Index
from rag.retrieval.fakes import InMemoryChunkLookup
from rag.retrieval.pipeline import build_retriever
from rag.vectorstore.faiss_store import FaissVectorStore


def test_production_mode_rejects_placeholder_api_key() -> None:
    """Settings must reject placeholder API key 'dev-secret-key' when app_env is prod."""
    # Default api_key is 'dev-secret-key' -> must fail in prod
    with pytest.raises((ValidationError, ValueError), match="[Pp]laceholder.*API key"):
        Settings(app_env="prod")

    # Explicit placeholder key in api_key -> must fail in prod
    with pytest.raises((ValidationError, ValueError), match="[Pp]laceholder.*API key"):
        Settings(app_env="prod", api_key="dev-secret-key")

    # Explicit placeholder key in api_keys list -> must fail in prod
    with pytest.raises((ValidationError, ValueError), match="[Pp]laceholder.*API key"):
        Settings(app_env="prod", api_key="secure-prod-key", api_keys=["dev-secret-key"])

    # Valid non-placeholder key in prod -> must succeed
    prod_settings = Settings(
        app_env="prod",
        api_key="strong-production-api-key",
        api_keys=["strong-production-api-key"],
    )
    assert prod_settings.api_key == "strong-production-api-key"

    # Placeholder key in dev -> must succeed
    dev_settings = Settings(app_env="dev", api_key="dev-secret-key")
    assert dev_settings.api_key == "dev-secret-key"


def test_startup_rebuilds_bm25_from_chunk_source(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Startup lifespan must rebuild in-memory BM25 index from chunks and log count and duration."""
    doc_repo = InMemoryDocRepo()
    chunk_repo = InMemoryChunkRepo()

    doc_id = uuid.uuid4()
    now = datetime.now(tz=UTC)
    doc_repo.add(
        Document(
            id=doc_id,
            filename="arch.txt",
            content_hash="hash123",
            status=DocumentStatus.READY,
            metadata={},
            created_at=now,
            updated_at=now,
        )
    )

    chunks = [
        Chunk(
            id=uuid.uuid4(),
            document_id=doc_id,
            index=0,
            text="PostgreSQL persists relational data and document metadata.",
            page=1,
            section="Database",
            token_count=10,
            embedding_model_version="fake-v1",
        ),
        Chunk(
            id=uuid.uuid4(),
            document_id=doc_id,
            index=1,
            text="BM25 provides keyword matching over chunk text.",
            page=1,
            section="Retrieval",
            token_count=8,
            embedding_model_version="fake-v1",
        ),
    ]
    chunk_repo.add_many(chunks)

    # Pre-populate vector store so document is marked as present
    vector_store = FaissVectorStore(dimension=16, index_dir=tmp_path / "vs")
    vector_store.add(
        [
            VectorRecord(
                chunk_id=c.id,
                vector=[0.1] * 16,
                document_id=doc_id,
                metadata={},
            )
            for c in chunks
        ]
    )

    settings = Settings(
        api_keys=["test-key"],
        vector_index_dir=str(tmp_path / "vs"),
        startup_rebuild_batch_size=10,
    )
    app = create_app(settings)
    app.state.embedder = FakeEmbedder(dimension=16)
    app.state.vector_store = vector_store
    app.dependency_overrides[get_document_repo] = lambda: doc_repo
    app.dependency_overrides[get_chunk_repo] = lambda: chunk_repo

    logging.getLogger().addHandler(caplog.handler)
    with caplog.at_level(logging.INFO), TestClient(app):
        # Verify BM25 index was rebuilt with chunks
        sparse_index: Bm25Index = app.state.sparse_index
        hits = sparse_index.search("keyword matching", k=5)
        assert len(hits) > 0
        assert hits[0][0] == chunks[1].id

        # Verify log message includes chunk count and duration
        assert any(
            "BM25" in record.message
            and "2 chunks" in record.message
            and ("s" in record.message or "duration" in record.message)
            for record in caplog.records
        )


def test_startup_logs_warning_for_document_missing_from_vector_store(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Startup must log a warning for any READY document in DB missing from vector store."""
    doc_repo = InMemoryDocRepo()
    chunk_repo = InMemoryChunkRepo()

    doc_id = uuid.uuid4()
    now = datetime.now(tz=UTC)
    doc_repo.add(
        Document(
            id=doc_id,
            filename="missing_in_vs.pdf",
            content_hash="hash999",
            status=DocumentStatus.READY,
            metadata={},
            created_at=now,
            updated_at=now,
        )
    )

    empty_vs = FaissVectorStore(dimension=16, index_dir=tmp_path / "empty_vs")
    settings = Settings(
        api_keys=["test-key"],
        vector_index_dir=str(tmp_path / "empty_vs"),
    )
    app = create_app(settings)
    app.state.embedder = FakeEmbedder(dimension=16)
    app.state.vector_store = empty_vs
    app.dependency_overrides[get_document_repo] = lambda: doc_repo
    app.dependency_overrides[get_chunk_repo] = lambda: chunk_repo

    logging.getLogger().addHandler(caplog.handler)
    with caplog.at_level(logging.WARNING), TestClient(app):
        warnings = [r.message for r in caplog.records if r.levelno >= logging.WARNING]
        assert any(
            str(doc_id) in w or "missing_in_vs.pdf" in w or "missing from vector store" in w
            for w in warnings
        )


def test_restart_simulation_preserves_bm25_retrieval(tmp_path: Path) -> None:
    """Simulate app restart: new app instance with same stores still retrieves via BM25."""
    index_dir = tmp_path / "shared_indexes"
    index_dir.mkdir(parents=True, exist_ok=True)

    shared_doc_repo = InMemoryDocRepo()
    shared_chunk_repo = InMemoryChunkRepo()

    doc_id = uuid.uuid4()
    now = datetime.now(tz=UTC)
    shared_doc_repo.add(
        Document(
            id=doc_id,
            filename="deploy.md",
            content_hash="hash_deploy",
            status=DocumentStatus.READY,
            metadata={},
            created_at=now,
            updated_at=now,
        )
    )

    chunk = Chunk(
        id=uuid.uuid4(),
        document_id=doc_id,
        index=0,
        text="FastAPI runs with Uvicorn inside a lightweight Docker container.",
        page=1,
        section="Deployment",
        token_count=10,
        embedding_model_version="fake-v1",
    )
    shared_chunk_repo.add_many([chunk])

    # App instance 1: initializes stores, persists vector store
    settings = Settings(
        api_keys=["test-key"],
        vector_index_dir=str(index_dir),
        vector_dimension=16,
        vector_store_backend="faiss",
        min_score_dense=0.0,
    )
    app1 = create_app(settings)
    vs1 = FaissVectorStore(dimension=16, index_dir=index_dir)
    vs1.add(
        [
            VectorRecord(
                chunk_id=chunk.id,
                vector=[0.2] * 16,
                document_id=doc_id,
                metadata={},
            )
        ]
    )
    vs1.persist()
    app1.state.embedder = FakeEmbedder(dimension=16)
    app1.state.vector_store = vs1
    app1.dependency_overrides[get_document_repo] = lambda: shared_doc_repo
    app1.dependency_overrides[get_chunk_repo] = lambda: shared_chunk_repo

    with TestClient(app1):
        pass  # App 1 runs and shuts down, storing state on disk

    # App instance 2: brand-new app instance pointing to the same index_dir and repos
    app2 = create_app(settings)
    app2.state.embedder = FakeEmbedder(dimension=16)
    app2.dependency_overrides[get_document_repo] = lambda: shared_doc_repo
    app2.dependency_overrides[get_chunk_repo] = lambda: shared_chunk_repo
    app2.dependency_overrides[get_query_log_repo] = lambda: InMemoryQueryLogRepo()

    with TestClient(app2) as client2:
        # 1. Direct sparse index check
        sparse_index2: Bm25Index = app2.state.sparse_index
        hits = sparse_index2.search("Uvicorn Docker", k=5)
        assert len(hits) == 1
        assert hits[0][0] == chunk.id

        # 2. Retriever check
        retriever = build_retriever(
            settings=settings,
            embedder=FakeEmbedder(dimension=16),
            vector_store=app2.state.vector_store,
            sparse_index=sparse_index2,
            chunk_lookup=InMemoryChunkLookup([chunk]),
        )
        res = retriever.retrieve("Uvicorn Docker", k=5)
        assert any(c.chunk_id == chunk.id for c in res.chunks)

        # 3. Query service check
        svc = GenerationService(
            retriever=retriever,
            llm=FakeLLM(responses=["Uvicorn runs in Docker [1]."]),
            context_builder=ContextBuilder(
                token_counter=WhitespaceTokenCounter(), token_budget=500
            ),
            document_lookup=InMemoryDocumentLookup({doc_id: "deploy.md"}),
            settings=settings,
        )
        app2.dependency_overrides[get_generation_service] = lambda: svc
        app2.dependency_overrides[get_document_lookup] = lambda: InMemoryDocumentLookup(
            {doc_id: "deploy.md"}
        )

        resp = client2.post(
            "/v1/query",
            json={"question": "How does FastAPI run?", "k": 3},
            headers={"X-API-Key": "test-key"},
        )
        assert resp.status_code == 200
        assert "Uvicorn runs in Docker" in resp.json()["answer"]


def test_startup_rebuild_failure_logs_warning_and_app_still_starts(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """When the DB session factory raises during startup rebuild, a warning is logged
    and the app still starts (TestClient context must succeed)."""

    def _exploding_chunk_source() -> list[Chunk]:
        raise RuntimeError("Simulated DB connection failure during startup rebuild")

    settings = Settings(
        api_keys=["test-key"],
        vector_index_dir=str(tmp_path / "vs"),
    )
    app = create_app(settings)
    app.state.embedder = FakeEmbedder(dimension=16)
    # Inject the failing chunk source; it is called before any real DB session is opened
    app.state.chunk_source = _exploding_chunk_source

    logging.getLogger().addHandler(caplog.handler)
    with caplog.at_level(logging.WARNING), TestClient(app):
        pass

    warning_messages = [r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING]
    assert any(
        "BM25" in msg and "not rebuilt" in msg and "dense" in msg.lower()
        for msg in warning_messages
    ), f"Expected BM25 fallback warning, got: {warning_messages}"
    # The exception type/text must be included in the warning
    assert any(
        "RuntimeError" in msg and "Simulated DB connection failure" in msg
        for msg in warning_messages
    ), f"Expected exception details in warning, got: {warning_messages}"
