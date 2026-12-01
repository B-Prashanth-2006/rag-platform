"""Unit tests for lazy dependency creation and caching on app.state."""

from __future__ import annotations

from pathlib import Path
from typing import Any
from unittest.mock import patch

from fastapi import FastAPI
from fastapi.testclient import TestClient
from starlette.requests import Request

from rag.api.deps import get_chunker, get_generation_service, get_token_counter
from rag.chunking.fixed import FixedWindowChunker
from rag.chunking.tokenizer import WhitespaceTokenCounter
from rag.config import Settings
from rag.embeddings.fake import FakeEmbedder
from rag.generation.fake import FakeLLM
from rag.generation.fakes import InMemoryDocumentLookup
from rag.main import create_app
from rag.retrieval.bm25 import Bm25Index
from rag.retrieval.fakes import InMemoryChunkLookup
from rag.retrieval.pipeline import build_retriever
from rag.vectorstore.faiss_store import FaissVectorStore


def _make_request(app: FastAPI) -> Request:
    return Request(scope={"type": "http", "app": app})


def test_create_app_startup_does_not_build_chunker_or_token_counter(tmp_path: Path) -> None:
    """Startup lifespan and BM25 rebuild must not build chunker or HuggingFace tokenizer."""
    settings = Settings(
        api_keys=["test-key"],
        vector_index_dir=str(tmp_path / "vs"),
        upload_dir=str(tmp_path / "uploads"),
    )
    app = create_app(settings, chunk_source=[])
    app.state.embedder = FakeEmbedder(dimension=16)
    app.state.vector_store = FaissVectorStore(dimension=16, index_dir=tmp_path / "vs")

    with (
        patch(
            "rag.chunking.factory.ChunkerFactory.create",
            side_effect=AssertionError("ChunkerFactory.create must not run at startup"),
        ),
        patch(
            "rag.chunking.tokenizer.HuggingFaceTokenCounter",
            side_effect=AssertionError("HuggingFaceTokenCounter must not run at startup"),
        ),
        TestClient(app),
    ):
        assert not hasattr(app.state, "chunker")
        assert not hasattr(app.state, "token_counter")


def test_get_token_counter_is_lazy_and_caches_on_app_state() -> None:
    """get_token_counter builds once on first use and caches on app.state."""
    app = FastAPI()
    app.state.settings = Settings(tokenizer_model="BAAI/bge-small-en-v1.5")
    request = _make_request(app)

    fake_counter = WhitespaceTokenCounter()
    with patch(
        "rag.api.deps.HuggingFaceTokenCounter", return_value=fake_counter
    ) as mock_hf_counter:
        assert not hasattr(app.state, "token_counter")

        first = get_token_counter(request)
        second = get_token_counter(request)

    assert first is fake_counter
    assert second is fake_counter
    assert app.state.token_counter is fake_counter
    mock_hf_counter.assert_called_once_with("BAAI/bge-small-en-v1.5")


def test_get_token_counter_respects_existing_app_state() -> None:
    """get_token_counter returns pre-configured app.state.token_counter without replacing it."""
    app = FastAPI()
    app.state.settings = Settings()
    preset = WhitespaceTokenCounter()
    app.state.token_counter = preset
    request = _make_request(app)

    with patch(
        "rag.api.deps.HuggingFaceTokenCounter",
        side_effect=AssertionError("Should not construct HuggingFaceTokenCounter when preset"),
    ):
        resolved = get_token_counter(request)

    assert resolved is preset


def test_get_chunker_is_lazy_and_caches_on_app_state() -> None:
    """get_chunker builds once on first use and caches on app.state."""
    app = FastAPI()
    settings = Settings(chunker_strategy="fixed", chunk_size=64, chunk_overlap=8)
    app.state.settings = settings
    request = _make_request(app)

    fake_counter = WhitespaceTokenCounter()
    with (
        patch("rag.api.deps.HuggingFaceTokenCounter", return_value=fake_counter) as mock_hf_counter,
        patch(
            "rag.api.deps.ChunkerFactory.create",
            wraps=__import__(
                "rag.chunking.factory", fromlist=["ChunkerFactory"]
            ).ChunkerFactory.create,
        ) as mock_create,
    ):
        assert not hasattr(app.state, "chunker")

        first = get_chunker(request)
        second = get_chunker(request)

    assert first is second
    assert app.state.chunker is first
    assert app.state.token_counter is fake_counter
    mock_hf_counter.assert_called_once_with(settings.tokenizer_model)
    mock_create.assert_called_once_with(settings, token_counter=fake_counter)


def test_get_chunker_respects_existing_app_state() -> None:
    """get_chunker returns pre-configured app.state.chunker without building a tokenizer."""
    app = FastAPI()
    app.state.settings = Settings()
    preset_chunker = FixedWindowChunker(token_counter=WhitespaceTokenCounter())
    app.state.chunker = preset_chunker
    request = _make_request(app)

    with (
        patch(
            "rag.api.deps.ChunkerFactory.create",
            side_effect=AssertionError("Should not call ChunkerFactory.create when preset"),
        ),
        patch(
            "rag.api.deps.HuggingFaceTokenCounter",
            side_effect=AssertionError("Should not construct HuggingFaceTokenCounter when preset"),
        ),
    ):
        resolved = get_chunker(request)

    assert resolved is preset_chunker
    assert not hasattr(app.state, "token_counter")


def test_get_generation_service_uses_token_counter_dependency(tmp_path: Path) -> None:
    """get_generation_service uses the injected token_counter without touching HuggingFace."""
    app = FastAPI()
    settings = Settings()
    app.state.settings = settings
    request = _make_request(app)

    counter = WhitespaceTokenCounter()
    retriever = build_retriever(
        settings=settings,
        embedder=FakeEmbedder(dimension=16),
        vector_store=FaissVectorStore(dimension=16, index_dir=tmp_path / "vs"),
        sparse_index=Bm25Index(),
        chunk_lookup=InMemoryChunkLookup([]),
    )

    with patch(
        "rag.api.deps.HuggingFaceTokenCounter",
        side_effect=AssertionError("Should not construct HuggingFaceTokenCounter"),
    ):
        service: Any = get_generation_service(
            request=request,
            retriever=retriever,
            llm=FakeLLM(),
            document_lookup=InMemoryDocumentLookup({}),
            token_counter=counter,
        )

    assert service.context_builder.token_counter is counter
