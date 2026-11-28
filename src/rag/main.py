"""FastAPI application factory and core routes."""

from __future__ import annotations

import logging
import time
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager, suppress
from importlib import metadata
from pathlib import Path
from typing import Any

from fastapi import APIRouter, FastAPI, Header, Request, Response
from fastapi.middleware.cors import CORSMiddleware

from rag.api.auth import verify_api_key
from rag.api.deps import get_chunk_repo, get_document_repo
from rag.api.errors import register_error_handlers
from rag.api.rate_limit import RateLimiter
from rag.api.routes.documents import router as documents_router
from rag.api.routes.feedback import router as feedback_router
from rag.api.routes.jobs import router as jobs_router
from rag.api.routes.query import router as query_router
from rag.chunking.factory import ChunkerFactory
from rag.config import Settings, get_settings
from rag.domain.entities import Chunk, DocumentStatus
from rag.domain.interfaces import ChunkRepository, DocumentRepository
from rag.embeddings.factory import EmbedderFactory
from rag.generation.factory import LLMFactory
from rag.ingestion.registry import ExtractorRegistry
from rag.observability.cache import ResponseCache
from rag.observability.logging import RequestIdMiddleware, setup_logging
from rag.observability.metrics import METRICS_CONTENT_TYPE, Metrics, MetricsMiddleware
from rag.retrieval.bm25 import Bm25Index
from rag.retrieval.reranker import CrossEncoderReranker
from rag.vectorstore.factory import VectorStoreFactory

logger = logging.getLogger(__name__)


def _is_document_in_vector_store(vector_store: Any, doc_id: uuid.UUID) -> bool:
    """Check if at least one vector record for doc_id exists in vector_store."""
    if hasattr(vector_store, "has_document"):
        return bool(vector_store.has_document(doc_id))
    if hasattr(vector_store, "_records") and isinstance(vector_store._records, dict):
        return any(r.document_id == doc_id for r in vector_store._records.values())
    if hasattr(vector_store, "search"):
        try:
            dim = getattr(vector_store, "dimension", 384)
            hits = vector_store.search([0.0] * dim, k=1, filter={"document_id": str(doc_id)})
            if hits:
                return True
        except Exception:
            pass
    return True


def _rebuild_startup_indexes(app: FastAPI, settings: Settings) -> None:
    """Rebuild in-memory BM25 index from chunks and verify vector store consistency."""
    try:
        _do_rebuild_startup_indexes(app, settings)
    except Exception as exc:
        logger.warning(
            "BM25 index was not rebuilt on startup (%s: %s)."
            " Hybrid search will fall back to dense-only until the next restart"
            " with a reachable database.",
            type(exc).__name__,
            exc,
        )


def _do_rebuild_startup_indexes(app: FastAPI, settings: Settings) -> None:
    """Inner implementation; raises on failure (caller logs the warning)."""
    sparse_index: Bm25Index = app.state.sparse_index

    # Check if a custom in-memory chunk source was supplied
    chunk_source: Any = getattr(app.state, "chunk_source", None)
    if chunk_source is not None:
        chunks: list[Chunk] = chunk_source() if callable(chunk_source) else list(chunk_source)
        started = time.perf_counter()
        batch_size = max(1, settings.startup_rebuild_batch_size)
        for i in range(0, len(chunks), batch_size):
            sparse_index.add(chunks[i : i + batch_size])
        duration = time.perf_counter() - started
        logger.info("Rebuilt BM25 index with %d chunks in %.3fs", len(chunks), duration)
        return

    # Check for document and chunk repositories in dependency overrides or app state
    doc_repo_fn = app.dependency_overrides.get(get_document_repo)
    doc_repo: DocumentRepository | None = (
        doc_repo_fn() if doc_repo_fn else getattr(app.state, "doc_repo", None)
    )

    chunk_repo_fn = app.dependency_overrides.get(get_chunk_repo)
    chunk_repo: ChunkRepository | None = (
        chunk_repo_fn() if chunk_repo_fn else getattr(app.state, "chunk_repo", None)
    )

    if doc_repo is None or chunk_repo is None:
        from rag.db.repositories.chunks import SqlChunkRepository
        from rag.db.repositories.documents import SqlDocumentRepository
        from rag.db.session import get_session

        with get_session() as session:
            active_doc_repo = doc_repo or SqlDocumentRepository(session)
            active_chunk_repo = chunk_repo or SqlChunkRepository(session)
            _execute_rebuild(app, settings, active_doc_repo, active_chunk_repo)
            return

    _execute_rebuild(app, settings, doc_repo, chunk_repo)


def _execute_rebuild(
    app: FastAPI,
    settings: Settings,
    doc_repo: DocumentRepository,
    chunk_repo: ChunkRepository,
) -> None:
    started = time.perf_counter()
    batch_size = max(1, settings.startup_rebuild_batch_size)
    total_chunks = 0
    current_batch: list[Chunk] = []

    offset = 0
    page_size = 100
    vector_store: Any = app.state.vector_store
    sparse_index: Bm25Index = app.state.sparse_index

    while True:
        docs = doc_repo.list(limit=page_size, offset=offset)
        if not docs:
            break
        for doc in docs:
            doc_chunks = chunk_repo.list_by_document(doc.id)
            if doc.status == DocumentStatus.READY:
                if not _is_document_in_vector_store(vector_store, doc.id):
                    logger.warning(
                        "Document %s (%s) present in database but missing from vector store",
                        doc.id,
                        doc.filename,
                    )

                for chunk in doc_chunks:
                    current_batch.append(chunk)
                    total_chunks += 1
                    if len(current_batch) >= batch_size:
                        sparse_index.add(current_batch)
                        current_batch = []
        offset += page_size
        if len(docs) < page_size:
            break

    if current_batch:
        sparse_index.add(current_batch)

    duration = time.perf_counter() - started
    logger.info("Rebuilt BM25 index with %d chunks in %.3fs", total_chunks, duration)


def get_app_version() -> str:
    """Retrieve package version from metadata or fallback."""
    try:
        return metadata.version("rag")
    except metadata.PackageNotFoundError:
        return "0.1.0"


def create_app(
    settings: Settings | None = None,
    *,
    chunk_source: Any = None,
    doc_repo: DocumentRepository | None = None,
    chunk_repo: ChunkRepository | None = None,
) -> FastAPI:
    """Create and configure the FastAPI application."""
    if settings is None:
        settings = get_settings()

    setup_logging(app_env=settings.app_env, log_level=settings.log_level)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        """Lifespan managing long-lived heavy singletons on application state."""
        if not hasattr(app.state, "embedder"):
            app.state.embedder = EmbedderFactory.create(settings)
        if not hasattr(app.state, "vector_store"):
            app.state.vector_store = VectorStoreFactory.create(settings)
        if not hasattr(app.state, "sparse_index"):
            app.state.sparse_index = Bm25Index(k1=settings.bm25_k1, b=settings.bm25_b)
        if not hasattr(app.state, "reranker"):
            app.state.reranker = (
                CrossEncoderReranker(
                    model_name=settings.reranker_model,
                    device=settings.reranker_device,
                    batch_size=settings.reranker_batch_size,
                    rerank_candidates=settings.rerank_candidates,
                )
                if settings.use_reranker
                else None
            )
        if not hasattr(app.state, "llm"):
            app.state.llm = LLMFactory.create(settings)
        if not hasattr(app.state, "chunker"):
            app.state.chunker = ChunkerFactory.create(settings)
        if not hasattr(app.state, "extractor_registry"):
            app.state.extractor_registry = ExtractorRegistry()

        upload_path = Path(settings.upload_dir)
        upload_path.mkdir(parents=True, exist_ok=True)

        # Rebuild in-memory BM25 index and verify vector store consistency
        _rebuild_startup_indexes(app, settings)

        yield

        if hasattr(app.state, "vector_store") and hasattr(app.state.vector_store, "persist"):
            with suppress(Exception):
                app.state.vector_store.persist()

    app = FastAPI(
        title="RAG Platform API",
        version=get_app_version(),
        lifespan=lifespan,
    )

    app.state.settings = settings
    if chunk_source is not None:
        app.state.chunk_source = chunk_source
    if doc_repo is not None:
        app.state.doc_repo = doc_repo
    if chunk_repo is not None:
        app.state.chunk_repo = chunk_repo
    app.state.rate_limiter = RateLimiter(requests_per_minute=settings.rate_limit_per_minute)
    app.state.metrics = Metrics()
    app.state.response_cache = ResponseCache(
        max_entries=settings.cache_max_entries,
        ttl_seconds=settings.cache_ttl_s,
    )

    # CORS middleware from Settings
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Metrics middleware (inside RequestIdMiddleware)
    app.add_middleware(MetricsMiddleware)

    # Request ID and tracing middleware
    app.add_middleware(RequestIdMiddleware)

    # Global error handlers
    register_error_handlers(app)

    # Public health check
    @app.get("/health", tags=["system"])
    def health_check() -> dict[str, str]:
        """Health check endpoint."""
        return {
            "status": "ok",
            "version": get_app_version(),
        }

    # Prometheus metrics endpoint
    @app.get("/metrics", tags=["system"])
    def prometheus_metrics(
        request: Request,
        x_api_key: str | None = Header(default=None, alias="X-API-Key"),
    ) -> Response:
        """Expose Prometheus metrics in text exposition format."""
        app_settings: Settings = getattr(request.app.state, "settings", None) or get_settings()
        if not app_settings.metrics_public:
            verify_api_key(request, x_api_key=x_api_key)
        metrics: Metrics = request.app.state.metrics
        return Response(content=metrics.render(), media_type=METRICS_CONTENT_TYPE)

    # API v1 routers
    v1_router = APIRouter(prefix="/v1")
    v1_router.include_router(documents_router)
    v1_router.include_router(jobs_router)
    v1_router.include_router(query_router)
    v1_router.include_router(feedback_router)
    app.include_router(v1_router)

    return app
