"""FastAPI application factory and core routes."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager, suppress
from importlib import metadata
from pathlib import Path

from fastapi import APIRouter, FastAPI, Header, Request, Response
from fastapi.middleware.cors import CORSMiddleware

from rag.api.auth import verify_api_key
from rag.api.errors import register_error_handlers
from rag.api.rate_limit import RateLimiter
from rag.api.routes.documents import router as documents_router
from rag.api.routes.feedback import router as feedback_router
from rag.api.routes.jobs import router as jobs_router
from rag.api.routes.query import router as query_router
from rag.chunking.factory import ChunkerFactory
from rag.config import Settings, get_settings
from rag.embeddings.factory import EmbedderFactory
from rag.generation.factory import LLMFactory
from rag.ingestion.registry import ExtractorRegistry
from rag.observability.cache import ResponseCache
from rag.observability.logging import RequestIdMiddleware, setup_logging
from rag.observability.metrics import METRICS_CONTENT_TYPE, Metrics, MetricsMiddleware
from rag.retrieval.bm25 import Bm25Index
from rag.retrieval.reranker import CrossEncoderReranker
from rag.vectorstore.factory import VectorStoreFactory


def get_app_version() -> str:
    """Retrieve package version from metadata or fallback."""
    try:
        return metadata.version("rag")
    except metadata.PackageNotFoundError:
        return "0.1.0"


def create_app(settings: Settings | None = None) -> FastAPI:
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
