"""FastAPI dependency injection wiring for the API layer."""

from __future__ import annotations

from collections.abc import Generator
from typing import Annotated, Any, cast

from fastapi import Depends, Request

from rag.api.deleter import DocumentDeleter
from rag.api.indexer import PipelineIndexer
from rag.chunking.factory import ChunkerFactory
from rag.chunking.tokenizer import HuggingFaceTokenCounter
from rag.config import Settings, get_settings
from rag.db.repositories.chunk_lookup import SqlChunkLookup
from rag.db.repositories.chunks import SqlChunkRepository
from rag.db.repositories.document_counter import DocumentCounter, SqlDocumentCounter
from rag.db.repositories.document_lookup import SqlDocumentLookup
from rag.db.repositories.documents import SqlDocumentRepository
from rag.db.repositories.jobs import SqlJobRepository
from rag.db.repositories.query_logs import SqlQueryLogRepository
from rag.db.session import get_session
from rag.domain.interfaces import (
    LLM,
    Chunker,
    ChunkLookup,
    ChunkRepository,
    DocumentLookup,
    DocumentRepository,
    Embedder,
    JobRepository,
    QueryLogRepository,
    Reranker,
    Retriever,
    SparseIndex,
    TokenCounter,
    VectorStore,
)
from rag.generation.context import ContextBuilder
from rag.generation.service import GenerationService
from rag.ingestion.registry import ExtractorRegistry
from rag.ingestion.service import IngestionService
from rag.observability.cache import ResponseCache
from rag.observability.metrics import Metrics
from rag.retrieval.pipeline import build_retriever


def get_app_settings(request: Request) -> Settings:
    """Provide application settings, respecting per-app state overrides."""
    settings = getattr(request.app.state, "settings", None)
    if settings is not None:
        return settings  # type: ignore[no-any-return]
    return get_settings()


def get_db_session() -> Generator[Any, None, None]:
    """Yield a database transaction session per request."""
    with get_session() as session:
        yield session


def get_document_repo(
    session: Annotated[Any, Depends(get_db_session)],
) -> DocumentRepository:
    """Provide DocumentRepository bound to current DB session."""
    return SqlDocumentRepository(session)


def get_job_repo(
    session: Annotated[Any, Depends(get_db_session)],
) -> JobRepository:
    """Provide JobRepository bound to current DB session."""
    return SqlJobRepository(session)


def get_chunk_repo(
    session: Annotated[Any, Depends(get_db_session)],
) -> ChunkRepository:
    """Provide ChunkRepository bound to current DB session."""
    return SqlChunkRepository(session)


def get_chunk_lookup(
    session: Annotated[Any, Depends(get_db_session)],
) -> ChunkLookup:
    """Provide ChunkLookup bound to current DB session."""
    return SqlChunkLookup(session)


def get_document_lookup(
    session: Annotated[Any, Depends(get_db_session)],
) -> DocumentLookup:
    """Provide DocumentLookup bound to current DB session."""
    return SqlDocumentLookup(session)


def get_document_counter(
    session: Annotated[Any, Depends(get_db_session)],
) -> DocumentCounter:
    """Provide DocumentCounter bound to current DB session."""
    return SqlDocumentCounter(session)


def get_query_log_repo(
    session: Annotated[Any, Depends(get_db_session)],
) -> QueryLogRepository:
    """Provide QueryLogRepository bound to current DB session."""
    return SqlQueryLogRepository(session)


def get_embedder(request: Request) -> Embedder:
    """Provide application-scoped Embedder from app state."""
    return request.app.state.embedder  # type: ignore[no-any-return]


def get_vector_store(request: Request) -> VectorStore:
    """Provide application-scoped VectorStore from app state."""
    return request.app.state.vector_store  # type: ignore[no-any-return]


def get_sparse_index(request: Request) -> SparseIndex:
    """Provide application-scoped SparseIndex from app state."""
    return request.app.state.sparse_index  # type: ignore[no-any-return]


def get_reranker(request: Request) -> Reranker | None:
    """Provide application-scoped Reranker from app state if configured."""
    return cast(Reranker | None, getattr(request.app.state, "reranker", None))


def get_llm(request: Request) -> LLM:
    """Provide application-scoped LLM from app state."""
    return request.app.state.llm  # type: ignore[no-any-return]


def get_token_counter(request: Request) -> TokenCounter:
    """Provide application-scoped TokenCounter, creating and caching it lazily."""
    token_counter = getattr(request.app.state, "token_counter", None)
    if token_counter is None:
        settings = get_app_settings(request)
        token_counter = HuggingFaceTokenCounter(settings.tokenizer_model)
        request.app.state.token_counter = token_counter
    return cast(TokenCounter, token_counter)


def get_chunker(request: Request) -> Chunker:
    """Provide application-scoped Chunker, creating and caching it lazily."""
    chunker = getattr(request.app.state, "chunker", None)
    if chunker is None:
        settings = get_app_settings(request)
        chunker = ChunkerFactory.create(settings, token_counter=get_token_counter(request))
        request.app.state.chunker = chunker
    return cast(Chunker, chunker)


def get_extractor_registry(request: Request) -> ExtractorRegistry:
    """Provide application-scoped ExtractorRegistry from app state."""
    registry = getattr(request.app.state, "extractor_registry", None)
    if registry is not None:
        return registry  # type: ignore[no-any-return]
    return ExtractorRegistry()


def get_metrics(request: Request) -> Metrics | None:
    """Provide application-scoped Metrics from app state if configured."""
    return cast(Metrics | None, getattr(request.app.state, "metrics", None))


def get_response_cache(request: Request) -> ResponseCache | None:
    """Provide application-scoped ResponseCache from app state if configured."""
    return cast(ResponseCache | None, getattr(request.app.state, "response_cache", None))


def get_ingestion_service(
    doc_repo: Annotated[DocumentRepository, Depends(get_document_repo)],
    job_repo: Annotated[JobRepository, Depends(get_job_repo)],
    registry: Annotated[ExtractorRegistry, Depends(get_extractor_registry)],
) -> IngestionService:
    """Provide request-scoped IngestionService."""
    return IngestionService(doc_repo=doc_repo, job_repo=job_repo, registry=registry)


def get_document_deleter(
    request: Request,
    doc_repo: Annotated[DocumentRepository, Depends(get_document_repo)],
    vector_store: Annotated[VectorStore, Depends(get_vector_store)],
    sparse_index: Annotated[SparseIndex, Depends(get_sparse_index)],
    metrics: Annotated[Metrics | None, Depends(get_metrics)],
    response_cache: Annotated[ResponseCache | None, Depends(get_response_cache)],
) -> DocumentDeleter:
    """Provide DocumentDeleter for deleting documents and their artifacts."""
    settings = get_app_settings(request)
    return DocumentDeleter(
        doc_repo=doc_repo,
        vector_store=vector_store,
        sparse_index=sparse_index,
        upload_dir=settings.upload_dir,
        metrics=metrics,
        response_cache=response_cache,
    )


def get_pipeline_indexer(
    doc_repo: Annotated[DocumentRepository, Depends(get_document_repo)],
    job_repo: Annotated[JobRepository, Depends(get_job_repo)],
    chunk_repo: Annotated[ChunkRepository, Depends(get_chunk_repo)],
    registry: Annotated[ExtractorRegistry, Depends(get_extractor_registry)],
    chunker: Annotated[Chunker, Depends(get_chunker)],
    embedder: Annotated[Embedder, Depends(get_embedder)],
    vector_store: Annotated[VectorStore, Depends(get_vector_store)],
    sparse_index: Annotated[SparseIndex, Depends(get_sparse_index)],
    metrics: Annotated[Metrics | None, Depends(get_metrics)],
    response_cache: Annotated[ResponseCache | None, Depends(get_response_cache)],
) -> PipelineIndexer:
    """Provide PipelineIndexer for background document ingestion & indexing."""
    return PipelineIndexer(
        doc_repo=doc_repo,
        job_repo=job_repo,
        chunk_repo=chunk_repo,
        registry=registry,
        chunker=chunker,
        embedder=embedder,
        vector_store=vector_store,
        sparse_index=sparse_index,
        metrics=metrics,
        response_cache=response_cache,
    )


def get_retriever(
    request: Request,
    embedder: Annotated[Embedder, Depends(get_embedder)],
    vector_store: Annotated[VectorStore, Depends(get_vector_store)],
    sparse_index: Annotated[SparseIndex, Depends(get_sparse_index)],
    chunk_lookup: Annotated[ChunkLookup, Depends(get_chunk_lookup)],
    reranker: Annotated[Reranker | None, Depends(get_reranker)],
) -> Retriever:
    """Provide configured Retriever pipeline."""
    settings: Settings = getattr(request.app.state, "settings", None) or get_settings()
    return build_retriever(
        settings=settings,
        embedder=embedder,
        vector_store=vector_store,
        sparse_index=sparse_index,
        chunk_lookup=chunk_lookup,
        reranker=reranker,
    )


def get_generation_service(
    request: Request,
    retriever: Annotated[Retriever, Depends(get_retriever)],
    llm: Annotated[LLM, Depends(get_llm)],
    document_lookup: Annotated[DocumentLookup, Depends(get_document_lookup)],
    token_counter: Annotated[TokenCounter, Depends(get_token_counter)],
) -> GenerationService:
    """Provide request-scoped GenerationService."""
    settings = get_app_settings(request)
    context_builder = ContextBuilder(
        token_counter=token_counter,
        token_budget=settings.context_token_budget,
    )
    return GenerationService(
        retriever=retriever,
        llm=llm,
        context_builder=context_builder,
        document_lookup=document_lookup,
        settings=settings,
    )
