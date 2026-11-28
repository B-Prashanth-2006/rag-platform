"""Query routes for grounded answering and SSE streaming."""

from __future__ import annotations

import json
import logging
import time
import uuid
from collections.abc import Iterator
from datetime import UTC, datetime
from typing import Annotated, Any

from fastapi import APIRouter, Depends
from fastapi.responses import StreamingResponse

from rag.api.deps import (
    get_generation_service,
    get_metrics,
    get_query_log_repo,
    get_response_cache,
)
from rag.api.rate_limit import check_rate_limit
from rag.api.schemas import (
    CitationResponse,
    QueryRequest,
    QueryResponse,
    StageTraceResponse,
)
from rag.domain.entities import Answer, Citation, QueryLog, RetrievalFilter, StageTrace
from rag.domain.interfaces import QueryLogRepository
from rag.generation.service import GenerationService
from rag.observability.cache import ResponseCache
from rag.observability.metrics import Metrics

logger = logging.getLogger(__name__)

router = APIRouter(
    prefix="/query",
    tags=["query"],
    dependencies=[Depends(check_rate_limit)],
)


def _extract_retrieved_chunk_ids(trace: list[StageTrace]) -> list[uuid.UUID]:
    """Extract retrieved chunk IDs from the latest retrieval or context trace stage."""
    for stage_name in ("reranked", "fused", "dense", "sparse"):
        for t in reversed(trace):
            if t.stage == stage_name and t.results:
                return [chunk_id for chunk_id, _ in t.results]
    for t in trace:
        if t.stage in ("context", "citations") and t.results:
            return [chunk_id for chunk_id, _ in t.results]
    return []


def _format_sse(event: str, data: Any) -> str:
    """Format a Server-Sent Event block."""
    payload = json.dumps(data) if not isinstance(data, str) else data
    return f"event: {event}\ndata: {payload}\n\n"


def _record_stage_metrics(metrics: Metrics, trace: list[StageTrace]) -> None:
    """Record StageTrace latencies into Prometheus stage histograms."""
    retrieve_ms = 0.0
    has_retrieve = False
    for t in trace:
        if t.stage in ("dense", "sparse", "fused"):
            retrieve_ms += t.latency_ms
            has_retrieve = True
        elif t.stage == "reranked":
            metrics.record_stage("rerank", t.latency_ms / 1000.0)
        elif t.stage in ("context", "generate"):
            metrics.record_stage(t.stage, t.latency_ms / 1000.0)
    if has_retrieve:
        metrics.record_stage("retrieve", retrieve_ms / 1000.0)


@router.post(
    "",
    response_model=None,
    summary="Query the RAG pipeline",
    description=(
        "Submit a question to retrieve relevant chunks and generate a grounded "
        "answer or stream tokens."
    ),
)
def query_pipeline(
    request: QueryRequest,
    generation_service: Annotated[GenerationService, Depends(get_generation_service)],
    query_log_repo: Annotated[QueryLogRepository, Depends(get_query_log_repo)],
    metrics: Annotated[Metrics | None, Depends(get_metrics)],
    response_cache: Annotated[ResponseCache | None, Depends(get_response_cache)],
) -> QueryResponse | StreamingResponse:
    """Answer a user question with retrieved citations or stream tokens via SSE."""
    retrieval_filter = (
        RetrievalFilter(document_ids=request.document_ids)
        if request.document_ids is not None
        else None
    )

    if request.stream:

        def sse_generator() -> Iterator[str]:
            started = time.perf_counter()
            answer_parts: list[str] = []
            citations_list: list[Citation] = []
            try:
                for event in generation_service.answer_stream(
                    question=request.question,
                    k=request.k,
                    filter=retrieval_filter,
                ):
                    if event.kind == "token" and isinstance(event.payload, str):
                        answer_parts.append(event.payload)
                        yield _format_sse("token", {"token": event.payload})
                    elif event.kind == "citations" and isinstance(event.payload, list):
                        citations_list = event.payload
                        citations_resp = [
                            CitationResponse(
                                index=c.index,
                                document_id=c.document_id,
                                document_name=c.document_name,
                                page=c.page,
                                section=c.section,
                                text=c.text,
                            ).model_dump(mode="json")
                            for c in event.payload
                        ]
                        yield _format_sse("citations", citations_resp)
                    elif event.kind == "error":
                        logger.error("Query stream generation error: %s", event.payload)
                        yield _format_sse(
                            "error", {"message": "The request could not be completed."}
                        )
                        return
                    elif event.kind == "done":
                        latency_ms = max(0, int((time.perf_counter() - started) * 1000))
                        chunk_ids = [c.chunk_id for c in citations_list]
                        log = QueryLog(
                            id=uuid.uuid4(),
                            query=request.question,
                            retrieved_chunk_ids=chunk_ids,
                            latency_ms=latency_ms,
                            answer="".join(answer_parts),
                            feedback=None,
                            created_at=datetime.now(UTC),
                        )
                        query_log_repo.add(log)
                        yield _format_sse("done", {"query_log_id": str(log.id)})
                        return
            except Exception as exc:
                logger.error("Unhandled error during query stream: %s", exc)
                yield _format_sse("error", {"message": "The request could not be completed."})

        return StreamingResponse(sse_generator(), media_type="text/event-stream")

    # Non-streaming path
    started = time.perf_counter()
    cached_hit = False
    answer: Answer | None = None
    if response_cache is not None:
        answer = response_cache.get(request.question, request.k, request.document_ids)
        if answer is not None:
            cached_hit = True
            if metrics is not None:
                metrics.record_cache_hit()
        elif metrics is not None:
            metrics.record_cache_miss()

    if answer is None:
        answer = generation_service.answer(
            question=request.question,
            k=request.k,
            filter=retrieval_filter,
        )
        if metrics is not None:
            _record_stage_metrics(metrics, answer.trace)
            if answer.refused:
                metrics.record_refusal()
        if response_cache is not None and not answer.refused:
            response_cache.put(request.question, request.k, request.document_ids, answer)

    latency_ms = max(0, int((time.perf_counter() - started) * 1000))

    chunk_ids = _extract_retrieved_chunk_ids(answer.trace)
    if not chunk_ids and answer.citations:
        chunk_ids = [c.chunk_id for c in answer.citations]

    log = QueryLog(
        id=uuid.uuid4(),
        query=request.question,
        retrieved_chunk_ids=chunk_ids,
        latency_ms=latency_ms,
        answer=answer.text,
        feedback=None,
        created_at=datetime.now(UTC),
    )
    query_log_repo.add(log)

    citations_resp = [
        CitationResponse(
            index=c.index,
            document_id=c.document_id,
            document_name=c.document_name,
            page=c.page,
            section=c.section,
            text=c.text,
        )
        for c in answer.citations
    ]
    trace_resp = [
        StageTraceResponse(
            stage=t.stage,
            latency_ms=t.latency_ms,
            results=t.results,
            invalid_citations=t.invalid_citations,
        )
        for t in answer.trace
    ]
    return QueryResponse(
        query_log_id=log.id,
        answer=answer.text,
        refused=answer.refused,
        citations=citations_resp,
        trace=trace_resp,
        cached=cached_hit,
    )
