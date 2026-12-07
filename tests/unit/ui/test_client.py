"""Unit tests for the HTTP API client in ui/client.py using httpx.MockTransport."""

from __future__ import annotations

import json
import uuid
from collections.abc import Iterator

import httpx
import pytest
from ui.client import (
    ApiError,
    CitationItem,
    DocumentListResult,
    FeedbackResult,
    FileTooLargeApiError,
    GatewayTimeoutApiError,
    HealthStatus,
    JobStatusResult,
    NotFoundApiError,
    QueryResult,
    RagApiClient,
    RateLimitApiError,
    ServiceUnavailableApiError,
    StreamEvent,
    UnauthorizedApiError,
    UnsupportedFileTypeApiError,
    UploadResult,
    ValidationApiError,
)


def _json_response(
    status_code: int,
    payload: object,
    headers: dict[str, str] | None = None,
) -> httpx.Response:
    return httpx.Response(
        status_code=status_code,
        json=payload,
        headers=headers or {},
    )


def test_health_check_and_auth_header_not_required() -> None:
    seen_paths: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_paths.append(request.url.path)
        assert request.method == "GET"
        return _json_response(200, {"status": "ok", "version": "0.1.0"})

    client = RagApiClient(
        base_url="http://api.test:8000/",
        api_key="secret-123",
        transport=httpx.MockTransport(handler),
    )
    health = client.health()
    assert health == HealthStatus(status="ok", version="0.1.0")
    assert seen_paths == ["/health"]


def test_auth_header_sent_on_v1_requests() -> None:
    seen_headers: list[str | None] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_headers.append(request.headers.get("X-API-Key"))
        return _json_response(
            200,
            {"items": [], "total": 0, "limit": 20, "offset": 0},
        )

    client = RagApiClient(
        base_url="http://api.test:8000",
        api_key="my-api-key",
        transport=httpx.MockTransport(handler),
    )
    result = client.list_documents()
    assert result == DocumentListResult(items=[], total=0, limit=20, offset=0)
    assert seen_headers == ["my-api-key"]


def test_upload_document_normal_and_duplicate() -> None:
    doc_id = str(uuid.uuid4())
    job_id = str(uuid.uuid4())
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        assert request.method == "POST"
        assert request.url.path == "/v1/documents"
        assert request.headers.get("X-API-Key") == "k1"
        assert b"hello.txt" in request.content
        if calls == 1:
            return _json_response(
                202,
                {"job_id": job_id, "document_id": doc_id, "duplicate": False},
            )
        return _json_response(
            202,
            {"job_id": None, "document_id": doc_id, "duplicate": True},
        )

    client = RagApiClient(
        base_url="http://api.test:8000",
        api_key="k1",
        transport=httpx.MockTransport(handler),
    )

    first = client.upload_document("hello.txt", b"hello world", "text/plain")
    assert first == UploadResult(document_id=doc_id, job_id=job_id, duplicate=False)

    second = client.upload_document("hello.txt", b"hello world", "text/plain")
    assert second == UploadResult(document_id=doc_id, job_id=None, duplicate=True)


def test_get_job_and_list_and_delete_documents() -> None:
    doc_id = str(uuid.uuid4())
    job_id = str(uuid.uuid4())

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.headers.get("X-API-Key") == "k1"
        if request.method == "GET" and request.url.path == f"/v1/jobs/{job_id}":
            return _json_response(
                200,
                {
                    "id": job_id,
                    "document_id": doc_id,
                    "status": "succeeded",
                    "error": None,
                    "started_at": "2026-12-04T00:00:00Z",
                    "finished_at": "2026-12-04T00:00:01Z",
                },
            )
        if request.method == "GET" and request.url.path == "/v1/documents":
            assert request.url.params.get("limit") == "10"
            assert request.url.params.get("offset") == "5"
            assert request.url.params.get("status") == "ready"
            return _json_response(
                200,
                {
                    "items": [
                        {
                            "id": doc_id,
                            "filename": "guide.pdf",
                            "content_hash": "abc",
                            "status": "ready",
                            "metadata": {"pages": 3},
                            "created_at": "2026-12-04T00:00:00Z",
                            "updated_at": "2026-12-04T00:00:01Z",
                        }
                    ],
                    "total": 1,
                    "limit": 10,
                    "offset": 5,
                },
            )
        if request.method == "DELETE" and request.url.path == f"/v1/documents/{doc_id}":
            return httpx.Response(status_code=204)
        raise AssertionError(f"Unexpected request: {request.method} {request.url}")

    client = RagApiClient(
        base_url="http://api.test:8000",
        api_key="k1",
        transport=httpx.MockTransport(handler),
    )

    job = client.get_job(job_id)
    assert job == JobStatusResult(
        id=job_id,
        document_id=doc_id,
        status="succeeded",
        error=None,
        started_at="2026-12-04T00:00:00Z",
        finished_at="2026-12-04T00:00:01Z",
    )

    docs = client.list_documents(limit=10, offset=5, status="ready")
    assert docs.total == 1
    assert len(docs.items) == 1
    assert docs.items[0].id == doc_id
    assert docs.items[0].filename == "guide.pdf"
    assert docs.items[0].status == "ready"

    client.delete_document(doc_id)


def test_non_streaming_query_and_feedback() -> None:
    doc_id = str(uuid.uuid4())
    chunk_id = str(uuid.uuid4())
    log_id = str(uuid.uuid4())

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.headers.get("X-API-Key") == "k1"
        if request.method == "POST" and request.url.path == "/v1/query":
            body = json.loads(request.content.decode())
            assert body == {
                "question": "What is RAG?",
                "k": 4,
                "document_ids": [doc_id],
                "stream": False,
            }
            return _json_response(
                200,
                {
                    "query_log_id": log_id,
                    "answer": "RAG combines retrieval and generation [1].",
                    "refused": False,
                    "citations": [
                        {
                            "index": 1,
                            "document_id": doc_id,
                            "document_name": "guide.pdf",
                            "page": 2,
                            "section": "Overview",
                            "text": "Retrieval augmented generation.",
                        }
                    ],
                    "trace": [
                        {
                            "stage": "dense",
                            "latency_ms": 12.5,
                            "results": [[chunk_id, 0.91]],
                            "invalid_citations": 0,
                        }
                    ],
                    "cached": False,
                },
            )
        if request.method == "POST" and request.url.path == "/v1/feedback":
            body = json.loads(request.content.decode())
            assert body == {
                "query_log_id": log_id,
                "feedback": "up",
                "comment": "Helpful",
            }
            return _json_response(200, {"status": "ok"})
        raise AssertionError(f"Unexpected request: {request.method} {request.url}")

    client = RagApiClient(
        base_url="http://api.test:8000",
        api_key="k1",
        transport=httpx.MockTransport(handler),
    )

    res = client.query("What is RAG?", k=4, document_ids=[doc_id])
    assert isinstance(res, QueryResult)
    assert res.query_log_id == log_id
    assert res.refused is False
    assert len(res.citations) == 1
    assert res.citations[0] == CitationItem(
        index=1,
        document_id=doc_id,
        document_name="guide.pdf",
        page=2,
        section="Overview",
        text="Retrieval augmented generation.",
    )
    assert len(res.trace) == 1
    assert res.trace[0].stage == "dense"
    assert res.trace[0].results == [(chunk_id, 0.91)]

    fb = client.submit_feedback(log_id, "up", comment="Helpful")
    assert fb == FeedbackResult(status="ok")


def test_query_stream_parses_token_citations_done_events() -> None:
    doc_id = str(uuid.uuid4())
    log_id = str(uuid.uuid4())

    class _ChunkedByteStream(httpx.SyncByteStream):
        def __init__(self, chunks: list[bytes]) -> None:
            self._chunks = chunks

        def __iter__(self) -> Iterator[bytes]:
            yield from self._chunks

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.method == "POST"
        assert request.url.path == "/v1/query"
        assert request.headers.get("X-API-Key") == "k1"
        body = json.loads(request.content.decode())
        assert body["stream"] is True

        citations_json = json.dumps(
            [
                {
                    "index": 1,
                    "document_id": doc_id,
                    "document_name": "doc.md",
                    "page": 1,
                    "section": "Intro",
                    "text": "Hello world.",
                }
            ]
        )
        sse_payload = (
            'event: token\ndata: {"token": "Hello "}\n\n'
            'event: token\ndata: {"token": "world [1]."}\r\n\r\n'
            ": keep-alive comment\n\n"
            f"event: citations\ndata: {citations_json}\n\n"
            f'event: done\ndata: {{"query_log_id": "{log_id}"}}\n\n'
        ).encode()
        # Split mid-event to verify chunked SSE framing
        chunks = [sse_payload[:25], sse_payload[25:90], sse_payload[90:]]
        return httpx.Response(
            status_code=200,
            headers={"content-type": "text/event-stream"},
            stream=_ChunkedByteStream(chunks),
        )

    client = RagApiClient(
        base_url="http://api.test:8000",
        api_key="k1",
        transport=httpx.MockTransport(handler),
    )

    events = list(client.query_stream("Hi?", k=3))
    assert events == [
        StreamEvent(kind="token", token="Hello "),
        StreamEvent(kind="token", token="world [1]."),
        StreamEvent(
            kind="citations",
            citations=[
                CitationItem(
                    index=1,
                    document_id=doc_id,
                    document_name="doc.md",
                    page=1,
                    section="Intro",
                    text="Hello world.",
                )
            ],
        ),
        StreamEvent(kind="done", query_log_id=log_id),
    ]


def test_query_stream_parses_error_event() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        sse_body = (
            b'event: token\ndata: {"token": "partial "}\n\n'
            b'event: error\ndata: {"message": "The request could not be completed."}\n\n'
        )
        return httpx.Response(
            status_code=200,
            headers={"content-type": "text/event-stream"},
            content=sse_body,
        )

    client = RagApiClient(
        base_url="http://api.test:8000",
        api_key="k1",
        transport=httpx.MockTransport(handler),
    )

    events = list(client.query_stream("Will fail?"))
    assert events == [
        StreamEvent(kind="token", token="partial "),
        StreamEvent(kind="error", error_message="The request could not be completed."),
    ]


@pytest.mark.parametrize(
    ("status_code", "code", "expected_cls", "headers"),
    [
        (401, "unauthorized", UnauthorizedApiError, {}),
        (404, "not_found", NotFoundApiError, {}),
        (413, "file_too_large", FileTooLargeApiError, {}),
        (415, "unsupported_file_type", UnsupportedFileTypeApiError, {}),
        (422, "validation_error", ValidationApiError, {}),
        (429, "rate_limit_exceeded", RateLimitApiError, {"Retry-After": "12"}),
        (503, "service_unavailable", ServiceUnavailableApiError, {}),
        (504, "gateway_timeout", GatewayTimeoutApiError, {}),
        (500, "internal_error", ApiError, {}),
    ],
)
def test_error_mapping_from_envelope(
    status_code: int,
    code: str,
    expected_cls: type[ApiError],
    headers: dict[str, str],
) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return _json_response(
            status_code,
            {
                "error": {
                    "code": code,
                    "message": f"Error for {code}",
                    "request_id": "req-42",
                }
            },
            headers=headers,
        )

    client = RagApiClient(
        base_url="http://api.test:8000",
        api_key="k1",
        transport=httpx.MockTransport(handler),
    )

    with pytest.raises(expected_cls) as exc_info:
        client.list_documents()

    err = exc_info.value
    assert err.status_code == status_code
    assert err.code == code
    assert err.message == f"Error for {code}"
    assert err.request_id == "req-42"
    if isinstance(err, RateLimitApiError):
        assert err.retry_after == 12


def test_error_mapping_non_json_body_and_streaming_http_error() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(status_code=502, text="Bad Gateway")

    client = RagApiClient(
        base_url="http://api.test:8000",
        api_key="k1",
        transport=httpx.MockTransport(handler),
    )

    with pytest.raises(ApiError) as exc_info:
        client.health()
    assert exc_info.value.status_code == 502
    assert "Bad Gateway" in exc_info.value.message

    with pytest.raises(ApiError) as stream_exc:
        list(client.query_stream("Hi?"))
    assert stream_exc.value.status_code == 502
