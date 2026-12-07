"""Plain HTTP client for the RAG Platform API.

Uses only ``httpx`` and the Python standard library; imports nothing from ``rag``.
"""

from __future__ import annotations

import json
import uuid
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Any, Literal

import httpx


class ApiError(Exception):
    """Base exception raised when the RAG API returns an error or cannot be reached."""

    def __init__(
        self,
        status_code: int,
        code: str,
        message: str,
        request_id: str | None = None,
    ) -> None:
        self.status_code = status_code
        self.code = code
        self.message = message
        self.request_id = request_id
        super().__init__(f"[{status_code}] {code}: {message}")


class UnauthorizedApiError(ApiError):
    """Raised on HTTP 401 unauthorized responses."""


class NotFoundApiError(ApiError):
    """Raised on HTTP 404 not found responses."""


class FileTooLargeApiError(ApiError):
    """Raised on HTTP 413 payload too large responses."""


class UnsupportedFileTypeApiError(ApiError):
    """Raised on HTTP 415 unsupported media type responses."""


class ValidationApiError(ApiError):
    """Raised on HTTP 422 validation error responses."""


class RateLimitApiError(ApiError):
    """Raised on HTTP 429 rate limit exceeded responses."""

    def __init__(
        self,
        status_code: int,
        code: str,
        message: str,
        request_id: str | None = None,
        retry_after: int | None = None,
    ) -> None:
        self.retry_after = retry_after
        super().__init__(status_code=status_code, code=code, message=message, request_id=request_id)


class ServiceUnavailableApiError(ApiError):
    """Raised on HTTP 503 service unavailable responses."""


class GatewayTimeoutApiError(ApiError):
    """Raised on HTTP 504 gateway timeout responses."""


_ERROR_CLASS_BY_STATUS: dict[int, type[ApiError]] = {
    401: UnauthorizedApiError,
    404: NotFoundApiError,
    413: FileTooLargeApiError,
    415: UnsupportedFileTypeApiError,
    422: ValidationApiError,
    503: ServiceUnavailableApiError,
    504: GatewayTimeoutApiError,
}


@dataclass(frozen=True)
class HealthStatus:
    """Response from ``GET /health``."""

    status: str
    version: str


@dataclass(frozen=True)
class UploadResult:
    """Response from ``POST /v1/documents``."""

    document_id: str
    job_id: str | None
    duplicate: bool


@dataclass(frozen=True)
class JobStatusResult:
    """Response from ``GET /v1/jobs/{id}``."""

    id: str
    document_id: str
    status: str
    error: str | None
    started_at: str | None
    finished_at: str | None


@dataclass(frozen=True)
class DocumentItem:
    """Single document entry in ``GET /v1/documents``."""

    id: str
    filename: str
    content_hash: str
    status: str
    metadata: dict[str, Any] = field(default_factory=dict)
    created_at: str = ""
    updated_at: str = ""


@dataclass(frozen=True)
class DocumentListResult:
    """Paginated response from ``GET /v1/documents``."""

    items: list[DocumentItem]
    total: int
    limit: int
    offset: int


@dataclass(frozen=True)
class CitationItem:
    """Citation entry returned by ``/v1/query``."""

    index: int
    document_id: str
    document_name: str
    page: int | None
    section: str | None
    text: str


@dataclass(frozen=True)
class StageTraceItem:
    """Per-stage trace entry returned by non-streaming ``/v1/query``."""

    stage: str
    latency_ms: float
    results: list[tuple[str, float]] = field(default_factory=list)
    invalid_citations: int = 0


@dataclass(frozen=True)
class QueryResult:
    """Response from non-streaming ``POST /v1/query``."""

    query_log_id: str
    answer: str
    refused: bool
    citations: list[CitationItem]
    trace: list[StageTraceItem]
    cached: bool = False


@dataclass(frozen=True)
class StreamEvent:
    """Single parsed Server-Sent Event from streaming ``POST /v1/query``."""

    kind: Literal["token", "citations", "done", "error"]
    token: str | None = None
    citations: list[CitationItem] | None = None
    query_log_id: str | None = None
    error_message: str | None = None


@dataclass(frozen=True)
class FeedbackResult:
    """Response from ``POST /v1/feedback``."""

    status: str


def _parse_citation(raw: dict[str, Any]) -> CitationItem:
    return CitationItem(
        index=int(raw["index"]),
        document_id=str(raw["document_id"]),
        document_name=str(raw["document_name"]),
        page=int(raw["page"]) if raw.get("page") is not None else None,
        section=str(raw["section"]) if raw.get("section") is not None else None,
        text=str(raw["text"]),
    )


def _parse_trace(raw: dict[str, Any]) -> StageTraceItem:
    raw_results = raw.get("results") or []
    parsed_results = [(str(item[0]), float(item[1])) for item in raw_results]
    return StageTraceItem(
        stage=str(raw["stage"]),
        latency_ms=float(raw["latency_ms"]),
        results=parsed_results,
        invalid_citations=int(raw.get("invalid_citations", 0)),
    )


def _parse_sse_event(event_name: str, raw_data: str) -> StreamEvent:
    payload: Any = json.loads(raw_data) if raw_data else {}
    if event_name == "token":
        token = str(payload.get("token", "")) if isinstance(payload, dict) else str(payload)
        return StreamEvent(kind="token", token=token)
    if event_name == "citations":
        items = [_parse_citation(item) for item in payload] if isinstance(payload, list) else []
        return StreamEvent(kind="citations", citations=items)
    if event_name == "done":
        log_id = (
            str(payload.get("query_log_id", ""))
            if isinstance(payload, dict) and payload.get("query_log_id") is not None
            else None
        )
        return StreamEvent(kind="done", query_log_id=log_id)
    if event_name == "error":
        message = (
            str(payload.get("message", "Unknown stream error"))
            if isinstance(payload, dict)
            else str(payload)
        )
        return StreamEvent(kind="error", error_message=message)
    raise ApiError(
        status_code=200,
        code="invalid_sse_event",
        message=f"Unsupported SSE event type: {event_name!r}",
    )


def _raise_for_api_error(response: httpx.Response, body_bytes: bytes | None = None) -> None:
    if response.status_code < 400:
        return

    raw_bytes = body_bytes if body_bytes is not None else response.content
    raw_text = raw_bytes.decode("utf-8", errors="replace").strip()

    code = f"http_{response.status_code}"
    message = raw_text or response.reason_phrase or f"HTTP {response.status_code}"
    request_id: str | None = response.headers.get("X-Request-ID")

    try:
        parsed = json.loads(raw_text) if raw_text else None
    except json.JSONDecodeError:
        parsed = None

    if isinstance(parsed, dict):
        error_obj = parsed.get("error")
        if isinstance(error_obj, dict):
            code = str(error_obj.get("code", code))
            message = str(error_obj.get("message", message))
            if error_obj.get("request_id") is not None:
                request_id = str(error_obj["request_id"])

    if response.status_code == 429:
        retry_raw = response.headers.get("Retry-After")
        retry_after: int | None = None
        if retry_raw is not None:
            try:
                retry_after = int(retry_raw)
            except ValueError:
                retry_after = None
        raise RateLimitApiError(
            status_code=429,
            code=code,
            message=message,
            request_id=request_id,
            retry_after=retry_after,
        )

    exc_cls = _ERROR_CLASS_BY_STATUS.get(response.status_code, ApiError)
    raise exc_cls(
        status_code=response.status_code,
        code=code,
        message=message,
        request_id=request_id,
    )


class RagApiClient:
    """Synchronous HTTP client wrapping all RAG Platform API endpoints."""

    def __init__(
        self,
        base_url: str = "http://localhost:8000",
        api_key: str = "dev-secret-key",
        *,
        timeout: float = 60.0,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.timeout = timeout
        self._transport = transport

    def _headers(self) -> dict[str, str]:
        return {"X-API-Key": self.api_key} if self.api_key else {}

    def _client(self) -> httpx.Client:
        return httpx.Client(
            base_url=self.base_url,
            timeout=self.timeout,
            transport=self._transport,
        )

    def _request_json(
        self,
        method: str,
        path: str,
        *,
        auth: bool = True,
        **kwargs: Any,
    ) -> Any:
        headers = dict(kwargs.pop("headers", None) or {})
        if auth:
            headers.update(self._headers())
        try:
            with self._client() as client:
                response = client.request(method, path, headers=headers, **kwargs)
        except httpx.HTTPError as exc:
            raise ApiError(
                status_code=0,
                code="connection_error",
                message=str(exc),
            ) from exc

        _raise_for_api_error(response)
        if response.status_code == 204 or not response.content:
            return None
        return response.json()

    def health(self) -> HealthStatus:
        """Check API health status via ``GET /health``."""
        data = self._request_json("GET", "/health", auth=False)
        return HealthStatus(status=str(data["status"]), version=str(data["version"]))

    def upload_document(
        self,
        filename: str,
        content: bytes,
        content_type: str = "application/octet-stream",
    ) -> UploadResult:
        """Upload a document via ``POST /v1/documents``."""
        data = self._request_json(
            "POST",
            "/v1/documents",
            files={"file": (filename, content, content_type)},
        )
        raw_job_id = data.get("job_id")
        return UploadResult(
            document_id=str(data["document_id"]),
            job_id=str(raw_job_id) if raw_job_id is not None else None,
            duplicate=bool(data["duplicate"]),
        )

    def get_job(self, job_id: str | uuid.UUID) -> JobStatusResult:
        """Fetch ingestion job status via ``GET /v1/jobs/{id}``."""
        data = self._request_json("GET", f"/v1/jobs/{job_id}")
        return JobStatusResult(
            id=str(data["id"]),
            document_id=str(data["document_id"]),
            status=str(data["status"]),
            error=str(data["error"]) if data.get("error") is not None else None,
            started_at=str(data["started_at"]) if data.get("started_at") is not None else None,
            finished_at=str(data["finished_at"]) if data.get("finished_at") is not None else None,
        )

    def list_documents(
        self,
        limit: int = 20,
        offset: int = 0,
        status: str | None = None,
    ) -> DocumentListResult:
        """List documents with pagination and optional status filter."""
        params: dict[str, Any] = {"limit": limit, "offset": offset}
        if status:
            params["status"] = status
        data = self._request_json("GET", "/v1/documents", params=params)
        items = [
            DocumentItem(
                id=str(item["id"]),
                filename=str(item["filename"]),
                content_hash=str(item["content_hash"]),
                status=str(item["status"]),
                metadata=dict(item.get("metadata") or {}),
                created_at=str(item.get("created_at", "")),
                updated_at=str(item.get("updated_at", "")),
            )
            for item in data.get("items", [])
        ]
        return DocumentListResult(
            items=items,
            total=int(data["total"]),
            limit=int(data["limit"]),
            offset=int(data["offset"]),
        )

    def delete_document(self, document_id: str | uuid.UUID) -> None:
        """Delete a document via ``DELETE /v1/documents/{id}``."""
        self._request_json("DELETE", f"/v1/documents/{document_id}")

    def query(
        self,
        question: str,
        k: int = 5,
        document_ids: list[str] | None = None,
    ) -> QueryResult:
        """Run a non-streaming query via ``POST /v1/query``."""
        payload: dict[str, Any] = {
            "question": question,
            "k": k,
            "stream": False,
        }
        if document_ids is not None:
            payload["document_ids"] = document_ids

        data = self._request_json("POST", "/v1/query", json=payload)
        return QueryResult(
            query_log_id=str(data["query_log_id"]),
            answer=str(data["answer"]),
            refused=bool(data["refused"]),
            citations=[_parse_citation(c) for c in data.get("citations", [])],
            trace=[_parse_trace(t) for t in data.get("trace", [])],
            cached=bool(data.get("cached", False)),
        )

    def query_stream(
        self,
        question: str,
        k: int = 5,
        document_ids: list[str] | None = None,
    ) -> Iterator[StreamEvent]:
        """Stream SSE events from ``POST /v1/query`` with ``stream=true``."""
        payload: dict[str, Any] = {
            "question": question,
            "k": k,
            "stream": True,
        }
        if document_ids is not None:
            payload["document_ids"] = document_ids

        try:
            with (
                self._client() as client,
                client.stream(
                    "POST",
                    "/v1/query",
                    headers=self._headers(),
                    json=payload,
                ) as response,
            ):
                if response.status_code >= 400:
                    body = response.read()
                    _raise_for_api_error(response, body_bytes=body)

                event_name = "message"
                data_lines: list[str] = []

                for line in response.iter_lines():
                    if line == "":
                        if data_lines:
                            yield _parse_sse_event(event_name, "\n".join(data_lines))
                            event_name = "message"
                            data_lines = []
                        continue
                    if line.startswith(":"):
                        continue
                    if line.startswith("event:"):
                        event_name = line[6:].strip()
                    elif line.startswith("data:"):
                        data_lines.append(line[6:] if line.startswith("data: ") else line[5:])

                if data_lines:
                    yield _parse_sse_event(event_name, "\n".join(data_lines))
        except httpx.HTTPError as exc:
            raise ApiError(
                status_code=0,
                code="connection_error",
                message=str(exc),
            ) from exc

    def submit_feedback(
        self,
        query_log_id: str | uuid.UUID,
        feedback: Literal["up", "down"],
        comment: str | None = None,
    ) -> FeedbackResult:
        """Submit thumbs up/down feedback via ``POST /v1/feedback``."""
        payload: dict[str, Any] = {
            "query_log_id": str(query_log_id),
            "feedback": feedback,
        }
        if comment is not None:
            payload["comment"] = comment
        data = self._request_json("POST", "/v1/feedback", json=payload)
        return FeedbackResult(status=str(data["status"]))
