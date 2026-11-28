"""Consistent JSON error handling for the API."""

from __future__ import annotations

import logging
import uuid

import structlog
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from starlette.exceptions import HTTPException as StarletteHTTPException

from rag.domain.errors import (
    DocumentNotFoundError,
    FileTooLargeError,
    JobNotFoundError,
    LLMTimeoutError,
    LLMUnavailableError,
    QueryLogNotFoundError,
    UnsupportedFileTypeError,
)

logger = logging.getLogger(__name__)


class ErrorDetail(BaseModel):
    """Detailed error object."""

    code: str
    message: str
    request_id: str


class ErrorResponse(BaseModel):
    """Standard API error envelope."""

    error: ErrorDetail


class AuthenticationError(Exception):
    """Raised when authentication fails or API key is missing/invalid."""

    def __init__(self, message: str = "Invalid or missing API key") -> None:
        self.message = message
        super().__init__(message)


class RateLimitError(Exception):
    """Raised when an API key exceeds its rate limit."""

    def __init__(self, retry_after: int, message: str = "Rate limit exceeded") -> None:
        self.retry_after = retry_after
        self.message = message
        super().__init__(message)


def _get_request_id(request: Request) -> str:
    """Retrieve request ID from headers or state, or generate a fallback."""
    req_id = request.headers.get("X-Request-ID")
    if req_id:
        return req_id
    ctx_id = structlog.contextvars.get_contextvars().get("request_id")
    if ctx_id and isinstance(ctx_id, str):
        return ctx_id
    state_id = getattr(request.state, "request_id", None)
    if state_id and isinstance(state_id, str):
        return state_id
    return str(uuid.uuid4())


def _build_error_response(
    status_code: int,
    code: str,
    message: str,
    request: Request,
    headers: dict[str, str] | None = None,
) -> JSONResponse:
    request_id = _get_request_id(request)
    metrics = getattr(request.app.state, "metrics", None)
    if metrics is not None and hasattr(metrics, "record_error"):
        metrics.record_error(code)
    response_headers = dict(headers or {})
    response_headers["X-Request-ID"] = request_id
    body = {
        "error": {
            "code": code,
            "message": message,
            "request_id": request_id,
        }
    }
    return JSONResponse(status_code=status_code, content=body, headers=response_headers)


def register_error_handlers(app: FastAPI) -> None:
    """Register all domain and framework exception handlers."""

    @app.exception_handler(AuthenticationError)
    async def auth_error_handler(request: Request, exc: AuthenticationError) -> JSONResponse:
        return _build_error_response(401, "unauthorized", exc.message, request)

    @app.exception_handler(RateLimitError)
    async def rate_limit_error_handler(request: Request, exc: RateLimitError) -> JSONResponse:
        return _build_error_response(
            429,
            "rate_limit_exceeded",
            f"{exc.message}. Try again in {exc.retry_after} seconds.",
            request,
            headers={"Retry-After": str(exc.retry_after)},
        )

    @app.exception_handler(DocumentNotFoundError)
    async def doc_not_found_handler(request: Request, exc: DocumentNotFoundError) -> JSONResponse:
        return _build_error_response(404, "not_found", "Document not found.", request)

    @app.exception_handler(JobNotFoundError)
    async def job_not_found_handler(request: Request, exc: JobNotFoundError) -> JSONResponse:
        return _build_error_response(404, "not_found", "Ingestion job not found.", request)

    @app.exception_handler(QueryLogNotFoundError)
    async def query_log_not_found_handler(
        request: Request, exc: QueryLogNotFoundError
    ) -> JSONResponse:
        return _build_error_response(404, "not_found", "Query log entry not found.", request)

    @app.exception_handler(FileTooLargeError)
    async def file_too_large_handler(request: Request, exc: FileTooLargeError) -> JSONResponse:
        return _build_error_response(
            413,
            "file_too_large",
            f"File size {exc.size_bytes} exceeds maximum allowed size of {exc.max_bytes} bytes.",
            request,
        )

    @app.exception_handler(UnsupportedFileTypeError)
    async def unsupported_file_type_handler(
        request: Request, exc: UnsupportedFileTypeError
    ) -> JSONResponse:
        return _build_error_response(
            415,
            "unsupported_file_type",
            f"Unsupported file type for {exc.filename!r}.",
            request,
        )

    @app.exception_handler(LLMTimeoutError)
    async def llm_timeout_handler(request: Request, exc: LLMTimeoutError) -> JSONResponse:
        logger.error("LLM timeout error: %s", exc)
        return _build_error_response(
            504,
            "gateway_timeout",
            "Language model request timed out.",
            request,
        )

    @app.exception_handler(LLMUnavailableError)
    async def llm_unavailable_handler(request: Request, exc: LLMUnavailableError) -> JSONResponse:
        logger.error("LLM unavailable error: %s", exc)
        return _build_error_response(
            503,
            "service_unavailable",
            "Language model service is unavailable.",
            request,
        )

    @app.exception_handler(RequestValidationError)
    async def validation_error_handler(
        request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        return _build_error_response(
            422,
            "validation_error",
            "Invalid request payload or parameters.",
            request,
        )

    @app.exception_handler(StarletteHTTPException)
    async def http_exception_handler(request: Request, exc: StarletteHTTPException) -> JSONResponse:
        code_map = {
            401: "unauthorized",
            403: "forbidden",
            404: "not_found",
            405: "method_not_allowed",
            413: "file_too_large",
            415: "unsupported_file_type",
            422: "validation_error",
            429: "rate_limit_exceeded",
        }
        code = code_map.get(exc.status_code, "http_error")
        message = str(exc.detail) if exc.detail else "HTTP request failed."
        return _build_error_response(
            exc.status_code, code, message, request, headers=dict(exc.headers or {})
        )

    @app.exception_handler(Exception)
    async def generic_exception_handler(request: Request, exc: Exception) -> JSONResponse:
        logger.exception("Unhandled server error: %s", exc)
        return _build_error_response(
            500,
            "internal_error",
            "An internal server error occurred.",
            request,
        )
