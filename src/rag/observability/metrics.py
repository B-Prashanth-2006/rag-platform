"""Prometheus metrics with isolated registries and HTTP request middleware."""

from __future__ import annotations

import time
from collections.abc import Awaitable, Callable

from prometheus_client import (
    CONTENT_TYPE_LATEST,
    CollectorRegistry,
    Counter,
    Gauge,
    Histogram,
    generate_latest,
)
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import Response

METRICS_CONTENT_TYPE = CONTENT_TYPE_LATEST


class Metrics:
    """Container for application Prometheus metrics bound to a dedicated registry."""

    def __init__(self, registry: CollectorRegistry | None = None) -> None:
        self.registry = registry if registry is not None else CollectorRegistry()

        self.requests_total = Counter(
            "rag_requests_total",
            "Total HTTP requests handled by the API.",
            labelnames=("method", "route", "status"),
            registry=self.registry,
        )
        self.errors_total = Counter(
            "rag_errors_total",
            "Total API errors by error code.",
            labelnames=("code",),
            registry=self.registry,
        )
        self.refusals_total = Counter(
            "rag_refusals_total",
            "Total queries refused due to insufficient evidence.",
            registry=self.registry,
        )
        self.cache_hits_total = Counter(
            "rag_cache_hits_total",
            "Total response cache hits.",
            registry=self.registry,
        )
        self.cache_misses_total = Counter(
            "rag_cache_misses_total",
            "Total response cache misses.",
            registry=self.registry,
        )
        self.stage_latency_seconds = Histogram(
            "rag_stage_latency_seconds",
            "Latency of individual RAG pipeline stages in seconds.",
            labelnames=("stage",),
            registry=self.registry,
        )
        self.request_latency_seconds = Histogram(
            "rag_request_latency_seconds",
            "HTTP request latency in seconds.",
            labelnames=("method", "route"),
            registry=self.registry,
        )
        self.indexed_chunks = Gauge(
            "rag_indexed_chunks",
            "Current number of indexed chunks.",
            registry=self.registry,
        )

    def record_request(
        self,
        method: str,
        route: str,
        status: int,
        latency_seconds: float,
    ) -> None:
        """Record an HTTP request count and latency observation."""
        self.requests_total.labels(method=method, route=route, status=str(status)).inc()
        self.request_latency_seconds.labels(method=method, route=route).observe(
            max(0.0, latency_seconds)
        )

    def record_error(self, code: str) -> None:
        """Increment the error counter for a mapped error code."""
        self.errors_total.labels(code=code).inc()

    def record_refusal(self) -> None:
        """Increment the query refusal counter."""
        self.refusals_total.inc()

    def record_cache_hit(self) -> None:
        """Increment the response cache hit counter."""
        self.cache_hits_total.inc()

    def record_cache_miss(self) -> None:
        """Increment the response cache miss counter."""
        self.cache_misses_total.inc()

    def record_stage(self, stage: str, latency_seconds: float) -> None:
        """Observe latency in seconds for a pipeline stage."""
        self.stage_latency_seconds.labels(stage=stage).observe(max(0.0, latency_seconds))

    def set_indexed_chunks(self, count: int) -> None:
        """Set the current indexed chunks gauge."""
        self.indexed_chunks.set(max(0, count))

    def inc_indexed_chunks(self, delta: int) -> None:
        """Increment the indexed chunks gauge."""
        if delta > 0:
            self.indexed_chunks.inc(delta)

    def dec_indexed_chunks(self, delta: int) -> None:
        """Decrement the indexed chunks gauge."""
        if delta > 0:
            self.indexed_chunks.dec(delta)

    def render(self) -> bytes:
        """Render metrics in Prometheus text exposition format."""
        return generate_latest(self.registry)


def _extract_route_template(request: Request) -> str:
    """Return the matched route template (never raw path with IDs), or 'unmatched'."""
    route = request.scope.get("route")
    if route is not None and hasattr(route, "path"):
        route_path = str(route.path)
        route_segments = [s for s in route_path.split("/") if s]
        url_segments = [s for s in request.url.path.split("/") if s]
        if len(url_segments) > len(route_segments):
            prefix = "/" + "/".join(url_segments[: len(url_segments) - len(route_segments)])
            return f"{prefix}{route_path}"
        return route_path
    return "unmatched"


class MetricsMiddleware(BaseHTTPMiddleware):
    """Middleware recording request counts and latencies into app.state.metrics."""

    async def dispatch(
        self,
        request: Request,
        call_next: Callable[[Request], Awaitable[Response]],
    ) -> Response:
        started = time.perf_counter()
        status_code = 500
        try:
            response = await call_next(request)
            status_code = response.status_code
            return response
        finally:
            metrics: Metrics | None = getattr(request.app.state, "metrics", None)
            if metrics is not None:
                elapsed = time.perf_counter() - started
                route = _extract_route_template(request)
                metrics.record_request(
                    method=request.method,
                    route=route,
                    status=status_code,
                    latency_seconds=elapsed,
                )
