"""Unit tests for Prometheus metrics with isolated registries."""

from __future__ import annotations

from prometheus_client import CollectorRegistry

from rag.observability.metrics import Metrics


def test_metrics_use_isolated_registries() -> None:
    """Two Metrics instances must not share state or pollute the global registry."""
    m1 = Metrics(registry=CollectorRegistry())
    m2 = Metrics(registry=CollectorRegistry())

    m1.record_request(method="GET", route="/health", status=200, latency_seconds=0.01)
    m1.record_refusal()

    text1 = m1.render().decode("utf-8")
    text2 = m2.render().decode("utf-8")

    assert 'rag_requests_total{method="GET",route="/health",status="200"} 1.0' in text1
    assert "rag_refusals_total 1.0" in text1
    assert 'route="/health"' not in text2
    assert "rag_refusals_total 0.0" in text2


def test_metrics_counters_histograms_and_gauge() -> None:
    """Metrics should record requests, errors, refusals, cache, stages, and indexed chunks."""
    m = Metrics()

    m.record_request(method="POST", route="/v1/query", status=200, latency_seconds=0.125)
    m.record_error(code="gateway_timeout")
    m.record_refusal()
    m.record_cache_hit()
    m.record_cache_miss()
    m.record_stage(stage="retrieve", latency_seconds=0.02)
    m.record_stage(stage="rerank", latency_seconds=0.03)
    m.record_stage(stage="context", latency_seconds=0.005)
    m.record_stage(stage="generate", latency_seconds=0.07)
    m.set_indexed_chunks(42)
    m.inc_indexed_chunks(8)
    m.dec_indexed_chunks(10)

    rendered = m.render().decode("utf-8")

    assert 'rag_requests_total{method="POST",route="/v1/query",status="200"} 1.0' in rendered
    assert 'rag_errors_total{code="gateway_timeout"} 1.0' in rendered
    assert "rag_refusals_total 1.0" in rendered
    assert "rag_cache_hits_total 1.0" in rendered
    assert "rag_cache_misses_total 1.0" in rendered
    assert 'rag_stage_latency_seconds_count{stage="retrieve"} 1.0' in rendered
    assert 'rag_stage_latency_seconds_count{stage="rerank"} 1.0' in rendered
    assert 'rag_stage_latency_seconds_count{stage="context"} 1.0' in rendered
    assert 'rag_stage_latency_seconds_count{stage="generate"} 1.0' in rendered
    assert 'rag_request_latency_seconds_count{method="POST",route="/v1/query"} 1.0' in rendered
    assert "rag_indexed_chunks 40.0" in rendered
