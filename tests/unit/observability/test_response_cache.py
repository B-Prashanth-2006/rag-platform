"""Unit tests for the in-memory LRU + TTL response cache."""

from __future__ import annotations

import uuid

from rag.domain.entities import Answer
from rag.observability.cache import ResponseCache


class _FakeClock:
    def __init__(self, now: float = 100.0) -> None:
        self.now = now

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


def _make_answer(text: str, refused: bool = False) -> Answer:
    return Answer(
        text=text,
        refused=refused,
        citations=[],
        trace=[],
        top_score=0.9,
        prompt_version="v1",
    )


def test_cache_hit_and_miss_with_normalized_question_and_filter() -> None:
    """Cache should normalize whitespace/case and sort document_ids in the key."""
    clock = _FakeClock()
    cache = ResponseCache(max_entries=10, ttl_seconds=60.0, clock=clock)

    doc_a = uuid.UUID("00000000-0000-0000-0000-000000000001")
    doc_b = uuid.UUID("00000000-0000-0000-0000-000000000002")

    assert cache.get("What is RAG?", k=5, document_ids=[doc_a, doc_b]) is None

    ans = _make_answer("RAG is retrieval-augmented generation.")
    cache.put("  What   is RAG? ", k=5, document_ids=[doc_b, doc_a], value=ans)

    hit = cache.get("what is rag?", k=5, document_ids=[doc_a, doc_b])
    assert hit is not None
    assert hit.text == ans.text

    # Different k or different filter is a miss
    assert cache.get("what is rag?", k=3, document_ids=[doc_a, doc_b]) is None
    assert cache.get("what is rag?", k=5, document_ids=None) is None


def test_cache_ttl_expiry() -> None:
    """Entries should expire after ttl_seconds."""
    clock = _FakeClock(now=0.0)
    cache = ResponseCache(max_entries=10, ttl_seconds=30.0, clock=clock)

    ans = _make_answer("Cached answer")
    cache.put("q1", k=5, document_ids=None, value=ans)

    clock.advance(29.9)
    assert cache.get("q1", k=5, document_ids=None) is not None

    clock.advance(0.2)
    assert cache.get("q1", k=5, document_ids=None) is None


def test_cache_lru_eviction() -> None:
    """Oldest-accessed entry should be evicted when max_entries is exceeded."""
    clock = _FakeClock()
    cache = ResponseCache(max_entries=2, ttl_seconds=60.0, clock=clock)

    cache.put("q1", k=5, document_ids=None, value=_make_answer("a1"))
    cache.put("q2", k=5, document_ids=None, value=_make_answer("a2"))

    # Access q1 so q2 becomes least-recently-used
    assert cache.get("q1", k=5, document_ids=None) is not None

    cache.put("q3", k=5, document_ids=None, value=_make_answer("a3"))

    assert cache.get("q1", k=5, document_ids=None) is not None
    assert cache.get("q2", k=5, document_ids=None) is None
    assert cache.get("q3", k=5, document_ids=None) is not None


def test_cache_invalidation_on_index_version_bump() -> None:
    """Bumping index_version should immediately invalidate prior cached entries."""
    clock = _FakeClock()
    cache = ResponseCache(max_entries=10, ttl_seconds=60.0, clock=clock)

    cache.put("q1", k=5, document_ids=None, value=_make_answer("old answer"))
    assert cache.get("q1", k=5, document_ids=None) is not None

    cache.bump_index_version()
    assert cache.get("q1", k=5, document_ids=None) is None
