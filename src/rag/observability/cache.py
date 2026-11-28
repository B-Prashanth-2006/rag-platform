"""In-memory LRU + TTL response cache keyed by normalized query and index version."""

from __future__ import annotations

import threading
import time
import uuid
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass

from rag.domain.entities import Answer

CacheKey = tuple[str, int, tuple[uuid.UUID, ...] | None, int]


@dataclass(slots=True)
class _CacheEntry:
    value: Answer
    created_at: float


def _normalize_question(question: str) -> str:
    """Collapse whitespace and lowercase question for cache key stability."""
    return " ".join(question.split()).lower()


def _normalize_doc_ids(document_ids: list[uuid.UUID] | None) -> tuple[uuid.UUID, ...] | None:
    """Sort document IDs into an immutable tuple for cache key hashing."""
    if document_ids is None:
        return None
    return tuple(sorted(document_ids))


class ResponseCache:
    """Thread-safe in-memory LRU cache with TTL and index-version invalidation."""

    def __init__(
        self,
        max_entries: int = 256,
        ttl_seconds: float = 300.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._max_entries = max_entries
        self._ttl_seconds = ttl_seconds
        self._clock = clock
        self._index_version = 0
        self._entries: OrderedDict[CacheKey, _CacheEntry] = OrderedDict()
        self._lock = threading.Lock()

    @property
    def index_version(self) -> int:
        """Return the current index version."""
        with self._lock:
            return self._index_version

    def bump_index_version(self) -> int:
        """Increment index version and clear cached entries on index mutation."""
        with self._lock:
            self._index_version += 1
            self._entries.clear()
            return self._index_version

    def _make_key(
        self,
        question: str,
        k: int,
        document_ids: list[uuid.UUID] | None,
    ) -> CacheKey:
        return (
            _normalize_question(question),
            k,
            _normalize_doc_ids(document_ids),
            self._index_version,
        )

    def get(
        self,
        question: str,
        k: int,
        document_ids: list[uuid.UUID] | None = None,
    ) -> Answer | None:
        """Return cached Answer if present and unexpired, else None."""
        if self._max_entries <= 0 or self._ttl_seconds <= 0:
            return None

        with self._lock:
            key = self._make_key(question, k, document_ids)
            entry = self._entries.get(key)
            if entry is None:
                return None

            if self._clock() - entry.created_at > self._ttl_seconds:
                self._entries.pop(key, None)
                return None

            self._entries.move_to_end(key)
            return entry.value

    def put(
        self,
        question: str,
        k: int,
        document_ids: list[uuid.UUID] | None,
        value: Answer,
    ) -> None:
        """Store a non-refused Answer in the cache, evicting LRU entries if full."""
        if self._max_entries <= 0 or self._ttl_seconds <= 0 or value.refused:
            return

        with self._lock:
            key = self._make_key(question, k, document_ids)
            self._entries[key] = _CacheEntry(value=value, created_at=self._clock())
            self._entries.move_to_end(key)
            while len(self._entries) > self._max_entries:
                self._entries.popitem(last=False)
