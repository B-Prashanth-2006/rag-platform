"""In-memory sliding window rate limiter."""

from __future__ import annotations

import math
import threading
import time

from fastapi import Depends, Request

from rag.api.auth import verify_api_key
from rag.api.errors import RateLimitError
from rag.config import Settings, get_settings


class RateLimiter:
    """Sliding-window in-memory rate limiter per key."""

    def __init__(self, requests_per_minute: int = 60, window_seconds: float = 60.0) -> None:
        self.requests_per_minute = requests_per_minute
        self.window_seconds = window_seconds
        self._records: dict[str, list[float]] = {}
        self._lock = threading.Lock()

    def check(self, key: str) -> None:
        """Record a request for key and raise RateLimitError if limit is exceeded."""
        now = time.monotonic()
        threshold = now - self.window_seconds

        with self._lock:
            timestamps = self._records.setdefault(key, [])
            # Evict timestamps outside sliding window
            self._records[key] = [t for t in timestamps if t > threshold]
            valid_timestamps = self._records[key]

            if len(valid_timestamps) >= self.requests_per_minute:
                oldest = valid_timestamps[0]
                retry_after = max(1, math.ceil(self.window_seconds - (now - oldest)))
                raise RateLimitError(retry_after=retry_after)

            valid_timestamps.append(now)


def check_rate_limit(
    request: Request,
    api_key: str = Depends(verify_api_key),
) -> None:
    """Dependency verifying that the caller has not exceeded rate limits."""
    settings: Settings = getattr(request.app.state, "settings", None) or get_settings()
    rate_limiter: RateLimiter = getattr(
        request.app.state,
        "rate_limiter",
        None,
    ) or RateLimiter(requests_per_minute=settings.rate_limit_per_minute)

    rate_limiter.check(api_key)
