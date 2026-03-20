"""Fixed-window rate limiter."""

from __future__ import annotations

import time
from dataclasses import dataclass

from fastapi import HTTPException, Response


@dataclass
class _Window:
    count: int = 0
    reset_at: float = 0.0


class RateLimiter:
    def __init__(self, max_requests: int = 60, window_seconds: int = 60) -> None:
        self._max = max_requests
        self._window = window_seconds
        self._windows: dict[str, _Window] = {}

    def _cleanup(self, now: float) -> None:
        """Remove expired rate-limit windows to prevent memory leak."""
        expired = [k for k, w in self._windows.items() if now >= w.reset_at]
        for k in expired:
            del self._windows[k]

    def check(self, key: str, response: Response) -> None:
        now = time.time()
        if len(self._windows) > 100:
            self._cleanup(now)
        w = self._windows.get(key)
        if not w or now >= w.reset_at:
            w = _Window(count=0, reset_at=now + self._window)
            self._windows[key] = w

        w.count += 1
        remaining = max(0, self._max - w.count)

        response.headers["X-RateLimit-Limit"] = str(self._max)
        response.headers["X-RateLimit-Remaining"] = str(remaining)
        response.headers["X-RateLimit-Reset"] = str(int(w.reset_at))

        if w.count > self._max:
            raise HTTPException(
                status_code=429,
                detail="Rate limit exceeded",
                headers={
                    "X-RateLimit-Limit": str(self._max),
                    "X-RateLimit-Remaining": "0",
                    "X-RateLimit-Reset": str(int(w.reset_at)),
                    "Retry-After": str(int(w.reset_at - now)),
                },
            )
