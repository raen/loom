"""Tests for rate limiter."""

import time
from unittest.mock import MagicMock

import pytest
from fastapi import HTTPException

from loom.middleware.rate_limit import RateLimiter


def _mock_response() -> MagicMock:
    resp = MagicMock()
    resp.headers = {}
    return resp


def test_allows_under_limit():
    limiter = RateLimiter(max_requests=5, window_seconds=60)
    resp = _mock_response()
    limiter.check("user1", resp)
    assert resp.headers["X-RateLimit-Remaining"] == "4"


def test_blocks_over_limit():
    limiter = RateLimiter(max_requests=2, window_seconds=60)
    resp = _mock_response()
    limiter.check("user1", resp)  # 1
    limiter.check("user1", resp)  # 2
    with pytest.raises(HTTPException) as exc_info:
        limiter.check("user1", resp)  # 3 → blocked
    assert exc_info.value.status_code == 429


def test_separate_users():
    limiter = RateLimiter(max_requests=1, window_seconds=60)
    resp = _mock_response()
    limiter.check("user1", resp)
    limiter.check("user2", resp)  # different user, should not be blocked


def test_headers_set():
    limiter = RateLimiter(max_requests=10, window_seconds=60)
    resp = _mock_response()
    limiter.check("user1", resp)
    assert "X-RateLimit-Limit" in resp.headers
    assert "X-RateLimit-Remaining" in resp.headers
    assert "X-RateLimit-Reset" in resp.headers
    assert resp.headers["X-RateLimit-Limit"] == "10"
    assert resp.headers["X-RateLimit-Remaining"] == "9"


def test_cleanup_removes_expired():
    limiter = RateLimiter(max_requests=10, window_seconds=1)
    resp = _mock_response()

    for i in range(5):
        limiter.check(f"user-{i}", resp)

    assert len(limiter._windows) == 5

    # Manually expire all windows
    future = time.time() + 100
    limiter._cleanup(future)
    assert len(limiter._windows) == 0


def test_cleanup_preserves_active():
    limiter = RateLimiter(max_requests=10, window_seconds=3600)
    resp = _mock_response()

    limiter.check("active-user", resp)
    assert len(limiter._windows) == 1

    # Cleanup with current time — window is still active
    limiter._cleanup(time.time())
    assert len(limiter._windows) == 1
