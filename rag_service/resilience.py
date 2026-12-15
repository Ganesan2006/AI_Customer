"""Shared retry and transient-error helpers for the RAG microservice."""

from __future__ import annotations

import logging
import random
import time
from typing import Callable, Optional, TypeVar

T = TypeVar("T")

RETRYABLE_HTTP_STATUSES = {429, 500, 502, 503, 504}


def extract_status_code(error: BaseException) -> Optional[int]:
    """Walk an exception chain looking for an HTTP status_code attribute."""
    seen: set[int] = set()
    current: Optional[BaseException] = error
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        for attr in ("status_code", "status"):
            val = getattr(current, attr, None)
            if isinstance(val, int):
                return val
        resp = getattr(current, "response", None)
        if resp is not None:
            code = getattr(resp, "status_code", None)
            if isinstance(code, int):
                return code
        current = current.__cause__ or current.__context__
    return None


def extract_retry_after(error: BaseException) -> Optional[float]:
    """Extract numeric Retry-After seconds from an exception chain if present."""
    seen: set[int] = set()
    current: Optional[BaseException] = error
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        resp = getattr(current, "response", None)
        headers = getattr(resp, "headers", None)
        if headers:
            raw = headers.get("retry-after") or headers.get("Retry-After")
            if raw is not None:
                try:
                    return max(0.1, min(float(raw), 30.0))
                except (TypeError, ValueError):
                    pass
        current = current.__cause__ or current.__context__
    return None


def is_transient_error(error: BaseException) -> bool:
    """Return True when an exception looks transient and safe to retry."""
    status = extract_status_code(error)
    if status is not None:
        return status in RETRYABLE_HTTP_STATUSES

    name = type(error).__name__.lower()
    if any(
        token in name
        for token in (
            "timeout",
            "connection",
            "ratelimit",
            "apiconnection",
            "internalserver",
            "serviceunavailable",
            "remoteprotocol",
            "network",
        )
    ):
        return True

    msg = str(error).lower()
    return any(
        phrase in msg
        for phrase in (
            "rate limit",
            "too many requests",
            "timed out",
            "timeout",
            "connection reset",
            "connection aborted",
            "connection refused",
            "temporarily unavailable",
            "bad gateway",
            "service unavailable",
            "gateway timeout",
            "http 429",
            "http 500",
            "http 502",
            "http 503",
            "http 504",
        )
    )


def retry_sync(
    fn: Callable[[], T],
    *,
    operation: str,
    max_attempts: int = 3,
    base_delay: float = 0.6,
    max_delay: float = 8.0,
    logger: Optional[logging.Logger] = None,
    on_retry: Optional[Callable[[int, Exception], None]] = None,
) -> T:
    """Execute a synchronous callable with exponential backoff + jitter on transient errors."""
    last_error: Optional[Exception] = None
    attempts = max(1, max_attempts)
    for attempt in range(1, attempts + 1):
        try:
            return fn()
        except Exception as exc:
            last_error = exc
            if attempt >= attempts or not is_transient_error(exc):
                raise
            retry_after = extract_retry_after(exc)
            delay = (
                retry_after
                if retry_after is not None
                else min(max_delay, base_delay * (2 ** (attempt - 1)) + random.uniform(0.05, 0.35))
            )
            if logger:
                logger.warning(
                    "%s transient error (attempt %d/%d): %s — retrying in %.2fs",
                    operation,
                    attempt,
                    attempts,
                    exc,
                    delay,
                )
            if on_retry is not None:
                try:
                    on_retry(attempt, exc)
                except Exception:
                    pass
            time.sleep(delay)
    assert last_error is not None
    raise last_error
