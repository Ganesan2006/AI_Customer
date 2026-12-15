"""Translate live agent-provider failures into clear HTTP responses."""

from typing import Any

from fastapi import HTTPException


def agent_failure_http_exception(
    message: str,
    error: Exception,
    *,
    session_id: str | None = None,
    session_status: str | None = None,
) -> HTTPException:
    """Map provider throttling to HTTP 429 and other live-agent errors to 503."""
    rate_limited = is_rate_limited(error)
    detail: dict[str, Any] = {
        "message": message,
        "retryable": True,
    }
    if rate_limited:
        detail["error_code"] = "llm_rate_limited"
    if session_id:
        detail["session_id"] = session_id
    if session_status:
        detail["session_status"] = session_status

    headers = {}
    retry_after = _retry_after(error) if rate_limited else None
    if retry_after:
        headers["Retry-After"] = retry_after

    return HTTPException(
        status_code=429 if rate_limited else 503,
        detail=detail,
        headers=headers or None,
    )


def is_rate_limited(error: BaseException) -> bool:
    if _has_status(error, 429):
        return True
    seen: set[int] = set()
    current: BaseException | None = error
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        msg = str(current).lower()
        if "rate limit" in msg or "too many requests" in msg or "error code: 429" in msg:
            return True
        current = current.__cause__ or current.__context__
    return False


def _has_status(error: BaseException, status_code: int) -> bool:
    seen: set[int] = set()
    current: BaseException | None = error
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        if getattr(current, "status_code", None) == status_code:
            return True
        current = current.__cause__ or current.__context__
    return False


def _retry_after(error: BaseException) -> str | None:
    seen: set[int] = set()
    current: BaseException | None = error
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        response = getattr(current, "response", None)
        headers = getattr(response, "headers", None)
        value = headers.get("retry-after") if headers else None
        if value:
            return str(value)
        current = current.__cause__ or current.__context__
    return None
