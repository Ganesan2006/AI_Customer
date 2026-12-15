import logging
import random
import sys
import threading
import time
from pathlib import Path
from typing import Any, Optional

from backend.app.config import get_settings

logger = logging.getLogger("backend.app.supabase_client")

_client_lock = threading.Lock()
_cached_raw_client: Optional[Any] = None


def reset_supabase_client() -> None:
    """Clear the cached Supabase client so the next call builds a fresh connection."""
    global _cached_raw_client
    with _client_lock:
        _cached_raw_client = None


def _create_raw_supabase_client() -> Any:
    settings = get_settings()
    supabase_url = (settings.supabase_url or "").strip().strip('"').strip("'")
    raw_key = settings.supabase_service_role_key or settings.supabase_key or ""
    active_key = raw_key.strip().strip('"').strip("'")

    placeholders = ("your_", "your-", "your-project", "placeholder", "...", "<your")
    if (
        not supabase_url
        or not active_key
        or any(marker in supabase_url.lower() or marker in active_key.lower() for marker in placeholders)
    ):
        raise RuntimeError("SUPABASE_URL and SUPABASE_SERVICE_ROLE_KEY (or SUPABASE_KEY) are required")

    try:
        # Filter out local project root so local 'supabase/' folder doesn't shadow PyPI package
        repo_root = str(Path(__file__).resolve().parents[3])
        orig_sys_path = list(sys.path)
        sys.path = [p for p in sys.path if p not in (repo_root, "", ".")]
        try:
            from supabase import Client, create_client
        finally:
            sys.path = orig_sys_path

        client: Client = create_client(supabase_url, active_key)
        return client
    except ImportError as e:
        raise RuntimeError("The Supabase Python package is required") from e
    except Exception as e:
        raise RuntimeError(f"Could not initialize Supabase: {e}") from e


def _get_raw_client() -> Any:
    global _cached_raw_client
    with _client_lock:
        if _cached_raw_client is None:
            _cached_raw_client = _create_raw_supabase_client()
        return _cached_raw_client


def _is_transient_db_error(exc: BaseException) -> bool:
    name = type(exc).__name__.lower()
    if any(tok in name for tok in ("timeout", "connect", "protocol", "network", "transport", "readerror")):
        return True
    msg = str(exc).lower()
    return any(
        phrase in msg
        for phrase in (
            "remoteprotocolerror",
            "connection reset",
            "server disconnected",
            "stream closed",
            "timed out",
            "temporarily unavailable",
            "bad gateway",
            "502",
            "503",
            "504",
        )
    )


class _ResilientQueryBuilder:
    """Proxies PostgREST query chains and retries transient transport failures."""

    def __init__(self, table_name: str, initial_query: Any):
        self._table_name = table_name
        self._ops: list[tuple[str, tuple[Any, ...], dict[str, Any]]] = []
        self._query = initial_query

    def __getattr__(self, name: str) -> Any:
        attr = getattr(self._query, name)
        if name == "execute":
            return self._execute_with_retry
        if callable(attr):
            def _chained(*args: Any, **kwargs: Any) -> "_ResilientQueryBuilder":
                self._ops.append((name, args, kwargs))
                self._query = getattr(self._query, name)(*args, **kwargs)
                return self
            return _chained
        return attr

    def _rebuild_query(self) -> Any:
        reset_supabase_client()
        client = _get_raw_client()
        query = client.table(self._table_name)
        for op_name, args, kwargs in self._ops:
            query = getattr(query, op_name)(*args, **kwargs)
        self._query = query
        return query

    def _execute_with_retry(self) -> Any:
        last_error: Optional[Exception] = None
        for attempt in range(1, 4):
            try:
                return self._query.execute()
            except Exception as exc:
                last_error = exc
                if attempt >= 3 or not _is_transient_db_error(exc):
                    raise
                delay = 0.25 * (2 ** (attempt - 1)) + random.uniform(0.02, 0.1)
                logger.warning(
                    "Supabase query on '%s' transient error (attempt %d/3): %s — retrying in %.2fs",
                    self._table_name,
                    attempt,
                    exc,
                    delay,
                )
                time.sleep(delay)
                self._rebuild_query()
        assert last_error is not None
        raise last_error


class ResilientSupabaseClient:
    """Thread-safe Supabase wrapper with connection pooling and auto-recovery."""

    def table(self, table_name: str) -> _ResilientQueryBuilder:
        raw = _get_raw_client()
        return _ResilientQueryBuilder(table_name, raw.table(table_name))

    @property
    def storage(self) -> Any:
        return _get_raw_client().storage

    def __getattr__(self, name: str) -> Any:
        return getattr(_get_raw_client(), name)


_resilient_wrapper = ResilientSupabaseClient()


def get_supabase_client() -> Any:
    """Return the resilient live Supabase client wrapper (validating config eagerly)."""
    _get_raw_client()
    return _resilient_wrapper
