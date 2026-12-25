import asyncio
import logging
import random
import time
from typing import Any, Dict, List, Optional, Tuple
import httpx

try:
    from backend.app.config import get_settings
except ImportError:
    from app.config import get_settings

logger = logging.getLogger("backend.app.services.rag_client")

_RETRYABLE_STATUS_CODES = {429, 500, 502, 503, 504}


class _CircuitBreaker:
    """Lightweight async-safe circuit breaker with automatic half-open recovery."""

    def __init__(self, failure_threshold: int = 3, recovery_timeout: float = 15.0):
        self.failure_threshold = failure_threshold
        self.recovery_timeout = recovery_timeout
        self.failure_count = 0
        self.opened_at: Optional[float] = None
        self.last_error: Optional[str] = None

    @property
    def state(self) -> str:
        if self.opened_at is None:
            return "closed"
        if (time.monotonic() - self.opened_at) >= self.recovery_timeout:
            return "half_open"
        return "open"

    def allow_request(self) -> bool:
        return self.state != "open"

    def record_success(self) -> None:
        was_open = self.opened_at is not None or self.failure_count > 0
        self.failure_count = 0
        self.opened_at = None
        self.last_error = None
        if was_open:
            logger.info("RAG service circuit breaker closed — connection recovered")

    def record_failure(self, error: BaseException) -> None:
        self.failure_count += 1
        self.last_error = str(error)
        if self.failure_count >= self.failure_threshold:
            if self.opened_at is None:
                logger.warning(
                    "RAG service circuit breaker opened after %d failures (%s); will probe recovery in %.0fs",
                    self.failure_count,
                    error,
                    self.recovery_timeout,
                )
            self.opened_at = time.monotonic()


_shared_client_singleton: Optional["RAGServiceClient"] = None


def get_rag_client() -> "RAGServiceClient":
    """Return a shared RAGServiceClient preserving pooled connections and circuit state."""
    global _shared_client_singleton
    if _shared_client_singleton is None:
        _shared_client_singleton = RAGServiceClient()
    return _shared_client_singleton


class RAGServiceClient:
    """
    Resilient HTTP Client managing communication between the FastAPI Backend and the
    standalone Pinecone Hybrid RAG Microservice (default port 8001).

    Features connection pooling, exponential-backoff retries, circuit breaking with
    automatic half-open recovery, and optional fallback URL failover.
    """

    def __init__(
        self,
        base_url: Optional[str] = None,
        internal_secret: Optional[str] = None,
        timeout: Optional[float] = None,
        fallback_url: Optional[str] = None,
        max_retries: Optional[int] = None,
    ):
        settings = get_settings()
        self.base_url = (base_url or settings.rag_service_url).rstrip("/")
        raw_fallback = fallback_url if fallback_url is not None else (
            settings.rag_fallback_url if base_url is None else None
        )
        self.fallback_url = raw_fallback.rstrip("/") if raw_fallback else None
        if self.fallback_url == self.base_url:
            self.fallback_url = None
        self.internal_secret = internal_secret or settings.rag_internal_secret
        self.timeout = float(timeout if timeout is not None else settings.rag_request_timeout)
        self.max_retries = max(1, int(max_retries if max_retries is not None else settings.rag_max_retries))
        self._client: Optional[httpx.AsyncClient] = None
        self._circuit = _CircuitBreaker(failure_threshold=3, recovery_timeout=15.0)

    def _get_client(self, timeout: Optional[float] = None) -> httpx.AsyncClient:
        if self._client is None or self._client.is_closed:
            self._client = httpx.AsyncClient(
                timeout=timeout or self.timeout,
                limits=httpx.Limits(max_connections=30, max_keepalive_connections=10),
            )
        return self._client

    async def _reset_client(self) -> None:
        if self._client is not None and not self._client.is_closed:
            try:
                await self._client.aclose()
            except Exception:
                pass
        self._client = None

    async def aclose(self) -> None:
        await self._reset_client()

    @property
    def circuit_state(self) -> Dict[str, Any]:
        return {
            "state": self._circuit.state,
            "failure_count": self._circuit.failure_count,
            "last_error": self._circuit.last_error,
            "base_url": self.base_url,
            "fallback_url": self.fallback_url,
        }

    def _headers(self, session_id: str) -> Dict[str, str]:
        return {
            "X-Session-ID": session_id,
            "X-Internal-Secret": self.internal_secret,
        }

    def _candidate_base_urls(self) -> List[str]:
        urls = [self.base_url]
        if self.fallback_url:
            urls.append(self.fallback_url)
        return urls

    @staticmethod
    def _is_retryable_exception(exc: BaseException) -> bool:
        if isinstance(exc, (httpx.ConnectError, httpx.TimeoutException, httpx.RemoteProtocolError, httpx.NetworkError)):
            return True
        if isinstance(exc, httpx.HTTPStatusError):
            return exc.response.status_code in _RETRYABLE_STATUS_CODES
        return False

    @staticmethod
    def _retry_after_seconds(exc: BaseException) -> Optional[float]:
        if isinstance(exc, httpx.HTTPStatusError):
            raw = exc.response.headers.get("retry-after")
            if raw:
                try:
                    return max(0.1, min(float(raw), 15.0))
                except (TypeError, ValueError):
                    pass
        return None

    async def _request_with_resilience(
        self,
        method: str,
        path: str,
        *,
        timeout: Optional[float] = None,
        allow_when_open: bool = False,
        **kwargs,
    ) -> httpx.Response:
        if not allow_when_open and not self._circuit.allow_request() and not self.fallback_url:
            raise RuntimeError(
                f"RAG service circuit is open ({self._circuit.last_error or 'unavailable'}); "
                "automatic recovery probe pending"
            )

        urls = self._candidate_base_urls()
        if not allow_when_open and not self._circuit.allow_request() and self.fallback_url:
            urls = [self.fallback_url]

        last_error: Optional[Exception] = None
        req_timeout = timeout or self.timeout

        for url_idx, base in enumerate(urls):
            full_url = f"{base}{path}"
            is_primary = (base == self.base_url)

            for attempt in range(1, self.max_retries + 1):
                try:
                    client = self._get_client(req_timeout)
                    if method.upper() == "POST":
                        res = await client.post(full_url, timeout=req_timeout, **kwargs)
                    elif method.upper() == "GET":
                        res = await client.get(full_url, timeout=req_timeout, **kwargs)
                    else:
                        res = await client.request(method, full_url, timeout=req_timeout, **kwargs)
                    if res.status_code >= 400:
                        res.raise_for_status()
                    if is_primary:
                        self._circuit.record_success()
                    return res
                except Exception as exc:
                    last_error = exc
                    retryable = self._is_retryable_exception(exc)
                    if not retryable or attempt >= self.max_retries:
                        if is_primary and retryable:
                            self._circuit.record_failure(exc)
                        break

                    if isinstance(exc, (httpx.ConnectError, httpx.RemoteProtocolError, httpx.NetworkError)):
                        await self._reset_client()

                    delay = self._retry_after_seconds(exc) or (
                        min(6.0, 0.5 * (2 ** (attempt - 1)) + random.uniform(0.05, 0.25))
                    )
                    err_desc = f"{type(exc).__name__}: {exc}" if str(exc) else type(exc).__name__
                    logger.warning(
                        "RAG request %s %s failed (attempt %d/%d): %s — retrying in %.2fs",
                        method,
                        full_url,
                        attempt,
                        self.max_retries,
                        err_desc,
                        delay,
                    )
                    await asyncio.sleep(delay)

            if url_idx < len(urls) - 1:
                logger.warning("Primary RAG URL %s failed; failing over to %s", base, urls[url_idx + 1])

        assert last_error is not None
        raise last_error

    async def retrieve_relevant_information(
        self,
        query: str,
        session_id: str,
        top_k: int = 5,
        alpha: float = 0.5,
    ) -> List[Dict[str, Any]]:
        """
        Calls RAG microservice: POST /api/v1/documents/retrieve
        Transmits backend-generated session_id for verification.
        """
        response = await self.retrieve_recommendation_context(
            query=query,
            session_id=session_id,
            top_k=top_k,
            alpha=alpha,
            rewrite_query=True,
        )
        return response.get("chunks", [])

    async def retrieve_recommendation_context(
        self,
        query: str,
        session_id: str,
        top_k: int = 5,
        alpha: float = 0.5,
        rewrite_query: bool = False,
        summarize: bool = False,
    ) -> Dict[str, Any]:
        """Returns the rewritten query, grounded summary, and exact retrieved chunks."""
        headers = self._headers(session_id)
        payload = {
            "query": query,
            "session_id": session_id,
            "top_k": top_k,
            "alpha": alpha,
            "rewrite_query": rewrite_query,
            "summarize": summarize,
        }

        try:
            res = await self._request_with_resilience(
                "POST",
                "/api/v1/documents/retrieve",
                json=payload,
                headers=headers,
                timeout=self.timeout,
            )
            data = res.json()
            logger.info(
                "Retrieved %s chunks from RAG service for session '%s'",
                len(data.get("chunks", [])),
                session_id,
            )
            return data
        except Exception as e:
            err_desc = f"{type(e).__name__}: {e}" if str(e) else type(e).__name__
            logger.warning("RAG service retrieval failed for session '%s': %s", session_id, err_desc)
            raise RuntimeError(f"RAG service is unavailable for session '{session_id}' ({err_desc})") from e

    async def ingest_uploaded_files(
        self,
        files: List[Tuple[str, bytes]],
        session_id: str = "SYSTEM",
    ) -> Dict[str, Any]:
        """
        Calls RAG microservice: POST /api/v1/documents/upload
        """
        headers = {
            "X-Session-ID": session_id,
            "X-Internal-Secret": self.internal_secret,
        }
        multipart_files = [
            ("files", (filename, content, "application/octet-stream"))
            for filename, content in files
        ]

        try:
            res = await self._request_with_resilience(
                "POST",
                "/api/v1/documents/upload",
                files=multipart_files,
                headers=headers,
                timeout=max(self.timeout, 90.0),
            )
            return res.json()
        except Exception as e:
            raise RuntimeError(f"RAG document ingestion failed: {e}") from e

    async def diagnose_image(
        self,
        file_bytes: bytes,
        filename: str,
        session_id: str,
        notes: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Calls RAG microservice: POST /api/v1/multimodal/diagnose
        """
        headers = self._headers(session_id)
        files = {"file": (filename, file_bytes, "image/png")}
        data = {"notes": notes or ""}

        try:
            res = await self._request_with_resilience(
                "POST",
                "/api/v1/multimodal/diagnose",
                files=files,
                data=data,
                headers=headers,
                timeout=max(self.timeout, 45.0),
            )
            return res.json()
        except Exception as e:
            logger.exception("RAG microservice image analysis failed")
            raise RuntimeError("Image analysis service is unavailable") from e

    async def get_health(self) -> Dict[str, Any]:
        """
        Calls RAG microservice: GET /api/v1/health
        """
        try:
            res = await self._request_with_resilience(
                "GET",
                "/api/v1/health",
                timeout=10.0,
                allow_when_open=True,
            )
            return res.json()
        except Exception as exc:
            raise RuntimeError(f"RAG service is unavailable at {self.base_url}") from exc

    async def delete_document_vectors(
        self,
        filename: str,
        session_id: str = "SYSTEM",
    ) -> Dict[str, Any]:
        """Calls RAG microservice: DELETE /api/v1/documents/{filename}"""
        from urllib.parse import quote

        headers = self._headers(session_id)
        try:
            res = await self._request_with_resilience(
                "DELETE",
                f"/api/v1/documents/{quote(filename, safe='')}",
                headers=headers,
                timeout=self.timeout,
            )
            return res.json()
        except Exception as exc:
            raise RuntimeError(f"RAG document deletion failed for '{filename}': {exc}") from exc
