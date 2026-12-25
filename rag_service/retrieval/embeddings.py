"""
Google Gemini Embeddings for Pinecone Hybrid RAG via langchain-google-genai.

Integrates GoogleGenerativeAIEmbeddings (default: gemini-embedding-2-preview) with:
1. Asymmetric task types (RETRIEVAL_DOCUMENT vs RETRIEVAL_QUERY)
2. Matryoshka dimension scaling (output_dimensionality=1024)
3. Control-character sanitization
4. Bounded retries and batch decomposition on payload errors
"""

import logging
import re
from typing import Any, List, Optional

from langchain_core.embeddings import Embeddings
from langchain_google_genai import GoogleGenerativeAIEmbeddings

from ..config import settings
from ..resilience import retry_sync

logger = logging.getLogger(__name__)


class GeminiEmbeddingError(RuntimeError):
    """Error raised when Google Gemini rejects or fails an embedding request."""

    def __init__(self, message: str, status_code: Optional[int] = None):
        super().__init__(message)
        self.status_code = status_code


class GeminiEmbeddings(Embeddings):
    """Resilient LangChain Embeddings wrapper around GoogleGenerativeAIEmbeddings."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        dimension: Optional[int] = None,
        batch_size: int = 25,
        timeout: Optional[float] = None,
    ):
        self.api_key = (api_key if api_key is not None else settings.gemini_api_key).strip()
        raw_model = model or settings.gemini_embedding_model or "gemini-embedding-2-preview"
        self.model = self._normalize_model_name(raw_model)
        self.dimension = int(dimension or settings.embedding_dimension or 1024)
        self.batch_size = max(1, int(batch_size))
        self.timeout = float(
            timeout if timeout is not None else getattr(settings, "embedding_timeout", 15.0)
        )
        self._client: Optional[GoogleGenerativeAIEmbeddings] = None

        if not self.api_key:
            raise ValueError("GEMINI_API_KEY (or GOOGLE_API_KEY) must be provided for GeminiEmbeddings.")

    @staticmethod
    def _normalize_model_name(model_name: str) -> str:
        """Normalizes Gemini embedding model aliases (e.g. 'gemini-embedding-2' -> 'gemini-embedding-2-preview')."""
        cleaned = (model_name or "").strip()
        if cleaned.startswith("models/"):
            cleaned = cleaned[len("models/") :].strip()
        lower = cleaned.lower()
        if lower in {"gemini-embedding-2", "gemini-embedding-2.0"}:
            return "gemini-embedding-2-preview"
        return cleaned or "gemini-embedding-2-preview"

    @staticmethod
    def _sanitize_text(text: str) -> str:
        """Clean non-printable control characters while keeping URLs and content intact."""
        if not text:
            return " "
        cleaned = "".join(c for c in text if c.isprintable() or c in "\n\r\t")
        cleaned = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]", "", cleaned)
        if len(cleaned) > 8000:
            cleaned = cleaned[:8000]
        return cleaned.strip() or " "

    def _get_client(self) -> GoogleGenerativeAIEmbeddings:
        if self._client is None:
            self._client = GoogleGenerativeAIEmbeddings(
                model=self.model,
                google_api_key=self.api_key,
                output_dimensionality=self.dimension,
                request_options={"timeout": self.timeout},
            )
        return self._client

    def _reset_client(self, *_args) -> None:
        self._client = None

    def _call_embed_documents(self, texts: List[str]) -> List[List[float]]:
        client = self._get_client()
        return retry_sync(
            lambda: client.embed_documents(
                texts,
                batch_size=self.batch_size,
                task_type="RETRIEVAL_DOCUMENT",
                output_dimensionality=self.dimension,
            ),
            operation="Gemini embed_documents",
            max_attempts=min(max(1, settings.max_retries), 2),
            logger=logger,
            on_retry=self._reset_client,
        )

    def _embed_batch_resilient(self, batch: List[str]) -> List[List[float]]:
        """Embed a batch, decomposing recursively on 4xx payload errors."""
        try:
            return self._call_embed_documents(batch)
        except Exception as exc:
            status_code = getattr(exc, "status_code", None)
            if (status_code in (400, 413, 422) or "400" in str(exc) or "422" in str(exc)) and len(batch) > 1:
                mid = len(batch) // 2
                logger.warning(
                    "Gemini embedding batch of %d rejected (%s); splitting into %d + %d",
                    len(batch),
                    exc,
                    mid,
                    len(batch) - mid,
                )
                return self._embed_batch_resilient(batch[:mid]) + self._embed_batch_resilient(batch[mid:])
            if isinstance(exc, GeminiEmbeddingError):
                raise
            raise GeminiEmbeddingError(f"Gemini embedding failed ({self.model}): {exc}", status_code=status_code) from exc

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """Embed document passages in batches using gemini-embedding-2-preview."""
        if not texts:
            return []

        all_embeddings: List[List[float]] = []
        for i in range(0, len(texts), self.batch_size):
            batch = [self._sanitize_text(t) for t in texts[i : i + self.batch_size]]
            all_embeddings.extend(self._embed_batch_resilient(batch))
        return all_embeddings

    def embed_query(self, text: str) -> List[float]:
        """Embed a single search query with RETRIEVAL_QUERY task type."""
        sanitized = self._sanitize_text(text)
        client = self._get_client()
        return retry_sync(
            lambda: client.embed_query(
                sanitized,
                task_type="RETRIEVAL_QUERY",
                output_dimensionality=self.dimension,
            ),
            operation="Gemini embed_query",
            max_attempts=min(max(1, settings.max_retries), 2),
            logger=logger,
            on_retry=self._reset_client,
        )


def get_dense_embedder() -> GeminiEmbeddings:
    key = settings.gemini_api_key.strip()
    if not key or any(marker in key.lower() for marker in ("your_", "placeholder", "...", "<your")):
        raise RuntimeError("GEMINI_API_KEY (or GOOGLE_API_KEY) is required for live RAG embeddings")
    return GeminiEmbeddings(
        api_key=key,
        model=settings.gemini_embedding_model,
        dimension=settings.embedding_dimension,
    )
