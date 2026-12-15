"""
NVIDIA Inference Embeddings for Pinecone Hybrid RAG.

Directly integrates with NVIDIA NIM AI Foundation Endpoints (e.g. nvidia/nemotron-3.5-embed-1b)
handling:
1. Asymmetric input types (passage vs query)
2. Matryoshka dimension scaling (e.g. 1024)
3. Text sanitization (URI scheme guardrail neutralization, control character removal)
4. Clear errors when the live embedding model rejects a request
"""

import logging
import re
import requests
from typing import List, Optional
from langchain_core.embeddings import Embeddings

from ..config import settings
from ..resilience import retry_sync

logger = logging.getLogger(__name__)


class NVIDIAInferenceError(RuntimeError):
    """Error raised when NVIDIA NIM rejects or fails an embedding request."""

    def __init__(self, message: str, status_code: Optional[int] = None, response=None):
        super().__init__(message)
        self.status_code = status_code
        self.response = response


class NVIDIAInferenceEmbeddings(Embeddings):
    """Resilient LangChain Embeddings implementation for NVIDIA NIM Inference API."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        base_url: Optional[str] = None,
        dimension: Optional[int] = None,
        batch_size: int = 25,
        timeout: int = 60,
    ):
        self.api_key = api_key or settings.nvidia_api_key
        raw_model = model or settings.nvidia_embedding_model or "nvidia/nemotron-3.5-embed-1b"
        self.model = self._normalize_model_name(raw_model)
        self.base_url = (base_url or settings.nvidia_base_url or "https://integrate.api.nvidia.com/v1").rstrip("/")
        self.dimension = dimension or settings.embedding_dimension or 1024
        self.batch_size = batch_size
        self.timeout = timeout
        self._session = requests.Session()

        if not self.api_key:
            raise ValueError("NVIDIA_API_KEY must be provided for NVIDIAInferenceEmbeddings.")

    def _reset_session(self, *_args) -> None:
        try:
            self._session.close()
        except Exception:
            pass
        self._session = requests.Session()

    @staticmethod
    def _normalize_model_name(model_name: str) -> str:
        """Normalizes model names (e.g. 'Nemotron-3.5-Embed-1B' -> 'nvidia/nemotron-3.5-embed-1b')."""
        cleaned = model_name.strip()
        cleaned_lower = cleaned.lower()
        if not cleaned_lower.startswith("nvidia/") and not "/" in cleaned_lower:
            return f"nvidia/{cleaned_lower}"
        return cleaned_lower

    @staticmethod
    def _sanitize_text(text: str) -> str:
        """Cleans control characters, raw byte artifacts, and neutralizes URI scheme

        patterns (e.g. 'data:', 'Metadata:', 'Javascript:') that trigger false-positive
        XSS/URI guardrails in NVIDIA NIM.
        """
        if not text:
            return " "
        # Remove non-printable control characters except standard whitespace
        cleaned = "".join(c for c in text if c.isprintable() or c in "\n\r\t")
        cleaned = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]", "", cleaned)

        # Prevent false-positive XSS URI scheme triggers in NVIDIA NIM (e.g. 'Metadata:' -> 'Metadata :')
        cleaned = re.sub(r"(\b[a-zA-Z0-9_]+):", r"\1 :", cleaned)

        # Limit single chunk length to 4000 characters to prevent token limit/guardrail errors
        if len(cleaned) > 4000:
            cleaned = cleaned[:4000]
        return cleaned.strip() or " "

    def _call_api_raw(self, texts: List[str], input_type: str) -> List[List[float]]:
        """Makes direct HTTP POST request to NVIDIA NIM /v1/embeddings endpoint with retries."""
        url = f"{self.base_url}/embeddings"
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "Accept": "application/json",
        }
        payload = {
            "model": self.model,
            "input": texts,
            "input_type": input_type,
            "dimensions": self.dimension,
        }

        def _do_request() -> List[List[float]]:
            try:
                response = self._session.post(url, headers=headers, json=payload, timeout=self.timeout)
            except requests.RequestException as e:
                raise RuntimeError(f"Network error communicating with NVIDIA NIM ({url}): {e}") from e

            if response.status_code != 200:
                error_detail = response.text
                try:
                    err_json = response.json()
                    error_detail = err_json.get("message") or err_json.get("error", {}).get("message") or response.text
                except Exception:
                    pass
                raise NVIDIAInferenceError(
                    f"NVIDIA API error (HTTP {response.status_code}) using model '{self.model}': {error_detail}",
                    status_code=response.status_code,
                    response=response,
                )

            data = response.json()
            embeddings_data = data.get("data", [])
            embeddings_data.sort(key=lambda x: x.get("index", 0))
            return [item["embedding"] for item in embeddings_data]

        return retry_sync(
            _do_request,
            operation=f"NVIDIA embeddings ({input_type})",
            max_attempts=settings.max_retries,
            logger=logger,
            on_retry=self._reset_session,
        )

    def _embed_single(self, text: str, input_type: str) -> List[float]:
        return self._call_api_raw([self._sanitize_text(text)], input_type=input_type)[0]

    def _embed_batch_resilient(self, batch: List[str]) -> List[List[float]]:
        """Embed a batch, decomposing on 400/422 payload or safety errors."""
        try:
            return self._call_api_raw(batch, input_type="passage")
        except NVIDIAInferenceError as exc:
            if exc.status_code in (400, 413, 422) and len(batch) > 1:
                mid = len(batch) // 2
                logger.warning(
                    "NVIDIA embedding batch of %d rejected (HTTP %s); splitting into %d + %d",
                    len(batch),
                    exc.status_code,
                    mid,
                    len(batch) - mid,
                )
                return self._embed_batch_resilient(batch[:mid]) + self._embed_batch_resilient(batch[mid:])
            raise

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """Embeds document passages in batches with automatic batch decomposition."""
        if not texts:
            return []

        all_embeddings: List[List[float]] = []

        for i in range(0, len(texts), self.batch_size):
            batch = [self._sanitize_text(t) for t in texts[i : i + self.batch_size]]
            all_embeddings.extend(self._embed_batch_resilient(batch))

        return all_embeddings

    def embed_query(self, text: str) -> List[float]:
        """Embeds a single search query with the configured live model."""
        return self._embed_single(text, input_type="query")


def get_dense_embedder() -> NVIDIAInferenceEmbeddings:
    key = settings.nvidia_api_key.strip()
    if not key or any(marker in key.lower() for marker in ("your_", "placeholder", "...", "<your")):
        raise RuntimeError("NVIDIA_API_KEY is required for live RAG embeddings")
    return NVIDIAInferenceEmbeddings(
        api_key=key,
        model=settings.nvidia_embedding_model,
        base_url=settings.nvidia_base_url,
        dimension=settings.embedding_dimension,
    )
