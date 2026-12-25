"""
Pinecone Hybrid Search Retriever.

Combines Dense (Google Gemini via langchain-google-genai) and Sparse (BM25) vector retrieval with alpha blending.
Implements LangChain's BaseRetriever interface for seamless LCEL integration.
"""

import logging
import threading
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional

from langchain_core.retrievers import BaseRetriever
from langchain_core.documents import Document
from langchain_core.callbacks import CallbackManagerForRetrieverRun
from pydantic import Field, ConfigDict

from ..config import settings
from ..resilience import retry_sync
from .bm25_sparse import BM25SparseEncoder
from .embeddings import get_dense_embedder

logger = logging.getLogger(__name__)


@dataclass
class HybridSearchResult:
    """Represents a single retrieved document chunk from hybrid search."""
    id: str
    score: float
    content: str
    metadata: Dict[str, Any]

    def to_document(self) -> Document:
        meta = dict(self.metadata)
        meta["id"] = self.id
        meta["hybrid_score"] = self.score
        return Document(page_content=self.content, metadata=meta)


def scale_hybrid_vectors(
    dense_vector: List[float],
    sparse_vector: Dict[str, Any],
    alpha: float,
) -> tuple[List[float], Dict[str, Any]]:
    """Applies convex combination scaling (alpha) to dense and sparse vectors:

    scaled_dense = alpha * dense
    scaled_sparse = (1 - alpha) * sparse

    - alpha = 1.0 -> Pure dense (semantic search)
    - alpha = 0.0 -> Pure sparse (BM25 keyword search)
    - alpha = 0.5 -> Equal weighting
    """
    if not (0.0 <= alpha <= 1.0):
        raise ValueError(f"Alpha must be between 0.0 and 1.0, got {alpha}")

    scaled_dense = [v * alpha for v in dense_vector]
    scaled_sparse = {
        "indices": list(sparse_vector.get("indices", [])),
        "values": [v * (1.0 - alpha) for v in sparse_vector.get("values", [])],
    }
    return scaled_dense, scaled_sparse


class PineconeHybridRetriever(BaseRetriever):
    """LangChain retriever backed by the configured live Pinecone index."""

    index_name: str = Field(default_factory=lambda: settings.pinecone_index_name)
    alpha: float = Field(default_factory=lambda: settings.hybrid_alpha)
    top_k: int = Field(default_factory=lambda: settings.top_k)

    # Internal components
    _pinecone_index: Any = None
    _bm25_encoder: Optional[BM25SparseEncoder] = None
    _dense_embedder: Any = None
    _index_provider: Optional[Callable[[], Any]] = None
    _embedding_cache: Any = None
    _embedding_cache_lock: Any = None

    model_config = ConfigDict(arbitrary_types_allowed=True)

    def __init__(
        self,
        pinecone_index: Any = None,
        bm25_encoder: Optional[BM25SparseEncoder] = None,
        dense_embedder: Any = None,
        alpha: Optional[float] = None,
        top_k: Optional[int] = None,
        index_provider: Optional[Callable[[], Any]] = None,
        **kwargs,
    ):
        super().__init__(
            alpha=alpha if alpha is not None else settings.hybrid_alpha,
            top_k=top_k if top_k is not None else settings.top_k,
            **kwargs,
        )
        self._bm25_encoder = bm25_encoder or BM25SparseEncoder()
        self._index_provider = index_provider

        # Initialize the configured live dense embedding model.
        if dense_embedder is not None:
            self._dense_embedder = dense_embedder
        else:
            self._dense_embedder = get_dense_embedder()
        if pinecone_index is None and index_provider is None:
            raise RuntimeError("A live Pinecone index is required for retrieval")
        self._pinecone_index = pinecone_index
        self._embedding_cache = OrderedDict()
        self._embedding_cache_lock = threading.Lock()

    def _reconnect_index(self, *_args) -> None:
        if self._index_provider is not None:
            self._pinecone_index = self._index_provider()

    def _get_dense_embedding(self, text: str) -> List[float]:
        cache_key = (text or "").strip().lower()
        cache_limit = max(0, int(getattr(settings, "embedding_cache_size", 256)))
        if cache_limit > 0 and cache_key:
            with self._embedding_cache_lock:
                cached = self._embedding_cache.get(cache_key)
                if cached is not None:
                    self._embedding_cache.move_to_end(cache_key)
                    return list(cached)

        vec = self._dense_embedder.embed_query(text)
        if cache_limit > 0 and cache_key:
            with self._embedding_cache_lock:
                self._embedding_cache[cache_key] = list(vec)
                while len(self._embedding_cache) > cache_limit:
                    self._embedding_cache.popitem(last=False)
        return vec

    def hybrid_search(
        self,
        query: str,
        alpha: Optional[float] = None,
        top_k: Optional[int] = None,
        filter_dict: Optional[Dict[str, Any]] = None,
    ) -> List[HybridSearchResult]:
        """Executes Pinecone hybrid query with alpha scaling and empty-sparse protection."""
        chosen_alpha = self.alpha if alpha is None else alpha
        chosen_top_k = self.top_k if top_k is None else top_k

        # 1. Encode sparse BM25 locally first (fast, offline-capable), then attempt dense embedding.
        sparse_vec = self._bm25_encoder.encode_queries(query)
        has_sparse = bool(sparse_vec.get("indices"))

        dense_vec: Optional[List[float]] = None
        dense_error: Optional[Exception] = None
        if chosen_alpha > 0.0:
            try:
                dense_vec = self._get_dense_embedding(query)
            except Exception as exc:
                dense_error = exc
                if not has_sparse:
                    raise
                logger.warning(
                    "Dense embedding unavailable (%s); falling back to BM25 sparse-only Pinecone search for query '%s'",
                    exc,
                    query[:80],
                )
        else:
            dense_vec = [1e-9] * settings.embedding_dimension

        # Pinecone rejects sparse_vector when indices is empty (e.g. stopword-only or
        # non-Latin queries). Fall back safely to dense-only or empty result for alpha=0.
        if dense_error is not None:
            # Sparse-only fallback when Gemini dense embedding is unavailable/timed out
            query_kwargs: Dict[str, Any] = {
                "vector": [1e-9] * settings.embedding_dimension,
                "sparse_vector": {
                    "indices": list(sparse_vec.get("indices", [])),
                    "values": list(sparse_vec.get("values", [])),
                },
                "top_k": chosen_top_k,
                "include_metadata": True,
            }
        elif not has_sparse:
            if chosen_alpha <= 0.0:
                logger.info("Query '%s' produced no BM25 tokens at alpha=0.0; returning empty results", query)
                return []
            logger.info("Query '%s' produced no BM25 tokens; using dense-only Pinecone query", query)
            query_kwargs = {
                "vector": dense_vec,
                "top_k": chosen_top_k,
                "include_metadata": True,
            }
        else:
            assert dense_vec is not None
            scaled_dense, scaled_sparse = scale_hybrid_vectors(dense_vec, sparse_vec, chosen_alpha)
            query_kwargs = {
                "vector": scaled_dense,
                "sparse_vector": scaled_sparse,
                "top_k": chosen_top_k,
                "include_metadata": True,
            }

        if filter_dict:
            query_kwargs["filter"] = filter_dict

        if self._pinecone_index is None:
            self._reconnect_index()

        raw_response = retry_sync(
            lambda: self._pinecone_index.query(**query_kwargs),
            operation="Pinecone hybrid query",
            max_attempts=settings.max_retries,
            logger=logger,
            on_retry=self._reconnect_index,
        )

        # 4. Format results
        results = []
        for match in raw_response.get("matches", []):
            meta = match.get("metadata", {})
            content = meta.get("text") or meta.get("content") or ""
            results.append(
                HybridSearchResult(
                    id=match["id"],
                    score=float(match.get("score", 0.0)),
                    content=content,
                    metadata=meta,
                )
            )
        return results

    def _get_relevant_documents(
        self,
        query: str,
        *,
        run_manager: Optional[CallbackManagerForRetrieverRun] = None,
    ) -> List[Document]:
        """LangChain BaseRetriever interface implementation."""
        results = self.hybrid_search(query)
        return [r.to_document() for r in results]
