"""
Pinecone Hybrid Indexer.

Handles:
1. Pinecone index creation and connection with `dotproduct` metric (mandatory for hybrid search).
2. Fitting BM25 sparse encoder on the document corpus and persisting parameters.
3. Batching dense and sparse embeddings.
4. Upserting hybrid records with metadata into Pinecone.
"""

import logging
import re
import hashlib
from typing import List, Optional, Any, Dict
from pinecone import Pinecone, ServerlessSpec
from langchain_core.documents import Document

from ..config import settings
from ..resilience import retry_sync
from ..retrieval.bm25_sparse import BM25SparseEncoder
from ..retrieval.embeddings import get_dense_embedder

logger = logging.getLogger(__name__)


def _ascii_vector_id(raw_id: str) -> str:
    """Ensure Pinecone vector IDs remain strictly ASCII and within length limits."""
    safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", raw_id).strip("_")
    if not safe or safe != raw_id:
        digest = hashlib.sha1(raw_id.encode("utf-8", errors="ignore")).hexdigest()[:8]
        safe = f"{safe[:100]}_{digest}" if safe else f"doc_{digest}"
    return safe[:180]


class PineconeHybridIndexer:
    """Manages document chunking, sparse/dense vector generation,

    and batch upserts to Pinecone.
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        index_name: Optional[str] = None,
        bm25_encoder: Optional[BM25SparseEncoder] = None,
        dense_embedder: Any = None,
    ):
        self.api_key = api_key or settings.pinecone_api_key
        self.index_name = index_name or settings.pinecone_index_name
        if not self.api_key or any(marker in self.api_key.lower() for marker in ("your_", "placeholder", "...", "<your")):
            raise RuntimeError("PINECONE_API_KEY is required for live retrieval")

        self.bm25_encoder = bm25_encoder or BM25SparseEncoder()
        self.dense_embedder = dense_embedder or get_dense_embedder()

        self.pinecone_client: Optional[Pinecone] = None
        self.index: Any = None

        self._init_pinecone()

    def _init_pinecone(self, *_args) -> None:
        """Initializes Pinecone client and creates index if it does not exist."""
        def _connect() -> None:
            self.pinecone_client = Pinecone(api_key=self.api_key)
            existing_indexes = [idx["name"] for idx in self.pinecone_client.list_indexes()]
            if self.index_name not in existing_indexes:
                logger.info(f"Creating Pinecone index '{self.index_name}' with metric='dotproduct'...")
                self.pinecone_client.create_index(
                    name=self.index_name,
                    dimension=settings.embedding_dimension,
                    metric="dotproduct",
                    spec=ServerlessSpec(
                        cloud=settings.pinecone_cloud,
                        region=settings.pinecone_region,
                    ),
                )
            self.index = self.pinecone_client.Index(self.index_name)

        retry_sync(
            _connect,
            operation="Pinecone index initialization",
            max_attempts=settings.max_retries,
            logger=logger,
        )

    def ensure_index(self) -> Any:
        if self.index is None:
            self._init_pinecone()
        return self.index

    def _get_dense_embeddings(self, texts: List[str]) -> List[List[float]]:
        """Computes dense embeddings for a batch of text chunks."""
        return self.dense_embedder.embed_documents(texts)

    def index_documents(
        self,
        documents: List[Document],
        batch_size: int = 100,
    ) -> int:
        """Indexes LangChain documents into Pinecone with both dense and sparse representations."""
        if not documents:
            return 0

        self.ensure_index()

        # Process in batches using the fixed BM25 parameter set.
        total_upserted = 0
        total_docs = len(documents)

        for i in range(0, total_docs, batch_size):
            batch_docs = documents[i : i + batch_size]
            batch_texts = [d.page_content for d in batch_docs]

            # Generate dense embeddings
            dense_vectors = self._get_dense_embeddings(batch_texts)

            # Generate records with dense and sparse vectors + metadata
            records = []
            for j, doc in enumerate(batch_docs):
                raw_chunk_id = str(doc.metadata.get("chunk_id") or f"doc_{i + j}")
                chunk_id = _ascii_vector_id(raw_chunk_id)
                sparse_vec = self.bm25_encoder.encode_documents(doc.page_content)

                metadata: Dict[str, Any] = {
                    "text": doc.page_content,
                    **{k: v for k, v in doc.metadata.items() if isinstance(v, (str, int, float, bool))},
                }

                record: Dict[str, Any] = {
                    "id": chunk_id,
                    "values": dense_vectors[j],
                    "metadata": metadata,
                }
                if sparse_vec.get("indices"):
                    record["sparse_values"] = sparse_vec
                records.append(record)

            retry_sync(
                lambda recs=records: self.ensure_index().upsert(vectors=recs),
                operation="Pinecone upsert",
                max_attempts=settings.max_retries,
                logger=logger,
                on_retry=self._init_pinecone,
            )

            total_upserted += len(records)
            logger.info(
                "Upserted batch %d/%d (%d/%d records)",
                i // batch_size + 1,
                (total_docs + batch_size - 1) // batch_size,
                total_upserted,
                total_docs,
            )

        return total_upserted

    def delete_by_source(self, source: str) -> None:
        """Delete all vectors matching a document source filename in Pinecone."""
        if not source or not source.strip():
            return
        self.ensure_index()
        try:
            retry_sync(
                lambda: self.ensure_index().delete(filter={"source": {"$eq": source.strip()}}),
                operation=f"Pinecone delete source '{source}'",
                max_attempts=settings.max_retries,
                logger=logger,
                on_retry=self._init_pinecone,
            )
            logger.info("Deleted vectors for source '%s' from Pinecone", source)
        except Exception as exc:
            # Serverless indexes return 404/Namespace not found when empty; ignore cleanly
            if "not found" in str(exc).lower() or "404" in str(exc):
                return
            raise
