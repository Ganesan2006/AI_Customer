"""
Asynchronous Service layer for the RAG Microservice.

Handles multi-document ingestion, text extraction, chunking,
dense + BM25 embedding, Pinecone indexing, query rewriting,
and hybrid search retrieval without blocking the FastAPI event loop.
"""

import asyncio
import logging
import tempfile
import threading
import time
import os
from pathlib import Path
from typing import List, Tuple, Dict, Any, Optional

from langchain_core.documents import Document

from .config import settings
from .parsers.document_parsers import DocumentIngestionPipeline
from .retrieval.bm25_sparse import BM25SparseEncoder
from .retrieval.hybrid_retriever import PineconeHybridRetriever, HybridSearchResult
from .retrieval.query_rewriter import QueryRewriter, RewrittenQuery
from .indexing.indexer import PineconeHybridIndexer
from .generation.rag_chain import RAGChain
from .api.schemas import (
    UploadResponse,
    UploadFileMetadata,
    RetrieveRequest,
    RetrieveResponse,
    RetrievedChunk,
    HealthResponse,
    StatsResponse,
)

logger = logging.getLogger("rag_service.service")


class RAGService:
    """Core RAG service orchestrating multi-document knowledge base ingestion

    and Pinecone hybrid search retrieval for FastAPI, with automatic self-healing.
    """

    def __init__(self):
        self._init_lock = threading.Lock()
        self.ingestion: Optional[DocumentIngestionPipeline] = None
        self.bm25_encoder: Optional[BM25SparseEncoder] = None
        self.indexer: Optional[PineconeHybridIndexer] = None
        self.retriever: Optional[PineconeHybridRetriever] = None
        self.query_rewriter: Optional[QueryRewriter] = None
        self.answer_generator: Optional[RAGChain] = None
        self._last_init_error: Optional[str] = None
        self._last_health_check_ts: float = 0.0
        self._last_health_ok: bool = False
        try:
            self._initialize_components()
        except Exception as exc:
            self._last_init_error = str(exc)
            logger.exception("RAGService startup initialization degraded; will auto-recover: %s", exc)

    def _initialize_components(self) -> None:
        """Initialize or re-initialize missing RAG components."""
        with self._init_lock:
            if self.ingestion is None:
                self.ingestion = DocumentIngestionPipeline()
            if self.bm25_encoder is None:
                self.bm25_encoder = BM25SparseEncoder()
            if self.indexer is None:
                self.indexer = PineconeHybridIndexer(bm25_encoder=self.bm25_encoder)
            else:
                self.indexer.ensure_index()
            if self.retriever is None:
                self.retriever = PineconeHybridRetriever(
                    pinecone_index=self.indexer.ensure_index(),
                    bm25_encoder=self.bm25_encoder,
                    alpha=settings.hybrid_alpha,
                    top_k=settings.top_k,
                    index_provider=self.indexer.ensure_index,
                )
            if self.query_rewriter is None:
                self.query_rewriter = QueryRewriter()
            if self.answer_generator is None:
                self.answer_generator = RAGChain(retriever=self.retriever, structured=False)
            self._last_init_error = None

    def _ensure_ready(self) -> None:
        if (
            self.ingestion is None
            or self.bm25_encoder is None
            or self.indexer is None
            or self.retriever is None
            or self.answer_generator is None
        ):
            self._initialize_components()

    # -------------------------------------------------------------------------
    # Concurrency-safe Multi-Document Ingestion
    # -------------------------------------------------------------------------

    async def ingest_uploaded_files(self, file_data: List[Tuple[str, bytes]]) -> UploadResponse:
        """Processes multiple uploaded files asynchronously without blocking the event loop.

        file_data is a list of (filename, file_bytes) tuples.
        """
        # Run CPU/IO heavy document extraction & embedding in a worker thread
        return await asyncio.to_thread(self._sync_ingest_files, file_data)

    def _sync_ingest_files(self, file_data: List[Tuple[str, bytes]]) -> UploadResponse:
        """Synchronous implementation executed within asyncio threadpool."""
        self._ensure_ready()
        assert self.ingestion is not None and self.indexer is not None
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            files_meta: List[UploadFileMetadata] = []
            all_chunks: List[Document] = []

            for filename, content_bytes in file_data:
                # Save bytes to temporary file for parser loaders
                safe_name = Path(filename).name
                dest_path = tmp_path / safe_name
                dest_path.write_bytes(content_bytes)

                # Parse and chunk using LangChain parsers
                file_chunks = self.ingestion.process_file(dest_path)
                all_chunks.extend(file_chunks)

                total_chars = sum(len(c.page_content) for c in file_chunks)
                files_meta.append(
                    UploadFileMetadata(
                        filename=safe_name,
                        file_type=dest_path.suffix.lstrip("."),
                        chunks_count=len(file_chunks),
                        total_characters=total_chars,
                    )
                )

            if not all_chunks:
                return UploadResponse(
                    success=False,
                    message="No readable text chunks could be extracted from uploaded files.",
                    documents_processed=0,
                    total_chunks_indexed=0,
                    files=files_meta,
                )

            # Clear stale vectors for re-uploaded filenames so shorter replacements don't leave orphans
            for meta in files_meta:
                try:
                    self.indexer.delete_by_source(meta.filename)
                except Exception as exc:
                    logger.warning("Pre-upsert vector cleanup skipped for '%s': %s", meta.filename, exc)

            # Fit BM25 and upsert to Pinecone
            total_upserted = self.indexer.index_documents(all_chunks)

            return UploadResponse(
                success=True,
                message=f"Successfully indexed {total_upserted} chunks from {len(file_data)} files into Pinecone knowledge base.",
                documents_processed=len(file_data),
                total_chunks_indexed=total_upserted,
                files=files_meta,
            )

    # -------------------------------------------------------------------------
    # Concurrency-safe Query Rewriting & Hybrid Retrieval
    # -------------------------------------------------------------------------

    async def retrieve_relevant_information(self, request: RetrieveRequest) -> RetrieveResponse:
        """Rewrites the query for optimal retrieval and executes Pinecone hybrid search

        without blocking the event loop.
        """
        return await asyncio.to_thread(self._sync_retrieve, request)

    def _sync_retrieve(self, request: RetrieveRequest) -> RetrieveResponse:
        """Synchronous retrieval logic executed within asyncio threadpool."""
        self._ensure_ready()
        assert self.retriever is not None and self.answer_generator is not None
        original_query = request.query
        alpha = request.alpha if request.alpha is not None else settings.hybrid_alpha
        top_k = request.top_k if request.top_k is not None else settings.top_k

        # 1. Rewrite the query to improve Pinecone relevance if enabled,
        # falling back to the raw query if rewriting encounters a transient LLM error.
        if request.rewrite_query and self.query_rewriter is not None:
            try:
                rewritten_obj: RewrittenQuery = self.query_rewriter.rewrite(original_query)
                search_query = rewritten_obj.rewritten_query or original_query
            except Exception as exc:
                logger.warning("Query rewrite failed; using original query: %s", exc)
                search_query = original_query
        else:
            search_query = original_query

        # 2. Execute Hybrid Search in Pinecone
        results: List[HybridSearchResult] = self.retriever.hybrid_search(
            query=search_query,
            alpha=alpha,
            top_k=top_k,
            filter_dict=request.filter,
        )

        # 3. Synthesize an answer from these exact retrieved chunks. This keeps
        # the answer aligned with the request's query rewrite and metadata filter.
        summary = (
            self.answer_generator.summarize_retrieved(original_query, results)
            if request.summarize
            else ""
        )

        # 4. Format the retrieved chunks into the API response.
        retrieved_chunks = [
            RetrievedChunk(
                id=r.id,
                score=r.score,
                content=r.content,
                source=str(r.metadata.get("source", "unknown")),
                metadata=r.metadata,
            )
            for r in results
        ]

        return RetrieveResponse(
            original_query=original_query,
            rewritten_query=search_query,
            alpha_used=alpha,
            top_k=top_k,
            total_retrieved=len(retrieved_chunks),
            summary=summary,
            chunks=retrieved_chunks,
        )

    # -------------------------------------------------------------------------
    # Health & Stats
    # -------------------------------------------------------------------------

    def _probe_pinecone_sync(self) -> bool:
        """Verify Pinecone index reachability and auto-recover if needed."""
        now = time.monotonic()
        if self._last_health_ok and (now - self._last_health_check_ts) < 10.0:
            return True

        try:
            self._ensure_ready()
            assert self.indexer is not None
            index = self.indexer.ensure_index()
            index.describe_index_stats()
            self._last_health_ok = True
            self._last_health_check_ts = now
            self._last_init_error = None
            return True
        except Exception as exc:
            self._last_health_ok = False
            self._last_health_check_ts = now
            self._last_init_error = str(exc)
            logger.warning("RAG Pinecone health probe failed; resetting index handle: %s", exc)
            if self.indexer is not None:
                self.indexer.index = None
            return False

    async def get_health(self) -> HealthResponse:
        """Checks live connection status to Pinecone (auto-recovering on reconnect)."""
        connected = await asyncio.to_thread(self._probe_pinecone_sync)
        return HealthResponse(
            status="healthy" if connected else "degraded",
            pinecone_connected=connected,
            index_name=settings.pinecone_index_name,
            metric="dotproduct",
        )

    async def get_stats(self) -> StatsResponse:
        """Returns knowledge base stats."""
        return StatsResponse(
            index_name=settings.pinecone_index_name,
            dimension=settings.embedding_dimension,
            metric="dotproduct",
        )

    async def delete_document(self, source: str) -> Dict[str, Any]:
        """Remove all indexed chunks for a document source from Pinecone."""
        return await asyncio.to_thread(self._sync_delete_document, source)

    def _sync_delete_document(self, source: str) -> Dict[str, Any]:
        self._ensure_ready()
        assert self.indexer is not None
        self.indexer.delete_by_source(source)
        return {"deleted": True, "source": source}
