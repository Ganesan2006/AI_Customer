from unittest.mock import MagicMock

import pytest

from rag_service.api.schemas import RetrieveRequest
from rag_service.parsers.document_parsers import DocumentIngestionPipeline
from rag_service.parsers.vlm_image_parser import VLMImageParser
from rag_service.retrieval.hybrid_retriever import HybridSearchResult
from rag_service.service import RAGService


def _build_offline_rag_service() -> RAGService:
    svc = object.__new__(RAGService)
    import threading

    svc._init_lock = threading.Lock()
    svc.ingestion = DocumentIngestionPipeline(vlm_parser=MagicMock(spec=VLMImageParser))
    svc.bm25_encoder = MagicMock()
    svc.indexer = MagicMock()
    svc.indexer.ensure_index.return_value = MagicMock()
    svc.indexer.index_documents.side_effect = lambda docs: len(docs)
    svc.retriever = MagicMock()
    svc.query_rewriter = MagicMock()
    svc.answer_generator = MagicMock()
    svc._last_init_error = None
    svc._last_health_check_ts = 0.0
    svc._last_health_ok = False
    return svc


@pytest.mark.anyio
async def test_rag_service_multi_document_ingestion_and_cleanup():
    service = _build_offline_rag_service()

    file1 = ("pinecone_guide.md", b"# Pinecone Hybrid\nPinecone combines dense and sparse vectors.")
    file2 = ("retrieval_notes.txt", b"BM25 is a term frequency based ranking function.")
    file3 = ("config.json", b'[{"name": "spec", "content": "Metric must be dotproduct for hybrid search."}]')

    upload_resp = await service.ingest_uploaded_files([file1, file2, file3])

    assert upload_resp.success is True
    assert upload_resp.documents_processed == 3
    assert upload_resp.total_chunks_indexed >= 3
    assert len(upload_resp.files) == 3
    assert service.indexer.delete_by_source.call_count == 3


@pytest.mark.anyio
async def test_rag_service_retrieval_with_query_rewriting():
    service = _build_offline_rag_service()
    service.query_rewriter.rewrite.return_value = MagicMock(
        rewritten_query="Pinecone dotproduct distance metric hybrid search"
    )
    service.retriever.hybrid_search.return_value = [
        HybridSearchResult(
            id="pinecone_doc.md_chunk_0",
            score=0.95,
            content="In Pinecone Serverless, hybrid search requires the dotproduct distance metric.",
            metadata={"source": "pinecone_doc.md"},
        )
    ]

    req = RetrieveRequest(
        query="Could you explain what distance metric Pinecone requires for hybrid search?",
        alpha=0.5,
        top_k=2,
        rewrite_query=True,
        summarize=False,
    )
    retrieve_resp = await service.retrieve_relevant_information(req)

    assert retrieve_resp.total_retrieved == 1
    assert retrieve_resp.rewritten_query == "Pinecone dotproduct distance metric hybrid search"
    assert retrieve_resp.chunks[0].source == "pinecone_doc.md"


@pytest.mark.anyio
async def test_rag_service_delete_and_health_stats():
    service = _build_offline_rag_service()
    del_resp = await service.delete_document("old_doc.pdf")
    assert del_resp == {"deleted": True, "source": "old_doc.pdf"}
    service.indexer.delete_by_source.assert_called_once_with("old_doc.pdf")

    health = await service.get_health()
    stats = await service.get_stats()
    assert health.status == "healthy"
    assert health.metric == "dotproduct"
    assert stats.dimension == 1024
