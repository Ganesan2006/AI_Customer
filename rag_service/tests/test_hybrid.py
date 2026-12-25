"""
Tests for BM25 Sparse Encoder, Hybrid Vector Scaling, and Retrieval.
"""

import pytest
from rag_service.retrieval.hybrid_retriever import (
    scale_hybrid_vectors,
)


def test_scale_hybrid_vectors():
    dense = [1.0, 2.0, 3.0]
    sparse = {"indices": [10, 20], "values": [0.5, 0.8]}

    # Pure dense: alpha = 1.0
    s_dense, s_sparse = scale_hybrid_vectors(dense, sparse, alpha=1.0)
    assert s_dense == [1.0, 2.0, 3.0]
    assert s_sparse["values"] == [0.0, 0.0]

    # Pure sparse: alpha = 0.0
    s_dense, s_sparse = scale_hybrid_vectors(dense, sparse, alpha=0.0)
    assert s_dense == [0.0, 0.0, 0.0]
    assert s_sparse["values"] == [0.5, 0.8]

    # Balanced hybrid: alpha = 0.5
    s_dense, s_sparse = scale_hybrid_vectors(dense, sparse, alpha=0.5)
    assert s_dense == [0.5, 1.0, 1.5]
    assert s_sparse["values"] == [0.25, 0.4]

    # Invalid alpha raises ValueError
    with pytest.raises(ValueError):
        scale_hybrid_vectors(dense, sparse, alpha=1.5)


def test_hybrid_retriever_falls_back_to_bm25_when_dense_unavailable():
    from unittest.mock import MagicMock
    from rag_service.retrieval.hybrid_retriever import PineconeHybridRetriever

    fake_bm25 = MagicMock()
    fake_bm25.encode_queries.return_value = {"indices": [101, 202], "values": [0.6, 0.4]}
    fake_dense = MagicMock()
    fake_dense.embed_query.side_effect = RuntimeError("Gemini embedding API unavailable / timeout")
    fake_index = MagicMock()
    fake_index.query.return_value = {
        "matches": [
            {
                "id": "doc_chunk_0",
                "score": 0.42,
                "metadata": {"source": "warranty.pdf", "text": "1-year hardware warranty"},
            }
        ]
    }

    retriever = PineconeHybridRetriever(
        pinecone_index=fake_index,
        bm25_encoder=fake_bm25,
        dense_embedder=fake_dense,
        alpha=0.5,
        top_k=3,
    )
    results = retriever.hybrid_search("warranty policy")
    assert len(results) == 1
    assert results[0].id == "doc_chunk_0"
    query_call = fake_index.query.call_args.kwargs
    assert query_call["sparse_vector"] == {"indices": [101, 202], "values": [0.6, 0.4]}
    assert len(query_call["vector"]) == 1024


