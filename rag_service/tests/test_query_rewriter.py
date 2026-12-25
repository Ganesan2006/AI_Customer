from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from rag_service.config import settings
from rag_service.retrieval.query_rewriter import QueryRewriter, RewrittenQuery


def test_query_rewriter_rewrites_query(monkeypatch):
    monkeypatch.setattr(settings, "llm_provider", "groq")
    monkeypatch.setattr(settings, "groq_api_key", "gsk_test_live_key")

    rewriter = QueryRewriter()
    rewriter._chain = MagicMock()
    rewriter._chain.invoke.return_value = "Pinecone dotproduct distance metric hybrid search"

    raw_query = "Can you please tell me how does Pinecone handle the dotproduct distance metric?"
    result = rewriter.rewrite(raw_query)

    assert isinstance(result, RewrittenQuery)
    assert result.original_query == raw_query
    assert "dotproduct" in result.rewritten_query


def test_query_rewriter_preserves_technical_terms(monkeypatch):
    monkeypatch.setattr(settings, "llm_provider", "groq")
    monkeypatch.setattr(settings, "groq_api_key", "gsk_test_live_key")

    rewriter = QueryRewriter()
    rewriter._chain = MagicMock()
    rewriter._chain.invoke.return_value = "PydanticOutputParser schema validation BM25Encoder"

    result = rewriter.rewrite("Why does PydanticOutputParser fail with BM25Encoder?")
    assert "PydanticOutputParser" in result.rewritten_query
    assert "BM25Encoder" in result.rewritten_query


def test_query_rewriter_empty_raises(monkeypatch):
    monkeypatch.setattr(settings, "llm_provider", "groq")
    monkeypatch.setattr(settings, "groq_api_key", "gsk_test_live_key")

    rewriter = QueryRewriter()
    with pytest.raises(ValueError, match="empty"):
        rewriter.rewrite("   ")
