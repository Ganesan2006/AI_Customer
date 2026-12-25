from unittest.mock import MagicMock, patch

import pytest

from rag_service.config import settings
from rag_service.retrieval.embeddings import GeminiEmbeddingError, GeminiEmbeddings, get_dense_embedder


def test_gemini_embeddings_initialization(monkeypatch):
    monkeypatch.setattr(settings, "gemini_api_key", "AIza-mock-test-key")
    monkeypatch.setattr(settings, "gemini_embedding_model", "gemini-embedding-2-preview")

    embedder = get_dense_embedder()
    assert isinstance(embedder, GeminiEmbeddings)
    assert embedder.model == "gemini-embedding-2-preview"
    assert embedder.dimension == 1024


def test_gemini_embeddings_model_normalization(monkeypatch):
    monkeypatch.setattr(settings, "gemini_api_key", "AIza-mock-test-key")
    monkeypatch.setattr(settings, "gemini_embedding_model", "gemini-embedding-2")

    embedder = get_dense_embedder()
    assert embedder.model == "gemini-embedding-2-preview"

    monkeypatch.setattr(settings, "gemini_embedding_model", "models/gemini-embedding-2-preview")
    embedder2 = get_dense_embedder()
    assert embedder2.model == "gemini-embedding-2-preview"


def test_missing_gemini_key_raises(monkeypatch):
    monkeypatch.setattr(settings, "gemini_api_key", "your_placeholder_key")
    with pytest.raises(RuntimeError, match="GEMINI_API_KEY"):
        get_dense_embedder()


def test_default_embedding_dimension():
    assert settings.embedding_dimension == 1024


def test_gemini_embedder_uses_langchain_google_genai_params():
    fake_client = MagicMock()
    fake_client.embed_documents.return_value = [[0.25] * 1024]
    fake_client.embed_query.return_value = [0.5] * 1024

    with patch(
        "rag_service.retrieval.embeddings.GoogleGenerativeAIEmbeddings",
        return_value=fake_client,
    ) as ctor:
        embedder = GeminiEmbeddings(api_key="AIza-mock-key", model="gemini-embedding-2", dimension=1024)
        doc_vecs = embedder.embed_documents(["hello world"])
        query_vec = embedder.embed_query("how do I reset?")

    ctor.assert_called_once()
    assert ctor.call_args.kwargs["model"] == "gemini-embedding-2-preview"
    assert ctor.call_args.kwargs["output_dimensionality"] == 1024
    assert doc_vecs == [[0.25] * 1024]
    assert query_vec == [0.5] * 1024
    assert fake_client.embed_documents.call_args.kwargs["task_type"] == "RETRIEVAL_DOCUMENT"
    assert fake_client.embed_query.call_args.kwargs["task_type"] == "RETRIEVAL_QUERY"


def test_batch_decomposition_isolates_failing_chunk():
    embedder = GeminiEmbeddings(api_key="AIza-mock-key", dimension=1024)

    def mock_call_embed(texts):
        if len(texts) > 1 or any("flagged" in t for t in texts):
            raise GeminiEmbeddingError("input rejected (HTTP 422)", status_code=422)
        return [[0.5] * 1024]

    embedder._call_embed_documents = MagicMock(side_effect=mock_call_embed)

    with pytest.raises(GeminiEmbeddingError):
        embedder.embed_documents(["safe chunk", "flagged chunk"])
    assert embedder._call_embed_documents.call_count >= 3
