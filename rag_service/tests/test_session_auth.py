from unittest.mock import AsyncMock, MagicMock

from fastapi.testclient import TestClient

from rag_service.api.app import app
from rag_service.api.routes import get_rag_service
from rag_service.api.schemas import RetrieveResponse, RetrievedChunk
from rag_service.config import settings

client = TestClient(app)


def _mock_rag():
    mock_svc = MagicMock()

    async def _retrieve(request):
        return RetrieveResponse(
            session_id=request.session_id,
            original_query=request.query,
            rewritten_query=request.query,
            alpha_used=request.alpha or 0.5,
            top_k=request.top_k or 2,
            total_retrieved=1,
            summary="",
            chunks=[
                RetrievedChunk(
                    id="doc_chunk_0",
                    score=0.9,
                    content="Sample KB snippet",
                    source="manual.pdf",
                )
            ],
        )

    mock_svc.retrieve_relevant_information = AsyncMock(side_effect=_retrieve)
    return mock_svc


def test_missing_session_id_header_rejected():
    """Requesting RAG retrieval without X-Session-ID returns HTTP 401."""
    res = client.post(
        "/api/v1/documents/retrieve",
        json={"query": "test warranty", "top_k": 2},
    )
    assert res.status_code == 401
    assert "Missing 'X-Session-ID' header" in res.json().get("detail", "")


def test_malformed_session_id_rejected():
    """Session IDs not conforming to backend SES- pattern are rejected with 422."""
    res = client.post(
        "/api/v1/documents/retrieve",
        headers={
            "X-Session-ID": "INVALID-FORMAT-123",
            "X-Internal-Secret": settings.rag_internal_secret,
        },
        json={"query": "test warranty", "top_k": 2},
    )
    assert res.status_code == 422
    assert "Malformed session ID" in res.json().get("detail", "")


def test_system_session_without_secret_rejected():
    """SYSTEM session without secret returns HTTP 403."""
    res = client.post(
        "/api/v1/documents/retrieve",
        headers={"X-Session-ID": "SYSTEM"},
        json={"query": "test warranty", "top_k": 2},
    )
    assert res.status_code == 403


def test_system_session_with_valid_secret_accepted():
    """SYSTEM session with valid X-Internal-Secret returns HTTP 200."""
    app.dependency_overrides[get_rag_service] = _mock_rag
    try:
        res = client.post(
            "/api/v1/documents/retrieve",
            headers={
                "X-Session-ID": "SYSTEM",
                "X-Internal-Secret": settings.rag_internal_secret,
            },
            json={"query": "warranty policy", "top_k": 2},
        )
        assert res.status_code == 200
        assert res.json().get("session_id") == "SYSTEM"
    finally:
        app.dependency_overrides.clear()


def test_valid_session_id_accepted_without_backend_callback():
    """A formatted session ID and internal secret are accepted without a backend call."""
    app.dependency_overrides[get_rag_service] = _mock_rag
    try:
        res = client.post(
            "/api/v1/documents/retrieve",
            headers={
                "X-Session-ID": "SES-2026-TEST01",
                "X-Internal-Secret": settings.rag_internal_secret,
            },
            json={"query": "headphone audio crack", "top_k": 2},
        )
        assert res.status_code == 200
        assert res.json().get("session_id") == "SES-2026-TEST01"
    finally:
        app.dependency_overrides.clear()
