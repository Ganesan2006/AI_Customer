from unittest.mock import AsyncMock, MagicMock

import pytest
from httpx import ASGITransport, AsyncClient

from backend.app.main import app as backend_app
from backend.app.routers.messages import get_message_service
from backend.app.routers.sessions import get_session_service
from backend.tests.test_end_to_end_pipeline import _wire_harness
from rag_service.api.app import app as rag_app
from rag_service.api.routes import get_rag_service
from rag_service.api.schemas import RetrieveResponse, RetrievedChunk


@pytest.mark.anyio
async def test_clean_url_redirect_live_console():
    """Verify that accessing /live-console.html redirects to /live-console."""
    async with AsyncClient(transport=ASGITransport(app=backend_app), base_url="http://test") as client:
        res = await client.get("/live-console.html", follow_redirects=False)
        assert res.status_code == 307
        assert res.headers["location"] == "/live-console"

        clean_res = await client.get("/live-console")
        assert clean_res.status_code == 200
        assert "Live Support Console" in clean_res.text


@pytest.mark.anyio
async def test_session_lifecycle():
    """Verify backend session creation, message handling, and current TurnOutput structure."""
    session_service, message_service = _wire_harness()
    backend_app.dependency_overrides[get_session_service] = lambda: session_service
    backend_app.dependency_overrides[get_message_service] = lambda: message_service

    try:
        async with AsyncClient(transport=ASGITransport(app=backend_app), base_url="http://test") as backend_client:
            session_payload = {
                "interaction_mode": "simulator",
                "product_name": "AeroSound Pro ANC Headphones",
                "customer_scenario": "Customer complaint regarding crackling audio",
                "persona": "Frustrated",
            }
            res = await backend_client.post("/api/sessions", json=session_payload)
            assert res.status_code == 201
            session_data = res.json()
            session_id = session_data["session_id"]
            assert session_id.startswith("SES-")
            assert session_data["initial_turn"] is not None

            msg_payload = {
                "sender": "employee",
                "message_text": "Hello, thank you for contacting support. How can I help you today?",
            }
            msg_res = await backend_client.post(f"/api/sessions/{session_id}/messages", json=msg_payload)
            assert msg_res.status_code == 201
            msg_data = msg_res.json()
            assert "turn_output" in msg_data
            assert msg_data["turn_output"]["turn_analysis"]["intent"]
            assert msg_data["turn_output"]["coaching_suggestion"]["suggested_reply"]
            assert msg_data["turn_output"]["escalation_risk"]["risk_level"] in {"low", "medium", "high", "critical"}
    finally:
        backend_app.dependency_overrides.clear()


@pytest.mark.anyio
async def test_rag_service_with_internal_authentication():
    """Verify RAG retrieval enforces internal auth and accepts valid SYSTEM requests."""
    fake_rag = MagicMock()
    fake_rag.retrieve_relevant_information = AsyncMock(
        return_value=RetrieveResponse(
            session_id="SYSTEM",
            original_query="warranty",
            rewritten_query="warranty",
            alpha_used=0.5,
            top_k=2,
            total_retrieved=1,
            summary="",
            chunks=[
                RetrievedChunk(
                    id="doc_chunk_0",
                    score=0.91,
                    content="1-year hardware warranty",
                    source="warranty.pdf",
                )
            ],
        )
    )
    rag_app.dependency_overrides[get_rag_service] = lambda: fake_rag

    try:
        async with AsyncClient(transport=ASGITransport(app=rag_app), base_url="http://test") as rag_client:
            res_no_sess = await rag_client.post(
                "/api/v1/documents/retrieve",
                json={"query": "warranty", "top_k": 2},
            )
            assert res_no_sess.status_code == 401

            res_system = await rag_client.post(
                "/api/v1/documents/retrieve",
                headers={"X-Session-ID": "SYSTEM", "X-Internal-Secret": "rag-backend-secret-key-2026"},
                json={"query": "warranty", "session_id": "SYSTEM", "top_k": 2},
            )
            assert res_system.status_code == 200
            assert res_system.json()["session_id"] == "SYSTEM"
            assert res_system.json()["total_retrieved"] == 1
    finally:
        rag_app.dependency_overrides.clear()
