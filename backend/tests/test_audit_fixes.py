import io
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi import HTTPException, UploadFile
from httpx import ASGITransport, AsyncClient

from backend.app.llm.agents import KnowledgeRecommendationAgent
from backend.app.llm.shared_memory import SharedMemoryManager
from backend.app.main import app as backend_app
from backend.app.routers.coaching_reports import get_report_service
from backend.app.routers.messages import get_message_service
from backend.app.routers.sessions import get_session_service
from backend.app.schemas.message import MessageCreate
from backend.app.services.knowledge_service import KnowledgeService
from backend.app.services.message_service import MessageService
from backend.app.services.report_service import ReportService
from backend.app.services.session_service import SessionService
from backend.tests.test_end_to_end_pipeline import (
    _InMemoryMessageRepo,
    _InMemorySessionRepo,
    _InMemoryTurnOutputRepo,
    _wire_harness,
)


def test_end_session_preserves_messages_and_outputs():
    session_repo = _InMemorySessionRepo()
    message_repo = _InMemoryMessageRepo()
    created = session_repo.create_session({
        "interaction_mode": "manual",
        "product_name": "PulseWatch S4",
        "customer_scenario": "Screen blank",
        "persona": "Standard",
    })
    sid = created["session_id"]
    message_repo.create_message(sid, "customer", "Screen is blank.")
    message_repo.create_message(sid, "employee", "Let's restart the watch.")

    svc = SessionService(
        session_repo=session_repo,
        message_repo=message_repo,
        llm_service=MagicMock(),
        turn_service=MagicMock(),
    )
    ended = svc.end_session(sid)
    assert ended.status == "completed"
    # Transcript must still be intact for history, replay review, and report generation
    assert len(message_repo.get_messages_for_session(sid)) == 2


def test_export_report_html_escapes_user_content():
    report_repo = MagicMock()
    report_repo.get_by_session_id.return_value = {
        "report_id": "REP-1",
        "session_id": "SES-XSS",
        "conversation_summary": "<script>alert(1)</script>",
        "customer_sentiment": "Angry",
        "evaluation_score": 80,
        "employee_evaluation": "Good <b>work</b>",
        "strengths": ["<img src=x onerror=alert(1)>"],
        "areas_for_improvement": [],
        "recommendations": [],
        "recommended_replies": [],
    }
    session_repo = MagicMock()
    session_repo.get_session.return_value = {"session_id": "SES-XSS", "product_name": "<b>Widget</b>"}
    svc = ReportService(
        report_repo=report_repo,
        session_repo=session_repo,
        message_repo=MagicMock(),
        llm_service=MagicMock(),
    )
    html_out = svc.export_report_html("SES-XSS")
    assert "<script>" not in html_out
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in html_out


@pytest.mark.anyio
async def test_analytics_trends_uses_real_reports_and_turn_emotions():
    session_repo = _InMemorySessionRepo()
    s1 = session_repo.create_session({
        "interaction_mode": "manual",
        "product_name": "PulseWatch",
        "customer_scenario": "Issue 1",
        "persona": "Patient",
    })
    session_svc = SessionService(
        session_repo=session_repo,
        message_repo=MagicMock(),
        llm_service=MagicMock(),
        turn_service=MagicMock(),
    )
    report_repo = MagicMock()
    report_repo.list_reports.return_value = [
        {"evaluation_score": 72, "created_at": "2026-12-24T12:00:00Z"},
        {"evaluation_score": 94, "created_at": "2026-12-25T12:00:00Z"},
    ]
    report_svc = ReportService(report_repo=report_repo, session_repo=session_repo, message_repo=MagicMock(), llm_service=MagicMock())

    fake_turn_repo = MagicMock()
    fake_turn_repo.list_for_session.return_value = [
        {"turn_analysis": {"emotion": "angry"}}
    ]

    backend_app.dependency_overrides[get_session_service] = lambda: session_svc
    backend_app.dependency_overrides[get_report_service] = lambda: report_svc
    try:
        with patch("backend.app.routers.analytics.TurnOutputRepository", return_value=fake_turn_repo):
            async with AsyncClient(transport=ASGITransport(app=backend_app), base_url="http://test") as client:
                res = await client.get("/api/analytics/trends")
                assert res.status_code == 200
                body = res.json()
                assert body["total_sessions"] == 1
                assert body["average_coaching_score"] == 83.0
                assert body["sentiment_distribution"]["Angry"] == 1
                assert len(body["daily_satisfaction_trends"]) == 2
                assert body["daily_satisfaction_trends"][0]["score"] == 72.0
                assert body["daily_satisfaction_trends"][1]["score"] == 94.0
    finally:
        backend_app.dependency_overrides.clear()


@pytest.mark.anyio
async def test_knowledge_delete_syncs_rag_and_rejects_legacy_doc():
    repo = MagicMock()
    repo.get_document.return_value = {
        "document_id": "DOC-99",
        "filename": "warranty.pdf",
        "storage_path": "DOC-99/warranty.pdf",
    }
    storage = MagicMock()
    rag = MagicMock()
    rag.delete_document_vectors = AsyncMock(return_value={"deleted": True})

    ks = KnowledgeService(knowledge_repo=repo, storage=storage, rag_client=rag)
    res = await ks.delete_document("DOC-99")
    assert res.deleted is True
    rag.delete_document_vectors.assert_awaited_once_with("warranty.pdf", session_id="SYSTEM")
    storage.delete_file.assert_called_once_with("DOC-99/warranty.pdf")
    repo.delete_document.assert_called_once_with("DOC-99")

    legacy_file = UploadFile(filename="old.doc", file=io.BytesIO(b"legacy"))
    with pytest.raises(HTTPException) as exc:
        await ks.upload_document(legacy_file)
    assert exc.value.status_code == 400


@pytest.mark.anyio
async def test_knowledge_agent_outage_marks_fallback_status():
    llm = MagicMock()
    llm.rewrite_knowledge_query.return_value = "warranty"
    rag = MagicMock()
    rag.retrieve_recommendation_context = AsyncMock(side_effect=RuntimeError("RAG offline"))
    agent = KnowledgeRecommendationAgent(llm_service=llm, rag_client=rag)

    with pytest.raises(RuntimeError, match="RAG offline"):
        await agent.recommend({"session_id": "SES-1"}, "Need warranty help")


@pytest.mark.anyio
async def test_send_message_rollback_does_not_leave_orphan_reply_evaluation():
    session_repo = _InMemorySessionRepo()
    message_repo = _InMemoryMessageRepo()
    turn_output_repo = _InMemoryTurnOutputRepo()

    sess = session_repo.create_session({
        "interaction_mode": "simulator",
        "product_name": "AeroSound",
        "customer_scenario": "Buzzing",
        "persona": "Frustrated",
    })
    sid = sess["session_id"]
    cust_msg = message_repo.create_message(sid, "customer", "It is buzzing!")
    turn_output_repo.save_turn_output({
        "message_id": cust_msg["message_id"],
        "session_id": sid,
        "turn_number": 1,
        "turn_analysis": {
            "intent": "technical_problem",
            "emotion": "frustrated",
            "frustration_level": 6,
            "satisfaction_trend": "stable",
            "confidence": 0.9,
            "reasoning": "Test",
        },
        "knowledge_recommendation": {
            "query_used": "buzzing",
            "recommendations": [],
            "no_relevant_result": True,
            "summary": "",
        },
        "reply_evaluation": None,
    })

    _, msg_service = _wire_harness()
    msg_service.session_repo = session_repo
    msg_service.message_repo = message_repo
    msg_service.turn_service.session_repo = session_repo
    msg_service.turn_service.message_repo = message_repo
    msg_service.turn_service.turn_output_repo = turn_output_repo
    msg_service.turn_service.process_customer_turn = AsyncMock(side_effect=RuntimeError("Stage 1 crashed"))

    with pytest.raises(HTTPException):
        await msg_service.send_message(
            sid,
            MessageCreate(sender="employee", message_text="Please try resetting."),
        )

    rows = turn_output_repo.list_for_session(sid)
    assert rows[0]["reply_evaluation"] is None
    assert len(message_repo.get_messages_for_session(sid)) == 1


def test_shared_memory_as_prompt_summary_decodes_json():
    raw_json = (
        '{"summary": "Customer reported buzzing earcup.", '
        '"unresolved_issues": ["Buzzing ANC"], '
        '"customer_commitments": ["Will send replacement"], '
        '"escalation_history": []}'
    )
    formatted = SharedMemoryManager.as_prompt_summary(raw_json)
    assert "Summary: Customer reported buzzing earcup." in formatted
    assert "Unresolved issues: Buzzing ANC" in formatted
    assert "{" not in formatted


@pytest.mark.anyio
async def test_session_and_message_crd_endpoints():
    session_svc, message_svc = _wire_harness()
    backend_app.dependency_overrides[get_session_service] = lambda: session_svc
    backend_app.dependency_overrides[get_message_service] = lambda: message_svc

    try:
        async with AsyncClient(transport=ASGITransport(app=backend_app), base_url="http://test") as client:
            # 1. Create session
            create_res = await client.post(
                "/api/sessions",
                json={
                    "interaction_mode": "manual",
                    "product_name": "AeroSound Pro",
                    "customer_scenario": "Left earcup silent",
                    "persona": "Standard",
                },
            )
            assert create_res.status_code == 201
            sid = create_res.json()["session_id"]

            # 2. Read session & messages
            assert (await client.get(f"/api/sessions/{sid}")).status_code == 200
            msgs_res = await client.get(f"/api/sessions/{sid}/messages")
            assert msgs_res.status_code == 200
            assert len(msgs_res.json()) == 1
            first_msg_id = msgs_res.json()[0]["message_id"]

            # 3. Create another message & Read single message by ID
            post_res = await client.post(
                f"/api/sessions/{sid}/messages",
                json={"sender": "employee", "message_text": "Let's check your firmware version."},
            )
            assert post_res.status_code == 201
            second_msg_id = post_res.json()["saved_message"]["message_id"]

            single_res = await client.get(f"/api/sessions/{sid}/messages/{second_msg_id}")
            assert single_res.status_code == 200
            assert single_res.json()["message_text"] == "Let's check your firmware version."

            # 4. Delete single message
            del_msg_res = await client.delete(f"/api/sessions/{sid}/messages/{second_msg_id}")
            assert del_msg_res.status_code == 200
            assert del_msg_res.json() == {
                "deleted": True,
                "message_id": second_msg_id,
                "session_id": sid,
            }
            assert (await client.get(f"/api/sessions/{sid}/messages/{second_msg_id}")).status_code == 404

            # 5. Clear remaining session messages
            clear_res = await client.delete(f"/api/sessions/{sid}/messages")
            assert clear_res.status_code == 200
            assert clear_res.json() == {
                "deleted": True,
                "session_id": sid,
                "deleted_count": 1,
            }
            assert (await client.get(f"/api/sessions/{sid}/messages/{first_msg_id}")).status_code == 404
            assert (await client.get(f"/api/sessions/{sid}/messages")).json() == []

            # 6. Delete entire session
            del_sess_res = await client.delete(f"/api/sessions/{sid}")
            assert del_sess_res.status_code == 200
            assert del_sess_res.json() == {"deleted": True, "session_id": sid}
            assert (await client.get(f"/api/sessions/{sid}")).status_code == 404
            assert (await client.delete(f"/api/sessions/{sid}")).status_code == 404
    finally:
        backend_app.dependency_overrides.clear()


def test_gpt_oss_reasoning_effort_and_think_tag_stripping(monkeypatch):
    from backend.app.config import settings
    from backend.app.llm.llm_service import LiveLLMService
    from backend.app.llm.prompts import extract_json_from_response

    assert extract_json_from_response('<think>long chain</think>\n{"intent": "technical_problem"}') == '{"intent": "technical_problem"}'

    monkeypatch.setattr(settings, "llm_provider", "groq")
    monkeypatch.setattr(settings, "groq_api_key", "gsk_test_key")
    created_kwargs = []

    class _FakeChatGroq:
        def __init__(self, **kwargs):
            created_kwargs.append(kwargs)

    with patch("langchain_groq.ChatGroq", _FakeChatGroq):
        svc = LiveLLMService()
        svc._get_llm_client("groq", "openai/gpt-oss-20b", max_tokens=160)
        svc._get_llm_client("groq", "qwen/qwen3.8-27b", max_tokens=160)

    oss_calls = [c for c in created_kwargs if c.get("model") == "openai/gpt-oss-20b"]
    qwen_calls = [c for c in created_kwargs if c.get("model") == "qwen/qwen3.8-27b"]
    assert oss_calls and oss_calls[-1].get("reasoning_effort") == "low"
    assert qwen_calls and "reasoning_effort" not in qwen_calls[-1]


def test_friendly_error_summary_strips_raw_groq_json_and_urls():
    from backend.app.services.agent_errors import friendly_error_summary

    raw = (
        "Error code: 429 - {'error': {'message': 'Rate limit reached for model `openai/gpt-oss-20b` "
        "in organization `org_123` on requests per day (RPD): Limit 100, Used 100. Please try again "
        "in 14m24s. Upgrade at https://console.groq.com/settings/billing', 'code': 'rate_limit_exceeded'}}"
    )
    cleaned = friendly_error_summary(raw)
    assert "org_123" not in cleaned
    assert "https://" not in cleaned
    assert "rate_limit_exceeded" not in cleaned
    assert "AI rate limit reached" in cleaned
    assert "14m24s" in cleaned


def test_rag_optimizer_retains_valid_low_dotproduct_pinecone_scores():
    from backend.app.llm.rag_optimizer import RAGContextOptimizer

    opt = RAGContextOptimizer()
    pinecone_chunks = [
        {
            "id": "voltgo_chunk_0",
            "source": "VoltGo_20K.docx",
            "score": 0.1768,
            "content": "VoltGo 20K Portable Power Bank offers a 1-year warranty and replacement for charging defects.",
        },
        {
            "id": "voltgo_chunk_9",
            "source": "VoltGo_20K.docx",
            "score": 0.1487,
            "content": "To claim a warranty replacement, verify the order ID and troubleshooting reset.",
        },
    ]
    res = opt.optimize("VoltGo 20K power bank won't charge replacement", pinecone_chunks, min_relevance_score=0.25)
    assert len(res.chunks) == 2
    assert res.chunks[0]["id"] == "voltgo_chunk_0"


@pytest.mark.anyio
async def test_cors_preflight_allows_ipv6_lan_and_null_origins():
    async with AsyncClient(transport=ASGITransport(app=backend_app), base_url="http://test") as client:
        for origin in [
            "http://[::1]:5500",
            "http://0.0.0.0:8000",
            "http://192.168.1.42:5500",
            "null",
            "https://ganesan2006.github.io",
        ]:
            res = await client.options(
                "/api/sessions",
                headers={
                    "Origin": origin,
                    "Access-Control-Request-Method": "POST",
                    "Access-Control-Request-Headers": "content-type",
                },
            )
            assert res.status_code == 200, f"Origin {origin} rejected: {res.text}"
            assert res.headers.get("access-control-allow-origin") == origin
