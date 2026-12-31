import json
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from httpx import ASGITransport, AsyncClient

from backend.app.config import settings
from backend.app.llm.agents import (
    EscalationRiskMonitorAgent,
    IntentSentimentAnalysisAgent,
    KnowledgeRecommendationAgent,
)
from backend.app.llm.coaching import CoachingResponseSuggestionAgent
from backend.app.llm.llm_service import LiveLLMService
from backend.app.llm.rag_optimizer import RAGContextOptimizer
from backend.app.llm.shared_memory import SemanticContextSelector, SharedMemoryManager
from backend.app.llm.token_optimizer import (
    AdaptiveTokenBudgeter,
    BudgetedSection,
    ModelTokenCounter,
    TaskModelRouter,
    TurnTelemetryCollector,
    estimate_token_cost,
)
from backend.app.main import app as backend_app
from backend.app.routers.messages import get_message_service
from backend.app.schemas.agent_outputs import SharedConversationMemory, TurnOutput
from backend.app.services.turn_service import TurnService
from backend.tests.evals.benchmark_token_optimization import run_before_after_benchmark
from rag_service.retrieval.hybrid_retriever import PineconeHybridRetriever


def test_model_token_counter_and_truncation():
    counter = ModelTokenCounter()
    text = "Hold the power button for 10 seconds to perform a factory reset on your AeroSound Pro."
    t_gpt4o = counter.count_text(text, "gpt-4o-mini")
    t_groq = counter.count_text(text, "openai/gpt-oss-20b")
    assert t_gpt4o > 0
    assert t_groq > 0

    truncated = counter.truncate_to_tokens(text, 6, "gpt-4o-mini")
    assert counter.count_text(truncated, "gpt-4o-mini") <= 8
    assert truncated.endswith("...")

    msg_tokens = counter.count_messages(
        [{"sender": "customer", "message_text": text}],
        "gpt-4o-mini",
    )
    assert msg_tokens > t_gpt4o


def test_shared_memory_sliding_window_recursive_summary_and_db_preservation():
    manager = SharedMemoryManager()
    # 12 messages; window keeps recent 6 and summarizes older 6 without mutating original list
    messages = []
    for i in range(1, 13):
        sender = "customer" if i % 2 == 1 else "employee"
        text = (
            "Order #ORD-5541 arrived with a cracked earcup."
            if i == 1
            else (
                "I will arrange a prepaid return label and replacement."
                if i == 2
                else (
                    "This is unacceptable, get me a manager!"
                    if i == 3
                    else f"Turn {i}: troubleshooting message with detailed diagnostics step {i}."
                )
            )
        )
        messages.append({"message_id": f"M-{i}", "sender": sender, "message_text": text})

    snapshot_before = list(messages)
    session = {"session_id": "SES-MEM-1", "conversation_summary": "", "summary_through_message_id": None}

    def fake_summarize(existing: SharedConversationMemory, older):
        assert len(older) >= 5
        return existing.model_copy(update={"summary": "Customer reported cracked earcup on #ORD-5541; agent promised prepaid label."})

    prepared = manager.prepare_context(
        session,
        messages,
        current_query="What happened with order #ORD-5541?",
        summarize_fn=fake_summarize,
        optimization_enabled=True,
    )

    # Original transcript untouched
    assert messages == snapshot_before
    assert len(prepared.sliding_window_messages) <= settings.memory_recent_window_messages
    assert prepared.memory_updated is True
    assert "ORD-5541" in prepared.shared_memory.summary
    assert len(prepared.shared_memory.customer_commitments) >= 1
    assert len(prepared.shared_memory.escalation_history) >= 1
    assert prepared.shared_memory.summary_through_message_id is not None
    assert prepared.optimized_history_tokens <= prepared.baseline_history_tokens


def test_shared_memory_summarizer_falls_back_to_extractive_on_error():
    manager = SharedMemoryManager()
    messages = [
        {"message_id": f"M-{i}", "sender": "customer" if i % 2 else "employee", "message_text": f"Issue detail {i} still broken."}
        for i in range(1, 12)
    ]

    def broken_summarize(_mem, _older):
        raise RuntimeError("Summarization LLM offline")

    prepared = manager.prepare_context(
        {"session_id": "SES-FB", "conversation_summary": ""},
        messages,
        current_query="still broken",
        summarize_fn=broken_summarize,
        optimization_enabled=True,
    )
    assert prepared.memory_updated is True
    assert prepared.shared_memory.summary != ""
    assert len(prepared.shared_memory.unresolved_issues) >= 1


def test_semantic_context_selector_retrieves_relevant_older_turn():
    selector = SemanticContextSelector()
    older = [
        {"message_id": "M-1", "sender": "customer", "message_text": "My Order #ORD-7788 arrived with a cracked earcup."},
        {"message_id": "M-2", "sender": "employee", "message_text": "Thank you for contacting support today."},
        {"message_id": "M-3", "sender": "customer", "message_text": "The color is black and looks fine otherwise."},
    ]
    selected = selector.select_relevant_messages("status of Order #ORD-7788 cracked earcup", older, top_k=1)
    assert len(selected) == 1
    assert selected[0]["message_id"] == "M-1"


def test_rag_optimizer_filters_dedups_mmr_and_preserves_policy_conditions():
    optimizer = RAGContextOptimizer()
    boilerplate = (
        "AeroSound headphones deliver studio-grade acoustics and ultra-soft memory foam ear cushions "
        "engineered for all-day comfort during flights, commutes, and office work sessions. "
        "Our industrial design team tested over two hundred headband prototypes for ergonomics. "
    )
    chunks = [
        {
            "id": "C-1",
            "source": "warranty.pdf",
            "score": 0.92,
            "content": (
                f"{boilerplate} {boilerplate} "
                "DOA items qualify for a 48-hour replacement only if reported within 14 days with proof of purchase."
            ),
        },
        {
            "id": "C-2",
            "source": "warranty_mirror.pdf",
            "score": 0.88,
            "content": (
                f"{boilerplate} {boilerplate} "
                "DOA items qualify for a 48-hour replacement only if reported within 14 days with proof of purchase."
            ),
        },
        {
            "id": "C-3",
            "source": "returns.pdf",
            "score": 0.78,
            "content": (
                f"{boilerplate} "
                "Refunds are valid within 30 days unless seal is broken; a $15 restocking fee applies."
            ),
        },
        {
            "id": "C-NOISE",
            "source": "catalog.pdf",
            "score": 0.08,
            "content": "Available in matte black and silver.",
        },
    ]

    opt = optimizer.optimize(
        "48-hour DOA replacement and 30 day refund policy",
        chunks,
        top_k=3,
        min_relevance_score=0.25,
        max_chunk_tokens=60,
        optimization_enabled=True,
    )

    assert opt.filtered_low_relevance == 1  # C-NOISE dropped
    assert opt.dropped_duplicates == 1  # C-2 deduplicated
    assert len(opt.chunks) == 2
    assert opt.tokens_saved > 0
    combined = " ".join(c["content"] for c in opt.chunks)
    # Critical policy conditions & numbers must NEVER be stripped
    assert "48-hour" in combined
    assert "14 days" in combined
    assert "proof of purchase" in combined
    assert "30 days" in combined
    assert "$15" in combined


def test_pinecone_hybrid_retriever_reuses_dense_embeddings():
    embed_calls = {"count": 0}

    class _FakeEmbedder:
        def embed_query(self, text: str):
            embed_calls["count"] += 1
            return [0.5, 0.5]

    class _FakeIndex:
        def query(self, **kwargs):
            return {"matches": [{"id": "chunk-1", "score": 0.9, "metadata": {"text": "Policy info"}}]}

    class _FakeBM25:
        def encode_queries(self, text: str):
            return {"indices": [1], "values": [0.8]}

    retriever = PineconeHybridRetriever(
        pinecone_index=_FakeIndex(),
        bm25_encoder=_FakeBM25(),  # type: ignore[arg-type]
        dense_embedder=_FakeEmbedder(),
        alpha=0.5,
        top_k=3,
    )
    retriever.hybrid_search("warranty replacement")
    retriever.hybrid_search("Warranty Replacement ")  # normalized cache hit
    assert embed_calls["count"] == 1


def test_adaptive_budgeter_and_task_model_router():
    low_budget = AdaptiveTokenBudgeter.allocate_input_budget(
        "coaching_suggestion", frustration_level=2, has_kb_matches=False, optimization_enabled=True
    )
    high_budget = AdaptiveTokenBudgeter.allocate_input_budget(
        "coaching_suggestion", frustration_level=9, has_kb_matches=True, turn_count=6, optimization_enabled=True
    )
    assert low_budget is not None and high_budget is not None
    assert high_budget > low_budget

    fitted, truncated = AdaptiveTokenBudgeter.fit_sections(
        [
            BudgetedSection("customer_message", "My headphones broke.", priority=100, min_tokens=5),
            BudgetedSection("history", " ".join(["verbose history"] * 120), priority=20, min_tokens=10),
        ],
        max_input_tokens=40,
    )
    assert truncated is True
    assert fitted["customer_message"] == "My headphones broke."

    fast_route = TaskModelRouter.route("intent_sentiment", "groq", optimization_enabled=True)
    reasoning_route = TaskModelRouter.route("coaching_suggestion", "groq", frustration_level=9, optimization_enabled=True)
    unbounded_route = TaskModelRouter.route("coaching_suggestion", "groq", optimization_enabled=False)
    assert fast_route.routing_tier == "fast"
    assert fast_route.max_output_tokens == settings.intent_sentiment_max_output_tokens
    assert reasoning_route.routing_tier == "reasoning"
    assert unbounded_route.max_output_tokens is None


def test_cost_estimation_and_telemetry_collector():
    cost = estimate_token_cost("openai/gpt-oss-20b", 1000, 200)
    assert cost > 0.0

    collector = TurnTelemetryCollector(optimization_enabled=True)
    from backend.app.schemas.agent_outputs import AgentTokenMetrics

    collector.record_agent(
        AgentTokenMetrics(
            agent_name="intent_sentiment",
            model_used="openai/gpt-oss-20b",
            routing_tier="fast",
            input_tokens=200,
            output_tokens=60,
            total_tokens=260,
            baseline_input_tokens=500,
            tokens_saved=300,
            estimated_cost_usd=0.000038,
            baseline_cost_usd=0.00012,
            cost_saved_usd=0.000082,
        )
    )
    collector.record_rag_savings(400, 150)
    summary = collector.build_summary()
    assert summary.tokens_saved == 300
    assert summary.savings_pct == 60.0
    assert summary.rag_tokens_saved == 250


@pytest.mark.anyio
async def test_turn_service_records_per_agent_token_usage_and_metrics_endpoint():
    class _StubClient:
        def __call__(self, prompt_val):
            txt = str(prompt_val).lower()
            if "intent and sentiment" in txt:
                c = json.dumps({"intent": "technical_problem", "emotion": "worried", "frustration_level": 4, "satisfaction_trend": "stable", "confidence": 0.9, "reasoning": "Battery issue."})
            elif "knowledge-base search query" in txt:
                c = "watch battery drain reset"
            elif "knowledge recommendation" in txt:
                c = json.dumps({"summary": "Reset watch [guide.pdf#K1].", "no_relevant_result": False, "recommendations": [{"chunk_id": "K1", "type": "troubleshooting", "reason": "Reset step"}]})
            elif "coaching & response suggestion" in txt:
                c = json.dumps({"mode": "suggestion", "suggested_reply": "Hold crown for 10 seconds to reset.", "alternative_reply": "Try holding the crown for 10 seconds.", "coaching_tip": "Give reset step clearly.", "improvement_recommendations": ["Confirm battery health after reset."], "grounded_chunk_ids": ["K1"], "knowledge_gaps": []})
            else:
                c = json.dumps({"llm_score": 28, "reasoning": "Calm troubleshooting turn.", "contributing_signals": ["Low frustration"], "recommended_strategies": ["Confirm reset worked."]})
            return SimpleNamespace(content=c, usage_metadata={"input_tokens": 120, "output_tokens": 45})

        def invoke(self, prompt_val):
            return self(prompt_val)

    llm = object.__new__(LiveLLMService)
    llm.provider = "groq"
    llm._client_lock = __import__("threading").Lock()
    llm._clients = {}
    llm._model_cooldowns = {}
    llm._get_api_key = lambda p: "test-key" if p == "groq" else None  # type: ignore[method-assign]
    llm._get_llm_client = lambda p, m=None, max_tokens=None: _StubClient()  # type: ignore[method-assign]

    class _FakeRag:
        async def retrieve_recommendation_context(self, **kwargs):
            return {"chunks": [{"id": "K1", "source": "guide.pdf", "score": 0.9, "content": "Hold crown for 10 seconds to reset.", "metadata": {"title": "Watch Guide"}}]}

    session_data = {
        "session_id": "SES-TOK-1",
        "interaction_mode": "manual",
        "product_name": "PulseWatch S4",
        "product_context": "Under warranty",
        "customer_scenario": "Battery drains quickly",
        "persona": "Patient",
        "conversation_summary": "",
    }
    msg = {"message_id": "M-1", "session_id": "SES-TOK-1", "sender": "customer", "message_text": "My watch battery drains fast.", "timestamp": "2026-12-25T10:00:00Z"}

    session_repo = MagicMock()
    session_repo.get_session.return_value = session_data
    message_repo = MagicMock()
    message_repo.get_messages_for_session.return_value = [msg]
    saved_rows = []
    turn_repo = MagicMock()
    turn_repo.list_for_session.return_value = []
    turn_repo.save_turn_output.side_effect = lambda rec: saved_rows.append(rec) or rec

    ts = TurnService(
        llm_service=llm,
        rag_client=_FakeRag(),  # type: ignore[arg-type]
        message_repo=message_repo,
        session_repo=session_repo,
        turn_output_repo=turn_repo,
        sentiment_agent=IntentSentimentAnalysisAgent(llm),
        knowledge_agent=KnowledgeRecommendationAgent(llm, _FakeRag()),
        coaching_agent=CoachingResponseSuggestionAgent(llm),
        risk_monitor_agent=EscalationRiskMonitorAgent(llm),
    )

    out = await ts.process_customer_turn(session_data, msg, [msg])
    assert out.token_usage is not None
    assert set(out.token_usage.agents.keys()) == {
        "intent_sentiment",
        "knowledge_recommendation",
        "coaching_suggestion",
        "escalation_risk",
    }
    assert out.token_usage.total_tokens > 0
    assert out.token_usage.estimated_cost_usd > 0
    assert "token_usage" in saved_rows[0]

    # Verify /api/sessions/{id}/token-metrics aggregates per-turn usage
    turn_repo.list_for_session.return_value = saved_rows
    fake_msg_service = MagicMock()
    fake_msg_service.session_repo = session_repo
    fake_msg_service.turn_service = ts
    backend_app.dependency_overrides[get_message_service] = lambda: fake_msg_service
    try:
        async with AsyncClient(transport=ASGITransport(app=backend_app), base_url="http://test") as client:
            res = await client.get("/api/sessions/SES-TOK-1/token-metrics")
            assert res.status_code == 200
            body = res.json()
            assert body["turns_tracked"] == 1
            assert body["total_tokens"] == out.token_usage.total_tokens
    finally:
        backend_app.dependency_overrides.clear()


def test_benchmark_before_after_optimization_regression():
    report = run_before_after_benchmark()
    before = report["before"]
    after = report["after"]
    comp = report["comparison"]

    assert comp["total_tokens_saved"] > 0
    assert comp["token_savings_pct"] >= 20.0
    assert comp["cost_saved_usd"] > 0.0
    # Allow minor wall-clock scheduling variation on Windows and CI.
    assert after["latency_p50_ms"] <= before["latency_p50_ms"] * 1.15
    assert after["latency_p95_ms"] <= before["latency_p95_ms"] * 1.15
    assert after["retrieval_quality"] == 1.0
    assert after["coaching_quality"] == 1.0
    assert after["escalation_accuracy"] == 1.0
