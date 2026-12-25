import asyncio
import logging
import math
import time
from typing import Any, Awaitable, Callable, Dict, List, Optional, Tuple

try:
    from backend.app.config import settings
    from backend.app.llm.agents import (
        EscalationRiskMonitorAgent,
        IntentSentimentAnalysisAgent,
        KnowledgeRecommendationAgent,
    )
    from backend.app.llm.coaching import CoachingResponseSuggestionAgent
    from backend.app.llm.llm_service import LiveLLMService, get_llm_service
    from backend.app.llm.shared_memory import SharedMemoryManager
    from backend.app.llm.token_optimizer import (
        TurnTelemetryCollector,
        reset_active_telemetry,
        set_active_telemetry,
    )
    from backend.app.schemas.agent_outputs import (
        AgentExecutionStatus,
        CoachingSuggestionOutput,
        CustomerSimulationOutput,
        EscalationRiskOutput,
        EvaluationIssue,
        EvaluationScores,
        KnowledgeRecommendationOutput,
        ReplyEvaluationOutput,
        SharedConversationMemory,
        TurnAnalysis,
        TurnOutput,
    )
    from backend.app.services.agent_errors import friendly_error_summary
    from backend.app.services.rag_client import RAGServiceClient, get_rag_client
    from backend.app.supabase_client import (
        MessageRepository,
        SessionRepository,
        TurnOutputRepository,
    )
except ImportError:
    from app.config import settings
    from app.llm.agents import (
        EscalationRiskMonitorAgent,
        IntentSentimentAnalysisAgent,
        KnowledgeRecommendationAgent,
    )
    from app.llm.coaching import CoachingResponseSuggestionAgent
    from app.llm.llm_service import LiveLLMService, get_llm_service
    from app.llm.shared_memory import SharedMemoryManager
    from app.llm.token_optimizer import (
        TurnTelemetryCollector,
        reset_active_telemetry,
        set_active_telemetry,
    )
    from app.schemas.agent_outputs import (
        AgentExecutionStatus,
        CoachingSuggestionOutput,
        CustomerSimulationOutput,
        EscalationRiskOutput,
        EvaluationIssue,
        EvaluationScores,
        KnowledgeRecommendationOutput,
        ReplyEvaluationOutput,
        SharedConversationMemory,
        TurnAnalysis,
        TurnOutput,
    )
    from app.services.agent_errors import friendly_error_summary
    from app.services.rag_client import RAGServiceClient, get_rag_client
    from app.supabase_client import MessageRepository, SessionRepository, TurnOutputRepository

EventCallback = Callable[[str, Dict[str, Any]], Awaitable[None]]

logger = logging.getLogger(__name__)

HISTORY_TOKEN_LIMIT = 4_000
RECENT_HISTORY_TOKEN_BUDGET = 350
RECENT_MESSAGE_LIMIT = 8


def _field(value: Any, key: str, default: Any = None) -> Any:
    if isinstance(value, dict):
        return value.get(key, default)
    return getattr(value, key, default)


def _message_text(message: Any) -> str:
    sender = str(_field(message, "sender", "unknown")).upper()
    content = str(_field(message, "message_text", ""))
    return f"{sender}: {content}"


def _estimated_tokens(messages: List[Any], summary: str = "") -> int:
    """Conservative token estimate for mixed English/Tamil chat when no tokenizer is installed."""
    combined = summary + "\n" + "\n".join(_message_text(message) for message in messages)
    return math.ceil(len(combined.encode("utf-8")) / 3)


class TurnService:
    """Compacts transcript context and orchestrates Stage 1 + Stage 2 parallel agents."""

    def __init__(
        self,
        llm_service: Optional[LiveLLMService] = None,
        rag_client: Optional[RAGServiceClient] = None,
        message_repo: Optional[MessageRepository] = None,
        session_repo: Optional[SessionRepository] = None,
        turn_output_repo: Optional[TurnOutputRepository] = None,
        sentiment_agent: Optional[IntentSentimentAnalysisAgent] = None,
        knowledge_agent: Optional[KnowledgeRecommendationAgent] = None,
        coaching_agent: Optional[CoachingResponseSuggestionAgent] = None,
        risk_monitor_agent: Optional[EscalationRiskMonitorAgent] = None,
        agent_timeout: Optional[float] = None,
        memory_manager: Optional[SharedMemoryManager] = None,
    ):
        self.llm_service = llm_service or get_llm_service()
        self.rag_client = rag_client or get_rag_client()
        self.sentiment_agent = sentiment_agent or IntentSentimentAnalysisAgent(self.llm_service)
        self.knowledge_agent = knowledge_agent or KnowledgeRecommendationAgent(
            self.llm_service,
            self.rag_client,
        )
        self.coaching_agent = coaching_agent or CoachingResponseSuggestionAgent(self.llm_service)
        self.risk_monitor_agent = risk_monitor_agent or EscalationRiskMonitorAgent(self.llm_service)
        self.agent_timeout = float(
            agent_timeout if agent_timeout is not None else getattr(settings, "agent_execution_timeout", 35.0)
        )
        self.memory_manager = memory_manager or SharedMemoryManager()
        self.message_repo = message_repo or MessageRepository()
        self.session_repo = session_repo or SessionRepository()
        self.turn_output_repo = turn_output_repo or TurnOutputRepository(
            client=self.message_repo.client
        )

    async def _compact_history_with_full(
        self,
        session: Any,
        messages: List[Dict[str, Any]],
    ) -> Tuple[Dict[str, Any], List[Dict[str, Any]], List[Dict[str, Any]]]:
        session_data = session if isinstance(session, dict) else session.model_dump()
        session_id = session_data.get("session_id")
        full_messages = list(messages)
        if session_id:
            # Supabase is the source of truth for each turn. Do not let a stale
            # request object carry a previous summary or transcript into a prompt.
            stored_session, stored_messages = await asyncio.gather(
                asyncio.to_thread(self.session_repo.get_session, str(session_id)),
                asyncio.to_thread(self.message_repo.get_messages_for_session, str(session_id)),
            )
            if stored_session:
                session_data = stored_session
            if stored_messages:
                full_messages = stored_messages
        summary = str(session_data.get("conversation_summary") or "")[:2_000]
        session_data["conversation_summary"] = summary
        summarized_through_id = session_data.get("summary_through_message_id")

        pending_messages = full_messages
        if summarized_through_id:
            last_summarized_index = next(
                (
                    index
                    for index, message in enumerate(full_messages)
                    if message.get("message_id") == summarized_through_id
                ),
                None,
            )
            if last_summarized_index is not None:
                pending_messages = full_messages[last_summarized_index + 1 :]

        if _estimated_tokens(pending_messages, summary) <= HISTORY_TOKEN_LIMIT:
            return session_data, pending_messages, full_messages

        recent: List[Dict[str, Any]] = []
        for message in reversed(pending_messages[-RECENT_MESSAGE_LIMIT:]):
            candidate = [message, *recent]
            if recent and _estimated_tokens(candidate) > RECENT_HISTORY_TOKEN_BUDGET:
                break
            recent = candidate

        # Keep the transcript in Supabase, but never send an oversized backlog
        # back to Groq just to summarize it. Only recent turns and any existing
        # per-session summary belong in the prompt.
        logger.info(
            "Limited prompt history for session %s to approximately %s tokens",
            session_data.get("session_id"),
            _estimated_tokens(recent, summary),
        )
        return session_data, recent, full_messages

    async def compact_history(
        self,
        session: Any,
        messages: List[Dict[str, Any]],
    ) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
        session_data, compacted, _ = await self._compact_history_with_full(session, messages)
        return session_data, compacted

    @staticmethod
    async def _emit(
        event_callback: Optional[EventCallback],
        event_name: str,
        payload: Dict[str, Any],
    ) -> None:
        if event_callback is not None:
            await event_callback(event_name, payload)

    @staticmethod
    def _fallback_turn_analysis(customer_text: str, reason: str) -> TurnAnalysis:
        text_lower = (customer_text or "").lower()
        if any(w in text_lower for w in ("refund", "money back")):
            intent = "refund_request"
        elif any(w in text_lower for w in ("cancel", "unsubscribe")):
            intent = "cancellation"
        elif any(w in text_lower for w in ("charge", "bill", "invoice", "payment")):
            intent = "billing_issue"
        elif any(w in text_lower for w in ("broken", "defect", "buzz", "error", "crash", "not working")):
            intent = "technical_problem"
        elif any(w in text_lower for w in ("shipping", "delivery", "late", "arrived")):
            intent = "delivery_delay"
        elif any(w in text_lower for w in ("manager", "supervisor", "complaint", "unacceptable")):
            intent = "complaint"
        else:
            intent = "general_inquiry"

        if any(w in text_lower for w in ("manager", "supervisor", "unacceptable", "scam", "lawyer", "furious")):
            emotion = "angry"
            frustration = 8
        elif any(w in text_lower for w in ("frustrated", "annoying", "broken", "still not", "again")):
            emotion = "frustrated"
            frustration = 6
        else:
            emotion = "worried"
            frustration = 3

        return TurnAnalysis(
            intent=intent,  # type: ignore[arg-type]
            emotion=emotion,  # type: ignore[arg-type]
            frustration_level=frustration,
            satisfaction_trend="stable",
            confidence=0.2,
            reasoning=f"Fallback baseline used because Intent & Sentiment Agent did not respond ({reason}).",
        )

    @staticmethod
    def _fallback_knowledge_recommendation(customer_text: str) -> KnowledgeRecommendationOutput:
        return KnowledgeRecommendationOutput(
            query_used=customer_text.strip()[:200] or "customer support inquiry",
            recommendations=[],
            no_relevant_result=True,
            summary="",
        )

    @staticmethod
    def _fallback_coaching_suggestion(
        product_name: str,
        analysis: TurnAnalysis,
        knowledge: KnowledgeRecommendationOutput,
        reason: str,
    ) -> CoachingSuggestionOutput:
        primary = LiveLLMService._safe_grounded_fallback_reply(
            analysis, knowledge, product_name, alternative=False
        )
        alternative = LiveLLMService._safe_grounded_fallback_reply(
            analysis, knowledge, product_name, alternative=True
        )
        citations = [
            f"[{rec.source}#{rec.chunk_id}]"
            for rec in (knowledge.recommendations or [])[:2]
            if rec.chunk_id
        ]
        chunk_ids = [rec.chunk_id for rec in (knowledge.recommendations or [])[:2] if rec.chunk_id]
        return CoachingSuggestionOutput(
            mode="suggestion",
            suggested_reply=primary,
            alternative_reply=alternative,
            coaching_tip=(
                "Acknowledge the customer's concern empathetically and rely strictly on verified KB snippets "
                f"(Coaching Agent fallback active: {reason})."
            ),
            improvement_recommendations=[
                "Avoid inventing unverified timelines or policies.",
                "Ask for clarifying order or symptom details if KB coverage is incomplete.",
            ],
            grounding_citations=citations,
            grounded_chunk_ids=chunk_ids,
            is_grounded=True,
            knowledge_gaps=[f"Coaching LLM fallback used: {reason}"],
        )

    def _fallback_escalation_risk(
        self,
        session_data: Dict[str, Any],
        customer_text: str,
        analysis: TurnAnalysis,
        knowledge: KnowledgeRecommendationOutput,
        full_history: List[Dict[str, Any]],
        prior_turn_outputs: List[Dict[str, Any]],
        summary: str,
        reason: str,
    ) -> EscalationRiskOutput:
        rule_only = EscalationRiskMonitorAgent(
            use_llm=False,
            threshold=self.risk_monitor_agent.threshold,
        ).assess(
            session=session_data,
            customer_message=customer_text,
            turn_analysis=analysis,
            knowledge_recommendation=knowledge,
            history=full_history,
            prior_turn_outputs=prior_turn_outputs,
            conversation_summary=summary,
        )
        return rule_only.model_copy(
            update={"reasoning": f"{rule_only.reasoning} (Rule-based fallback: {reason})"}
        )

    @staticmethod
    def _fallback_reply_evaluation(
        session_data: Dict[str, Any],
        customer_text: str,
        actual_reply: str,
        turn_analysis: Any,
        knowledge_rec: Any,
        history: List[Dict[str, Any]],
        evaluated_message_id: Optional[str],
        reason: str,
    ) -> ReplyEvaluationOutput:
        allowed_text = LiveLLMService._build_allowed_grounding_text(
            session_data, customer_text, knowledge_rec, history
        )
        ungrounded = LiveLLMService.find_ungrounded_claims(actual_reply, allowed_text)
        invented = bool(ungrounded)
        accuracy = 2 if invented else 3
        issues: List[EvaluationIssue] = [
            EvaluationIssue(
                dimension="accuracy",
                severity="low",
                description=f"Automated LLM reply evaluation unavailable ({reason}); baseline grounding check applied.",
                evidence="",
            )
        ]
        improvements = [
            "Ensure empathy and clear next steps are grounded in retrieved knowledge."
        ]
        if invented:
            issues.append(
                EvaluationIssue(
                    dimension="policy_grounding",
                    severity="high",
                    description="Actual reply contains timeline or policy claims not found in retrieved knowledge.",
                    evidence=", ".join(ungrounded),
                )
            )
            improvements.insert(
                0,
                f"Remove unverified claims ({', '.join(ungrounded)}) unless confirmed in retrieved documentation.",
            )
        product_name = str(session_data.get("product_name") or "Product")
        safe_reply = LiveLLMService._safe_grounded_fallback_reply(
            turn_analysis, knowledge_rec, product_name, alternative=False
        )
        return ReplyEvaluationOutput(
            mode="evaluation",
            evaluated_message_id=evaluated_message_id,
            actual_reply=actual_reply,
            evaluation_scores=EvaluationScores(
                tone=3,
                empathy=3,
                clarity=3,
                accuracy=accuracy,
                overall=round((3 + 3 + 3 + accuracy) / 4.0, 2),
            ),
            issues=issues,
            improvement_recommendations=improvements,
            coaching_tip=improvements[0],
            suggested_replies=[safe_reply],
            grounding_citations=[],
            invented_claims_detected=invented,
            evaluation_status=AgentExecutionStatus(status="fallback", error=reason),
        )

    async def process_customer_turn(
        self,
        session: Any,
        customer_message: Dict[str, Any],
        history: List[Dict[str, Any]],
        customer_simulation: Optional[CustomerSimulationOutput] = None,
        event_callback: Optional[EventCallback] = None,
    ) -> TurnOutput:
        session_data, compacted_history, full_history = await self._compact_history_with_full(
            session, history
        )
        message_id = str(customer_message["message_id"])
        customer_text = str(customer_message["message_text"])
        product_name = str(session_data.get("product_name") or "Product")
        turn_number = sum(
            1 for item in full_history
            if str(_field(item, "sender", "")).lower() == "customer"
        )
        turn_number = max(turn_number, 1)

        session_id = str(session_data.get("session_id") or "")
        prior_turn_outputs: List[Dict[str, Any]] = []
        if session_id:
            try:
                raw_rows = await asyncio.to_thread(self.turn_output_repo.list_for_session, session_id)
                if isinstance(raw_rows, list):
                    prior_turn_outputs = [
                        row for row in raw_rows
                        if isinstance(row, dict) and str(row.get("message_id") or "") != message_id
                    ]
            except Exception as exc:
                logger.warning("Could not load prior turn outputs for session %s: %s", session_id, exc)

        # Shared conversation memory + sliding window + semantic context selection
        # Note: Original transcript in `messages` table is never altered or deleted.
        prior_messages_all = [
            item for item in full_history
            if item.get("message_id") != message_id
        ]

        def _llm_summarize(existing_mem: SharedConversationMemory, older_msgs: List[Dict[str, Any]]) -> SharedConversationMemory:
            fn = getattr(self.llm_service, "summarize_conversation_history", None)
            if not callable(fn):
                raise RuntimeError("No summarize_conversation_history method available")
            res = fn(existing_mem.summary, older_msgs)
            if not isinstance(res, str) or not res.strip():
                raise RuntimeError("Summarizer returned non-string content")
            last_id = str(_field(older_msgs[-1], "message_id", "") or existing_mem.summary_through_message_id or "") or None
            return existing_mem.model_copy(
                update={
                    "summary": res.strip(),
                    "summary_through_message_id": last_id,
                }
            )

        telemetry_collector = TurnTelemetryCollector(
            optimization_enabled=bool(getattr(settings, "token_optimization_enabled", True))
        )
        telemetry_token = set_active_telemetry(telemetry_collector)

        try:
            # Immediate zero-latency extractive compression + sliding window + semantic selection
            # for the current turn, while deep LLM recursive summarization runs concurrently with Stage 1.
            prepared = await asyncio.to_thread(
                self.memory_manager.prepare_context,
                session_data,
                prior_messages_all,
                customer_text,
                prior_turn_outputs=prior_turn_outputs,
                summarize_fn=None,
            )
            prior_history = prepared.selected_history
            summary = prepared.formatted_memory
            telemetry_collector.record_memory_savings(
                max(0, prepared.baseline_history_tokens - prepared.optimized_history_tokens)
            )
            if prepared.memory_updated and session_id:
                try:
                    await asyncio.to_thread(
                        self.session_repo.update_session,
                        session_id,
                        {
                            "conversation_summary": SharedMemoryManager.serialize_memory(prepared.shared_memory),
                            "summary_through_message_id": prepared.shared_memory.summary_through_message_id,
                        },
                    )
                except Exception as exc:
                    logger.debug("Could not persist shared memory update on session %s: %s", session_id, exc)

            async def _async_deep_summarize() -> None:
                if not prepared.memory_updated or not prior_messages_all or not session_id:
                    return
                if not bool(getattr(settings, "token_optimization_enabled", True)):
                    return
                try:
                    older_for_summary = [
                        m for m in prior_messages_all
                        if m not in prepared.sliding_window_messages
                    ]
                    if len(older_for_summary) < 4:
                        return
                    deep_mem = await asyncio.to_thread(
                        _llm_summarize,
                        prepared.shared_memory,
                        older_for_summary,
                    )
                    await asyncio.to_thread(
                        self.session_repo.update_session,
                        session_id,
                        {
                            "conversation_summary": SharedMemoryManager.serialize_memory(deep_mem),
                            "summary_through_message_id": deep_mem.summary_through_message_id,
                        },
                    )
                except Exception as exc:
                    logger.debug("Background recursive summary skipped for %s: %s", session_id, exc)

            agent_statuses: Dict[str, AgentExecutionStatus] = {}

            # Stage 1 – Parallel Execution (Intent & Sentiment + Knowledge Recommendation)
            async def _run_sentiment() -> TurnAnalysis:
                started = time.monotonic()
                try:
                    res = await asyncio.wait_for(
                        asyncio.to_thread(
                            self.sentiment_agent.analyze,
                            session_data,
                            customer_text,
                            prior_history,
                            summary,
                        ),
                        timeout=self.agent_timeout,
                    )
                    status_obj = AgentExecutionStatus(
                        status="completed",
                        latency_ms=int((time.monotonic() - started) * 1000),
                    )
                except Exception as exc:
                    raw_reason = "Timed out" if isinstance(exc, asyncio.TimeoutError) else str(exc) or type(exc).__name__
                    reason = "Timed out" if isinstance(exc, asyncio.TimeoutError) else friendly_error_summary(exc)
                    logger.warning("Intent & Sentiment Agent failed/timed out for %s: %s", message_id, raw_reason)
                    res = self._fallback_turn_analysis(customer_text, reason)
                    status_obj = AgentExecutionStatus(
                        status="fallback",
                        error=reason,
                        latency_ms=int((time.monotonic() - started) * 1000),
                    )
                agent_statuses["intent_sentiment"] = status_obj
                await self._emit(
                    event_callback,
                    "turn_analysis",
                    {
                        "message_id": message_id,
                        "turn_number": turn_number,
                        "status": status_obj.status,
                        "error": status_obj.error,
                        "data": res.model_dump(mode="json"),
                    },
                )
                return res

            async def _run_knowledge() -> KnowledgeRecommendationOutput:
                started = time.monotonic()
                try:
                    res = await asyncio.wait_for(
                        self.knowledge_agent.recommend(
                            session_data,
                            customer_text,
                            prior_history,
                            summary,
                        ),
                        timeout=self.agent_timeout,
                    )
                    status_obj = AgentExecutionStatus(
                        status="completed",
                        latency_ms=int((time.monotonic() - started) * 1000),
                    )
                except Exception as exc:
                    raw_reason = "Timed out" if isinstance(exc, asyncio.TimeoutError) else str(exc) or type(exc).__name__
                    reason = "Timed out" if isinstance(exc, asyncio.TimeoutError) else friendly_error_summary(exc)
                    logger.warning("Knowledge Recommendation Agent failed/timed out for %s: %s", message_id, raw_reason)
                    res = self._fallback_knowledge_recommendation(customer_text)
                    status_obj = AgentExecutionStatus(
                        status="fallback",
                        error=reason,
                        latency_ms=int((time.monotonic() - started) * 1000),
                    )
                agent_statuses["knowledge_recommendation"] = status_obj
                await self._emit(
                    event_callback,
                    "knowledge_recommendation",
                    {
                        "message_id": message_id,
                        "turn_number": turn_number,
                        "status": status_obj.status,
                        "error": status_obj.error,
                        "data": res.model_dump(mode="json"),
                    },
                )
                return res

            deep_summary_task = asyncio.create_task(_async_deep_summarize())
            analysis, knowledge = await asyncio.gather(
                _run_sentiment(),
                _run_knowledge(),
            )

            # Stage 2 – Parallel Execution (Coaching & Response Suggestion + Escalation Risk Monitor)
            async def _run_coaching_suggestion() -> CoachingSuggestionOutput:
                started = time.monotonic()
                try:
                    res = await asyncio.wait_for(
                        asyncio.to_thread(
                            self.coaching_agent.suggest,
                            session_data,
                            customer_text,
                            analysis,
                            knowledge,
                            prior_history,
                            summary,
                        ),
                        timeout=self.agent_timeout,
                    )
                    status_obj = AgentExecutionStatus(
                        status="completed",
                        latency_ms=int((time.monotonic() - started) * 1000),
                    )
                except Exception as exc:
                    raw_reason = "Timed out" if isinstance(exc, asyncio.TimeoutError) else str(exc) or type(exc).__name__
                    reason = "Timed out" if isinstance(exc, asyncio.TimeoutError) else friendly_error_summary(exc)
                    logger.warning("Coaching Suggestion Agent failed/timed out for %s: %s", message_id, raw_reason)
                    res = self._fallback_coaching_suggestion(product_name, analysis, knowledge, reason)
                    status_obj = AgentExecutionStatus(
                        status="fallback",
                        error=reason,
                        latency_ms=int((time.monotonic() - started) * 1000),
                    )
                agent_statuses["coaching_suggestion"] = status_obj
                await self._emit(
                    event_callback,
                    "coaching_suggestion",
                    {
                        "message_id": message_id,
                        "turn_number": turn_number,
                        "status": status_obj.status,
                        "error": status_obj.error,
                        "data": res.model_dump(mode="json"),
                    },
                )
                return res

            async def _run_escalation_risk() -> EscalationRiskOutput:
                started = time.monotonic()
                try:
                    res = await asyncio.wait_for(
                        asyncio.to_thread(
                            self.risk_monitor_agent.assess,
                            session_data,
                            customer_text,
                            analysis,
                            knowledge,
                            full_history,
                            prior_turn_outputs,
                            None,
                            summary,
                        ),
                        timeout=self.agent_timeout,
                    )
                    status_obj = AgentExecutionStatus(
                        status="completed",
                        latency_ms=int((time.monotonic() - started) * 1000),
                    )
                except Exception as exc:
                    raw_reason = "Timed out" if isinstance(exc, asyncio.TimeoutError) else str(exc) or type(exc).__name__
                    reason = "Timed out" if isinstance(exc, asyncio.TimeoutError) else friendly_error_summary(exc)
                    logger.warning("Escalation Risk Monitor failed/timed out for %s: %s", message_id, raw_reason)
                    res = self._fallback_escalation_risk(
                        session_data,
                        customer_text,
                        analysis,
                        knowledge,
                        full_history,
                        prior_turn_outputs,
                        summary,
                        reason,
                    )
                    status_obj = AgentExecutionStatus(
                        status="fallback",
                        error=reason,
                        latency_ms=int((time.monotonic() - started) * 1000),
                    )
                agent_statuses["escalation_risk"] = status_obj
                await self._emit(
                    event_callback,
                    "escalation_risk",
                    {
                        "message_id": message_id,
                        "turn_number": turn_number,
                        "status": status_obj.status,
                        "error": status_obj.error,
                        "data": res.model_dump(mode="json"),
                    },
                )
                return res

            coaching_suggestion, escalation_risk = await asyncio.gather(
                _run_coaching_suggestion(),
                _run_escalation_risk(),
            )
            await deep_summary_task
            token_summary = telemetry_collector.build_summary()
        finally:
            reset_active_telemetry(telemetry_token)

        output = TurnOutput(
            message_id=message_id,
            turn_number=turn_number,
            customer_simulation=customer_simulation,
            turn_analysis=analysis,
            knowledge_recommendation=knowledge,
            coaching_suggestion=coaching_suggestion,
            escalation_risk=escalation_risk,
            agent_statuses=agent_statuses,
            token_usage=token_summary,
            shared_memory=prepared.shared_memory,
        )
        await asyncio.to_thread(
            self.turn_output_repo.save_turn_output,
            {
                "message_id": message_id,
                "session_id": str(session_data["session_id"]),
                "turn_number": turn_number,
                "customer_simulation": (
                    customer_simulation.model_dump(mode="json") if customer_simulation else None
                ),
                "turn_analysis": analysis.model_dump(mode="json"),
                "knowledge_recommendation": knowledge.model_dump(mode="json"),
                "coaching_suggestion": coaching_suggestion.model_dump(mode="json"),
                "escalation_risk": escalation_risk.model_dump(mode="json"),
                "agent_statuses": {k: v.model_dump(mode="json") for k, v in agent_statuses.items()},
                "token_usage": token_summary.model_dump(mode="json"),
                "shared_memory": prepared.shared_memory.model_dump(mode="json"),
            },
        )
        logger.info(
            "Customer turn %s (%s): intent=%s, emotion=%s, frustration=%s/10, "
            "tokens=%s (saved=%s, %.1f%%), cost=$%.6f, risk=%s (%s/100, alert=%s), statuses=%s",
            turn_number,
            message_id,
            analysis.intent,
            analysis.emotion,
            analysis.frustration_level,
            token_summary.total_tokens,
            token_summary.tokens_saved,
            token_summary.savings_pct,
            token_summary.estimated_cost_usd,
            escalation_risk.risk_level,
            escalation_risk.risk_score,
            escalation_risk.alert,
            {k: v.status for k, v in agent_statuses.items()},
        )
        return output

    async def prepare_employee_reply_evaluation(
        self,
        session: Any,
        employee_reply: str,
        history: List[Dict[str, Any]],
        *,
        evaluated_message_id: Optional[str] = None,
        event_callback: Optional[EventCallback] = None,
    ) -> Tuple[Optional[str], ReplyEvaluationOutput]:
        """Evaluate an employee reply against the latest customer turn's Stage 1 outputs."""
        session_data, compacted_history, full_history = await self._compact_history_with_full(
            session, history
        )
        session_id = str(session_data["session_id"])
        latest_customer_msg = next(
            (m for m in reversed(full_history) if str(_field(m, "sender", "")).lower() == "customer"),
            None,
        )
        target_customer_message_id = (
            str(latest_customer_msg["message_id"]) if latest_customer_msg else None
        )
        customer_text = (
            str(latest_customer_msg["message_text"])
            if latest_customer_msg
            else str(session_data.get("customer_scenario") or "")
        )

        turn_rows = await asyncio.to_thread(self.turn_output_repo.list_for_session, session_id)
        matched_row = None
        if target_customer_message_id and isinstance(turn_rows, list):
            matched_row = next(
                (r for r in turn_rows if str(r.get("message_id")) == target_customer_message_id),
                None,
            )
        if matched_row is None and isinstance(turn_rows, list) and turn_rows:
            matched_row = turn_rows[-1]

        if matched_row:
            turn_analysis = matched_row["turn_analysis"]
            knowledge_rec = matched_row["knowledge_recommendation"]
        else:
            turn_analysis = TurnAnalysis(
                intent="general_inquiry",
                emotion="calm",
                frustration_level=0,
                satisfaction_trend="stable",
                confidence=0.5,
                reasoning="No prior Stage 1 turn analysis found; evaluating against session context.",
            )
            knowledge_rec = KnowledgeRecommendationOutput(
                query_used=customer_text[:200],
                recommendations=[],
                no_relevant_result=True,
                summary="",
            )

        summary = SharedMemoryManager.as_prompt_summary(str(session_data.get("conversation_summary") or ""))
        eval_collector = TurnTelemetryCollector(
            optimization_enabled=bool(getattr(settings, "token_optimization_enabled", True))
        )
        eval_token = set_active_telemetry(eval_collector)
        started = time.monotonic()
        try:
            evaluation = await asyncio.wait_for(
                asyncio.to_thread(
                    self.coaching_agent.evaluate,
                    session_data,
                    customer_text,
                    employee_reply,
                    turn_analysis,
                    knowledge_rec,
                    compacted_history,
                    summary,
                    evaluated_message_id,
                ),
                timeout=self.agent_timeout,
            )
            eval_metrics = eval_collector.get_agent("reply_evaluation")
            update_fields: Dict[str, Any] = {}
            if evaluation.evaluation_status is None:
                update_fields["evaluation_status"] = AgentExecutionStatus(
                    status="completed",
                    latency_ms=int((time.monotonic() - started) * 1000),
                )
            if eval_metrics is not None and evaluation.token_usage is None:
                update_fields["token_usage"] = eval_metrics
            if update_fields:
                evaluation = evaluation.model_copy(update=update_fields)
        except Exception as exc:
            raw_reason = "Timed out" if isinstance(exc, asyncio.TimeoutError) else str(exc) or type(exc).__name__
            reason = "Timed out" if isinstance(exc, asyncio.TimeoutError) else friendly_error_summary(exc)
            logger.warning("Reply evaluation failed/timed out for session %s: %s", session_id, raw_reason)
            evaluation = self._fallback_reply_evaluation(
                session_data,
                customer_text,
                employee_reply,
                turn_analysis,
                knowledge_rec,
                compacted_history,
                evaluated_message_id,
                reason,
            )
        finally:
            reset_active_telemetry(eval_token)

        await self._emit(
            event_callback,
            "reply_evaluation",
            {
                "target_customer_message_id": target_customer_message_id,
                "status": evaluation.evaluation_status.status if evaluation.evaluation_status else "completed",
                "error": evaluation.evaluation_status.error if evaluation.evaluation_status else None,
                "data": evaluation.model_dump(mode="json"),
            },
        )
        return target_customer_message_id, evaluation

    async def persist_reply_evaluation(
        self,
        customer_message_id: Optional[str],
        evaluation: ReplyEvaluationOutput,
    ) -> None:
        if not customer_message_id:
            return
        await asyncio.to_thread(
            self.turn_output_repo.attach_reply_evaluation,
            customer_message_id,
            evaluation.model_dump(mode="json"),
        )

    def list_turn_outputs(self, session_id: str) -> List[TurnOutput]:
        rows = self.turn_output_repo.list_for_session(session_id)
        return [
            TurnOutput(
                message_id=row["message_id"],
                turn_number=row["turn_number"],
                customer_simulation=row.get("customer_simulation"),
                turn_analysis=row["turn_analysis"],
                knowledge_recommendation=row["knowledge_recommendation"],
                coaching_suggestion=row.get("coaching_suggestion"),
                escalation_risk=row.get("escalation_risk"),
                reply_evaluation=row.get("reply_evaluation"),
                agent_statuses=row.get("agent_statuses") or {},
                token_usage=row.get("token_usage"),
                shared_memory=row.get("shared_memory"),
            )
            for row in rows
        ]
