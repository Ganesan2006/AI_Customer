import asyncio
import logging
import math
from typing import Any, Dict, List, Optional, Tuple

try:
    from backend.app.llm.agents import IntentSentimentAnalysisAgent, KnowledgeRecommendationAgent
    from backend.app.llm.llm_service import LiveLLMService, get_llm_service
    from backend.app.schemas.agent_outputs import CustomerSimulationOutput, TurnOutput
    from backend.app.services.rag_client import RAGServiceClient, get_rag_client
    from backend.app.supabase_client import (
        MessageRepository,
        SessionRepository,
        TurnOutputRepository,
    )
except ImportError:
    from app.llm.agents import IntentSentimentAnalysisAgent, KnowledgeRecommendationAgent
    from app.llm.llm_service import LiveLLMService, get_llm_service
    from app.schemas.agent_outputs import CustomerSimulationOutput, TurnOutput
    from app.services.rag_client import RAGServiceClient, get_rag_client
    from app.supabase_client import MessageRepository, SessionRepository, TurnOutputRepository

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
    """Compacts transcript context and runs/persists the two post-customer agents."""

    def __init__(
        self,
        llm_service: Optional[LiveLLMService] = None,
        rag_client: Optional[RAGServiceClient] = None,
        message_repo: Optional[MessageRepository] = None,
        session_repo: Optional[SessionRepository] = None,
        turn_output_repo: Optional[TurnOutputRepository] = None,
        sentiment_agent: Optional[IntentSentimentAnalysisAgent] = None,
        knowledge_agent: Optional[KnowledgeRecommendationAgent] = None,
    ):
        self.llm_service = llm_service or get_llm_service()
        self.rag_client = rag_client or get_rag_client()
        self.sentiment_agent = sentiment_agent or IntentSentimentAnalysisAgent(self.llm_service)
        self.knowledge_agent = knowledge_agent or KnowledgeRecommendationAgent(
            self.llm_service,
            self.rag_client,
        )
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

    async def process_customer_turn(
        self,
        session: Any,
        customer_message: Dict[str, Any],
        history: List[Dict[str, Any]],
        customer_simulation: Optional[CustomerSimulationOutput] = None,
    ) -> TurnOutput:
        session_data, compacted_history, full_history = await self._compact_history_with_full(
            session, history
        )
        message_id = str(customer_message["message_id"])
        customer_text = str(customer_message["message_text"])
        turn_number = sum(
            1 for item in full_history
            if str(_field(item, "sender", "")).lower() == "customer"
        )
        turn_number = max(turn_number, 1)
        prior_history = [
            item for item in compacted_history
            if item.get("message_id") != message_id
        ]
        summary = str(session_data.get("conversation_summary") or "")

        analysis_task = asyncio.to_thread(
            self.sentiment_agent.analyze,
            session_data,
            customer_text,
            prior_history,
            summary,
        )
        analysis, knowledge = await asyncio.gather(
            analysis_task,
            self.knowledge_agent.recommend(
                session_data,
                customer_text,
                prior_history,
                summary,
            ),
        )

        output = TurnOutput(
            message_id=message_id,
            turn_number=turn_number,
            customer_simulation=customer_simulation,
            turn_analysis=analysis,
            knowledge_recommendation=knowledge,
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
            },
        )
        logger.info(
            "Customer turn %s (%s): intent=%s, emotion=%s, frustration=%s/10, "
            "satisfaction=%s, recommendations=%s, no_relevant_result=%s",
            turn_number,
            message_id,
            analysis.intent,
            analysis.emotion,
            analysis.frustration_level,
            analysis.satisfaction_trend,
            len(knowledge.recommendations),
            knowledge.no_relevant_result,
        )
        return output

    def list_turn_outputs(self, session_id: str) -> List[TurnOutput]:
        rows = self.turn_output_repo.list_for_session(session_id)
        return [
            TurnOutput(
                message_id=row["message_id"],
                turn_number=row["turn_number"],
                customer_simulation=row.get("customer_simulation"),
                turn_analysis=row["turn_analysis"],
                knowledge_recommendation=row["knowledge_recommendation"],
            )
            for row in rows
        ]
