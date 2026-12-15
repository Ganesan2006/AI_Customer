import asyncio
import logging
from typing import Any, List, Optional

try:
    from backend.app.llm.llm_service import LiveLLMService, get_llm_service
    from backend.app.schemas.agent_outputs import KnowledgeRecommendationOutput, TurnAnalysis
    from backend.app.services.agent_errors import is_rate_limited
except ImportError:
    from app.llm.llm_service import LiveLLMService, get_llm_service
    from app.schemas.agent_outputs import KnowledgeRecommendationOutput, TurnAnalysis
    from app.services.agent_errors import is_rate_limited

logger = logging.getLogger("backend.app.llm.agents")


class IntentSentimentAnalysisAgent:
    def __init__(self, llm_service: Optional[LiveLLMService] = None):
        self.llm_service = llm_service or get_llm_service()

    def analyze(
        self,
        session: Any,
        customer_message: str,
        history: Optional[List[Any]] = None,
        conversation_summary: str = "",
    ) -> TurnAnalysis:
        return self.llm_service.analyze_customer_message(
            session=session,
            customer_message=customer_message,
            messages=history,
            conversation_summary=conversation_summary,
        )


class KnowledgeRecommendationAgent:
    def __init__(
        self,
        llm_service: Optional[LiveLLMService] = None,
        rag_client: Optional[Any] = None,
    ):
        self.llm_service = llm_service or get_llm_service()
        if rag_client is None:
            try:
                from backend.app.services.rag_client import get_rag_client
            except ImportError:
                from app.services.rag_client import get_rag_client
            rag_client = get_rag_client()
        self.rag_client = rag_client

    async def recommend(
        self,
        session: Any,
        customer_message: str,
        history: Optional[List[Any]] = None,
        conversation_summary: str = "",
    ) -> KnowledgeRecommendationOutput:
        try:
            query_used = await asyncio.to_thread(
                self.llm_service.rewrite_knowledge_query,
                session,
                customer_message,
                history,
                conversation_summary,
            )
        except Exception as exc:
            if is_rate_limited(exc):
                raise
            logger.warning("Knowledge query rewrite failed; using customer message directly: %s", exc)
            query_used = customer_message.strip()[:300]

        session_id = str(session.get("session_id") if isinstance(session, dict) else session.session_id)
        try:
            retrieval = await self.rag_client.retrieve_recommendation_context(
                query=query_used,
                session_id=session_id,
                top_k=5,
                rewrite_query=False,
                summarize=False,
            )
        except Exception as exc:
            logger.warning(
                "RAG service unavailable for session '%s'; continuing turn without KB matches: %s",
                session_id,
                exc,
            )
            return KnowledgeRecommendationOutput(
                query_used=query_used,
                recommendations=[],
                no_relevant_result=True,
                summary="",
            )

        try:
            return await asyncio.to_thread(
                self.llm_service.build_knowledge_recommendation,
                session,
                customer_message,
                query_used,
                retrieval.get("chunks", []),
                history,
                conversation_summary,
            )
        except Exception as exc:
            if is_rate_limited(exc):
                raise
            logger.warning(
                "Knowledge selection failed for session '%s'; degrading gracefully: %s",
                session_id,
                exc,
            )
            return KnowledgeRecommendationOutput(
                query_used=query_used,
                recommendations=[],
                no_relevant_result=True,
                summary="",
            )
