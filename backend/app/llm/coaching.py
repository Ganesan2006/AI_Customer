from typing import Any, List, Optional

try:
    from backend.app.llm.llm_service import LiveLLMService, get_llm_service
    from backend.app.schemas.agent_outputs import (
        CoachingAgentResponse,
        CoachingMode,
        CoachingSuggestionOutput,
        KnowledgeRecommendationOutput,
        ReplyEvaluationOutput,
        TurnAnalysis,
    )
    from backend.app.schemas.report import CoachingReportResponse
except ImportError:
    from app.llm.llm_service import LiveLLMService, get_llm_service
    from app.schemas.agent_outputs import (
        CoachingAgentResponse,
        CoachingMode,
        CoachingSuggestionOutput,
        KnowledgeRecommendationOutput,
        ReplyEvaluationOutput,
        TurnAnalysis,
    )
    from app.schemas.report import CoachingReportResponse


class CoachingResponseSuggestionAgent:
    """
    Stage 2 Coaching & Response Suggestion Agent with two modes:
    1. Suggestion Mode: generates grounded suggested_reply, alternative_reply, and coaching_tip
       using Intent & Sentiment + Knowledge Recommendation outputs.
    2. Evaluation Mode: evaluates an actual support agent reply on Tone, Empathy, Clarity,
       and Accuracy (1-5 scale) with issues and improvement recommendations.
    """

    def __init__(self, llm_service: Optional[LiveLLMService] = None):
        self.llm_service = llm_service or get_llm_service()

    def suggest(
        self,
        session: Any,
        customer_message: str,
        turn_analysis: TurnAnalysis | dict[str, Any],
        knowledge_recommendation: KnowledgeRecommendationOutput | dict[str, Any],
        history: Optional[List[Any]] = None,
        conversation_summary: str = "",
    ) -> CoachingSuggestionOutput:
        return self.llm_service.suggest_coaching_response(
            session=session,
            customer_message=customer_message,
            turn_analysis=turn_analysis,
            knowledge_recommendation=knowledge_recommendation,
            messages=history,
            conversation_summary=conversation_summary,
        )

    def evaluate(
        self,
        session: Any,
        customer_message: str,
        actual_reply: str,
        turn_analysis: TurnAnalysis | dict[str, Any],
        knowledge_recommendation: KnowledgeRecommendationOutput | dict[str, Any],
        history: Optional[List[Any]] = None,
        conversation_summary: str = "",
        evaluated_message_id: Optional[str] = None,
    ) -> ReplyEvaluationOutput:
        if not actual_reply or not actual_reply.strip():
            raise ValueError("actual_reply must be non-empty in evaluation mode")
        return self.llm_service.evaluate_agent_reply(
            session=session,
            customer_message=customer_message,
            actual_reply=actual_reply.strip(),
            turn_analysis=turn_analysis,
            knowledge_recommendation=knowledge_recommendation,
            messages=history,
            conversation_summary=conversation_summary,
            evaluated_message_id=evaluated_message_id,
        )

    def run(
        self,
        mode: CoachingMode,
        session: Any,
        customer_message: str,
        turn_analysis: TurnAnalysis | dict[str, Any],
        knowledge_recommendation: KnowledgeRecommendationOutput | dict[str, Any],
        actual_reply: Optional[str] = None,
        history: Optional[List[Any]] = None,
        conversation_summary: str = "",
        evaluated_message_id: Optional[str] = None,
    ) -> CoachingAgentResponse:
        if mode == "suggestion":
            suggestion = self.suggest(
                session=session,
                customer_message=customer_message,
                turn_analysis=turn_analysis,
                knowledge_recommendation=knowledge_recommendation,
                history=history,
                conversation_summary=conversation_summary,
            )
            return CoachingAgentResponse(
                mode="suggestion",
                suggested_replies=suggestion.suggested_replies,
                suggested_reply=suggestion.suggested_reply,
                alternative_reply=suggestion.alternative_reply,
                coaching_tip=suggestion.coaching_tip,
                improvement_recommendations=suggestion.improvement_recommendations,
                grounding_citations=suggestion.grounding_citations,
                grounded_chunk_ids=suggestion.grounded_chunk_ids,
                is_grounded=suggestion.is_grounded,
                knowledge_gaps=suggestion.knowledge_gaps,
                suggestion=suggestion,
            )

        if mode == "evaluation":
            if not actual_reply or not actual_reply.strip():
                raise ValueError("actual_reply is required when mode='evaluation'")
            evaluation = self.evaluate(
                session=session,
                customer_message=customer_message,
                actual_reply=actual_reply,
                turn_analysis=turn_analysis,
                knowledge_recommendation=knowledge_recommendation,
                history=history,
                conversation_summary=conversation_summary,
                evaluated_message_id=evaluated_message_id,
            )
            return CoachingAgentResponse(
                mode="evaluation",
                suggested_replies=evaluation.suggested_replies,
                suggested_reply=evaluation.suggested_replies[0] if evaluation.suggested_replies else None,
                coaching_tip=evaluation.coaching_tip,
                evaluation_scores=evaluation.evaluation_scores,
                issues=evaluation.issues,
                improvement_recommendations=evaluation.improvement_recommendations,
                grounding_citations=evaluation.grounding_citations,
                is_grounded=not evaluation.invented_claims_detected,
                invented_claims_detected=evaluation.invented_claims_detected,
                evaluation=evaluation,
            )

        raise ValueError(f"Unsupported coaching mode: {mode}")


class CoachingService:
    """
    Coaching Report evaluation service.
    Analyzes session history and evaluates employee performance, producing a
    comprehensive CoachingReportResponse with 10 fields covering summary, sentiment,
    score, detailed evaluation, strengths, improvement areas, recommendations,
    and recommended replies.
    """

    def __init__(self, llm_service: Optional[LiveLLMService] = None):
        self.llm_service = llm_service or get_llm_service()

    def generate_report(
        self,
        session: Any,
        messages: Optional[List[Any]] = None,
    ) -> CoachingReportResponse:
        """
        Generates full CoachingReportResponse analyzing the conversation transcript.
        Invokes the configured live LLM provider chain.
        """
        return self.llm_service.generate_coaching_report(session, messages)
