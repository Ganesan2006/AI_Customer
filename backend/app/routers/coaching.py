from typing import Any, Dict, List, Optional
from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel, Field, field_validator

try:
    from backend.app.llm.agents import EscalationRiskMonitorAgent
    from backend.app.llm.coaching import CoachingResponseSuggestionAgent
    from backend.app.llm.shared_memory import SharedMemoryManager
    from backend.app.llm.token_optimizer import (
        TurnTelemetryCollector,
        reset_active_telemetry,
        set_active_telemetry,
    )
    from backend.app.routers.messages import get_message_service
    from backend.app.schemas.agent_outputs import (
        CoachingAgentResponse,
        CoachingMode,
        CoachingSuggestionOutput,
        EscalationRiskOutput,
        KnowledgeRecommendationOutput,
        ReplyEvaluationOutput,
        TurnAnalysis,
    )
    from backend.app.services.agent_errors import agent_failure_http_exception
    from backend.app.services.message_service import MessageService
except ImportError:
    from app.llm.agents import EscalationRiskMonitorAgent
    from app.llm.coaching import CoachingResponseSuggestionAgent
    from app.llm.shared_memory import SharedMemoryManager
    from app.llm.token_optimizer import (
        TurnTelemetryCollector,
        reset_active_telemetry,
        set_active_telemetry,
    )
    from app.routers.messages import get_message_service
    from app.schemas.agent_outputs import (
        CoachingAgentResponse,
        CoachingMode,
        CoachingSuggestionOutput,
        EscalationRiskOutput,
        KnowledgeRecommendationOutput,
        ReplyEvaluationOutput,
        TurnAnalysis,
    )
    from app.services.agent_errors import agent_failure_http_exception
    from app.services.message_service import MessageService

router = APIRouter(tags=["Coaching & Response Suggestion"])


class CoachingRunRequest(BaseModel):
    mode: CoachingMode
    customer_message: str = Field(min_length=1)
    turn_analysis: TurnAnalysis
    knowledge_recommendation: KnowledgeRecommendationOutput
    actual_reply: Optional[str] = None
    product_name: str = "Product"
    product_context: str = ""
    persona: str = "Standard"
    conversation_summary: str = ""
    conversation_history: List[Dict[str, Any]] = Field(default_factory=list)
    evaluated_message_id: Optional[str] = None

    @field_validator("customer_message", mode="after")
    @classmethod
    def validate_customer_message(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("customer_message cannot be empty")
        return v.strip()


class SessionSuggestRequest(BaseModel):
    customer_message: Optional[str] = None
    turn_analysis: Optional[TurnAnalysis] = None
    knowledge_recommendation: Optional[KnowledgeRecommendationOutput] = None


class SessionEvaluateRequest(BaseModel):
    actual_reply: str = Field(min_length=1)
    customer_message: Optional[str] = None
    evaluated_message_id: Optional[str] = None
    turn_analysis: Optional[TurnAnalysis] = None
    knowledge_recommendation: Optional[KnowledgeRecommendationOutput] = None

    @field_validator("actual_reply", mode="after")
    @classmethod
    def validate_actual_reply(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("actual_reply cannot be empty")
        return v.strip()


@router.post(
    "/coaching/run",
    status_code=status.HTTP_200_OK,
    response_model=CoachingAgentResponse,
    summary="Run Coaching & Response Suggestion Agent in Suggestion or Evaluation mode",
)
def run_coaching_agent(payload: CoachingRunRequest) -> CoachingAgentResponse:
    if payload.mode == "evaluation" and (not payload.actual_reply or not payload.actual_reply.strip()):
        raise HTTPException(
            status_code=422,
            detail="actual_reply is required when mode='evaluation'",
        )
    agent = CoachingResponseSuggestionAgent()
    session_ctx = {
        "product_name": payload.product_name,
        "product_context": payload.product_context,
        "persona": payload.persona,
        "conversation_summary": payload.conversation_summary,
    }
    try:
        return agent.run(
            mode=payload.mode,
            session=session_ctx,
            customer_message=payload.customer_message,
            turn_analysis=payload.turn_analysis,
            knowledge_recommendation=payload.knowledge_recommendation,
            actual_reply=payload.actual_reply,
            history=payload.conversation_history,
            conversation_summary=payload.conversation_summary,
            evaluated_message_id=payload.evaluated_message_id,
        )
    except Exception as exc:
        raise agent_failure_http_exception(
            "Coaching & Response Suggestion Agent failed; please retry",
            exc,
        ) from exc


@router.post(
    "/sessions/{session_id}/coaching/suggest",
    status_code=status.HTTP_200_OK,
    response_model=CoachingSuggestionOutput,
    summary="Generate a grounded customer reply and coaching tip for the latest customer turn",
)
def suggest_for_session(
    session_id: str,
    payload: Optional[SessionSuggestRequest] = None,
    service: MessageService = Depends(get_message_service),
) -> CoachingSuggestionOutput:
    session = service.session_repo.get_session(session_id)
    if not session:
        raise HTTPException(status_code=404, detail=f"Session '{session_id}' not found")

    messages = service.message_repo.get_messages_for_session(session_id)
    latest_customer = next(
        (m for m in reversed(messages) if str(m.get("sender", "")).lower() == "customer"),
        None,
    )
    customer_text = (
        payload.customer_message.strip()
        if payload and payload.customer_message and payload.customer_message.strip()
        else (str(latest_customer.get("message_text", "")) if latest_customer else str(session.get("customer_scenario", "")))
    )
    if not customer_text:
        raise HTTPException(status_code=409, detail="No customer message available for coaching suggestion")

    turn_rows = service.turn_service.turn_output_repo.list_for_session(session_id)
    latest_row = turn_rows[-1] if turn_rows else None
    turn_analysis = (
        payload.turn_analysis
        if payload and payload.turn_analysis is not None
        else (latest_row["turn_analysis"] if latest_row else None)
    )
    knowledge = (
        payload.knowledge_recommendation
        if payload and payload.knowledge_recommendation is not None
        else (latest_row["knowledge_recommendation"] if latest_row else None)
    )
    if turn_analysis is None or knowledge is None:
        raise HTTPException(
            status_code=409,
            detail="Stage 1 Intent & Sentiment and Knowledge Recommendation outputs are required before generating suggestions",
        )

    try:
        return service.turn_service.coaching_agent.suggest(
            session=session,
            customer_message=customer_text,
            turn_analysis=turn_analysis,
            knowledge_recommendation=knowledge,
            history=messages,
            conversation_summary=SharedMemoryManager.as_prompt_summary(
                str(session.get("conversation_summary") or "")
            ),
        )
    except Exception as exc:
        raise agent_failure_http_exception(
            "Coaching suggestion generation failed; please retry",
            exc,
            session_id=session_id,
        ) from exc


@router.post(
    "/sessions/{session_id}/coaching/evaluate",
    status_code=status.HTTP_200_OK,
    response_model=ReplyEvaluationOutput,
    summary="Evaluate an agent reply on Tone, Empathy, Clarity, and Accuracy (1-5)",
)
def evaluate_for_session(
    session_id: str,
    payload: SessionEvaluateRequest,
    service: MessageService = Depends(get_message_service),
) -> ReplyEvaluationOutput:
    session = service.session_repo.get_session(session_id)
    if not session:
        raise HTTPException(status_code=404, detail=f"Session '{session_id}' not found")

    messages = service.message_repo.get_messages_for_session(session_id)
    latest_customer = next(
        (m for m in reversed(messages) if str(m.get("sender", "")).lower() == "customer"),
        None,
    )
    customer_text = (
        payload.customer_message.strip()
        if payload.customer_message and payload.customer_message.strip()
        else (str(latest_customer.get("message_text", "")) if latest_customer else str(session.get("customer_scenario", "")))
    )
    turn_rows = service.turn_service.turn_output_repo.list_for_session(session_id)
    latest_row = turn_rows[-1] if turn_rows else None
    turn_analysis = (
        payload.turn_analysis
        if payload.turn_analysis is not None
        else (latest_row["turn_analysis"] if latest_row else None)
    )
    knowledge = (
        payload.knowledge_recommendation
        if payload.knowledge_recommendation is not None
        else (latest_row["knowledge_recommendation"] if latest_row else None)
    )
    if turn_analysis is None or knowledge is None:
        raise HTTPException(
            status_code=409,
            detail="Stage 1 Intent & Sentiment and Knowledge Recommendation outputs are required before evaluating replies",
        )

    try:
        collector = TurnTelemetryCollector()
        tok = set_active_telemetry(collector)
        try:
            evaluation = service.turn_service.coaching_agent.evaluate(
                session=session,
                customer_message=customer_text,
                actual_reply=payload.actual_reply,
                turn_analysis=turn_analysis,
                knowledge_recommendation=knowledge,
                history=messages,
                conversation_summary=SharedMemoryManager.as_prompt_summary(
                    str(session.get("conversation_summary") or "")
                ),
                evaluated_message_id=payload.evaluated_message_id,
            )
            eval_metrics = collector.get_agent("reply_evaluation")
            if eval_metrics is not None and evaluation.token_usage is None:
                evaluation = evaluation.model_copy(update={"token_usage": eval_metrics})
        finally:
            reset_active_telemetry(tok)
        if latest_row and latest_row.get("message_id"):
            service.turn_service.turn_output_repo.attach_reply_evaluation(
                str(latest_row["message_id"]),
                evaluation.model_dump(mode="json"),
            )
        return evaluation
    except Exception as exc:
        raise agent_failure_http_exception(
            "Reply evaluation failed; please retry",
            exc,
            session_id=session_id,
        ) from exc


class EscalationRiskAssessRequest(BaseModel):
    customer_message: str = Field(min_length=1)
    turn_analysis: TurnAnalysis
    knowledge_recommendation: KnowledgeRecommendationOutput
    product_name: str = "Product"
    product_context: str = ""
    persona: str = "Standard"
    conversation_summary: str = ""
    conversation_history: List[Dict[str, Any]] = Field(default_factory=list)
    prior_turn_outputs: List[Dict[str, Any]] = Field(default_factory=list)
    reply_evaluations: List[Dict[str, Any]] = Field(default_factory=list)
    threshold: Optional[int] = Field(default=None, ge=0, le=100)


@router.post(
    "/escalation-risk/assess",
    status_code=status.HTTP_200_OK,
    response_model=EscalationRiskOutput,
    summary="Assess customer escalation risk (0-100) combining rule signals and LLM reasoning",
)
def assess_escalation_risk(payload: EscalationRiskAssessRequest) -> EscalationRiskOutput:
    agent = EscalationRiskMonitorAgent(threshold=payload.threshold)
    session_ctx = {
        "product_name": payload.product_name,
        "product_context": payload.product_context,
        "persona": payload.persona,
        "conversation_summary": payload.conversation_summary,
    }
    try:
        return agent.assess(
            session=session_ctx,
            customer_message=payload.customer_message,
            turn_analysis=payload.turn_analysis,
            knowledge_recommendation=payload.knowledge_recommendation,
            history=payload.conversation_history,
            prior_turn_outputs=payload.prior_turn_outputs,
            reply_evaluations=payload.reply_evaluations,
            conversation_summary=payload.conversation_summary,
        )
    except Exception as exc:
        raise agent_failure_http_exception(
            "Escalation risk assessment failed; please retry",
            exc,
        ) from exc


@router.post(
    "/sessions/{session_id}/escalation-risk",
    status_code=status.HTTP_200_OK,
    response_model=EscalationRiskOutput,
    summary="Re-assess escalation risk for the latest turn of a session",
)
def assess_session_escalation_risk(
    session_id: str,
    service: MessageService = Depends(get_message_service),
) -> EscalationRiskOutput:
    session = service.session_repo.get_session(session_id)
    if not session:
        raise HTTPException(status_code=404, detail=f"Session '{session_id}' not found")

    messages = service.message_repo.get_messages_for_session(session_id)
    turn_rows = service.turn_service.turn_output_repo.list_for_session(session_id)
    if not turn_rows:
        raise HTTPException(
            status_code=409,
            detail="No analyzed customer turns exist yet for this session",
        )
    latest_row = turn_rows[-1]
    prior_rows = turn_rows[:-1]
    latest_customer = next(
        (m for m in reversed(messages) if str(m.get("sender", "")).lower() == "customer"),
        None,
    )
    customer_text = (
        str(latest_customer.get("message_text", ""))
        if latest_customer
        else str(session.get("customer_scenario", ""))
    )
    try:
        return service.turn_service.risk_monitor_agent.assess(
            session=session,
            customer_message=customer_text,
            turn_analysis=latest_row["turn_analysis"],
            knowledge_recommendation=latest_row["knowledge_recommendation"],
            history=messages,
            prior_turn_outputs=prior_rows,
            conversation_summary=SharedMemoryManager.as_prompt_summary(
                str(session.get("conversation_summary") or "")
            ),
        )
    except Exception as exc:
        raise agent_failure_http_exception(
            "Escalation risk assessment failed; please retry",
            exc,
            session_id=session_id,
        ) from exc


@router.get(
    "/sessions/{session_id}/token-metrics",
    status_code=status.HTTP_200_OK,
    summary="Return per-turn and session-wide LLM token, cost, and savings telemetry",
)
def get_session_token_metrics(
    session_id: str,
    service: MessageService = Depends(get_message_service),
) -> Dict[str, Any]:
    session = service.session_repo.get_session(session_id)
    if not session:
        raise HTTPException(status_code=404, detail=f"Session '{session_id}' not found")

    turn_outputs = service.turn_service.list_turn_outputs(session_id)
    turns: List[Dict[str, Any]] = []
    total_in = 0
    total_out = 0
    total_base = 0
    total_saved = 0
    total_cost = 0.0
    total_base_cost = 0.0

    for out in turn_outputs:
        usage = out.token_usage
        eval_usage = out.reply_evaluation.token_usage if out.reply_evaluation else None
        if usage is None and eval_usage is None:
            continue
        turn_in = usage.total_input_tokens if usage else 0
        turn_out = usage.total_output_tokens if usage else 0
        turn_base = usage.baseline_input_tokens if usage else 0
        turn_saved = usage.tokens_saved if usage else 0
        turn_cost = usage.estimated_cost_usd if usage else 0.0
        turn_base_cost = usage.baseline_cost_usd if usage else 0.0
        if eval_usage is not None and (usage is None or "reply_evaluation" not in usage.agents):
            turn_in += eval_usage.input_tokens
            turn_out += eval_usage.output_tokens
            turn_base += eval_usage.baseline_input_tokens
            turn_saved += eval_usage.tokens_saved
            turn_cost += eval_usage.estimated_cost_usd
            turn_base_cost += eval_usage.baseline_cost_usd

        total_in += turn_in
        total_out += turn_out
        total_base += turn_base
        total_saved += turn_saved
        total_cost += turn_cost
        total_base_cost += turn_base_cost
        turns.append({
            "turn_number": out.turn_number,
            "message_id": out.message_id,
            "token_usage": usage.model_dump(mode="json") if usage else None,
            "reply_evaluation_token_usage": eval_usage.model_dump(mode="json") if eval_usage else None,
        })

    savings_pct = round((total_saved / total_base) * 100.0, 2) if total_base > 0 else 0.0
    return {
        "session_id": session_id,
        "turns_tracked": len(turns),
        "total_input_tokens": total_in,
        "total_output_tokens": total_out,
        "total_tokens": total_in + total_out,
        "baseline_input_tokens": total_base,
        "tokens_saved": total_saved,
        "savings_pct": savings_pct,
        "estimated_cost_usd": round(total_cost, 8),
        "baseline_cost_usd": round(total_base_cost, 8),
        "cost_saved_usd": round(max(0.0, total_base_cost - total_cost), 8),
        "turns": turns,
    }
