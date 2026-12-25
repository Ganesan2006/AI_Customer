from typing import Literal, Optional

from pydantic import BaseModel, Field, model_validator


CustomerEmotion = Literal["calm", "confused", "worried", "frustrated", "angry", "satisfied"]
ConversationState = Literal["continuing", "resolved", "escalated", "abandoned"]
SatisfactionTrend = Literal["improving", "stable", "declining"]
CoachingMode = Literal["suggestion", "evaluation"]
EscalationRiskLevel = Literal["low", "medium", "high", "critical"]
EscalationAlertState = Literal["none", "triggered", "suppressed", "cleared"]
EvaluationDimension = Literal["tone", "empathy", "clarity", "accuracy", "policy_grounding"]
IssueSeverity = Literal["low", "medium", "high"]
AgentRunState = Literal["completed", "fallback", "failed"]


class AgentExecutionStatus(BaseModel):
    status: AgentRunState = "completed"
    error: Optional[str] = None
    latency_ms: Optional[int] = Field(default=None, ge=0)


class SharedConversationMemory(BaseModel):
    summary: str = ""
    summary_through_message_id: Optional[str] = None
    unresolved_issues: list[str] = Field(default_factory=list)
    customer_commitments: list[str] = Field(default_factory=list)
    escalation_history: list[str] = Field(default_factory=list)
    last_updated_turn: int = Field(default=0, ge=0)


class AgentTokenMetrics(BaseModel):
    agent_name: str
    model_used: str = ""
    routing_tier: str = "standard"
    input_tokens: int = Field(default=0, ge=0)
    output_tokens: int = Field(default=0, ge=0)
    total_tokens: int = Field(default=0, ge=0)
    baseline_input_tokens: int = Field(default=0, ge=0)
    tokens_saved: int = Field(default=0, ge=0)
    estimated_cost_usd: float = Field(default=0.0, ge=0.0)
    baseline_cost_usd: float = Field(default=0.0, ge=0.0)
    cost_saved_usd: float = Field(default=0.0, ge=0.0)
    latency_ms: int = Field(default=0, ge=0)
    budget_allocated: Optional[int] = Field(default=None, ge=0)
    max_output_tokens: Optional[int] = Field(default=None, ge=0)
    budget_truncated: bool = False
    optimization_fallback_used: bool = False


class TurnTokenTelemetry(BaseModel):
    optimization_enabled: bool = True
    total_input_tokens: int = Field(default=0, ge=0)
    total_output_tokens: int = Field(default=0, ge=0)
    total_tokens: int = Field(default=0, ge=0)
    baseline_input_tokens: int = Field(default=0, ge=0)
    tokens_saved: int = Field(default=0, ge=0)
    savings_pct: float = Field(default=0.0, ge=0.0, le=100.0)
    estimated_cost_usd: float = Field(default=0.0, ge=0.0)
    baseline_cost_usd: float = Field(default=0.0, ge=0.0)
    cost_saved_usd: float = Field(default=0.0, ge=0.0)
    rag_tokens_before: int = Field(default=0, ge=0)
    rag_tokens_after: int = Field(default=0, ge=0)
    rag_tokens_saved: int = Field(default=0, ge=0)
    agents: dict[str, AgentTokenMetrics] = Field(default_factory=dict)


def classify_escalation_risk_level(score: int) -> EscalationRiskLevel:
    """Classify 0-100 risk score into Low (0-39), Medium (40-69), High (70-89), Critical (90-100)."""
    if score >= 90:
        return "critical"
    if score >= 70:
        return "high"
    if score >= 40:
        return "medium"
    return "low"
CustomerIntent = Literal[
    "billing_issue",
    "refund_request",
    "refund_status",
    "delivery_delay",
    "technical_problem",
    "account_access",
    "cancellation",
    "complaint",
    "general_inquiry",
    "other",
]


class CustomerSimulationOutput(BaseModel):
    customer_message: str = Field(min_length=1)
    turn_number: int = Field(ge=1)
    current_emotion: CustomerEmotion
    conversation_state: ConversationState


class TurnAnalysis(BaseModel):
    intent: CustomerIntent
    emotion: CustomerEmotion
    frustration_level: int = Field(ge=0, le=10)
    satisfaction_trend: SatisfactionTrend
    confidence: float = Field(ge=0.0, le=1.0)
    reasoning: str = Field(min_length=1)


class RecommendationSelection(BaseModel):
    chunk_id: str
    type: str
    reason: str = Field(min_length=1)


class KnowledgeSelection(BaseModel):
    summary: str = ""
    no_relevant_result: bool
    recommendations: list[RecommendationSelection] = Field(default_factory=list)


class Recommendation(BaseModel):
    chunk_id: str
    title: str
    source: str
    section: str = ""
    snippet: str
    relevance_score: float = Field(ge=0.0, le=1.0)
    type: str
    reason: str


class KnowledgeRecommendationOutput(BaseModel):
    query_used: str
    recommendations: list[Recommendation] = Field(default_factory=list)
    no_relevant_result: bool
    summary: str = ""


class CoachingSuggestionOutput(BaseModel):
    mode: Literal["suggestion"] = "suggestion"
    suggested_reply: str = Field(min_length=1)
    alternative_reply: str = Field(min_length=1)
    suggested_replies: list[str] = Field(default_factory=list)
    coaching_tip: str = Field(min_length=1)
    improvement_recommendations: list[str] = Field(default_factory=list)
    grounding_citations: list[str] = Field(default_factory=list)
    grounded_chunk_ids: list[str] = Field(default_factory=list)
    is_grounded: bool = True
    knowledge_gaps: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _populate_suggested_replies(self) -> "CoachingSuggestionOutput":
        if not self.suggested_replies:
            replies = [self.suggested_reply]
            if self.alternative_reply and self.alternative_reply != self.suggested_reply:
                replies.append(self.alternative_reply)
            self.suggested_replies = replies
        return self


class EvaluationScores(BaseModel):
    tone: int = Field(ge=1, le=5)
    empathy: int = Field(ge=1, le=5)
    clarity: int = Field(ge=1, le=5)
    accuracy: int = Field(ge=1, le=5)
    overall: float = Field(ge=1.0, le=5.0)

    @model_validator(mode="after")
    def _compute_overall(self) -> "EvaluationScores":
        self.overall = round((self.tone + self.empathy + self.clarity + self.accuracy) / 4.0, 2)
        return self


class EvaluationIssue(BaseModel):
    dimension: EvaluationDimension
    severity: IssueSeverity
    description: str = Field(min_length=1)
    evidence: str = ""


class ReplyEvaluationOutput(BaseModel):
    mode: Literal["evaluation"] = "evaluation"
    evaluated_message_id: Optional[str] = None
    actual_reply: str = Field(min_length=1)
    evaluation_scores: EvaluationScores
    issues: list[EvaluationIssue] = Field(default_factory=list)
    improvement_recommendations: list[str] = Field(default_factory=list)
    coaching_tip: str = Field(min_length=1)
    suggested_replies: list[str] = Field(default_factory=list)
    grounding_citations: list[str] = Field(default_factory=list)
    invented_claims_detected: bool = False
    evaluation_status: Optional[AgentExecutionStatus] = None
    token_usage: Optional[AgentTokenMetrics] = None


class CoachingAgentResponse(BaseModel):
    mode: CoachingMode
    suggested_replies: list[str] = Field(default_factory=list)
    suggested_reply: Optional[str] = None
    alternative_reply: Optional[str] = None
    coaching_tip: str = Field(min_length=1)
    evaluation_scores: Optional[EvaluationScores] = None
    issues: list[EvaluationIssue] = Field(default_factory=list)
    improvement_recommendations: list[str] = Field(default_factory=list)
    grounding_citations: list[str] = Field(default_factory=list)
    grounded_chunk_ids: list[str] = Field(default_factory=list)
    is_grounded: bool = True
    invented_claims_detected: bool = False
    knowledge_gaps: list[str] = Field(default_factory=list)
    suggestion: Optional[CoachingSuggestionOutput] = None
    evaluation: Optional[ReplyEvaluationOutput] = None


class EscalationRiskLLMOutput(BaseModel):
    llm_score: int = Field(ge=0, le=100)
    reasoning: str = Field(min_length=1)
    contributing_signals: list[str] = Field(default_factory=list)
    recommended_strategies: list[str] = Field(default_factory=list)


class EscalationRiskOutput(BaseModel):
    risk_score: int = Field(ge=0, le=100)
    rule_score: Optional[int] = Field(default=None, ge=0, le=100)
    llm_score: Optional[int] = Field(default=None, ge=0, le=100)
    risk_level: EscalationRiskLevel
    reasoning: str = Field(min_length=1)
    contributing_signals: list[str] = Field(default_factory=list)
    recommended_strategies: list[str] = Field(default_factory=list)
    alert: bool = False
    alert_suppressed: bool = False
    alert_state: EscalationAlertState = "none"
    threshold: int = Field(default=70, ge=0, le=100)
    repeated_request_detected: bool = False
    sentiment_trend_snapshot: str = "stable"
    evaluation_impact_summary: str = ""
    triggers: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _sync_risk_fields(self) -> "EscalationRiskOutput":
        self.risk_level = classify_escalation_risk_level(self.risk_score)
        if self.contributing_signals and not self.triggers:
            self.triggers = list(self.contributing_signals)
        elif self.triggers and not self.contributing_signals:
            self.contributing_signals = list(self.triggers)
        return self


class TurnOutput(BaseModel):
    message_id: str
    turn_number: int = Field(ge=1)
    customer_simulation: Optional[CustomerSimulationOutput] = None
    turn_analysis: TurnAnalysis
    knowledge_recommendation: KnowledgeRecommendationOutput
    coaching_suggestion: Optional[CoachingSuggestionOutput] = None
    escalation_risk: Optional[EscalationRiskOutput] = None
    reply_evaluation: Optional[ReplyEvaluationOutput] = None
    agent_statuses: dict[str, AgentExecutionStatus] = Field(default_factory=dict)
    token_usage: Optional[TurnTokenTelemetry] = None
    shared_memory: Optional[SharedConversationMemory] = None
