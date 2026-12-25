import json
import re
from typing import Any, List, Optional
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import PydanticOutputParser

from backend.app.schemas.agent_outputs import (
    CoachingSuggestionOutput,
    CustomerSimulationOutput,
    EscalationRiskLLMOutput,
    KnowledgeRecommendationOutput,
    KnowledgeSelection,
    ReplyEvaluationOutput,
    TurnAnalysis,
)
from backend.app.schemas.report import CoachingReportCreate


def _get_field(obj: Any, key: str, default: Any = "") -> Any:
    """Helper to extract a field from a dict or object attribute."""
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def extract_json_from_response(text: str) -> str:
    """
    Extracts raw JSON string from an LLM response.
    Handles reasoning blocks (<think>...</think>), markdown code fences, and
    bare JSON surrounded by explanatory text.
    """
    if not text:
        return ""
    text = re.sub(r"<think>[\s\S]*?</think>", "", text, flags=re.IGNORECASE).strip()
    
    # 1. Match code fence ```json ... ``` or ``` ... ```
    fence_match = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", text, re.IGNORECASE)
    if fence_match:
        return fence_match.group(1).strip()
    
    # 2. Match outer curly braces {...}
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        return text[start : end + 1].strip()
    
    return text


def format_conversation_history(messages: Optional[List[Any]]) -> str:
    """Formats a list of message objects or dicts into a readable transcript."""
    if not messages:
        return "(No prior conversation messages. This is the customer's opening message.)"
    
    lines = []
    for msg in messages:
        sender = _get_field(msg, "sender") or _get_field(msg, "role", "unknown")
        text = _get_field(msg, "message_text") or _get_field(msg, "text") or _get_field(msg, "content", "")
        role_label = "Customer" if sender.lower() == "customer" else "Employee"
        lines.append(f"[{role_label}]: {text}")
    
    return "\n".join(lines)


def format_rag_context(rag_chunks: Optional[List[Any]]) -> str:
    """Formats retrieved RAG chunks into structured documentation context."""
    if not rag_chunks:
        return "(No relevant knowledge base documentation retrieved for this turn.)"
    
    formatted = []
    for idx, chunk in enumerate(rag_chunks, start=1):
        source = _get_field(chunk, "source", "knowledge_base")
        score = _get_field(chunk, "score", 0.0)
        try:
            score_val = float(score)
        except (ValueError, TypeError):
            score_val = 0.0
        content = _get_field(chunk, "content") or _get_field(chunk, "snippet", "")
        formatted.append(f"Document {idx} [Source: {source} | Score: {score_val:.2f}]:\n{content}")
    
    return "\n\n".join(formatted)


def get_turn_guidance(persona: Optional[str], emotional_progression: Optional[str], turn_number: int) -> str:
    """Describes the configured emotional path without overriding conversation evidence."""
    prog = (emotional_progression or "stable").lower()
    p = (persona or "Standard").capitalize()

    if prog == "escalating_to_calm":
        return "Start upset, then calm only when the representative's actions credibly resolve the issue."
    elif prog == "calm_to_frustrated":
        return "Start calm and become more frustrated only when the issue remains unresolved or support repeats failed steps."
    else:  # stable or default
        if p == "Angry":
            return "Maintain a firm, demanding, and indignant tone. Insist on prompt resolution."
        elif p == "Impatient":
            return "Keep answers brief, concise, and hurried. Push for quick answers without long diagnostics."
        elif p == "Confused":
            return "Express uncertainty, confusion about technical steps, and ask for simple step-by-step guidance."
        elif p == "Patient":
            return "Be courteous, polite, and cooperative. Follow suggestions step by step with thanks."
        else:
            return "Be straightforward, reasonable, and clear about your needs."


def format_turn_analysis(turn_analysis: Any) -> str:
    """Formats Intent & Sentiment Agent output for downstream Stage 2 prompts."""
    if not turn_analysis:
        return "(No Intent & Sentiment analysis available.)"
    if hasattr(turn_analysis, "model_dump"):
        data = turn_analysis.model_dump()
    elif isinstance(turn_analysis, dict):
        data = turn_analysis
    else:
        data = {
            "intent": getattr(turn_analysis, "intent", "other"),
            "emotion": getattr(turn_analysis, "emotion", "calm"),
            "frustration_level": getattr(turn_analysis, "frustration_level", 0),
            "satisfaction_trend": getattr(turn_analysis, "satisfaction_trend", "stable"),
            "confidence": getattr(turn_analysis, "confidence", 0.0),
            "reasoning": getattr(turn_analysis, "reasoning", ""),
        }
    return json.dumps(data, ensure_ascii=False)


def format_knowledge_recommendations(knowledge: Any) -> str:
    """Formats Knowledge Recommendation Agent output for grounded Stage 2 prompts."""
    if not knowledge:
        return json.dumps(
            {
                "query_used": "",
                "no_relevant_result": True,
                "summary": "",
                "recommendations": [],
            },
            ensure_ascii=False,
        )
    if hasattr(knowledge, "model_dump"):
        data = knowledge.model_dump()
    elif isinstance(knowledge, dict):
        data = dict(knowledge)
    else:
        data = {
            "query_used": getattr(knowledge, "query_used", ""),
            "no_relevant_result": getattr(knowledge, "no_relevant_result", True),
            "summary": getattr(knowledge, "summary", ""),
            "recommendations": getattr(knowledge, "recommendations", []),
        }
    return json.dumps(data, ensure_ascii=False)


# Parsers
customer_simulation_parser = PydanticOutputParser(pydantic_object=CustomerSimulationOutput)
turn_analysis_parser = PydanticOutputParser(pydantic_object=TurnAnalysis)
knowledge_selection_parser = PydanticOutputParser(pydantic_object=KnowledgeSelection)
coaching_suggestion_parser = PydanticOutputParser(pydantic_object=CoachingSuggestionOutput)
reply_evaluation_parser = PydanticOutputParser(pydantic_object=ReplyEvaluationOutput)
escalation_risk_parser = PydanticOutputParser(pydantic_object=EscalationRiskLLMOutput)
coaching_report_parser = PydanticOutputParser(pydantic_object=CoachingReportCreate)

_FORMAT_INSTRUCTIONS_CACHE: dict[str, str] = {}
_COMPACT_SCHEMA_INSTRUCTIONS: dict[str, str] = {
    "turn_analysis": (
        'JSON object: {"intent":str,"emotion":str,"frustration_level":int(0-10),'
        '"satisfaction_trend":str,"confidence":float(0-1),"reasoning":str}'
    ),
    "knowledge_selection": (
        'JSON object: {"summary":str,"no_relevant_result":bool,'
        '"recommendations":[{"chunk_id":str,"type":str,"reason":str}]}'
    ),
    "coaching_suggestion": (
        'JSON object: {"mode":"suggestion","suggested_reply":str,"alternative_reply":str,'
        '"coaching_tip":str,"improvement_recommendations":[str],"grounded_chunk_ids":[str],'
        '"grounding_citations":[str],"knowledge_gaps":[str]}'
    ),
    "reply_evaluation": (
        'JSON object: {"mode":"evaluation","actual_reply":str,'
        '"evaluation_scores":{"tone":int(1-5),"empathy":int(1-5),"clarity":int(1-5),"accuracy":int(1-5),"overall":float(1-5)},'
        '"issues":[{"dimension":"tone|empathy|clarity|accuracy|policy_grounding","severity":"low|medium|high","description":str,"evidence":str}],'
        '"improvement_recommendations":[str],"coaching_tip":str,"suggested_replies":[str],'
        '"grounding_citations":[str],"invented_claims_detected":bool}'
    ),
    "escalation_risk": (
        'JSON object: {"llm_score":int(0-100),"reasoning":str,'
        '"contributing_signals":[str],"recommended_strategies":[str]}'
    ),
}


def get_cached_format_instructions(
    key: str,
    parser: PydanticOutputParser,
    *,
    compact: bool = False,
) -> str:
    """Cache Pydantic format instructions (or compact schema signatures when token optimization is active)."""
    if compact and key in _COMPACT_SCHEMA_INSTRUCTIONS:
        return _COMPACT_SCHEMA_INSTRUCTIONS[key]
    cached = _FORMAT_INSTRUCTIONS_CACHE.get(key)
    if cached is None:
        cached = parser.get_format_instructions()
        _FORMAT_INSTRUCTIONS_CACHE[key] = cached
    return cached


# Customer Simulator Prompt
SIMULATOR_PROMPT = ChatPromptTemplate.from_messages([
    ("system", (
        "You are a customer communicating with a customer support representative.\n"
        "Roleplay strictly as the customer with the assigned persona, scenario, and emotional progression.\n"
        "Stay completely in character. Do NOT explain that you are an AI or simulator.\n"
        "Respond naturally as a human customer would in a live chat interaction.\n"
        "Set current_emotion from calm, confused, worried, frustrated, angry, satisfied.\n"
        "Set conversation_state from continuing, resolved, escalated, abandoned.\n"
        "React to the employee's latest response and whether it actually fixes the issue. If the problem remains "
        "unresolved, repeated, or delayed, let frustration rise naturally over turns; if a credible fix is confirmed, "
        "let the customer calm down or become satisfied. Never claim resolution without customer-visible evidence.\n"
        "Return only JSON matching the supplied schema.\n\n"
        "Persona Definitions:\n"
        "- Patient: Polite, cooperative, willing to try troubleshooting steps, appreciative of help.\n"
        "- Impatient: Hurried, curt, avoids lengthy diagnostics, wants an immediate fix or replacement.\n"
        "- Confused: Non-technical, overwhelmed by jargon, misinterprets technical terms, asks for clarification.\n"
        "- Angry: Highly frustrated, upset about defects or poor quality, demands immediate action or compensation.\n"
        "- Standard: Reasonable, balanced, direct, polite everyday consumer."
    )),
    ("user", (
        "### Customer Profile:\n"
        "- Product: {product_name}\n"
        "- Scenario: {customer_scenario}\n"
        "- Persona: {persona}\n"
        "- Progression: {emotional_progression}\n"
        "- Current Turn: {turn_number}\n"
        "- Emotional Posture: {turn_guidance}\n\n"
        "### Conversation Memory:\n{conversation_summary}\n\n"
        "### Conversation History:\n"
        "{conversation_history}\n\n"
        "Write the customer's next reply to the representative's latest message. If there is no prior message, open the conversation by describing the issue from the scenario.\n"
        "Use the conversation memory and recent transcript. The turn_number must exactly match the supplied value.\n"
        "Schema instructions: {format_instructions}"
    )),
])


TURN_ANALYSIS_PROMPT = ChatPromptTemplate.from_messages([
    ("system", (
        "You are the internal intent and sentiment analysis agent for a customer support conversation. "
        "Classify the latest customer message using the recent transcript and conversation memory. "
        "Do not infer satisfaction from the employee's intent; use the customer's expressed response. "
        "Return only valid JSON matching the schema."
    )),
    ("user", (
        "Product: {product_name}\nProduct details: {product_context}\n"
        "Customer message: {customer_message}\nConversation memory: {conversation_summary}\n"
        "Recent transcript:\n{conversation_history}\n\n"
        "Use intent values: billing_issue, refund_request, refund_status, delivery_delay, technical_problem, "
        "account_access, cancellation, complaint, general_inquiry, other.\n"
        "Use emotion values: calm, confused, worried, frustrated, angry, satisfied.\n"
        "Frustration scale: 0-2 calm, 3-4 mildly annoyed, 5-6 clearly frustrated, "
        "7-8 very frustrated, 9-10 likely to leave or escalate.\n"
        "Satisfaction trend is relative to earlier customer turns: improving, stable, or declining; use stable when no earlier customer turn exists.\n"
        "Schema instructions: {format_instructions}"
    )),
])


KNOWLEDGE_QUERY_PROMPT = ChatPromptTemplate.from_messages([
    ("system", (
        "Rewrite a customer support message as a concise knowledge-base search query. "
        "Use the product, product details, conversation memory, and latest customer message. "
        "Preserve exact issue details, order dates, model names, error codes, and requested outcomes. "
        "Return only the query text, with no explanation."
    )),
    ("user", (
        "Product: {product_name}\nProduct details: {product_context}\n"
        "Conversation memory: {conversation_summary}\nRecent transcript:\n{conversation_history}\n"
        "Latest customer message: {customer_message}"
    )),
])


KNOWLEDGE_SELECTION_PROMPT = ChatPromptTemplate.from_messages([
    ("system", (
        "You are the knowledge recommendation agent. Select only chunks that directly answer or guide the "
        "customer's current issue. Every recommendation must refer to an exact chunk_id from the supplied list. "
        "Do not invent policies, sections, facts, sources, or IDs. If no chunk is relevant, set "
        "no_relevant_result=true and return no recommendations. Write a short summary grounded only in chunks, "
        "with inline citations in the exact form [source#chunk_id]. Use recommendation types policy, "
        "troubleshooting, product_guide, faq, or other. Return only JSON matching the schema."
    )),
    ("user", (
        "Search query: {query_used}\nProduct: {product_name}\n"
        "Conversation memory: {conversation_summary}\nCustomer message: {customer_message}\n"
        "Retrieved chunks:\n{chunks}\n\nSchema instructions: {format_instructions}"
    )),
])


HISTORY_SUMMARY_PROMPT = ChatPromptTemplate.from_messages([
    ("system", (
        "Compress customer support history into durable context for future turns. Preserve the customer's "
        "issue, product, order/date details, steps tried and outcomes, promises made, unresolved questions, "
        "emotion changes, and whether the problem was resolved. Do not add facts. Keep the summary under "
        "180 words and return only the summary."
    )),
    ("user", (
        "Existing conversation memory:\n{existing_summary}\n\n"
        "Older messages to incorporate:\n{older_history}"
    )),
])


# Stage 2 Agent 1: Coaching & Response Suggestion (Suggestion Mode)
COACHING_SUGGESTION_PROMPT = ChatPromptTemplate.from_messages([
    ("system", (
        "You are the real-time Coaching & Response Suggestion Agent (Suggestion Mode) for a customer support representative.\n"
        "Your job is to generate:\n"
        "1. `suggested_reply`: a clear, empathetic, customer-ready reply.\n"
        "2. `alternative_reply`: a distinct second grounded option (e.g., shorter or a clarifying-first angle).\n"
        "3. `coaching_tip`: an actionable, concise tip guiding the support agent on tone, empathy, and next steps.\n"
        "4. `improvement_recommendations`: 1-3 specific, practical coaching bullets for handling this turn.\n\n"
        "STRICT GROUNDING RULES (CRITICAL):\n"
        "- Every policy, warranty rule, refund/replacement promise, troubleshooting step, product spec, price, or timeline "
        "(hours, days, business days, SLAs) in `suggested_reply` and `alternative_reply` MUST come directly from the supplied "
        "`Knowledge Recommendation` chunks or explicit `Product details`.\n"
        "- NEVER invent, guess, or assume policies, timelines, SLAs, fees, discounts, or technical steps not present in the retrieved knowledge.\n"
        "- If `no_relevant_result` is true OR the retrieved chunks do not cover part of the customer's question, acknowledge the "
        "customer's emotion empathetically, ask for relevant clarifying details (such as order ID or symptoms) or state that you will "
        "verify/check the exact policy/status, and list what is missing in `knowledge_gaps`.\n"
        "- Calibrate empathy and tone to the customer's `emotion` and `frustration_level` (0-10) from the Intent & Sentiment Analysis.\n"
        "- Populate `grounded_chunk_ids` using ONLY exact `chunk_id` values from `recommendations`, and `grounding_citations` in the "
        "exact form `[source#chunk_id]`.\n"
        "- Set `mode` to \"suggestion\" and return ONLY valid JSON matching the schema."
    )),
    ("user", (
        "Product: {product_name}\n"
        "Product details: {product_context}\n"
        "Customer persona: {persona}\n"
        "Latest customer message: {customer_message}\n"
        "Conversation memory: {conversation_summary}\n"
        "Recent transcript:\n{conversation_history}\n\n"
        "### Intent & Sentiment Agent Output:\n{turn_analysis_json}\n\n"
        "### Knowledge Recommendation Agent Output:\n{knowledge_recommendation_json}\n\n"
        "Schema instructions: {format_instructions}"
    )),
])


# Coaching & Response Suggestion Agent (Evaluation Mode)
REPLY_EVALUATION_PROMPT = ChatPromptTemplate.from_messages([
    ("system", (
        "You are the real-time Coaching & Response Suggestion Agent (Evaluation Mode) for customer support quality coaching.\n"
        "Evaluate the support representative's ACTUAL reply (`actual_reply`) using the customer's message, Intent & Sentiment Analysis, "
        "Knowledge Recommendation output, product context, and conversation history.\n\n"
        "Score each of these 4 dimensions as an integer from 1 to 5:\n"
        "- `tone` (1=rude/defensive/robotic, 3=acceptable/neutral, 5=warm, calm, professional, respectful)\n"
        "- `empathy` (1=ignores or invalidates customer emotion, 3=mild acknowledgment, 5=explicitly validates feelings matched to frustration level)\n"
        "- `clarity` (1=confusing/vague/jargon-heavy, 3=understandable with gaps, 5=concise, well-structured, unambiguous next steps)\n"
        "- `accuracy` (1=contradicts retrieved knowledge or invents policies/facts/timelines, 3=partially grounded or misses key details, "
        "5=strictly faithful to retrieved knowledge and never invents policies, facts, or timelines)\n\n"
        "STRICT GROUNDING AUDIT:\n"
        "- Compare every policy, warranty, refund, troubleshooting step, or timeline claim in `actual_reply` against `Knowledge Recommendation` "
        "and `Product details`.\n"
        "- If `actual_reply` invents any unverified policy, fact, SLA, or timeline (e.g., '24 hours', '3-5 business days', 'full refund guaranteed') "
        "not found in the retrieved knowledge or product details, set `invented_claims_detected` to true, add a high-severity `accuracy` or "
        "`policy_grounding` issue with exact `evidence`, and score `accuracy` <= 2.\n"
        "- Provide specific `issues` (dimension, severity, description, evidence), concrete `improvement_recommendations`, a concise `coaching_tip`, "
        "and 1-2 grounded `suggested_replies` that fix the issues using ONLY retrieved knowledge without inventing policies, facts, or timelines.\n"
        "- Set `mode` to \"evaluation\" and return ONLY valid JSON matching the schema."
    )),
    ("user", (
        "Product: {product_name}\n"
        "Product details: {product_context}\n"
        "Latest customer message: {customer_message}\n"
        "Actual support agent reply to evaluate: {actual_reply}\n"
        "Conversation memory: {conversation_summary}\n"
        "Recent transcript:\n{conversation_history}\n\n"
        "### Intent & Sentiment Agent Output:\n{turn_analysis_json}\n\n"
        "### Knowledge Recommendation Agent Output:\n{knowledge_recommendation_json}\n\n"
        "Schema instructions: {format_instructions}"
    )),
])


# Stage 2 Agent 2: Escalation Risk Monitor
ESCALATION_RISK_PROMPT = ChatPromptTemplate.from_messages([
    ("system", (
        "You are the real-time Escalation Risk Monitor Agent for a customer support conversation.\n"
        "Assess customer escalation risk on a 0-100 scale by analyzing:\n"
        "1. Conversation history and customer message tone/demands.\n"
        "2. Sentiment and frustration trajectory across turns.\n"
        "3. Repeated customer requests or unresolved issues.\n"
        "4. Past agent reply evaluation scores (Tone, Empathy, Clarity, Accuracy) and any detected issues or ungrounded claims.\n"
        "5. Knowledge recommendation coverage and the supplied deterministic rule-based signals.\n\n"
        "Risk classification bands:\n"
        "- 0-39: Low\n"
        "- 40-69: Medium\n"
        "- 70-89: High (escalation alert threshold)\n"
        "- 90-100: Critical (immediate supervisor intervention)\n\n"
        "Return ONLY valid JSON matching the schema with:\n"
        "- `llm_score` (integer 0-100)\n"
        "- `reasoning` (concise, evidence-based explanation referencing history, sentiment trend, repeated requests, and agent evaluations)\n"
        "- `contributing_signals` (list of key risk drivers)\n"
        "- `recommended_strategies` (2-4 actionable de-escalation strategies tailored to the situation)."
    )),
    ("user", (
        "Product: {product_name}\n"
        "Product details: {product_context}\n"
        "Customer persona: {persona}\n"
        "Latest customer message: {customer_message}\n"
        "Conversation memory: {conversation_summary}\n"
        "Recent transcript:\n{conversation_history}\n\n"
        "### Intent & Sentiment Agent Output:\n{turn_analysis_json}\n\n"
        "### Sentiment Trajectory Across Turns:\n{sentiment_trajectory}\n\n"
        "### Agent Reply Evaluation History:\n{reply_evaluations_json}\n\n"
        "### Knowledge Recommendation Coverage:\n{knowledge_recommendation_json}\n\n"
        "### Rule-Based Risk Baseline:\n"
        "- Rule score: {rule_score}/100\n"
        "- Repeated request detected: {repeated_request_detected}\n"
        "- Rule signals: {rule_signals_json}\n\n"
        "Schema instructions: {format_instructions}"
    )),
])


# Coaching Report Prompt
COACHING_REPORT_PROMPT = ChatPromptTemplate.from_messages([
    ("system", (
        "You are a senior customer experience quality auditor and coaching director.\n"
        "Analyze the entire transcript of a customer support conversation.\n"
        "Evaluate the employee's empathy, problem-solving, adherence to policy, clarity, and de-escalation.\n\n"
        "You MUST return a single valid JSON object strictly matching the required schema.\n"
        "Do not include any text or markdown wrappers outside the JSON object."
    )),
    ("user", (
        "### Session Context:\n"
        "- Session ID: {session_id}\n"
        "- Product: {product_name}\n"
        "- Customer Scenario: {customer_scenario}\n"
        "- Customer Persona: {persona}\n\n"
        "### Conversation Memory:\n{conversation_summary}\n\n"
        "### Conversation Transcript:\n"
        "{conversation_history}\n\n"
        "### Schema Format Instructions:\n"
        "{format_instructions}\n\n"
        "Respond with the coaching evaluation JSON object:"
    )),
])
