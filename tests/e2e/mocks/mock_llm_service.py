"""Deterministic offline LLM. TEST DOUBLE: its answers are scripted, not model output.

Only the chat model is replaced. The application's own `LiveLLMService` still builds every prompt,
picks models, parses and validates the JSON, checks grounding and records tokens. Results therefore
prove the plumbing works; they say nothing about the quality of real coaching or risk scores.
"""

import json
import re
from typing import Any, Callable, Dict, List, Optional

from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

from backend.app.llm import prompts
from backend.app.llm.llm_service import LiveLLMService

_INTENT_WORDS = (
    ("refund_request", ("refund",)),
    ("billing_issue", ("billed", "charged", "invoice", "charge")),
    ("cancellation", ("cancel",)),
    ("delivery_delay", ("delivery", "delivered", "shipping")),
    ("account_access", ("password", "login", "log in")),
    ("technical_problem", ("buzzing", "crackling", "screen", "battery", "error", "broken", "defect", "stopped")),
)

_CUSTOMER_REPLIES = {
    "angry": ("angry", "This is completely unacceptable! I followed your steps and the problem is even worse now!"),
    "impatient": ("frustrated", "Can we skip to replacing this? I don't have all day."),
    "confused": ("confused", "Which button do you mean? The manual shows two different ones."),
    "patient": ("calm", "Thank you for the steps. I tried them. What should I check next?"),
}


def _line(prompt: str, label: str) -> str:
    """Value of a single `Label: value` line in a rendered prompt."""
    match = re.search(rf"^(?:- )?{re.escape(label)}: ?(.*)$", prompt, flags=re.M)
    if match is None:
        raise AssertionError(f"offline LLM: prompt no longer contains '{label}:'")
    return match.group(1).strip()


def _json_after(prompt: str, heading: str) -> Any:
    """First JSON value after a heading in a rendered prompt."""
    _, found, rest = prompt.partition(heading)
    if not found:
        raise AssertionError(f"offline LLM: prompt no longer contains '{heading}'")
    return json.JSONDecoder().raw_decode(rest.lstrip())[0]


def _simulate_customer(prompt: str) -> Dict[str, Any]:
    turn = int(_line(prompt, "Current Turn"))
    emotion, text = _CUSTOMER_REPLIES.get(
        _line(prompt, "Persona").lower(), ("calm", "I tried the instructions you provided. What is the next step?")
    )
    if turn == 1:  # open with the configured scenario, word for word
        text = re.search(r"^- Scenario: (.*?)\n- Persona:", prompt, flags=re.M | re.S).group(1)
    return {"customer_message": text, "turn_number": turn, "current_emotion": emotion, "conversation_state": "continuing"}


def _analyze_turn(prompt: str) -> Dict[str, Any]:
    text = _line(prompt, "Customer message").lower()
    intent = next((name for name, words in _INTENT_WORDS if any(w in text for w in words)), "general_inquiry")
    if "unacceptable" in text or "!" in text:
        emotion, frustration, trend = "angry", 8, "declining"
    elif intent == "general_inquiry":
        emotion, frustration, trend = "calm", 1, "stable"
    else:
        emotion, frustration, trend = "frustrated", 5, "stable"
    return {
        "intent": intent, "emotion": emotion, "frustration_level": frustration, "satisfaction_trend": trend,
        "confidence": 0.9, "reasoning": "Scripted offline classification based on keywords.",
    }


def _rewrite_query(prompt: str) -> str:
    return f"{_line(prompt, 'Product')} {_line(prompt, 'Latest customer message')}"[:400]


def _select_knowledge(prompt: str) -> Dict[str, Any]:
    chunks = _json_after(prompt, "Retrieved chunks:\n")
    if not chunks:
        return {"summary": "", "no_relevant_result": True, "recommendations": []}
    best = chunks[0]
    return {
        "summary": f"Relevant guidance was found [{best['source']}#{best['chunk_id']}]",
        "no_relevant_result": False,
        "recommendations": [
            {"chunk_id": best["chunk_id"], "type": "troubleshooting", "reason": "Highest ranked chunk (offline double)."}
        ],
    }


def _suggest_reply(prompt: str) -> Dict[str, Any]:
    chunk_ids = [r["chunk_id"] for r in _json_after(prompt, "### Knowledge Recommendation Agent Output:\n")["recommendations"]]
    return {
        "mode": "suggestion",
        "suggested_reply": "I'm sorry for the trouble. Could you confirm your order number so I can check the next step?",
        "alternative_reply": "Thanks for explaining. Please share your order number and I will look into this for you.",
        "coaching_tip": "Acknowledge the problem before asking for the order number.",
        "improvement_recommendations": ["Acknowledge the problem before asking for the order number."],
        "grounded_chunk_ids": chunk_ids,
        "grounding_citations": [],
        "knowledge_gaps": [] if chunk_ids else ["No matching document was found."],
    }


def _evaluate_reply(prompt: str) -> Dict[str, Any]:
    reply = _line(prompt, "Actual support agent reply to evaluate")
    empathetic = bool(re.search(r"sorry|apolog|understand", reply, flags=re.I))
    return {
        "mode": "evaluation",
        "actual_reply": reply or "(empty)",
        "evaluation_scores": {"tone": 4, "empathy": 5 if empathetic else 2, "clarity": 4, "accuracy": 4},
        "issues": [] if empathetic else [
            {"dimension": "empathy", "severity": "medium", "description": "The reply does not acknowledge the customer.", "evidence": ""}
        ],
        "improvement_recommendations": ["State one clear next step."],
        "coaching_tip": "State one clear next step.",
        "suggested_replies": ["I'm sorry for the trouble. Could you share your order number?"],
        "grounding_citations": [],
        "invented_claims_detected": False,
    }


def _assess_risk(prompt: str) -> Dict[str, Any]:
    score = int(re.search(r"^- Rule score: (\d+)/100$", prompt, flags=re.M).group(1))
    return {
        "llm_score": score,  # agree with the rules so blended scores stay predictable
        "reasoning": "Scripted offline assessment that repeats the rule score.",
        "contributing_signals": ["Offline double"],
        "recommended_strategies": ["Acknowledge the problem and give one clear next step."],
    }


def _write_report(prompt: str) -> Dict[str, Any]:
    return {
        "session_id": _line(prompt, "Session ID"),
        "conversation_summary": "The customer reported a problem and the employee answered.",
        "customer_sentiment": "Neutral",
        "evaluation_score": 86,
        "employee_evaluation": "Scripted offline evaluation.",
        "strengths": ["Acknowledged the problem"],
        "areas_for_improvement": ["Confirm warranty coverage earlier"],
        "recommendations": ["Name the knowledge base article used"],
        "recommended_replies": ["I'm sorry for the trouble. Let me check the next step for you."],
    }


# Agents are recognised by their exact system prompt, so an unknown prompt fails loudly.
_HANDLERS: Dict[str, Callable[[str], Any]] = {
    prompt.messages[0].format().content: handler
    for prompt, handler in (
        (prompts.SIMULATOR_PROMPT, _simulate_customer),
        (prompts.TURN_ANALYSIS_PROMPT, _analyze_turn),
        (prompts.KNOWLEDGE_QUERY_PROMPT, _rewrite_query),
        (prompts.KNOWLEDGE_SELECTION_PROMPT, _select_knowledge),
        (prompts.HISTORY_SUMMARY_PROMPT, lambda _: "Customer reported a problem; it is not resolved yet."),
        (prompts.COACHING_SUGGESTION_PROMPT, _suggest_reply),
        (prompts.REPLY_EVALUATION_PROMPT, _evaluate_reply),
        (prompts.ESCALATION_RISK_PROMPT, _assess_risk),
        (prompts.COACHING_REPORT_PROMPT, _write_report),
    )
}


class DeterministicMockLLMService(LiveLLMService):
    """The real service with the chat model replaced; it needs no API key."""

    def __init__(self) -> None:
        self.calls: List[str] = []
        super().__init__()

    def _get_api_key(self, provider: str) -> Optional[str]:
        return "offline-double" if provider == self.provider else None

    def _get_llm_client(self, provider: str, model_name: Optional[str] = None, max_tokens: Optional[int] = None) -> Any:
        return RunnableLambda(self._respond)

    def _respond(self, prompt_value: Any) -> AIMessage:
        system, user = prompt_value.to_messages()
        handler = _HANDLERS.get(system.content)
        if handler is None:
            raise AssertionError(f"offline LLM: no scripted answer for prompt '{system.content[:80]}...'")
        self.calls.append(handler.__name__)
        answer = handler(user.content)
        return AIMessage(content=answer if isinstance(answer, str) else json.dumps(answer))
