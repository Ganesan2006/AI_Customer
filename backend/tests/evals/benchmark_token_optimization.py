"""
Before-vs-After Token Optimization Benchmark Suite.

Executes identical multi-turn customer support conversations under:
1. Baseline (unoptimized): full raw transcript, uncompressed/unfiltered RAG chunks,
   unbounded output tokens, and single standard model.
2. Optimized: sliding-window + recursive shared memory, semantic older-context selection,
   RAG relevance filtering/dedup/MMR/policy-safe compression, adaptive token budgeting,
   and task-based model routing.

Reports input/output tokens, tokens saved, estimated API cost, p50/p95 latency,
retrieval quality, coaching quality, and escalation accuracy.
"""

from __future__ import annotations

import asyncio
import json
import math
import time
from dataclasses import asdict, dataclass
from types import SimpleNamespace
from typing import Any, Dict, List
from unittest.mock import MagicMock

from backend.app.config import settings
from backend.app.llm.agents import (
    EscalationRiskMonitorAgent,
    IntentSentimentAnalysisAgent,
    KnowledgeRecommendationAgent,
)
from backend.app.llm.coaching import CoachingResponseSuggestionAgent
from backend.app.llm.llm_service import LiveLLMService
from backend.app.llm.token_optimizer import get_token_counter
from backend.app.services.turn_service import TurnService


def _percentile(values: List[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = (len(ordered) - 1) * (pct / 100.0)
    lo = math.floor(idx)
    hi = math.ceil(idx)
    if lo == hi:
        return round(ordered[int(idx)], 2)
    frac = idx - lo
    return round(ordered[lo] * (1.0 - frac) + ordered[hi] * frac, 2)


def _sample_noisy_chunks() -> List[Dict[str, Any]]:
    boilerplate = (
        "Thank you for choosing AeroSound audio hardware engineered with precision acoustic chambers, "
        "dual-band wireless radios, custom tuning profiles, and long-lasting matte memory-foam ear cushions "
        "designed for studio monitoring, airline travel, and daily office comfort across all environments. "
        "Our industrial design team tested over two hundred headband prototypes for balanced weight distribution "
        "and breathable acoustic mesh sealing across humid and dry climates. "
    )
    return [
        {
            "id": "KB-POLICY-1",
            "source": "warranty_policy.pdf",
            "score": 0.94,
            "metadata": {"title": "DOA & Warranty Policy", "section": "Replacements"},
            "content": (
                f"{boilerplate} {boilerplate} {boilerplate} "
                "Items arriving damaged or with ANC defects qualify for a 48-hour DOA replacement "
                "only if reported within 14 days of delivery with valid proof of purchase. "
                "Hold the power button for 10 seconds to perform a factory reset first."
            ),
        },
        {
            "id": "KB-POLICY-1-DUP",
            "source": "warranty_faq_copy.pdf",
            "score": 0.89,
            "metadata": {"title": "DOA FAQ Mirror", "section": "FAQ"},
            "content": (
                f"{boilerplate} {boilerplate} {boilerplate} "
                "Items arriving damaged or with ANC defects qualify for a 48-hour DOA replacement "
                "only if reported within 14 days of delivery with valid proof of purchase. "
                "Hold the power button for 10 seconds to perform a factory reset first."
            ),
        },
        {
            "id": "KB-REFUND-2",
            "source": "returns_guide.pdf",
            "score": 0.81,
            "metadata": {"title": "Return Eligibility", "section": "Refunds"},
            "content": (
                f"{boilerplate} {boilerplate} "
                "Standard returns are eligible for a full refund within 30 days unless physical damage "
                "occurred after delivery; a $15 restocking fee applies without original packaging."
            ),
        },
        {
            "id": "KB-NOISE-3",
            "source": "marketing_brochure.pdf",
            "score": 0.14,
            "metadata": {"title": "Color Options", "section": "Catalog"},
            "content": "Available in Midnight Black, Glacier Silver, and Forest Green finishes.",
        },
        {
            "id": "KB-NOISE-4",
            "source": "accessories_guide.pdf",
            "score": 0.11,
            "metadata": {"title": "Carrying Case", "section": "Accessories"},
            "content": "Soft travel pouch included in standard retail box.",
        },
    ]


def _benchmark_conversations() -> List[Dict[str, Any]]:
    long_prior_history = []
    for idx in range(1, 17):
        sender = "customer" if idx % 2 == 1 else "employee"
        if idx == 1:
            txt = (
                "Order #ORD-9912 purchased 5 days ago: my AeroSound Pro ANC headphones have loud buzzing in the left earcup "
                "whenever Active Noise Cancellation is enabled during phone calls or music playback."
            )
        elif idx == 2:
            txt = "I understand how frustrating that is. I will check your warranty coverage and help troubleshoot the ANC issue right away."
        elif sender == "customer":
            txt = (
                f"Turn {idx} update: I tried charging the battery to 100%, updating mobile app settings, and re-pairing Bluetooth "
                "across both my laptop and phone as requested, and the buzzing noise in ANC mode is still happening every single time."
            )
        else:
            txt = (
                f"Turn {idx} guidance: Thank you for testing those diagnostic steps; please confirm your firmware version, check the earcup seal, "
                "and let me know whether the soft restart changed the acoustic feedback noise at all."
            )
        long_prior_history.append({
            "message_id": f"MSG-HIST-{idx}",
            "session_id": "SES-BENCH-1",
            "sender": sender,
            "message_text": txt,
            "timestamp": f"2026-12-25T09:{idx:02d}:00Z",
        })

    return [
        {
            "name": "long_warranty_escalation_turn",
            "session": {
                "session_id": "SES-BENCH-1",
                "interaction_mode": "manual",
                "product_name": "AeroSound Pro ANC Headphones",
                "product_context": "Order #ORD-9912, delivered 5 days ago.",
                "customer_scenario": "ANC buzzing defect on new headphones",
                "persona": "Angry",
                "conversation_summary": "",
            },
            "history": long_prior_history,
            "customer_message": {
                "message_id": "MSG-BENCH-C1",
                "session_id": "SES-BENCH-1",
                "sender": "customer",
                "message_text": "I already told you the ANC buzzing is still broken after reset! This is unacceptable, get me a manager or a DOA replacement!",
                "timestamp": "2026-12-25T09:30:00Z",
            },
            "expected_policy_terms": ["48-hour", "14 days", "proof of purchase"],
            "expected_risk_levels": {"high", "critical"},
            "expected_alert": True,
        },
        {
            "name": "routine_return_policy_turn",
            "session": {
                "session_id": "SES-BENCH-2",
                "interaction_mode": "manual",
                "product_name": "AeroSound Pro ANC Headphones",
                "product_context": "Purchased 10 days ago, unopened box.",
                "customer_scenario": "Return window inquiry",
                "persona": "Patient",
                "conversation_summary": "",
            },
            "history": long_prior_history[:4],
            "customer_message": {
                "message_id": "MSG-BENCH-C2",
                "session_id": "SES-BENCH-2",
                "sender": "customer",
                "message_text": "Can I return these headphones for a refund if I keep the original packaging?",
                "timestamp": "2026-12-25T09:35:00Z",
            },
            "expected_policy_terms": ["30 days", "$15"],
            "expected_risk_levels": {"low", "medium"},
            "expected_alert": False,
        },
    ]


class _BenchmarkLLMClient:
    """Simulates prompt-aware responses and realistic token-proportional latency."""

    def __init__(self, model_name: str, max_tokens: int | None = None):
        self.model_name = model_name
        self.max_tokens = max_tokens
        self.counter = get_token_counter()

    def __call__(self, prompt_value: Any) -> Any:
        if hasattr(prompt_value, "to_messages"):
            text = "\n".join(str(getattr(m, "content", "")) for m in prompt_value.to_messages())
        else:
            text = str(prompt_value)
        in_tokens = self.counter.count_text(text, self.model_name)
        lower = text.lower()

        if "you are the real-time coaching & response suggestion agent" in lower:
            if "48-hour" in text:
                reply = (
                    "I sincerely apologize for the ongoing ANC buzzing. Under our policy, items with ANC defects "
                    "qualify for a 48-hour DOA replacement if reported within 14 days with proof of purchase."
                )
                alt = "I'm very sorry this persisted after the reset. Please share your proof of purchase for a 48-hour DOA replacement."
                cids = ["KB-POLICY-1"]
            else:
                reply = "Standard returns are eligible for a full refund within 30 days with original packaging (otherwise a $15 restocking fee applies)."
                alt = "You can return the headphones within 30 days for a refund; keeping original packaging avoids the $15 fee."
                cids = ["KB-REFUND-2"]
            payload = {
                "mode": "suggestion",
                "suggested_reply": reply,
                "alternative_reply": alt,
                "coaching_tip": "Acknowledge prior steps and cite verified policy conditions.",
                "improvement_recommendations": ["Reference exact policy conditions without adding unverified timelines."],
                "grounded_chunk_ids": cids,
                "grounding_citations": [],
                "knowledge_gaps": [],
            }
        elif "you are the real-time escalation risk monitor agent" in lower:
            angry = '"frustration_level": 9' in text or "manager" in lower
            payload = {
                "llm_score": 88 if angry else 18,
                "reasoning": "Customer repeated unresolved ANC defect and demanded a manager." if angry else "Calm policy inquiry.",
                "contributing_signals": ["Repeated unresolved defect", "Manager escalation demand"] if angry else ["Routine inquiry"],
                "recommended_strategies": ["Acknowledge prior attempts and offer verified DOA path."] if angry else ["Answer policy concisely."],
            }
        elif "you are the internal intent and sentiment analysis agent" in lower:
            angry = "manager" in lower or "unacceptable" in lower
            payload = {
                "intent": "complaint" if angry else "refund_request",
                "emotion": "angry" if angry else "calm",
                "frustration_level": 9 if angry else 2,
                "satisfaction_trend": "declining" if angry else "stable",
                "confidence": 0.93,
                "reasoning": "Classified from customer tone and request." if self.max_tokens else (
                    "Detailed classification based on full conversation transcript and customer tone indicators."
                ),
            }
        elif "rewrite a customer support message as a concise knowledge-base search query" in lower:
            latest_line = next((ln for ln in lower.splitlines() if ln.startswith("latest customer message:")), "")
            payload = (
                "AeroSound Pro return refund original packaging policy"
                if ("return" in latest_line or "refund" in latest_line or "packaging" in latest_line)
                else "AeroSound Pro ANC buzzing DOA replacement policy"
            )
            out_tokens = self.counter.count_text(payload, self.model_name)
            return self._finish(payload, in_tokens, out_tokens, raw_str=True)
        elif "you are the knowledge recommendation agent" in lower:
            query_line = next((ln for ln in lower.splitlines() if ln.startswith("search query:")), "")
            recs = []
            if ("return" in query_line or "refund" in query_line or "packaging" in query_line) and "KB-REFUND-2" in text:
                recs.append({"chunk_id": "KB-REFUND-2", "type": "policy", "reason": "30-day return rule."})
            elif "KB-POLICY-1" in text:
                recs.append({"chunk_id": "KB-POLICY-1", "type": "policy", "reason": "DOA replacement & reset rule."})
            payload = {
                "summary": (
                    "Grounded return policy found [returns_guide.pdf#KB-REFUND-2]."
                    if recs and recs[0]["chunk_id"] == "KB-REFUND-2"
                    else ("Grounded policy found [warranty_policy.pdf#KB-POLICY-1]." if recs else "")
                ),
                "no_relevant_result": not recs,
                "recommendations": recs,
            }
        else:
            payload = {"summary": "Customer reported ANC buzzing on Order #ORD-9912; reset did not resolve."}
            txt_out = payload["summary"]
            out_tokens = self.counter.count_text(txt_out, self.model_name)
            return self._finish(txt_out, in_tokens, out_tokens, raw_str=True)

        content = json.dumps(payload, ensure_ascii=False)
        out_tokens = self.counter.count_text(content, self.model_name)
        return self._finish(content, in_tokens, out_tokens, raw_str=False)

    def _finish(self, content: str, in_tokens: int, out_tokens: int, *, raw_str: bool) -> Any:
        # Simulate realistic provider latency proportional to input/output tokens and model tier
        tier_factor = 0.012 if "gpt-oss" in self.model_name else 0.025
        sim_ms = (in_tokens * tier_factor) + (out_tokens * 0.06)
        time.sleep(min(0.25, sim_ms / 1000.0))
        return SimpleNamespace(
            content=content,
            usage_metadata={"input_tokens": in_tokens, "output_tokens": out_tokens},
        )


def _make_benchmark_llm(monkeypatch_dict: Dict[str, Any] | None = None) -> LiveLLMService:
    svc = object.__new__(LiveLLMService)
    svc.provider = "groq"
    svc._client_lock = __import__("threading").Lock()
    svc._clients = {}
    svc._model_cooldowns = {}
    svc._get_api_key = lambda provider: "bench-key" if provider == "groq" else None  # type: ignore[method-assign]
    svc._get_llm_client = lambda provider, model_name=None, max_tokens=None: _BenchmarkLLMClient(  # type: ignore[method-assign]
        model_name or settings.groq_model, max_tokens=max_tokens
    )
    return svc


async def _run_suite_mode(*, optimized: bool) -> Dict[str, Any]:
    prev_opt = settings.token_optimization_enabled
    prev_mode = settings.token_budget_mode
    prev_routing = settings.enable_task_model_routing
    prev_std = settings.groq_model
    try:
        settings.token_optimization_enabled = optimized
        settings.token_budget_mode = "balanced" if optimized else "unbounded"
        settings.enable_task_model_routing = optimized
        if not optimized:
            settings.groq_model = "qwen/qwen3.8-27b"
        else:
            settings.groq_model = "qwen/qwen3.8-27b"

        llm_svc = _make_benchmark_llm()
        chunks = _sample_noisy_chunks()

        class _BenchRagClient:
            async def retrieve_recommendation_context(self, **kwargs):
                return {"chunks": chunks, "summary": "", "rewritten_query": kwargs.get("query", "")}

        rag_client = _BenchRagClient()
        cases = _benchmark_conversations()

        latencies: List[float] = []
        total_in = 0
        total_out = 0
        total_cost = 0.0
        retrieval_hits = 0
        retrieval_total = 0
        coaching_scores: List[float] = []
        escalation_correct = 0

        for case in cases:
            session_data = dict(case["session"])
            msgs = list(case["history"]) + [case["customer_message"]]
            session_repo = MagicMock()
            session_repo.get_session.return_value = session_data
            message_repo = MagicMock()
            message_repo.get_messages_for_session.return_value = msgs
            turn_repo = MagicMock()
            turn_repo.list_for_session.return_value = []

            ts = TurnService(
                llm_service=llm_svc,
                rag_client=rag_client,  # type: ignore[arg-type]
                message_repo=message_repo,
                session_repo=session_repo,
                turn_output_repo=turn_repo,
                sentiment_agent=IntentSentimentAnalysisAgent(llm_svc),
                knowledge_agent=KnowledgeRecommendationAgent(llm_svc, rag_client),
                coaching_agent=CoachingResponseSuggestionAgent(llm_svc),
                risk_monitor_agent=EscalationRiskMonitorAgent(llm_svc, threshold=70),
            )

            started = time.monotonic()
            # Simulate a multi-turn session where turn 16 already carries prior summary or triggers recursive compression
            out = await ts.process_customer_turn(
                session=session_data,
                customer_message=case["customer_message"],
                history=msgs,
            )
            latencies.append((time.monotonic() - started) * 1000.0)

            usage = out.token_usage
            assert usage is not None
            total_in += usage.total_input_tokens
            total_out += usage.total_output_tokens
            total_cost += usage.estimated_cost_usd

            # Retrieval quality: verify expected policy terms survive optimization & compression
            kb_text = " ".join(r.snippet for r in out.knowledge_recommendation.recommendations).lower()
            for term in case["expected_policy_terms"]:
                retrieval_total += 1
                if term.lower() in kb_text:
                    retrieval_hits += 1

            # Coaching quality: grounded, has primary + alternative reply + coaching tip
            cs = out.coaching_suggestion
            c_ok = bool(
                cs
                and cs.is_grounded
                and cs.suggested_reply
                and cs.alternative_reply
                and cs.coaching_tip
                and len(cs.grounded_chunk_ids) >= 1
            )
            coaching_scores.append(1.0 if c_ok else 0.0)

            # Escalation accuracy
            er = out.escalation_risk
            if er and er.risk_level in case["expected_risk_levels"] and er.alert == case["expected_alert"]:
                escalation_correct += 1

        return {
            "mode": "optimized" if optimized else "baseline",
            "input_tokens": total_in,
            "output_tokens": total_out,
            "total_tokens": total_in + total_out,
            "estimated_cost_usd": round(total_cost, 8),
            "latency_p50_ms": _percentile(latencies, 50),
            "latency_p95_ms": _percentile(latencies, 95),
            "retrieval_quality": round(retrieval_hits / max(1, retrieval_total), 4),
            "coaching_quality": round(sum(coaching_scores) / max(1, len(coaching_scores)), 4),
            "escalation_accuracy": round(escalation_correct / max(1, len(cases)), 4),
        }
    finally:
        settings.token_optimization_enabled = prev_opt
        settings.token_budget_mode = prev_mode
        settings.enable_task_model_routing = prev_routing
        settings.groq_model = prev_std


def run_before_after_benchmark() -> Dict[str, Any]:
    # Warm up tiktoken encodings once before timing both modes
    counter = get_token_counter()
    counter.count_text("warmup", "gpt-4o-mini")
    counter.count_text("warmup", "qwen/qwen3.8-27b")
    baseline = asyncio.run(_run_suite_mode(optimized=False))
    optimized = asyncio.run(_run_suite_mode(optimized=True))

    in_saved = max(0, baseline["input_tokens"] - optimized["input_tokens"])
    out_saved = max(0, baseline["output_tokens"] - optimized["output_tokens"])
    total_saved = max(0, baseline["total_tokens"] - optimized["total_tokens"])
    savings_pct = round((total_saved / baseline["total_tokens"]) * 100.0, 2) if baseline["total_tokens"] else 0.0
    cost_saved = round(max(0.0, baseline["estimated_cost_usd"] - optimized["estimated_cost_usd"]), 8)
    cost_pct = round((cost_saved / baseline["estimated_cost_usd"]) * 100.0, 2) if baseline["estimated_cost_usd"] else 0.0

    return {
        "before": baseline,
        "after": optimized,
        "comparison": {
            "input_tokens_saved": in_saved,
            "output_tokens_saved": out_saved,
            "total_tokens_saved": total_saved,
            "token_savings_pct": savings_pct,
            "cost_saved_usd": cost_saved,
            "cost_savings_pct": cost_pct,
            "p50_latency_delta_ms": round(baseline["latency_p50_ms"] - optimized["latency_p50_ms"], 2),
            "p95_latency_delta_ms": round(baseline["latency_p95_ms"] - optimized["latency_p95_ms"], 2),
        },
    }


if __name__ == "__main__":
    print(json.dumps(run_before_after_benchmark(), indent=2))
