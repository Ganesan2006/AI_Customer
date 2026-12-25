"""
LLM Token-Efficiency & Optimization Core:
- Model-aware token counting (tiktoken with offline heuristic fallback)
- Adaptive token budget allocation & priority-preserving section trimming
- Task-based model routing & output token limits
- Per-agent token, latency, and API cost tracking
"""

from __future__ import annotations

import contextvars
import logging
import math
import threading
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

try:
    import tiktoken
except ImportError:  # pragma: no cover
    tiktoken = None  # type: ignore[assignment]

try:
    from backend.app.config import settings
    from backend.app.schemas.agent_outputs import AgentTokenMetrics, TurnTokenTelemetry
except ImportError:
    from app.config import settings
    from app.schemas.agent_outputs import AgentTokenMetrics, TurnTokenTelemetry

logger = logging.getLogger("backend.app.llm.token_optimizer")

# USD per 1M tokens: (input_per_1m, output_per_1m)
_MODEL_PRICING_PER_1M: Dict[str, Tuple[float, float]] = {
    "openai/gpt-oss-20b": (0.10, 0.30),
    "qwen/qwen3.8-27b": (0.20, 0.60),
    "llama-3.1-8b-instant": (0.05, 0.08),
    "llama-3.3-70b-versatile": (0.59, 0.79),
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4o": (2.50, 10.00),
}
_DEFAULT_PRICING_PER_1M: Tuple[float, float] = (0.15, 0.50)


class ModelTokenCounter:
    """Model-aware token counter backed by tiktoken with deterministic fallback."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._encodings: Dict[str, Any] = {}

    @staticmethod
    def _encoding_name_for_model(model_name: str) -> str:
        name = (model_name or "").strip().lower()
        if any(tok in name for tok in ("gpt-4o", "o1", "o3", "gpt-oss")):
            return "o200k_base"
        return "cl100k_base"

    def _get_encoding(self, model_name: str) -> Any:
        if tiktoken is None:
            return None
        enc_name = self._encoding_name_for_model(model_name)
        with self._lock:
            cached = self._encodings.get(enc_name)
            if cached is not None:
                return cached
        try:
            try:
                enc = tiktoken.encoding_for_model(model_name)
            except Exception:
                enc = tiktoken.get_encoding(enc_name)
            with self._lock:
                self._encodings[enc_name] = enc
            return enc
        except Exception as exc:
            logger.debug("tiktoken encoding unavailable (%s); using heuristic counter", exc)
            return None

    def count_text(self, text: str, model_name: str = "") -> int:
        if not text:
            return 0
        enc = self._get_encoding(model_name)
        if enc is not None:
            try:
                return len(enc.encode(text, disallowed_special=()))
            except Exception:
                pass
        # Deterministic fallback when tiktoken data files are unavailable
        words = len(text.split())
        utf8_est = math.ceil(len(text.encode("utf-8")) / 3.5)
        return max(words, utf8_est)

    def count_messages(self, messages: Sequence[Any], model_name: str = "") -> int:
        if not messages:
            return 0
        total = 2  # Assistant reply priming overhead
        for msg in messages:
            total += 4  # Role/message framing overhead
            if isinstance(msg, dict):
                content = str(msg.get("content") or msg.get("message_text") or msg.get("text") or "")
                role = str(msg.get("role") or msg.get("sender") or "")
            else:
                content = str(getattr(msg, "content", None) or getattr(msg, "message_text", "") or "")
                role = str(getattr(msg, "type", None) or getattr(msg, "role", None) or getattr(msg, "sender", "") or "")
            total += self.count_text(role, model_name)
            total += self.count_text(content, model_name)
        return total

    def truncate_to_tokens(
        self,
        text: str,
        max_tokens: int,
        model_name: str = "",
        *,
        preserve_tail: bool = False,
        suffix: str = "...",
    ) -> str:
        if max_tokens <= 0:
            return ""
        if not text or self.count_text(text, model_name) <= max_tokens:
            return text

        enc = self._get_encoding(model_name)
        if enc is not None:
            try:
                tokens = enc.encode(text, disallowed_special=())
                if len(tokens) <= max_tokens:
                    return text
                keep = max(1, max_tokens - 2)
                sliced = tokens[-keep:] if preserve_tail else tokens[:keep]
                decoded = enc.decode(sliced).strip()
                return f"{suffix}{decoded}" if preserve_tail else f"{decoded}{suffix}"
            except Exception:
                pass

        char_limit = max(16, int(max_tokens * 3.2))
        if preserve_tail:
            return f"{suffix}{text[-char_limit:].lstrip()}"
        return f"{text[:char_limit].rstrip()}{suffix}"


_token_counter_singleton = ModelTokenCounter()


def get_token_counter() -> ModelTokenCounter:
    return _token_counter_singleton


def estimate_token_cost(model_name: str, input_tokens: int, output_tokens: int) -> float:
    key = (model_name or "").strip().lower()
    in_rate, out_rate = _MODEL_PRICING_PER_1M.get(key, _DEFAULT_PRICING_PER_1M)
    cost = ((max(0, input_tokens) / 1_000_000.0) * in_rate) + (
        (max(0, output_tokens) / 1_000_000.0) * out_rate
    )
    return round(cost, 8)


def extract_provider_token_usage(response: Any) -> Tuple[Optional[int], Optional[int]]:
    """Extract (input_tokens, output_tokens) from LangChain AIMessage metadata when present."""
    if response is None:
        return None, None
    usage = getattr(response, "usage_metadata", None)
    if isinstance(usage, dict):
        in_tok = usage.get("input_tokens")
        out_tok = usage.get("output_tokens")
        if isinstance(in_tok, int) and isinstance(out_tok, int):
            return in_tok, out_tok
    resp_meta = getattr(response, "response_metadata", None)
    if isinstance(resp_meta, dict):
        token_usage = resp_meta.get("token_usage") or resp_meta.get("usage")
        if isinstance(token_usage, dict):
            in_tok = token_usage.get("prompt_tokens") or token_usage.get("input_tokens")
            out_tok = token_usage.get("completion_tokens") or token_usage.get("output_tokens")
            if isinstance(in_tok, int) and isinstance(out_tok, int):
                return in_tok, out_tok
    return None, None


@dataclass(frozen=True)
class RoutedModelConfig:
    provider: str
    model_name: Optional[str]
    max_output_tokens: Optional[int]
    routing_tier: str


class TaskModelRouter:
    """Routes each agent task to an appropriate model tier and output token cap."""

    _FAST_TASKS = {
        "intent_sentiment",
        "knowledge_query_rewrite",
        "history_summarization",
    }

    @classmethod
    def route(
        cls,
        task_name: str,
        provider: str,
        *,
        frustration_level: int = 0,
        risk_score: int = 0,
        optimization_enabled: Optional[bool] = None,
    ) -> RoutedModelConfig:
        opt_on = (
            settings.token_optimization_enabled
            if optimization_enabled is None
            else optimization_enabled
        )
        prov = (provider or settings.llm_provider).strip().lower()
        default_groq = settings.groq_model
        default_openai = "gpt-4o-mini"

        if not opt_on or settings.token_budget_mode == "unbounded":
            return RoutedModelConfig(
                provider=prov,
                model_name=default_groq if prov == "groq" else default_openai,
                max_output_tokens=None,
                routing_tier="unbounded",
            )

        is_fast = task_name in cls._FAST_TASKS
        high_complexity = frustration_level >= 8 or risk_score >= 70
        tier = "fast" if is_fast else ("reasoning" if high_complexity else "standard")

        if settings.enable_task_model_routing:
            if prov == "groq":
                if is_fast:
                    model_name = settings.fast_tier_groq_model or default_groq
                else:
                    model_name = settings.standard_tier_groq_model or default_groq
            else:
                model_name = (
                    settings.fast_tier_openai_model
                    if is_fast
                    else (settings.standard_tier_openai_model or default_openai)
                )
        else:
            model_name = default_groq if prov == "groq" else default_openai

        output_caps = {
            "intent_sentiment": settings.intent_sentiment_max_output_tokens,
            "knowledge_query_rewrite": settings.knowledge_query_max_output_tokens,
            "knowledge_selection": settings.knowledge_selection_max_output_tokens,
            "coaching_suggestion": settings.coaching_suggestion_max_output_tokens,
            "reply_evaluation": settings.reply_evaluation_max_output_tokens,
            "escalation_risk": settings.escalation_risk_max_output_tokens,
            "history_summarization": settings.history_summary_max_output_tokens,
        }
        max_out = output_caps.get(task_name)
        if max_out is not None:
            if settings.token_budget_mode == "strict":
                max_out = max(64, int(round(max_out * 0.85)))
            elif tier == "reasoning":
                max_out = int(round(max_out * 1.15))

        return RoutedModelConfig(
            provider=prov,
            model_name=model_name,
            max_output_tokens=max_out,
            routing_tier=tier,
        )


@dataclass
class BudgetedSection:
    name: str
    content: str
    priority: int  # Higher priority is retained first (e.g., 100=critical, 10=optional)
    min_tokens: int = 0
    preserve_tail: bool = False


class AdaptiveTokenBudgeter:
    """Computes dynamic per-agent input budgets and trims low-priority context safely."""

    _BASE_INPUT_CAPS: Dict[str, int] = {
        "intent_sentiment": 1200,
        "knowledge_query_rewrite": 700,
        "knowledge_selection": 1800,
        "coaching_suggestion": 2000,
        "reply_evaluation": 2000,
        "escalation_risk": 1800,
    }

    @classmethod
    def allocate_input_budget(
        cls,
        agent_name: str,
        *,
        frustration_level: int = 0,
        has_kb_matches: bool = True,
        turn_count: int = 1,
        optimization_enabled: Optional[bool] = None,
    ) -> Optional[int]:
        opt_on = (
            settings.token_optimization_enabled
            if optimization_enabled is None
            else optimization_enabled
        )
        if not opt_on or settings.token_budget_mode == "unbounded":
            return None

        configured = {
            "intent_sentiment": settings.intent_sentiment_max_input_tokens,
            "knowledge_query_rewrite": settings.knowledge_query_max_input_tokens,
            "knowledge_selection": settings.knowledge_selection_max_input_tokens,
            "coaching_suggestion": settings.coaching_suggestion_max_input_tokens,
            "reply_evaluation": settings.reply_evaluation_max_input_tokens,
            "escalation_risk": settings.escalation_risk_max_input_tokens,
        }
        base = configured.get(agent_name, cls._BASE_INPUT_CAPS.get(agent_name, 1600))
        multiplier = 1.0
        if settings.token_budget_mode == "strict":
            multiplier *= 0.78
        if agent_name in {"coaching_suggestion", "reply_evaluation", "escalation_risk"}:
            if frustration_level >= 7 or turn_count >= 5:
                multiplier *= 1.12
            if not has_kb_matches and agent_name == "coaching_suggestion":
                multiplier *= 0.80
        return max(300, int(round(base * multiplier)))

    @classmethod
    def fit_sections(
        cls,
        sections: List[BudgetedSection],
        max_input_tokens: Optional[int],
        model_name: str = "",
        counter: Optional[ModelTokenCounter] = None,
    ) -> Tuple[Dict[str, str], bool]:
        """Trim lower-priority sections if total tokens exceed max_input_tokens."""
        tok = counter or get_token_counter()
        result = {sec.name: sec.content for sec in sections}
        if max_input_tokens is None:
            return result, False

        counts = {sec.name: tok.count_text(sec.content, model_name) for sec in sections}
        total = sum(counts.values())
        if total <= max_input_tokens:
            return result, False

        truncated = False
        # Trim lowest priority sections first
        for sec in sorted(sections, key=lambda s: s.priority):
            if total <= max_input_tokens:
                break
            cur_tokens = counts[sec.name]
            reducible = max(0, cur_tokens - sec.min_tokens)
            if reducible <= 0:
                continue
            excess = total - max_input_tokens
            cut = min(reducible, excess)
            target_tokens = max(sec.min_tokens, cur_tokens - cut)
            new_text = tok.truncate_to_tokens(
                result[sec.name],
                target_tokens,
                model_name,
                preserve_tail=sec.preserve_tail,
            )
            new_count = tok.count_text(new_text, model_name)
            total -= (cur_tokens - new_count)
            counts[sec.name] = new_count
            result[sec.name] = new_text
            truncated = True

        return result, truncated


class TurnTelemetryCollector:
    """Thread-safe accumulator for per-agent token, latency, and cost metrics within one turn."""

    def __init__(self, optimization_enabled: bool = True) -> None:
        self.optimization_enabled = optimization_enabled
        self._lock = threading.Lock()
        self._agents: Dict[str, AgentTokenMetrics] = {}
        self.rag_tokens_before: int = 0
        self.rag_tokens_after: int = 0
        self.memory_tokens_saved: int = 0

    def record_agent(self, metrics: AgentTokenMetrics) -> None:
        with self._lock:
            existing = self._agents.get(metrics.agent_name)
            if existing is not None:
                # Aggregate multiple calls in same logical agent (e.g. query rewrite + selection)
                combined_in = existing.input_tokens + metrics.input_tokens
                combined_out = existing.output_tokens + metrics.output_tokens
                combined_base = existing.baseline_input_tokens + metrics.baseline_input_tokens
                combined_cost = round(existing.estimated_cost_usd + metrics.estimated_cost_usd, 8)
                combined_base_cost = round(existing.baseline_cost_usd + metrics.baseline_cost_usd, 8)
                saved = max(0, combined_base - combined_in)
                self._agents[metrics.agent_name] = AgentTokenMetrics(
                    agent_name=metrics.agent_name,
                    model_used=metrics.model_used or existing.model_used,
                    routing_tier=metrics.routing_tier or existing.routing_tier,
                    input_tokens=combined_in,
                    output_tokens=combined_out,
                    total_tokens=combined_in + combined_out,
                    baseline_input_tokens=combined_base,
                    tokens_saved=saved,
                    estimated_cost_usd=combined_cost,
                    baseline_cost_usd=combined_base_cost,
                    cost_saved_usd=round(max(0.0, combined_base_cost - combined_cost), 8),
                    latency_ms=existing.latency_ms + metrics.latency_ms,
                    budget_allocated=metrics.budget_allocated or existing.budget_allocated,
                    max_output_tokens=metrics.max_output_tokens or existing.max_output_tokens,
                    budget_truncated=existing.budget_truncated or metrics.budget_truncated,
                    optimization_fallback_used=existing.optimization_fallback_used or metrics.optimization_fallback_used,
                )
            else:
                self._agents[metrics.agent_name] = metrics

    def record_rag_savings(self, before_tokens: int, after_tokens: int) -> None:
        with self._lock:
            self.rag_tokens_before += max(0, before_tokens)
            self.rag_tokens_after += max(0, after_tokens)

    def record_memory_savings(self, saved_tokens: int) -> None:
        with self._lock:
            self.memory_tokens_saved += max(0, saved_tokens)

    def get_agent(self, agent_name: str) -> Optional[AgentTokenMetrics]:
        with self._lock:
            return self._agents.get(agent_name)

    def build_summary(self) -> TurnTokenTelemetry:
        with self._lock:
            agents_copy = dict(self._agents)
            rag_before = self.rag_tokens_before
            rag_after = self.rag_tokens_after
            mem_saved = self.memory_tokens_saved

        total_in = sum(a.input_tokens for a in agents_copy.values())
        total_out = sum(a.output_tokens for a in agents_copy.values())
        total_base_in = sum(a.baseline_input_tokens for a in agents_copy.values()) + mem_saved
        tokens_saved = max(0, total_base_in - total_in)
        savings_pct = (
            round((tokens_saved / total_base_in) * 100.0, 2)
            if total_base_in > 0
            else 0.0
        )
        est_cost = round(sum(a.estimated_cost_usd for a in agents_copy.values()), 8)
        mem_saved_cost = estimate_token_cost("", mem_saved, 0) if mem_saved > 0 else 0.0
        base_cost = round(sum(a.baseline_cost_usd for a in agents_copy.values()) + mem_saved_cost, 8)
        cost_saved = round(max(0.0, base_cost - est_cost), 8)

        return TurnTokenTelemetry(
            optimization_enabled=self.optimization_enabled,
            total_input_tokens=total_in,
            total_output_tokens=total_out,
            total_tokens=total_in + total_out,
            baseline_input_tokens=total_base_in,
            tokens_saved=tokens_saved,
            savings_pct=savings_pct,
            estimated_cost_usd=est_cost,
            baseline_cost_usd=base_cost,
            cost_saved_usd=cost_saved,
            rag_tokens_before=rag_before,
            rag_tokens_after=rag_after,
            rag_tokens_saved=max(0, rag_before - rag_after),
            agents=agents_copy,
        )


_active_telemetry_var: contextvars.ContextVar[Optional[TurnTelemetryCollector]] = contextvars.ContextVar(
    "active_turn_telemetry", default=None
)


def set_active_telemetry(collector: Optional[TurnTelemetryCollector]) -> contextvars.Token[Optional[TurnTelemetryCollector]]:
    return _active_telemetry_var.set(collector)


def reset_active_telemetry(token: contextvars.Token[Optional[TurnTelemetryCollector]]) -> None:
    _active_telemetry_var.reset(token)


def get_active_telemetry() -> Optional[TurnTelemetryCollector]:
    return _active_telemetry_var.get()
