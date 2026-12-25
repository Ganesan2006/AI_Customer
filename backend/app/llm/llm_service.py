import json
import logging
import math
import os
import random
import re
import threading
import time
from typing import Any, Callable, Dict, List, Optional

from pydantic import ValidationError

logger = logging.getLogger("backend.app.llm.llm_service")

from backend.app.config import settings
from backend.app.llm.prompts import (
    COACHING_REPORT_PROMPT,
    COACHING_SUGGESTION_PROMPT,
    ESCALATION_RISK_PROMPT,
    REPLY_EVALUATION_PROMPT,
    SIMULATOR_PROMPT,
    TURN_ANALYSIS_PROMPT,
    KNOWLEDGE_QUERY_PROMPT,
    KNOWLEDGE_SELECTION_PROMPT,
    HISTORY_SUMMARY_PROMPT,
    customer_simulation_parser,
    turn_analysis_parser,
    knowledge_selection_parser,
    coaching_suggestion_parser,
    reply_evaluation_parser,
    escalation_risk_parser,
    coaching_report_parser,
    extract_json_from_response,
    format_conversation_history,
    format_knowledge_recommendations,
    format_turn_analysis,
    get_cached_format_instructions,
    get_turn_guidance,
)
from backend.app.llm.rag_optimizer import RAGContextOptimizer
from backend.app.llm.token_optimizer import (
    AdaptiveTokenBudgeter,
    BudgetedSection,
    TaskModelRouter,
    estimate_token_cost,
    extract_provider_token_usage,
    get_active_telemetry,
    get_token_counter,
)
from backend.app.schemas.agent_outputs import (
    AgentTokenMetrics,
    CoachingSuggestionOutput,
    CustomerSimulationOutput,
    EscalationRiskLLMOutput,
    EvaluationIssue,
    EvaluationScores,
    KnowledgeRecommendationOutput,
    Recommendation,
    ReplyEvaluationOutput,
    TurnAnalysis,
)
from backend.app.schemas.report import CoachingReportResponse

def _get_field(obj: Any, key: str, default: Any = "") -> Any:
    """Helper to extract a field from a dict or object attribute."""
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _clean_content(content: Any) -> str:
    """Converts LLM response content into a clean string."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        # Handles list of content parts/blocks
        parts = []
        for part in content:
            if isinstance(part, str):
                parts.append(part)
            elif isinstance(part, dict) and "text" in part:
                parts.append(str(part["text"]))
            elif hasattr(part, "text"):
                parts.append(str(part.text))
        return "\n".join(parts)
    return str(content) if content is not None else ""


def _normalize_enum_fields(data: Any, fields: tuple[str, ...]) -> Any:
    """Normalize Literal enum fields to lowercase trimmed strings before Pydantic validation."""
    if not isinstance(data, dict):
        return data
    normalized = dict(data)
    for field in fields:
        val = normalized.get(field)
        if isinstance(val, str):
            normalized[field] = val.strip().lower().replace(" ", "_")
    return normalized


def _extract_status_and_retry_after(error: BaseException) -> tuple[Optional[int], Optional[float]]:
    seen: set[int] = set()
    current: Optional[BaseException] = error
    found_status: Optional[int] = None
    found_retry: Optional[float] = None
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        if found_status is None:
            sc = getattr(current, "status_code", None)
            if isinstance(sc, int):
                found_status = sc
        resp = getattr(current, "response", None)
        if resp is not None:
            if found_status is None:
                sc = getattr(resp, "status_code", None)
                if isinstance(sc, int):
                    found_status = sc
            headers = getattr(resp, "headers", None)
            if found_retry is None and headers:
                raw = headers.get("retry-after") or headers.get("Retry-After")
                if raw is not None:
                    try:
                        found_retry = max(0.2, min(float(raw), 15.0))
                    except (TypeError, ValueError):
                        pass
        current = current.__cause__ or current.__context__
    return found_status, found_retry


def _is_retryable_llm_error(error: BaseException) -> bool:
    status_code, _ = _extract_status_and_retry_after(error)
    if status_code in {429, 500, 502, 503, 504}:
        return True
    if isinstance(error, (json.JSONDecodeError, ValidationError, ValueError)):
        return True
    name = type(error).__name__.lower()
    if any(tok in name for tok in ("timeout", "ratelimit", "connection", "internalserver", "serviceunavailable")):
        return True
    msg = str(error).lower()
    return any(
        phrase in msg
        for phrase in (
            "rate limit",
            "too many requests",
            "timed out",
            "timeout",
            "temporarily unavailable",
            "service unavailable",
            "bad gateway",
            "connection reset",
            "invalid json",
        )
    )


_llm_service_singleton: Optional["LiveLLMService"] = None
_llm_singleton_lock = threading.Lock()


def get_llm_service() -> "LiveLLMService":
    """Return a cached LiveLLMService singleton."""
    global _llm_service_singleton
    with _llm_singleton_lock:
        if _llm_service_singleton is None:
            _llm_service_singleton = LiveLLMService()
        return _llm_service_singleton


class LiveLLMService:
    """Calls the configured live LLM provider with retries, client caching, and automatic failover."""

    def __init__(self):
        self.provider = settings.llm_provider.strip().lower()
        if self.provider not in {"groq", "openai"}:
            raise RuntimeError(f"Unsupported LLM_PROVIDER '{self.provider}'")
        if not self._get_api_key(self.provider):
            raise RuntimeError(f"A live API key for LLM_PROVIDER='{self.provider}' is required")
        self._client_lock = threading.Lock()
        self._clients: Dict[str, Any] = {}
        self._model_cooldowns: Dict[str, float] = {}
        self.llm = self._get_llm_client(self.provider)

    def _get_api_key(self, provider: str) -> Optional[str]:
        """Retrieves and checks API key for provider."""
        key: Optional[str] = None
        if provider == "groq":
            key = settings.groq_api_key or os.environ.get("GROQ_API_KEY")
        elif provider == "openai":
            key = settings.openai_api_key or os.environ.get("OPENAI_API_KEY")
        
        if key and isinstance(key, str):
            k = key.strip()
            placeholder_markers = ("your_", "placeholder", "...", "<your", "example")
            if k and not any(marker in k.lower() for marker in placeholder_markers):
                return k
        return None

    def get_active_provider_name(self) -> str:
        return self.provider

    def _reset_llm_client(self, provider: str, model_name: Optional[str] = None) -> None:
        with self._client_lock:
            if model_name:
                self._clients.pop(f"{provider}:{model_name}", None)
            else:
                for k in [key for key in self._clients if key == provider or key.startswith(f"{provider}:")]:
                    self._clients.pop(k, None)

    def _groq_model_candidates(self) -> List[str]:
        candidates = [settings.groq_model, "openai/gpt-oss-20b", "qwen/qwen3.8-27b"]
        deduped: List[str] = []
        for m in candidates:
            if m and m not in deduped:
                deduped.append(m)
        now = time.monotonic()
        ready = [m for m in deduped if self._model_cooldowns.get(m, 0.0) <= now]
        cooling = [m for m in deduped if m not in ready]
        return ready + cooling

    def _get_llm_client(
        self,
        provider: str,
        model_name: Optional[str] = None,
        max_tokens: Optional[int] = None,
    ) -> Any:
        """Returns cached LLM client for the given provider, model override, and output limit."""
        resolved_model = model_name or (settings.groq_model if provider == "groq" else "gpt-4o-mini")
        cache_key = f"{provider}:{resolved_model}:{max_tokens or 'default'}"
        with self._client_lock:
            cached = self._clients.get(cache_key)
            if cached is not None:
                return cached

        key = self._get_api_key(provider)
        if not key:
            raise ValueError(f"No valid API key configured for provider '{provider}'")

        timeout = float(getattr(settings, "llm_request_timeout", 30.0))
        extra_kwargs: Dict[str, Any] = {}
        if max_tokens is not None and int(max_tokens) > 0:
            extra_kwargs["max_tokens"] = int(max_tokens)

        if provider == "groq":
            from langchain_groq import ChatGroq
            if "gpt-oss" in resolved_model.lower():
                extra_kwargs.setdefault("reasoning_effort", "low")
            client = ChatGroq(
                model=resolved_model,
                api_key=key,
                temperature=0.1,
                timeout=timeout,
                max_retries=0,
                **extra_kwargs,
            )
        elif provider == "openai":
            from langchain_openai import ChatOpenAI
            client = ChatOpenAI(
                model=resolved_model,
                api_key=key,
                temperature=0.1,
                timeout=timeout,
                max_retries=0,
                **extra_kwargs,
            )
        else:
            raise ValueError(f"Unknown provider: {provider}")

        with self._client_lock:
            self._clients[cache_key] = client
        return client

    def _get_client_compat(
        self,
        provider: str,
        model_name: Optional[str] = None,
        max_tokens: Optional[int] = None,
    ) -> Any:
        """Supports both 3-arg _get_llm_client and 2-arg test monkeypatches."""
        try:
            return self._get_llm_client(provider, model_name, max_tokens=max_tokens)
        except TypeError:
            return self._get_llm_client(provider, model_name)

    def _candidate_providers(self) -> List[str]:
        providers = [self.provider]
        secondary = "openai" if self.provider == "groq" else "groq"
        if self._get_api_key(secondary):
            providers.append(secondary)
        return providers

    def _invoke_live_model(
        self,
        run_provider_fn: Callable[..., Any],
        preferred_model: Optional[str] = None,
    ) -> Any:
        """Invoke configured LLM with task-routed preference, model-pool rotation, retries, and failover."""
        max_attempts = max(1, int(getattr(settings, "llm_max_retries", 3)))
        providers = self._candidate_providers()
        last_error: Optional[Exception] = None

        for p_idx, provider in enumerate(providers):
            if provider == "groq":
                model_pool = self._groq_model_candidates()
                if preferred_model and preferred_model in model_pool:
                    model_pool = [preferred_model] + [m for m in model_pool if m != preferred_model]
                elif preferred_model:
                    model_pool = [preferred_model] + model_pool
            else:
                model_pool = [preferred_model] if preferred_model else [None]

            for m_idx, model_override in enumerate(model_pool):
                # Support both run_provider_fn(provider) and run_provider_fn(provider, model_override)
                def _call() -> Any:
                    try:
                        return run_provider_fn(provider, model_override)  # type: ignore[call-arg]
                    except TypeError as te:
                        if "positional argument" in str(te) or "unexpected keyword" in str(te):
                            return run_provider_fn(provider)
                        raise

                for attempt in range(1, max_attempts + 1):
                    try:
                        return _call()
                    except Exception as exc:
                        last_error = exc
                        status_code, retry_after = _extract_status_and_retry_after(exc)
                        rate_limited = status_code == 429 or "rate limit" in str(exc).lower()

                        if rate_limited and model_override and m_idx < len(model_pool) - 1:
                            cooldown = retry_after or 15.0
                            self._model_cooldowns[model_override] = time.monotonic() + cooldown
                            logger.warning(
                                "Groq model '%s' rate-limited (cooldown %.1fs); failing over immediately to '%s'",
                                model_override,
                                cooldown,
                                model_pool[m_idx + 1],
                            )
                            break

                        if attempt >= max_attempts or not _is_retryable_llm_error(exc):
                            break

                        delay = (
                            retry_after
                            if retry_after is not None
                            else min(8.0, 0.7 * (2 ** (attempt - 1)) + random.uniform(0.05, 0.35))
                        )
                        logger.warning(
                            "LLM call on '%s' (%s) failed (attempt %d/%d): %s — retrying in %.2fs",
                            provider,
                            model_override or "default",
                            attempt,
                            max_attempts,
                            exc,
                            delay,
                        )
                        self._reset_llm_client(provider, model_override)
                        time.sleep(delay)

            if p_idx < len(providers) - 1:
                logger.warning(
                    "Primary LLM provider '%s' failed after retries; failing over to '%s'",
                    provider,
                    providers[p_idx + 1],
                )

        assert last_error is not None
        raise last_error

    @staticmethod
    def _count_prompt_tokens(prompt_template: Any, prompt_values: Dict[str, Any], model_name: str) -> int:
        counter = get_token_counter()
        try:
            formatted = prompt_template.format_messages(**prompt_values)
            return counter.count_messages(formatted, model_name)
        except Exception:
            combined = "\n".join(f"{k}: {v}" for k, v in prompt_values.items())
            return counter.count_text(combined, model_name)

    def _invoke_tracked_chain(
        self,
        *,
        agent_name: str,
        task_name: str,
        prompt_template: Any,
        prompt_values: Dict[str, Any],
        parse_fn: Callable[[Any], Any],
        baseline_prompt_values: Optional[Dict[str, Any]] = None,
        frustration_level: int = 0,
        risk_score: int = 0,
        budget_allocated: Optional[int] = None,
        budget_truncated: bool = False,
        optimization_fallback: bool = False,
        return_metrics: bool = False,
    ) -> Any:
        routed = TaskModelRouter.route(
            task_name,
            self.provider,
            frustration_level=frustration_level,
            risk_score=risk_score,
        )
        counter = get_token_counter()
        default_model = settings.groq_model if self.provider == "groq" else "gpt-4o-mini"
        active_model = routed.model_name or default_model
        opt_in_tokens = self._count_prompt_tokens(prompt_template, prompt_values, active_model)
        base_in_tokens = (
            self._count_prompt_tokens(prompt_template, baseline_prompt_values, default_model)
            if baseline_prompt_values is not None
            else opt_in_tokens
        )
        base_in_tokens = max(base_in_tokens, opt_in_tokens)

        started = time.monotonic()
        used_model_holder: Dict[str, str] = {"model": active_model}
        raw_response_holder: Dict[str, Any] = {}

        def run_provider(provider: str, model_name: Optional[str] = None) -> Any:
            resolved_model = model_name or (settings.groq_model if provider == "groq" else "gpt-4o-mini")
            used_model_holder["model"] = resolved_model
            client = self._get_client_compat(provider, model_name, max_tokens=routed.max_output_tokens)
            response = (prompt_template | client).invoke(prompt_values)
            raw_response_holder["response"] = response
            return parse_fn(response)

        parsed = self._invoke_live_model(run_provider, preferred_model=routed.model_name)
        latency_ms = int((time.monotonic() - started) * 1000)
        raw_resp = raw_response_holder.get("response")
        used_model = used_model_holder["model"]

        prov_in, prov_out = extract_provider_token_usage(raw_resp)
        input_tokens = prov_in if prov_in is not None else opt_in_tokens
        if prov_out is not None:
            output_tokens = prov_out
        else:
            output_text = _clean_content(getattr(raw_resp, "content", ""))
            output_tokens = counter.count_text(output_text, used_model)

        est_cost = estimate_token_cost(used_model, input_tokens, output_tokens)
        base_cost = estimate_token_cost(default_model, max(base_in_tokens, input_tokens), output_tokens)
        metrics = AgentTokenMetrics(
            agent_name=agent_name,
            model_used=used_model,
            routing_tier=routed.routing_tier,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            total_tokens=input_tokens + output_tokens,
            baseline_input_tokens=max(base_in_tokens, input_tokens),
            tokens_saved=max(0, base_in_tokens - input_tokens),
            estimated_cost_usd=est_cost,
            baseline_cost_usd=max(base_cost, est_cost),
            cost_saved_usd=round(max(0.0, base_cost - est_cost), 8),
            latency_ms=latency_ms,
            budget_allocated=budget_allocated,
            max_output_tokens=routed.max_output_tokens,
            budget_truncated=budget_truncated,
            optimization_fallback_used=optimization_fallback,
        )
        telemetry = get_active_telemetry()
        if telemetry is not None:
            telemetry.record_agent(metrics)

        if return_metrics:
            return parsed, metrics
        return parsed

    def generate_customer_turn(
        self,
        session: Any,
        messages: Optional[List[Any]] = None,
        conversation_summary: str = "",
        turn_number: Optional[int] = None,
    ) -> CustomerSimulationOutput:
        msgs = messages or []
        customer_turn = turn_number or (
            sum(1 for item in msgs if _get_field(item, "sender").lower() == "customer") + 1
        )
        prompt_values = {
            "product_name": _get_field(session, "product_name") or "Product",
            "product_context": _get_field(session, "product_context"),
            "customer_scenario": _get_field(session, "customer_scenario") or "General inquiry",
            "persona": _get_field(session, "persona") or "Patient",
            "emotional_progression": _get_field(session, "emotional_progression") or "stable",
            "turn_number": customer_turn,
            "turn_guidance": get_turn_guidance(
                _get_field(session, "persona"),
                _get_field(session, "emotional_progression"),
                customer_turn,
            ),
            "conversation_history": format_conversation_history(msgs),
            "conversation_summary": conversation_summary,
            "format_instructions": customer_simulation_parser.get_format_instructions(),
        }

        def run_provider(provider: str, model_name: Optional[str] = None) -> CustomerSimulationOutput:
            response = (SIMULATOR_PROMPT | self._get_llm_client(provider, model_name)).invoke(prompt_values)
            raw_json = extract_json_from_response(_clean_content(response.content))
            data = _normalize_enum_fields(
                json.loads(raw_json),
                ("current_emotion", "conversation_state"),
            )
            data["turn_number"] = customer_turn
            return CustomerSimulationOutput.model_validate(data)

        return self._invoke_live_model(run_provider)

    def _get_rag_optimizer(self) -> RAGContextOptimizer:
        opt = getattr(self, "_rag_optimizer", None)
        if opt is None:
            opt = RAGContextOptimizer()
            self._rag_optimizer = opt
        return opt

    def _apply_input_budget(
        self,
        agent_name: str,
        sections: List[BudgetedSection],
        *,
        frustration_level: int = 0,
        has_kb_matches: bool = True,
        turn_count: int = 1,
    ) -> tuple[Dict[str, str], Optional[int], bool, bool]:
        budget = AdaptiveTokenBudgeter.allocate_input_budget(
            agent_name,
            frustration_level=frustration_level,
            has_kb_matches=has_kb_matches,
            turn_count=turn_count,
        )
        if budget is None:
            return {s.name: s.content for s in sections}, None, False, False
        routed = TaskModelRouter.route(
            agent_name,
            self.provider,
            frustration_level=frustration_level,
        )
        try:
            fitted, truncated = AdaptiveTokenBudgeter.fit_sections(
                sections,
                budget,
                model_name=routed.model_name,
            )
            return fitted, budget, truncated, False
        except Exception as exc:
            if not getattr(settings, "fallback_to_unoptimized_prompt", True):
                raise
            logger.warning("Adaptive token budgeting failed for '%s'; falling back to unoptimized prompt: %s", agent_name, exc)
            return {s.name: s.content for s in sections}, budget, False, True

    def analyze_customer_message(
        self,
        session: Any,
        customer_message: str,
        messages: Optional[List[Any]] = None,
        conversation_summary: str = "",
    ) -> TurnAnalysis:
        full_history = format_conversation_history(messages)
        opt_on = bool(settings.token_optimization_enabled and settings.token_budget_mode != "unbounded")
        full_format_instr = get_cached_format_instructions("turn_analysis", turn_analysis_parser, compact=False)
        opt_format_instr = get_cached_format_instructions("turn_analysis", turn_analysis_parser, compact=opt_on)
        product_name = _get_field(session, "product_name") or "Product"
        product_context = str(_get_field(session, "product_context") or "")

        baseline_values = {
            "product_name": product_name,
            "product_context": product_context,
            "customer_message": customer_message,
            "conversation_summary": conversation_summary,
            "conversation_history": full_history,
            "format_instructions": full_format_instr,
        }
        fitted, budget, truncated, opt_fb = self._apply_input_budget(
            "intent_sentiment",
            [
                BudgetedSection("customer_message", customer_message, priority=100, min_tokens=40),
                BudgetedSection("product_context", product_context, priority=85, min_tokens=20),
                BudgetedSection("conversation_summary", conversation_summary, priority=75, min_tokens=30),
                BudgetedSection("conversation_history", full_history, priority=40, min_tokens=40, preserve_tail=True),
            ],
            turn_count=len(messages or []) + 1,
        )
        prompt_values = {
            **baseline_values,
            **fitted,
            "format_instructions": opt_format_instr,
        }

        def parse_fn(response: Any) -> TurnAnalysis:
            raw_json = extract_json_from_response(_clean_content(response.content))
            data = _normalize_enum_fields(
                json.loads(raw_json),
                ("intent", "emotion", "satisfaction_trend"),
            )
            return TurnAnalysis.model_validate(data)

        return self._invoke_tracked_chain(
            agent_name="intent_sentiment",
            task_name="intent_sentiment",
            prompt_template=TURN_ANALYSIS_PROMPT,
            prompt_values=prompt_values,
            baseline_prompt_values=baseline_values,
            parse_fn=parse_fn,
            budget_allocated=budget,
            budget_truncated=truncated,
            optimization_fallback=opt_fb,
        )

    def rewrite_knowledge_query(
        self,
        session: Any,
        customer_message: str,
        messages: Optional[List[Any]] = None,
        conversation_summary: str = "",
    ) -> str:
        full_history = format_conversation_history(messages)
        product_name = _get_field(session, "product_name") or "Product"
        product_context = str(_get_field(session, "product_context") or "")

        baseline_values = {
            "product_name": product_name,
            "product_context": product_context,
            "customer_message": customer_message,
            "conversation_summary": conversation_summary,
            "conversation_history": full_history,
        }
        fitted, budget, truncated, opt_fb = self._apply_input_budget(
            "knowledge_query_rewrite",
            [
                BudgetedSection("customer_message", customer_message, priority=100, min_tokens=40),
                BudgetedSection("product_context", product_context, priority=80, min_tokens=20),
                BudgetedSection("conversation_summary", conversation_summary, priority=70, min_tokens=20),
                BudgetedSection("conversation_history", full_history, priority=30, min_tokens=20, preserve_tail=True),
            ],
            turn_count=len(messages or []) + 1,
        )
        prompt_values = {**baseline_values, **fitted}

        def parse_fn(response: Any) -> str:
            query = _clean_content(response.content).strip().strip('"')
            if not query:
                raise ValueError("The knowledge query rewriter returned an empty query")
            return query

        return self._invoke_tracked_chain(
            agent_name="knowledge_recommendation",
            task_name="knowledge_query_rewrite",
            prompt_template=KNOWLEDGE_QUERY_PROMPT,
            prompt_values=prompt_values,
            baseline_prompt_values=baseline_values,
            parse_fn=parse_fn,
            budget_allocated=budget,
            budget_truncated=truncated,
            optimization_fallback=opt_fb,
        )

    def build_knowledge_recommendation(
        self,
        session: Any,
        customer_message: str,
        query_used: str,
        chunks: List[Dict[str, Any]],
        messages: Optional[List[Any]] = None,
        conversation_summary: str = "",
    ) -> KnowledgeRecommendationOutput:
        if not chunks:
            return KnowledgeRecommendationOutput(
                query_used=query_used,
                no_relevant_result=True,
                summary="",
                recommendations=[],
            )

        raw_chunk_context = [
            {
                "chunk_id": str(chunk.get("id") or chunk.get("chunk_id") or ""),
                "source": str(chunk.get("source") or "unknown"),
                "score": round(float(chunk.get("score", 0.0) or 0.0), 4),
                "content": str(chunk.get("content") or chunk.get("snippet") or "")[:2500],
                "metadata": chunk.get("metadata") or {},
            }
            for chunk in chunks
        ]
        rag_opt = self._get_rag_optimizer().optimize(
            query=query_used or customer_message,
            chunks=raw_chunk_context,
            top_k=settings.rag_top_k,
        )
        telemetry = get_active_telemetry()
        if telemetry is not None:
            telemetry.record_rag_savings(rag_opt.original_tokens, rag_opt.optimized_tokens)

        if not rag_opt.chunks:
            return KnowledgeRecommendationOutput(
                query_used=query_used,
                no_relevant_result=True,
                summary="",
                recommendations=[],
            )

        chunk_context = rag_opt.chunks
        prompt_chunks = [
            {
                "chunk_id": c["chunk_id"],
                "source": c["source"],
                "title": str((c.get("metadata") or {}).get("title") or (c.get("metadata") or {}).get("document_title") or c["source"].rsplit("/", 1)[-1]),
                "section": str((c.get("metadata") or {}).get("section") or (c.get("metadata") or {}).get("page") or ""),
                "score": c["score"],
                "content": c["content"],
            }
            for c in chunk_context
        ]
        baseline_chunks = [
            {
                "chunk_id": c["chunk_id"],
                "source": c["source"],
                "title": str((c.get("metadata") or {}).get("title") or (c.get("metadata") or {}).get("document_title") or c["source"].rsplit("/", 1)[-1]),
                "section": str((c.get("metadata") or {}).get("section") or (c.get("metadata") or {}).get("page") or ""),
                "score": c["score"],
                "content": c["content"],
            }
            for c in raw_chunk_context
        ]

        product_name = _get_field(session, "product_name") or "Product"
        opt_on = bool(settings.token_optimization_enabled and settings.token_budget_mode != "unbounded")
        full_format_instr = get_cached_format_instructions("knowledge_selection", knowledge_selection_parser, compact=False)
        opt_format_instr = get_cached_format_instructions("knowledge_selection", knowledge_selection_parser, compact=opt_on)
        chunks_json = json.dumps(prompt_chunks, ensure_ascii=False, separators=(",", ":"))
        baseline_values = {
            "query_used": query_used,
            "product_name": product_name,
            "conversation_summary": conversation_summary,
            "customer_message": customer_message,
            "chunks": json.dumps(baseline_chunks, ensure_ascii=False),
            "format_instructions": full_format_instr,
        }
        fitted, budget, truncated, opt_fb = self._apply_input_budget(
            "knowledge_selection",
            [
                BudgetedSection("customer_message", customer_message, priority=100, min_tokens=30),
                BudgetedSection("chunks", chunks_json, priority=95, min_tokens=120),
                BudgetedSection("conversation_summary", conversation_summary, priority=50, min_tokens=20),
            ],
            has_kb_matches=bool(chunk_context),
            turn_count=len(messages or []) + 1,
        )
        prompt_values = {
            **baseline_values,
            **fitted,
            "format_instructions": opt_format_instr,
        }

        def parse_fn(response: Any) -> KnowledgeRecommendationOutput:
            raw_json = extract_json_from_response(_clean_content(response.content))
            selected = knowledge_selection_parser.parse(raw_json)
            by_id = {chunk["chunk_id"]: chunk for chunk in chunk_context if chunk["chunk_id"]}
            recommendations = []
            seen = set()
            for choice in selected.recommendations:
                chunk = by_id.get(choice.chunk_id)
                if chunk is None or choice.chunk_id in seen:
                    continue
                seen.add(choice.chunk_id)
                metadata = chunk.get("metadata") or {}
                source = chunk["source"]
                title = str(metadata.get("title") or metadata.get("document_title") or source.rsplit("/", 1)[-1])
                section = str(metadata.get("section") or metadata.get("page") or "")
                score = self._normalize_relevance_score(chunk["score"])
                recommendations.append(Recommendation(
                    chunk_id=choice.chunk_id,
                    title=title,
                    source=source,
                    section=section,
                    snippet=chunk["content"][:1200],
                    relevance_score=score,
                    type=choice.type,
                    reason=choice.reason,
                ))
            if selected.no_relevant_result:
                recommendations = []
            summary = selected.summary.strip() if recommendations else ""
            valid_citations = {
                f"[{chunk['source']}#{chunk['chunk_id']}]"
                for chunk in chunk_context
                if chunk["chunk_id"]
            }
            summary_citations = re.findall(r"\[[^\]]+#[^\]]+\]", summary)
            if summary and (
                not summary_citations
                or any(citation not in valid_citations for citation in summary_citations)
            ):
                summary = ""
            return KnowledgeRecommendationOutput(
                query_used=query_used,
                recommendations=recommendations,
                no_relevant_result=selected.no_relevant_result or not recommendations,
                summary=summary,
            )

        return self._invoke_tracked_chain(
            agent_name="knowledge_recommendation",
            task_name="knowledge_selection",
            prompt_template=KNOWLEDGE_SELECTION_PROMPT,
            prompt_values=prompt_values,
            baseline_prompt_values=baseline_values,
            parse_fn=parse_fn,
            budget_allocated=budget,
            budget_truncated=truncated,
            optimization_fallback=opt_fb or rag_opt.fallback_used,
        )

    @staticmethod
    def _normalize_relevance_score(score: Any) -> float:
        try:
            numeric_score = float(score)
        except (TypeError, ValueError):
            return 0.0
        if 0.0 <= numeric_score <= 1.0:
            return numeric_score
        return 1.0 / (1.0 + math.exp(-max(min(numeric_score, 30.0), -30.0)))

    def summarize_conversation_history(
        self,
        existing_summary: str,
        older_messages: Optional[List[Any]],
    ) -> str:
        prompt_values = {
            "existing_summary": existing_summary or "(none)",
            "older_history": format_conversation_history(older_messages),
        }

        def parse_fn(response: Any) -> str:
            summary = _clean_content(response.content).strip()
            if not summary:
                raise ValueError("Conversation summarization returned empty content")
            return summary[:2000]

        return self._invoke_tracked_chain(
            agent_name="shared_memory",
            task_name="history_summarization",
            prompt_template=HISTORY_SUMMARY_PROMPT,
            prompt_values=prompt_values,
            parse_fn=parse_fn,
        )

    def generate_customer_reply(
        self,
        session: Any,
        messages: Optional[List[Any]] = None,
    ) -> str:
        """Compatibility helper returning the text from the structured simulator output."""
        return self.generate_customer_turn(session, messages).customer_message

    def generate_coaching_report(
        self,
        session: Any,
        messages: Optional[List[Any]] = None,
    ) -> CoachingReportResponse:
        """
        Generates comprehensive CoachingReportResponse via a live LLM provider.
        Evaluates full conversation against professional customer support standards.
        """
        msgs = messages or []
        session_id = str(_get_field(session, "session_id") or "sess-default")
        product_name = _get_field(session, "product_name") or "Product"
        customer_scenario = _get_field(session, "customer_scenario") or "General inquiry"
        persona = _get_field(session, "persona") or "Patient"
        conversation_summary = _get_field(session, "conversation_summary") or ""
        summary_through_id = _get_field(session, "summary_through_message_id")
        if summary_through_id:
            summarized_index = next(
                (
                    index for index, item in enumerate(msgs)
                    if _get_field(item, "message_id") == summary_through_id
                ),
                None,
            )
            if summarized_index is not None:
                msgs = msgs[summarized_index + 1 :]

        formatted_history = format_conversation_history(msgs)
        format_instructions = coaching_report_parser.get_format_instructions()

        prompt_values = {
            "session_id": session_id,
            "product_name": product_name,
            "customer_scenario": customer_scenario,
            "persona": persona,
            "conversation_summary": conversation_summary,
            "conversation_history": formatted_history,
            "format_instructions": format_instructions,
        }

        def run_provider(provider: str, model_name: Optional[str] = None) -> CoachingReportResponse:
            client = self._get_llm_client(provider, model_name)
            chain = COACHING_REPORT_PROMPT | client
            response = chain.invoke(prompt_values)
            raw_text = _clean_content(response.content)
            json_str = extract_json_from_response(raw_text)

            data = json.loads(json_str)
            short_id = session_id.split("-")[-1] if "-" in session_id else session_id[:8]
            report_data = {
                **data,
                "report_id": data.get("report_id") or f"REP-{short_id.upper()}",
                "session_id": session_id,
            }
            return CoachingReportResponse.model_validate(report_data)

        return self._invoke_live_model(run_provider)

    @staticmethod
    def _normalize_claim_text(text: str) -> str:
        normalized = re.sub(r"[-_/]+", " ", (text or "").lower())
        normalized = re.sub(r"\b(minutes|hours|hrs|days|weeks|months|years)\b", lambda m: m.group(1).rstrip("s"), normalized)
        normalized = re.sub(r"\bhr\b", "hour", normalized)
        return re.sub(r"\s+", " ", normalized).strip()

    @classmethod
    def _build_allowed_grounding_text(
        cls,
        session: Any,
        customer_message: str,
        knowledge_recommendation: Any,
        messages: Optional[List[Any]] = None,
    ) -> str:
        parts: List[str] = [
            str(_get_field(session, "product_name") or ""),
            str(_get_field(session, "product_context") or ""),
            str(customer_message or ""),
            format_conversation_history(messages),
        ]
        recs = (
            knowledge_recommendation.get("recommendations", [])
            if isinstance(knowledge_recommendation, dict)
            else getattr(knowledge_recommendation, "recommendations", [])
        ) or []
        summary = (
            knowledge_recommendation.get("summary", "")
            if isinstance(knowledge_recommendation, dict)
            else getattr(knowledge_recommendation, "summary", "")
        ) or ""
        parts.append(str(summary))
        for rec in recs:
            parts.append(str(_get_field(rec, "title", "")))
            parts.append(str(_get_field(rec, "section", "")))
            parts.append(str(_get_field(rec, "snippet", "")))
            parts.append(str(_get_field(rec, "reason", "")))
        return cls._normalize_claim_text(" ".join(parts))

    @classmethod
    def find_ungrounded_claims(cls, reply_text: str, allowed_text: str) -> List[str]:
        """Detect numeric timelines, prices, or refund percentages absent from retrieved KB and context."""
        if not reply_text:
            return []
        patterns = (
            r"\b\d+(?:\s*(?:-|to)\s*\d+)?\s*(?:business\s+)?(?:minute|min|hour|hr|day|week|month|year)s?\b",
            r"\b\d+(?:\s*-\s*\d+)?-(?:hour|hr|day|week|month|year)\b",
            r"\$\s*\d+(?:\.\d{1,2})?",
            r"\b\d+%\s*(?:off|discount|refund|credit)\b",
        )
        normalized_allowed = cls._normalize_claim_text(allowed_text)
        ungrounded: List[str] = []
        seen = set()
        for pattern in patterns:
            for match in re.finditer(pattern, reply_text, flags=re.IGNORECASE):
                raw = match.group(0).strip()
                norm = cls._normalize_claim_text(raw)
                if norm and norm not in normalized_allowed and norm not in seen:
                    seen.add(norm)
                    ungrounded.append(raw)
        return ungrounded

    @staticmethod
    def _safe_grounded_fallback_reply(
        turn_analysis: Any,
        knowledge_recommendation: Any,
        product_name: str,
        *,
        alternative: bool = False,
    ) -> str:
        emotion = str(_get_field(turn_analysis, "emotion", "calm")).lower()
        frustration = int(_get_field(turn_analysis, "frustration_level", 0) or 0)
        empathy_prefix = (
            f"I completely understand why this is frustrating with your {product_name}, and I want to help sort it out right away."
            if (frustration >= 5 or emotion in {"angry", "frustrated", "worried"})
            else f"Thank you for reaching out about your {product_name}."
        )
        recs = (
            knowledge_recommendation.get("recommendations", [])
            if isinstance(knowledge_recommendation, dict)
            else getattr(knowledge_recommendation, "recommendations", [])
        ) or []
        no_result = (
            knowledge_recommendation.get("no_relevant_result", True)
            if isinstance(knowledge_recommendation, dict)
            else getattr(knowledge_recommendation, "no_relevant_result", True)
        )
        if not no_result and recs:
            top_snippet = str(_get_field(recs[0], "snippet", "")).strip()
            if alternative:
                return f"{empathy_prefix} Based on our support guide: {top_snippet[:240]} Could you confirm if you have tried this or share your order details so I can assist further?"
            return f"{empathy_prefix} Here is what our support documentation recommends: {top_snippet[:280]} Please let me know if this helps or share any additional details."
        if alternative:
            return f"{empathy_prefix} Could you please share your order ID and a brief summary of what happened so I can verify the exact policy and next steps for you?"
        return f"{empathy_prefix} I want to make sure I give you accurate information rather than guessing. Could you share your order number or any extra details while I verify the applicable policy and next steps?"

    def suggest_coaching_response(
        self,
        session: Any,
        customer_message: str,
        turn_analysis: Any,
        knowledge_recommendation: Any,
        messages: Optional[List[Any]] = None,
        conversation_summary: str = "",
    ) -> CoachingSuggestionOutput:
        """Stage 2 Coaching & Response Suggestion Agent — Suggestion Mode."""
        product_name = _get_field(session, "product_name") or "Product"
        product_context = str(_get_field(session, "product_context") or "")
        full_history = format_conversation_history(messages)
        turn_analysis_json = format_turn_analysis(turn_analysis)
        knowledge_json = format_knowledge_recommendations(knowledge_recommendation)
        opt_on = bool(settings.token_optimization_enabled and settings.token_budget_mode != "unbounded")
        full_format_instr = get_cached_format_instructions("coaching_suggestion", coaching_suggestion_parser, compact=False)
        opt_format_instr = get_cached_format_instructions("coaching_suggestion", coaching_suggestion_parser, compact=opt_on)

        recs = (
            knowledge_recommendation.get("recommendations", [])
            if isinstance(knowledge_recommendation, dict)
            else getattr(knowledge_recommendation, "recommendations", [])
        ) or []
        by_id = {
            str(_get_field(rec, "chunk_id", "")): rec
            for rec in recs
            if _get_field(rec, "chunk_id", "")
        }
        frustration = int(_get_field(turn_analysis, "frustration_level", 0) or 0)

        baseline_values = {
            "product_name": product_name,
            "product_context": product_context,
            "persona": _get_field(session, "persona") or "Standard",
            "customer_message": customer_message,
            "conversation_summary": conversation_summary,
            "conversation_history": full_history,
            "turn_analysis_json": turn_analysis_json,
            "knowledge_recommendation_json": knowledge_json,
            "format_instructions": full_format_instr,
        }
        fitted, budget, truncated, opt_fb = self._apply_input_budget(
            "coaching_suggestion",
            [
                BudgetedSection("customer_message", customer_message, priority=100, min_tokens=40),
                BudgetedSection("turn_analysis_json", turn_analysis_json, priority=95, min_tokens=60),
                BudgetedSection("knowledge_recommendation_json", knowledge_json, priority=95, min_tokens=80),
                BudgetedSection("product_context", product_context, priority=80, min_tokens=20),
                BudgetedSection("conversation_summary", conversation_summary, priority=75, min_tokens=30),
                BudgetedSection("conversation_history", full_history, priority=40, min_tokens=40, preserve_tail=True),
            ],
            frustration_level=frustration,
            has_kb_matches=bool(recs),
            turn_count=len(messages or []) + 1,
        )
        prompt_values = {**baseline_values, **fitted, "format_instructions": opt_format_instr}

        allowed_text = self._build_allowed_grounding_text(
            session, customer_message, knowledge_recommendation, messages
        )

        def parse_fn(response: Any) -> CoachingSuggestionOutput:
            raw_json = extract_json_from_response(_clean_content(response.content))
            data = json.loads(raw_json)
            if not isinstance(data, dict):
                raise ValueError("Coaching suggestion output must be a JSON object")

            data["mode"] = "suggestion"
            raw_ids = data.get("grounded_chunk_ids") or []
            verified_ids: List[str] = []
            verified_citations: List[str] = []
            for cid in raw_ids:
                cid_str = str(cid)
                if cid_str in by_id and cid_str not in verified_ids:
                    verified_ids.append(cid_str)
                    src = str(_get_field(by_id[cid_str], "source", "knowledge_base"))
                    verified_citations.append(f"[{src}#{cid_str}]")

            if not verified_ids and by_id:
                for cit in data.get("grounding_citations") or []:
                    if "#" in str(cit):
                        candidate_id = str(cit).strip("[]").split("#", 1)[-1]
                        if candidate_id in by_id and candidate_id not in verified_ids:
                            verified_ids.append(candidate_id)
                            src = str(_get_field(by_id[candidate_id], "source", "knowledge_base"))
                            verified_citations.append(f"[{src}#{candidate_id}]")

            knowledge_gaps = [str(g).strip() for g in (data.get("knowledge_gaps") or []) if str(g).strip()]
            suggested_reply = str(data.get("suggested_reply") or "").strip()
            alternative_reply = str(data.get("alternative_reply") or "").strip()

            ungrounded_primary = self.find_ungrounded_claims(suggested_reply, allowed_text)
            if not suggested_reply or ungrounded_primary:
                if ungrounded_primary:
                    knowledge_gaps.append(
                        f"Removed ungrounded claim(s) from primary suggestion: {', '.join(ungrounded_primary)}"
                    )
                suggested_reply = self._safe_grounded_fallback_reply(
                    turn_analysis, knowledge_recommendation, product_name, alternative=False
                )

            ungrounded_alt = self.find_ungrounded_claims(alternative_reply, allowed_text)
            if not alternative_reply or ungrounded_alt:
                if ungrounded_alt:
                    knowledge_gaps.append(
                        f"Removed ungrounded claim(s) from alternative suggestion: {', '.join(ungrounded_alt)}"
                    )
                alternative_reply = self._safe_grounded_fallback_reply(
                    turn_analysis, knowledge_recommendation, product_name, alternative=True
                )

            no_relevant = (
                knowledge_recommendation.get("no_relevant_result", True)
                if isinstance(knowledge_recommendation, dict)
                else getattr(knowledge_recommendation, "no_relevant_result", True)
            )
            if no_relevant and not knowledge_gaps:
                knowledge_gaps.append("No relevant knowledge base document retrieved; do not promise unverified timelines or policies.")

            recs_list = [
                str(item).strip()
                for item in (data.get("improvement_recommendations") or [])
                if str(item).strip()
            ]
            coaching_tip = str(data.get("coaching_tip") or "").strip()
            if not coaching_tip:
                coaching_tip = recs_list[0] if recs_list else "Acknowledge customer feelings first and stick strictly to verified KB facts."
            if not recs_list:
                recs_list = [coaching_tip]

            return CoachingSuggestionOutput(
                mode="suggestion",
                suggested_reply=suggested_reply,
                alternative_reply=alternative_reply,
                suggested_replies=[suggested_reply, alternative_reply] if alternative_reply != suggested_reply else [suggested_reply],
                coaching_tip=coaching_tip,
                improvement_recommendations=recs_list,
                grounding_citations=verified_citations,
                grounded_chunk_ids=verified_ids,
                is_grounded=True,
                knowledge_gaps=list(dict.fromkeys(knowledge_gaps)),
            )

        return self._invoke_tracked_chain(
            agent_name="coaching_suggestion",
            task_name="coaching_suggestion",
            prompt_template=COACHING_SUGGESTION_PROMPT,
            prompt_values=prompt_values,
            baseline_prompt_values=baseline_values,
            parse_fn=parse_fn,
            frustration_level=frustration,
            budget_allocated=budget,
            budget_truncated=truncated,
            optimization_fallback=opt_fb,
        )

    def evaluate_agent_reply(
        self,
        session: Any,
        customer_message: str,
        actual_reply: str,
        turn_analysis: Any,
        knowledge_recommendation: Any,
        messages: Optional[List[Any]] = None,
        conversation_summary: str = "",
        evaluated_message_id: Optional[str] = None,
    ) -> ReplyEvaluationOutput:
        """Coaching & Response Suggestion Agent — Evaluation Mode."""
        product_name = _get_field(session, "product_name") or "Product"
        product_context = str(_get_field(session, "product_context") or "")
        full_history = format_conversation_history(messages)
        turn_analysis_json = format_turn_analysis(turn_analysis)
        knowledge_json = format_knowledge_recommendations(knowledge_recommendation)
        opt_on = bool(settings.token_optimization_enabled and settings.token_budget_mode != "unbounded")
        full_format_instr = get_cached_format_instructions("reply_evaluation", reply_evaluation_parser, compact=False)
        opt_format_instr = get_cached_format_instructions("reply_evaluation", reply_evaluation_parser, compact=opt_on)

        recs = (
            knowledge_recommendation.get("recommendations", [])
            if isinstance(knowledge_recommendation, dict)
            else getattr(knowledge_recommendation, "recommendations", [])
        ) or []
        by_id = {
            str(_get_field(rec, "chunk_id", "")): rec
            for rec in recs
            if _get_field(rec, "chunk_id", "")
        }
        frustration = int(_get_field(turn_analysis, "frustration_level", 0) or 0)

        baseline_values = {
            "product_name": product_name,
            "product_context": product_context,
            "customer_message": customer_message,
            "actual_reply": actual_reply,
            "conversation_summary": conversation_summary,
            "conversation_history": full_history,
            "turn_analysis_json": turn_analysis_json,
            "knowledge_recommendation_json": knowledge_json,
            "format_instructions": full_format_instr,
        }
        fitted, budget, truncated, opt_fb = self._apply_input_budget(
            "reply_evaluation",
            [
                BudgetedSection("customer_message", customer_message, priority=100, min_tokens=40),
                BudgetedSection("actual_reply", actual_reply, priority=100, min_tokens=40),
                BudgetedSection("turn_analysis_json", turn_analysis_json, priority=90, min_tokens=60),
                BudgetedSection("knowledge_recommendation_json", knowledge_json, priority=90, min_tokens=80),
                BudgetedSection("product_context", product_context, priority=80, min_tokens=20),
                BudgetedSection("conversation_summary", conversation_summary, priority=70, min_tokens=30),
                BudgetedSection("conversation_history", full_history, priority=35, min_tokens=30, preserve_tail=True),
            ],
            frustration_level=frustration,
            has_kb_matches=bool(recs),
            turn_count=len(messages or []) + 1,
        )
        prompt_values = {**baseline_values, **fitted, "format_instructions": opt_format_instr}

        allowed_text = self._build_allowed_grounding_text(
            session, customer_message, knowledge_recommendation, messages
        )
        detected_ungrounded = self.find_ungrounded_claims(actual_reply, allowed_text)

        def _clamp_score(val: Any, default: int = 3) -> int:
            try:
                num = int(round(float(val)))
            except (TypeError, ValueError):
                return default
            return max(1, min(5, num))

        def parse_fn(response: Any) -> ReplyEvaluationOutput:
            raw_json = extract_json_from_response(_clean_content(response.content))
            data = json.loads(raw_json)
            if not isinstance(data, dict):
                raise ValueError("Reply evaluation output must be a JSON object")

            raw_scores = data.get("evaluation_scores") or data.get("scores") or {}
            tone = _clamp_score(raw_scores.get("tone"))
            empathy = _clamp_score(raw_scores.get("empathy"))
            clarity = _clamp_score(raw_scores.get("clarity"))
            accuracy = _clamp_score(raw_scores.get("accuracy"))

            llm_invented = bool(data.get("invented_claims_detected", False))
            invented_claims = llm_invented or bool(detected_ungrounded)

            issues: List[EvaluationIssue] = []
            for raw_issue in data.get("issues") or []:
                if not isinstance(raw_issue, dict):
                    continue
                dim = str(raw_issue.get("dimension") or "accuracy").strip().lower()
                if dim not in {"tone", "empathy", "clarity", "accuracy", "policy_grounding"}:
                    dim = "accuracy"
                sev = str(raw_issue.get("severity") or "medium").strip().lower()
                if sev not in {"low", "medium", "high"}:
                    sev = "medium"
                desc = str(raw_issue.get("description") or "").strip()
                if desc:
                    issues.append(
                        EvaluationIssue(
                            dimension=dim,  # type: ignore[arg-type]
                            severity=sev,  # type: ignore[arg-type]
                            description=desc,
                            evidence=str(raw_issue.get("evidence") or "").strip(),
                        )
                    )

            if detected_ungrounded:
                accuracy = min(accuracy, 2)
                if not any(i.dimension in {"accuracy", "policy_grounding"} for i in issues):
                    issues.append(
                        EvaluationIssue(
                            dimension="policy_grounding",
                            severity="high",
                            description="Actual reply contains policy, fee, or timeline claims not found in retrieved knowledge.",
                            evidence=", ".join(detected_ungrounded),
                        )
                    )
            elif llm_invented:
                accuracy = min(accuracy, 2)

            scores = EvaluationScores(
                tone=tone,
                empathy=empathy,
                clarity=clarity,
                accuracy=accuracy,
                overall=round((tone + empathy + clarity + accuracy) / 4.0, 2),
            )

            improvements = [
                str(item).strip()
                for item in (data.get("improvement_recommendations") or [])
                if str(item).strip()
            ]
            if detected_ungrounded:
                improvements.append(
                    f"Remove unverified timeline/policy claims ({', '.join(detected_ungrounded)}) unless confirmed in retrieved documentation."
                )

            coaching_tip = str(data.get("coaching_tip") or "").strip()
            if not coaching_tip:
                coaching_tip = improvements[0] if improvements else "Keep responses empathetic, concise, and strictly grounded in retrieved documentation."
            if not improvements and (scores.overall < 5.0 or issues):
                improvements = [coaching_tip]

            verified_citations: List[str] = []
            for cit in data.get("grounding_citations") or []:
                if "#" in str(cit):
                    cid = str(cit).strip("[]").split("#", 1)[-1]
                    if cid in by_id:
                        src = str(_get_field(by_id[cid], "source", "knowledge_base"))
                        formatted = f"[{src}#{cid}]"
                        if formatted not in verified_citations:
                            verified_citations.append(formatted)
            if not verified_citations and by_id:
                for cid, rec in list(by_id.items())[:2]:
                    src = str(_get_field(rec, "source", "knowledge_base"))
                    verified_citations.append(f"[{src}#{cid}]")

            raw_suggested = [
                str(s).strip()
                for s in (data.get("suggested_replies") or [])
                if str(s).strip()
            ]
            safe_suggested: List[str] = []
            for cand in raw_suggested:
                if not self.find_ungrounded_claims(cand, allowed_text):
                    safe_suggested.append(cand)
            if not safe_suggested:
                safe_suggested.append(
                    self._safe_grounded_fallback_reply(
                        turn_analysis, knowledge_recommendation, product_name, alternative=False
                    )
                )

            return ReplyEvaluationOutput(
                mode="evaluation",
                evaluated_message_id=evaluated_message_id,
                actual_reply=actual_reply,
                evaluation_scores=scores,
                issues=issues,
                improvement_recommendations=list(dict.fromkeys(improvements)),
                coaching_tip=coaching_tip,
                suggested_replies=safe_suggested,
                grounding_citations=verified_citations,
                invented_claims_detected=invented_claims,
            )

        evaluated, metrics = self._invoke_tracked_chain(
            agent_name="reply_evaluation",
            task_name="reply_evaluation",
            prompt_template=REPLY_EVALUATION_PROMPT,
            prompt_values=prompt_values,
            baseline_prompt_values=baseline_values,
            parse_fn=parse_fn,
            frustration_level=frustration,
            budget_allocated=budget,
            budget_truncated=truncated,
            optimization_fallback=opt_fb,
            return_metrics=True,
        )
        return evaluated.model_copy(update={"token_usage": metrics})

    def assess_escalation_risk(
        self,
        session: Any,
        customer_message: str,
        turn_analysis: Any,
        knowledge_recommendation: Any,
        rule_score: int,
        rule_signals: List[str],
        repeated_request_detected: bool,
        sentiment_trajectory: str,
        reply_evaluations: Optional[List[Dict[str, Any]]] = None,
        messages: Optional[List[Any]] = None,
        conversation_summary: str = "",
    ) -> EscalationRiskLLMOutput:
        """Stage 2 Escalation Risk Monitor Agent — LLM contextual reasoning component."""
        product_name = _get_field(session, "product_name") or "Product"
        product_context = str(_get_field(session, "product_context") or "")
        full_history = format_conversation_history(messages)
        turn_analysis_json = format_turn_analysis(turn_analysis)
        knowledge_json = format_knowledge_recommendations(knowledge_recommendation)
        reply_evals_json = json.dumps(reply_evaluations or [], ensure_ascii=False, separators=(",", ":"))
        rule_signals_json = json.dumps(rule_signals, ensure_ascii=False, separators=(",", ":"))
        opt_on = bool(settings.token_optimization_enabled and settings.token_budget_mode != "unbounded")
        full_format_instr = get_cached_format_instructions("escalation_risk", escalation_risk_parser, compact=False)
        opt_format_instr = get_cached_format_instructions("escalation_risk", escalation_risk_parser, compact=opt_on)
        frustration = int(_get_field(turn_analysis, "frustration_level", 0) or 0)

        baseline_values = {
            "product_name": product_name,
            "product_context": product_context,
            "persona": _get_field(session, "persona") or "Standard",
            "customer_message": customer_message,
            "conversation_summary": conversation_summary,
            "conversation_history": full_history,
            "turn_analysis_json": turn_analysis_json,
            "sentiment_trajectory": sentiment_trajectory or "No earlier turns",
            "reply_evaluations_json": reply_evals_json,
            "knowledge_recommendation_json": knowledge_json,
            "rule_score": int(rule_score),
            "repeated_request_detected": str(bool(repeated_request_detected)).lower(),
            "rule_signals_json": rule_signals_json,
            "format_instructions": full_format_instr,
        }
        fitted, budget, truncated, opt_fb = self._apply_input_budget(
            "escalation_risk",
            [
                BudgetedSection("customer_message", customer_message, priority=100, min_tokens=40),
                BudgetedSection("turn_analysis_json", turn_analysis_json, priority=95, min_tokens=60),
                BudgetedSection("reply_evaluations_json", reply_evals_json, priority=90, min_tokens=40),
                BudgetedSection("rule_signals_json", rule_signals_json, priority=90, min_tokens=30),
                BudgetedSection("conversation_summary", conversation_summary, priority=80, min_tokens=30),
                BudgetedSection("knowledge_recommendation_json", knowledge_json, priority=65, min_tokens=50),
                BudgetedSection("conversation_history", full_history, priority=40, min_tokens=40, preserve_tail=True),
            ],
            frustration_level=frustration,
            turn_count=len(messages or []) + 1,
        )
        prompt_values = {**baseline_values, **fitted, "format_instructions": opt_format_instr}

        def parse_fn(response: Any) -> EscalationRiskLLMOutput:
            raw_json = extract_json_from_response(_clean_content(response.content))
            data = json.loads(raw_json)
            if not isinstance(data, dict):
                raise ValueError("Escalation risk output must be a JSON object")

            raw_score = data.get("llm_score", data.get("risk_score", rule_score))
            try:
                llm_score = max(0, min(100, int(round(float(raw_score)))))
            except (TypeError, ValueError):
                llm_score = max(0, min(100, int(rule_score)))

            reasoning = str(data.get("reasoning") or "").strip()
            if not reasoning:
                reasoning = (
                    f"Rule baseline scored {rule_score}/100 based on: {', '.join(rule_signals[:3])}."
                    if rule_signals
                    else f"Customer escalation risk evaluated at {llm_score}/100."
                )

            signals = [
                str(item).strip()
                for item in (data.get("contributing_signals") or [])
                if str(item).strip()
            ]
            strategies = [
                str(item).strip()
                for item in (data.get("recommended_strategies") or [])
                if str(item).strip()
            ]
            if not strategies:
                strategies = [
                    "Acknowledge the customer's frustration explicitly and summarize the issue to confirm understanding.",
                    "Provide a clear, verified next step grounded in support documentation or escalate with full context.",
                ]

            return EscalationRiskLLMOutput(
                llm_score=llm_score,
                reasoning=reasoning,
                contributing_signals=signals,
                recommended_strategies=strategies,
            )

        return self._invoke_tracked_chain(
            agent_name="escalation_risk",
            task_name="escalation_risk",
            prompt_template=ESCALATION_RISK_PROMPT,
            prompt_values=prompt_values,
            baseline_prompt_values=baseline_values,
            parse_fn=parse_fn,
            frustration_level=frustration,
            risk_score=rule_score,
            budget_allocated=budget,
            budget_truncated=truncated,
            optimization_fallback=opt_fb,
        )
