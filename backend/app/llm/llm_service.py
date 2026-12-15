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
    SIMULATOR_PROMPT,
    TURN_ANALYSIS_PROMPT,
    KNOWLEDGE_QUERY_PROMPT,
    KNOWLEDGE_SELECTION_PROMPT,
    HISTORY_SUMMARY_PROMPT,
    customer_simulation_parser,
    turn_analysis_parser,
    knowledge_selection_parser,
    coaching_report_parser,
    extract_json_from_response,
    format_conversation_history,
    get_turn_guidance,
)
from backend.app.schemas.agent_outputs import (
    CustomerSimulationOutput,
    KnowledgeRecommendationOutput,
    Recommendation,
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

    def _get_llm_client(self, provider: str, model_name: Optional[str] = None) -> Any:
        """Returns cached LLM client for the given provider and optional model override."""
        resolved_model = model_name or (settings.groq_model if provider == "groq" else "gpt-4o-mini")
        cache_key = f"{provider}:{resolved_model}"
        with self._client_lock:
            cached = self._clients.get(cache_key)
            if cached is not None:
                return cached

        key = self._get_api_key(provider)
        if not key:
            raise ValueError(f"No valid API key configured for provider '{provider}'")

        timeout = float(getattr(settings, "llm_request_timeout", 30.0))
        if provider == "groq":
            from langchain_groq import ChatGroq
            client = ChatGroq(
                model=resolved_model,
                api_key=key,
                temperature=0.1,
                timeout=timeout,
                max_retries=0,
            )
        elif provider == "openai":
            from langchain_openai import ChatOpenAI
            client = ChatOpenAI(
                model=resolved_model,
                api_key=key,
                temperature=0.1,
                timeout=timeout,
                max_retries=0,
            )
        else:
            raise ValueError(f"Unknown provider: {provider}")

        with self._client_lock:
            self._clients[cache_key] = client
        return client

    def _candidate_providers(self) -> List[str]:
        providers = [self.provider]
        secondary = "openai" if self.provider == "groq" else "groq"
        if self._get_api_key(secondary):
            providers.append(secondary)
        return providers

    def _invoke_live_model(self, run_provider_fn: Callable[[str], Any]) -> Any:
        """Invoke configured LLM with automatic model-pool rotation, retries, and provider failover."""
        max_attempts = max(1, int(getattr(settings, "llm_max_retries", 3)))
        providers = self._candidate_providers()
        last_error: Optional[Exception] = None

        for p_idx, provider in enumerate(providers):
            model_pool = self._groq_model_candidates() if provider == "groq" else [None]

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

    def analyze_customer_message(
        self,
        session: Any,
        customer_message: str,
        messages: Optional[List[Any]] = None,
        conversation_summary: str = "",
    ) -> TurnAnalysis:
        prompt_values = {
            "product_name": _get_field(session, "product_name") or "Product",
            "product_context": _get_field(session, "product_context"),
            "customer_message": customer_message,
            "conversation_summary": conversation_summary,
            "conversation_history": format_conversation_history(messages),
            "format_instructions": turn_analysis_parser.get_format_instructions(),
        }

        def run_provider(provider: str, model_name: Optional[str] = None) -> TurnAnalysis:
            response = (TURN_ANALYSIS_PROMPT | self._get_llm_client(provider, model_name)).invoke(prompt_values)
            raw_json = extract_json_from_response(_clean_content(response.content))
            data = _normalize_enum_fields(
                json.loads(raw_json),
                ("intent", "emotion", "satisfaction_trend"),
            )
            return TurnAnalysis.model_validate(data)

        return self._invoke_live_model(run_provider)

    def rewrite_knowledge_query(
        self,
        session: Any,
        customer_message: str,
        messages: Optional[List[Any]] = None,
        conversation_summary: str = "",
    ) -> str:
        prompt_values = {
            "product_name": _get_field(session, "product_name") or "Product",
            "product_context": _get_field(session, "product_context"),
            "customer_message": customer_message,
            "conversation_summary": conversation_summary,
            "conversation_history": format_conversation_history(messages),
        }

        def run_provider(provider: str, model_name: Optional[str] = None) -> str:
            response = (KNOWLEDGE_QUERY_PROMPT | self._get_llm_client(provider, model_name)).invoke(prompt_values)
            query = _clean_content(response.content).strip().strip('"')
            if not query:
                raise ValueError("The knowledge query rewriter returned an empty query")
            return query

        return self._invoke_live_model(run_provider)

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

        chunk_context = [
            {
                "chunk_id": str(chunk.get("id") or chunk.get("chunk_id") or ""),
                "source": str(chunk.get("source") or "unknown"),
                "score": round(float(chunk.get("score", 0.0) or 0.0), 4),
                "content": str(chunk.get("content") or chunk.get("snippet") or "")[:550],
                "metadata": chunk.get("metadata") or {},
            }
            for chunk in chunks
        ]
        # Send only compact fields in the LLM prompt to stay well under Groq TPM budgets
        prompt_chunks = [
            {
                "chunk_id": c["chunk_id"],
                "source": c["source"],
                "title": str(c["metadata"].get("title") or c["metadata"].get("document_title") or c["source"].rsplit("/", 1)[-1]),
                "section": str(c["metadata"].get("section") or c["metadata"].get("page") or ""),
                "score": c["score"],
                "content": c["content"],
            }
            for c in chunk_context
        ]
        prompt_values = {
            "query_used": query_used,
            "product_name": _get_field(session, "product_name") or "Product",
            "conversation_summary": conversation_summary,
            "customer_message": customer_message,
            "chunks": json.dumps(prompt_chunks, ensure_ascii=False),
            "format_instructions": knowledge_selection_parser.get_format_instructions(),
        }

        def run_provider(provider: str, model_name: Optional[str] = None) -> KnowledgeRecommendationOutput:
            response = (KNOWLEDGE_SELECTION_PROMPT | self._get_llm_client(provider, model_name)).invoke(prompt_values)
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
                metadata = chunk["metadata"]
                source = chunk["source"]
                title = str(metadata.get("title") or metadata.get("document_title") or source.rsplit("/", 1)[-1])
                section = str(metadata.get("section") or metadata.get("page") or "")
                score = self._normalize_relevance_score(chunk["score"])
                recommendations.append(Recommendation(
                    chunk_id=choice.chunk_id,
                    title=title,
                    source=source,
                    section=section,
                    snippet=chunk["content"][:700],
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

        return self._invoke_live_model(run_provider)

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

        def run_provider(provider: str, model_name: Optional[str] = None) -> str:
            response = (HISTORY_SUMMARY_PROMPT | self._get_llm_client(provider, model_name)).invoke(prompt_values)
            summary = _clean_content(response.content).strip()
            if not summary:
                raise ValueError("Conversation summarization returned empty content")
            return summary[:2000]

        return self._invoke_live_model(run_provider)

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
