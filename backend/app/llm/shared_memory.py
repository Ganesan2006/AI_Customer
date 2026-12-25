"""
Shared Conversation Memory & Semantic Context Selection:
- Preserves the full original transcript in the database untouched.
- Maintains a sliding window of recent messages.
- Recursively compresses older turns into SharedConversationMemory
  (summary, unresolved_issues, customer_commitments, escalation_history).
- Uses semantic context selection (cached embeddings / cosine similarity) to pull
  relevant older messages outside the sliding window when needed.
"""

from __future__ import annotations

import json
import logging
import math
import re
import threading
from collections import Counter, OrderedDict
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

try:
    from backend.app.config import settings
    from backend.app.llm.token_optimizer import get_token_counter
    from backend.app.schemas.agent_outputs import SharedConversationMemory
except ImportError:
    from app.config import settings
    from app.llm.token_optimizer import get_token_counter
    from app.schemas.agent_outputs import SharedConversationMemory

logger = logging.getLogger("backend.app.llm.shared_memory")

_COMMITMENT_PATTERNS = (
    r"\b(?:i|we)\s+(?:will|can|am going to|'ll)\s+[^.!?]{4,90}",
    r"\b(?:we have|i have|i've|we've)\s+(?:initiated|arranged|generated|sent|escalated|scheduled)\s+[^.!?]{4,90}",
)
_ESCALATION_MSG_CUES = (
    "manager",
    "supervisor",
    "escalate",
    "lawyer",
    "chargeback",
    "unacceptable",
    "cancel",
)


def _field(obj: Any, key: str, default: Any = None) -> Any:
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


class SemanticContextSelector:
    """Selects semantically relevant older messages outside the sliding window using cached vectors."""

    def __init__(
        self,
        embed_fn: Optional[Callable[[str], List[float]]] = None,
        cache_size: int = 256,
    ) -> None:
        self._embed_fn = embed_fn
        self._cache_size = max(16, cache_size)
        self._lock = threading.Lock()
        self._vec_cache: OrderedDict[str, Dict[str, float]] = OrderedDict()
        self._dense_cache: OrderedDict[str, np.ndarray] = OrderedDict()

    @staticmethod
    def _tokenize(text: str) -> List[str]:
        tokens = re.findall(r"[a-z0-9]{2,}", (text or "").lower())
        bigrams = [f"{tokens[i]}_{tokens[i + 1]}" for i in range(len(tokens) - 1)]
        return tokens + bigrams

    def _sparse_vec(self, text: str) -> Dict[str, float]:
        key = (text or "").strip().lower()
        with self._lock:
            cached = self._vec_cache.get(key)
            if cached is not None:
                self._vec_cache.move_to_end(key)
                return cached
        counts = Counter(self._tokenize(key))
        norm = math.sqrt(sum(v * v for v in counts.values())) or 1.0
        vec = {k: v / norm for k, v in counts.items()}
        with self._lock:
            self._vec_cache[key] = vec
            if len(self._vec_cache) > self._cache_size:
                self._vec_cache.popitem(last=False)
        return vec

    def _dense_vec(self, text: str) -> Optional[np.ndarray]:
        if self._embed_fn is None:
            return None
        key = (text or "").strip().lower()
        with self._lock:
            cached = self._dense_cache.get(key)
            if cached is not None:
                self._dense_cache.move_to_end(key)
                return cached
        raw = np.asarray(self._embed_fn(text), dtype=np.float32)
        norm = float(np.linalg.norm(raw)) or 1.0
        vec = raw / norm
        with self._lock:
            self._dense_cache[key] = vec
            if len(self._dense_cache) > self._cache_size:
                self._dense_cache.popitem(last=False)
        return vec

    def similarity(self, text_a: str, text_b: str) -> float:
        if not text_a or not text_b:
            return 0.0
        da = self._dense_vec(text_a)
        db = self._dense_vec(text_b)
        if da is not None and db is not None:
            return float(np.clip(np.dot(da, db), 0.0, 1.0))

        va = self._sparse_vec(text_a)
        vb = self._sparse_vec(text_b)
        if len(va) > len(vb):
            va, vb = vb, va
        dot = sum(val * vb.get(tok, 0.0) for tok, val in va.items())
        return float(max(0.0, min(1.0, dot)))

    def select_relevant_messages(
        self,
        query: str,
        older_messages: Sequence[Dict[str, Any]],
        *,
        top_k: int = 3,
        min_similarity: float = 0.12,
    ) -> List[Dict[str, Any]]:
        if not query or not older_messages or top_k <= 0:
            return []
        scored: List[Tuple[int, float, Dict[str, Any]]] = []
        for idx, msg in enumerate(older_messages):
            text = str(_field(msg, "message_text", "") or "")
            sim = self.similarity(query, text)
            if sim >= min_similarity:
                scored.append((idx, sim, msg))
        scored.sort(key=lambda item: item[1], reverse=True)
        chosen = sorted(scored[:top_k], key=lambda item: item[0])
        return [item[2] for item in chosen]


@dataclass
class PreparedConversationContext:
    shared_memory: SharedConversationMemory
    sliding_window_messages: List[Dict[str, Any]]
    semantic_older_messages: List[Dict[str, Any]]
    selected_history: List[Dict[str, Any]]
    formatted_memory: str
    memory_updated: bool
    baseline_history_tokens: int
    optimized_history_tokens: int


class SharedMemoryManager:
    """
    Manages shared conversation memory (summary, unresolved issues, customer commitments,
    escalation history), sliding-window retention, recursive summarization, and semantic selection.
    """

    def __init__(
        self,
        semantic_selector: Optional[SemanticContextSelector] = None,
    ) -> None:
        self.semantic_selector = semantic_selector or SemanticContextSelector()
        self.token_counter = get_token_counter()

    @staticmethod
    def load_memory(session: Any) -> SharedConversationMemory:
        raw_summary = str(_field(session, "conversation_summary", "") or "").strip()
        through_id = _field(session, "summary_through_message_id")
        if raw_summary.startswith("{"):
            try:
                parsed = json.loads(raw_summary)
                if isinstance(parsed, dict):
                    parsed.setdefault("summary_through_message_id", through_id)
                    return SharedConversationMemory.model_validate(parsed)
            except Exception:
                pass
        return SharedConversationMemory(
            summary=raw_summary,
            summary_through_message_id=through_id,
        )

    @staticmethod
    def serialize_memory(memory: SharedConversationMemory) -> str:
        return json.dumps(memory.model_dump(mode="json"), ensure_ascii=False)

    @staticmethod
    def as_prompt_summary(raw_summary: str) -> str:
        """Normalize a stored conversation_summary (JSON or plain text) into readable prompt text."""
        text = (raw_summary or "").strip()
        if not text:
            return ""
        if text.startswith("{"):
            mem = SharedMemoryManager.load_memory({"conversation_summary": text})
            return SharedMemoryManager.format_memory_for_prompt(mem)
        return text

    @staticmethod
    def format_memory_for_prompt(memory: SharedConversationMemory) -> str:
        parts: List[str] = []
        if memory.summary:
            parts.append(f"Summary: {memory.summary}")
        if memory.unresolved_issues:
            parts.append("Unresolved issues: " + "; ".join(memory.unresolved_issues[-4:]))
        if memory.customer_commitments:
            parts.append("Commitments made: " + "; ".join(memory.customer_commitments[-4:]))
        if memory.escalation_history:
            parts.append("Escalation history: " + "; ".join(memory.escalation_history[-4:]))
        return "\n".join(parts) if parts else "(No prior conversation memory.)"

    @staticmethod
    def _extract_durable_signals(
        messages: Sequence[Dict[str, Any]],
        prior_turn_outputs: Sequence[Dict[str, Any]] = (),
        existing: Optional[SharedConversationMemory] = None,
    ) -> Tuple[List[str], List[str], List[str]]:
        unresolved = list(existing.unresolved_issues) if existing else []
        commitments = list(existing.customer_commitments) if existing else []
        escalations = list(existing.escalation_history) if existing else []

        for msg in messages:
            sender = str(_field(msg, "sender", "")).lower()
            text = str(_field(msg, "message_text", "") or "").strip()
            if not text:
                continue
            if sender == "customer":
                lower = text.lower()
                if any(w in lower for w in ("resolved", "fixed", "works now", "thank you so much", "that solved")):
                    # Keep unresolved list concise if customer confirms resolution
                    if unresolved:
                        unresolved = unresolved[1:]
                elif any(
                    w in lower
                    for w in ("still", "broken", "buzz", "refund", "cancel", "issue", "problem", "error", "not working", "charge", "delay")
                ):
                    snippet = text[:120].rstrip()
                    if snippet not in unresolved:
                        unresolved.append(snippet)
                if any(cue in lower for cue in _ESCALATION_MSG_CUES):
                    esc_note = f"Customer escalation cue: '{text[:90]}'"
                    if esc_note not in escalations:
                        escalations.append(esc_note)
            elif sender == "employee":
                for pattern in _COMMITMENT_PATTERNS:
                    for m in re.finditer(pattern, text, flags=re.IGNORECASE):
                        phrase = m.group(0).strip()
                        if phrase and phrase not in commitments:
                            commitments.append(phrase[:120])

        for row in prior_turn_outputs:
            risk = _field(row, "escalation_risk")
            if risk:
                level = str(_field(risk, "risk_level", "low")).lower()
                score = int(_field(risk, "risk_score", 0) or 0)
                turn_no = _field(row, "turn_number", "?")
                if level in {"high", "critical"} or score >= 70:
                    entry = f"Turn {turn_no}: {level.upper()} risk ({score}/100)"
                    if entry not in escalations:
                        escalations.append(entry)

        return unresolved[-5:], commitments[-5:], escalations[-5:]

    def _extractive_compress(
        self,
        existing: SharedConversationMemory,
        older_messages: Sequence[Dict[str, Any]],
        prior_turn_outputs: Sequence[Dict[str, Any]],
        turn_count: int,
    ) -> SharedConversationMemory:
        lines: List[str] = []
        if existing.summary:
            lines.append(existing.summary)
        for msg in older_messages:
            sender = "Cust" if str(_field(msg, "sender", "")).lower() == "customer" else "Agent"
            text = str(_field(msg, "message_text", "") or "").strip()
            if text:
                lines.append(f"{sender}: {text[:110]}")
        combined = " | ".join(lines)
        max_tokens = settings.memory_summary_max_tokens
        compressed = self.token_counter.truncate_to_tokens(combined, max_tokens, preserve_tail=True)

        unresolved, commitments, escalations = self._extract_durable_signals(
            older_messages, prior_turn_outputs, existing
        )
        last_id = str(_field(older_messages[-1], "message_id", "") or existing.summary_through_message_id or "") or None
        return SharedConversationMemory(
            summary=compressed,
            summary_through_message_id=last_id,
            unresolved_issues=unresolved,
            customer_commitments=commitments,
            escalation_history=escalations,
            last_updated_turn=max(existing.last_updated_turn, turn_count),
        )

    def prepare_context(
        self,
        session: Any,
        full_messages: Sequence[Dict[str, Any]],
        current_query: str,
        *,
        prior_turn_outputs: Sequence[Dict[str, Any]] = (),
        summarize_fn: Optional[Callable[[SharedConversationMemory, List[Dict[str, Any]]], SharedConversationMemory]] = None,
        optimization_enabled: Optional[bool] = None,
    ) -> PreparedConversationContext:
        opt_on = (
            settings.token_optimization_enabled
            if optimization_enabled is None
            else optimization_enabled
        )
        msgs = list(full_messages)
        baseline_tokens = self.token_counter.count_messages(msgs)

        memory = self.load_memory(session)
        turn_count = sum(1 for m in msgs if str(_field(m, "sender", "")).lower() == "customer")

        if not opt_on or settings.token_budget_mode == "unbounded":
            unresolved, commitments, escalations = self._extract_durable_signals(
                msgs, prior_turn_outputs, memory
            )
            updated_mem = memory.model_copy(
                update={
                    "unresolved_issues": unresolved,
                    "customer_commitments": commitments,
                    "escalation_history": escalations,
                    "last_updated_turn": max(memory.last_updated_turn, turn_count),
                }
            )
            return PreparedConversationContext(
                shared_memory=updated_mem,
                sliding_window_messages=msgs,
                semantic_older_messages=[],
                selected_history=msgs,
                formatted_memory=self.format_memory_for_prompt(updated_mem),
                memory_updated=False,
                baseline_history_tokens=baseline_tokens,
                optimized_history_tokens=baseline_tokens,
            )

        window_size = max(2, settings.memory_recent_window_messages)
        summary_trigger = max(window_size + 1, settings.memory_summary_trigger_messages)
        history_budget = max(200, settings.memory_history_token_budget)

        # Find messages after summary_through_message_id
        pending = msgs
        if memory.summary_through_message_id:
            idx = next(
                (
                    i
                    for i, m in enumerate(msgs)
                    if str(_field(m, "message_id", "")) == str(memory.summary_through_message_id)
                ),
                None,
            )
            if idx is not None:
                pending = msgs[idx + 1 :]

        # Keep recent sliding window bounded by both message count and token budget
        recent_window: List[Dict[str, Any]] = []
        for msg in reversed(pending[-window_size:]):
            candidate = [msg, *recent_window]
            if recent_window and self.token_counter.count_messages(candidate) > history_budget:
                break
            recent_window = candidate

        recent_ids = {str(_field(m, "message_id", "")) for m in recent_window}
        older_unsummarized = [m for m in pending if str(_field(m, "message_id", "")) not in recent_ids]
        older_pool = [m for m in msgs if str(_field(m, "message_id", "")) not in recent_ids]

        memory_updated = False
        need_recursive_summary = bool(older_unsummarized) and (
            len(pending) >= summary_trigger
            or self.token_counter.count_messages(pending) > history_budget
        )

        if need_recursive_summary:
            if summarize_fn is not None:
                try:
                    memory = summarize_fn(memory, older_unsummarized)
                    unresolved, commitments, escalations = self._extract_durable_signals(
                        older_unsummarized, prior_turn_outputs, memory
                    )
                    memory = memory.model_copy(
                        update={
                            "unresolved_issues": unresolved,
                            "customer_commitments": commitments,
                            "escalation_history": escalations,
                            "summary_through_message_id": str(
                                _field(older_unsummarized[-1], "message_id", "") or memory.summary_through_message_id or ""
                            ) or None,
                            "last_updated_turn": max(memory.last_updated_turn, turn_count),
                        }
                    )
                except Exception as exc:
                    logger.warning("Recursive LLM summarization failed; using extractive compression: %s", exc)
                    memory = self._extractive_compress(memory, older_unsummarized, prior_turn_outputs, turn_count)
            else:
                memory = self._extractive_compress(memory, older_unsummarized, prior_turn_outputs, turn_count)
            memory_updated = True
        else:
            # Refresh durable signals from recent turns & escalation rows without altering summary pointer
            unresolved, commitments, escalations = self._extract_durable_signals(
                recent_window, prior_turn_outputs, memory
            )
            if (
                unresolved != memory.unresolved_issues
                or commitments != memory.customer_commitments
                or escalations != memory.escalation_history
            ):
                memory = memory.model_copy(
                    update={
                        "unresolved_issues": unresolved,
                        "customer_commitments": commitments,
                        "escalation_history": escalations,
                        "last_updated_turn": max(memory.last_updated_turn, turn_count),
                    }
                )
                memory_updated = True

        # Semantic selection from older turns outside the sliding window
        semantic_older: List[Dict[str, Any]] = []
        if older_pool and settings.semantic_context_top_k > 0:
            semantic_older = self.semantic_selector.select_relevant_messages(
                query=current_query,
                older_messages=older_pool,
                top_k=settings.semantic_context_top_k,
            )

        selected_history = [*semantic_older, *recent_window]
        # Ensure selected_history + formatted_memory respects history_budget
        formatted_memory = self.format_memory_for_prompt(memory)
        mem_tokens = self.token_counter.count_text(formatted_memory)
        remaining_hist_budget = max(120, history_budget - mem_tokens)
        while semantic_older and self.token_counter.count_messages(selected_history) > remaining_hist_budget:
            semantic_older.pop(0)
            selected_history = [*semantic_older, *recent_window]

        optimized_tokens = mem_tokens + self.token_counter.count_messages(selected_history)
        return PreparedConversationContext(
            shared_memory=memory,
            sliding_window_messages=recent_window,
            semantic_older_messages=semantic_older,
            selected_history=selected_history,
            formatted_memory=formatted_memory,
            memory_updated=memory_updated,
            baseline_history_tokens=baseline_tokens,
            optimized_history_tokens=optimized_tokens,
        )
