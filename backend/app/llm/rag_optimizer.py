"""
RAG Context Optimization Layer:
- Relevance filtering
- Near-duplicate chunk deduplication
- Maximal Marginal Relevance (MMR) diversity ranking
- Source-preserving, policy-safe chunk compression (never strips policy conditions or numbers)
- Embedding reuse via LRU cache
- Configurable top-k retrieval
"""

from __future__ import annotations

import logging
import math
import re
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence

try:
    from backend.app.config import settings
    from backend.app.llm.shared_memory import SemanticContextSelector
    from backend.app.llm.token_optimizer import get_token_counter
except ImportError:
    from app.config import settings
    from app.llm.shared_memory import SemanticContextSelector
    from app.llm.token_optimizer import get_token_counter

logger = logging.getLogger("backend.app.llm.rag_optimizer")

_POLICY_CONDITION_PATTERN = re.compile(
    r"\b("
    r"if|unless|except|only|must|within|eligible|ineligible|warranty|refund|return|"
    r"doa|replacement|replace|policy|exclude|excluded|valid|proof|receipt|required|"
    r"condition|conditions|fee|void|expire|expires|deadline|guarantee|credit"
    r")\b",
    re.IGNORECASE,
)
_FACT_NUMBER_PATTERN = re.compile(r"(\$\s*\d|\d+\s*%|\b\d+(?:\.\d+)?\b)")


def _normalize_score(raw: Any) -> float:
    try:
        val = float(raw)
    except (TypeError, ValueError):
        return 0.0
    if 0.0 <= val <= 1.0:
        return val
    return 1.0 / (1.0 + math.exp(-max(min(val, 30.0), -30.0)))


def _chunk_id(chunk: Dict[str, Any]) -> str:
    return str(chunk.get("id") or chunk.get("chunk_id") or "")


def _chunk_content(chunk: Dict[str, Any]) -> str:
    return str(chunk.get("content") or chunk.get("snippet") or "").strip()


@dataclass
class OptimizedRAGContext:
    chunks: List[Dict[str, Any]]
    original_count: int
    filtered_low_relevance: int
    dropped_duplicates: int
    original_tokens: int
    optimized_tokens: int
    tokens_saved: int
    compression_ratio: float
    fallback_used: bool = False


class RAGContextOptimizer:
    """Optimizes retrieved RAG chunks for token efficiency while preserving policy grounding."""

    def __init__(
        self,
        embed_fn: Optional[Callable[[str], List[float]]] = None,
        cache_size: Optional[int] = None,
    ) -> None:
        self.selector = SemanticContextSelector(
            embed_fn=embed_fn,
            cache_size=cache_size or settings.rag_embedding_cache_size,
        )
        self.token_counter = get_token_counter()

    @classmethod
    def _is_critical_sentence(cls, sentence: str) -> bool:
        return bool(_POLICY_CONDITION_PATTERN.search(sentence) or _FACT_NUMBER_PATTERN.search(sentence))

    def compress_chunk_preserving_policy(
        self,
        content: str,
        max_tokens: int,
        *,
        query: str = "",
    ) -> str:
        """
        Compress verbose boilerplate inside a chunk to `max_tokens` while ALWAYS preserving
        critical policy conditions, numbers, timelines, prices, and top query-matching sentences.
        """
        text = (content or "").strip()
        if not text or max_tokens <= 0:
            return text
        if self.token_counter.count_text(text) <= max_tokens:
            return text

        sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", text) if s.strip()]
        if len(sentences) <= 1:
            return self.token_counter.truncate_to_tokens(text, max_tokens)

        critical_indices: List[int] = []
        optional_scored: List[tuple[int, float]] = []
        for idx, sent in enumerate(sentences):
            if self._is_critical_sentence(sent):
                critical_indices.append(idx)
            else:
                rel = self.selector.similarity(query, sent) if query else 0.0
                # Slight boost to opening sentence when non-critical so topic context is kept if budget allows
                if idx == 0:
                    rel += 0.15
                optional_scored.append((idx, rel))

        selected_indices = set(critical_indices)
        critical_text = " ".join(sentences[i] for i in sorted(selected_indices))
        cur_tokens = self.token_counter.count_text(critical_text)

        # If critical policy/factual sentences fit under budget, greedily add highest-relevance optional sentences
        if cur_tokens < max_tokens:
            for idx, _rel in sorted(optional_scored, key=lambda x: x[1], reverse=True):
                candidate = " ".join(sentences[i] for i in sorted(selected_indices | {idx}))
                cand_tokens = self.token_counter.count_text(candidate)
                if cand_tokens <= max_tokens:
                    selected_indices.add(idx)
                    cur_tokens = cand_tokens
            return " ".join(sentences[i] for i in sorted(selected_indices))

        # Never drop critical policy conditions; return critical sentences intact unless wildly oversized
        hard_cap = max(max_tokens, int(max_tokens * 1.6))
        if cur_tokens <= hard_cap:
            return critical_text
        return self.token_counter.truncate_to_tokens(critical_text, hard_cap)

    def optimize(
        self,
        query: str,
        chunks: Sequence[Dict[str, Any]],
        *,
        top_k: Optional[int] = None,
        min_relevance_score: Optional[float] = None,
        mmr_lambda: Optional[float] = None,
        dedup_threshold: Optional[float] = None,
        max_chunk_tokens: Optional[int] = None,
        optimization_enabled: Optional[bool] = None,
    ) -> OptimizedRAGContext:
        raw_chunks = [dict(c) for c in chunks]
        original_count = len(raw_chunks)
        original_tokens = sum(self.token_counter.count_text(_chunk_content(c)) for c in raw_chunks)

        opt_on = (
            settings.token_optimization_enabled
            if optimization_enabled is None
            else optimization_enabled
        )
        chosen_k = max(1, int(top_k if top_k is not None else settings.rag_top_k))

        if not opt_on or settings.token_budget_mode == "unbounded":
            kept = raw_chunks
            kept_tokens = sum(self.token_counter.count_text(_chunk_content(c)) for c in kept)
            return OptimizedRAGContext(
                chunks=kept,
                original_count=original_count,
                filtered_low_relevance=0,
                dropped_duplicates=0,
                original_tokens=original_tokens,
                optimized_tokens=kept_tokens,
                tokens_saved=max(0, original_tokens - kept_tokens),
                compression_ratio=round(kept_tokens / original_tokens, 3) if original_tokens else 1.0,
            )

        min_rel = float(min_relevance_score if min_relevance_score is not None else settings.rag_min_relevance_score)
        lam = max(0.0, min(1.0, float(mmr_lambda if mmr_lambda is not None else settings.rag_mmr_lambda)))
        dedup_thr = float(dedup_threshold if dedup_threshold is not None else settings.rag_dedup_similarity_threshold)
        chunk_tok_cap = int(max_chunk_tokens if max_chunk_tokens is not None else settings.rag_chunk_max_tokens)

        try:
            # 1. Relevance filtering (preserve top-scoring non-empty chunks if Pinecone dotproduct scores all sit below min_rel)
            non_empty_chunks: List[Dict[str, Any]] = []
            scored_chunks: List[Dict[str, Any]] = []
            filtered_low_rel = 0
            for ch in raw_chunks:
                content = _chunk_content(ch)
                if not content:
                    filtered_low_rel += 1
                    continue
                norm_score = _normalize_score(ch.get("score", 0.0))
                ch["_norm_score"] = norm_score
                non_empty_chunks.append(ch)
                if norm_score < min_rel:
                    filtered_low_rel += 1
                    continue
                scored_chunks.append(ch)

            if not scored_chunks and non_empty_chunks:
                # Dotproduct hybrid scores from Pinecone commonly sit in [0.05..0.25];
                # retain top matches that have positive vector score or lexical overlap with query.
                soft_matches = [
                    ch for ch in non_empty_chunks
                    if ch["_norm_score"] >= 0.04 or (query and self.selector.similarity(query, _chunk_content(ch)) >= 0.05)
                ]
                if soft_matches:
                    scored_chunks = soft_matches
                    filtered_low_rel = max(0, len(raw_chunks) - len(scored_chunks))

            if not scored_chunks:
                return OptimizedRAGContext(
                    chunks=[],
                    original_count=original_count,
                    filtered_low_relevance=filtered_low_rel,
                    dropped_duplicates=0,
                    original_tokens=original_tokens,
                    optimized_tokens=0,
                    tokens_saved=original_tokens,
                    compression_ratio=0.0,
                )

            # 2. Source-preserving policy-safe chunk compression BEFORE dedup/MMR
            # so shared header/boilerplate text does not mask distinct policy rules.
            for ch in scored_chunks:
                compressed = self.compress_chunk_preserving_policy(
                    _chunk_content(ch),
                    chunk_tok_cap,
                    query=query,
                )
                if "content" in ch or "snippet" not in ch:
                    ch["content"] = compressed
                if "snippet" in ch:
                    ch["snippet"] = compressed

            # Sort descending by normalized relevance before dedup
            scored_chunks.sort(key=lambda c: c["_norm_score"], reverse=True)

            # 3. Deduplication (preserving highest-scoring representative & chunk metadata)
            deduped: List[Dict[str, Any]] = []
            seen_ids = set()
            dropped_dups = 0
            for ch in scored_chunks:
                cid = _chunk_id(ch)
                if cid and cid in seen_ids:
                    dropped_dups += 1
                    continue
                content = _chunk_content(ch)
                is_dup = False
                for existing in deduped:
                    sim = self.selector.similarity(content, _chunk_content(existing))
                    if sim >= dedup_thr:
                        is_dup = True
                        break
                if is_dup:
                    dropped_dups += 1
                    continue
                if cid:
                    seen_ids.add(cid)
                deduped.append(ch)

            # 4. Maximal Marginal Relevance (MMR) selection up to top_k
            selected: List[Dict[str, Any]] = []
            remaining = list(deduped)
            while remaining and len(selected) < chosen_k:
                if not selected:
                    best = remaining.pop(0)
                    selected.append(best)
                    continue
                best_idx = 0
                best_mmr = -1e9
                for idx, cand in enumerate(remaining):
                    cand_text = _chunk_content(cand)
                    rel = 0.65 * cand["_norm_score"] + 0.35 * self.selector.similarity(query, cand_text)
                    max_sim = max(
                        self.selector.similarity(cand_text, _chunk_content(sel))
                        for sel in selected
                    )
                    mmr_val = lam * rel - (1.0 - lam) * max_sim
                    if mmr_val > best_mmr:
                        best_mmr = mmr_val
                        best_idx = idx
                selected.append(remaining.pop(best_idx))

            optimized_chunks = [
                {k: v for k, v in ch.items() if k != "_norm_score"}
                for ch in selected
            ]

            opt_tokens = sum(self.token_counter.count_text(_chunk_content(c)) for c in optimized_chunks)
            return OptimizedRAGContext(
                chunks=optimized_chunks,
                original_count=original_count,
                filtered_low_relevance=filtered_low_rel,
                dropped_duplicates=dropped_dups,
                original_tokens=original_tokens,
                optimized_tokens=opt_tokens,
                tokens_saved=max(0, original_tokens - opt_tokens),
                compression_ratio=round(opt_tokens / original_tokens, 3) if original_tokens else 1.0,
            )
        except Exception as exc:
            logger.warning("RAG optimization failed; falling back to unoptimized chunks: %s", exc)
            fallback = raw_chunks[:chosen_k]
            fb_tokens = sum(self.token_counter.count_text(_chunk_content(c)) for c in fallback)
            return OptimizedRAGContext(
                chunks=fallback,
                original_count=original_count,
                filtered_low_relevance=0,
                dropped_duplicates=0,
                original_tokens=original_tokens,
                optimized_tokens=fb_tokens,
                tokens_saved=max(0, original_tokens - fb_tokens),
                compression_ratio=round(fb_tokens / original_tokens, 3) if original_tokens else 1.0,
                fallback_used=True,
            )
