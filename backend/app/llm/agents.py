import asyncio
import logging
import re
from typing import Any, List, Optional

try:
    from backend.app.config import settings
    from backend.app.llm.llm_service import LiveLLMService, get_llm_service
    from backend.app.schemas.agent_outputs import (
        EscalationAlertState,
        EscalationRiskOutput,
        KnowledgeRecommendationOutput,
        TurnAnalysis,
        classify_escalation_risk_level,
    )
except ImportError:
    from app.config import settings
    from app.llm.llm_service import LiveLLMService, get_llm_service
    from app.schemas.agent_outputs import (
        EscalationAlertState,
        EscalationRiskOutput,
        KnowledgeRecommendationOutput,
        TurnAnalysis,
        classify_escalation_risk_level,
    )

logger = logging.getLogger("backend.app.llm.agents")


class IntentSentimentAnalysisAgent:
    def __init__(self, llm_service: Optional[LiveLLMService] = None):
        self.llm_service = llm_service or get_llm_service()

    def analyze(
        self,
        session: Any,
        customer_message: str,
        history: Optional[List[Any]] = None,
        conversation_summary: str = "",
    ) -> TurnAnalysis:
        return self.llm_service.analyze_customer_message(
            session=session,
            customer_message=customer_message,
            messages=history,
            conversation_summary=conversation_summary,
        )


class KnowledgeRecommendationAgent:
    def __init__(
        self,
        llm_service: Optional[LiveLLMService] = None,
        rag_client: Optional[Any] = None,
    ):
        self.llm_service = llm_service or get_llm_service()
        if rag_client is None:
            try:
                from backend.app.services.rag_client import get_rag_client
            except ImportError:
                from app.services.rag_client import get_rag_client
            rag_client = get_rag_client()
        self.rag_client = rag_client

    async def recommend(
        self,
        session: Any,
        customer_message: str,
        history: Optional[List[Any]] = None,
        conversation_summary: str = "",
    ) -> KnowledgeRecommendationOutput:
        try:
            query_used = await asyncio.to_thread(
                self.llm_service.rewrite_knowledge_query,
                session,
                customer_message,
                history,
                conversation_summary,
            )
        except Exception as exc:
            try:
                from backend.app.services.agent_errors import is_rate_limited
            except ImportError:
                from app.services.agent_errors import is_rate_limited
            if is_rate_limited(exc):
                raise
            logger.warning("Knowledge query rewrite failed; using customer message directly: %s", exc)
            query_used = customer_message.strip()[:300]

        session_id = str(session.get("session_id") if isinstance(session, dict) else session.session_id)
        configured_top_k = max(5, int(getattr(settings, "rag_top_k", 5)))
        retrieval = await self.rag_client.retrieve_recommendation_context(
            query=query_used,
            session_id=session_id,
            top_k=configured_top_k,
            rewrite_query=False,
            summarize=False,
        )

        try:
            return await asyncio.to_thread(
                self.llm_service.build_knowledge_recommendation,
                session,
                customer_message,
                query_used,
                retrieval.get("chunks", []),
                history,
                conversation_summary,
            )
        except Exception as exc:
            try:
                from backend.app.services.agent_errors import is_rate_limited
            except ImportError:
                from app.services.agent_errors import is_rate_limited
            if is_rate_limited(exc):
                raise
            logger.warning(
                "Knowledge selection failed for session '%s'; degrading gracefully: %s",
                session_id,
                exc,
            )
            return KnowledgeRecommendationOutput(
                query_used=query_used,
                recommendations=[],
                no_relevant_result=True,
                summary="",
            )


class EscalationRiskMonitorAgent:
    """
    Stage 2 Escalation Risk Monitor Agent.
    Combines rule-based signals (conversation history, sentiment trends, repeated requests,
    agent reply evaluations, and escalation language) with LLM contextual reasoning to score
    customer escalation risk (0-100), classify Low/Medium/High/Critical, recommend strategies,
    and prevent repeated alerts across consecutive High/Critical turns.
    """

    _ESCALATION_PHRASES = (
        "manager",
        "supervisor",
        "escalate",
        "lawyer",
        "attorney",
        "chargeback",
        "dispute",
        "bbb",
        "better business bureau",
        "legal action",
        "cancel my",
        "never buying",
        "unacceptable",
        "waste of time",
        "scam",
        "sue",
        "refund now",
    )

    _REPEAT_PHRASES = (
        "already told you",
        "already said",
        "told you before",
        "still not working",
        "still broken",
        "same issue",
        "same problem",
        "how many times",
        "multiple times",
        "second time",
        "third time",
        "once again",
    )

    def __init__(
        self,
        llm_service: Optional[LiveLLMService] = None,
        threshold: Optional[int] = None,
        use_llm: bool = True,
    ):
        self._llm_service = llm_service
        self.use_llm = use_llm
        configured = threshold if threshold is not None else getattr(settings, "escalation_risk_threshold", 70)
        self.threshold = max(0, min(100, int(configured)))

    def _resolve_llm_service(self) -> Optional[LiveLLMService]:
        if not self.use_llm:
            return None
        if self._llm_service is not None:
            return self._llm_service
        try:
            self._llm_service = get_llm_service()
            return self._llm_service
        except Exception as exc:
            logger.debug("LiveLLMService unavailable for EscalationRiskMonitorAgent; using rule-based mode: %s", exc)
            return None

    @staticmethod
    def _field(obj: Any, key: str, default: Any = None) -> Any:
        return obj.get(key, default) if isinstance(obj, dict) else getattr(obj, key, default)

    @staticmethod
    def _tokens(text: str) -> set[str]:
        return {tok for tok in re.findall(r"[a-z0-9]{4,}", (text or "").lower())}

    def _detect_repeated_request(
        self,
        customer_message: str,
        current_intent: str,
        history: Optional[List[Any]],
        prior_turn_outputs: Optional[List[Any]],
    ) -> tuple[bool, Optional[str]]:
        msg_lower = (customer_message or "").lower()
        for phrase in self._REPEAT_PHRASES:
            if phrase in msg_lower:
                return True, f"Customer indicated repeated issue ('{phrase}')"

        prior_customer_msgs = [
            str(self._field(m, "message_text", ""))
            for m in (history or [])
            if str(self._field(m, "sender", "")).lower() == "customer"
            and str(self._field(m, "message_text", "")).strip() != customer_message.strip()
        ]
        cur_tokens = self._tokens(customer_message)
        if cur_tokens and prior_customer_msgs:
            for prev_text in prior_customer_msgs:
                prev_tokens = self._tokens(prev_text)
                if not prev_tokens:
                    continue
                overlap = len(cur_tokens & prev_tokens) / max(1, len(cur_tokens | prev_tokens))
                if overlap >= 0.45:
                    return True, "Repeated customer request detected across conversation turns"

        if current_intent not in {"general_inquiry", "other"} and prior_turn_outputs:
            same_intent_turns = sum(
                1
                for row in prior_turn_outputs
                if str(self._field(self._field(row, "turn_analysis", {}), "intent", "")).lower() == current_intent
            )
            if same_intent_turns >= 2:
                return True, f"Intent '{current_intent}' repeated across {same_intent_turns + 1} turns"

        return False, None

    def _extract_rule_signals(
        self,
        customer_message: str,
        turn_analysis: TurnAnalysis | dict[str, Any],
        knowledge_recommendation: KnowledgeRecommendationOutput | dict[str, Any],
        history: Optional[List[Any]] = None,
        prior_turn_outputs: Optional[List[Any]] = None,
        reply_evaluations: Optional[List[Any]] = None,
    ) -> dict[str, Any]:
        frustration = int(self._field(turn_analysis, "frustration_level", 0) or 0)
        emotion = str(self._field(turn_analysis, "emotion", "calm")).lower()
        trend = str(self._field(turn_analysis, "satisfaction_trend", "stable")).lower()
        intent = str(self._field(turn_analysis, "intent", "other")).lower()
        no_kb = bool(self._field(knowledge_recommendation, "no_relevant_result", False))

        score = max(0, min(40, frustration * 4))
        signals: List[str] = []
        if frustration >= 7:
            signals.append(f"High frustration ({frustration}/10)")
        elif frustration >= 5:
            signals.append(f"Elevated frustration ({frustration}/10)")

        emotion_weights = {
            "angry": 25,
            "frustrated": 15,
            "worried": 8,
            "confused": 5,
            "calm": 0,
            "satisfied": -5,
        }
        score += emotion_weights.get(emotion, 0)
        if emotion in {"angry", "frustrated"}:
            signals.append(f"Customer emotion: {emotion}")

        if trend == "declining":
            score += 14
            signals.append("Declining satisfaction trend")
        elif trend == "stable" and frustration >= 4:
            score += 3
        elif trend == "improving":
            score -= 6

        # Multi-turn sentiment trajectory from prior turns
        trajectory_parts: List[str] = []
        prior_frustrations: List[int] = []
        for idx, row in enumerate(prior_turn_outputs or [], start=1):
            ta = self._field(row, "turn_analysis")
            if ta:
                pf = int(self._field(ta, "frustration_level", 0) or 0)
                pe = str(self._field(ta, "emotion", "calm")).lower()
                prior_frustrations.append(pf)
                trajectory_parts.append(f"T{idx}: {pe} ({pf}/10)")
        trajectory_parts.append(f"Current: {emotion} ({frustration}/10)")
        sentiment_trajectory = " -> ".join(trajectory_parts)

        if prior_frustrations:
            delta = frustration - prior_frustrations[-1]
            if delta >= 2:
                score += 8
                signals.append(f"Frustration spiked by +{delta} points since prior turn")
            elif len(prior_frustrations) >= 2 and prior_frustrations[-1] >= 6 and frustration >= 6:
                score += 6
                signals.append("Sustained high frustration across consecutive turns")

        # Repeated requests
        repeated_detected, repeat_reason = self._detect_repeated_request(
            customer_message, intent, history, prior_turn_outputs
        )
        if repeated_detected and repeat_reason:
            score += 10
            signals.append(repeat_reason)

        # Prior agent reply evaluations
        collected_evals: List[Dict[str, Any]] = []
        for row in prior_turn_outputs or []:
            ev = self._field(row, "reply_evaluation")
            if ev:
                collected_evals.append(ev.model_dump() if hasattr(ev, "model_dump") else dict(ev))
        for ev in reply_evaluations or []:
            if ev:
                collected_evals.append(ev.model_dump() if hasattr(ev, "model_dump") else dict(ev))

        eval_impact_summary = ""
        if collected_evals:
            latest_eval = collected_evals[-1]
            scores_obj = self._field(latest_eval, "evaluation_scores") or {}
            tone_s = int(self._field(scores_obj, "tone", 3) or 3)
            emp_s = int(self._field(scores_obj, "empathy", 3) or 3)
            clar_s = int(self._field(scores_obj, "clarity", 3) or 3)
            acc_s = int(self._field(scores_obj, "accuracy", 3) or 3)
            overall_s = float(self._field(scores_obj, "overall", 3.0) or 3.0)
            invented = bool(self._field(latest_eval, "invented_claims_detected", False))
            issues = self._field(latest_eval, "issues") or []
            high_issues = [
                i for i in issues
                if str(self._field(i, "severity", "")).lower() == "high"
            ]

            eval_notes: List[str] = []
            if invented:
                score += 10
                signals.append("Prior agent reply contained invented/ungrounded claims")
                eval_notes.append("invented claims detected")
            if emp_s <= 2 or tone_s <= 2:
                score += 10
                signals.append(f"Low prior agent empathy/tone (empathy {emp_s}/5, tone {tone_s}/5)")
                eval_notes.append(f"low empathy/tone ({emp_s}/{tone_s})")
            if acc_s <= 2 or clar_s <= 2:
                score += 6
                signals.append(f"Low prior agent accuracy/clarity (accuracy {acc_s}/5, clarity {clar_s}/5)")
                eval_notes.append(f"low accuracy/clarity ({acc_s}/{clar_s})")
            elif overall_s < 3.0:
                score += 6
                signals.append(f"Below-standard prior agent reply ({overall_s:.1f}/5)")
            if high_issues:
                score += 4
                signals.append(f"{len(high_issues)} high-severity issue(s) in prior agent reply")
            if overall_s >= 4.5 and not invented and not high_issues:
                score -= 4
                eval_notes.append("strong prior agent reply")

            eval_impact_summary = (
                f"Latest reply evaluation: {overall_s:.1f}/5 "
                f"(tone {tone_s}, empathy {emp_s}, clarity {clar_s}, accuracy {acc_s}"
                + (f"; {', '.join(eval_notes)}" if eval_notes else "")
                + ")"
            )

        # High-risk intents & explicit escalation phrases
        if intent in {"cancellation", "complaint"}:
            score += 8
            signals.append(f"High-risk intent: {intent}")
        elif intent in {"refund_request", "billing_issue"}:
            score += 4

        msg_lower = (customer_message or "").lower()
        matched_phrases = [
            p for p in self._ESCALATION_PHRASES if re.search(rf"\b{re.escape(p)}\b", msg_lower)
        ]
        if matched_phrases:
            score += 15
            signals.append(f"Escalation language detected ({', '.join(matched_phrases[:2])})")

        if no_kb and frustration >= 5:
            score += 5
            signals.append("No relevant KB match for frustrated turn")

        rule_score = max(0, min(100, int(round(score))))
        return {
            "rule_score": rule_score,
            "signals": signals,
            "repeated_detected": repeated_detected,
            "sentiment_trajectory": sentiment_trajectory,
            "sentiment_trend_snapshot": trend,
            "collected_evals": collected_evals,
            "eval_impact_summary": eval_impact_summary,
            "has_explicit_escalation": bool(matched_phrases),
            "frustration": frustration,
        }

    def _compute_alert_state(
        self,
        risk_score: int,
        prior_turn_outputs: Optional[List[Any]],
    ) -> tuple[bool, bool, EscalationAlertState]:
        """
        Determine whether to fire an alert when risk reaches High or Critical (>= threshold),
        suppressing repeated alerts while remaining in a consecutive High/Critical streak.
        """
        alert_streak_active = False
        for prev in prior_turn_outputs or []:
            prev_risk = self._field(prev, "escalation_risk")
            if not prev_risk:
                continue
            prev_score = int(self._field(prev_risk, "risk_score", 0) or 0)
            prev_level = str(self._field(prev_risk, "risk_level", "low")).lower()
            prev_alert = bool(self._field(prev_risk, "alert", False))
            if prev_alert or prev_level in {"high", "critical"} or prev_score >= self.threshold:
                if prev_alert:
                    alert_streak_active = True
            else:
                alert_streak_active = False

        meets_threshold = risk_score >= self.threshold
        if meets_threshold and not alert_streak_active:
            return True, False, "triggered"
        if meets_threshold and alert_streak_active:
            return False, True, "suppressed"
        if not meets_threshold and alert_streak_active:
            return False, False, "cleared"
        return False, False, "none"

    @staticmethod
    def _default_strategies(risk_level: str, repeated_detected: bool, eval_summary: str) -> List[str]:
        strategies: List[str] = []
        if risk_level in {"high", "critical"}:
            strategies.append("Acknowledge frustration empathetically and apologize without deflecting blame.")
        if repeated_detected:
            strategies.append("Summarize the customer's prior attempts so they do not have to repeat themselves.")
        if "invented claims" in eval_summary or "low empathy" in eval_summary or "low accuracy" in eval_summary:
            strategies.append("Correct any prior miscommunication using strictly verified KB facts and reset tone.")
        if risk_level == "critical":
            strategies.append("Prepare a warm supervisor handoff with full conversation context if resolution is blocked.")
        elif not strategies:
            strategies.append("Provide clear, grounded troubleshooting or policy steps and confirm satisfaction.")
        return strategies

    def assess(
        self,
        session: Any,
        customer_message: str,
        turn_analysis: TurnAnalysis | dict[str, Any],
        knowledge_recommendation: KnowledgeRecommendationOutput | dict[str, Any],
        history: Optional[List[Any]] = None,
        prior_turn_outputs: Optional[List[Any]] = None,
        reply_evaluations: Optional[List[Any]] = None,
        conversation_summary: str = "",
    ) -> EscalationRiskOutput:
        rule_data = self._extract_rule_signals(
            customer_message=customer_message,
            turn_analysis=turn_analysis,
            knowledge_recommendation=knowledge_recommendation,
            history=history,
            prior_turn_outputs=prior_turn_outputs,
            reply_evaluations=reply_evaluations,
        )
        rule_score: int = rule_data["rule_score"]
        rule_signals: List[str] = rule_data["signals"]
        repeated_detected: bool = rule_data["repeated_detected"]

        llm_score: Optional[int] = None
        llm_reasoning: Optional[str] = None
        llm_signals: List[str] = []
        llm_strategies: List[str] = []

        llm_svc = self._resolve_llm_service()
        if llm_svc is not None:
            try:
                llm_out = llm_svc.assess_escalation_risk(
                    session=session,
                    customer_message=customer_message,
                    turn_analysis=turn_analysis,
                    knowledge_recommendation=knowledge_recommendation,
                    rule_score=rule_score,
                    rule_signals=rule_signals,
                    repeated_request_detected=repeated_detected,
                    sentiment_trajectory=rule_data["sentiment_trajectory"],
                    reply_evaluations=rule_data["collected_evals"],
                    messages=history,
                    conversation_summary=conversation_summary,
                )
                llm_score = llm_out.llm_score
                llm_reasoning = llm_out.reasoning
                llm_signals = llm_out.contributing_signals
                llm_strategies = llm_out.recommended_strategies
            except Exception as exc:
                try:
                    from backend.app.services.agent_errors import is_rate_limited
                except ImportError:
                    from app.services.agent_errors import is_rate_limited
                if is_rate_limited(exc):
                    raise
                logger.warning("Escalation risk LLM reasoning failed; falling back to rule baseline: %s", exc)

        if llm_score is not None:
            blended = int(round(0.45 * rule_score + 0.55 * llm_score))
            if rule_data["has_explicit_escalation"] and rule_data["frustration"] >= 8:
                blended = max(blended, min(rule_score, 90))
            risk_score = max(0, min(100, blended))
        else:
            risk_score = rule_score

        risk_level = classify_escalation_risk_level(risk_score)
        alert, alert_suppressed, alert_state = self._compute_alert_state(
            risk_score=risk_score,
            prior_turn_outputs=prior_turn_outputs,
        )

        merged_signals = list(dict.fromkeys([*rule_signals, *llm_signals]))
        strategies = llm_strategies or self._default_strategies(
            risk_level, repeated_detected, rule_data["eval_impact_summary"]
        )

        if llm_reasoning:
            reasoning = llm_reasoning
        elif merged_signals:
            reasoning = f"Risk level is {risk_level} ({risk_score}/100) due to: {'; '.join(merged_signals)}."
        else:
            emotion = str(self._field(turn_analysis, "emotion", "calm")).lower()
            reasoning = (
                f"Risk level is {risk_level} ({risk_score}/100); customer appears {emotion} "
                f"with low frustration ({rule_data['frustration']}/10)."
            )

        if alert_suppressed:
            reasoning = f"{reasoning} (Repeated alert suppressed; High/Critical alert already active.)"

        return EscalationRiskOutput(
            risk_score=risk_score,
            rule_score=rule_score,
            llm_score=llm_score,
            risk_level=risk_level,
            reasoning=reasoning,
            contributing_signals=merged_signals,
            recommended_strategies=strategies,
            alert=alert,
            alert_suppressed=alert_suppressed,
            alert_state=alert_state,
            threshold=self.threshold,
            repeated_request_detected=repeated_detected,
            sentiment_trend_snapshot=rule_data["sentiment_trend_snapshot"],
            evaluation_impact_summary=rule_data["eval_impact_summary"],
            triggers=merged_signals,
        )
