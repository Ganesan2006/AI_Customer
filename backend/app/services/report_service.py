import html
import logging
from typing import Optional
from fastapi import HTTPException

try:
    from backend.app.schemas.report import CoachingReportResponse
    from backend.app.supabase_client import (
        ReportRepository,
        SessionRepository,
        MessageRepository,
    )
    from backend.app.llm.llm_service import LiveLLMService, get_llm_service
    from backend.app.services.agent_errors import agent_failure_http_exception
except ImportError:
    from app.schemas.report import CoachingReportResponse
    from app.supabase_client import (
        ReportRepository,
        SessionRepository,
        MessageRepository,
    )
    from app.llm.llm_service import LiveLLMService, get_llm_service
    from app.services.agent_errors import agent_failure_http_exception

try:
    from backend.app.supabase_client.turn_output_repo import TurnOutputRepository
except ImportError:
    from app.supabase_client.turn_output_repo import TurnOutputRepository

logger = logging.getLogger("backend.app.services.report_service")


class ReportService:
    def __init__(
        self,
        report_repo: Optional[ReportRepository] = None,
        session_repo: Optional[SessionRepository] = None,
        message_repo: Optional[MessageRepository] = None,
        llm_service: Optional[LiveLLMService] = None,
    ):
        self.report_repo = report_repo or ReportRepository()
        self.session_repo = session_repo or SessionRepository()
        self.message_repo = message_repo or MessageRepository()
        self.llm_service = llm_service or get_llm_service()
        self.turn_output_repo = TurnOutputRepository()

    def get_coaching_report(self, session_id: str) -> CoachingReportResponse:
        session = self.session_repo.get_session(session_id)
        if not session:
            raise HTTPException(status_code=404, detail=f"Session '{session_id}' not found")

        # 1. Check for existing coaching report (idempotency)
        existing = self.report_repo.get_by_session_id(session_id)
        if existing:
            return CoachingReportResponse(**existing)

        # 2. Lazily generate coaching report
        messages = self.message_repo.get_messages_for_session(session_id)
        try:
            generated = self.llm_service.generate_coaching_report(session, messages)
        except Exception as e:
            logger.exception("Coaching report generation failed for session %s", session_id)
            raise agent_failure_http_exception(
                "Coaching report generation is temporarily unavailable",
                e,
                session_id=session_id,
            ) from e

        report_dict = generated.model_dump()
        report_dict["session_id"] = session_id

        # Task A: attach per-turn sentiment and escalation evidence.
        try:
            turn_outputs = self.turn_output_repo.list_for_session(session_id)
        except Exception as exc:
            logger.warning("Could not load per-turn agent outputs for report: %s", exc)
            turn_outputs = []

        sentiment_rows = []
        escalation_rows = []

        for row in turn_outputs:
            analysis = row.get("turn_analysis") or {}
            if isinstance(analysis, dict) and analysis:
                sentiment_rows.append({
                    "turn_number": row.get("turn_number"),
                    "intent": analysis.get("intent", "other"),
                    "emotion": analysis.get("emotion", "calm"),
                    "frustration_level": analysis.get("frustration_level", 0),
                    "satisfaction_trend": analysis.get("satisfaction_trend", "stable"),
                })

            risk = row.get("escalation_risk") or {}
            if isinstance(risk, dict):
                score = risk.get("risk_score", risk.get("llm_score", 0))
                try:
                    score = int(score or 0)
                except (TypeError, ValueError):
                    score = 0

                if score >= 40 or risk.get("alert") is True:
                    escalation_rows.append({
                        "turn_number": row.get("turn_number"),
                        "risk_score": max(0, min(100, score)),
                        "risk_level": risk.get("risk_level", "medium"),
                        "reasoning": risk.get("reasoning", ""),
                        "signals": risk.get("contributing_signals", risk.get("triggers", [])),
                    })

        report_dict["per_turn_sentiment"] = sentiment_rows
        report_dict["escalation_moments"] = escalation_rows

        # Keep the coaching action list concise and personalized.
        report_dict["recommendations"] = (report_dict.get("recommendations") or [])[:3]

        # Keep only quality breakdown values actually supplied by the evaluator.
        # An empty breakdown is preferable to invented component scores.
        breakdown = report_dict.get("quality_breakdown") or {}
        report_dict["quality_breakdown"] = {
            str(k): max(0, min(100, int(v)))
            for k, v in breakdown.items()
        }

        # 3. Save the completed report.
        saved = self.report_repo.create_report(report_dict)
        return CoachingReportResponse(**saved)

    def override_report(self, session_id: str, updates: dict) -> CoachingReportResponse:
        session = self.session_repo.get_session(session_id)
        if not session:
            raise HTTPException(status_code=404, detail=f"Session '{session_id}' not found")
        existing = self.report_repo.get_by_session_id(session_id)
        if not existing:
            self.get_coaching_report(session_id)
            existing = self.report_repo.get_by_session_id(session_id)
        report_id = existing["report_id"]
        updated = self.report_repo.update_report(report_id, updates)
        return CoachingReportResponse(**updated)

    def export_report_html(self, session_id: str) -> str:
        report = self.get_coaching_report(session_id)
        session = self.session_repo.get_session(session_id) or {}
        esc = html.escape
        strengths_html = "".join(f"<li>{esc(str(s))}</li>" for s in report.strengths)
        improvements_html = "".join(f"<li>{esc(str(i))}</li>" for i in report.areas_for_improvement)
        recs_html = "".join(f"<li>{esc(str(r))}</li>" for r in report.recommendations)

        return f"""<!DOCTYPE html>
<html>
<head>
    <title>Coaching Report - {esc(str(report.report_id))}</title>
    <style>
        body {{ font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif; line-height: 1.6; max-width: 800px; margin: 40px auto; padding: 20px; color: #1e293b; }}
        .header {{ border-bottom: 2px solid #e2e8f0; padding-bottom: 16px; margin-bottom: 24px; }}
        .score {{ font-size: 36px; font-weight: bold; color: #2563eb; }}
        .badge {{ background: #e0f2fe; color: #0369a1; padding: 4px 8px; border-radius: 4px; font-size: 14px; font-weight: 600; }}
        h2 {{ color: #0f172a; margin-top: 24px; }}
        ul {{ padding-left: 20px; }}
        li {{ margin-bottom: 6px; }}
    </style>
</head>
<body>
    <div class="header">
        <h1>Support Coaching Report</h1>
        <p>Session ID: <strong>{esc(str(session_id))}</strong> | Product: <strong>{esc(str(session.get('product_name', 'N/A')))}</strong></p>
        <p>Evaluation Score: <span class="score">{report.evaluation_score}/100</span> | Sentiment: <span class="badge">{esc(str(report.customer_sentiment))}</span></p>
    </div>
    <h2>Conversation Summary</h2>
    <p>{esc(str(report.conversation_summary))}</p>
    <h2>Employee Evaluation</h2>
    <p>{esc(str(report.employee_evaluation))}</p>
    <h2>Strengths</h2>
    <ul>{strengths_html}</ul>
    <h2>Areas for Improvement</h2>
    <ul>{improvements_html}</ul>
    <h2>Recommendations</h2>
    <ul>{recs_html}</ul>
</body>
</html>"""
