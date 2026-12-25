from collections import defaultdict
from datetime import datetime
from functools import lru_cache
import logging
from typing import Dict, Any, List, Optional
from fastapi import APIRouter, Depends, Query, HTTPException, status
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel

try:
    from backend.app.schemas.report import CoachingReportResponse
    from backend.app.routers.coaching_reports import get_report_service
    from backend.app.routers.sessions import get_session_service
    from backend.app.supabase_client.turn_output_repo import TurnOutputRepository
except ImportError:
    from app.schemas.report import CoachingReportResponse
    from app.routers.coaching_reports import get_report_service
    from app.routers.sessions import get_session_service
    from app.supabase_client.turn_output_repo import TurnOutputRepository

logger = logging.getLogger("backend.app.routers.analytics")
router = APIRouter(tags=["Analytics & Manager Coaching Override"])


class ManagerOverrideRequest(BaseModel):
    evaluation_score: Optional[int] = None
    employee_evaluation: Optional[str] = None
    manager_notes: Optional[str] = None


class AnalyticsTrendResponse(BaseModel):
    total_sessions: int
    active_sessions: int
    completed_sessions: int
    average_coaching_score: float
    sentiment_distribution: Dict[str, int]
    daily_satisfaction_trends: List[Dict[str, Any]]


@router.get(
    "/analytics/trends",
    response_model=AnalyticsTrendResponse,
    summary="Retrieve agent performance metrics, sentiment distribution, and trends",
)
def get_analytics_trends(
    session_service=Depends(get_session_service),
    report_service=Depends(get_report_service),
) -> AnalyticsTrendResponse:
    sessions = session_service.list_sessions(limit=500)
    total = len(sessions)
    active = sum(1 for s in sessions if s.status == "active")
    completed = sum(1 for s in sessions if s.status == "completed")

    reports = []
    try:
        reports = report_service.report_repo.list_reports(limit=500)
    except Exception as exc:
        logger.warning("Could not load coaching reports for analytics: %s", exc)

    scores: List[float] = []
    by_day: Dict[str, List[float]] = defaultdict(list)
    for rep in reports:
        raw_score = rep.get("evaluation_score")
        if raw_score is not None:
            try:
                score_val = float(raw_score)
                scores.append(score_val)
                created_raw = str(rep.get("created_at") or "")
                if created_raw:
                    dt = datetime.fromisoformat(created_raw.replace("Z", "+00:00"))
                    by_day[dt.strftime("%Y-%m-%d")].append(score_val)
            except (TypeError, ValueError):
                pass

    # Aggregate real customer emotions from stored turn outputs across sessions
    sentiment_counts: Dict[str, int] = {
        "Neutral": 0,
        "Satisfied": 0,
        "Frustrated": 0,
        "Angry": 0,
        "Worried": 0,
    }
    try:
        turn_repo = TurnOutputRepository()
        for s in sessions[:100]:
            rows = turn_repo.list_for_session(s.session_id)
            if rows:
                latest_emotion = str(
                    (rows[-1].get("turn_analysis") or {}).get("emotion") or "calm"
                ).lower()
                if latest_emotion == "angry":
                    sentiment_counts["Angry"] += 1
                elif latest_emotion == "frustrated":
                    sentiment_counts["Frustrated"] += 1
                elif latest_emotion == "worried":
                    sentiment_counts["Worried"] += 1
                elif latest_emotion == "satisfied":
                    sentiment_counts["Satisfied"] += 1
                else:
                    sentiment_counts["Neutral"] += 1
    except Exception as exc:
        logger.warning("Could not aggregate turn sentiment outputs: %s", exc)

    # Also compute reply evaluation scores when full session reports don't exist yet
    if not scores:
        try:
            turn_repo = TurnOutputRepository()
            for s in sessions[:100]:
                for row in turn_repo.list_for_session(s.session_id):
                    ev = row.get("reply_evaluation") or {}
                    overall = (ev.get("evaluation_scores") or {}).get("overall")
                    if overall is not None:
                        scores.append(round(float(overall) * 20.0, 1))
        except Exception:
            pass

    avg_score = round(sum(scores) / len(scores), 1) if scores else 0.0

    daily_trends: List[Dict[str, Any]] = []
    if by_day:
        for day_key in sorted(by_day.keys())[-7:]:
            vals = by_day[day_key]
            dt = datetime.strptime(day_key, "%Y-%m-%d")
            daily_trends.append({
                "day": dt.strftime("%b %d"),
                "score": round(sum(vals) / len(vals), 1),
            })
    elif scores:
        daily_trends = [{"day": "Current", "score": avg_score}]

    return AnalyticsTrendResponse(
        total_sessions=total,
        active_sessions=active,
        completed_sessions=completed,
        average_coaching_score=avg_score,
        sentiment_distribution=sentiment_counts,
        daily_satisfaction_trends=daily_trends,
    )


@router.get(
    "/sessions/{session_id}/coaching-report/export",
    summary="Export coaching report as formatted HTML or JSON document",
)
def export_coaching_report(
    session_id: str,
    format: str = Query("html", pattern="^(html|json)$"),
    service=Depends(get_report_service),
):
    if format == "html":
        html_content = service.export_report_html(session_id)
        return HTMLResponse(content=html_content, status_code=200)
    report = service.get_coaching_report(session_id)
    return JSONResponse(content=report.model_dump(), status_code=200)


@router.post(
    "/sessions/{session_id}/coaching-report/override",
    response_model=CoachingReportResponse,
    summary="Manager override for coaching scores and performance evaluation",
)
def override_coaching_report(
    session_id: str,
    payload: ManagerOverrideRequest,
    service=Depends(get_report_service),
) -> CoachingReportResponse:
    updates = {}
    if payload.evaluation_score is not None:
        updates["evaluation_score"] = max(0, min(100, payload.evaluation_score))
    if payload.employee_evaluation:
        note = f" [Manager Override: {payload.manager_notes}]" if payload.manager_notes else ""
        updates["employee_evaluation"] = f"{payload.employee_evaluation}{note}"

    return service.override_report(session_id, updates)
