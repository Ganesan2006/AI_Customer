import asyncio
import json
import logging
import re
from typing import List, Optional
from fastapi import HTTPException

logger = logging.getLogger(__name__)

try:
    from backend.app.schemas.session import (
        SessionCreate,
        SessionDeleteResponse,
        SessionResponse,
        SessionUpdate,
    )
    from backend.app.supabase_client import SessionRepository, MessageRepository
    from backend.app.llm.llm_service import LiveLLMService, get_llm_service
    from backend.app.llm.simulator import CustomerSimulator
    from backend.app.services.turn_service import TurnService
    from backend.app.services.agent_errors import agent_failure_http_exception, is_rate_limited
except ImportError:
    from app.schemas.session import (
        SessionCreate,
        SessionDeleteResponse,
        SessionResponse,
        SessionUpdate,
    )
    from app.supabase_client import SessionRepository, MessageRepository
    from app.llm.llm_service import LiveLLMService, get_llm_service
    from app.llm.simulator import CustomerSimulator
    from app.services.turn_service import TurnService
    from app.services.agent_errors import agent_failure_http_exception, is_rate_limited

class SessionService:
    def __init__(
        self,
        session_repo: Optional[SessionRepository] = None,
        message_repo: Optional[MessageRepository] = None,
        llm_service: Optional[LiveLLMService] = None,
        simulator: Optional[CustomerSimulator] = None,
        turn_service: Optional[TurnService] = None,
    ):
        self.session_repo = session_repo or SessionRepository()
        self.message_repo = message_repo or MessageRepository()
        self.llm_service = llm_service or get_llm_service()
        self.simulator = simulator or CustomerSimulator(self.llm_service)
        self.turn_service = turn_service or TurnService(
            llm_service=self.llm_service,
            message_repo=self.message_repo,
            session_repo=self.session_repo,
        )

    async def create_session(self, data: SessionCreate) -> SessionResponse:
        simulation = None
        if data.interaction_mode == "simulator":
            try:
                simulation = await asyncio.to_thread(
                    self.simulator.generate_turn,
                    data,
                    [],
                    "",
                    1,
                )
            except Exception as e:
                if is_rate_limited(e):
                    logger.warning("Live model rate limit before creating customer session: %s", e)
                else:
                    logger.exception("Customer simulation failed before session creation")
                raise agent_failure_http_exception(
                    "Customer simulation is temporarily unavailable",
                    e,
                ) from e

        session_dict = await asyncio.to_thread(self.session_repo.create_session, data)
        session_id = session_dict["session_id"]
        initial_turn = None

        if simulation:
            initial_message = await asyncio.to_thread(
                self.message_repo.create_message,
                session_id=session_id,
                sender="customer",
                message_text=simulation.customer_message,
            )
            try:
                initial_turn = await self.turn_service.process_customer_turn(
                    session=session_dict,
                    customer_message=initial_message,
                    history=[initial_message],
                    customer_simulation=simulation,
                )
            except Exception as e:
                rate_limited = is_rate_limited(e)
                if rate_limited:
                    logger.warning(
                        "Live model rate limit for initial turn in session %s: %s",
                        session_id,
                        e,
                    )
                else:
                    logger.exception(
                        "Initial agents failed for session %s and message %s",
                        session_id,
                        initial_message.get("message_id"),
                    )
                session_status = "completed"
                try:
                    if await asyncio.to_thread(self.session_repo.delete_session, session_id):
                        session_status = "deleted"
                    else:
                        await asyncio.to_thread(
                            self.session_repo.update_session,
                            session_id,
                            {"status": "completed"},
                        )
                except Exception:
                    logger.exception("Could not clean incomplete session %s", session_id)
                raise agent_failure_http_exception(
                    "Initial customer turn analysis or knowledge retrieval failed",
                    e,
                    session_id=session_id,
                    session_status=session_status,
                ) from e
        elif data.interaction_mode == "manual":
            initial_message = await asyncio.to_thread(
                self.message_repo.create_message,
                session_id=session_id,
                sender="customer",
                message_text=data.customer_scenario,
            )
            initial_turn = await self._analyze_initial_message(session_dict, initial_message)
        elif data.interaction_mode == "replay":
            replay_messages = self._parse_replay_transcript(data.replay_transcript or "")
            if not replay_messages:
                replay_messages = [("customer", data.customer_scenario)]
            max_replay_turns = 40
            if len(replay_messages) > max_replay_turns:
                raise HTTPException(
                    status_code=422,
                    detail=f"Replay transcript exceeds maximum supported length of {max_replay_turns} messages",
                )
            history = []
            for sender, text in replay_messages:
                record = await asyncio.to_thread(
                    self.message_repo.create_message,
                    session_id=session_id,
                    sender=sender,
                    message_text=text,
                )
                history.append(record)
                if sender == "customer":
                    initial_turn = await self._analyze_initial_message(
                        session_dict,
                        record,
                        history,
                    )
                elif sender == "employee" and initial_turn is not None:
                    target_cid, evaluation = await self.turn_service.prepare_employee_reply_evaluation(
                        session=session_dict,
                        employee_reply=text,
                        history=history[:-1],
                        evaluated_message_id=str(record["message_id"]),
                    )
                    await self.turn_service.persist_reply_evaluation(target_cid, evaluation)
                    initial_turn = initial_turn.model_copy(update={"reply_evaluation": evaluation})

        return SessionResponse(**session_dict, initial_turn=initial_turn)

    async def _analyze_initial_message(self, session: dict, message: dict, history=None):
        try:
            return await self.turn_service.process_customer_turn(
                session=session,
                customer_message=message,
                history=history or [message],
            )
        except Exception as e:
            session_id = str(session["session_id"])
            rate_limited = is_rate_limited(e)
            if rate_limited:
                logger.warning("Live model rate limit for initial turn in session %s: %s", session_id, e)
            else:
                logger.exception(
                    "Initial agents failed for session %s and message %s",
                    session_id,
                    message.get("message_id"),
                )
            session_status = "completed"
            try:
                if await asyncio.to_thread(self.session_repo.delete_session, session_id):
                    session_status = "deleted"
                else:
                    await asyncio.to_thread(
                        self.session_repo.update_session,
                        session_id,
                        {"status": "completed"},
                    )
            except Exception:
                logger.exception("Could not clean incomplete session %s", session_id)
            raise agent_failure_http_exception(
                "Initial customer turn analysis or knowledge retrieval failed",
                e,
                session_id=session_id,
                session_status=session_status,
            ) from e

    @staticmethod
    def _parse_replay_transcript(transcript: str) -> List[tuple[str, str]]:
        transcript = transcript.strip()
        if not transcript:
            return []
        try:
            payload = json.loads(transcript)
        except json.JSONDecodeError:
            payload = None

        if payload is not None:
            messages = payload.get("messages", []) if isinstance(payload, dict) else payload
            parsed = []
            if isinstance(messages, list):
                for item in messages:
                    if not isinstance(item, dict):
                        continue
                    role = str(item.get("sender") or item.get("role") or "").lower()
                    text = item.get("message_text") or item.get("text") or item.get("content")
                    sender = "customer" if role in {"customer", "user"} else "employee"
                    if text and role in {"customer", "user", "employee", "agent", "assistant", "support"}:
                        parsed.append((sender, str(text).strip()))
            if parsed:
                return parsed

        parsed = []
        current_sender = None
        current_lines: List[str] = []
        role_pattern = re.compile(r"^\s*(customer|employee|agent|assistant|support)\s*:\s*(.*)$", re.I)
        for line in transcript.splitlines():
            match = role_pattern.match(line)
            if match:
                if current_sender and current_lines:
                    parsed.append((current_sender, "\n".join(current_lines).strip()))
                role = match.group(1).lower()
                current_sender = "customer" if role == "customer" else "employee"
                current_lines = [match.group(2)] if match.group(2) else []
            elif current_sender:
                current_lines.append(line)
        if current_sender and current_lines:
            parsed.append((current_sender, "\n".join(current_lines).strip()))
        parsed = [(sender, text) for sender, text in parsed if text]
        return parsed or [("customer", transcript)]

    def list_sessions(self, limit: int = 100) -> List[SessionResponse]:
        sessions = self.session_repo.list_sessions(limit=limit)
        return [SessionResponse(**s) for s in sessions]

    async def get_session(self, session_id: str) -> SessionResponse:
        session = await asyncio.to_thread(self.session_repo.get_session, session_id)
        if not session:
            raise HTTPException(status_code=404, detail=f"Session '{session_id}' not found")

        return SessionResponse(**session)

    def update_session(self, session_id: str, updates: SessionUpdate) -> SessionResponse:
        current = self.session_repo.get_session(session_id)
        if not current:
            raise HTTPException(status_code=404, detail=f"Session '{session_id}' not found")
        if current.get("status") != "active" and updates.status == "active":
            raise HTTPException(status_code=409, detail="A completed session cannot be reopened")
        updated = self.session_repo.update_session(session_id, updates)
        if not updated:
            raise HTTPException(status_code=404, detail=f"Session '{session_id}' not found")
        return SessionResponse(**updated)

    def end_session(self, session_id: str) -> SessionResponse:
        session = self.session_repo.get_session(session_id)
        if not session:
            raise HTTPException(status_code=404, detail=f"Session '{session_id}' not found")

        if session.get("status") == "active":
            updated = self.session_repo.update_session(
                session_id, {"status": "completed"}
            )
            if not updated:
                raise HTTPException(status_code=404, detail=f"Session '{session_id}' not found")
        elif session.get("status") == "completed":
            updated = session
        else:
            raise HTTPException(status_code=409, detail="Only active sessions can be ended")

        # Task A: generate the post-interaction report for every interaction mode.
        # Report failure must not prevent the session from being completed.
        try:
            try:
                from backend.app.services.report_service import ReportService
            except ImportError:
                from app.services.report_service import ReportService

            report_service = ReportService(
                session_repo=self.session_repo,
                message_repo=self.message_repo,
                llm_service=self.llm_service,
            )
            report_service.get_coaching_report(session_id)
        except Exception:
            logger.exception(
                "Post-interaction report generation failed for session %s",
                session_id,
            )

        return SessionResponse(**updated)

    def delete_session(self, session_id: str) -> SessionDeleteResponse:
        session = self.session_repo.get_session(session_id)
        if not session:
            raise HTTPException(status_code=404, detail=f"Session '{session_id}' not found")
        try:
            self.message_repo.delete_for_session(session_id)
        except Exception:
            logger.debug("Pre-delete message cleanup skipped for session %s", session_id)
        deleted = self.session_repo.delete_session(session_id)
        if not deleted:
            raise HTTPException(status_code=404, detail=f"Session '{session_id}' not found")
        return SessionDeleteResponse(deleted=True, session_id=session_id)
