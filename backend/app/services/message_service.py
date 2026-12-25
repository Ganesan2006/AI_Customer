import asyncio
from datetime import datetime, timedelta, timezone
import logging
from typing import Any, Awaitable, Callable, Dict, List, Optional
from fastapi import HTTPException

try:
    from backend.app.schemas.agent_outputs import ReplyEvaluationOutput
    from backend.app.schemas.message import (
        MessageCreate,
        MessageDeleteResponse,
        MessageResponse,
        SendMessageResponse,
        SessionMessagesDeleteResponse,
    )
    from backend.app.supabase_client import (
        MessageRepository,
        SessionRepository,
    )
    from backend.app.llm.llm_service import LiveLLMService, get_llm_service
    from backend.app.llm.shared_memory import SharedMemoryManager
    from backend.app.llm.simulator import CustomerSimulator
    from backend.app.services.turn_service import EventCallback, TurnService
    from backend.app.services.agent_errors import agent_failure_http_exception, is_rate_limited
except ImportError:
    from app.schemas.agent_outputs import ReplyEvaluationOutput
    from app.schemas.message import (
        MessageCreate,
        MessageDeleteResponse,
        MessageResponse,
        SendMessageResponse,
        SessionMessagesDeleteResponse,
    )
    from app.supabase_client import (
        MessageRepository,
        SessionRepository,
    )
    from app.llm.llm_service import LiveLLMService, get_llm_service
    from app.llm.shared_memory import SharedMemoryManager
    from app.llm.simulator import CustomerSimulator
    from app.services.turn_service import EventCallback, TurnService
    from app.services.agent_errors import agent_failure_http_exception, is_rate_limited

try:
    from backend.app.services.rag_client import RAGServiceClient, get_rag_client
except ImportError:
    from app.services.rag_client import RAGServiceClient, get_rag_client

logger = logging.getLogger("backend.app.services.message_service")


class MessageService:
    def __init__(
        self,
        message_repo: Optional[MessageRepository] = None,
        session_repo: Optional[SessionRepository] = None,
        llm_service: Optional[LiveLLMService] = None,
        simulator: Optional[CustomerSimulator] = None,
        rag_client: Optional[RAGServiceClient] = None,
        turn_service: Optional[TurnService] = None,
    ):
        self.message_repo = message_repo or MessageRepository()
        self.session_repo = session_repo or SessionRepository()
        self.llm_service = llm_service or get_llm_service()
        self.simulator = simulator or CustomerSimulator(self.llm_service)
        self.rag_client = rag_client or get_rag_client()
        self.turn_service = turn_service or TurnService(
            llm_service=self.llm_service,
            rag_client=self.rag_client,
            message_repo=self.message_repo,
            session_repo=self.session_repo,
        )

    def _rollback_turn_messages(self, message_ids: List[str]) -> bool:
        """Remove unprocessed turn messages so the active session stays clean and retryable."""
        rolled_back = True
        for message_id in reversed(message_ids):
            try:
                if not self.message_repo.delete_message(message_id):
                    rolled_back = False
                    logger.error("Could not remove unprocessed message %s", message_id)
            except Exception:
                rolled_back = False
                logger.exception("Could not remove unprocessed message %s", message_id)
        return rolled_back

    async def _broadcast_ws(self, session_id: str, event_name: str, payload: Dict[str, Any]) -> None:
        try:
            try:
                from backend.app.routers.streaming import manager
            except ImportError:
                from app.routers.streaming import manager
            await manager.broadcast(session_id, {"type": event_name, **payload})
        except Exception:
            pass

    async def send_message(
        self,
        session_id: str,
        payload: MessageCreate,
        event_callback: Optional[EventCallback] = None,
    ) -> SendMessageResponse:
        session = await asyncio.to_thread(self.session_repo.get_session, session_id)
        if not session:
            raise HTTPException(status_code=404, detail=f"Session '{session_id}' not found")
        if session.get("status", "active") != "active":
            raise HTTPException(status_code=409, detail="This session has ended and cannot accept messages")

        # Whitespace validation
        if not payload.message_text or not payload.message_text.strip():
            raise HTTPException(status_code=422, detail="message_text cannot be empty or whitespace-only")

        async def _emit(event_name: str, event_payload: Dict[str, Any]) -> None:
            if event_callback is not None:
                await event_callback(event_name, event_payload)
            await self._broadcast_ws(session_id, event_name, event_payload)

        # Prepare employee reply evaluation (Evaluation Mode) and next simulated customer
        # response before persisting messages, so transient LLM failures remain cleanly retryable.
        is_employee_reply = payload.sender == "employee"
        simulator_turn = (
            session.get("interaction_mode") == "simulator"
            and is_employee_reply
        )
        simulated_reply: Optional[MessageResponse] = None
        simulation = None
        reply_evaluation: Optional[ReplyEvaluationOutput] = None
        evaluated_customer_message_id: Optional[str] = None

        if is_employee_reply:
            stored_history = await asyncio.to_thread(
                self.message_repo.get_messages_for_session, session_id
            )
            eval_task = self.turn_service.prepare_employee_reply_evaluation(
                session=session,
                employee_reply=payload.message_text,
                history=stored_history,
                event_callback=_emit,
            )

            if simulator_turn:
                customer_turn = sum(
                    1 for item in stored_history
                    if item.get("sender") == "customer"
                ) + 1
                try:
                    session, compacted_history = await self.turn_service.compact_history(
                        session,
                        stored_history,
                    )
                    generation_history = [
                        *compacted_history,
                        {"sender": "employee", "message_text": payload.message_text},
                    ]
                    sim_task = asyncio.to_thread(
                        self.simulator.generate_turn,
                        session,
                        generation_history,
                        SharedMemoryManager.as_prompt_summary(session.get("conversation_summary", "")),
                        customer_turn,
                    )
                    (evaluated_customer_message_id, reply_evaluation), simulation = await asyncio.gather(
                        eval_task,
                        sim_task,
                    )
                except Exception as e:
                    if is_rate_limited(e):
                        logger.warning(
                            "Live model rate limit while preparing turn for session %s: %s",
                            session_id,
                            e,
                        )
                    else:
                        logger.exception(
                            "Could not prepare the next customer turn or reply evaluation for session %s",
                            session_id,
                        )
                    raise agent_failure_http_exception(
                        "Customer turn preparation is temporarily unavailable",
                        e,
                        session_id=session_id,
                        session_status="active",
                    ) from e
            else:
                try:
                    evaluated_customer_message_id, reply_evaluation = await eval_task
                except Exception as e:
                    if is_rate_limited(e):
                        logger.warning(
                            "Live model rate limit while evaluating reply for session %s: %s",
                            session_id,
                            e,
                        )
                    else:
                        logger.exception(
                            "Reply evaluation failed for session %s",
                            session_id,
                        )
                    raise agent_failure_http_exception(
                        "Reply evaluation is temporarily unavailable",
                        e,
                        session_id=session_id,
                        session_status="active",
                    ) from e

        # Persist only after pre-turn live LLM calls have succeeded.
        saved_rec = await asyncio.to_thread(
            self.message_repo.create_message,
            session_id=session_id,
            sender=payload.sender,
            message_text=payload.message_text,
        )
        saved_message = MessageResponse(**saved_rec)
        await _emit("saved_message", {"data": saved_message.model_dump(mode="json")})

        if reply_evaluation is not None:
            reply_evaluation = reply_evaluation.model_copy(
                update={"evaluated_message_id": saved_message.message_id}
            )

        if simulator_turn:
            saved_at = datetime.fromisoformat(saved_message.timestamp.replace("Z", "+00:00"))
            sim_at = max(datetime.now(timezone.utc), saved_at + timedelta(microseconds=1))
            sim_ts = sim_at.strftime("%Y-%m-%dT%H:%M:%S.%fZ")

            sim_rec = await asyncio.to_thread(
                self.message_repo.create_message,
                session_id=session_id,
                sender="customer",
                message_text=simulation.customer_message,
                timestamp=sim_ts,
            )
            simulated_reply = MessageResponse(**sim_rec)
            await _emit("customer_message", {"data": simulated_reply.model_dump(mode="json")})

        customer_turn_message = simulated_reply or (
            saved_message if payload.sender == "customer" else None
        )

        turn_output = None
        if customer_turn_message is not None:
            all_messages = await asyncio.to_thread(
                self.message_repo.get_messages_for_session, session_id
            )
            target_record = next(
                message for message in all_messages
                if message.get("message_id") == customer_turn_message.message_id
            )
            try:
                turn_output = await self.turn_service.process_customer_turn(
                    session=session,
                    customer_message=target_record,
                    history=all_messages,
                    customer_simulation=simulation,
                    event_callback=_emit,
                )
            except Exception as e:
                if is_rate_limited(e):
                    logger.warning(
                        "Live model rate limit for session %s, message %s: %s",
                        session_id,
                        customer_turn_message.message_id,
                        e,
                    )
                else:
                    logger.exception(
                        "Turn agents failed for session %s and message %s",
                        session_id,
                        customer_turn_message.message_id,
                    )
                turn_message_ids = [saved_message.message_id]
                if simulated_reply:
                    turn_message_ids.append(simulated_reply.message_id)
                await asyncio.to_thread(self._rollback_turn_messages, turn_message_ids)
                raise agent_failure_http_exception(
                    "Turn analysis or knowledge retrieval failed; please retry",
                    e,
                    session_id=session_id,
                    session_status="active",
                ) from e

        if reply_evaluation is not None:
            await self.turn_service.persist_reply_evaluation(
                evaluated_customer_message_id,
                reply_evaluation,
            )

        return SendMessageResponse(
            saved_message=saved_message,
            simulated_customer_reply=simulated_reply,
            turn_output=turn_output,
            reply_evaluation=reply_evaluation,
        )

    def get_messages(self, session_id: str) -> List[MessageResponse]:
        session = self.session_repo.get_session(session_id)
        if not session:
            raise HTTPException(status_code=404, detail=f"Session '{session_id}' not found")
        messages = self.message_repo.get_messages_for_session(session_id)
        return [MessageResponse(**m) for m in messages]

    def get_message(self, session_id: str, message_id: str) -> MessageResponse:
        session = self.session_repo.get_session(session_id)
        if not session:
            raise HTTPException(status_code=404, detail=f"Session '{session_id}' not found")
        msg = self.message_repo.get_message_by_id(message_id)
        if not msg or str(msg.get("session_id")) != session_id:
            raise HTTPException(
                status_code=404,
                detail=f"Message '{message_id}' not found in session '{session_id}'",
            )
        return MessageResponse(**msg)

    def delete_message(self, session_id: str, message_id: str) -> MessageDeleteResponse:
        session = self.session_repo.get_session(session_id)
        if not session:
            raise HTTPException(status_code=404, detail=f"Session '{session_id}' not found")
        msg = self.message_repo.get_message_by_id(message_id)
        if not msg or str(msg.get("session_id")) != session_id:
            raise HTTPException(
                status_code=404,
                detail=f"Message '{message_id}' not found in session '{session_id}'",
            )
        if not self.message_repo.delete_message(message_id):
            raise HTTPException(
                status_code=404,
                detail=f"Message '{message_id}' could not be deleted",
            )
        return MessageDeleteResponse(
            deleted=True,
            message_id=message_id,
            session_id=session_id,
        )

    def delete_session_messages(self, session_id: str) -> SessionMessagesDeleteResponse:
        session = self.session_repo.get_session(session_id)
        if not session:
            raise HTTPException(status_code=404, detail=f"Session '{session_id}' not found")
        existing = self.message_repo.get_messages_for_session(session_id)
        count = len(existing)
        self.message_repo.delete_for_session(session_id)
        try:
            self.session_repo.update_session(session_id, {"conversation_summary": ""})
        except Exception:
            logger.debug("Could not reset conversation summary for session %s", session_id)
        return SessionMessagesDeleteResponse(
            deleted=True,
            session_id=session_id,
            deleted_count=count,
        )

    def get_turn_outputs(self, session_id: str):
        if not self.session_repo.get_session(session_id):
            raise HTTPException(status_code=404, detail=f"Session '{session_id}' not found")
        return self.turn_service.list_turn_outputs(session_id)
