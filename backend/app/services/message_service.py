import asyncio
from datetime import datetime, timedelta, timezone
import logging
from typing import List, Optional
from fastapi import HTTPException

try:
    from backend.app.schemas.message import MessageCreate, MessageResponse, SendMessageResponse
    from backend.app.supabase_client import (
        MessageRepository,
        SessionRepository,
    )
    from backend.app.llm.llm_service import LiveLLMService, get_llm_service
    from backend.app.llm.simulator import CustomerSimulator
    from backend.app.services.turn_service import TurnService
    from backend.app.services.agent_errors import agent_failure_http_exception, is_rate_limited
except ImportError:
    from app.schemas.message import MessageCreate, MessageResponse, SendMessageResponse
    from app.supabase_client import (
        MessageRepository,
        SessionRepository,
    )
    from app.llm.llm_service import LiveLLMService, get_llm_service
    from app.llm.simulator import CustomerSimulator
    from app.services.turn_service import TurnService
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

    async def send_message(self, session_id: str, payload: MessageCreate) -> SendMessageResponse:
        session = await asyncio.to_thread(self.session_repo.get_session, session_id)
        if not session:
            raise HTTPException(status_code=404, detail=f"Session '{session_id}' not found")
        if session.get("status", "active") != "active":
            raise HTTPException(status_code=409, detail="This session has ended and cannot accept messages")

        # Whitespace validation
        if not payload.message_text or not payload.message_text.strip():
            raise HTTPException(status_code=422, detail="message_text cannot be empty or whitespace-only")

        # Prepare the next simulated customer response before persisting the
        # employee message. If the live provider fails transiently, the caller
        # can safely retry without creating duplicate messages in Supabase.
        simulator_turn = (
            session.get("interaction_mode") == "simulator"
            and payload.sender == "employee"
        )
        simulated_reply: Optional[MessageResponse] = None
        simulation = None
        if simulator_turn:
            stored_history = await asyncio.to_thread(
                self.message_repo.get_messages_for_session, session_id
            )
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
                simulation = await asyncio.to_thread(
                    self.simulator.generate_turn,
                    session,
                    generation_history,
                    session.get("conversation_summary", ""),
                    customer_turn,
                )
            except Exception as e:
                if is_rate_limited(e):
                    logger.warning(
                        "Live model rate limit while preparing customer turn for session %s: %s",
                        session_id,
                        e,
                    )
                else:
                    logger.exception(
                        "Could not prepare the next customer turn for session %s",
                        session_id,
                    )
                raise agent_failure_http_exception(
                    "Customer turn preparation is temporarily unavailable",
                    e,
                    session_id=session_id,
                    session_status="active",
                ) from e

        # Persist only after the live simulator has produced a valid response.
        saved_rec = await asyncio.to_thread(
            self.message_repo.create_message,
            session_id=session_id,
            sender=payload.sender,
            message_text=payload.message_text,
        )
        saved_message = MessageResponse(**saved_rec)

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

        return SendMessageResponse(
            saved_message=saved_message,
            simulated_customer_reply=simulated_reply,
            turn_output=turn_output,
        )

    def get_messages(self, session_id: str) -> List[MessageResponse]:
        session = self.session_repo.get_session(session_id)
        if not session:
            raise HTTPException(status_code=404, detail=f"Session '{session_id}' not found")
        messages = self.message_repo.get_messages_for_session(session_id)
        return [MessageResponse(**m) for m in messages]

    def get_turn_outputs(self, session_id: str):
        if not self.session_repo.get_session(session_id):
            raise HTTPException(status_code=404, detail=f"Session '{session_id}' not found")
        return self.turn_service.list_turn_outputs(session_id)
