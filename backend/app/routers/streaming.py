import asyncio
import json
import logging
from typing import Any, AsyncGenerator, Dict, Set
from fastapi import APIRouter, Depends, WebSocket, WebSocketDisconnect, HTTPException
from fastapi.responses import StreamingResponse

try:
    from backend.app.routers.sessions import get_session_service
    from backend.app.routers.messages import get_message_service
    from backend.app.schemas.message import MessageCreate
    from backend.app.services.message_service import MessageService
except ImportError:
    from app.routers.sessions import get_session_service
    from app.routers.messages import get_message_service
    from app.schemas.message import MessageCreate
    from app.services.message_service import MessageService

logger = logging.getLogger("backend.app.routers.streaming")
router = APIRouter(tags=["Real-time Streaming & WebSockets"])


# Connection manager for active WebSockets
class ConnectionManager:
    def __init__(self):
        self.active_connections: Dict[str, Set[WebSocket]] = {}

    async def connect(self, session_id: str, websocket: WebSocket):
        await websocket.accept()
        if session_id not in self.active_connections:
            self.active_connections[session_id] = set()
        self.active_connections[session_id].add(websocket)
        logger.info(f"Client connected to session {session_id} WebSocket")

    def disconnect(self, session_id: str, websocket: WebSocket):
        if session_id in self.active_connections:
            self.active_connections[session_id].discard(websocket)
            if not self.active_connections[session_id]:
                del self.active_connections[session_id]
        logger.info(f"Client disconnected from session {session_id} WebSocket")

    async def broadcast(self, session_id: str, message: dict):
        if session_id in self.active_connections:
            dead_sockets = set()
            payload = json.dumps(message)
            for connection in self.active_connections[session_id]:
                try:
                    await connection.send_text(payload)
                except Exception:
                    dead_sockets.add(connection)
            for dead in dead_sockets:
                self.active_connections[session_id].discard(dead)


manager = ConnectionManager()


@router.get(
    "/sessions/{session_id}/stream",
    summary="Server-Sent Events token stream for the latest saved customer turn",
)
async def stream_session_response(session_id: str):
    """
    Stream the latest persisted customer message. Generation and agent processing
    happen through the messages endpoint so streamed text cannot bypass persistence.
    """
    session_service = get_session_service()
    try:
        session = await session_service.get_session(session_id)
    except HTTPException:
        raise HTTPException(status_code=404, detail=f"Session '{session_id}' not found")

    messages = await asyncio.to_thread(get_message_service().get_messages, session_id)
    latest_customer_message = next(
        (message for message in reversed(messages) if message.sender == "customer"),
        None,
    )
    if latest_customer_message is None:
        raise HTTPException(status_code=409, detail="This session has no saved customer message to stream")
    suggested = latest_customer_message.message_text

    async def event_generator() -> AsyncGenerator[str, None]:
        # 1. Typing indicator start
        yield f"event: typing\ndata: {json.dumps({'status': 'typing', 'sender': 'customer'})}\n\n"
        # Stream tokens from the live generated customer reply.
        words = suggested.split(" ")
        for i, word in enumerate(words):
            token = word + (" " if i < len(words) - 1 else "")
            payload = json.dumps({"token": token, "index": i, "is_final": i == len(words) - 1})
            yield f"event: token\ndata: {payload}\n\n"
            await asyncio.sleep(0.02)

        # 4. Typing indicator complete
        yield f"event: typing\ndata: {json.dumps({'status': 'idle', 'sender': 'customer'})}\n\n"
        yield f"event: done\ndata: {json.dumps({'status': 'completed'})}\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@router.post(
    "/sessions/{session_id}/messages/stream",
    summary="Send a message and stream each Stage 1 / Stage 2 agent result as it becomes available",
)
async def stream_send_message(
    session_id: str,
    payload: MessageCreate,
    service: MessageService = Depends(get_message_service),
):
    session = await asyncio.to_thread(service.session_repo.get_session, session_id)
    if not session:
        raise HTTPException(status_code=404, detail=f"Session '{session_id}' not found")
    if session.get("status", "active") != "active":
        raise HTTPException(status_code=409, detail="This session has ended and cannot accept messages")
    if not payload.message_text or not payload.message_text.strip():
        raise HTTPException(status_code=422, detail="message_text cannot be empty or whitespace-only")

    queue: asyncio.Queue[tuple[str, Dict[str, Any]] | None] = asyncio.Queue()

    async def on_event(event_name: str, data: Dict[str, Any]) -> None:
        await queue.put((event_name, data))

    async def _runner() -> None:
        try:
            response = await service.send_message(session_id, payload, event_callback=on_event)
            await queue.put(("complete", response.model_dump(mode="json")))
        except HTTPException as exc:
            await queue.put(("error", {"status_code": exc.status_code, "detail": exc.detail}))
        except Exception as exc:
            logger.exception("Streaming message pipeline failed for session %s", session_id)
            await queue.put(("error", {"status_code": 500, "detail": str(exc)}))
        finally:
            await queue.put(None)

    task = asyncio.create_task(_runner())

    async def event_generator() -> AsyncGenerator[str, None]:
        try:
            while True:
                item = await queue.get()
                if item is None:
                    break
                event_name, data = item
                yield f"event: {event_name}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"
        finally:
            if not task.done():
                task.cancel()

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@router.websocket("/ws/sessions/{session_id}")
async def websocket_session_endpoint(websocket: WebSocket, session_id: str):
    """
    Bi-directional WebSocket for real-time typing indicators, messaging,
    and live session updates.
    """
    session = await asyncio.to_thread(get_session_service().session_repo.get_session, session_id)
    if not session:
        await websocket.close(code=4404, reason="Session not found")
        return
    if session.get("status", "active") != "active":
        await websocket.close(code=4409, reason="Session has ended")
        return

    await manager.connect(session_id, websocket)
    try:
        while True:
            data = await websocket.receive_text()
            try:
                event = json.loads(data)
            except json.JSONDecodeError:
                event = {"type": "raw", "data": data}

            event_type = event.get("type", "message")
            if event_type == "typing":
                # Broadcast typing status to peers (e.g. employee or observer)
                await manager.broadcast(
                    session_id,
                    {
                        "type": "typing_indicator",
                        "sender": event.get("sender", "customer"),
                        "is_typing": event.get("is_typing", True),
                    },
                )
            elif event_type == "ping":
                await websocket.send_text(json.dumps({"type": "pong"}))
            else:
                # Echo / broadcast session event
                await manager.broadcast(
                    session_id,
                    {
                        "type": "session_event",
                        "session_id": session_id,
                        "payload": event,
                    },
                )
    except WebSocketDisconnect:
        manager.disconnect(session_id, websocket)
