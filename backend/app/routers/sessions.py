from functools import lru_cache
from typing import List
from fastapi import APIRouter, Depends, status

try:
    from backend.app.schemas.session import (
        SessionCreate,
        SessionDeleteResponse,
        SessionResponse,
        SessionUpdate,
    )
    from backend.app.services.session_service import SessionService
except ImportError:
    from app.schemas.session import (
        SessionCreate,
        SessionDeleteResponse,
        SessionResponse,
        SessionUpdate,
    )
    from app.services.session_service import SessionService

router = APIRouter(tags=["Sessions"])


@lru_cache()
def get_session_service() -> SessionService:
    return SessionService()


@router.post(
    "/sessions",
    status_code=status.HTTP_201_CREATED,
    response_model=SessionResponse,
    summary="Create a new session",
)
@router.post(
    "/sessions/",
    status_code=status.HTTP_201_CREATED,
    response_model=SessionResponse,
    include_in_schema=False,
)
async def create_session(
    payload: SessionCreate,
    service: SessionService = Depends(get_session_service),
) -> SessionResponse:
    return await service.create_session(payload)


@router.get(
    "/sessions",
    status_code=status.HTTP_200_OK,
    response_model=List[SessionResponse],
    summary="List all sessions",
)
@router.get(
    "/sessions/",
    status_code=status.HTTP_200_OK,
    response_model=List[SessionResponse],
    include_in_schema=False,
)
def list_sessions(
    limit: int = 100,
    service: SessionService = Depends(get_session_service),
) -> List[SessionResponse]:
    return service.list_sessions(limit=limit)


@router.get(
    "/sessions/{session_id}",
    status_code=status.HTTP_200_OK,
    response_model=SessionResponse,
    summary="Retrieve session details with agent outputs",
)
@router.get(
    "/sessions/{session_id}/",
    status_code=status.HTTP_200_OK,
    response_model=SessionResponse,
    include_in_schema=False,
)
async def get_session(
    session_id: str,
    service: SessionService = Depends(get_session_service),
) -> SessionResponse:
    return await service.get_session(session_id)


@router.patch(
    "/sessions/{session_id}",
    status_code=status.HTTP_200_OK,
    response_model=SessionResponse,
    summary="Update session fields",
)
def update_session(
    session_id: str,
    payload: SessionUpdate,
    service: SessionService = Depends(get_session_service),
) -> SessionResponse:
    return service.update_session(session_id, payload)


@router.post(
    "/sessions/{session_id}/end",
    status_code=status.HTTP_200_OK,
    response_model=SessionResponse,
    summary="End an active support session",
)
def end_session(
    session_id: str,
    service: SessionService = Depends(get_session_service),
) -> SessionResponse:
    return service.end_session(session_id)


@router.delete(
    "/sessions/{session_id}",
    status_code=status.HTTP_200_OK,
    response_model=SessionDeleteResponse,
    summary="Delete a support session and its transcript",
)
@router.delete(
    "/sessions/{session_id}/",
    status_code=status.HTTP_200_OK,
    response_model=SessionDeleteResponse,
    include_in_schema=False,
)
def delete_session(
    session_id: str,
    service: SessionService = Depends(get_session_service),
) -> SessionDeleteResponse:
    return service.delete_session(session_id)
