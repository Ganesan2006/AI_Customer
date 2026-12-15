from fastapi import APIRouter, File, UploadFile, HTTPException, status
from pydantic import BaseModel

try:
    from backend.app.routers.sessions import get_session_service
    from backend.app.services.rag_client import get_rag_client
except ImportError:
    from app.routers.sessions import get_session_service
    from app.services.rag_client import get_rag_client

router = APIRouter(tags=["Multi-Modal Defect Analysis"])


class ImageDiagnosisResponse(BaseModel):
    session_id: str
    filename: str
    extracted_text: str
    status: str


@router.post(
    "/sessions/{session_id}/diagnose-image",
    status_code=status.HTTP_200_OK,
    response_model=ImageDiagnosisResponse,
    summary="Extract visual content from a customer-uploaded image",
)
async def diagnose_hardware_image(
    session_id: str,
    file: UploadFile = File(...),
) -> ImageDiagnosisResponse:
    """
    Extracts visible text and visual descriptions from customer-uploaded product
    photos using the configured vision-language model.
    """
    session_service = get_session_service()
    try:
        session = await session_service.get_session(session_id)
    except HTTPException:
        raise HTTPException(status_code=404, detail=f"Session '{session_id}' not found")
    if session.status != "active":
        raise HTTPException(status_code=409, detail="This session has ended and cannot run more agents")

    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="Uploaded image file is empty")

    filename = file.filename or "photo.jpg"
    product_name = session.product_name or "Product"

    # Delegate to the RAG service using backend-to-service authentication.
    rag_client = get_rag_client()
    try:
        diagnosis = await rag_client.diagnose_image(
            file_bytes=content,
            filename=filename,
            session_id=session_id,
            notes=f"Inspection for {product_name}",
        )
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    extracted_text = diagnosis.get("extracted_text")
    if not extracted_text:
        raise HTTPException(status_code=502, detail="Image analysis returned no extracted content")

    return ImageDiagnosisResponse(
        session_id=session_id,
        filename=filename,
        extracted_text=extracted_text,
        status=diagnosis.get("status", "analyzed"),
    )
