"""
FastAPI Routes for Document Ingestion and Hybrid Information Retrieval.
"""

import asyncio
from typing import List, Optional
from fastapi import APIRouter, UploadFile, File, Form, Depends, HTTPException, status

from .schemas import (
    UploadResponse,
    RetrieveRequest,
    RetrieveResponse,
    HealthResponse,
    StatsResponse,
)
from .auth import authenticate_backend_request
from ..service import RAGService
from ..parsers.vlm_image_parser import VLMImageParser


# Global singleton instances
_rag_service_instance: RAGService | None = None
_vlm_parser_instance: VLMImageParser | None = None


def get_rag_service() -> RAGService:
    """Dependency provider for RAGService."""
    global _rag_service_instance
    if _rag_service_instance is None:
        _rag_service_instance = RAGService()
    return _rag_service_instance


def get_vlm_parser() -> VLMImageParser:
    """Cached dependency provider for VLMImageParser."""
    global _vlm_parser_instance
    if _vlm_parser_instance is None:
        _vlm_parser_instance = VLMImageParser()
    return _vlm_parser_instance


router = APIRouter(prefix="/api/v1", tags=["RAG Knowledge Base & Hybrid Retrieval"])


@router.post(
    "/documents/upload",
    response_model=UploadResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Upload multiple documents to Pinecone Knowledge Base",
    description=(
        "Concurrently ingests multiple files (PDF, Word .docx/.doc, Images via VLM, Markdown, TXT, JSON), "
        "extracts text with LangChain loaders & Vision-Language Model, applies RecursiveCharacterTextSplitter chunking, "
        "computes dense and BM25 sparse vector embeddings, and stores them in Pinecone."
    ),
)
async def upload_documents(
    files: List[UploadFile] = File(
        ...,
        description="List of document files (.pdf, .docx, .png, .jpg, .md, .txt, .json) to ingest"
    ),
    session_id: str = Depends(authenticate_backend_request),
    service: RAGService = Depends(get_rag_service),
) -> UploadResponse:
    if not files:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="At least one file must be provided for upload.",
        )

    # Concurrently read uploaded file bytes
    file_payloads = []
    for file in files:
        content = await file.read()
        file_payloads.append((file.filename or "unknown_file", content))

    # Process and index asynchronously without blocking the FastAPI event loop
    try:
        response = await service.ingest_uploaded_files(file_payloads)
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Document ingestion temporarily unavailable: {exc}",
        ) from exc
    response.session_id = session_id

    if not response.success:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=response.message,
        )

    return response


@router.post(
    "/documents/retrieve",
    response_model=RetrieveResponse,
    summary="Retrieve relevant document chunks using Pinecone Hybrid Search",
    description=(
        "Based on the input query, optionally rewrites the question to improve Pinecone relevance, "
        "generates dense semantic embeddings and BM25 sparse keyword vectors, "
        "retrieves the top-k most relevant passages, and uses the configured VLM/LLM to return a "
        "grounded summary with inline [source#chunk_id] citations."
    ),
)
async def retrieve_relevant_information(
    request: RetrieveRequest,
    session_id: str = Depends(authenticate_backend_request),
    service: RAGService = Depends(get_rag_service),
) -> RetrieveResponse:
    try:
        if not request.session_id:
            request.session_id = session_id
        response = await service.retrieve_relevant_information(request)
        response.session_id = session_id
        return response
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Retrieval error: {str(e)}",
        )


@router.delete(
    "/documents/{source:path}",
    summary="Delete all indexed vectors for a document source",
)
async def delete_document_vectors(
    source: str,
    session_id: str = Depends(authenticate_backend_request),
    service: RAGService = Depends(get_rag_service),
):
    try:
        result = await service.delete_document(source)
        return {"session_id": session_id, **result}
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Vector deletion unavailable: {exc}",
        ) from exc


@router.post(
    "/multimodal/diagnose",
    summary="Extract visual content from an uploaded image with a VLM",
)
async def diagnose_product_image(
    file: UploadFile = File(...),
    notes: Optional[str] = Form(None),
    session_id: str = Depends(authenticate_backend_request),
):
    try:
        content = await file.read()
        vlm = get_vlm_parser()
        documents = await asyncio.to_thread(
            vlm.parse_image_bytes,
            content,
            filename=file.filename or "uploaded_image.png",
        )
        extracted_text = "\n\n".join(document.page_content for document in documents)
        return {
            "session_id": session_id,
            "filename": file.filename,
            "notes": notes,
            "extracted_text": extracted_text,
            "status": "analyzed"
        }
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Image analysis unavailable: {e}",
        ) from e


@router.get(
    "/health",
    response_model=HealthResponse,
    summary="Service health check",
)
async def health_check(
    service: RAGService = Depends(get_rag_service),
) -> HealthResponse:
    return await service.get_health()


@router.get(
    "/stats",
    response_model=StatsResponse,
    summary="Knowledge base statistics",
)
async def get_stats(
    service: RAGService = Depends(get_rag_service),
) -> StatsResponse:
    return await service.get_stats()
