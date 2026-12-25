import asyncio
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Optional
import uuid
from fastapi import HTTPException, UploadFile

try:
    from backend.app.schemas.knowledge import (
        KnowledgeDocDeleteResponse,
        KnowledgeDocResponse,
    )
    from backend.app.supabase_client import KnowledgeRepository, DocumentStorage
except ImportError:
    from app.schemas.knowledge import (
        KnowledgeDocDeleteResponse,
        KnowledgeDocResponse,
    )
    from app.supabase_client import KnowledgeRepository, DocumentStorage

try:
    from backend.app.services.rag_client import RAGServiceClient, get_rag_client
except ImportError:
    from app.services.rag_client import RAGServiceClient, get_rag_client

logger = logging.getLogger("backend.app.services.knowledge_service")


ALLOWED_EXTENSIONS = {
    "PDF",
    "DOCX",
    "PNG",
    "JPG",
    "JPEG",
    "WEBP",
    "BMP",
    "TXT",
    "MD",
    "MARKDOWN",
    "JSON",
}
CONTENT_TYPE_MAP = {
    "PDF": "application/pdf",
    "DOCX": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    "PNG": "image/png",
    "JPG": "image/jpeg",
    "JPEG": "image/jpeg",
    "WEBP": "image/webp",
    "BMP": "image/bmp",
    "TXT": "text/plain",
    "MD": "text/markdown",
    "MARKDOWN": "text/markdown",
    "JSON": "application/json",
}
MAX_FILE_SIZE = 10 * 1024 * 1024  # 10 MB


class KnowledgeService:
    def __init__(
        self,
        knowledge_repo: Optional[KnowledgeRepository] = None,
        storage: Optional[DocumentStorage] = None,
        rag_client: Optional[RAGServiceClient] = None,
    ):
        self.knowledge_repo = knowledge_repo or KnowledgeRepository()
        self.storage = storage or DocumentStorage()
        self.rag_client = rag_client or get_rag_client()

    async def upload_document(self, file: UploadFile) -> KnowledgeDocResponse:
        filename = file.filename or "uploaded_file.txt"
        ext = Path(filename).suffix.lstrip(".").upper()

        if ext not in ALLOWED_EXTENSIONS:
            raise HTTPException(
                status_code=400,
                detail=(
                    f"Unsupported file extension '.{ext}'. Allowed extensions are: "
                    "PDF, DOCX, PNG, JPG, JPEG, WEBP, BMP, TXT, MD, MARKDOWN, JSON"
                ),
            )

        content_bytes = await file.read()
        if len(content_bytes) > MAX_FILE_SIZE:
            raise HTTPException(
                status_code=413,
                detail="File size exceeds maximum allowed limit of 10MB",
            )

        # Unique document ID
        ts_suffix = str(int(datetime.now(timezone.utc).timestamp() * 1000))[-4:]
        document_id = f"DOC-{ts_suffix}-{uuid.uuid4().hex[:3].upper()}"
        storage_path = f"{document_id}/{filename}"

        ctype = file.content_type or CONTENT_TYPE_MAP.get(ext, "application/octet-stream")

        # 1. Upload to Supabase Storage
        await asyncio.to_thread(
            self.storage.upload_file,
            storage_path,
            content_bytes,
            content_type=ctype,
        )

        # 2. Ingest into RAG Service via URL call with SYSTEM verification
        try:
            ingest_result = await self.rag_client.ingest_uploaded_files(
                [(filename, content_bytes)], session_id="SYSTEM"
            )
            if not ingest_result.get("success"):
                raise RuntimeError(ingest_result.get("message") or "RAG ingestion failed")
        except Exception as exc:
            # Roll back orphaned storage object when RAG ingestion fails
            try:
                await asyncio.to_thread(self.storage.delete_file, storage_path)
            except Exception:
                logger.warning("Failed to clean up storage object %s after RAG error", storage_path)
            raise HTTPException(
                status_code=503,
                detail={
                    "message": f"Knowledge indexing failed: {exc}",
                    "retryable": True,
                },
            ) from exc

        # 3. Save to knowledge repository
        doc_record = await asyncio.to_thread(
            self.knowledge_repo.create_document,
            document_id=document_id,
            filename=filename,
            file_type=ext,
            storage_path=storage_path,
            processing_status="indexed",
        )

        return KnowledgeDocResponse(**doc_record)

    def list_documents(self, limit: int = 100) -> List[KnowledgeDocResponse]:
        docs = self.knowledge_repo.list_documents(limit=limit)
        return [KnowledgeDocResponse(**d) for d in docs]

    async def delete_document(self, document_id: str) -> KnowledgeDocDeleteResponse:
        doc = await asyncio.to_thread(self.knowledge_repo.get_document, document_id)
        if not doc:
            raise HTTPException(status_code=404, detail=f"Document '{document_id}' not found")

        # 1. Remove vectors from RAG index (best-effort if RAG is unreachable)
        filename = doc.get("filename")
        if filename:
            try:
                await self.rag_client.delete_document_vectors(str(filename), session_id="SYSTEM")
            except Exception as exc:
                logger.warning("RAG vector deletion warning for %s: %s", filename, exc)

        # 2. Remove storage asset (best-effort if already deleted)
        storage_path = doc.get("storage_path")
        if storage_path:
            try:
                await asyncio.to_thread(self.storage.delete_file, storage_path)
            except Exception as exc:
                logger.warning("Storage deletion warning for %s: %s", storage_path, exc)
        # 3. Delete from repository
        await asyncio.to_thread(self.knowledge_repo.delete_document, document_id)

        return KnowledgeDocDeleteResponse(deleted=True, document_id=document_id)
