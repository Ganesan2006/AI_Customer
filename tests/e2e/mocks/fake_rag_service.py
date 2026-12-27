"""In-process stand-in for the RAG microservice. TEST DOUBLE: no Pinecone, embeddings or network.

The backend's real `RAGServiceClient` (headers, retries, JSON handling) talks to this small FastAPI
app through an in-memory transport. Response fields follow `rag_service/api/schemas.py`.
Ranking is plain word overlap, so it says nothing about real retrieval quality.
"""

import re
from typing import Any, Dict, List, Optional, Set

import httpx
from fastapi import FastAPI, File, Header, HTTPException, UploadFile

from backend.app.services.rag_client import RAGServiceClient

TEST_SECRET = "offline-test-secret"
_STOP_WORDS = {
    "the", "and", "for", "with", "that", "this", "your", "you", "are", "was", "has", "have", "not",
    "from", "after", "when", "what", "how", "can", "will", "please", "product", "customer",
}


def _words(text: str) -> Set[str]:
    return {w for w in re.findall(r"[a-z0-9]{3,}", text.lower()) if w not in _STOP_WORDS}


def build_fake_rag_app(index: Dict[str, Dict[str, Any]]) -> FastAPI:
    app = FastAPI(title="Fake RAG service (test double)")

    def authenticate(secret: Optional[str], session_id: Optional[str]) -> str:
        """Same rules and status codes as rag_service/api/auth.py."""
        if not session_id or not session_id.strip():
            raise HTTPException(status_code=401, detail="Missing 'X-Session-ID' header.")
        if secret != TEST_SECRET:
            raise HTTPException(status_code=403, detail="A valid X-Internal-Secret header is required")
        if session_id != "SYSTEM" and not session_id.startswith("SES-"):
            raise HTTPException(status_code=422, detail="Malformed session ID. Expected format 'SES-...'.")
        return session_id

    @app.get("/api/v1/health")
    def health() -> Dict[str, Any]:
        return {
            "status": "healthy", "pinecone_connected": True,
            "index_name": "fake-in-memory-index", "metric": "dotproduct",
        }

    @app.post("/api/v1/documents/upload", status_code=201)
    async def upload(
        files: List[UploadFile] = File(...),
        x_internal_secret: Optional[str] = Header(None),
        x_session_id: Optional[str] = Header(None),
    ) -> Dict[str, Any]:
        session_id = authenticate(x_internal_secret, x_session_id)
        processed = []
        for file in files:
            raw = await file.read()
            name = file.filename or "unknown_file"
            # PDFs and images are accepted but not parsed here: only text formats become searchable.
            text = raw.decode("utf-8", errors="replace").strip() if name.lower().endswith((".txt", ".md", ".json")) else ""
            if text:
                chunk_id = f"{name}_chunk_0"
                index[chunk_id] = {"id": chunk_id, "source": name, "content": text}
            processed.append({
                "filename": name, "file_type": name.rsplit(".", 1)[-1].lower(),
                "chunks_count": int(bool(text)), "total_characters": len(text),
            })
        return {
            "success": True, "message": "indexed in memory", "documents_processed": len(processed),
            "total_chunks_indexed": sum(f["chunks_count"] for f in processed),
            "files": processed, "session_id": session_id,
        }

    @app.post("/api/v1/documents/retrieve")
    def retrieve(
        payload: Dict[str, Any],
        x_internal_secret: Optional[str] = Header(None),
        x_session_id: Optional[str] = Header(None),
    ) -> Dict[str, Any]:
        session_id = authenticate(x_internal_secret, x_session_id)
        query = str(payload.get("query") or "")
        if not query:
            raise HTTPException(status_code=422, detail="query is required")
        query_words = _words(query)
        chunks = []
        for chunk in index.values():
            shared = query_words & _words(chunk["content"])
            if len(shared) >= 2:
                chunks.append({
                    **chunk,
                    "score": round(len(shared) / len(query_words), 4),
                    "metadata": {"title": chunk["source"], "section": "full text", "chunk_id": chunk["id"]},
                })
        chunks.sort(key=lambda c: (-c["score"], c["id"]))
        top_k = int(payload.get("top_k") or 5)
        chunks = chunks[:top_k]
        return {
            "session_id": session_id, "original_query": query, "rewritten_query": query,
            "alpha_used": payload.get("alpha", 0.5), "top_k": top_k,
            "total_retrieved": len(chunks), "summary": "", "chunks": chunks,
        }

    @app.delete("/api/v1/documents/{source:path}")
    def delete(
        source: str,
        x_internal_secret: Optional[str] = Header(None),
        x_session_id: Optional[str] = Header(None),
    ) -> Dict[str, Any]:
        session_id = authenticate(x_internal_secret, x_session_id)
        doomed = [cid for cid, chunk in index.items() if chunk["source"] == source]
        for chunk_id in doomed:
            del index[chunk_id]
        return {"session_id": session_id, "deleted": True, "source": source}

    return app


class OfflineRAGClient(RAGServiceClient):
    """The real client with only its network transport replaced."""

    def __init__(self) -> None:
        super().__init__(base_url="http://rag.test", internal_secret=TEST_SECRET, max_retries=1)
        self.index: Dict[str, Dict[str, Any]] = {}
        self._app = build_fake_rag_app(self.index)

    def _get_client(self, timeout: Optional[float] = None) -> httpx.AsyncClient:
        if self._client is None or self._client.is_closed:
            self._client = httpx.AsyncClient(transport=httpx.ASGITransport(app=self._app))
        return self._client
