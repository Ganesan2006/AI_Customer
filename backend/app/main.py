import asyncio
import logging
from contextlib import asynccontextmanager
from typing import AsyncGenerator
from pathlib import Path
from fastapi import FastAPI, HTTPException, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

try:
    from backend.app.config import settings
    from backend.app.routers import (
        sessions_router,
        messages_router,
        knowledge_router,
        coaching_router,
        coaching_reports_router,
        products_router,
        streaming_router,
        multimodal_router,
        analytics_router,
        screens_router,
    )
    from backend.app.services.session_service import SessionService
except ImportError:
    from app.config import settings
    from app.routers import (
        sessions_router,
        messages_router,
        knowledge_router,
        coaching_router,
        coaching_reports_router,
        products_router,
        streaming_router,
        multimodal_router,
        analytics_router,
        screens_router,
    )
    from app.services.session_service import SessionService

logger = logging.getLogger("backend.app.main")


async def _rag_recovery_loop(app: FastAPI, rag_client) -> None:
    """Periodically probe the RAG microservice whenever it is degraded or circuit-open."""
    while True:
        try:
            await asyncio.sleep(15.0)
            circuit_open = rag_client.circuit_state.get("state") != "closed"
            rag_healthy = getattr(app.state, "rag_healthy", False)
            if circuit_open or not rag_healthy:
                try:
                    health = await rag_client.get_health()
                    ok = health.get("status") == "healthy" and bool(health.get("pinecone_connected"))
                    if ok and not rag_healthy:
                        logger.info("RAG service recovered and connected to Pinecone (%s)", health.get("index_name"))
                    app.state.rag_healthy = ok
                    app.state.rag_last_error = None if ok else str(health)
                except Exception as exc:
                    app.state.rag_healthy = False
                    app.state.rag_last_error = str(exc)
        except asyncio.CancelledError:
            break
        except Exception as exc:
            logger.debug("RAG recovery probe iteration error: %s", exc)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """Lifespan context manager for startup, self-healing probes, and shutdown."""
    try:
        from backend.app.llm.llm_service import get_llm_service
        from backend.app.supabase_client.client import get_supabase_client
        from backend.app.services.rag_client import get_rag_client
    except ImportError:
        from app.llm.llm_service import get_llm_service
        from app.supabase_client.client import get_supabase_client
        from app.services.rag_client import get_rag_client

    app.state.llm_ready = False
    app.state.db_ready = False
    app.state.rag_healthy = False
    app.state.rag_last_error = None

    try:
        get_llm_service()
        app.state.llm_ready = True
    except Exception as exc:
        logger.warning("LLM service not ready at startup (will retry on demand): %s", exc)

    try:
        db_client = get_supabase_client()
        await asyncio.to_thread(lambda: db_client.table("sessions").select("session_id").limit(1).execute())
        app.state.db_ready = True
    except Exception as exc:
        logger.warning("Supabase check failed at startup (will auto-retry on requests): %s", exc)

    rag_client = get_rag_client()
    try:
        rag_health = await rag_client.get_health()
        app.state.rag_healthy = (
            rag_health.get("status") == "healthy" and bool(rag_health.get("pinecone_connected"))
        )
        if not app.state.rag_healthy:
            app.state.rag_last_error = f"RAG degraded: {rag_health}"
            logger.warning("RAG service started in degraded state: %s", rag_health)
    except Exception as exc:
        app.state.rag_healthy = False
        app.state.rag_last_error = str(exc)
        logger.warning(
            "RAG service unreachable at startup (%s); backend starting in resilient mode with auto-recovery",
            exc,
        )

    recovery_task = asyncio.create_task(_rag_recovery_loop(app, rag_client))
    logger.info(f"Starting {settings.app_name} in {settings.environment} mode")
    try:
        yield
    finally:
        recovery_task.cancel()
        try:
            await recovery_task
        except asyncio.CancelledError:
            pass
        await rag_client.aclose()
        logger.info(f"Shutting down {settings.app_name}")


def create_app() -> FastAPI:
    """FastAPI Application Factory."""
    app = FastAPI(
        title=settings.app_name,
        description="Backend API for AI Customer Support Coaching Assistant",
        version="1.0.0",
        lifespan=lifespan,
    )

    # 1. CORS Middleware (support configured origins + GitHub Pages/Render + IPv4/IPv6/LAN local dev)
    required_prod_origins = [
        "https://ganesan2006.github.io",
        "https://ai-customer-backend-t3e5.onrender.com",
    ]
    explicit_origins = list(dict.fromkeys(
        [o for o in settings.cors_origins if o != "*"] + required_prod_origins
    ))
    has_wildcard = "*" in settings.cors_origins
    origin_regex = (
        r"^(https?://.*|null)$"
        if has_wildcard
        else (
            r"^(https?://("
            r"localhost|127\.0\.0\.1|0\.0\.0\.0|\[::1\]|"
            r"192\.168\.\d+\.\d+|10\.\d+\.\d+\.\d+|172\.(?:1[6-9]|2\d|3[01])\.\d+\.\d+|"
            r"[^/]+\.(?:github\.io|onrender\.com|local)"
            r")(:\d+)?|null)$"
        )
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=explicit_origins,
        allow_origin_regex=origin_regex,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # 1.1 Cache Control Middleware (prevents stale cached JS/CSS in development)
    @app.middleware("http")
    async def add_no_cache_headers(request: Request, call_next):
        response = await call_next(request)
        if request.url.path.endswith((".js", ".css", ".html")) or "/api" in request.url.path:
            response.headers["Cache-Control"] = "no-cache, no-store, must-revalidate"
            response.headers["Pragma"] = "no-cache"
            response.headers["Expires"] = "0"
        return response

    # 2. Global Exception Handlers
    @app.exception_handler(HTTPException)
    async def http_exception_handler(request: Request, exc: HTTPException):
        return JSONResponse(
            status_code=exc.status_code,
            content={"detail": exc.detail},
            headers=exc.headers,
        )

    @app.exception_handler(Exception)
    async def unhandled_exception_handler(request: Request, exc: Exception):
        logger.exception("Unhandled error on %s %s", request.method, request.url.path)
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content={
                "detail": {
                    "message": "An unexpected internal error occurred. Please retry.",
                    "retryable": True,
                }
            },
        )

    # 3. Mount all modular routers under /api prefix
    api_prefix = settings.api_prefix.rstrip("/")
    app.include_router(products_router, prefix=api_prefix)
    app.include_router(sessions_router, prefix=api_prefix)
    app.include_router(messages_router, prefix=api_prefix)
    app.include_router(knowledge_router, prefix=api_prefix)
    app.include_router(coaching_router, prefix=api_prefix)
    app.include_router(coaching_reports_router, prefix=api_prefix)
    app.include_router(streaming_router, prefix=api_prefix)
    app.include_router(multimodal_router, prefix=api_prefix)
    app.include_router(analytics_router, prefix=api_prefix)

    # 4. Health and root diagnostic endpoints
    @app.get(f"{api_prefix}", tags=["Health"])
    def api_root():
        return {
            "name": settings.app_name,
            "version": "1.0.0",
            "status": "online",
            "environment": settings.environment,
        }

    @app.get("/health", tags=["Health"])
    @app.get(f"{api_prefix}/health", tags=["Health"])
    async def health(request: Request):
        try:
            from backend.app.supabase_client.client import get_supabase_client, reset_supabase_client
            from backend.app.services.rag_client import get_rag_client
        except ImportError:
            from app.supabase_client.client import get_supabase_client, reset_supabase_client
            from app.services.rag_client import get_rag_client

        db_ok = False
        db_error = None
        try:
            db_client = get_supabase_client()
            await asyncio.to_thread(lambda: db_client.table("sessions").select("session_id").limit(1).execute())
            db_ok = True
        except Exception as exc:
            reset_supabase_client()
            db_error = str(exc)

        rag_client = get_rag_client()
        rag_ok = False
        rag_detail = None
        try:
            rag_health = await rag_client.get_health()
            rag_ok = rag_health.get("status") == "healthy" and bool(rag_health.get("pinecone_connected"))
            rag_detail = rag_health
        except Exception as exc:
            rag_detail = {"status": "unreachable", "error": str(exc)}

        request.app.state.db_ready = db_ok
        request.app.state.rag_healthy = rag_ok

        overall_status = "healthy" if (db_ok and rag_ok) else ("degraded" if db_ok else "unhealthy")
        payload = {
            "status": overall_status,
            "database": "supabase" if db_ok else "unavailable",
            "database_error": db_error,
            "rag": {
                "connected": rag_ok,
                "circuit": rag_client.circuit_state,
                "detail": rag_detail,
            },
            "environment": settings.environment,
        }
        return JSONResponse(
            status_code=status.HTTP_200_OK if db_ok else status.HTTP_503_SERVICE_UNAVAILABLE,
            content=payload,
        )

    # 5. Static frontend assets & UI Screen routes
    frontend_dir = Path(__file__).resolve().parent.parent.parent / "frontend"
    if frontend_dir.exists():
        css_dir = frontend_dir / "css"
        js_dir = frontend_dir / "js"
        if css_dir.is_dir():
            app.mount("/css", StaticFiles(directory=str(css_dir)), name="css")
        if js_dir.is_dir():
            app.mount("/js", StaticFiles(directory=str(js_dir)), name="js")
        app.mount("/app", StaticFiles(directory=str(frontend_dir), html=True), name="frontend_app")

    # 6. Mount HTML screen router
    app.include_router(screens_router)

    return app


app = create_app()
