"""Runs the real FastAPI app in this process for evaluation.

mocked: scripted LLM, in-memory database, reference knowledge, network blocked. Costs nothing.
live:   the app's own LLM service with the configured provider. PAID. The database is still in-memory.

The deployed Supabase database cannot be reached in either mode: its settings are blanked before the
app is imported and its client is replaced. Application code is not changed; it is only observed.
"""

import contextlib
import logging
import os
import re
import socket
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional
from unittest import mock
from urllib.parse import urlparse

REPO_ROOT = Path(__file__).resolve().parents[4]
MOCKED, LIVE = "mocked", "live"
LLM_KEYS = {"groq": ("GROQ_API_KEY",), "openai": ("OPENAI_API_KEY",)}
_DATABASE_SETTINGS = ("SUPABASE_URL", "SUPABASE_KEY", "SUPABASE_SERVICE_ROLE_KEY")
_OTHER_SECRETS = ("GROQ_API_KEY", "GROQ_API_KEY2", "OPENAI_API_KEY", "GEMINI_API_KEY", "PINECONE_API_KEY")
# Settings that change results. Listed one by one so a secret can never end up in a report.
REPORTED_SETTINGS = (
    "llm_provider", "groq_model", "fast_tier_groq_model", "standard_tier_groq_model", "fast_tier_openai_model",
    "standard_tier_openai_model", "enable_task_model_routing", "llm_request_timeout", "llm_max_retries",
    "agent_execution_timeout", "escalation_risk_threshold", "token_optimization_enabled", "token_budget_mode",
    "rag_top_k", "rag_min_relevance_score", "rag_chunk_max_tokens",
)
SHARED_INDEX = "rag-hybrid-search"  # default of rag_service/config.py
_LOGGED_EVENTS = (
    ("retry", "retrying in"),
    ("rate_limited", "rate-limited"),
    ("provider_failover", "failing over to"),
    ("hidden_query_failure", "Knowledge query rewrite failed"),
    ("hidden_selection_failure", "Knowledge selection failed"),
    ("hidden_risk_failure", "Escalation risk LLM reasoning failed"),
)


class UnsafeConfiguration(RuntimeError):
    """The requested run could cost money, reach production or mix up mocked and live results."""


def custom_endpoint() -> Optional[str]:
    """Host of an overridden provider address, so answers from a proxy or local model are labelled as such."""
    for name in ("GROQ_API_BASE", "GROQ_BASE_URL", "OPENAI_API_BASE", "OPENAI_BASE_URL"):
        if os.environ.get(name, "").strip():
            return urlparse(os.environ[name]).hostname or "unknown address"
    return None


def redact(text: str) -> str:
    """Remove API keys and configured secrets from text that will be written to disk."""
    for name in (*_DATABASE_SETTINGS, *_OTHER_SECRETS, "RAG_INTERNAL_SECRET"):
        value = os.environ.get(name) or ""
        if len(value) >= 8:
            text = text.replace(value, "[redacted]")
    return re.sub(r"\b(?:gsk_|sk-|pcsk_|AIza)[\w*-]{6,}", "[redacted]", text)


def check_rag_url(url: str) -> str:
    if urlparse(url).hostname not in {"localhost", "127.0.0.1", "::1"}:
        raise UnsafeConfiguration("The RAG service must run on this machine; a shared or deployed service is refused.")
    return url


def check_rag_index(url: str) -> str:
    """Name of the Pinecone index behind a local RAG service. The default name is the shared one, so it is refused."""
    import httpx

    try:
        index = httpx.get(f"{url.rstrip('/')}/api/v1/health", timeout=20).raise_for_status().json().get("index_name")
    except (httpx.HTTPError, ValueError) as exc:
        raise UnsafeConfiguration(f"The RAG service at {url} did not answer its health check ({type(exc).__name__}).") from exc
    if not index or index == SHARED_INDEX:
        raise UnsafeConfiguration(f"The RAG service uses the index {index!r}. Start it with a separate PINECONE_INDEX_NAME.")
    return index


class Recorder:
    """What really happened at the model and retrieval boundaries, whatever the app reports."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._thread = threading.local()
        self.clear()

    def clear(self) -> None:
        """Start a new request. An agent that timed out may still be running and must not count for this one."""
        with self._lock:
            self.request = getattr(self, "request", 0) + 1
            self.llm_calls: List[Dict[str, Any]] = []
            self.retrievals: List[Dict[str, Any]] = []
            self.events: Dict[str, int] = {}

    def begin_call(self) -> int:
        self._thread.request = self.request  # the agent's later log messages come from the same thread
        return self.request

    def add_event(self, name: str) -> None:
        with self._lock:
            if getattr(self._thread, "request", self.request) != self.request:
                name = "late_" + name
            self.events[name] = self.events.get(name, 0) + 1

    def add_call(self, call: Dict[str, Any], request: int) -> None:
        with self._lock:
            if request == self.request:
                self.llm_calls.append(call)
            else:
                self.events["late_llm_call"] = self.events.get("late_llm_call", 0) + 1


class _EventLog(logging.Handler):
    """Counts retry and failure warnings. Only the kind is kept: messages may quote provider errors."""

    def __init__(self, recorder: Recorder) -> None:
        super().__init__(logging.WARNING)
        self.recorder = recorder

    def emit(self, record: logging.LogRecord) -> None:
        message = record.getMessage()
        for name, marker in _LOGGED_EVENTS:
            if marker in message:
                self.recorder.add_event(name)


def _observe_llm(service: Any, recorder: Recorder, task_names: Dict[str, str]) -> Any:
    """Pass every model call through unchanged while recording it."""
    from langchain_core.runnables import RunnableLambda

    build_client = service._get_llm_client

    def observed_client(provider: str, model_name: Optional[str] = None, max_tokens: Optional[int] = None) -> Any:
        client = build_client(provider, model_name, max_tokens=max_tokens)

        def call(prompt: Any) -> Any:
            entry: Dict[str, Any] = {
                "task": task_names.get(prompt.to_messages()[0].content, "unknown"),
                "provider": provider, "model": model_name or getattr(client, "model_name", None), "ok": False,
            }
            request, started = recorder.begin_call(), time.perf_counter()
            try:
                answer = client.invoke(prompt)
                usage = getattr(answer, "usage_metadata", None) or {}
                entry.update(
                    ok=True, finish_reason=(getattr(answer, "response_metadata", None) or {}).get("finish_reason"),
                    input_tokens=usage.get("input_tokens"), output_tokens=usage.get("output_tokens"),
                )
                return answer
            except Exception as exc:
                entry.update(error_type=type(exc).__name__, status_code=getattr(exc, "status_code", None))
                raise
            finally:
                entry["latency_ms"] = round((time.perf_counter() - started) * 1000, 1)
                recorder.add_call(entry, request)

        return RunnableLambda(call)

    return mock.patch.object(service, "_get_llm_client", observed_client)


def _observe_retrieval(client: Any, recorder: Recorder) -> Any:
    retrieve = client.retrieve_recommendation_context

    async def observed(*args: Any, **kwargs: Any) -> Dict[str, Any]:
        started = time.perf_counter()
        entry: Dict[str, Any] = {"ok": False, "chunks": []}
        try:
            result = await retrieve(*args, **kwargs)
            entry.update(ok=True, chunks=[
                {"id": c.get("id"), "source": c.get("source"), "score": c.get("score"), "content": c.get("content")}
                for c in result.get("chunks", [])
            ])
            return result
        finally:
            entry["latency_ms"] = round((time.perf_counter() - started) * 1000, 1)
            recorder.retrievals.append(entry)

    return mock.patch.object(client, "retrieve_recommendation_context", observed)


class ReferenceKnowledge:
    """Hands each turn exactly the reference texts chosen for it. Nothing is searched, so retrieval is not tested."""

    def __init__(self, entries: Dict[str, Dict[str, Any]], recorder: Recorder) -> None:
        self.entries, self.recorder, self.refs = entries, recorder, []

    async def get_health(self) -> Dict[str, Any]:
        return {"status": "healthy", "index_name": "none: reference texts are supplied"}

    async def aclose(self) -> None:
        """Nothing to close; the app calls this when it stops."""

    async def retrieve_recommendation_context(self, query: str, session_id: str, top_k: int = 5, **_: Any) -> Dict[str, Any]:
        chunks = [{
            "id": ref, "source": self.entries[ref]["source"], "content": self.entries[ref]["text"], "score": 1.0,
            "metadata": {"title": self.entries[ref]["title"], "section": "", "chunk_id": ref},
        } for ref in self.refs]
        self.recorder.retrievals.append({"ok": True, "supplied": True, "chunks": [
            {k: c[k] for k in ("id", "source", "score", "content")} for c in chunks]})
        return {"session_id": session_id, "original_query": query, "rewritten_query": query, "alpha_used": 0.5,
                "top_k": top_k, "total_retrieved": len(chunks), "summary": "", "chunks": chunks}


@contextlib.contextmanager
def _network_blocked() -> Iterator[None]:
    real_connect = socket.socket.connect

    def connect(self: socket.socket, address: Any) -> Any:
        if self.family in (socket.AF_INET, socket.AF_INET6):
            raise RuntimeError("mocked evaluation must not open network connections")
        return real_connect(self, address)

    def lookup(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("mocked evaluation must not look up host names")

    with mock.patch.object(socket.socket, "connect", connect), mock.patch.object(socket, "getaddrinfo", lookup):
        yield


class EvaluationApp:
    def __init__(self, client: Any, recorder: Recorder, mode: str, settings: Dict[str, Any], knowledge: Any, database: Any) -> None:
        self.client, self.recorder, self.mode, self.settings = client, recorder, mode, settings
        self.knowledge, self.database = knowledge, database

    def supply_knowledge(self, refs: List[str]) -> None:
        """Set the texts for the next turn. No effect when a real RAG service searches for them."""
        if self.knowledge is not None:
            self.knowledge.refs = list(refs)


def _prepare_environment(mode: str) -> None:
    for path in (str(REPO_ROOT), str(REPO_ROOT / "backend")):
        if path not in sys.path:
            sys.path.insert(0, path)
    os.chdir(REPO_ROOT)  # the app looks for .env files relative to the working directory
    for name in _DATABASE_SETTINGS:  # an empty variable also overrides a value in a .env file
        os.environ[name] = ""
    os.environ["ENVIRONMENT"] = "test"
    if mode == MOCKED:
        for name in _OTHER_SECRETS:
            os.environ[name] = ""
        os.environ["LLM_PROVIDER"] = "groq"


@contextlib.contextmanager
def evaluation_app(
    mode: str,
    knowledge: Dict[str, Dict[str, Any]],
    rag_url: Optional[str] = None,
    llm_service: Any = None,
) -> Iterator[EvaluationApp]:
    """Yield the wired app. `llm_service` lets the framework's own tests inject faulty doubles."""
    if mode not in (MOCKED, LIVE):
        raise UnsafeConfiguration(f"unknown mode {mode!r}")
    if rag_url:
        check_rag_url(rag_url)
        if mode == MOCKED:
            raise UnsafeConfiguration("a mocked run always uses reference knowledge")
    if mode == LIVE and llm_service is not None:
        raise UnsafeConfiguration("a live run must use the application's own LLM service")
    _prepare_environment(mode)

    from fastapi.testclient import TestClient

    from backend.app.config import settings
    from backend.app.llm import llm_service as llm_module, prompts, token_optimizer
    from backend.app.main import app
    from backend.app.routers.coaching_reports import get_report_service
    from backend.app.routers.knowledge import get_knowledge_service
    from backend.app.routers.messages import get_message_service
    from backend.app.routers.products import get_product_service
    from backend.app.routers.sessions import get_session_service
    from backend.app.services import rag_client as rag_module
    from backend.app.supabase_client import client as database_module
    from tests.e2e.mocks.fake_supabase import FakeSupabase
    from tests.e2e.mocks.mock_llm_service import DeterministicMockLLMService

    if any(getattr(settings, name.lower()) for name in _DATABASE_SETTINGS):
        raise UnsafeConfiguration("a Supabase setting is still active; start the evaluation in a new process")

    if mode == MOCKED:
        service = llm_service or DeterministicMockLLMService()
    else:
        service = llm_module.LiveLLMService()
        if isinstance(service, DeterministicMockLLMService):
            raise UnsafeConfiguration("a live run found a test double in place of the LLM service")

    task_names = {
        getattr(prompts, constant).messages[0].format().content: task
        for constant, task in (
            ("TURN_ANALYSIS_PROMPT", "intent_sentiment"), ("KNOWLEDGE_QUERY_PROMPT", "knowledge_query"),
            ("KNOWLEDGE_SELECTION_PROMPT", "knowledge_selection"), ("COACHING_SUGGESTION_PROMPT", "coaching_suggestion"),
            ("ESCALATION_RISK_PROMPT", "escalation_risk"), ("REPLY_EVALUATION_PROMPT", "reply_evaluation"),
            ("HISTORY_SUMMARY_PROMPT", "history_summary"),
        )
    }
    recorder = Recorder()
    reference = None if rag_url else ReferenceKnowledge(knowledge, recorder)
    retrieval = reference or rag_module.RAGServiceClient(base_url=rag_url)
    events = _EventLog(recorder)
    app_logger = logging.getLogger("backend.app")
    database = FakeSupabase()
    getters = (get_product_service, get_session_service, get_message_service, get_knowledge_service, get_report_service)

    with contextlib.ExitStack() as stack:
        stack.enter_context(mock.patch.object(database_module, "_create_raw_supabase_client", lambda: database))
        stack.enter_context(mock.patch.object(database_module, "_cached_raw_client", database))
        stack.enter_context(mock.patch.object(llm_module, "_llm_service_singleton", service))
        stack.enter_context(mock.patch.object(rag_module, "_shared_client_singleton", retrieval))
        stack.enter_context(_observe_llm(service, recorder, task_names))
        if rag_url:
            stack.enter_context(_observe_retrieval(retrieval, recorder))
        if mode == MOCKED:
            stack.enter_context(_network_blocked())
            stack.enter_context(mock.patch.object(token_optimizer, "tiktoken", None))
        app_logger.addHandler(events)
        stack.callback(app_logger.removeHandler, events)
        for getter in getters:
            getter.cache_clear()
            stack.callback(getter.cache_clear)
        reported = {name: getattr(settings, name) for name in REPORTED_SETTINGS}
        yield EvaluationApp(stack.enter_context(TestClient(app)), recorder, mode, reported, reference, database)
