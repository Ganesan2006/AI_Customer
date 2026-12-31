"""Fixtures for the offline E2E suite.

These are MOCKED integration tests. The FastAPI app, routers, services, agents, prompts, parsers and
repositories are real; the chat model, Supabase and the RAG microservice are replaced by the doubles
in `tests/e2e/mocks/`. A pass here is not evidence that any live service works.
"""

import os
import socket
import sys
from pathlib import Path

# Blank real credentials before the app reads its settings, even if a local .env file exists.
os.environ["ENVIRONMENT"] = "test"
for _name in (
    "SUPABASE_URL", "SUPABASE_KEY", "SUPABASE_SERVICE_ROLE_KEY",
    "GROQ_API_KEY", "GROQ_API_KEY2", "OPENAI_API_KEY", "ANTHROPIC_API_KEY", "GEMINI_API_KEY",
    "PINECONE_API_KEY",
):
    os.environ[_name] = ""
os.environ["LLM_PROVIDER"] = "groq"  # a supported name; the chat model itself is replaced below

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
for _path in (str(REPO_ROOT), str(REPO_ROOT / "backend")):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import pytest
from fastapi.testclient import TestClient

from backend.app.llm import llm_service, token_optimizer
from backend.app.main import app
from backend.app.routers.coaching_reports import get_report_service
from backend.app.routers.knowledge import get_knowledge_service
from backend.app.routers.messages import get_message_service
from backend.app.routers.products import get_product_service
from backend.app.routers.sessions import get_session_service
from backend.app.services import rag_client
from backend.app.supabase_client import client as supabase_client
from tests.e2e.mocks.fake_rag_service import OfflineRAGClient
from tests.e2e.mocks.fake_supabase import FakeSupabase
from tests.e2e.mocks.mock_llm_service import DeterministicMockLLMService

_CACHED_SERVICES = (
    get_product_service, get_session_service, get_message_service, get_knowledge_service, get_report_service,
)


def pytest_report_header(config):
    return "e2e mode: MOCKED integration (LLM, Supabase and RAG are test doubles; network blocked)"


@pytest.fixture(autouse=True)
def block_network(monkeypatch):
    """Fail any attempt to open an internet connection or look up a host name."""
    real_connect = socket.socket.connect

    def guarded_connect(self, address):
        if self.family in (socket.AF_INET, socket.AF_INET6):
            host = address[0] if isinstance(address, tuple) else address
            if host not in ("127.0.0.1", "::1", "localhost"):
                raise RuntimeError(f"offline e2e tests must not open network connections: {address}")
        return real_connect(self, address)

    def guarded_lookup(host, *args, **kwargs):
        raise RuntimeError(f"offline e2e tests must not look up host names: {host}")

    monkeypatch.setattr(socket.socket, "connect", guarded_connect)
    monkeypatch.setattr(socket, "getaddrinfo", guarded_lookup)
    # tiktoken downloads its vocabulary on first use; use the app's own offline token estimate instead.
    monkeypatch.setattr(token_optimizer, "tiktoken", None)


@pytest.fixture(autouse=True)
def fake_db(monkeypatch):
    """A fresh, isolated in-memory database for every test."""
    db = FakeSupabase()
    monkeypatch.setattr(supabase_client, "_create_raw_supabase_client", lambda: db)
    monkeypatch.setattr(supabase_client, "_cached_raw_client", db)
    return db


@pytest.fixture(autouse=True)
def fake_llm(monkeypatch):
    service = DeterministicMockLLMService()
    monkeypatch.setattr(llm_service, "_llm_service_singleton", service)
    return service


@pytest.fixture(autouse=True)
def fake_rag(monkeypatch):
    service = OfflineRAGClient()
    monkeypatch.setattr(rag_client, "_shared_client_singleton", service)
    return service


@pytest.fixture
def client(fake_db, fake_llm, fake_rag):
    """TestClient wired to the doubles, with no service instances kept from another test."""
    for getter in _CACHED_SERVICES:
        getter.cache_clear()
    with TestClient(app) as test_client:
        yield test_client
    for getter in _CACHED_SERVICES:
        getter.cache_clear()


@pytest.fixture
def sample_session_payload():
    return {
        "interaction_mode": "simulator",
        "product_name": "AeroSound Pro ANC Headphones",
        "product_context": "Purchased 3 months ago, firmware v2.1 installed",
        "customer_scenario": "The right ear cup has an annoying buzzing noise whenever ANC is enabled.",
        "persona": "Patient",
        "emotional_progression": "escalating_to_calm",
        "replay_transcript": None,
    }


@pytest.fixture
def sample_manual_session_payload():
    return {
        "interaction_mode": "manual",
        "product_name": "PulseWatch S4 Smartwatch",
        "product_context": "Purchased last week",
        "customer_scenario": "Screen went blank while running.",
        "persona": "Standard",
        "emotional_progression": None,
        "replay_transcript": None,
    }


@pytest.fixture
def sample_txt_file():
    content = (
        b"Troubleshooting Guide:\n"
        b"1. Reset headphones by holding power button for 10s.\n"
        b"2. Ensure ANC mode is calibrated in the app."
    )
    return ("audio_troubleshooting.txt", content, "text/plain")


@pytest.fixture
def sample_pdf_file():
    # Minimal valid PDF header/trailer bytes
    content = (
        b"%PDF-1.4\n"
        b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n"
        b"2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n"
        b"3 0 obj\n<< /Type /Page /Parent 2 0 R >>\nendobj\n"
        b"xref\n0 4\n0000000000 65535 f \n"
        b"trailer\n<< /Root 1 0 R /Size 4 >>\nstartxref\n140\n%%EOF"
    )
    return ("pulsewatch_manual.pdf", content, "application/pdf")


@pytest.fixture
def sample_json_file():
    content = b'{"troubleshooting": [{"issue": "buzzing", "solution": "factory reset"}]}'
    return ("knowledge_base.json", content, "application/json")
