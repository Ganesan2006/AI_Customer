"""Reuse the offline doubles of the E2E suite: no live LLM, database or RAG service is contacted."""

from tests.e2e.conftest import block_network, client, fake_db, fake_llm, fake_rag  # noqa: F401


def pytest_report_header(config):
    return "milestone3 regression mode: MOCKED (LLM, Supabase and RAG are test doubles; network blocked)"
