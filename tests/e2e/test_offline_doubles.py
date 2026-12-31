"""Checks on the test doubles themselves: if they were too permissive, the E2E results would mean little."""

import re
import socket
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from tests.e2e.helpers import create_test_session, get_turn_outputs, send_test_message, upload_test_document
from tests.e2e.mocks.fake_rag_service import TEST_SECRET, build_fake_rag_app
from tests.e2e.mocks.fake_supabase import SCHEMA, FakePostgrestError


def test_network_is_blocked():
    # Use a reserved external test IP; localhost is allowed for TestClient.
    with pytest.raises(RuntimeError, match="offline e2e tests"):
        socket.create_connection(("203.0.113.1", 9), timeout=1)
    with socket.socket() as sock, pytest.raises(RuntimeError, match="must not open network"):
        sock.connect(("203.0.113.1", 9))


def test_every_agent_prompt_reaches_the_offline_model(client, fake_llm):
    upload_test_document(client, content=b"Buzzing sound in the right ear cup: reset the headphones.")
    session = create_test_session(client)
    send_test_message(client, session["session_id"], "I am sorry about the buzzing sound.")
    assert client.get(f"/api/sessions/{session['session_id']}/coaching-report").status_code == 200
    assert {
        "_simulate_customer", "_analyze_turn", "_rewrite_query", "_select_knowledge",
        "_suggest_reply", "_evaluate_reply", "_assess_risk", "_write_report",
    } <= set(fake_llm.calls)


def test_retrieval_miss_is_reported_as_no_result(client):
    session = create_test_session(client)  # nothing uploaded
    knowledge = get_turn_outputs(client, session["session_id"])[0]["knowledge_recommendation"]
    assert knowledge["no_relevant_result"] is True and knowledge["recommendations"] == []


def test_fake_database_enforces_schema(fake_db):
    session = {"session_id": "SES-1", "interaction_mode": "manual", "product_name": "P", "customer_scenario": "S"}
    fake_db.table("sessions").insert(session).execute()
    bad_inserts = [
        ("sessions", session, "23505"),                                                    # duplicate key
        ("sessions", {**session, "session_id": "SES-2", "interaction_mode": "x"}, "23514"),  # CHECK
        ("sessions", {**session, "session_id": "SES-2", "nope": 1}, "42703"),               # unknown column
        ("sessions", {"session_id": "SES-2", "interaction_mode": "manual"}, "23502"),        # NOT NULL
        ("messages", {"message_id": "M", "session_id": "SES-9", "sender": "customer", "message_text": "t"}, "23503"),
    ]
    for table, record, code in bad_inserts:
        with pytest.raises(FakePostgrestError) as error:
            fake_db.table(table).insert(record).execute()
        assert error.value.code == code


def test_deleting_a_session_cascades(client, fake_db):
    session_id = create_test_session(client)["session_id"]
    assert fake_db.tables["messages"] and fake_db.tables["agent_turn_outputs"]
    assert client.delete(f"/api/sessions/{session_id}").status_code == 200
    assert not any(fake_db.tables[t] for t in ("sessions", "messages", "agent_turn_outputs"))


def test_fake_database_matches_the_migrations():
    """Tables and columns of the double equal those created by supabase/migrations/*.sql."""
    migrations = Path(__file__).resolve().parents[2] / "supabase" / "migrations"
    sql = "\n".join(re.sub(r"--.*", "", p.read_text(encoding="utf-8")) for p in sorted(migrations.glob("*.sql")))
    columns = {}
    for table, body in re.findall(r"CREATE TABLE IF NOT EXISTS public\.(\w+) \((.*?)\n\);", sql, flags=re.S):
        names = re.findall(r"^\s{4}([a-z_]+) [A-Z]", body, flags=re.M)
        columns[table] = set(names)
    for table, body in re.findall(r"ALTER TABLE public\.(\w+)\s+(ADD COLUMN.*?);", sql, flags=re.S):
        columns[table] |= set(re.findall(r"ADD COLUMN IF NOT EXISTS (\w+)", body))
    columns.pop("audit_logs")  # not used by the backend
    assert {table: spec["columns"] for table, spec in SCHEMA.items()} == columns


def test_fake_rag_service_matches_the_real_contract():
    """Responses fit the real service's schemas, and authentication gives the same status codes."""
    from rag_service.api import schemas

    http = TestClient(build_fake_rag_app({}))
    headers = {"X-Session-ID": "SYSTEM", "X-Internal-Secret": TEST_SECRET}

    schemas.HealthResponse.model_validate(http.get("/api/v1/health").json())
    upload = http.post(
        "/api/v1/documents/upload", headers=headers, files={"files": ("a.txt", b"Hold the reset button.", "text/plain")}
    )
    assert upload.status_code == 201
    schemas.UploadResponse.model_validate(upload.json())
    query = schemas.RetrieveRequest(query="reset button", session_id="SES-1").model_dump()
    found = http.post("/api/v1/documents/retrieve", headers=headers, json=query)
    assert len(schemas.RetrieveResponse.model_validate(found.json()).chunks) == 1
    assert http.delete("/api/v1/documents/a.txt", headers=headers).json() == {
        "session_id": "SYSTEM", "deleted": True, "source": "a.txt",
    }

    # Expected codes come from rag_service/api/auth.py.
    for bad_headers, status in (
        ({"X-Internal-Secret": TEST_SECRET}, 401),
        ({**headers, "X-Internal-Secret": "wrong"}, 403),
        ({**headers, "X-Session-ID": "nonsense"}, 422),
    ):
        assert http.post("/api/v1/documents/retrieve", headers=bad_headers, json=query).status_code == status
