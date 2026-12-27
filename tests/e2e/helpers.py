"""Reusable schema and contract assertion helpers for E2E tests."""

from typing import Dict, Any, Optional


def assert_valid_product(prod: Dict[str, Any]) -> None:
    """Assert that a product object adheres to the ProductResponse schema."""
    assert isinstance(prod, dict), f"Expected dict, got {type(prod)}"
    assert "product_id" in prod, "Missing product_id"
    assert isinstance(prod["product_id"], str) and prod["product_id"].startswith("PRD-"), (
        f"Invalid product_id format: {prod.get('product_id')}"
    )
    assert "product_name" in prod and isinstance(prod["product_name"], str), "Invalid product_name"
    assert len(prod["product_name"]) > 0, "Empty product_name"
    assert "product_description" in prod and isinstance(prod["product_description"], str), "Invalid product_description"
    assert "product_category" in prod and isinstance(prod["product_category"], str), "Invalid product_category"


def assert_valid_session(session: Dict[str, Any], expected_mode: Optional[str] = None) -> None:
    """Assert that a session object adheres to the SessionResponse schema."""
    assert isinstance(session, dict), f"Expected dict, got {type(session)}"
    assert "session_id" in session, "Missing session_id"
    assert isinstance(session["session_id"], str) and session["session_id"].startswith("SES-"), (
        f"Invalid session_id format: {session.get('session_id')}"
    )
    assert "interaction_mode" in session, "Missing interaction_mode"
    if expected_mode:
        assert session["interaction_mode"] == expected_mode, (
            f"Expected mode {expected_mode}, got {session['interaction_mode']}"
        )
    assert "product_name" in session and isinstance(session["product_name"], str), "Invalid product_name"
    assert len(session["product_name"]) > 0, "Empty product_name"
    assert "customer_scenario" in session and isinstance(session["customer_scenario"], str), "Invalid customer_scenario"
    assert len(session["customer_scenario"]) > 0, "Empty customer_scenario"
    assert "status" in session and session["status"] in ("active", "completed", "archived"), (
        f"Invalid status: {session.get('status')}"
    )
    assert "created_at" in session and isinstance(session["created_at"], str), "Missing created_at timestamp"


def assert_valid_message(
    msg: Dict[str, Any],
    expected_session_id: Optional[str] = None,
    expected_sender: Optional[str] = None,
) -> None:
    """Assert that a message object adheres to the MessageResponse schema."""
    assert isinstance(msg, dict), f"Expected dict, got {type(msg)}"
    assert "message_id" in msg, "Missing message_id"
    assert isinstance(msg["message_id"], str) and msg["message_id"].startswith("MSG-"), (
        f"Invalid message_id format: {msg.get('message_id')}"
    )
    assert "session_id" in msg, "Missing session_id"
    if expected_session_id:
        assert msg["session_id"] == expected_session_id, (
            f"Expected session_id {expected_session_id}, got {msg.get('session_id')}"
        )
    assert "sender" in msg, "Missing sender"
    if expected_sender:
        assert msg["sender"] == expected_sender, (
            f"Expected sender {expected_sender}, got {msg.get('sender')}"
        )
    else:
        assert msg["sender"] in ("employee", "customer", "system"), (
            f"Invalid sender: {msg.get('sender')}"
        )
    assert "message_text" in msg and isinstance(msg["message_text"], str), "Invalid message_text"
    assert len(msg["message_text"]) > 0, "Empty message_text"
    assert "timestamp" in msg and isinstance(msg["timestamp"], str), "Missing timestamp"


INTENTS = {
    "billing_issue", "refund_request", "refund_status", "delivery_delay", "technical_problem",
    "account_access", "cancellation", "complaint", "general_inquiry", "other",
}
EMOTIONS = {"calm", "confused", "worried", "frustrated", "angry", "satisfied"}
TRENDS = {"improving", "stable", "declining"}
AGENTS = {"intent_sentiment", "knowledge_recommendation", "coaching_suggestion", "escalation_risk"}
RISK_BANDS = {"low": (0, 39), "medium": (40, 69), "high": (70, 89), "critical": (90, 100)}


def _assert_text(section: Dict[str, Any], *fields: str) -> None:
    for field in fields:
        assert isinstance(section.get(field), str) and section[field].strip(), f"'{field}' must be non-empty text"


def assert_valid_reply_evaluation(
    evaluation: Dict[str, Any],
    expected_reply: Optional[str] = None,
    expected_message_id: Optional[str] = None,
) -> None:
    """Assert that an employee reply was scored on all four dimensions with usable coaching."""
    assert isinstance(evaluation, dict), f"Expected dict for reply_evaluation, got {type(evaluation)}"
    assert evaluation["mode"] == "evaluation"
    _assert_text(evaluation, "actual_reply", "coaching_tip")
    if expected_reply is not None:
        assert evaluation["actual_reply"] == expected_reply
    if expected_message_id is not None:
        assert evaluation["evaluated_message_id"] == expected_message_id
    scores = evaluation["evaluation_scores"]
    dimensions = [scores[d] for d in ("tone", "empathy", "clarity", "accuracy")]
    assert all(isinstance(v, int) and 1 <= v <= 5 for v in dimensions), f"Scores out of range: {scores}"
    assert scores["overall"] == round(sum(dimensions) / 4, 2), f"Overall is not the mean: {scores}"
    assert isinstance(evaluation["issues"], list)
    assert isinstance(evaluation["suggested_replies"], list) and evaluation["suggested_replies"]
    assert evaluation["evaluation_status"]["status"] == "completed", evaluation["evaluation_status"]


def assert_valid_turn_output(
    turn: Dict[str, Any],
    expected_message_id: Optional[str] = None,
    expected_turn_number: Optional[int] = None,
) -> None:
    """Assert that every agent finished for a customer turn and returned a complete section.

    Replaces the check on the old `agent_outputs` object, which the API dropped on 2026-12-13.
    """
    assert isinstance(turn, dict), f"Expected dict for turn_output, got {type(turn)}"
    assert turn["message_id"].startswith("MSG-")
    if expected_message_id is not None:
        assert turn["message_id"] == expected_message_id
    assert isinstance(turn["turn_number"], int) and turn["turn_number"] >= 1
    if expected_turn_number is not None:
        assert turn["turn_number"] == expected_turn_number

    # 1. Agent run status (was: supervisor). A silent fallback must not pass as success.
    statuses = {name: status["status"] for name, status in turn["agent_statuses"].items()}
    assert statuses == {name: "completed" for name in AGENTS}, f"Agents did not all complete: {turn['agent_statuses']}"

    # 2. Intent and sentiment (was: query_analysis)
    analysis = turn["turn_analysis"]
    assert analysis["intent"] in INTENTS, analysis["intent"]
    assert analysis["emotion"] in EMOTIONS, analysis["emotion"]
    assert analysis["satisfaction_trend"] in TRENDS, analysis["satisfaction_trend"]
    assert isinstance(analysis["frustration_level"], int) and 0 <= analysis["frustration_level"] <= 10
    assert 0 <= analysis["confidence"] <= 1
    _assert_text(analysis, "reasoning")

    # 3. Knowledge recommendation (was: knowledge_retrieval)
    knowledge = turn["knowledge_recommendation"]
    _assert_text(knowledge, "query_used")
    assert isinstance(knowledge["summary"], str)
    assert isinstance(knowledge["recommendations"], list)
    assert knowledge["no_relevant_result"] is (not knowledge["recommendations"])
    for item in knowledge["recommendations"]:
        _assert_text(item, "chunk_id", "title", "source", "snippet", "type", "reason")
        assert isinstance(item["relevance_score"], (int, float)) and 0 <= item["relevance_score"] <= 1

    # 4. Coaching suggestion (was: response_generation)
    coaching = turn["coaching_suggestion"]
    _assert_text(coaching, "suggested_reply", "alternative_reply", "coaching_tip")
    assert coaching["improvement_recommendations"], "Missing coaching recommendations"
    known_chunks = {item["chunk_id"] for item in knowledge["recommendations"]}
    assert set(coaching["grounded_chunk_ids"]) <= known_chunks, "Suggestion cites a chunk that was not retrieved"

    # 5. Escalation risk (was: evaluation_and_coaching score, 0-100)
    risk = turn["escalation_risk"]
    low, high = RISK_BANDS[risk["risk_level"]]
    assert isinstance(risk["risk_score"], int) and low <= risk["risk_score"] <= high, risk
    assert isinstance(risk["alert"], bool)
    _assert_text(risk, "reasoning")
    assert risk["recommended_strategies"], "Missing escalation strategies"


def get_turn_outputs(client, session_id: str) -> list:
    """Return the saved agent outputs of a session, one per customer message, in turn order."""
    response = client.get(f"/api/sessions/{session_id}/turn-outputs")
    assert response.status_code == 200, response.text
    return response.json()["outputs"]


def assert_valid_coaching_report(report: Dict[str, Any], expected_session_id: Optional[str] = None) -> None:
    """Assert that a coaching report adheres to CoachingReportResponse schema."""
    assert isinstance(report, dict), f"Expected dict, got {type(report)}"
    assert "report_id" in report, "Missing report_id"
    assert isinstance(report["report_id"], str) and report["report_id"].startswith("REP-"), (
        f"Invalid report_id format: {report.get('report_id')}"
    )
    assert "session_id" in report, "Missing session_id"
    if expected_session_id:
        assert report["session_id"] == expected_session_id, (
            f"Expected session_id {expected_session_id}, got {report.get('session_id')}"
        )
    assert "conversation_summary" in report and isinstance(report["conversation_summary"], str)
    assert "customer_sentiment" in report and isinstance(report["customer_sentiment"], str)
    assert "evaluation_score" in report and isinstance(report["evaluation_score"], int)
    assert 0 <= report["evaluation_score"] <= 100, f"Score out of bounds: {report['evaluation_score']}"
    assert "employee_evaluation" in report and isinstance(report["employee_evaluation"], str)

    # 4 array fields
    assert "strengths" in report and isinstance(report["strengths"], list), "strengths must be a list"
    assert "areas_for_improvement" in report and isinstance(report["areas_for_improvement"], list), (
        "areas_for_improvement must be a list"
    )
    assert "recommendations" in report and isinstance(report["recommendations"], list), (
        "recommendations must be a list"
    )
    assert "recommended_replies" in report and isinstance(report["recommended_replies"], list), (
        "recommended_replies must be a list"
    )


def assert_valid_knowledge_document(doc: Dict[str, Any]) -> None:
    """Assert that a knowledge document adheres to KnowledgeDocumentResponse schema."""
    assert isinstance(doc, dict), f"Expected dict, got {type(doc)}"
    assert "document_id" in doc, "Missing document_id"
    assert isinstance(doc["document_id"], str) and doc["document_id"].startswith("DOC-"), (
        f"Invalid document_id format: {doc.get('document_id')}"
    )
    assert "filename" in doc and isinstance(doc["filename"], str)
    assert "file_type" in doc and isinstance(doc["file_type"], str)
    assert doc["file_type"].upper() in ("PDF", "TXT", "JSON"), f"Unexpected file_type: {doc['file_type']}"
    assert "upload_time" in doc and isinstance(doc["upload_time"], str)
    assert "processing_status" in doc and doc["processing_status"] in (
        "pending",
        "processing",
        "indexed",
        "failed",
    ), f"Invalid processing_status: {doc.get('processing_status')}"


def create_test_session(
    client,
    interaction_mode: str = "simulator",
    product_name: str = "AeroSound Pro ANC Headphones",
    product_context: str = "Purchased 3 months ago",
    customer_scenario: str = "Audio defect with buzzing sound in right ear cup.",
    persona: str = "Patient",
    **kwargs: Any,
) -> Dict[str, Any]:
    """Helper to create a session and return the JSON response."""
    payload = {
        "interaction_mode": interaction_mode,
        "product_name": product_name,
        "product_context": product_context,
        "customer_scenario": customer_scenario,
        "persona": persona,
        **kwargs,
    }
    response = client.post("/api/sessions", json=payload)
    assert response.status_code in (200, 201), f"Session creation failed: {response.text}"
    return response.json()


def send_test_message(
    client,
    session_id: str,
    message_text: str,
    sender: str = "employee",
) -> Dict[str, Any]:
    """Helper to send a message to a session and return the JSON response."""
    payload = {"sender": sender, "message_text": message_text}
    response = client.post(f"/api/sessions/{session_id}/messages", json=payload)
    assert response.status_code in (200, 201), f"Sending message failed: {response.text}"
    return response.json()


def upload_test_document(
    client,
    filename: str = "troubleshooting.txt",
    content: bytes = b"Sample troubleshooting document content.",
    content_type: str = "text/plain",
) -> Dict[str, Any]:
    """Helper to upload a knowledge document and return the JSON response."""
    files = {"file": (filename, content, content_type)}
    response = client.post("/api/knowledge/upload", files=files)
    assert response.status_code in (200, 201), f"Knowledge upload failed: {response.text}"
    return response.json()
