# Backend REST API Contract

**Default Base URL:** `http://localhost:8000`  
**Content-Type:** `application/json` (except file upload which uses `multipart/form-data`).  
**CORS:** Backend must enable CORS for the frontend origin (`http://localhost:5500`).

---

## 1. Sessions

### `POST /api/sessions`
Creates a new support session in SQL.

**Request Body:**
```json
{
  "interaction_mode": "simulator",
  "product_name": "AeroSound Pro ANC Headphones",
  "product_context": "Purchased 2 months ago, under 1-year warranty.",
  "customer_scenario": "Left earcup cracked on arrival and ANC buzzes.",
  "persona": "Angry",
  "emotional_progression": "escalating_to_calm",
  "replay_transcript": null
}
```

**Response (`201 Created`):**
```json
{
  "session_id": "SES-2026-0042",
  "interaction_mode": "simulator",
  "product_name": "AeroSound Pro ANC Headphones",
  "product_context": "Purchased 2 months ago, under 1-year warranty.",
  "customer_scenario": "Left earcup cracked on arrival and ANC buzzes.",
  "persona": "Angry",
  "status": "active",
  "created_at": "2026-11-21T14:30:00Z"
}
```

### `GET /api/sessions`
Returns all sessions ordered by `created_at DESC`.

### `GET /api/sessions/{id}`
Returns session metadata and the saved conversation-memory summary. Per-turn agent output is available from `GET /api/sessions/{id}/turn-outputs`.

### `POST /api/sessions/{id}/end`
Ends an active session by setting `status` to `completed`. Repeating the request for a completed session returns its current record. New messages and image-agent requests are rejected after ending.

---

## 2. Messages & Hybrid AI Agent Pipeline

### `POST /api/sessions/{id}/messages`
Saves the employee/customer message. When `sender` is `"employee"`, Coaching Evaluation Mode evaluates the actual reply on Tone, Empathy, Clarity, and Accuracy (1–5 scale) against the latest customer turn's Intent & Sentiment and Knowledge Recommendation outputs. In simulator mode, an employee message also triggers a live customer turn. For each customer message, Stage 1 (Intent & Sentiment + Knowledge Recommendation) runs in parallel, followed by Stage 2 (Coaching & Response Suggestion + Escalation Risk Monitor) in parallel, and all results are stored per turn.

### `POST /api/sessions/{id}/messages/stream`
Server-Sent Events (SSE) version of message submission that streams each agent event (`reply_evaluation`, `saved_message`, `customer_message`, `turn_analysis`, `knowledge_recommendation`, `coaching_suggestion`, `escalation_risk`, `complete`) to the Live Support Console as soon as it becomes available.

### `POST /api/coaching/run`
Runs the Coaching & Response Suggestion Agent directly in either `"suggestion"` or `"evaluation"` mode using supplied `turn_analysis` and `knowledge_recommendation` outputs, returning structured JSON with `suggested_replies`, `evaluation_scores` (1–5), `issues`, and `improvement_recommendations`.

### `POST /api/sessions/{id}/coaching/suggest` & `POST /api/sessions/{id}/coaching/evaluate`
Session-scoped endpoints for Suggestion Mode and Evaluation Mode using the session's latest Stage 1 outputs.

### `POST /api/escalation-risk/assess` & `POST /api/sessions/{id}/escalation-risk`
Hybrid rule-based + LLM Escalation Risk Monitor Agent endpoints returning structured JSON (`risk_score` 0–100, `rule_score`, `llm_score`, `risk_level` Low 0–39 / Medium 40–69 / High 70–89 / Critical 90–100, `reasoning`, `contributing_signals`, `recommended_strategies`, `alert`, `alert_suppressed`, `alert_state`).

**Request Body:**
```json
{
  "sender": "employee",
  "message_text": "I sincerely apologize for the damaged headphones. Let me verify your warranty and arrange an immediate replacement."
}
```

**Response (`201 Created`):**
```json
{
  "saved_message": {
    "message_id": "MSG-101",
    "session_id": "SES-2026-0042",
    "sender": "employee",
    "message_text": "I sincerely apologize...",
    "timestamp": "2026-11-21T14:35:00Z"
  },
  "simulated_customer_reply": {
    "message_id": "MSG-102",
    "session_id": "SES-2026-0042",
    "sender": "customer",
    "message_text": "Thank you, how long will the replacement take?",
    "timestamp": "2026-11-21T14:35:04Z"
  },
  "turn_output": {
    "message_id": "MSG-102",
    "turn_number": 1,
    "customer_simulation": {
      "customer_message": "Thank you. How long will the replacement take?",
      "turn_number": 1,
      "current_emotion": "calm",
      "conversation_state": "continuing"
    },
    "turn_analysis": {
      "intent": "delivery_delay",
      "emotion": "worried",
      "frustration_level": 3,
      "satisfaction_trend": "improving",
      "confidence": 0.8,
      "reasoning": "The customer reports a long wait and says this is a repeated request."
    },
    "knowledge_recommendation": {
      "query_used": "headphone replacement dispatch and delivery timeframe",
      "recommendations": [
        {
          "chunk_id": "KB-1",
          "title": "Replacement Shipping Policy",
          "source": "warranty_guidelines_v3.pdf",
          "section": "Replacement delivery",
          "snippet": "Replacement delivery timeframe from the retrieved policy chunk.",
          "relevance_score": 0.84,
          "type": "policy",
          "reason": "This chunk states the dispatch and delivery timeframe for replacements."
        }
      ],
      "no_relevant_result": false,
      "summary": "The policy provides the replacement delivery timeframe [warranty_guidelines_v3.pdf#KB-1]."
    }
  }
}
```

### `GET /api/sessions/{id}/messages`
Returns chronological list of messages for `session_id`.

### `GET /api/sessions/{id}/turn-outputs`
Returns the customer simulation, sentiment analysis, and knowledge recommendation saved for each customer message. Agent results are persisted atomically per message in `agent_turn_outputs`.

---

## 3. Knowledge Base (RAG Pipeline)

### `POST /api/knowledge/upload`
- **Content-Type:** `multipart/form-data`
- **Form Field:** `file` (`.pdf`, `.txt`, or `.json`)
- **Response (`201 Created`):** `KnowledgeDocument` object (`document_id`, `filename`, `file_type`, `upload_time`, `processing_status`).

### `GET /api/knowledge/documents`
Returns array of `KnowledgeDocument` records.

### `DELETE /api/knowledge/documents/{id}`
Deletes document metadata from SQL and removes associated vector chunks. Returns `200 OK` `{ "deleted": true, "document_id": "..." }`.

---

## 4. Coaching Reports

### `GET /api/sessions/{id}/coaching-report`
Returns final evaluation generated by the Evaluation & Coaching Agent.

**Response (`200 OK`):**
```json
{
  "report_id": "REP-0042",
  "session_id": "SES-2026-0042",
  "conversation_summary": "Customer reported cracked earcup and ANC buzzing. Agent verified warranty and initiated RMA.",
  "customer_sentiment": "Initially Angry -> Resolved / Satisfied",
  "evaluation_score": 89,
  "employee_evaluation": "Empathetic, accurate policy application, clear resolution path.",
  "strengths": ["Immediate empathy", "Accurate DOA policy citation"],
  "areas_for_improvement": ["Mention prepaid shipping label earlier"],
  "recommendations": [
    "Always state exact SLA timeframes in the first resolution reply."
  ],
  "recommended_replies": [
    "I'm very sorry your AeroSound Pro arrived damaged. Because this is covered under our DOA policy, I've generated a prepaid return label and can ship a replacement within 24 hours."
  ]
}
```
