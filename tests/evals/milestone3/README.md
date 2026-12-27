# Milestone 3 evaluation datasets

| File | Covers | Size |
| --- | --- | --- |
| `coaching_suggestion_dataset.json` | A. Coaching suggestions, with the 1-5 rubric | 4 scenarios, 22 customer turns |
| `reply_evaluation_dataset.json` | B. Evaluation of agent replies | 18 replies: 6 good, 6 average, 6 poor |
| `escalation_risk_dataset.json` | C. Escalation risk per turn | 10 conversations, 46 customer turns |
| `regression_cases.json` | D. Known bugs and the behaviour around them | 40 cases: 25 bugs, 15 controls |
| `kb_references.json` | Knowledge base text the expected answers rely on | 14 entries |

## Status of the labels

An AI assistant drafted the expected labels from the Milestone 3 guide and the knowledge base text, before
running any agent on these inputs. They are **not** human ratings and **not** model output. No dataset has been
run against a live LLM yet. `human_ratings` is empty on purpose: two team members must review the labels and
score the suggestions themselves.

## Check the datasets

```bash
python3 tests/evals/milestone3/validate_datasets.py
```

This checks unique IDs, knowledge references, coverage, score arithmetic, category rules, and that every expected
alert follows the alert rules in guide section 5.5. It cannot judge whether a label is right.

## Run the regression cases (offline)

```bash
python -m pytest tests/evals/milestone3 -o addopts="" -q
```

The real application code runs with a scripted LLM, an in-memory database and a fake RAG service. Result on
2026-12-27 at commit `fe05391`: **25 failed, 15 passed**. Every case with `control: false` failed and every control
passed. The failures are open application bugs, so they are not skipped or marked as expected. CI does not
run this folder.

| Cases | Bug | Cause |
| --- | --- | --- |
| REG-ALERT-01, 02 | No alert when risk rises from high to critical | `backend/app/llm/agents.py`, `_compute_alert_state` only tracks "already alerted", not the level |
| REG-REPLY-01, 02 | In simulator mode a poor reply affects risk one turn late | `backend/app/services/message_service.py`, `send_message` saves the evaluation after the risk assessment |
| REG-FLAG-01 to 03 | "Grounded in KB" is shown without a source | `backend/app/llm/llm_service.py`, `suggest_coaching_response` always sets `is_grounded=True` |
| REG-CLAIM-01 to 04 | Unsupported claims stay in the suggestion | `backend/app/llm/llm_service.py`, `find_ungrounded_claims` compares substrings and only knows digits |
| REG-REPLAY-01 to 05 | Invalid transcripts are accepted | `backend/app/services/session_service.py`, `_parse_replay_transcript` does not validate |
| REG-STRAY-01, 02 | A rejected transcript leaves an active session | `backend/app/services/session_service.py`, `create_session` saves before checking the length |
| REG-WORD-01 to 07 | Escalation words missed or wrongly matched | `backend/app/llm/agents.py`, `_ESCALATION_PHRASES` is a fixed word list |

Two expectations were confirmed as project decisions on 2026-12-27:

- An empty replay transcript is rejected with a meaningful validation error (REG-REPLAY-05). Today the scenario
  text is used instead.
- A suggestion without supporting knowledge evidence does not show the "Grounded in KB" badge (REG-FLAG-01 to 03).

## Before a live run

1. Load `Customer_Support_Knowledge_Base_50_QA.pdf` (in `rag_service/sample_docs/`) and the GlideKey K75 guide into
   the knowledge base. The deployed knowledge base held the GlideKey guide on the last recorded run; the PDF was not
   checked.
2. Store outputs under `results/` in this folder, with date, commit and model name. Do not write them into the datasets.
3. Score suggestions with the rubric independently, then compare. Discuss scores that differ by 2 or more.
