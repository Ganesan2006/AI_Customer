# Milestone 3 evaluation datasets

| File | Covers | Size |
| --- | --- | --- |
| `coaching_suggestion_dataset.json` | A. Coaching suggestions, with the 1-5 rubric | 4 scenarios, 22 customer turns |
| `reply_evaluation_dataset.json` | B. Evaluation of agent replies | 18 replies: 6 good, 6 average, 6 poor |
| `escalation_risk_dataset.json` | C. Escalation risk per turn | 10 conversations, 46 customer turns |
| `regression_cases.json` | D. Known bugs and the behaviour around them | 40 cases: 25 bugs, 15 controls |
| `kb_references.json` | Knowledge base text the expected answers rely on | 14 entries |
| `risk_reference_knowledge.json` | Which of those entries each risk turn receives in an evaluation; needs human review | 46 turns |

## Status of the labels

An AI assistant drafted the expected labels from the Milestone 3 guide and the knowledge base text, before
running any agent on these inputs. They are **not** human ratings and **not** model output. Parts of datasets A
to C were run against live models on 2026-12-27, and the labels were not changed afterwards. `human_ratings` is empty on purpose: two team members must review the labels and
score the suggestions themselves.

## Check the datasets

```bash
python3 tests/evals/milestone3/validate_datasets.py
```

This checks unique IDs, knowledge references, coverage, score arithmetic, category rules, and that every expected
alert follows the alert rules in guide section 5.5. It cannot judge whether a label is right.

## Run the regression cases (offline)

```bash
python -m pytest tests/evals/milestone3/test_regression_cases.py -o addopts="" -q
```

The real application code runs with a scripted LLM, an in-memory database and a fake RAG service. Result on
2026-12-27 at commit `fe05391`: **25 failed, 15 passed**. Every case with `control: false` failed and every control
passed. A second run on the same day at commit `179e4c6` gave the same result.

**These 25 failures are expected until the bugs are fixed.** They are open application bugs, so they are not skipped or
marked as expected failures. The existing CI workflow does not run this folder: it runs only `backend/tests`,
`rag_service/tests` and `tests/e2e`. Running `pytest tests/` by hand does include these cases and shows the 25 failures.
When a bug is fixed, its cases should pass and can then be added to CI.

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

## Live results, 2026-12-27

Read the [testing report](reports/individual_testing_report/Milestone3_Individual_Testing_Report.md)
([PDF](reports/individual_testing_report/Milestone3_Individual_Testing_Report.pdf)) for the results, defects and limitations.

| Test | Size | Main result |
| --- | --- | --- |
| Coaching, integrated | 3 scenarios, 17 turns | 4 suggestions showed "Grounded in KB" without a source; 2 suggestions were fallback templates |
| Reply evaluation, isolated | 12 replies | All overall scores within 1 point of the expected score |
| Escalation risk, isolated | 7 conversations, 35 turns | 22 exact levels, all within one level, no false alarms |
| Escalation risk, integrated | 1 conversation, 6 turns | 3 exact levels; the alert came two turns early |

Keep these limits in mind:

- Human coaching ratings are pending, and the expected labels still need human review.
- Rate limits made the app switch models, so the results mix `openai/gpt-oss-20b` and `qwen/qwen3.8-27b`.
- Three outputs came from the app's fallback template, not from a model: two suggestions and one reply evaluation.
- Isolated and integrated escalation results measure different things and must not be combined.
- The agents received prepared reference texts, so retrieval was not evaluated.

## Run the evaluation

See [EVALUATION.md](EVALUATION.md) for the saved runs, dependencies and commands. Do not write outputs into the datasets.
