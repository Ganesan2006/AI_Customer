# Tests

| Suite | Command | Type |
| --- | --- | --- |
| Backend | `pytest backend/tests` | Unit and in-process integration, with stubs |
| RAG service | `pytest rag_service/tests` | Unit, no live Pinecone or LLM |
| End to end | `pytest tests/e2e` | **Mocked** integration, see below |
| Milestone 3 regression | `python -m pytest tests/evals/milestone3/test_regression_cases.py -o addopts="" -q` | **Mocked**; fails on open bugs, not in CI |
| Evaluation framework | `python -m pytest tests/evals/milestone3/test_evaluation_framework.py -o addopts="" -q` | **Mocked**; checks the evaluation code itself |
| Milestone 3 evaluation | `python tests/evals/milestone3/run_evaluation.py run` | **Mocked** by default; `--mode live` calls a paid model, see [EVALUATION.md](evals/milestone3/EVALUATION.md) |
| Live pipeline | `python3 tests/evals/run_pipeline.py` | **Live**: sends requests to the deployed service |

Only the last one contacts the deployed service, and only a live evaluation calls a real model. A pass in the others is not evidence that Groq, Supabase, Pinecone,
the deployment or the browser UI works, and says nothing about the quality of model answers.

## What is real in the end-to-end suite

| Real | Replaced in `tests/e2e/mocks/` |
| --- | --- |
| Routers, services, agents, timeouts and fallbacks | |
| Prompts, JSON parsing, grounding checks, token accounting | Chat model: scripted answers |
| Repositories and query chains | Supabase: in-memory tables with the columns, constraints and cascades of the migrations |
| RAG client: headers, secret, JSON handling | RAG service: word-overlap search over uploaded text files |

Each test gets its own database. Real credentials are blanked and network connections are blocked. The database
double does not model row level security, triggers or outages, and it accepts NUL characters that Postgres rejects.

## Repair record, 2026-12-27

Branch `milestone3-testing`, base commit `fe05391`, Python 3.11, no API keys, no network.

| Suite | Before | After |
| --- | --- | --- |
| Backend | 89 passed, 2 failed | 92 passed, including 1 new test |
| RAG service | 25 passed, 2 failed | 27 passed |
| End to end | 0 passed, 99 failed | 99 passed, plus 7 new checks on the doubles |

Causes of the 99 end-to-end failures:

1. 67 tests used `LLM_PROVIDER=mock`, and 32 needed a database. Commit `5b88547` (2026-12-13) had removed the mock
   provider and mock database from the application, but the tests still relied on them.
2. Once those were replaced, 13 tests still checked the `agent_outputs` object, which the same commit replaced with
   `turn_output` and `GET /api/sessions/{id}/turn-outputs`. They now check the current format, and also that no agent
   silently used its fallback.
3. Three tests swallowed an import error and so skipped their own database check. They now check the in-memory database.

The other 4 failures needed an API key only to construct an object; the tests now pass a stub.

### Backend tests that depend on timing

**`test_partial_agent_failures_and_timeout_degrade_gracefully`: limit raised from 50 ms to 250 ms.** One agent hangs for
500 ms, and the others must still finish. A normal Python garbage collection pause takes about 60 ms here, which is
longer than the old limit: with a pause forced inside the risk agent, the unchanged test failed 10 times out of 10 at
commit `fe05391`. No assertion changed. To confirm that it still finds the faults it is meant for, the application was
broken on purpose in a scratch copy:

| Fault in the scratch copy | Limit 50 ms | Limit 250 ms |
| --- | --- | --- |
| A hung agent is never cut off | Test fails | Test fails |
| A timeout is not turned into a fallback | Test fails | Test fails |
| Stage 2 agents run one after the other | Not noticed | Not noticed |

The last gap existed before. `test_stage_two_agents_run_at_the_same_time` now covers it without measuring time.

**`test_benchmark_before_after_optimization_regression`: fails now and then on a busy machine. Not changed.** It requires
the optimized run to be at least as fast as the unoptimized one, measured in real time. Under load it failed in 88 of 216
runs, and in 0 of 12 runs with four suites in parallel. This is the likely reason for one earlier failure whose test name
was not recorded. A failure of only this test on a busy machine is not a sign of a broken application; run it again
alone. With 48 suites in parallel on 24 cores, the timeout test above also failed, in 3 of 144 runs.

### Test objectives that changed

| Test | Original objective | Now |
| --- | --- | --- |
| `test_get_session_by_id_warranty` | The agents return a `warranty_status` text | **Changed.** The API has no such field any more. The test checks that the session's product leads to a catalog entry that states the warranty. It no longer tests agent output. |
| `test_post_session_replay_mode` | A replay session can be created from a JSON transcript | **Kept, with a valid input.** The old transcript had only a customer message, which the guide calls invalid. The test now also checks that both messages are stored in order. |
| Tests of `agent_outputs` | Six sections are present and typed | **Kept** for run status, intent and sentiment, knowledge, and reply suggestion. The per-turn 0-100 evaluation score became the 1-5 reply evaluation and the risk score. FAQs, troubleshooting steps and product details are no longer separate fields, so they are not checked. |
