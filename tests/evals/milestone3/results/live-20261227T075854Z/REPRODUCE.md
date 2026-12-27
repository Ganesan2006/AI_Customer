# Run live-20261227T075854Z

**LIVE: answers from a real model**

| | |
| --- | --- |
| Started (UTC) | 2026-12-27T07:58:54+00:00 |
| Git commit | `179e4c614f4b6adb960631200a1c73c76022ae73` |
| Uncommitted changes to tracked files or the framework | no |
| Provider | groq |
| Models requested for the answers | openai/gpt-oss-20b |
| Knowledge source | reference texts chosen for each turn; retrieval was NOT evaluated |
| Risk mode | pipeline |
| Database | in-memory; no Supabase connection |

## Result

- Coaching: unsupported claim candidates in 17% (n=6) of turns.
- Coaching: "Grounded" badge without a source in 0% (n=6) of turns.
- Coaching quality (relevance, grounding, tone fit, actionability): pending human review.
- Reply evaluation: overall MAE 0.08 (n=3), Spearman 0.87 (n=3).
- Escalation: exact level accuracy 50% (n=6), macro F1 0.42 (n=6).
- Escalation: high-risk turns, false-positive rate 67% (n=3), false-negative rate 0% (n=3).
- Escalation: alert when the agent's own level goes from high to critical 0% (n=1).
- Reliability: 61 live, 0 mocked, 0 no llm needed, 0 fallback, 0 timed out, 0 failed of 61 agent runs.

## Reproduce

Set `LLM_PROVIDER` and the matching API key first. A live run costs money, and answers can differ between runs even with the same settings.

```bash
git checkout 179e4c614f4b6adb960631200a1c73c76022ae73
python tests/evals/milestone3/run_evaluation.py run --mode live --limit 1 --pace-seconds 75 --confirm-paid-calls
python tests/evals/milestone3/run_evaluation.py report --run-dir <run folder>
```

Response times include the application, the model and, with a local RAG service, retrieval. They leave out Supabase and
the network between browser and server, so the deployed system is slower.

## Settings

| Setting | Value |
| --- | --- |
| `llm_provider` | `groq` |
| `groq_model` | `openai/gpt-oss-20b` |
| `fast_tier_groq_model` | `openai/gpt-oss-20b` |
| `standard_tier_groq_model` | `` |
| `fast_tier_openai_model` | `gpt-4o-mini` |
| `standard_tier_openai_model` | `gpt-4o-mini` |
| `enable_task_model_routing` | `True` |
| `llm_request_timeout` | `30.0` |
| `llm_max_retries` | `3` |
| `agent_execution_timeout` | `35.0` |
| `escalation_risk_threshold` | `70` |
| `token_optimization_enabled` | `True` |
| `token_budget_mode` | `balanced` |
| `rag_top_k` | `4` |
| `rag_min_relevance_score` | `0.05` |
| `rag_chunk_max_tokens` | `120` |

## Datasets (SHA-256, first 16 characters)

| File | Hash |
| --- | --- |
| `coaching_suggestion_dataset.json` | `5d47067974799e27` |
| `reply_evaluation_dataset.json` | `44551a21c55688a1` |
| `escalation_risk_dataset.json` | `fdf55335244b2de7` |
| `kb_references.json` | `0adb599e6a8fe636` |
| `risk_reference_knowledge.json` | `1f6a2bc6a64c24a5` |

## Files

| File | Content |
| --- | --- |
| `predictions.jsonl` | Raw answers, model calls and times, one record per request |
| `metrics.csv` | All metrics. `scope=all` is what a user would see; `model_only` leaves out fallbacks. A blank value was not measured |
| `results_*.csv` | One row per test |
| `escalation_conversations.csv` | Risk progression and alert timing per conversation |
| `confusion_matrix_*.csv`, `*.svg` | Risk levels and high-risk turns |
| `latency_events.csv`, `latency_summary.csv`, `latency.svg` | Response times |
| `reliability.csv` | Live, mocked, fallback, timeout and failure counts per agent |
| `error_analysis.csv` | Every deviation, with an empty column for your comment |
| `risk_progression.svg` | Score per turn against the expected range |
| `human_review/` | Rating guide and one sheet per reviewer |
| `judge_ratings.csv` | Only after the `judge` command. Model opinions, never human ratings |
