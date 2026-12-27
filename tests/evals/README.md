# Customer-support evaluation pipeline

This page covers the Milestone 2 dataset. The Milestone 3 datasets are in [milestone3/](milestone3/README.md).

The dataset includes three simulator scenarios, 36 sentiment/intent examples,
and 34 retrieval questions. The live runner executes the configured three-session
agent cycle: ten customer turns in each session, capturing the customer
simulation, turn analysis, and knowledge recommendation for every turn.

The GitHub Pages URL hosts the frontend, not the API. The frontend configuration
uses the deployed FastAPI backend recorded in `test_dataset.json`; backend
requests go to that API origin.

Validate the local dataset without sending requests:

```bash
python3 tests/evals/run_pipeline.py --validate-only
```

Run the live agent cycle:

```bash
python3 tests/evals/run_pipeline.py
```

The runner allows at most two HTTP requests per minute, with 30.1 seconds
between request starts. A full successful run makes approximately 35 requests
and can take about 17 minutes. Use `--requests-per-minute 1` to slow it down;
values above two are rejected. The JSON report is checkpointed after each
response at `tests/evals/results/agent_cycle_report.json`; it includes raw
request/response bodies, per-turn outputs from all three agent stages, session
cleanup responses, and progression checks.

The live cycle covers one distinct scenario per session and uses its selected
persona and scripted agent style. The 36 sentiment examples and 34 retrieval
questions remain labelled evaluation data; the runner does not submit these as
additional LLM requests. Retrieval evaluation requires a separate controlled
run to compare query rewriting and top-k settings without exceeding the request
limit.

Human review remains pending: two team members must independently score each
simulator conversation and independently label sentiment/intent examples,
then adjudicate disagreements before reporting reviewed accuracy.
