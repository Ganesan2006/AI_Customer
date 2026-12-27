# Running the Milestone 3 evaluation

The runner sends the datasets through the real application in one process and scores the answers. No live run has
been done yet.

```bash
python tests/evals/milestone3/run_evaluation.py check                # credentials set or not, planned calls
python tests/evals/milestone3/run_evaluation.py run                  # mocked, free, a few seconds
python tests/evals/milestone3/run_evaluation.py run --mode live      # prints the plan and stops
```

Results go to `results/<run id>/`. Each run folder has a `REPRODUCE.md` that lists its files, commit and settings.

## What runs

| Part | Mocked | Live |
| --- | --- | --- |
| Routers, services, prompts, parsing, fallbacks | Real | Real |
| Model | Scripted answers | The app's own service and provider, **paid** |
| Database | In memory | In memory |
| Knowledge | Reference texts chosen for each turn | The same, or a RAG service on this machine |

Supabase settings are blanked before the app starts, so neither mode can reach the deployed database. A mocked run also
blocks the network. Mocked numbers show that the framework works; they say nothing about the agents.

**Reference texts are not retrieval.** Each turn receives exactly the entries that its dataset lists (`kb_refs`, or
`risk_reference_knowledge.json` for the risk track), and nothing when no entry covers the topic. Such a run shows how the
agents use the right knowledge. It says nothing about finding that knowledge, so the retrieval metric stays blank.

Expected answers, labels, item IDs and rubric notes are never sent to the model; a test searches every prompt for them.
The reply track does send the dataset's intent, emotion and frustration level, because that agent needs them as input.

| Track | Input | Path through the app |
| --- | --- | --- |
| `coaching` | 4 scenarios, 22 turns | Manual session, full pipeline |
| `reply` | 18 replies | `POST /api/coaching/run`, with the dataset's context and knowledge |
| `risk` | 10 conversations, 46 turns | Manual session, full pipeline. `--risk-mode isolated` runs the risk agent alone with reference intent and emotion |

## Live run

1. Commit the work first, so the run records a commit that reproduces it.
2. Set the provider and key in the shell or in `backend/.env`. Never commit them.

   ```bash
   export LLM_PROVIDER=groq        # or openai
   export GROQ_API_KEY=...         # or OPENAI_API_KEY
   ```

3. Check the key and the models. This is a free request that generates no text:

   ```bash
   python tests/evals/milestone3/run_evaluation.py check --online --limit 1
   ```

4. Run the pilot, then everything:

   ```bash
   python tests/evals/milestone3/run_evaluation.py run --mode live --limit 1 --pace-seconds 75 --confirm-paid-calls
   python tests/evals/milestone3/run_evaluation.py run --mode live --pace-seconds 75 --confirm-paid-calls
   ```

| `--limit 1` selects | Requests | Model calls |
| --- | --- | --- |
| Coaching scenario `COACH-S01`: 6 customer turns, 5 scripted agent replies | 11 | 35, plus about 2 summaries |
| Reply situation `double-charge`: `REPLY-001` good, `REPLY-002` average, `REPLY-003` poor | 3 | 3 |
| Risk conversation `RISK-ESC-01`: 6 customer turns, 5 scripted agent replies, low to critical | 11 | 35, plus about 2 summaries |
| **Total** | **25** | **about 77**, more if calls are retried |

All three tracks are covered, but one scenario per track is too little for conclusions about quality. The pilot has no
calm, steady or false-alarm conversation.

A full run plans 412 calls plus summaries and retries. Groq publishes two different sets of limits for these models: 10
requests per minute, 100 per day and 8,000 tokens per minute on its rate-limit page, and much higher ones on its model
page (read on 2026-12-27). Your account's page, https://console.groq.com/settings/limits, decides. At 100 requests per day
a full run does not fit into one day. `--pace-seconds` waits after each request; 75 suits the lower limits, because one
customer turn sends 5 or 6 calls at once. If a run stops, repeat the command with `--resume <run folder>`: finished
conversations are kept. The run stops by itself when no model call in a conversation succeeds.

If both provider keys are set, the app switches to the second provider when the first fails. Set only one key to
evaluate one provider. The manifest lists every model used.

### Optional: real retrieval

Use a separate Pinecone index. The RAG service creates the index if it does not exist, and does not separate documents
inside an index. The runner refuses remote services and the shared index name `rag-hybrid-search`.

```bash
export PINECONE_API_KEY=... GEMINI_API_KEY=... RAG_INTERNAL_SECRET=... PINECONE_INDEX_NAME=m3-eval
python -m rag_service.main index rag_service/sample_docs/Customer_Support_Knowledge_Base_50_QA.pdf
python -m rag_service.main index <path to the GlideKey K75 .docx>     # not in this repository
uvicorn rag_service.api.app:app --port 8001
python tests/evals/milestone3/run_evaluation.py run --mode live --confirm-paid-calls --rag-url http://localhost:8001
```

## Human ratings

Two reviewers each fill in one sheet in `human_review/`, following `RATING_GUIDE.md`, without talking to each other.
Then rebuild the report:

```bash
python tests/evals/milestone3/run_evaluation.py report --run-dir <run folder>
```

This adds mean scores, weighted kappa and a list of disagreements. Until then the report says "pending". Half-filled
rows, scores outside 1-5 and two sheets by one person are rejected. Existing sheets are never overwritten.

`judge` adds optional model ratings in `judge_ratings.csv`, with their own metric names. They never count as human
ratings. Use a different model from the one that wrote the suggestions:

```bash
python tests/evals/milestone3/run_evaluation.py judge --run-dir <run folder> --provider groq --model <model> --confirm-paid-calls
```

## Reading the results

- **`scope`** in `metrics.csv`: `all` is what a user would see; `model_only` leaves out fallbacks. Compare both.
- **Kinds of failure** are counted separately in `reliability.csv`: `fallback` (the app answered without the model),
  `timed_out` (a fallback caused by the time limit), `failed` (no answer at all) and `llm_calls_failed` (single calls, often
  repaired by a retry). `metrics.csv` has rate limits, answers per model and answers that arrived after a timeout.
- **Fallbacks**: the app reports some as `completed`, for example a risk score without a model answer. The runner watches
  the model calls and counts these as `hidden_fallback`.
- **Unsupported claims** come from fixed rules for times, amounts, percentages and common promises. They are candidates
  for a person to check. The rules miss other claims and do not see the difference between days and business days.
- **Intervals** resample whole conversations or situations, because turns in one conversation depend on each other. With
  10 conversations they are wide, so do not read small differences as real.
- **Expected labels** were drafted by an AI assistant and still need review by two team members.
- **Response times** leave out Supabase and the network to the browser.
- **Model names** are the ones the app requested; the client library does not pass on the name the provider returned.

## Code

| File | Task |
| --- | --- |
| `run_evaluation.py` | Command line, manifest, resume, cost confirmation |
| `framework/harness.py` | Starts the app safely and watches model and retrieval calls |
| `framework/collect.py` | Sends the inputs and classifies each answer as live, mocked, fallback or failed |
| `framework/metrics.py`, `claims.py` | Formulas and unsupported-claim rules |
| `framework/analysis.py` | Per-test rows, metrics, errors |
| `framework/report.py`, `plots.py` | CSV, SVG, review sheets |
| `framework/judge.py` | Optional model ratings |
| `test_evaluation_framework.py` | Tests with hand-calculated values and injected faults |
