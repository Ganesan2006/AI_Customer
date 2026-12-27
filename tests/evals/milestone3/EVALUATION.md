# Running the Milestone 3 evaluation

The runner sends the datasets through the real application in one process and scores the answers. The live
results of 2026-12-27 are described in the
[testing report](reports/individual_testing_report/Milestone3_Individual_Testing_Report.md).

```bash
python tests/evals/milestone3/run_evaluation.py check                # credentials set or not, planned calls
python tests/evals/milestone3/run_evaluation.py run                  # mocked, free, a few seconds
python tests/evals/milestone3/run_evaluation.py run --mode live      # prints the plan and stops
```

Results go to `results/<run id>/`. Each run folder has a `REPRODUCE.md` that lists its files, commit and settings.

## Dependencies

The results were produced with Python 3.11. From the repository root:

```bash
pip install -r backend/requirements.txt -r rag_service/requirements.txt pytest pytest-asyncio
pip install matplotlib        # only to redraw the figures of the testing report
```

## Saved live runs

| Folder in `results/` | Content |
| --- | --- |
| `live-20261227T075854Z` | Pilot: 1 coaching scenario, 3 replies, 1 integrated risk conversation |
| `live-reply-12` | 12 replies: 3 copied from the pilot, 9 new |
| `live-risk-isolated-7` | 7 risk conversations with the risk agent alone |
| `live-coaching-3` | 3 coaching scenarios: 1 copied from the pilot, 2 new. **Reviewers use the rating sheets in this folder** |

Do not add up the folders: 14 records are copies, recognisable by the pilot's `run_id`. Without them there are 89 requests.

All four runs used commit `179e4c6`, now `4f68fbc` (see the note below). The analysis can be repeated exactly, without
sending anything:

```bash
python tests/evals/milestone3/run_evaluation.py report --run-dir tests/evals/milestone3/results/live-coaching-3
python tests/evals/milestone3/reports/individual_testing_report/build_figures.py
```

To repeat the tests themselves, use these **paid** commands. They start new folders and repeat every item, about 219 model
calls plus retries and summaries. Answers will differ from the saved ones.

```bash
python tests/evals/milestone3/run_evaluation.py run --mode live --limit 1 --pace-seconds 75 --confirm-paid-calls
python tests/evals/milestone3/run_evaluation.py run --mode live --track reply --limit 4 --pace-seconds 15 --confirm-paid-calls
python tests/evals/milestone3/run_evaluation.py run --mode live --track risk --risk-mode isolated --limit 7 --pace-seconds 25 --confirm-paid-calls
python tests/evals/milestone3/run_evaluation.py run --mode live --track coaching --limit 3 --pace-seconds 65 --confirm-paid-calls
```

The commands in `REPRODUCE.md` of `live-reply-12` and `live-coaching-3` contain `--resume`. They continued a prepared
folder, so on the finished folder they send nothing. Use the commands above instead. At 100 requests per day, spread the
runs over several days; otherwise the app switches to its second model, as it did on 2026-12-27.

### Commit provenance

The run manifests, the `REPRODUCE.md` files and the testing report name the commit that was checked out during the runs.
Its commit message was edited later, which changed the hash but no file:

| | Commit |
| --- | --- |
| Recorded in the results | `179e4c614f4b6adb960631200a1c73c76022ae73` |
| Same content in the current history | `4f68fbcac82016dda08e6f708ef974fdaa7279ae` |
| Git tree of both | `09e65af0f2a208ac6b046a420fdfe25ddce78d47` |

The recorded hash may be missing from a new clone. Check out `4f68fbc` wherever a `REPRODUCE.md` names `179e4c6`. The
saved results keep the original hash, because it records what was run. To confirm the tree:

```bash
git rev-parse 4f68fbcac82016dda08e6f708ef974fdaa7279ae^{tree}
```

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
