# Milestone 3 Individual Testing Report

**Project:** AI Customer Support Coaching Assistant
**Prepared by:** Alupana Balaji Reddy (AI agent testing and evaluation)
**Date of tests and report:** 27 December 2026
**Code tested:** branch `milestone3-testing`, commit `179e4c6`

## Summary

The automated part of my Milestone 3 testing is complete: 3 coaching scenarios (17 customer turns), 12 sample agent replies, and 7 scripted escalation conversations.

- **Escalation risk:** the isolated agent rose, fell and stayed steady as each conversation required. It gave no false alarms and identified 9 of 10 high-risk turns. It never used the "high" level, going straight to "critical".
- **Reply evaluation:** all 12 overall scores were within 1 point of the expected score. Average and poor replies tied in 2 of 4 situations.
- **Coaching:** every turn received a suggestion, but 4 of 17 showed "Grounded in KB" with no source. No hallucination has been confirmed. **Two team members still have to rate coaching quality.**
- **Speed:** complete guidance took about 2.2 seconds without rate limits, and a median of 18 seconds with them.
- **Defects:** I list 14, of which 8 are suggested as high priority. None has been fixed as part of this work.

These results cover the AI agents only. They do not validate the complete system.

## 1. Objectives and individual responsibilities

Section 8 of the Milestone 3 guide asks the team to test coaching quality, escalation accuracy and end-to-end behaviour, and to report the numbers and failures. My part was to:

- repair and run the offline test suites;
- prepare the benchmark datasets and regression cases;
- build the evaluation framework and run the live agent tests;
- analyse the results and document defects for the responsible developers.

I did not change application code, prompts or benchmark labels during the evaluation. Human ratings, UI tests and full system tests are handled by teammates.

## 2. Technologies and methodology

| Item | Used |
| --- | --- |
| Application | FastAPI backend, separate RAG service, LangChain |
| Test tools | Python 3.11, pytest, a purpose-built evaluation framework |
| Main model | `openai/gpt-oss-20b` through Groq |
| Backup model | `qwen/qwen3.8-27b` through Groq |
| Database | In-memory; no production data was used |
| Knowledge | 14 reference texts, assigned to turns in advance |

**Two kinds of live test.** *Integrated* tests send each message through the full pipeline: intent and knowledge first, then coaching and escalation risk in parallel. *Isolated* tests call one agent with prepared inputs, so errors from other agents cannot affect it. Reply evaluation and most escalation tests were isolated.

**Three kinds of evidence.** This report contains automatic metrics and rule-based checks. No LLM-as-a-Judge scores were collected, and no human ratings have been submitted yet.

**No double counting.** Two result folders include copies of pilot records. I removed the 14 copies, leaving 89 unique requests.

## 3. Datasets and test coverage

An AI assistant drafted the expected labels before any live run, using the guide and the knowledge base text. **They still need human review.** Accuracy below means agreement with these labels.

| Guide requirement | Minimum | Completed | Status |
| --- | --- | --- | --- |
| Coaching scenarios with 5 or more turns | 3 scenarios, 15 turns | 3 scenarios, 17 turns | Met |
| Coaching ratings by team members | 2 raters | 0 raters | **Pending** |
| Good, average and poor sample replies | 10 | 12 (4 of each) | Met |
| Escalating, calming and steady conversations | 2 of each | 3, 2 and 2 (isolated) | Met |
| Conversation in all three modes, and UI checklist | All | Not in my scope | **Pending** |

One escalating conversation, `RISK-ESC-01`, was also run through the integrated pipeline.

## 4. Offline regression testing

I ran all offline suites again for this report, with network access blocked.

| Suite | Passed | Failed |
| --- | --- | --- |
| Backend | 92 | 0 |
| RAG service | 27 | 0 |
| End-to-end, with test doubles | 106 | 0 |
| Evaluation framework | 62 | 0 |
| Known-defect regression cases | 15 | 25 |

The 25 failures are expected: each one reproduces an open application defect. The 15 passes are controls for behaviour that must keep working.

| Area | Failing cases | Defect (section 10) |
| --- | --- | --- |
| Escalation keywords | 7 | D12 |
| Invalid replay transcripts | 5 | D7 |
| Unsupported claims | 4 | D6 |
| "Grounded in KB" badge | 3 | D2 |
| Alert when the level increases | 2 | D1 |
| Reply evaluation reaching the next risk score | 2 | D11 |
| Session left behind after rejection | 2 | D7 |

## 5. Coaching Agent results

Of 17 suggestions, 15 were written by a model and 2 came from the application's fallback template. `gpt-oss-20b` wrote all 6 in the first scenario and `qwen3.8-27b` wrote the other 9. The two models met different scenarios, so they cannot be compared.

![Coaching grounding and unsupported-claim checks](figures/5_coaching_grounding.png)

*Figure 1. Automatic checks on the 15 model-written suggestions. These are not quality ratings.*

- **Badge:** the application marked all 17 suggestions as grounded. Four cited no source (`COACH-S02-T1`, `S02-T6`, `S03-T3`, `S03-T4`).
- **Knowledge gaps:** 3 of 4 expected gaps were reported. The framework's own figure of 4 of 5 also counts a fallback error message, which is not a real gap report.
- **Missed answer:** in `COACH-S02-T6` the customer asked whether they could type while charging. The supplied text says yes, but the agent said it had no information (defect D5).
- **Inputs from the first stage:** detected intent matched the label in 11 of 17 turns, and emotion in 9 of 17.

### Unsupported claims

**Confirmed hallucinations: none so far.** The checks below found no suggestion that contradicts a figure or policy in the supplied texts. Human review is still needed.

**Potential unsupported claims:**

| Source of the finding | Turn | Text | Assessment |
| --- | --- | --- | --- |
| Rule-based check | `S01-T2` | "right away and you should see the refund" | Probably a false alarm: the 5-7 day refund it describes is documented |
| Reading by an AI assistant | `S01-T3` | "send you a confirmation email" | Not in the knowledge text |
| Reading by an AI assistant | `S01-T4`, `S01-T5` | "can help speed up the process"; "everything I can to expedite" | No faster refund is documented |
| Reading by an AI assistant | `S03-T1` | "your earbuds are covered" | Stated before the fault was assessed |
| Reading by an AI assistant | `S03-T3` | Offers to "expedite" a warranty claim | No faster claim is documented |
| Reading by an AI assistant | `S03-T5` | "this specific incident is not covered" | Stated before the cause was assessed |

The reading by an AI assistant is not a human rating. The reviewers should decide on each case.

## 6. Agent reply evaluation results

All 12 replies were scored by `gpt-oss-20b`.

![Expected and predicted reply scores](figures/1_reply_scores.png)

*Figure 2. Expected and predicted overall scores. A double ring means both are equal.*

| Score | Mean absolute error | Average difference | Within 1 point |
| --- | --- | --- | --- |
| Tone | 0.42 | -0.42 | 12 of 12 |
| Empathy | 0.50 | -0.50 | 11 of 12 |
| Clarity | 0.42 | -0.08 | 11 of 12 |
| Accuracy | 0.25 | +0.08 | 12 of 12 |
| **Overall** | **0.40** | **-0.23** | **12 of 12** |

- **Separation:** mean overall scores were 4.44 for good, 3.13 for average and 2.25 for poor replies. Rank correlation with the expected scores was 0.90.
- **Order within a situation:** good beat average in 4 of 4 situations, but average beat poor in only 2 of 4. The other two were ties. Both tied poor replies were friendly but made false promises, and the overall score weighs tone as heavily as accuracy.
- **Invented claims:** the agent flagged 2 of 3 replies with invented claims, and raised 1 false alarm among the other 9. For `REPLY-012` it described the invented lifetime warranty in its comments but left the flag off.

## 7. Escalation Risk Monitor results

Isolated and integrated results are separate and must not be combined.

![Escalation risk confusion matrices](figures/2_risk_confusion.png)

*Figure 3. Expected and predicted risk levels, by turn.*

| Measure | Isolated (7 conversations, 35 turns) | Integrated (1 conversation, 6 turns) |
| --- | --- | --- |
| Exact level | 22 of 35 (63%) | 3 of 6 |
| Within one level | 35 of 35 | 5 of 6 |
| High-risk turns identified (high or critical) | 9 of 10 | 3 of 3 |
| Lower-risk turns rated as high risk | 0 of 25 | 2 of 3 |
| Expected alerts that fired within one turn | 5 of 7 | 0 of 2 |
| Unexpected alerts | 0 | 1 |

![Escalation risk progression](figures/3_risk_progression.png)

*Figure 4. Risk score by turn, compared with the expected level and expected alerts.*

**Isolated**

- Scores rose in the escalating conversations and fell in the calming ones. In the steady ones they stayed between 26 and 52, without an alert. This is the pattern the guide asks for.
- The one alert in a calming conversation (`RISK-CALM-02`, turn 1) was expected, because the customer starts by demanding a manager.
- Six of the 7 turns labelled "high" were rated "critical", and none "high". In three of them, a scoring rule raised the result from 88 to 90, the start of "critical" (defect D8).
- The 2 missed alerts were second alerts for a rise to "critical". The agent had already reached "critical" at its first alert, so its own level did not rise again.
- `gpt-oss-20b` answered the first 14 turns and `qwen3.8-27b` the last 21. The escalating conversations were rated almost entirely by one model, and all others by the other.

**Integrated**

- The alert in `RISK-ESC-01` fired at turn 2 instead of turn 4. The full pipeline also uses the detected frustration and poor earlier replies, which raise the score sooner.
- The level then rose from high to critical at turn 3 **without a new alert**. This confirms defect D1 with a live model.
- One conversation is too little to judge integrated accuracy.

## 8. Latency

Times cover the backend only. The deliberate pauses between test requests are excluded; waits caused by rate limits are included.

![Latency by agent](figures/4_latency.png)

*Figure 5. Time per agent and per complete turn. The complete turn is shorter than the sum because agents run in parallel.*

| Step | Pilot: median (range) | Rate-limited run: median (range) |
| --- | --- | --- |
| Intent and sentiment | 0.71 s (0.46-0.81) | 0.71 s (0.58-0.85) |
| Knowledge recommendation | 1.18 s (1.00-1.44) | 1.27 s (0.43-7.18) |
| Coaching suggestion | 0.89 s (0.80-0.94) | 9.50 s (1.17-26.73) |
| Escalation risk | 0.91 s (0.64-1.06) | 1.41 s (0.78-22.66) |
| **Complete customer turn** | **2.16 s (1.94-2.41)** | **18.19 s (2.10-28.00)** |
| Reply evaluation | 1.10 s (0.78-1.34) | 1.81 s (1.11-17.22) |

- Without rate limits, the first stage is the slower one, because the knowledge agent makes two model calls in sequence.
- Isolated risk assessments took a median of 0.92 s (0.66-1.42, 35 turns). The 9 later reply evaluations took a median of 1.14 s (0.76-3.30).

## 9. Reliability, fallbacks and failures

| Measure | Result |
| --- | --- |
| Requests to the application | 89, all completed |
| Agent runs | 158: 152 answered by a model, 3 needed no document selection, 3 fallbacks |
| Agent timeouts | 0 |
| Model calls | 287: 185 answered, 102 refused because of rate limits (HTTP 429) |
| Answers cut off at the length limit | 3 |

| Model | Answered | Refused (429) |
| --- | --- | --- |
| `openai/gpt-oss-20b` | 104 | 82 |
| `qwen/qwen3.8-27b` | 81 | 20 |

The main model was refused for the first time after 101 answered calls. This fits the limit of 100 requests per day on one of Groq's documentation pages, but the refusal messages were not saved, so the cause is not confirmed. The application then switched to the backup model as designed.

### The three fallback records

All three occurred in the coaching run. **No model wrote the final output of any of them**; the application used its built-in template.

| Record | Model attempts, in order | Cause |
| --- | --- | --- |
| `COACH-S02-T5`, suggestion | `gpt-oss-20b` refused; `qwen3.8-27b` refused 3 times | Rate limits on both models |
| `COACH-S03-T2`, suggestion | `gpt-oss-20b` refused; `qwen3.8-27b` refused 3 times | Rate limits on both models |
| `COACH-S02-T2`, evaluation of the agent's reply | `gpt-oss-20b` refused; `qwen3.8-27b` cut off, refused, cut off again | Answer exceeded 850 tokens and could not be read |

The third case is not only a rate-limit problem. The same cut-off happened to `gpt-oss-20b` on `REPLY-009`, where a retry succeeded.

## 10. Identified defects

Priorities are suggestions for the team. "Live" means seen in these results; "offline" means reproduced by a regression case.

| ID | Priority | Defect | Evidence |
| --- | --- | --- | --- |
| D1 | High | No new alert when risk rises from high to critical | Live: integrated `RISK-ESC-01`, turns 2-3. Offline: 2 cases |
| D2 | High | "Grounded in KB" is shown without a source | Live: 4 of 17 suggestions. Offline: 3 cases |
| D3 | High | Rate limits make guidance very slow | Live: 10 of 11 turns took 11-28 s |
| D4 | High | A failed reply evaluation returns 3 out of 5 for every score, which looks like a real result | Live: `COACH-S02-T2` reply; output limit of 850 tokens |
| D5 | High | Shortening a knowledge text can remove the answer | Live: `COACH-S02-T6`. Reproduced offline: "You can type while the keyboard charges" is cut |
| D6 | High | Some invented claims are not removed from suggestions | Offline: 4 cases. No confirmed live case |
| D7 | High | Invalid replay transcripts are accepted, and a rejected one can leave a session behind | Offline: 7 cases |
| D14 | High | A configuration security finding requires private notification to the maintainer | Details withheld from this public version |
| D8 | Medium | A scoring rule lifts "high" results to "critical" | Live: 3 isolated turns raised from 88 to 90 |
| D9 | Medium | Fallback suggestions can be irrelevant and cut off mid-sentence, and the coaching tip shows an internal error | Live: `COACH-S02-T5`, "AI rate limit reached (retry in 10.68s)" |
| D10 | Medium | The invented-claim flag can contradict the agent's own comments | Live: `REPLY-012` |
| D11 | Medium | In Simulator mode, a poor reply affects risk one turn late | Offline: 2 cases |
| D12 | Medium | Escalation words are missed or wrongly matched | Offline: 7 cases |
| D13 | Low | Friendly replies with false promises can score as well as average ones | Live: 2 of 4 situations tied |

## 11. Limitations and pending tasks

**Limitations**

- **Retrieval was not evaluated.** The agents received prepared texts, not search results from the real knowledge base.
- **Two models were mixed**, so the results do not describe either model alone.
- **Small samples:** each test was run once, and turns within a conversation are not independent.
- **Labels are drafts** that no team member has reviewed.
- **Isolated risk tests** used prepared emotion labels and no knowledge or reply scores.
- **Not run live:** the fourth coaching scenario, 6 replies, and the 3 conversations that check for false alarms and missed escalations.

**Pending tasks for teammates**

| Task | Guide section |
| --- | --- |
| Two members rate the 17 suggestions independently (sheets in `results/live-coaching-3/human_review`). Two of them are fallback templates | 8.1 |
| Review the expected labels and the knowledge assigned to each risk turn | 8.1, 8.2 |
| Run a complete conversation in Simulator, Manual and Replay modes | 8.3 |
| Complete the UI checklist, including the alert overlay and a deliberate agent failure | 8.3 |
| Test retrieval with the real knowledge base | - |
| Fix the defects and run the regression cases again | 8.4 |

## 12. Conclusion

The automated agent tests meet the guide's minimum numbers for coaching turns, sample replies and escalation conversations. On this small set, the isolated risk agent followed the direction of each conversation without false alarms, and the reply evaluator generally separated good from weaker replies.

The results also show problems to fix before a demonstration, mainly the missing second alert, the unsupported "Grounded in KB" badge, and slow guidance under rate limits. Coaching quality cannot be concluded until two team members submit their ratings, and system validation depends on the UI, mode and retrieval tests that remain.

---

**Sources:** `live-20261227T075854Z`, `live-reply-12`, `live-risk-isolated-7` and `live-coaching-3` in `tests/evals/milestone3/results`. The figures and `summary.json` can be rebuilt with `build_figures.py`, which sends no requests.
