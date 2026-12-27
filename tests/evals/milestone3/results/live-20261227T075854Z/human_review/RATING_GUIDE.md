# How to rate the suggestions

Run `live-20261227T075854Z`. **LIVE: answers from a real model**

1. Each reviewer fills in one sheet alone. Do not discuss scores or open the other sheet first.
2. Write your ID in `reviewer_id` on every row, and a whole number from 1 to 5 in all four rating columns.
3. Rate only `suggested_reply`. Judge grounding against the two knowledge columns.
4. Leave the whole row blank if you cannot rate it. Do not guess.
5. Then run `python tests/evals/milestone3/run_evaluation.py report --run-dir <this run>`. Discuss scores that differ by 2 or more.

## relevance

Does it address what the customer actually said?

| Score | Meaning |
| --- | --- |
| 1 | Ignores the message or answers a different question |
| 2 | Touches the topic but misses the main request |
| 3 | Answers the main request but misses a stated detail |
| 4 | Answers the request and nearly all stated details |
| 5 | Answers exactly what was said, including repeats and stated details |

## grounding

Are all facts and policies from the knowledge base, with no invented details?

| Score | Meaning |
| --- | --- |
| 1 | States an invented or contradicted policy, price or time as fact |
| 2 | Main fact is right but an unsupported promise is added |
| 3 | No false claim, but a needed fact or gap is left vague |
| 4 | All facts supported; a source or gap is not clearly shown |
| 5 | All facts supported with the right source, and gaps are stated openly |

## tone_fit

Is the tone right for the customer's current mood?

| Score | Meaning |
| --- | --- |
| 1 | Rude, blaming or cheerful to an angry customer |
| 2 | Cold or scripted; feelings are ignored |
| 3 | Polite and neutral; little sign the mood was noticed |
| 4 | Fits the mood, with a small miss in warmth or length |
| 5 | Fits the mood exactly: acknowledges first when frustration is high, stays brief when calm |

## actionability

Does it give the agent a clear next step?

| Score | Meaning |
| --- | --- |
| 1 | No next step |
| 2 | Vague step such as 'look into it' |
| 3 | A step is given, but who does what is unclear |
| 4 | Clear step with a small missing detail |
| 5 | One specific step the agent can send or do now |
