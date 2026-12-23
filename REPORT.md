# Results, 2026-12-23

**The compiled agent is about 3.7 times faster to answer and almost free per call, but it completes clearly fewer calls
than the usual pipeline.** The speed and cost claims hold up. The quality claim does not yet.

Both agents come from the same prompt and tools (a dental clinic) and use the same recognizer. The usual one runs Claude
Haiku 5.5 and Deepgram speech on every turn. These are held-out cases, run once after tuning ended.

## Held-out results

| | Compiled | Compiled, no LLM at all | Usual |
| :--- | ---: | ---: | ---: |
| **Text calls (24 each)** | | | |
| Success | 75% (18) | 71% (17) | 96% (23) |
| Right change in the calendar | 92% | 92% | 100% |
| Calls with a false statement | 1 | 2 | 3 |
| Natural, 1 to 5 | 3.1 | 3.1 | 4.2 |
| Turns without an LLM | 94% | 100% | 0% |
| LLM + speech cost per call | $0.0003 | $0 | $0.019 |
| **Real audio calls (8 each)** | | | |
| Success | 38% (3) | not run | 88% (7) |
| Right change in the calendar | 75% (6) | | 88% (7) |
| Calls with a false statement | 0 | | 2 |
| Natural, 1 to 5 | 3.1 | | 3.1 |
| Wait before the agent is heard, median | 0.57 s | | 2.12 s |
| Wait, 95th percentile | 2.04 s | | 3.70 s |
| Of the median wait, after the recognizer | 0.02 s | | 1.49 s |
| Turns without an LLM | 81% | | 0% |
| LLM + speech cost per call | $0.0004 | | $0.043 |

The matcher read 83% of 150 unseen sentences fully right (14% wrong, 3% sent to the fallback by mistake) in 3 ms.

Compiling cost about $3.03 and made 745 clips (133 MB). At these prices that is paid back after roughly 70 to 160 calls.
Speech to text costs the same per minute for both and is left out.

## Why the compiled agent fails

1. **It doesn't know when it doesn't know.** This is most of the text failures. Asked about a cancellation fee, braces or
   sedation, it picks the nearest answer it has, or ends the call, instead of handing over to the LLM. The fallback adds
   only one call out of 24 because it is rarely asked.
2. **It never reads the name back.** A name is an open value, so no clip can contain it. Over audio the recognizer wrote
   "Priya Roman", "Frank OC" and "May Lynn", and the agent booked them. The usual agent also got "May Lynn" wrong.
3. **Corrections in the middle of a task.** Changing the day before confirming was taken for moving an existing visit.
4. **Repetition.** The same line, word for word, when the caller rephrases.

Audio is harder than text: more turns leave the graph (19% against 6%), and pauses split one sentence into two turns.

## Tuning

Three rounds on a separate development set (150 sentences, 16 calls), then the code was frozen.

| | Before | Round 1 | Round 2 | Round 3 | Held-out |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Call success, compiled | 31% | 75% | 94% | 88% | 75% |
| Sentences fully right | 69% | 72% | 85% | 85% | 83% |

The drop from 88% to 75% shows some fitting to the development set. Part of the gain in sentences comes from fixing the
grader, which had counted harmless differences as errors.

## Read these numbers with care

- The samples are small, above all the 8 audio calls. Treat 38% against 88% as a direction, not a measurement.
- Callers and judge are Claude models, not people. One clinic, one language, a fake calendar.
- The usual pipeline uses Pipecat's defaults on one laptop. It could be made faster, for example with early end of turn.
- Costs are estimates from list prices.
- The first audio run hung in the test harness and gave no results. In the second, two compiled calls hit a dropped
  Deepgram connection and were run again. After the final run, only a retry for that dropped connection was added.

## What to try next

1. Reject better: train the matcher on questions the prompt can't answer, and hand over to the LLM when unsure. Failure 1
   is the largest, and each handover costs about $0.0001.
2. Confirm the name with live speech, the one place where it is worth paying for.
3. Then repeat the audio test with more calls, and with people.
