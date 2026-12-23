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

Each of the 11 failed calls (6 in text, 5 over audio), traced to the component that caused it. A first version of this
report blamed the matcher for the first group. Replaying the calls showed that the matcher was right.

1. **Turn reader, 4 calls.** It splits a sentence and matches the pieces, and a piece can outvote the whole. "That's not
   medical advice, I'm asking about braces" became "no, nothing else", and the agent hung up. The matcher had marked the
   whole sentence as off the map, which should have gone to the LLM.
2. **Names, 3 calls.** The recognizer wrote "Priya Roman", "Frank OC" and "May Lynn". A name is an open value, so no clip
   can contain it, and the agent never reads it back. The usual agent also got "May Lynn" wrong.
3. **Graph, 2 calls.** It can only give the first open time on a day, and it says "two" without "in the afternoon".
4. **Intent matcher, 1 call.** It sees one sentence without the call around it, so "could we do Friday instead?" during a
   booking looked like moving an existing visit.
5. **Value reader, 1 call.** A correction from whitening to cleaning was taken as the caller's name.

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

1. Fix the turn reader: when the whole sentence is off the map, no piece may end the call. Hand over to the LLM.
2. Confirm the name with live speech, the one place where it is worth paying for.
3. Then repeat the audio test with more calls, and with people.
