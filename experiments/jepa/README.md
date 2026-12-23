# Handoff (2026-12-23)

Status: works as a service, for shadow mode only. Off by default. Do not let it act on dental calls.

| | |
| --- | --- |
| Works | banking intent on real calls (95%), early intent (98% right on 59% of calls), about 10 to 70 ms on one CPU thread |
| Not yet | dental short answers (80%, and it can be sure and wrong), values, end of turn (barely beats a timer) |
| Never tested | real dental callers, noise, Latin American Spanish, agent echo, many calls at once |

- Files git does not carry: `build/listener/` (model and agents) and `build/listener-data/` (paid Deepgram clips, sentences,
  checkpoints, spend.jsonl). MINDS-14 comes from Hugging Face (PolyAI/minds14, en-AU, en-GB, en-US, es-ES); the rest is regenerated.
- Next, in order: shadow mode beside the pipeline (needs callers' consent and a retention limit); retrain per agent on its own
  calls (100 real clips took banking from 76% to 87%); a stronger multilingual ear than Whisper-tiny; values from the audio frames.
- Never train on `examples/dental/evals/`, on `experiments/listener-check`, or on the Helena, Orion and Thalia voices.

# Audio to intent without a transcript (2026-12-23)

Question: can one small audio model give the runtime its intent, and an early guess at the next action, with no text?

## Setup of the dental test

- Ear: Whisper-tiny's encoder, frozen. It is not a JEPA and not causal. It was used because it needed no download.
- Predictor: 2.7M parameters, 3 layers. `embed` predicts the MiniLM embedding of the sentence (a VL-JEPA style target) and the
  compiled text matcher reads it unchanged. `direct` predicts the intent label. `.cuts` trains on clips cut short.
- Train: 2,303 compiled phrasings x 3 of 9 macOS voices, 8 kHz. Test: 150 dev phrasings x 3 unseen voices. `test` was not used.
- Score: top intent is one of the accepted labels. No call context, no thresholds, no slots. Not comparable to `aot eval`.

## Dental results

| | right intent | 95% interval (over phrasings) |
| --- | --- | --- |
| perfect text, matcher | 0.807 | 0.740 to 0.867 |
| Whisper-tiny transcript, matcher | 0.722 | 0.658 to 0.785 |
| direct.cuts (3 seeds) | 0.724 | 0.664 to 0.780 |
| embed.cuts (3 seeds) | 0.699 | 0.641 to 0.755 |
| direct / embed, whole clips only (3 seeds) | 0.686 / 0.686 | |

Early guess, `direct.cuts`, acting only at 0.9 confidence:

| heard | acts on | right when it acts |
| --- | --- | --- |
| 25% | 34% | 56% |
| 50% | 47% | 79% |
| 75% | 55% | 90% |
| all | 59% | 90% |

Weekday, 93 clips that contain one:

| | right day |
| --- | --- |
| perfect text embedding | 0.516 |
| predicted embedding | 0.355 |
| audio, own weekday head (2 seeds) | 0.903, 0.925 |
| Whisper-tiny transcript + rules | 0.946 |

CPU, 2 threads, 28 clips, median 2.8 s of audio: 8 ms (p95 11) against 91 ms (p95 111) for a Whisper-tiny transcript.

## Real people: MINDS-14

1,809 English clips (AU, GB, US), 14 banking intents, 8 kHz. Train on two accents, test on the third, and drop from training any
phrase that appears in the test accent. The dataset has no speaker ids; we assume nobody appears under two accents.

| | right intent | 95% interval | at 0.9 confidence: acts on, right |
| --- | --- | --- | --- |
| Whisper-medium transcript, matcher | 0.982 | 0.976 to 0.988 | |
| dataset transcript, matcher | 0.974 | 0.966 to 0.981 | |
| Whisper-tiny transcript, matcher (trained on its own transcripts) | 0.931 (0.945) | 0.920 to 0.943 | |
| audio, trained on both, direct (1 seed) | 0.943 | 0.933 to 0.954 | 94%, 97% |
| audio, trained on real, direct (2 seeds) | 0.942 | 0.932 to 0.951 | 94%, 97% |
| audio, trained on both, embed (1 seed) | 0.931 | 0.920 to 0.943 | 74%, 99% |
| audio, trained on synthetic only, direct (2 seeds) | 0.902 | 0.890 to 0.913 | 89%, 95% |
| audio, trained on real, embed (1 seed) | 0.860 | 0.844 to 0.875 | 61%, 99% |
| audio, trained on synthetic only, embed (1 seed) | 0.756 | 0.736 to 0.776 | 46%, 97% |

Synthetic only, direct, by share heard: 25% 0.19, 50% 0.59, 75% 0.87, all 0.90.

- The embedding target is worse than plain labels in all three training sets. Its confidence is on a different scale, so the
  last column does not compare the two targets at equal coverage.
- The synthetic training sentences are transcripts of real callers, not phrasings written by an LLM. The product would have the
  latter, so 0.902 may be optimistic for it.
- The synthetic voices include Australian and British ones, so for that row only the speakers are new, not always the accent.

Run: `minds.py prepare`, `features.py` (real at 0.25, 0.5, 0.75, full; synth at full; `MAX_S=25`), `minds.py stt`, `minds_text.py`,
`minds.py train` (one at a time, it needs the memory), `minds.py score`.

## Limits of the dental test

- Synthetic voices from one vendor in both train and test. No noise, no hesitation, no real callers.
- The transcript baseline is the smallest Whisper. The product uses Deepgram, which was not measured here.
- The weekday labels come from the same rules the transcript row uses, which favors that row.
- End of turn, names, times and a new agent without retraining were not tested.

## Run

`data.py`, `features.py`, `targets.py`, `value_labels.py`, `predictor.py`, then `score.py`, `early.py`, `value.py`, `latency.py`.
Each file states its usage. Needs torch and transformers, which are not in `pyproject.toml`.

# From the normal pipeline to the JEPA-style model

Embedding target only. One seed each. English: accent left out. Spanish: 486 real es-ES clips, phrases left out.

| real clips added to the synthetic ones | right intent |
| --- | --- |
| 0 | 0.756 |
| 100 | 0.867 |
| 300 | 0.886 |
| about 1,100 | 0.931 |
| about 1,100, targets from Whisper-medium transcripts instead of the dataset's | 0.928 |

| what the model never heard | right intent |
| --- | --- |
| an accent (AU, GB, US left out of the real clips in turn) | 0.92, 0.93, 0.95 |
| 4 or 5 of the 14 intents: on those intents / on the others | 0.182 / 0.914 |
| Spanish: trained on English only | 0.228 |
| Spanish: English plus synthetic Spanish of other phrases | 0.751 |
| Spanish: about 730 synthetic Spanish clips alone | 0.220 |
| Spanish, Whisper-tiny transcript and matcher | 0.823 |
| dental, trained on banking only (macOS voices, 450 clips) | 0.136 |
| dental, banking plus synthetic dental | 0.598 (perfect text 0.807) |

## The service on 240 real GB calls it never heard (`replay.py`, done 0.95, timer 1600 ms)

| | banking model | banking plus dental model |
| --- | --- | --- |
| right intent, first end of turn | 0.929 | 0.932 |
| sure enough to act, right when it acts | 0.891, 0.967 | 0.911, 0.981 |
| early intent: share of calls, right, median lead | 0.521, 0.944, 2.4 s | 0.602, 0.979, 2.5 s |
| cut off before the last word | 0.256 | 0.191 |
| wait after the last word, mean | 756 ms | 886 ms |
| timer of 800 ms alone: cut off, mean wait (banking model run) | 0.221, 957 ms | |

- The engine's rules (three checks for an early intent, wait when unsure, reopen a turn) were chosen after looking at these same calls,
  so expect somewhat worse on fresh ones. The model itself never trained on them.
- "Cut off" counts any speech after the end of turn. MINDS callers often add a sentence, so part of it is not a mistake in meaning.
- Only the es-ES accent was tested in Spanish. Three of the six synthetic Spanish voices are Mexican.
- The shipped model saw no GB real clips, so it can still be tested on them.

Run: `stages.py`, `turn.py build|train|score`, `export.py`, `replay.py`.

## Independent check on dental, reported by the session working on main

12 mostly short texts x 2 Deepgram Aura voices (a vendor never trained on), banking plus dental model: 7 of 24 agree with the text
matcher. Yes-type answers 0 of 6; "Yeah, book it, please" came out as `stop_task` at 0.85 and 0.76. Of 7 clips at 0.7 confidence or
more, 3 were right. 17 of 24 turns ended by the timer.

So confidence can't be trusted on dental yet, and the 0.598 above does not carry over to short answers or other voices. Next: more
short replies from several TTS vendors, and the last question as an input to the model.

# Short answers and the agent's question

Added 1,094 sentences in 28 Deepgram voices and 9 macOS voices, and the agent's last line as an input. Scored on two Deepgram voices
never trained on: 60 new short answers, the 150 dev phrasings, and the other session's 12 sentences. "State prior" adds a fixed
1.5 to the intents the question invites; it was set before testing.

| right intent | short (120 clips) | dev (300) | listener-check (24) |
| --- | --- | --- | --- |
| before | 0.417 | 0.633 | 0.375 |
| before, state prior | 0.600 | 0.677 | 0.625 |
| after | 0.650 | 0.717 | 0.542 |
| after, state prior | 0.783 | 0.757 | 0.667 |
| after, state prior, hears the question | 0.800 | 0.760 | 0.667 |
| perfect text, state prior | 0.900 | 0.827 | |

- With prior and question: sure (0.7) on 66% of short answers, right on 92% of those. Yes and no swapped on 5 of 78 clips, 4 while sure,
  mostly a yes heard as `stop_task` ("okay let's go with that").
- Most of the gain is the training speech and the prior. Hearing the question adds about two points, within noise.
- The new speech and the question input were trained together, so their effects are only separated at test time.
- listener-check is scored against `reader_in_context` here, so it does not compare with the 7 of 24 above, which used `text_matcher`.
- Real GB banking calls with this model: 0.949 at the first end of turn, sure on 0.919 and right on 0.968 of those, early intent on
  0.591 and right on 0.978, 0.204 cut off, 812 ms mean wait, no turn found on 5 of 240.
- Same person wrote the training and the test short answers, so the 24 clips are the more independent check.

Run: `short.py texts|deepgram|pack|embed`, `turn.py build`, `turn.py train ... asked=ctx.npz steps=5000`, `export.py`, `short_score.py`.
