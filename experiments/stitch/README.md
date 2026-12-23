# Can two clips be joined and still sound like one utterance?

**Nobody has listened yet.** These are measurements standing in for ears. Listen to `samples/`, then open `key.md`.
Everything is one voice (`aura-2-thalia-en`), English, the dental agent, at 24 kHz. No phone line was tested.

## Whole sentence + whole sentence: yes, but add a pause

We compared 49 pairs the agent can really say with the same words recorded in one take.

| | One take (49) | Two clips today (49) |
| :--- | :--- | :--- |
| Quiet between the sentences, median | 0.55 s | **0.15 s** |
| Loudness change, median | -0.2 dB | -0.6 dB |
| Pitch change at the join, median | +5.2 semitones | +5.3 semitones |

Only the pause is off. Recording the same words twice in one take also varies (13 pairs), by about as much as a join
differs from a take. So the fix is a pause of about 0.5 s; matching loudness is not needed between clips of one voice.
`join()` builds the pause from the clips' own background, so the room doesn't go silent.

Today `bundle._trim` cuts the quiet before a clip. That is right for the first clip of a reply, not for the next ones.

## A join inside a sentence: only with parts cut from whole sentences

Five lines, ten values each. "So that's" + "Thursday at two."

| How the parts were made | Loudness step at the join, median | `check` says yes, two clips | with a reference |
| :--- | :--- | :--- | :--- |
| One take, not joined | +2.5 dB | 46 of 50 | 41 of 50 |
| Cut out of two takes of the same line | +2.7 dB | 43 of 50 | 36 of 50 |
| Value cut out of another line | +2.5 dB | 36 of 40 | 33 of 40 |
| Recorded alone | **+7.7 dB** | 43 of 50 | 8 of 50 |
| Recorded alone, written "So that's," | +7.0 dB | 36 of 50 | 0 of 50 |
| Recorded alone, written "So that's..." | +6.4 dB | 31 of 50 | 20 of 50 |

A phrase recorded alone is spoken as a finished sentence: it slows down and fades, and then the value comes in loud.
Gap, gain and crossfade can't undo the slowing. Parts cut at word boundaries measure like a one-take. Cutting between
day and time measured the same too (one take 35 of 40, cuts 33 and 35 of 40), so one line with 80 day and time
combinations might need about 16 recordings. Cutting needs word times; we used a separate aligner, not included here.

The "recorded alone" rows reuse only 5 carriers per row. With 40 separate takes of 10 carriers, the slow-ending test
caught 70%, and it wrongly refused 14% of 50 one-takes.

## stitch.py

`check(a, b, inside=False, reference=None)` returns yes or no, reasons, the quiet to add (`gap`) and the gain for B.
`join(a, b, verdict)` makes the audio. About 8 ms a pair on this Mac (M-series, one process), 9 ms with a reference.

The limits were set by hand, near the range seen in one-takes. Summaries of the pairs below had been seen by then, so
this is not a clean blind test and fresh recordings may do a little worse:

- Sentences: yes to 61 of 62 one-takes and 43 of 49 real pairs. The 6 refusals: 3 pitch jumps just past the limit, 3 first
  clips that end on a sound. They may be false alarms. (62 is the 49 one-takes plus 13 second takes.)
- Bad joins still accepted: another female voice 80%, a male voice 48%, pitch raised 3 semitones 71%, end of the first
  clip chopped off 24%, phone-quality B 2%. **Compare voice names and settings in the router; this check won't do it.**
- 8 dB off is corrected with gain in most cases. 12 dB is mostly refused (gain stops at 6 dB).

So a yes means "nothing obviously wrong", not "sounds natural". Inside a sentence, how the parts were made says more
than the audio does.

## Limits

The limits belong to this voice; another voice needs its own. The pause length should be tuned by ear. Speaking rate was
compared for whole sentences only (joins 1.03 and 0.99 times the one-take). Live speech followed by a clip was not tested.
