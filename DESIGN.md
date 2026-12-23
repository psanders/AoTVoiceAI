# AoTVoiceAI: prototype design

Test one claim: most of a phone call can run without an LLM or a TTS API, because their work was done before the call.

## Decisions (2026-12-23)

| Topic | Decision |
| --- | --- |
| Live understanding | Small local embedding model on the CPU, plus code for dates, times and numbers. No LLM on turns the graph covers. |
| Off the map | Live LLM + live TTS for that one turn, then back to the graph with slots kept. Can be switched off. |
| Use case | Dental clinic: book, move, cancel, hours, address, prices. Fake calendar. |
| Language | English. The matching model is multilingual so Spanish can follow. |
| Variable replies | Every combination recorded as a whole sentence, up to a limit per line (200). Past it, or for open values, live TTS. The report shows which. |
| Baseline | A standard Pipecat bot (STT, LLM, TTS) from the same YAML, on the same calls. |
| Spend | $25 total across Anthropic and Deepgram. Log estimates, stop at the limit. |
| Done when | Up to 3 tuning rounds, then one final run on held-out calls never tuned against. Report the numbers as they are. |

## Parts

1. `aot compile agent.yaml`: Autopilot-shaped YAML to a bundle (`graph.json`, intent matcher, `clips/*.wav`, report). The graph is validated before any audio is made. Unchanged clips are reused.
2. Runtime: text in, clip ids and actions out. No network except the agent's tools. No Pipecat dependency.
3. `aot eval`: understanding (unseen phrasings), conversations (scripted and simulated callers), comparison with the baseline (task success, time to first audio, cost, share of turns on the map).
4. `aot talk`: Pipecat bot in the browser. Deepgram STT, our runtime, clip player, barge-in.

## Not in the prototype

Knowledge base, transfers, DTMF, idle settings, phone numbers, the JEPA-like first stage.
