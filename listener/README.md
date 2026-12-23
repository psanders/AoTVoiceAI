# Listener

Phone audio in; intent, next action and end-of-turn events out. No transcript. A prototype.

```sh
uv pip install -e listener
listener build/listener/model build/listener/agent-banking --port 8765
python listener/examples/call.py call.ulaw            # raw 8 kHz mu-law, sent at phone speed
```

## Protocol (WebSocket, one connection per call)

| You send | |
| --- | --- |
| `{"type": "start", "encoding": "mulaw", "sample_rate": 8000, "state": "*"}` | first; `mulaw`, `alaw` or `pcm16` |
| binary messages | raw audio, any size |
| `{"type": "state", "state": "confirm"}` | where the conversation is now, used for `next_action` |
| `{"type": "stop"}` | ends the call |

| You get | |
| --- | --- |
| `speech_started` | |
| `intent`, `final: false` | an early guess that held for three checks. Use it to prepare, not to act |
| `end_of_turn` | `reason` is `model` or `timer`, with `probability` and `silence_ms` |
| `intent`, `final: true` | `intent` and `next_action` are null when unsure; `best_guess` and `confidence` are always there |
| `turn_resumed` | the caller went on within 1.5 s. A new `end_of_turn` and final `intent` follow and replace the last ones |

Every event has `at_ms`, the audio time since the start of the call.

## What it needs

- `model/`: the ear. It knows only the languages, domains and intents it was trained on. A new intent needs its phrasings spoken and trained in.
- `agent/`: `intents.npz` (the compiled matcher, unchanged), `actions.json` (state, then intent, to action), and `states.npz`
  (optional: per state, the agent's line as an embedding and which intents it invites).

Send `state` whenever the agent asks something: it is what makes short answers work. The dental agent knows `start`, `more`,
`ask_service`, `ask_day`, `ask_time`, `ask_name`, `confirm`, `confirm_move`, `confirm_cancel` and `offer`.

## Not there yet

Values (day, time, name), authentication, TLS, limits per connection, and end of turn that clearly beats a silence timer.
Numbers and how to train are in `experiments/jepa/README.md`.
