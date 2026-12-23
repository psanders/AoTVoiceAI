# AoT Voice AI

A prototype of Ahead-of-Time Voice AI. The LLM and the text to speech do their work before the call. During the call a
small local model finds the caller's intent in a compiled conversation graph, and the agent plays recorded clips. A live
LLM and live speech are only the fallback.

Results are in [REPORT.md](REPORT.md). Design decisions are in [DESIGN.md](DESIGN.md).

## Set up

```sh
uv venv --python 3.12 .venv
uv pip install -p .venv -e '.[bot,dev]'
cp .env.example .env    # add DEEPGRAM_API_KEY and ANTHROPIC_API_KEY
```

## Use

```sh
.venv/bin/aot compile examples/dental/agent.yaml     # writes build/dental, about 5 minutes the first time
.venv/bin/aot talk examples/dental/agent.yaml        # then open http://localhost:7860/client
.venv/bin/aot talk --usual                           # the same prompt on a normal pipeline, to compare
.venv/bin/aot talk --no-fallback                     # the graph alone, with no LLM at all
.venv/bin/aot eval examples/dental/agent.yaml        # understanding and simulated calls, in text
.venv/bin/aot eval examples/dental/agent.yaml --only audio   # whole calls over real audio
.venv/bin/python -m pytest
```

Every command that spends money adds an estimate to `runs/spend.jsonl` and stops at `AOT_SPEND_LIMIT` (25 dollars).

## The agent file

It is a Fonoster Autopilot file with one addition: each tool lists its `outcomes`. The compiler needs them because it
writes a reply for each outcome before any call happens.

## What is where

| Path | What it does |
| :--- | :--- |
| `src/aot/compiler.py` | Prompt to graph, phrasings, matcher and clips |
| `src/aot/graph.py` | The graph, and the checks it must pass |
| `src/aot/nlu.py`, `values.py` | Intents with a small model on the CPU; days, times, choices and names with rules |
| `src/aot/runtime.py` | Follows the graph during a call |
| `src/aot/session.py` | One call: the compiled agent with its fallback, and the usual agent |
| `src/aot/bot.py` | Both Pipecat pipelines |
| `src/aot/evals/` | Understanding, simulated calls in text, and calls over audio |
| `examples/dental/` | The agent, its fake calendar, scripted scenarios and eval cases |
