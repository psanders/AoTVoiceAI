"""Estimated spend, appended to runs/spend.jsonl. Stops everything at the limit."""

import json
import os
import time
from pathlib import Path

FILE = Path(__file__).parents[2] / "runs" / "spend.jsonl"
LIMIT = float(os.environ.get("AOT_SPEND_LIMIT", "30"))
# USD per million tokens: input, output, cache read. Cache writes cost 1.25x input.
LLM = {
    "claude-opus-5-6": (4.0, 20.0, 0.20),
    "claude-sonnet-5-6": (2.0, 10.0, 0.10),
    "claude-haiku-5-5": (0.10, 0.50, 0.01),
}
TTS_PER_CHAR = 0.030 / 1000
STT_PER_MIN = 0.0077  # estimate


class SpendLimit(RuntimeError):
    pass


def total() -> float:
    if not FILE.exists():
        return 0.0
    return sum(json.loads(x)["usd"] for x in FILE.read_text().splitlines())


def _add(what: str, usd: float, **info) -> float:
    FILE.parent.mkdir(exist_ok=True)
    with FILE.open("a") as f:
        f.write(json.dumps({"t": round(time.time()), "what": what, "usd": usd, **info}) + "\n")
    return usd


def check() -> None:
    if total() >= LIMIT:
        raise SpendLimit(f"estimated spend reached ${LIMIT}")


def llm_cost(model: str, usage) -> float:
    i, o, r = LLM[model]
    read = getattr(usage, "cache_read_input_tokens", 0) or 0
    write = getattr(usage, "cache_creation_input_tokens", 0) or 0
    return (usage.input_tokens * i + write * i * 1.25 + read * r + usage.output_tokens * o) / 1e6


def llm(what: str, model: str, usage) -> float:
    return _add(what, llm_cost(model, usage), model=model, out=usage.output_tokens)


def tts(what: str, chars: int) -> float:
    return _add(what, chars * TTS_PER_CHAR, chars=chars)


def stt(what: str, seconds: float) -> float:
    return _add(what, seconds / 60 * STT_PER_MIN, seconds=round(seconds, 1))
