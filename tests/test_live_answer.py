"""A live answer is followed by a recorded question, so it can't bring its own."""

import asyncio
from contextlib import asynccontextmanager
from types import SimpleNamespace

import pytest

from aot import spend
from aot.config import load_agent
from aot.contracts import Ask, CallState
from aot.fallback import LiveLLM
from pathlib import Path

ROOT = Path(__file__).parents[1]


@pytest.mark.parametrize("asked, said", [
    (1, ["That's okay.", "A cleaning is ninety dollars."]),
    (2, ["That's okay.", "A cleaning is ninety dollars.", "Which sounds right for you?"])])  # heard twice: it asks in its own words
def test_only_one_question_is_asked(monkeypatch, asked, said):
    monkeypatch.setattr(spend, "check", lambda: None)
    monkeypatch.setattr(spend, "llm", lambda *a: 0.0)

    async def words():
        for w in ("SAY That's okay. A cleaning is ninety", " dollars. Which sounds", " right for you?"):
            yield w

    async def final():
        return SimpleNamespace(usage=None)

    @asynccontextmanager
    async def stream(**_):
        yield SimpleNamespace(text_stream=words(), get_final_message=final)
    client = SimpleNamespace(messages=SimpleNamespace(stream=stream))
    llm = LiveLLM(load_agent(ROOT / "examples/dental/agent.yaml"), SimpleNamespace(intents=dict, slots={}), client)

    async def go():
        return [x async for x in llm.answer(Ask(today="Monday", state=CallState(task=None, asked="none"), asking=None, asked=asked, talk=[]))]
    assert asyncio.run(go()) == said
