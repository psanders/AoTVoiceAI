"""The stages wired together, where one test per stage can't see the problem."""

import asyncio
import datetime as dt
from pathlib import Path

import pytest

from aot.bundle import Bundle
from aot.config import load_agent
from aot.contracts import Turn
from aot.session import Compiled

ROOT = Path(__file__).parents[1]
pytestmark = pytest.mark.skipif(not (ROOT / "build/dental/graph.json").exists(), reason="compile the bundle first")


def test_a_reply_that_was_cut_off_is_repeated_whole():
    s = Compiled(load_agent(ROOT / "examples/dental/agent.yaml"), Bundle(ROOT / "build/dental"), None, False, dt.date(2026, 12, 21))

    async def go():
        async for _ in s.reply("I'd like to book a cleaning on Tuesday at ten"):
            pass
        reply = s.reply("Leo Ramirez.")
        assert (await anext(reply)).text == "So that's Tuesday at ten."
        await reply.aclose()  # the caller talks over it
        return [x.text async for x in s.reply(Turn(id=3, text="Yes, honey.", ended_by="words", since_reply_ms=200))]

    assert asyncio.run(go()) == ["So that's Tuesday at ten.", "The name is Leo Ramirez.", "Shall I book it?"]


def test_whoever_watches_a_call_sees_how_each_turn_was_answered():
    s = Compiled(load_agent(ROOT / "examples/dental/agent.yaml"), Bundle(ROOT / "build/dental"), None, False, dt.date(2026, 12, 21))
    seen = []
    s.watch = seen.append

    async def go():
        async for _ in s.reply("I'd like to book a cleaning on Tuesday at ten"):
            pass

    asyncio.run(go())
    assert [m["stage"] for m in seen if m["stage"] != "Speech"] == ["Turn", "CallState", "Reading", "Route", "Done"]
    assert seen == s.trace
    assert seen[-1]["tools"] == [("check_availability", "open")] and not seen[-1]["llm"]
