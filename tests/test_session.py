"""The stages wired together, where one test per stage can't see the problem."""

import asyncio
import datetime as dt
from pathlib import Path

import pytest

from aot.bundle import Bundle
from aot.compiler import Moment, usable
from aot.config import load_agent
from aot.contracts import Turn
from aot.runtime import Say
from aot.session import Compiled

ROOT = Path(__file__).parents[1]
pytestmark = pytest.mark.skipif(not (ROOT / "build/dental/graph.json").exists(), reason="compile the bundle first")


def test_a_reply_that_was_cut_off_is_repeated_whole():
    s = Compiled(load_agent(ROOT / "examples/dental/agent.yaml"), Bundle(ROOT / "build/dental"), None, False, dt.date(2026, 12, 21))

    async def go():
        async for _ in s.reply("I'd like to book a cleaning on Tuesday at ten"):
            pass
        reply = s.reply("Leo Ramirez.")
        assert (await anext(reply)).text == "So that's a cleaning on Tuesday at ten."
        await reply.aclose()  # the caller talks over it
        return [x.text async for x in s.reply(Turn(id=3, text="Yes, honey.", ended_by="words", since_reply_ms=200))]

    assert asyncio.run(go()) == ["So that's a cleaning on Tuesday at ten.", "The name is Leo Ramirez.", "Shall I book it?"]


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


def dental(temperature):
    s = Compiled(load_agent(ROOT / "examples/dental/agent.yaml"), Bundle(ROOT / "build/dental"), None, False, dt.date(2026, 12, 21))
    s.agent.temperature = temperature
    s.bundle.graph.replies = {"common.welcome+common.anything_else": [("Sure! Anything else?", 12), ("Of course.", 3), ("My pleasure.", 1)]}
    return s


def test_the_temperature_decides_how_much_the_agent_varies():
    thanks = [Say("common.welcome"), Say("common.anything_else")]
    first = lambda t: [dental(t)._lines(1, thanks)[0].text for _ in range(60)]
    assert set(first(0)) == {"Sure! Anything else?"}
    assert first(0.3).count("Sure! Anything else?") > 50
    assert len(set(first(1))) > 1


def test_nothing_is_said_twice_while_there_is_another_way():
    s = dental(0.7)
    said = [s._lines(1, [Say("common.welcome"), Say("common.anything_else")])[0].text for _ in range(9)]
    assert len(set(said[:3])) == 3
    assert all(a != b for a, b in zip(said, said[1:]))


def test_a_sampled_reply_keeps_the_values_and_the_question():
    full = Moment(key="x", note="", callers=[], asks=True, facts="Sorry, we're fully booked on {day}. What other day works for you?")
    assert usable(full, "There's nothing left on {day}, I'm afraid. Which other day would suit you?")
    assert not usable(full, "We're full that day. Which other day would suit you?")
    assert not usable(full, "We're fully booked on {day}.")
    assert not usable(Moment(key="x", note="", callers=[], asks=None, facts="Whitening takes an hour."), "It takes 1 hour.")
    price = Moment(key="x", note="", callers=[], asks=None, facts="A checkup is sixty dollars.")
    assert usable(price, "A checkup is sixty dollars. Anything else you'd like to know?")
    assert not usable(price, "A checkup is sixty dollars. Would you like to book one?")
