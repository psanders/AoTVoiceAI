"""The graph stage alone: readings written by hand, no matcher and no audio."""

from pathlib import Path

import pytest

from aot.bundle import Bundle
from aot.config import load_agent
from aot.contracts import Reading
from aot.runtime import Runtime

ROOT = Path(__file__).parents[1]
pytestmark = pytest.mark.skipif(not (ROOT / "build/dental/graph.json").exists(), reason="compile the bundle first")


@pytest.fixture
def rt():
    return Runtime(Bundle(ROOT / "build/dental").graph, load_agent(ROOT / "examples/dental/agent.yaml").backend())


def take(rt, *intents, text="", **values):
    return rt.take(text, Reading(intents=list(intents), values=values, complete=True, aside=False, filler=False))


def test_a_booking(rt):
    take(rt, "book_visit", choice="cleaning")
    assert (rt.state().task, rt.state().asked) == ("book_visit", "slot")
    take(rt, weekday="tuesday")
    take(rt, time="10:00")
    assert not take(rt, open="Ana Perez").calls and rt.state().asked == "confirm"
    assert [c[0] for c in take(rt, "affirm").calls] == ["book_visit"]
    assert take(rt, "deny", text="No, that's all.").end


def test_it_declines_what_it_does_not_know(rt):
    assert take(rt, "off_map").declined and rt.misses == 1


def test_a_long_no_does_not_hang_up(rt):
    take(rt, "address")
    m = take(rt, "deny", text="No, dear. I heard the address that time, I was asking whether there's any.")
    assert m.declined and not m.end


def test_the_llm_can_hand_a_turn_back(rt):
    assert rt.route("book_visit", {"day": "tuesday", "made_up": "x"}).say and rt.state().known["day"] == "tuesday"
    assert rt.route("made_up", {}) is None


def test_a_wrong_name_is_asked_again(rt):
    take(rt, "book_visit", choice="cleaning", weekday="tuesday", time="10:00", open="Safia Bennett")
    assert rt.state().asked == "confirm"
    m = take(rt, "inform", open="__invalid__")
    assert [s.line for s in m.say] == ["book_visit.4.invalid"] and rt.state().wrong == "Safia Bennett"
    m = take(rt, "inform", open="Sofia Bennett")
    assert m.say[-1].vars["name"] == "Sofia Bennett" and rt.state().asked == "confirm" and not rt.state().wrong
    assert take(rt, "affirm").calls[0][1]["name"] == "Sofia Bennett"
