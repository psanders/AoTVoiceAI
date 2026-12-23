"""The reader alone: a sentence and the state of the call in, a Reading out."""

from pathlib import Path

import datetime as dt

import pytest

from aot.bundle import Bundle
from aot.contracts import CallState
from aot.reader import Reader

BUNDLE = Path(__file__).parents[1] / "build/dental"
pytestmark = pytest.mark.skipif(not (BUNDLE / "graph.json").exists(), reason="compile the bundle first")
START = CallState()
DAY = CallState(task="book_visit", asked="slot", slot="day")
TIME = CallState(task="book_visit", asked="slot", slot="time")
NAME = CallState(task="book_visit", asked="slot", slot="name")
CONFIRM = CallState(task="book_visit", asked="confirm")
MORE = CallState(asked="more", just_answered=["address"])


@pytest.fixture(scope="module")
def read():
    b = Bundle(BUNDLE)
    return Reader(b.graph, b.matcher, dt.date(2026, 12, 21)).read


@pytest.mark.parametrize("state, text, complete", [
    (START, "I'd like to", False), (START, "Hi, um", False), (START, "I'd like to book a cleaning.", True), (START, "Do you do braces for kids?", True),
    (START, "Hello?", False), (START, "Could you tell me where your clinic is?", True), (MORE, "Yes.", False), (MORE, "No, that's all.", True),
    (CONFIRM, "Yes.", True), (CONFIRM, "Yes. Please do.", True), (MORE, "No. That's everything. Thank you.", True),
    (DAY, "Hang on. Guys, quieter, please.", False), (CONFIRM, "Hold on, let me check with my wife.", False), (DAY, "Um, maybe", False), (DAY, "Thursday.", True), (DAY, "Let me see.", False), (DAY, "How long does it take?", True),
    (TIME, "Somewhere around", False), (TIME, "Half past two.", True), (TIME, "Nine AM.", True), (CONFIRM, "Can I move it to Friday instead?", True), (NAME, "It's for my son.", False), (NAME, "Frank.", False),
    (NAME, "Frank Osei.", True), (CONFIRM, "Yes, but", False), (CONFIRM, "Yes, please.", True), (CONFIRM, "Could we do Friday instead of", False),
])
def test_complete(read, state, text, complete):
    assert read(text, state).complete == complete


def test_an_aside_is_not_for_us(read):
    r = read("Hang on. Guys, quieter, please.", DAY)
    assert r.aside and not r.complete
    assert not read("Hang on, how much is a cleaning?", DAY).aside


def test_the_same_words_mean_different_things(read):
    assert read("Frank Osei.", NAME).values == {"open": "Frank Osei"}
    assert read("Yes, please.", CONFIRM).intents == ["affirm"]
    assert read("Tuesday.", DAY).values == {"weekday": "tuesday"}


def test_filler(read):
    assert read("Please do.", CONFIRM).filler
    assert not read("Tuesday.", CONFIRM).filler
