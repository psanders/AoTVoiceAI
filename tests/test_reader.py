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


HEARD = CallState(task="book_visit", asked="confirm", known={"name": "Safia Bennett"})
AGAIN = CallState(task="book_visit", asked="slot", slot="name", wrong="Safia Bennett")


@pytest.mark.parametrize("state, text, name", [  # as Flux writes them
    (HEARD, "No. Sofia Bennett.", "Sofia Bennett"), (HEARD, "It's Sofia, not Safia.", "Sofia Bennett"),
    (HEARD, "No Sofia with an o s o f i a.", "Sofia Bennett"), (HEARD, "Yes. But my last name is Benner.", "Safia Benner"),
    (HEARD, "No. The name is wrong.", "__invalid__"), (HEARD, "Book's not my name.", "__invalid__"),
    (AGAIN, "S as in Sam, o, f as in Frank, i a.", "Sofia Bennett"), (AGAIN, "Sofia.", "Sofia Bennett"),
    (NAME, "Priya Nair, p r i y a, n a i r.", "Priya Nair"), (NAME, "b o b", "Bob"), (NAME, "Leo Leo Ramirez, buddy.", "Leo Ramirez"),
    (CallState(task="book_visit", asked="confirm", known={"name": "Priener"}), "No. Priya, p r i y a. Nair, n a.", "Priya Nair"),
    (HEARD, "No. The name.", "__invalid__"), (NAME, "Leo Ramirez, r a m i r e.", "Leo Ramirez"),
])
def test_a_corrected_name(read, state, text, name):
    assert read(text, state).values["open"] == name


@pytest.mark.parametrize("text", ["Yes, please. Go ahead.", "No, make it Thursday.", "Yes. Safia Bennett.", "Can I do a cleaning instead?", "Sounds good.",
                                  "The name sounds right. But I'd like Thursday, not Friday."])
def test_not_a_correction(read, text):
    assert read(text, HEARD).values.get("open") in (None, "Safia Bennett") and read(text, HEARD).intents != ["inform"] or "weekday" in read(text, HEARD).values


def test_spelling_waits_for_the_last_letter(read):
    assert not read("p r i", AGAIN).complete and not read("Priya.", AGAIN).complete


def test_a_number_is_not_a_name(read):
    assert "open" not in read("Four, I said. Four in the afternoon.", NAME).values


def test_a_yes_does_not_hang_up(read):
    assert read("Yep. Tuesday at four. That's right. Hang on, buddy.", CONFIRM).intents == ["affirm"]
    assert "affirm" not in read("No thanks, bye.", CONFIRM).intents


SERVICE = CallState(task="book_visit", asked="slot", slot="service")


@pytest.mark.parametrize("state, text", [  # from a real call: each was taken for "please repeat"
    (CallState(task=None, asked="none"), "Oh, yeah. I'm doing a quick test and wanna see how fast you respond."),
    (SERVICE, "Yeah. Like I said, I'm not sure. Like, what what will be right for me?")])
def test_a_weak_guess_is_left_to_the_live_llm(read, state, text):
    assert read(text, state).intents == ["off_map"]


@pytest.mark.parametrize("state, text", [(SERVICE, "I'm actually not sure."), (NAME, "First name, Pedro.")])
def test_nothing_more_is_coming(read, state, text):
    assert read(text, state).complete


def test_a_caller_who_wants_a_repeat_gets_it(read):
    assert read("Sorry, can you repeat that?", SERVICE).intents == ["repeat"]


@pytest.mark.parametrize("text", [  # callers who are done, once answered with "What can I help you with?"
    "No, that's it, thank you... okay guys, we're going.", "Okay, ten minutes, got it. That's all I needed, thanks!",
    "I think that's everything for today."])
def test_a_long_sentence_is_not_a_yes_to_anything_else(read, text):
    assert "affirm" not in read(text, CallState(task=None, asked="more")).intents


@pytest.mark.parametrize("text", [
    "Okay, but do you know if BlueRiver Dental Plus specifically is one of them?", "So you can't confirm BlueRiver Dental Plus specifically?"])
def test_asking_again_about_what_we_just_answered_goes_to_the_live_llm(read, text):
    assert read(text, CallState(task=None, asked="more", just_answered=["insurance"])).intents == ["off_map"]
