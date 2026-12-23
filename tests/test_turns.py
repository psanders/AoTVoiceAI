"""The turn merger alone: events from an ear in, turns out."""

from aot.contracts import Heard, Reading
from aot.turns import TurnMerger


def read(text):
    """Complete when it ends in a period."""
    return Reading(intents=[], values={}, complete=text.endswith("."), aside=False, filler=text == "Please.")


def play(*events):
    m = TurnMerger(read)
    return m, [t for e in events if (t := m.hear(Heard(**{"stream_turn": 0, **e})))]


def test_a_complete_sentence_ends_at_the_pause():
    m, turns = play({"kind": "start"}, {"kind": "pause", "text": "Thursday at two.", "start_ms": 100, "end_ms": 1500}, {"kind": "end", "text": "Thursday at two."})
    assert [(t.id, t.text, t.ended_by, t.start_ms, t.end_ms) for t in turns] == [(1, "Thursday at two.", "words", 100, 1500)]


def test_an_unfinished_one_waits():
    _, turns = play({"kind": "pause", "text": "I'd like to"}, {"kind": "resume"}, {"kind": "pause", "text": "I'd like to book."})
    assert [t.text for t in turns] == ["I'd like to book."]


def test_it_looks_again_when_the_words_change_during_the_pause():
    _, turns = play({"kind": "pause", "text": "Nine"}, {"kind": "update", "text": "Nine o'clock."})
    assert [t.text for t in turns] == ["Nine o'clock."]


def test_updates_while_talking_end_nothing():
    assert play({"kind": "start"}, {"kind": "update", "text": "Nine o'clock."})[1] == []


def test_the_timeout_ends_what_the_words_would_not():
    assert [t.ended_by for t in play({"kind": "pause", "text": "I'd like to"}, {"kind": "end", "text": "I'd like to", "timed_out": True})[1]] == ["timeout"]


def test_words_after_an_early_end():
    first = {"kind": "pause", "text": "Thursday."}
    assert [t.text for t in play(first, {"kind": "end", "text": "Thursday. At two."})[1]] == ["Thursday.", "At two."]
    assert [t.text for t in play(first, {"kind": "end", "text": "Thursday. Please."})[1]] == ["Thursday."]


def test_take_joins_what_came_since_the_last_one():
    m, _ = play({"kind": "end", "text": "One.", "start_ms": 0, "end_ms": 500}, {"kind": "end", "text": "Two.", "start_ms": 600, "end_ms": 900, "stream_turn": 1})
    t = m.take("One. Two.", 4000)
    assert (t.text, t.start_ms, t.end_ms, t.since_reply_ms, t.ended_by) == ("One. Two.", 0, 900, 4000, "ear")
    assert m.take("typed").ended_by == "text"
