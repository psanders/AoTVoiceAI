import pytest

from aot.contracts import Line, Reading, Route
from aot.story import tell

CLIP, LIVE = Line("Shall I book it?", b"\0\0"), Line("The name is Sofia.")


def read(*intents, aside=False, **values):
    return Reading(intents=list(intents), values=values, complete=True, aside=aside, filler=False)


@pytest.mark.parametrize("reading, lane, tools, lines, llm, rescued, want", [
    (read("price"), "graph", [], [CLIP], False, False, "The graph had the answer. No LLM. Every word was recorded before the call."),
    (read("inform", day="tuesday", time="10:00"), "graph", [("check_availability", "open")], [CLIP], False, False,
     "Check availability: open. No LLM. Every word was recorded before the call."),
    (read("book_visit", choice="cleaning"), "graph", [], [CLIP], False, False, "The graph had the answer. No LLM. Every word was recorded before the call."),
    (read("inform", open="Sofia"), "graph", [], [CLIP, LIVE, CLIP], False, False, "Got the name. No LLM. Only one sentence was spoken live."),
    (read("off_map"), "graph", [], [LIVE, CLIP], True, False, "This wasn't planned for, so the live LLM answered. Then back to the graph."),
    (read("off_map"), "graph", [], [CLIP], True, True, "The graph had the answer. The live LLM only worked out what they meant. Every word was recorded before the call."),
    (read("off_map", aside=True), "quiet", [], [], False, False, "That wasn't for the agent, so it stayed quiet."),
    (read("price"), "graph", [], [], True, False, "The caller spoke again before there was an answer."),
])
def test_tells_what_happened(reading, lane, tools, lines, llm, rescued, want):
    assert tell(reading, Route(lane=lane, why="test"), tools, lines, llm, rescued, "name") == want
