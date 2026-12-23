"""The router alone."""

import pytest

from aot.contracts import Reading, Turn
from aot.router import Router


@pytest.mark.parametrize("since, reading, lane", [
    (None, {}, "graph"), (5000, {}, "graph"), (None, {"aside": True}, "quiet"),
    (300, {"filler": True}, "again"), (300, {}, "graph"), (5000, {"filler": True}, "graph"), (None, {"filler": True}, "graph"),
])
def test_route(since, reading, lane):
    r = Reading(**{"intents": [], "values": {}, "complete": True, "aside": False, "filler": False, **reading})
    assert Router(llm=True).route(Turn(id=1, text="x", ended_by="words", since_reply_ms=since), r).lane == lane


def test_when_the_graph_declines():
    assert Router(llm=True).declined().lane == "llm"
    assert Router(llm=False).declined().lane == "sorry"
