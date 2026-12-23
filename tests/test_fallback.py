"""The live LLM stage alone, with a canned answer."""

import asyncio
from types import SimpleNamespace as NS

import pytest

from aot import spend
from aot.contracts import Ask, CallState, Go
from aot.fallback import LiveLLM


class Client:
    def __init__(self, *chunks):
        self.chunks, self.sent = chunks, None
        self.messages = NS(stream=self._stream)

    def _stream(self, **kw):
        self.sent = kw
        return self

    async def __aenter__(self):
        return self

    async def __aexit__(self, *_):
        pass

    @property
    async def text_stream(self):
        for c in self.chunks:
            yield c

    async def get_final_message(self):
        return NS(usage=None)


GRAPH = NS(intents=lambda: {"book": "book a visit"}, slots={"day": {"enum": ["monday"]}})


@pytest.mark.parametrize("chunks, want", [
    (["SA", "Y We don't fix cars. ", "Sorry."], ["We don't fix cars.", "Sorry."]),
    (['GO {"topic": "book", ', '"details": {"day": "monday", "n": 3}}'], [Go(topic="book", details={"day": "monday"})]),
    (["GO nonsense"], []), (["Sure! I can help"], []),
])
def test_answer(monkeypatch, chunks, want):
    monkeypatch.setattr(spend, "check", lambda: None)
    monkeypatch.setattr(spend, "llm", lambda *_: 0.01)
    c = Client(*chunks)
    llm = LiveLLM(NS(model="m", system_prompt="FACTS"), GRAPH, c)

    async def go():
        return [x async for x in llm.answer(Ask(today="Monday", state=CallState(task="book"), asking="What day?", talk=[("caller", "hm")]))]

    assert asyncio.run(go()) == want and llm.usd == 0.01
    assert "What day?" in c.sent["messages"][0]["content"] and c.sent["system"][0]["text"].startswith("FACTS")
