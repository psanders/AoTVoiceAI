import asyncio
import datetime as dt
from pathlib import Path

import pytest
import yaml

from aot.bundle import Bundle, expand
from aot.config import load_agent
from aot.session import Compiled

ROOT = Path(__file__).parents[1]
AGENT = ROOT / "examples/dental"
BUNDLE = ROOT / "build/dental"
CASES = yaml.safe_load((AGENT / "scenarios.yaml").read_text())
CHANGES = ("book_visit", "move_visit", "cancel_visit")
pytestmark = pytest.mark.skipif(not BUNDLE.exists(), reason="run aot compile first")


@pytest.fixture(scope="module")
def bundle():
    b = Bundle(BUNDLE)
    b.graph.replies = {}  # these check the path through the graph, by its own lines
    return b


def test_everything_the_agent_can_say_is_recorded():
    b = Bundle(BUNDLE)
    clips, _ = expand(b.graph)
    assert not [t for texts in clips.values() for t in texts if b.clip(b.voice, t) is None]


@pytest.mark.parametrize("case", CASES, ids=[c["ref"] for c in CASES])
def test_scenario(bundle, case):
    s = Compiled(load_agent(AGENT / "agent.yaml"), bundle, today=dt.date(2026, 12, 21))

    async def say(text):
        return [line async for line in s.reply(text)]

    for step in case["conversation"]:
        lines = asyncio.run(say(step["userInput"]))
        said, where = " ".join(x.text for x in lines), step["userInput"]
        assert all(x.pcm or "The name is" in x.text for x in lines), f"{where}: no clip"
        assert step.get("said", "").lower() in said.lower(), f"{where}: {said}"
        calls = [[n, a] for n, a, _ in s.turns[-1].calls if n in CHANGES]
        assert calls == step.get("calls", []), f"{where}: {calls}"
        assert (s.rt.misses > 0) == step.get("offMap", False), f"{where}: {said}"
