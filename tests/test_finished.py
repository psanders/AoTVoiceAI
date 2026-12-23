import datetime as dt
from pathlib import Path

import pytest

from aot.bundle import Bundle
from aot.config import load_agent
from aot.session import Compiled

ROOT = Path(__file__).parents[1]
BUNDLE = ROOT / "build/dental"
pytestmark = pytest.mark.skipif(not (BUNDLE / "graph.json").exists(), reason="compile the bundle first")
DAY = ["I'd like to book a cleaning"]
TIME, NAME = [*DAY, "Tuesday"], [*DAY, "Tuesday at ten"]
CONFIRM = [*NAME, "Ana Perez"]


@pytest.fixture(scope="module")
def bundle():
    return Bundle(BUNDLE)


@pytest.mark.parametrize("before, text, done", [
    ([], "I'd like to", False), ([], "Hi, um", False), ([], "I'd like to book a cleaning.", True), ([], "Do you do braces for kids?", True),
    ([], "Hello?", False), ([], "Could you tell me where your clinic is?", True), (["what's your address"], "Yes.", False), (["what's your address"], "No, that's all.", True),
    (CONFIRM, "Yes.", True), (CONFIRM, "Yes. Please do.", True), (["what's your address"], "No. That's everything. Thank you.", True),
    (DAY, "Hang on. Guys, quieter, please.", False), (CONFIRM, "Hold on, let me check with my wife.", False), (DAY, "Um, maybe", False), (DAY, "Thursday.", True), (DAY, "Let me see.", False), (DAY, "How long does it take?", True),
    (TIME, "Somewhere around", False), (TIME, "Half past two.", True), (TIME, "Nine AM.", True), (CONFIRM, "Can I move it to Friday instead?", True), (NAME, "It's for my son.", False), (NAME, "Frank.", False),
    (NAME, "Frank Osei.", True), (CONFIRM, "Yes, but", False), (CONFIRM, "Yes, please.", True), (CONFIRM, "Could we do Friday instead of", False),
])
def test_finished(bundle, before, text, done):
    s = Compiled(load_agent(ROOT / "examples/dental/agent.yaml"), bundle, None, False, dt.date(2026, 12, 21))
    for x in before:
        s.rt.turn(x)
    assert s.rt.finished(text) == done


def test_an_aside_is_not_a_goodbye(bundle):
    s = Compiled(load_agent(ROOT / "examples/dental/agent.yaml"), bundle, None, False, dt.date(2026, 12, 21))
    s.rt.turn(DAY[0])
    t = s.rt.turn("Hang on. Guys, quieter, please.")
    assert not t.say and not t.end and not t.off_map
    assert s.rt.turn("Tuesday.").slots["weekday"] == "tuesday"


def test_a_long_no_does_not_hang_up(bundle):
    s = Compiled(load_agent(ROOT / "examples/dental/agent.yaml"), bundle, None, False, dt.date(2026, 12, 21))
    s.rt.turn("what's your address")
    assert not s.rt.turn("No, dear. I heard the address that time, I was asking whether there's any.").end
    assert s.rt.turn("No, that's all.").end
