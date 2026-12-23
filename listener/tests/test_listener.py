import asyncio
import json
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest
from websockets.asyncio.client import connect
from websockets.asyncio.server import serve

from listener.audio import TABLES, decode
from listener import engine
from listener.engine import Session, Settings
from listener.server import call


class Ear:
    """Stands in for the model: says what it is told, and remembers how much it heard."""

    def __init__(self, done):
        self.done, self.heard = done, []

    def __call__(self, x, asked=None):
        self.heard.append(len(x) / 8000)
        return np.array([1.0]), self.done(self.heard) if callable(self.done) else self.done


class Agent:
    labels = ["freeze"]

    def __init__(self, p=0.95):
        self.p = p

    def intent(self, v, state="*"):
        return "freeze", self.p

    def asked(self, state):
        return None

    def action(self, state, intent):
        return {"*": "start:freeze", "confirm": "call:freeze_card"}[state]


def voice(s):
    t = np.arange(int(s * 8000)) / 8000
    return (6000 * np.sin(2 * np.pi * 220 * t)).astype("<i2")


def quiet(s):
    return np.random.default_rng(0).normal(0, 5, int(s * 8000)).astype("<i2")


def play(session, *parts, chunk=320):
    data = np.concatenate(parts).tobytes()
    return [e for i in range(0, len(data), chunk) for e in session.feed(data[i: i + chunk])]


def kinds(events):
    return [e["type"] + (".final" if e.get("final") else "") for e in events]


def test_one_turn():
    ev = play(Session(Ear(0.9), Agent(), "pcm16"), quiet(1), voice(1.5), quiet(2))
    assert kinds(ev) == ["speech_started", "intent", "end_of_turn", "intent.final"]
    assert ev[2]["reason"] == "model" and ev[2]["silence_ms"] == 300
    assert ev[3]["intent"] == "freeze" and ev[3]["next_action"] == "start:freeze"


def test_a_pause_does_not_end_the_turn():
    ear = Ear(lambda h: 0.9 if h[-1] > 3 else 0.1)  # not done until it has heard both halves
    ev = play(Session(ear, Agent(), "pcm16"), voice(1), quiet(1), voice(1.2), quiet(2))
    assert kinds(ev).count("end_of_turn") == 1 and kinds(ev).count("speech_started") == 1


def test_the_timer_ends_a_turn_the_model_would_not():
    ev = play(Session(Ear(0.0), Agent(), "pcm16", settings=Settings(timer_ms=1200)), voice(1), quiet(3))
    end = next(e for e in ev if e["type"] == "end_of_turn")
    assert end["reason"] == "timer" and end["silence_ms"] == 1200


def test_an_early_intent_has_to_hold():
    class Wavering(Agent):
        n = 0

        def intent(self, v, state="*"):
            self.n += 1
            return ("freeze" if self.n % 2 else "balance"), 0.99

    assert "intent" not in kinds(play(Session(Ear(0.1), Wavering(), "pcm16"), voice(4)))
    assert kinds(play(Session(Ear(0.1), Agent(), "pcm16"), voice(4))).count("intent") == 1


def test_silence_and_clicks_are_not_speech():
    assert play(Session(Ear(0.9), Agent(), "pcm16"), quiet(2), voice(0.03), quiet(2)) == []


def test_unsure_waits_for_the_timer_and_has_no_action():
    ev = play(Session(Ear(0.9), Agent(0.4), "pcm16"), voice(1), quiet(2))
    e = ev[-1]
    assert ev[-2]["reason"] == "timer"
    assert e["intent"] is None and e["next_action"] is None and e["best_guess"] == "freeze"


def test_two_turns_do_not_mix_and_state_changes_the_action():
    ear, ag = Ear(0.9), Agent()
    s = Session(ear, ag, "pcm16")
    play(s, voice(3), quiet(2.5)); n = len(ear.heard)
    s.state = "confirm"
    ev = play(s, voice(0.5), quiet(1))
    assert ev[-1]["next_action"] == "call:freeze_card" and max(ear.heard[n:]) < 2


def test_going_on_after_the_end_reopens_the_turn():
    ear = Ear(0.9)
    ev = play(Session(ear, Agent(), "pcm16"), voice(2), quiet(1), voice(1), quiet(1))
    assert [k for k in kinds(ev) if k != "intent"] == ["speech_started", "end_of_turn", "intent.final", "turn_resumed", "end_of_turn", "intent.final"]
    assert abs(ear.heard[-1] - 4.3) < 0.05  # both parts and the pause, each once


def test_chunk_size_does_not_matter():
    run = lambda c: play(Session(Ear(0.9), Agent(), "pcm16"), quiet(.5), voice(1), quiet(1), chunk=c)
    assert run(320) == run(333) == run(1) == run(100000)


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs ffmpeg")
@pytest.mark.parametrize("name", TABLES)
def test_codecs_match_ffmpeg(name):
    every = bytes(range(256))
    out = subprocess.run(["ffmpeg", "-v", "error", "-f", name, "-ar", "8000", "-ac", "1", "-i", "-", "-f", "s16le", "-"], input=every, capture_output=True, check=True).stdout
    assert decode(every, name).tolist() == np.frombuffer(out, "<i2").tolist()


def test_over_a_socket():
    async def go():
        pool = ThreadPoolExecutor(1)
        async with serve(lambda ws: call(ws, Ear(0.9), Agent(), pool), "127.0.0.1", 0) as srv:
            url = f"ws://127.0.0.1:{srv.sockets[0].getsockname()[1]}"
            async with connect(url) as ws:
                await ws.send(json.dumps({"type": "start", "encoding": "pcm16"}))
                got = [json.loads(await ws.recv())]
                await ws.send(np.concatenate([voice(1.5), quiet(1)]).tobytes())
                while not got[-1].get("final"):
                    got.append(json.loads(await asyncio.wait_for(ws.recv(), 5)))
            errors = []
            for bad in (b"\0" * 160, "nope", '{"type":"start","encoding":"opus"}', '{"type":"start","sample_rate":16000}', "[]"):
                async with connect(url) as ws:
                    await ws.send(bad)
                    errors.append(json.loads(await ws.recv())["type"])
            return got, errors
    got, errors = asyncio.run(go())
    assert kinds(got) == ["ready", "speech_started", "intent", "end_of_turn", "intent.final"]
    assert errors == ["error"] * 5


def test_the_state_tilts_the_intent(tmp_path):
    np.savez(tmp_path / "intents.npz", labels=["affirm", "stop_task"], coef=np.zeros((2, 384), np.float32), bias=np.array([0.0, 0.5], np.float32))
    np.savez(tmp_path / "states.npz", names=["confirm"], asked=np.ones((1, 384), np.float32), prior=np.array([[1.5, 0]], np.float32))
    (tmp_path / "actions.json").write_text("{}")
    a, v = engine.Agent(tmp_path), np.zeros(384, np.float32)
    assert a.intent(v)[0] == a.intent(v, "unknown")[0] == "stop_task" and a.intent(v, "confirm")[0] == "affirm"
    assert a.asked("unknown") is None and a.asked("confirm").shape == (384,)
