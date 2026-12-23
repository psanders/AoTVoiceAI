"""One call: bytes in, events out. No network and no threads here."""

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .audio import RATE, decode, log_mel

STEP = RATE // 100      # voice detection works on 10 ms
CHECKS = (30, 50, 70)   # ask the model whether the caller is done after this much silence, in 10 ms steps
LOOK_BACK = 20 * RATE   # the model hears at most the last 20 seconds of a turn
PRE_ROLL = 100          # keep up to a second from before the caller spoke


class Model:
    """The ear. It only understands the kind of calls it was trained on: a new domain has to be trained in."""

    def __init__(self, folder: Path, threads: int = 1):
        import onnxruntime as ort
        o = ort.SessionOptions()
        o.intra_op_num_threads, o.inter_op_num_threads = threads, 1
        self.net = ort.InferenceSession(str(Path(folder) / "model.onnx"), o, providers=["CPUExecutionProvider"])
        z = np.load(Path(folder) / "front.npz")
        self.filters, self.fir = z["filters"], z["fir"]
        self.context = "asked" in {i.name for i in self.net.get_inputs()}

    def __call__(self, x: np.ndarray, asked: np.ndarray | None = None) -> tuple[np.ndarray, float]:
        """`asked` is the embedding of the agent's last line, when known. Returns the meaning of what was said so far, as a unit vector, and the chance that the caller is done."""
        x = x[-LOOK_BACK:]
        n = -(-len(x) // (RATE // 50))
        n += n % 2
        feed = {"mel": log_mel(x, 2 * (n + 10), self.filters, self.fir)[None]}
        if self.context:
            feed["asked"] = (np.zeros(384, np.float32) if asked is None else asked)[None]
        o = self.net.run(None, feed)[0][0]
        return o[:-1] / np.linalg.norm(o[:-1]), float(1 / (1 + np.exp(-o[-1])))


class Agent:
    """One agent's intents and what follows them. Made from text, but the ear has to know the domain."""

    def __init__(self, folder: Path):
        z = np.load(Path(folder) / "intents.npz")
        self.labels, self.coef, self.bias = z["labels"].tolist(), z["coef"], z["bias"]
        self.actions = json.loads((Path(folder) / "actions.json").read_text())
        f = Path(folder) / "states.npz"  # per state: the agent's line as an embedding, and which intents it invites
        s = np.load(f) if f.exists() else None
        self.states = {n: (v, p) for n, v, p in zip(s["names"].tolist(), s["asked"], s["prior"])} if s else {}

    def asked(self, state: str) -> np.ndarray | None:
        return self.states[state][0] if state in self.states else None

    def intent(self, v: np.ndarray, state: str = "*") -> tuple[str, float]:
        s = self.coef @ v + self.bias
        if state in self.states:
            s = s + self.states[state][1]
        p = np.exp(s - s.max()); p /= p.sum()
        return self.labels[int(p.argmax())], float(p.max())

    def action(self, state: str, intent: str) -> str | None:
        """A lookup, not a guess: the graph already says what follows an intent in each state."""
        return self.actions.get(state, {}).get(intent) or self.actions.get("*", {}).get(intent)


@dataclass
class Settings:
    sure: float = 0.7          # below this the intent is reported as unsure, so the caller of the service can fall back
    early: float = 0.9         # an intent reported before the caller is done has to be at least this sure
    done: float = 0.7          # chance needed to end the turn before the timer does
    timer_ms: int = 1600       # end the turn after this much silence whatever the model says
    resume_ms: int = 1500      # speech this soon after the end of a turn continues it
    every_ms: int = 320        # how often to listen for an early intent
    agree: int = 3             # checks in a row that have to give the same early intent


@dataclass
class Session:
    model: Model
    agent: Agent
    encoding: str = "mulaw"
    state: str = "*"
    settings: Settings = field(default_factory=Settings)

    def __post_init__(self):
        self.rest, self.at = b"", 0
        self.floor: list[float] = []
        self.before = None  # the turn that just ended, in case it hadn't
        self._reset()

    def _reset(self) -> None:
        self.steps: list[np.ndarray] = []
        self.level: list[float] = []
        self.talking, self.silence, self.run, self.since = False, 0, 0, 0
        self.guess, self.streak = None, (None, 0)

    def feed(self, data: bytes) -> list[dict]:
        """Any number of bytes. Frames don't have to line up with ours."""
        size = STEP * (2 if self.encoding == "pcm16" else 1)
        data, out = self.rest + data, []
        whole = len(data) // size * size
        self.rest = data[whole:]
        pcm = decode(data[:whole], self.encoding)
        for i in range(0, len(pcm), STEP):
            out += self._step(pcm[i: i + STEP])
        return out

    def _loud(self, level: float) -> bool:
        self.floor = (self.floor + [level])[-500:]
        noise = float(np.quantile(self.floor, .1)) * 2.5
        if self.talking:
            top = float(np.quantile(self.level, .95))
            bar = max(min(noise, top * .25), top * .06, 40.0)
        else:
            # capped, or a caller who speaks as the call connects would pass for noise
            bar = min(max(noise, 40.0), 750.0)
        return level > bar

    def _step(self, x: np.ndarray) -> list[dict]:
        self.at += 10
        level = float(np.sqrt((x.astype(np.float32) ** 2).mean())) + 1
        loud = self._loud(level)
        self.steps.append(x); self.level.append(level)
        if not self.talking:
            self.run = self.run + 1 if loud else 0
            if self.run < 6:  # 60 ms of sound, so a click doesn't count
                del self.steps[:-PRE_ROLL], self.level[:-PRE_ROLL]
                return []
            self.talking = True
            if self.before and self.at - self.before[0] <= self.settings.resume_ms:
                _, steps, level, kept = self.before
                new = self.at // 10 - kept  # the pre-roll may reach back into what we already have
                self.steps, self.level = steps + self.steps[-new:], level + self.level[-new:]
                self.before = None
                return [self._event("turn_resumed")]
            self.before = None
            return [self._event("speech_started")]
        if loud:
            self.silence = 0
            self.since += 10
            if self.since >= self.settings.every_ms:
                self.since = 0
                return self._early()
            return []
        self.silence += 1
        if self.silence in CHECKS:
            v, done = self.model(self._heard(), self.agent.asked(self.state))
            if done >= self.settings.done and self.agent.intent(v, self.state)[1] >= self.settings.sure:
                return self._end(v, done, "model")
        if self.silence * 10 >= self.settings.timer_ms:
            v, done = self.model(self._heard(), self.agent.asked(self.state))
            return self._end(v, done, "timer")
        return []

    def _heard(self) -> np.ndarray:
        return np.concatenate(self.steps[-LOOK_BACK // STEP:])

    def _early(self) -> list[dict]:
        name, p = self.agent.intent(self.model(self._heard(), self.agent.asked(self.state))[0], self.state)
        if p < self.settings.early:
            self.streak = (None, 0)
            return []
        self.streak = (name, self.streak[1] + 1 if self.streak[0] == name else 1)
        if self.streak[1] < self.settings.agree or name == self.guess:
            return []
        self.guess = name
        return [self._intent(name, p, False)]

    def _end(self, v: np.ndarray, done: float, why: str) -> list[dict]:
        name, p = self.agent.intent(v, self.state)
        out = [self._event("end_of_turn", reason=why, probability=round(done, 3), silence_ms=self.silence * 10),
               self._intent(name, p, True)]
        self.before = (self.at, self.steps, self.level, self.at // 10)
        self._reset()
        return out

    def _intent(self, name: str, p: float, final: bool) -> dict:
        sure = p >= self.settings.sure
        return self._event("intent", final=final, intent=name if sure else None, best_guess=name, confidence=round(p, 3),
                           next_action=self.agent.action(self.state, name) if sure else None)

    def _event(self, kind: str, **more) -> dict:
        return {"type": kind, "at_ms": self.at, **more}
