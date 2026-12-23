"""Follow the graph. Text in, lines and tool calls out. No LLM, no TTS, no audio here."""

import datetime as dt
import re
import time
from dataclasses import dataclass, field

from . import values as V
from .graph import CONTROLS, OFF_MAP, Graph, Step, Task, names_in


@dataclass
class Say:
    line: str
    vars: dict[str, str] = field(default_factory=dict)


@dataclass
class Turn:
    heard: str
    say: list[Say] = field(default_factory=list)
    calls: list[tuple[str, dict, str]] = field(default_factory=list)
    intents: list[str] = field(default_factory=list)
    slots: dict[str, str] = field(default_factory=dict)
    off_map: bool = False
    end: bool = False
    ms: float = 0.0


@dataclass
class Pending:
    kind: str  # slot | confirm | offer | change | more | none
    slot: str = ""
    assign: dict[str, str] = field(default_factory=dict)
    say: Say | None = None


class Runtime:
    def __init__(self, graph: Graph, matcher, backend, today: dt.date | None = None):
        self.g, self.matcher, self.backend = graph, matcher, backend
        self.today = today or dt.date.today()
        self.task: Task | None = None
        self.slots: dict[str, str] = {}
        self.fields: dict[str, str] = {}
        self.done: dict[int, tuple] = {}  # step index to the values it ran with
        self.pending = Pending("none")
        self.last: list[Say] = [Say("greeting")]
        self.misses = 0

    # -- understanding ---------------------------------------------------------------------------

    def _slot_by_kind(self, kind: str) -> str | None:
        steps = self.task.steps if self.task else []
        for s in steps:
            if s.kind == "collect" and V.kind(self.g.slots[s.slot]) == kind:
                return s.slot
        return None

    def _only_task(self, ents: dict[str, str]) -> str | None:
        """The one task that can use everything the caller said ("a whitening tomorrow at four")."""
        if not ents.keys() - {"open"}:
            return None
        fit = [t.name for t in self.g.tasks.values()
               if ents.keys() <= {V.kind(self.g.slots[s.slot]) for s in t.steps if s.kind == "collect"}]
        return fit[0] if len(fit) == 1 else None

    def entities(self, text: str) -> dict[str, str]:
        """Values by kind, or by slot name for open slots."""
        t = V.normalize(text)
        want = self.g.slots.get(self.pending.slot, {}) if self.pending.kind == "slot" else None
        expecting = V.kind(want) if want is not None else ""
        if self.pending.kind == "offer":
            expecting = "time"
        out: dict[str, str] = {}
        schemas = {V.kind(s): s for s in self.g.slots.values()}
        if "weekday" in schemas and (d := V.parse_weekday(t, schemas["weekday"]["enum"], self.today)):
            out["weekday"] = d
        if "time" in schemas and (h := V.parse_time(t, schemas["time"]["enum"], expecting == "time")):
            out["time"] = h
        if "choice" in schemas and (c := V.parse_choice(t, self.g.synonyms)):
            out["choice"] = c
        if "open" in schemas and (n := V.parse_name(text, expecting == "open")):
            out["open"] = n
        return out

    def understand(self, text: str) -> tuple[list[str], dict[str, str]]:
        ents = self.entities(text)
        parts = [p.strip() for p in re.split(r"[.?!;]+\s+|[.?!;]+$|,?\s+(?:and also|but also|also|and then)\s+", text) if p.strip()]
        found: list[tuple[str, float]] = []
        for p in [text] if len(parts) < 2 else parts:
            label, conf = self.matcher.match(p)
            words = len(re.findall(r"\w+", p))
            if label == OFF_MAP and (self.entities(p) or (len(parts) > 1 and words < 4)):
                continue  # a value we already heard, or a filler
            found.append((label, conf))
        if len(parts) > 1 and all(l == OFF_MAP for l, _ in found):
            whole = self.matcher.match(text)
            found = [whole] if whole[0] != OFF_MAP or not ents else []
        labels = list(dict.fromkeys(l for l, _ in found))
        if "open" in ents and set(labels) & (set(CONTROLS) - {"inform"}) and not V.parse_name(text):
            del ents["open"]  # "bye" is not a name
        real = [l for l in labels if l in self.g.tasks or l in self.g.answers]
        if real and OFF_MAP not in labels:  # small talk around a real request
            labels = real + [l for l in labels if l in ("affirm", "deny")]
        if not real and not self.task and set(labels) <= {OFF_MAP, "inform", "affirm"} and (t := self._only_task(ents)):
            labels = [t]
        # A plain value while we wait for one is an answer, whatever it sounds like.
        if self.pending.kind in ("slot", "offer", "change") and ents and not real:
            labels = [l for l in labels if l not in (OFF_MAP, "greet", "thanks")]
        return labels, ents

    # -- one turn --------------------------------------------------------------------------------

    def turn(self, text: str) -> Turn:
        start = time.perf_counter()
        labels, ents = self.understand(text)
        out = Turn(heard=text, intents=labels, slots=dict(ents))
        self._decide(out, labels, ents)
        if out.off_map:
            self.misses += 1
        else:
            self.misses = 0
            self.last = out.say or self.last
        out.ms = (time.perf_counter() - start) * 1000
        return out

    def _decide(self, out: Turn, labels: list[str], ents: dict[str, str]) -> None:
        tasks = [l for l in labels if l in self.g.tasks]
        answers = [l for l in labels if l in self.g.answers]
        has = lambda l: l in labels
        if has(OFF_MAP):
            # Keep what we did hear, so the detour doesn't lose it.
            if tasks:
                self._start(tasks[0])
            self._fill(ents)
            out.off_map = True
            return
        for a in answers:
            out.say.append(Say(f"answer.{a}"))
        if tasks:
            if not self.task or self.task.name != tasks[0]:
                self._start(tasks[0])
            self._fill(ents, out)
            return self._run(out)
        p = self.pending
        if self.task and has("stop_task"):
            self._reset()
            out.say.append(Say("common.stopped"))
            return self._more(out)
        if self.task and ents and self._fill(ents, out):
            return self._run(out)
        if p.kind == "confirm" and has("affirm"):
            self.done[int(p.slot)] = self._snapshot(int(p.slot))
            return self._run(out)
        if p.kind == "offer" and has("affirm"):
            self.slots.update(p.assign)
            return self._run(out)
        if p.kind == "offer" and has("deny"):
            for s in p.assign:
                self.slots.pop(s, None)
            return self._run(out)
        if p.kind == "confirm" and has("deny"):
            self.pending = Pending("change", say=Say("common.what_change"))
            out.say.append(self.pending.say)
            return
        if p.kind == "change" and has("deny"):
            self._reset()
            out.say.append(Say("common.stopped"))
            return self._more(out)
        if has("goodbye") or (p.kind in ("more", "none") and has("deny")) or (p.kind == "more" and has("thanks") and not answers):
            out.say.append(Say("goodbye"))
            out.end = True
            return
        if has("repeat"):
            out.say = list(self.last)
            return
        if answers:
            return self._resume(out)
        if has("thanks"):
            out.say.append(Say("common.welcome"))
            return self._resume(out)
        if has("greet") or (p.kind in ("more", "none") and has("affirm")):
            out.say.append(p.say if self.task and p.say else Say("common.how_help"))
            return
        out.off_map = True

    # -- the graph -------------------------------------------------------------------------------

    def _start(self, name: str) -> None:
        keep = {s: v for s, v in self.slots.items() if V.kind(self.g.slots[s]) == "open"}
        self.task, self.slots, self.fields, self.done = self.g.tasks[name], keep, {}, {}
        self.pending = Pending("none")

    def _reset(self) -> None:
        self.task, self.fields, self.done = None, {}, {}
        self.slots = {s: v for s, v in self.slots.items() if V.kind(self.g.slots[s]) == "open"}
        self.pending = Pending("none")

    def _fill(self, ents: dict[str, str], out: Turn | None = None) -> bool:
        used = False
        for kind, value in ents.items():
            slot = self._slot_by_kind(kind)
            if not slot:
                continue
            if value == V.INVALID:
                i = next(i for i, s in enumerate(self.task.steps) if s.slot == slot and s.kind == "collect")
                if out is not None:
                    self.slots.pop(slot, None)
                    out.say.append(Say(f"{self.task.name}.{i}.invalid"))
                    used = True
                continue
            self.slots[slot] = value
            used = True
        return used

    def _known(self) -> dict[str, str]:
        return {**self.fields, **self.slots}

    def _snapshot(self, i: int) -> tuple:
        s = self.task.steps[i]
        used = [a.source for a in s.arguments] if s.kind == "call" else names_in(s.say)
        known = self._known()
        return tuple((n, known.get(n)) for n in used)

    def _line(self, line: str, text: str) -> Say:
        known = self._known()
        return Say(line, {n: known[n] for n in names_in(text)})

    def _run(self, out: Turn) -> None:
        """Walk the steps from the top. A changed value makes the steps that used it run again."""
        t = self.task
        for i, s in enumerate(t.steps):
            line = f"{t.name}.{i}"
            if s.kind == "collect":
                if s.slot in self.slots:
                    continue
                say = self._line(line, s.say)
                self.pending = Pending("slot", s.slot, say=say)
                # The line for an impossible value already asks again.
                if not any(x.line == f"{line}.invalid" for x in out.say):
                    out.say.append(say)
                return
            if self.done.get(i) == self._snapshot(i):
                continue
            if s.kind == "confirm":
                say = self._line(line, s.say)
                self.pending = Pending("confirm", str(i), say=say)
                out.say.append(say)
                return
            if self._call(out, i, s, line):
                return
        raise RuntimeError(f"task {t.name} ran out of steps")

    def _call(self, out: Turn, i: int, s: Step, line: str) -> bool:
        """Run a tool. True when the turn is over."""
        args = {a.slot: self._known()[a.source] for a in s.arguments}
        outcome, fields = getattr(self.backend, s.tool)(**args)
        out.calls.append((s.tool, args, outcome))
        self.fields.update(fields)
        o = next(o for o in s.outcomes if o.outcome == outcome)
        say = self._line(f"{line}.{outcome}", o.say) if o.say else None
        if say:
            out.say.append(say)
        if o.then == "continue":
            self.done[i] = self._snapshot(i)
            return False
        if o.then == "finish":
            self._reset()
            self._more(out)
        elif o.then == "offer":
            self.pending = Pending("offer", assign={a.slot: self.fields[a.source] for a in o.slots}, say=say)
        else:
            for a in o.slots:
                self.slots.pop(a.slot, None)
            self.pending = Pending("slot", o.slots[0].slot, say=say)
        return True

    def _more(self, out: Turn) -> None:
        self.pending = Pending("more", say=Say("common.anything_else"))
        out.say.append(self.pending.say)

    def _resume(self, out: Turn) -> None:
        """After a detour, ask again what we were waiting for."""
        if self.task and self.pending.say:
            out.say.append(self.pending.say)
        elif self.task:
            self._run(out)
        else:
            self._more(out)

    # -- off the map -----------------------------------------------------------------------------

    def resume(self) -> list[Say]:
        """What to say after a live answer, so the call is back on the graph."""
        out = Turn(heard="")
        self._resume(out)
        self.last = out.say
        return out.say

    def route(self, intent: str | None, slots: dict[str, str], heard: str = "") -> Turn:
        """The live LLM recognized something the graph can do. Follow the graph from there."""
        out = Turn(heard=heard, intents=[intent] if intent else [], slots=slots, off_map=True)
        ents = {V.kind(self.g.slots[s]): v for s, v in slots.items() if s in self.g.slots}
        self._decide(out, [intent] if intent else ["inform"], ents)
        if out.say:
            self.last, self.misses = out.say, 0
        return out
