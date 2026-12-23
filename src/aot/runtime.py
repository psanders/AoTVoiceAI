"""Stage: follow the graph. A reading in, lines and tool calls out. It owns the state of the call."""

from dataclasses import dataclass, field, replace

from . import values as V
from .contracts import CallState, Reading
from .graph import OFF_MAP, Graph, Step, Task, names_in


@dataclass
class Say:
    line: str
    vars: dict[str, str] = field(default_factory=dict)
    again: bool = field(default=False, compare=False)
    """We come back to this question after a detour."""


@dataclass
class Move:
    """What the graph does with one turn."""
    say: list[Say] = field(default_factory=list)
    calls: list[tuple[str, dict, str]] = field(default_factory=list)
    declined: bool = False
    end: bool = False


@dataclass
class Pending:
    kind: str  # slot | confirm | offer | change | more | none
    slot: str = ""
    assign: dict[str, str] = field(default_factory=dict)
    say: Say | None = None


class Runtime:
    def __init__(self, graph: Graph, backend):
        self.g, self.backend = graph, backend
        self.task: Task | None = None
        self.slots: dict[str, str] = {}
        self.fields: dict[str, str] = {}
        self.done: dict[int, tuple] = {}  # step index to the values it ran with
        self.pending = Pending("none")
        self.last: list[Say] = [Say("greeting")]
        self.misses = 0
        self.parked: tuple | None = None  # the task a quick lookup interrupted
        self.carry: dict[str, str] = {}   # what a lookup found out, for the task that follows
        self.loops = 0
        self.helped = False
        self.wrong = ""
        self.part = ""
        """A first name, while we need the whole one."""

    def state(self) -> CallState:
        p = self.pending
        return CallState(task=self.task.name if self.task else None, asked=p.kind, slot=p.slot if p.kind == "slot" else "",
                         known=dict(self.slots), wrong=self.wrong, part=self.part, just_answered=[s.line.removeprefix("answer.") for s in self.last if s.line.startswith("answer.")])

    # -- one turn --------------------------------------------------------------------------------

    def take(self, text: str, reading: Reading) -> Move:
        out = Move()
        self._decide(out, text, reading.intents, reading.values)
        # Saying the same thing over and over means we are not getting it.
        self.loops = self.loops + 1 if out.say and out.say == self.last and "repeat" not in reading.intents else 0
        if self.loops >= (1 if out.calls else 2):
            out.declined, out.say = True, []
        if out.declined:
            self.misses += 1
        else:
            self.misses = 0
            self.last = out.say or self.last
            self.helped = self.helped or bool(out.calls) or any(s.line.startswith("answer.") for s in out.say)
        return out

    def _decide(self, out: Move, text: str, labels: list[str], ents: dict[str, str]) -> None:
        tasks = [l for l in labels if l in self.g.tasks]
        answers = [l for l in labels if l in self.g.answers]
        has = lambda l: l in labels
        if has(OFF_MAP):
            # Keep what we did hear, so the detour doesn't lose it.
            if tasks:
                self._start(tasks[0])
            self._fill(ents)
            out.declined = True
            return
        for a in answers:
            out.say.append(Say(f"answer.{a}"))
        if answers and self.task and not tasks:
            # "how long is a whitening" is not a change of service. Take only what we were waiting for.
            want = V.kind(self.g.slots[self.pending.slot]) if self.pending.kind == "slot" else ""
            ents = {k: v for k, v in ents.items() if k == want}
        if tasks:
            if not self.task or self.task.name != tasks[0]:
                self._start(tasks[0])
            self._fill(ents, out)
            return self._run(out)
        if self.pending.kind == "slot" and self.pending.slot in self.slots:
            self.slots.pop(self.pending.slot)
        p = self.pending
        if self.task and has("stop_task"):
            # "Let's just switch it to a cleaning" sounds like dropping it, but it is a change.
            new = {k: v for k, v in ents.items() if k != "open" and v != V.INVALID}
            if new and self._fill(new):
                return self._run(out)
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
        if has("deny") and not has("goodbye") and not has("thanks") and p.kind in ("more", "none") and len(text.split()) > 8:
            out.declined = True  # "no, I was asking about parking": don't hang up on them
            return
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
            out.say.append(replace(p.say, again=True) if self.task and p.say else Say("common.how_help"))
            return
        out.declined = True

    # -- the graph -------------------------------------------------------------------------------

    def _slot_by_kind(self, kind: str) -> str | None:
        steps = self.task.steps if self.task else []
        for s in steps:
            if s.kind == "collect" and V.kind(self.g.slots[s.slot]) == kind:
                return s.slot
        return None

    def _open_slots(self) -> dict[str, str]:
        return {s: v for s, v in self.slots.items() if V.kind(self.g.slots[s]) == "open"}

    def _is_lookup(self, t: Task) -> bool:
        """Changes nothing, so it can run in the middle of another task."""
        return all(s.kind != "confirm" for s in t.steps)

    def _start(self, name: str) -> None:
        new, keep = self.g.tasks[name], self._open_slots()
        if self._is_lookup(new):
            if self.task and not self._is_lookup(self.task):
                self.parked = (self.task, self.slots, self.fields, self.done, self.pending)
                keep = dict(self.slots)
        else:
            keep |= self.carry
            self.parked = None
        wanted = {s.slot for s in new.steps if s.kind == "collect"}
        self.carry, self.wrong = {}, ""
        self.task, self.fields, self.done = new, {}, {}
        self.slots = {s: v for s, v in keep.items() if s in wanted or V.kind(self.g.slots[s]) == "open"}
        self.pending = Pending("none")

    def _reset(self) -> None:
        self.slots = self._open_slots()
        self.task, self.fields, self.done, self.parked = None, {}, {}, None
        self.pending, self.wrong = Pending("none"), ""

    def _fill(self, ents: dict[str, str], out: Move | None = None) -> bool:
        used = False
        for kind, value in ents.items():
            slot = self._slot_by_kind(kind)
            if not slot:
                continue
            if value == V.INVALID:
                i = next(i for i, s in enumerate(self.task.steps) if s.slot == slot and s.kind == "collect")
                if out is not None:
                    old = self.slots.pop(slot, "")
                    if kind == "open":
                        self.wrong = old or self.wrong
                    out.say.append(Say(f"{self.task.name}.{i}.invalid"))
                    used = True
                continue
            if kind == "open":
                value = self._whole(slot, value, out)
                if not value:
                    used = used or bool(out and out.say)
                    continue
                self.wrong = ""
            if self.slots.get(slot) != value:  # saying it again changes nothing
                self.slots[slot] = value
                used = True
        return used

    def _whole(self, slot: str, value: str, out: Move | None) -> str:
        """The value once it is complete, such as a first and a last name. Asks for the rest when only a part was given."""
        if len(value.split()) >= self.g.slots[slot].get("min_words", 1):
            self.part = ""
            return value
        before, self.part = self.part, value
        waiting = self.pending.kind == "slot" and self.pending.slot == slot
        if before and waiting:  # the rest of it, or the same again from someone who won't say more
            self.part = ""
            return value if value.lower() == before.lower() else f"{before} {value}"
        if waiting and out is not None:
            i = next(i for i, s in enumerate(self.task.steps) if s.slot == slot and s.kind == "collect")
            out.say.append(Say(f"{self.task.name}.{i}.partial"))
        return ""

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

    def _run(self, out: Move) -> None:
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
                if not any(x.line in (f"{line}.invalid", f"{line}.partial") for x in out.say):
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

    def _call(self, out: Move, i: int, s: Step, line: str) -> bool:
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
            learned, lookup = dict(self.slots), self._is_lookup(self.task)
            if self.parked:
                self.task, self.slots, self.fields, self.done, self.pending = self.parked
                self.parked = None
                mine = {x.slot for x in self.task.steps if x.kind == "collect"}
                self.slots |= {k: v for k, v in learned.items() if k in mine}
                asked = self.pending.say
                self._run(out)
                if out.say[-1] == asked:
                    out.say[-1] = replace(asked, again=True)
                return True
            self._reset()
            self.carry = learned if lookup else {}
            self._more(out)
        elif o.then == "offer":
            self.pending = Pending("offer", assign={a.slot: self.fields[a.source] for a in o.slots}, say=say)
        else:
            for a in o.slots:
                self.slots.pop(a.slot, None)
            self.pending = Pending("slot", o.slots[0].slot, say=say)
        return True

    def _more(self, out: Move) -> None:
        self.pending = Pending("more", say=Say("common.anything_else"))
        out.say.append(self.pending.say)

    def _resume(self, out: Move) -> None:
        """After a detour, ask again what we were waiting for."""
        if self.task and self.pending.say:
            out.say.append(replace(self.pending.say, again=True))
        elif self.task:
            self._run(out)
        elif not self.helped and not out.say:
            self.pending = Pending("none", say=Say("common.how_help"))
            out.say.append(self.pending.say)
        else:
            self._more(out)

    # -- off the map -----------------------------------------------------------------------------

    def resume(self) -> list[Say]:
        """What to say after a live answer, so the call is back on the graph."""
        out = Move()
        self._resume(out)
        self.last = out.say
        return out.say

    def route(self, topic: str | None, details: dict[str, str], text: str = "") -> Move | None:
        """The live LLM recognized something the graph can do. Follow the graph from there, if there is something to say."""
        intent = topic if topic in self.g.intents() else None
        ents = {V.kind(self.g.slots[s]): v for s, v in details.items()
                if s in self.g.slots and (V.kind(self.g.slots[s]) == "open" or v in self.g.slots[s]["enum"])}
        out = Move()
        self._decide(out, text, [intent] if intent else ["inform"], ents)
        if not out.say:
            return None
        self.last, self.misses = out.say, 0
        return out
