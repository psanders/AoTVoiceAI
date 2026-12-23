"""Follow the graph. Text in, lines and tool calls out. No LLM, no TTS, no audio here."""

import datetime as dt
import re
import time
from dataclasses import dataclass, field

from . import values as V
from .graph import CONTROLS, OFF_MAP, Graph, Step, Task, names_in

SURE = 0.8
# A sentence that ends in one of these is not over.
HANGING = set("""a an the my your his her their our this and but or so because cause if when that then than with for from to at on in of
by about around until after before is are was be it's i'm i i'd i'll i've we he she they could would should has had need want like get um uh er hmm well maybe just actually also not under""".split())

# "Let me see", "hold on": the caller is thinking.
STALLING = re.compile(r"\b(let me( see| think| check| look)?|hold on|hang on|(one|just a) (sec|second|moment|minute)|make it)$")

# "Hang on, guys, quiet a sec": not for us.
ASIDE = re.compile(r"\b(hold on|hang on|(one|just a|give me a|gimme a) (sec|second|moment|minute))\b")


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
        self.parked: tuple | None = None  # the task a quick lookup interrupted
        self.carry: dict[str, str] = {}   # what a lookup found out, for the task that follows
        self.loops = 0
        self.helped = False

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
        if "weekday" in schemas and (d := V.parse_weekday(t, schemas["weekday"]["enum"], self.today, "|".join(map(re.escape, self.g.synonyms)))):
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
        whole = self.matcher.match(text)
        real = lambda l: l in self.g.tasks or l in self.g.answers
        found = [whole]
        pieces = [p.strip() for p in re.split(r"[.?!;,]+\s+|[.?!;]+$|\s+(?:and|but|also|then)\s+", text) if p and p.strip()]
        if len(pieces) > 1:
            hits = [m for p in pieces if len(p.split()) > 1 and (m := self.matcher.match(p))[0] != OFF_MAP]
            sure = [m for m in hits if real(m[0]) and m[1] >= SURE]
            if sure:
                found = sure + ([whole] if real(whole[0]) and whole[1] >= SURE else [])
            elif whole[0] == OFF_MAP and hits and not any(real(h[0]) for h in hits):
                # A piece can't end the call or the task when the whole sentence doesn't say so.
                found = [h for h in hits if h[0] not in ("goodbye", "stop_task")] or [whole]  # "sounds good, I have to get back to work"
        if ents and len(text.split()) <= 3:  # "a cleaning" names a thing, it doesn't ask about it
            found = [(l, p) for l, p in found if l not in self.g.answers or p >= SURE]
        labels = list(dict.fromkeys(l for l, p in found if not self._weak_switch(l, p)))
        asked = self.pending.kind in ("confirm", "offer", "change", "more")
        if asked and not set(labels) & {"affirm", "deny", "stop_task", "goodbye"}:
            # The answer often comes first: "yes book it", "no make it Tuesday".
            words = re.findall(r"[\w']+", text)
            for n in (1, 2, 3):
                l, p = self.matcher.match(" ".join(words[:n]))
                if len(words) > n and l in ("affirm", "deny") and p >= SURE:
                    labels = [l] + [x for x in labels if x not in (OFF_MAP, "inform")]
                    break
        if self.task and "affirm" in labels and self.pending.kind in ("confirm", "offer"):
            labels = [l for l in labels if l != self.task.name]  # "yes, cancel it" is a yes, not a new request
        if "open" in ents and set(labels) & (set(CONTROLS) - {"inform", "affirm"}) and not V.parse_name(text) and " " not in ents["open"]:
            del ents["open"]  # "bye" is not a name
        said = {s.line.removeprefix("answer.") for s in self.last if s.line.startswith("answer.")}
        if set(labels) & said and "repeat" not in labels:
            # Callers echo what they just heard: "closed weekends, I see. No, that's all."
            rest = [l for l in labels if l not in said] or [
                l for l, p in map(self.matcher.match, pieces) if p >= SURE and l in ("deny", "goodbye", "affirm", "thanks")]
            labels = list(dict.fromkeys(rest)) or labels
        reals = [l for l in labels if real(l)]
        if reals:  # small talk around a real request
            labels = reals + [l for l in labels if l in ("affirm", "deny")]
        elif not self.task and set(labels) <= {OFF_MAP, "inform", "affirm"} and (t := self._only_task(ents)):
            labels = [t]
        elif self.task and ents:
            # A plain value is an answer, whatever the rest sounds like.
            labels = [l for l in labels if l not in (OFF_MAP, "greet", "thanks")]
        return labels or ([] if ents else [OFF_MAP]), ents

    def finished(self, text: str) -> bool:
        """Whether the caller has said something complete, given what we just asked. Changes nothing."""
        words = re.findall(r"[\w']+", text.lower().replace("’", "'"))
        if not words or words[-1] in HANGING and not text.rstrip().endswith("is?") or text.rstrip().endswith((",", "...", "…", "-", "—")):
            return False
        if STALLING.search(" ".join(words)):
            return False
        labels, ents = self.understand(text)
        if self._aside(text, labels, ents):
            return False
        if self.pending.kind == "slot" and (want := V.kind(self.g.slots[self.pending.slot])) in ents:
            return want != "open" or " " in ents["open"]  # a first name alone is often followed by the last
        if self.pending.kind in ("none", "more") and not ents and set(labels) <= {OFF_MAP, "inform", "greet", "affirm", "repeat"} and len(words) < 4:
            return False  # "Hello?" or "Yes." opens a request here, it isn't one
        if text.rstrip().endswith("?"):
            return True
        if self.pending.kind == "slot":  # not the answer, so only a clear request of another kind counts
            return bool(set(labels) - {OFF_MAP, "inform", "affirm", "greet", self.task.name if self.task else ""})
        return bool(ents or set(labels) - {OFF_MAP, "inform", "greet"}) or len(words) > 4

    def _aside(self, text: str, labels: list[str], ents: dict[str, str]) -> bool:
        asks = any(l in self.g.tasks or l in self.g.answers for l in labels)
        return bool(ASIDE.search(text.lower())) and not ents and not asks

    def adds_nothing(self, text: str) -> bool:
        """Whether these words only round off what the caller just said: "yes" ... "please do"."""
        labels, ents = self.understand(text)
        return not ents and len(text.split()) <= 6 and set(labels) <= {OFF_MAP, "inform", "affirm", "thanks", "greet"}

    def _weak_switch(self, label: str, prob: float) -> bool:
        """Leaving a task halfway takes more certainty than starting one."""
        return bool(self.task and label in self.g.tasks and label != self.task.name and prob < SURE)

    # -- one turn --------------------------------------------------------------------------------

    def turn(self, text: str) -> Turn:
        start = time.perf_counter()
        labels, ents = self.understand(text)
        out = Turn(heard=text, intents=labels, slots=dict(ents))
        if self._aside(text, labels, ents):
            out.ms = (time.perf_counter() - start) * 1000
            return out  # stay quiet, they'll be back
        self._decide(out, labels, ents)
        # Saying the same thing over and over means we are not getting it.
        self.loops = self.loops + 1 if out.say and out.say == self.last and "repeat" not in labels else 0
        if self.loops >= (1 if out.calls else 2):
            out.off_map, out.say = True, []
        if out.off_map:
            self.misses += 1
        else:
            self.misses = 0
            self.last = out.say or self.last
            self.helped = self.helped or bool(out.calls) or any(s.line.startswith("answer.") for s in out.say)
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
        if has("deny") and not has("goodbye") and not has("thanks") and p.kind in ("more", "none") and len(out.heard.split()) > 8:
            out.off_map = True  # "no, I was asking about parking": don't hang up on them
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
            out.say.append(p.say if self.task and p.say else Say("common.how_help"))
            return
        out.off_map = True

    # -- the graph -------------------------------------------------------------------------------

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
        self.carry = {}
        self.task, self.fields, self.done = new, {}, {}
        self.slots = {s: v for s, v in keep.items() if s in wanted or V.kind(self.g.slots[s]) == "open"}
        self.pending = Pending("none")

    def _reset(self) -> None:
        self.slots = self._open_slots()
        self.task, self.fields, self.done, self.parked = None, {}, {}, None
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
            if self.slots.get(slot) != value:  # saying it again changes nothing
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
            learned, lookup = dict(self.slots), self._is_lookup(self.task)
            if self.parked:
                self.task, self.slots, self.fields, self.done, self.pending = self.parked
                self.parked = None
                mine = {x.slot for x in self.task.steps if x.kind == "collect"}
                self.slots |= {k: v for k, v in learned.items() if k in mine}
                self._run(out)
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

    def _more(self, out: Turn) -> None:
        self.pending = Pending("more", say=Say("common.anything_else"))
        out.say.append(self.pending.say)

    def _resume(self, out: Turn) -> None:
        """After a detour, ask again what we were waiting for."""
        if self.task and self.pending.say:
            out.say.append(self.pending.say)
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
