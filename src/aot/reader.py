"""Stage: what a sentence means, given where the call is. The same input always gives the same answer."""

import datetime as dt
import re

from . import values as V
from .contracts import CallState, Reading
from .graph import CONTROLS, OFF_MAP, Graph

# Acting on these by mistake costs the caller something: a repeated line, a lost booking, the call.
RISKY = {"repeat", "stop_task", "goodbye", "thanks"}
# A sentence that ends in one of these is not over.
HANGING = set("""a an the my your his her their our this and but or so because cause if when that then than with for from to at on in of
by about around until after before is are was be it's i'm i i'd i'll i've we he she they could would should has had
need want like get um uh er hmm well maybe just actually also not under""".split())

# "Let me see", "hold on": the caller is thinking.
STALLING = re.compile(r"\b(let me( see| think| check| look)?|hold on|hang on|(one|just a) (sec|second|moment|minute)|make it)$")

# Not an answer, but nothing more is coming either.
UNSURE = re.compile(r"\b(not (really |actually |quite )?sure|(don't|do not) (really )?know|no idea|can't decide|up to you|you tell me)$")
FIRST_NAME = re.compile(r"\bfirst name\b")

# "Hang on, guys, quiet a sec": not for us.
ASIDE = re.compile(r"\b(hold on|hang on|(one|just a|give me a|gimme a) (sec|second|moment|minute))\b")


class Reader:
    def __init__(self, graph: Graph, matcher, today: dt.date | None = None, sure: float = 0.8):
        self.g, self.matcher, self.sure = graph, matcher, sure
        self.today = today or dt.date.today()

    def read(self, text: str, st: CallState) -> Reading:
        labels, ents = self._labels(text, st)
        filler = not ents and len(text.split()) <= 6 and set(labels) <= {OFF_MAP, "inform", "affirm", "thanks", "greet"}
        return Reading(intents=labels, values=ents, complete=self._complete(text, st, labels, ents),
                       aside=self._aside(text, labels, ents), filler=filler)

    def _only_task(self, ents: dict[str, str]) -> str | None:
        """The one task that can use everything the caller said ("a whitening tomorrow at four")."""
        if not ents.keys() - {"open"}:
            return None
        fit = [t.name for t in self.g.tasks.values()
               if ents.keys() <= {V.kind(self.g.slots[s.slot]) for s in t.steps if s.kind == "collect"}]
        return fit[0] if len(fit) == 1 else None

    def _values(self, text: str, st: CallState) -> dict[str, str]:
        """Values by kind, or by slot name for open slots."""
        t = V.normalize(text)
        want = self.g.slots.get(st.slot, {}) if st.asked == "slot" else None
        expecting = V.kind(want) if want is not None else ""
        if st.asked == "offer":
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

    def _fixed(self, text: str, st: CallState) -> str | None:
        """What a name becomes when the caller corrects or spells it."""
        asked = st.asked == "slot" and V.kind(self.g.slots[st.slot]) == "open"
        before = st.wrong or next((v for s, v in st.known.items() if V.kind(self.g.slots[s]) == "open"), "")
        if asked and (st.wrong or V.spelled(text)[0]) or before and st.asked in ("confirm", "change"):
            fixed = V.fix_name(text, before, asked)
            if st.asked == "change" and not fixed and re.fullmatch(r"\W*(the|my)?\s*name\W*", text, re.I):
                fixed = V.INVALID
            return fixed if fixed != before or asked else None
        return None

    def _labels(self, text: str, st: CallState) -> tuple[list[str], dict[str, str]]:
        ents = self._values(text, st)
        if fixed := self._fixed(text, st):
            return ["inform"], {**ents, "open": fixed}
        whole = self.matcher.match(text)
        real = lambda l: l in self.g.tasks or l in self.g.answers
        found = [whole]
        pieces = [p.strip() for p in re.split(r"[.?!;,]+\s+|[.?!;]+$|\s+(?:and|but|also|then)\s+", text) if p and p.strip()]
        if len(pieces) > 1:
            hits = [m for p in pieces if len(p.split()) > 1 and (m := self.matcher.match(p))[0] != OFF_MAP]
            sure = [m for m in hits if real(m[0]) and m[1] >= self.sure]
            if sure:
                found = sure + ([whole] if real(whole[0]) and whole[1] >= self.sure else [])
            elif whole[0] == OFF_MAP and hits and not any(real(h[0]) for h in hits):
                # A piece can't end the call or the task when the whole sentence doesn't say so.
                found = [h for h in hits if h[0] not in ("goodbye", "stop_task")] or [whole]  # "sounds good, I have to get back to work"
        found = [(l, p) for l, p in found if l not in RISKY or p >= self.sure] or [(OFF_MAP, 0.0)]
        if ents and len(text.split()) <= 3:  # "a cleaning" names a thing, it doesn't ask about it
            found = [(l, p) for l, p in found if l not in self.g.answers or p >= self.sure]
        labels = list(dict.fromkeys(l for l, p in found if not self._weak_switch(l, p, st)))
        asked = st.asked in ("confirm", "offer", "change", "more")
        topics = {l for l in labels if real(l)}
        if topics and topics <= set(st.just_answered) and text.rstrip().endswith("?") and len(text.split()) > 3:
            return [OFF_MAP], ents  # "but do you take BlueRiver specifically?": our recorded answer wasn't enough
        if asked and not set(labels) & {"affirm", "deny", "stop_task", "goodbye"}:
            # The answer often comes first: "yes book it", "no make it Tuesday".
            words = re.findall(r"[\w']+", text)
            for n in (1, 2, 3):
                l, p = self.matcher.match(" ".join(words[:n]))
                if len(words) > n and l in ("affirm", "deny") and p >= self.sure:
                    labels = [l] + [x for x in labels if x not in (OFF_MAP, "inform")]
                    break
        if st.asked in ("none", "more") and labels and set(labels) <= {"affirm", "inform"} and "affirm" in labels \
                and len(text.split()) > 3 and not (whole[0] == "affirm" and whole[1] >= self.sure):
            labels = [OFF_MAP]  # "I think that's everything for today" is no yes to "anything else?"
        if st.asked in ("confirm", "offer") and "goodbye" in labels:
            # "Yep, that's right. Hang on, buddy." is a yes, and hanging up would lose it.
            words = re.findall(r"[\w']+", text)
            if any((m := self.matcher.match(" ".join(words[:n])))[0] == "affirm" and m[1] >= self.sure for n in (1, 2, 3)):
                labels = ["affirm"]
        if st.task and "affirm" in labels and st.asked in ("confirm", "offer"):
            labels = [l for l in labels if l != st.task]  # "yes, cancel it" is a yes, not a new request
        if "open" in ents and set(labels) & (set(CONTROLS) - {"inform", "affirm"}) and not V.parse_name(text) and " " not in ents["open"]:
            del ents["open"]  # "bye" is not a name
        said = set(st.just_answered)
        if set(labels) & said and "repeat" not in labels:
            # Callers echo what they just heard: "closed weekends, I see. No, that's all."
            rest = [l for l in labels if l not in said] or [
                l for l, p in map(self.matcher.match, pieces) if p >= self.sure and l in ("deny", "goodbye", "affirm", "thanks")]
            labels = list(dict.fromkeys(rest)) or labels
        reals = [l for l in labels if real(l)]
        if reals:  # small talk around a real request
            labels = reals + [l for l in labels if l in ("affirm", "deny")]
        elif not st.task and set(labels) <= {OFF_MAP, "inform", "affirm"} and (t := self._only_task(ents)):
            labels = [t]
        elif st.task and ents:
            # A plain value is an answer, whatever the rest sounds like.
            labels = [l for l in labels if l not in (OFF_MAP, "greet", "thanks")]
        return labels or ([] if ents else [OFF_MAP]), ents

    def _complete(self, text: str, st: CallState, labels: list[str], ents: dict[str, str]) -> bool:
        """Whether the caller has said something complete, given what we just asked."""
        words = re.findall(r"[\w']+", text.lower().replace("’", "'"))
        if not words or words[-1] in HANGING and not text.rstrip().endswith("is?") or text.rstrip().endswith((",", "...", "…", "-", "—")):
            return False
        if STALLING.search(" ".join(words)):
            return False
        if self._aside(text, labels, ents):
            return False
        if UNSURE.search(" ".join(words)):
            return True
        if V.spelled(text)[0] or st.wrong and st.asked == "slot":
            return False  # nobody can tell which letter is the last one
        if st.asked == "slot" and (want := V.kind(self.g.slots[st.slot])) in ents:
            return want != "open" or " " in ents["open"] or bool(st.part or FIRST_NAME.search(" ".join(words)))  # a first name alone is often followed by the last
        if st.asked in ("none", "more") and not ents and set(labels) <= {OFF_MAP, "inform", "greet", "affirm", "repeat"} and len(words) < 4:
            return False  # "Hello?" or "Yes." opens a request here, it isn't one
        if text.rstrip().endswith("?"):
            return True
        if st.asked == "slot":  # not the answer, so only a clear request of another kind counts
            return bool(set(labels) - {OFF_MAP, "inform", "affirm", "greet", st.task or ""})
        return bool(ents or set(labels) - {OFF_MAP, "inform", "greet"}) or len(words) > 4

    def _aside(self, text: str, labels: list[str], ents: dict[str, str]) -> bool:
        asks = any(l in self.g.tasks or l in self.g.answers for l in labels)
        return bool(ASIDE.search(text.lower())) and not ents and not asks

    def _weak_switch(self, label: str, prob: float, st: CallState) -> bool:
        """Leaving a task halfway takes more certainty than starting one."""
        return bool(st.task and label in self.g.tasks and label != st.task and prob < self.sure)
