"""The compiled conversation: what the caller can want, what each task needs, and every line we say."""

import re
from typing import Literal

from pydantic import BaseModel

from .config import Agent
from .values import kind

CONTROLS = {
    "affirm": "the caller says yes or agrees with what was just asked",
    "deny": "the caller says no or disagrees with what was just asked",
    "goodbye": "the caller is finished and wants to end the call",
    "thanks": "the caller only says thank you",
    "repeat": "the caller did not hear and wants the last line again",
    "stop_task": "the caller changes their mind and wants to drop what they were doing",
    "greet": "the caller only says hello, with no request yet",
    "inform": "the caller only gives a detail that was asked for, such as a day, a time, a name or a choice",
}
OFF_MAP = "off_map"
# Lines every agent needs, whatever it does.
COMMON = {
    "anything_else": "Ask if there is anything else you can help with.",
    "not_understood": "Say briefly that you did not get that. Ask nothing.",
    "give_up": "Apologize that you can't help with this on this call and end it politely.",
    "stopped": "Say that is fine, you dropped it.",
    "what_change": "The caller said no to a summary. Ask what they would like to change.",
    "how_help": "Ask how you can help.",
    "welcome": "Reply to a thank you, very short.",
}


class Assign(BaseModel):
    slot: str
    source: str


class OutcomeStep(BaseModel):
    outcome: str
    then: Literal["continue", "finish", "ask_again", "offer"]
    say: str
    slots: list[Assign]


class Step(BaseModel):
    kind: Literal["collect", "call", "confirm"]
    slot: str
    tool: str
    say: str
    invalid_say: str
    partial_say: str = ""
    arguments: list[Assign]
    outcomes: list[OutcomeStep]


class Task(BaseModel):
    name: str
    description: str
    steps: list[Step]


class Answer(BaseModel):
    name: str
    description: str
    say: str


class SlotDef(BaseModel):
    name: str
    tool: str
    parameter: str
    min_words: int = 1
    """2 when the prompt wants a full name: a first name alone is not the whole value."""


class Synonyms(BaseModel):
    value: str
    phrases: list[str]


class CommonLine(BaseModel):
    name: str
    say: str


class Draft(BaseModel):
    """What the LLM writes. Everything else in the bundle is worked out by code."""
    slots: list[SlotDef]
    tasks: list[Task]
    answers: list[Answer]
    synonyms: list[Synonyms]
    common: list[CommonLine]


class Graph(BaseModel):
    name: str
    greeting: str
    goodbye: str
    slots: dict[str, dict]
    """Slot name to the JSON schema of its value."""
    variables: dict[str, dict]
    """Everything a line may mention: slots and the fields tools return."""
    synonyms: dict[str, list[str]]
    tasks: dict[str, Task]
    answers: dict[str, Answer]
    common: dict[str, str]
    replies: dict[str, list[tuple[str, int]]] = {}
    """Ways to say it, taken from whole calls, and how usual each one is. The key is a line, or several joined with +."""

    def intents(self) -> dict[str, str]:
        return {**{t.name: t.description for t in self.tasks.values()},
                **{a.name: a.description for a in self.answers.values()}, **CONTROLS}

    def lines(self) -> dict[str, str]:
        """Every line, by id. These become clips."""
        out = {"greeting": self.greeting, "goodbye": self.goodbye, **{f"common.{k}": v for k, v in self.common.items()}}
        for a in self.answers.values():
            out[f"answer.{a.name}"] = a.say
        for t in self.tasks.values():
            for i, s in enumerate(t.steps):
                if s.kind != "call":
                    out[f"{t.name}.{i}"] = s.say
                if s.kind == "collect":
                    out[f"{t.name}.{i}.invalid"] = s.invalid_say
                if s.partial_say:
                    out[f"{t.name}.{i}.partial"] = s.partial_say
                for o in s.outcomes:
                    if o.say:
                        out[f"{t.name}.{i}.{o.outcome}"] = o.say
                    if o.then in ("ask_again", "offer"):
                        out[f"{t.name}.{i}.{o.outcome}.again"] = _question(o.say, o.then == "offer")
                if s.kind != "call":
                    out[f"{t.name}.{i}.again"] = _question(s.say)
        return out


    def ways(self, key: str) -> list[tuple[str, int]]:
        return self.replies.get(key) or [(self.lines()[key], 1)]

    def parts(self, text: str) -> list[str]:
        """A line as it is recorded. When it has an open value, only the sentence with the value is spoken live."""
        return re.split(r"(?<=[.?!])\s+", text) if any(kind(self.variables[n]) == "open" for n in names_in(text)) else [text]


def _question(text: str, offer: bool = False) -> str:
    """What is left to ask after a detour: the question, without the news before it. An offer also keeps what it offers."""
    parts = re.split(r"(?<=[.?!])\s+", text)
    i = len(parts) - 1
    while offer and i and not names_in(parts[i]):
        i -= 1
    return " ".join(parts[i:])


def names_in(text: str) -> list[str]:
    return list(dict.fromkeys(re.findall(r"{(\w+)}", text)))


def build(agent: Agent, d: Draft) -> Graph:
    fields = {f: s for t in agent.tools for o in t.outcomes.values() for f, s in o.fields.items()}
    slots = {}
    for s in d.slots:
        tool = next((t for t in agent.tools if t.name == s.tool), None)
        if tool and s.parameter in tool.params:
            slots[s.name] = tool.params[s.parameter] | ({"min_words": s.min_words} if s.min_words > 1 else {})
    choices = {v for s in slots.values() if kind(s) == "choice" for v in s["enum"]}
    return Graph(
        name=agent.name, greeting=agent.first_message, goodbye=agent.goodbye_message, slots=slots,
        variables={**fields, **slots}, synonyms={s.value: s.phrases for s in d.synonyms if s.value in choices},
        tasks={t.name: t for t in d.tasks}, answers={a.name: a for a in d.answers},
        common={c.name: c.say for c in d.common},
    )


def problems(agent: Agent, d: Draft) -> list[str]:
    """Everything that would break a call. Sent back to the LLM until it is empty."""
    out: list[str] = []
    g = build(agent, d)
    tools = {t.name: t for t in agent.tools}
    for s in d.slots:
        if s.name not in g.slots:
            out.append(f"slot {s.name}: tool {s.tool} has no parameter {s.parameter}")
    reserved = set(CONTROLS) | {OFF_MAP}
    names = [t.name for t in d.tasks] + [a.name for a in d.answers]
    out += [f"name {n} is used twice or reserved" for n in set(names) if names.count(n) > 1 or n in reserved]
    out += [f"common line {c} is missing" for c in COMMON if not g.common.get(c)]
    for c, text in g.common.items():
        if names_in(text):
            out.append(f"common line {c} can't use variables")
    for a in d.answers:
        if names_in(a.say):
            out.append(f"answer {a.name} can't use variables")
    choices = {v for s in g.slots.values() if kind(s) == "choice" for v in s["enum"]}
    out += [f"synonyms are missing for {v}" for v in choices - set(g.synonyms)]
    used = set()
    for t in d.tasks:
        known: set[str] = set()
        kinds_open = []
        if not t.steps:
            out.append(f"task {t.name} has no steps")
        for i, s in enumerate(t.steps):
            where = f"task {t.name} step {i} ({s.kind})"
            if s.kind == "collect":
                if s.slot not in g.slots:
                    out.append(f"{where}: unknown slot {s.slot}")
                    continue
                out += [f"{where}: say uses {v}, which isn't known yet" for v in names_in(s.say) if v not in known]
                if not s.say:
                    out.append(f"{where}: say is empty")
                k = kind(g.slots[s.slot])
                if not s.invalid_say:
                    out.append(f"{where}: invalid_say is empty")
                if bool(s.partial_say) != ("min_words" in g.slots[s.slot]):
                    out.append(f"{where}: partial_say is needed exactly when the slot has min_words above 1")
                out += [f"{where}: partial_say can't use variables" for _ in names_in(s.partial_say)]
                out += [f"{where}: invalid_say can't use variables" for _ in names_in(s.invalid_say)]
                if k in kinds_open:
                    out.append(f"{where}: two slots of kind {k} in one task")
                kinds_open.append(k)
                known.add(s.slot)
            elif s.kind == "confirm":
                out += [f"{where}: say uses {v}, which isn't known yet" for v in names_in(s.say) if v not in known]
                if not s.say:
                    out.append(f"{where}: say is empty")
                # A tool that already used the value has checked it. A name that is only written down can be wrong unnoticed.
                checked = {a.source for p in t.steps[:i] for a in p.arguments}
                read = re.split(r"(?<=[.?!])\s+", s.say)
                written = {a.source for p in t.steps[i:] for a in p.arguments}
                out += [f"{where}: say must read back {v}, nothing has checked it yet" for v in sorted((known & written) - checked) if v not in names_in(s.say)]
                for v in sorted(known - checked):
                    if kind(g.variables[v]) == "open" and not any(names_in(p) == [v] for p in read[1:]):
                        out.append(f"{where}: say must read back {v}, in a sentence of its own after the first one")
            else:
                if s.tool not in tools:
                    out.append(f"{where}: unknown tool {s.tool}")
                    continue
                used.add(s.tool)
                tool = tools[s.tool]
                args = {a.slot: a.source for a in s.arguments}
                for p in tool.parameters.get("required", []):
                    if p not in args:
                        out.append(f"{where}: argument {p} is missing (arguments use slot=parameter name, source=slot name)")
                    elif args[p] not in known:
                        out.append(f"{where}: argument {p} uses {args[p]}, which isn't known yet")
                have = [o.outcome for o in s.outcomes]
                if sorted(have) != sorted(tool.outcomes):
                    out.append(f"{where}: outcomes must be exactly {sorted(tool.outcomes)}, got {sorted(have)}")
                    continue
                for o in s.outcomes:
                    fields = set(tool.outcomes[o.outcome].fields)
                    out += [f"{where} outcome {o.outcome}: say uses {v}, which isn't known here"
                            for v in names_in(o.say) if v not in known | fields]
                    if o.then != "continue" and not o.say:
                        out.append(f"{where} outcome {o.outcome}: say is empty")
                    if o.then in ("ask_again", "offer") and not o.slots:
                        out.append(f"{where} outcome {o.outcome}: slots is empty")
                    for a in o.slots:
                        if a.slot not in known:
                            out.append(f"{where} outcome {o.outcome}: slot {a.slot} isn't collected before this step")
                        if o.then == "offer" and a.source not in fields:
                            out.append(f"{where} outcome {o.outcome}: offer source {a.source} is not a field of the outcome")
                for o in s.outcomes:
                    if o.then == "continue":
                        known |= set(tool.outcomes[o.outcome].fields)
                if i == len(t.steps) - 1 and any(o.then == "continue" for o in s.outcomes):
                    out.append(f"{where}: the last step can't continue, use finish")
        if t.steps and t.steps[-1].kind != "call":
            out.append(f"task {t.name}: the last step must be a call that finishes the task")
    out += [f"tool {t} is never used" for t in set(tools) - used]
    return out
