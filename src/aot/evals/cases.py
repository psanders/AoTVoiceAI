"""Test cases written by a different model than the compiler's, and saved once per set.

The phrasings the matcher was trained on are never shown here, and neither set sees the other."""

import asyncio
import json
from pathlib import Path
from typing import Literal

from pydantic import BaseModel

from ..compiler import ask
from ..config import Agent
from ..graph import OFF_MAP, Graph

WRITER = "claude-sonnet-5-6"

# Where the call is when the caller speaks: what was said before, and what the agent just asked.
CONTEXTS = {
    "start": ([], "How can I help you?"),
    "ask_day": (["I'd like to book a cleaning"], "What day works for you?"),
    "ask_time": (["I'd like to book a cleaning", "Tuesday"], "And what time would you like?"),
    "ask_name": (["I'd like to book a cleaning", "Tuesday at ten"], "What name should I put it under?"),
    "confirm": (["I'd like to book a cleaning", "Tuesday at ten", "Ana Perez"], "So that's Tuesday at ten. Shall I book it?"),
    "more": (["what's your address"], "Is there anything else I can help you with?"),
}
# What callers look like in each set. Different seeds keep the sets apart.
FLAVOR = {
    "dev": "a parent calling from the car, an older caller who rambles, a student in a hurry, a polite office worker",
    "test": "a nurse between shifts, a non-native speaker, a nervous patient, a chatty shop owner, someone very direct",
}


class Utterance(BaseModel):
    context: str
    text: str
    intents: list[str]
    also_ok: list[str]
    weekday: str
    time: str
    choice: str
    name: str


class Utterances(BaseModel):
    items: list[Utterance]


class Goal(BaseModel):
    caller: str
    goal: str
    action: Literal["book", "move", "cancel", "none"]
    name: str
    service: str
    day: str
    time: str


class Goals(BaseModel):
    items: list[Goal]


async def utterances(client, agent: Agent, g: Graph, which: str) -> list[dict]:
    listing = "\n".join(f"- {k}: {v}" for k, v in g.intents().items())
    system = "You write test sentences for a phone agent and label them with care. Write what a speech recognizer would output."

    async def one(ctx: str, n: int):
        before, asked = CONTEXTS[ctx]
        out = await ask(client, system, f"""<prompt>
{agent.system_prompt}
</prompt>

Intents:
{listing}
- {OFF_MAP}: anything the intents above can't handle, such as questions the prompt doesn't answer

The callers: {FLAVOR[which]}.
Moment of the call: "{ctx}". Said so far by the caller: {json.dumps(before)}. The agent just asked: "{asked}"

Write {n} different things callers say at this moment, as they come up in real life. Most answer the question, or open the
call with a request. Some do something else: ask a question, correct something, ask two things at once, go off topic.
Label each one:
- context: "{ctx}"
- intents: every intent in the sentence. Use inform when the caller only gives details. A yes with nothing else is affirm.
- also_ok: other intents that would be just as right, or [].
- weekday (monday to sunday), time (HH:MM, 24 hours; the clinic is open nine to five), choice (cleaning, checkup or
  whitening) and name: only values the caller gives in this sentence for the visit they want. Use "" when not given.
  Today is Monday.""", Utterances, "eval cases", "medium", WRITER)
        return [u.model_dump() for u in out.items if u.context == ctx]

    parts = await asyncio.gather(*(one(c, 50 if c == "start" else 20) for c in CONTEXTS))
    return [u for p in parts for u in p]


async def goals(client, agent: Agent, which: str, n: int) -> list[dict]:
    out = await ask(client, "You design realistic test calls for a phone agent.", f"""<prompt>
{agent.system_prompt}
</prompt>

The calendar today, a Monday:
- Maria Lopez has a cleaning on Thursday at 10:00. John Carter has a checkup on Tuesday at 14:00. Emily Stone has a
  whitening on Monday at 11:30.
- Wednesday is full. Friday is taken before 10:30. Everything else is open.

Write {n} callers for a simulation. Flavor: {FLAVOR[which]}.
Mix: about half book, the rest split between moving, canceling and only asking questions. About a third should have a twist:
change their mind halfway, ask something the prompt can't answer, want a full day or a taken time, or do two things.
- caller: who they are and how they talk, one sentence.
- goal: what they want, with every detail they need to answer the agent's questions, including what they accept instead
  when something is taken. The goal must be possible.
- action, name, service, day (lowercase) and time (HH:MM): the change that must be in the calendar when the call ends
  well. Bookings are under a new name, first and last. For move and cancel use the name of an existing visit. If the final day or time depends on what is
  offered, use "" for it. For action none, use "" everywhere.""", Goals, "eval cases", "medium", WRITER)
    return [x.model_dump() for x in out.items]


async def load(client, agent: Agent, g: Graph, which: str, kind: str) -> list[dict]:
    f = agent.path.parent / "evals" / f"{which}.{kind}.json"
    if not f.exists():
        f.parent.mkdir(exist_ok=True)
        data = await (utterances(client, agent, g, which) if kind == "understanding" else goals(client, agent, which, 16 if which == "dev" else 24))
        f.write_text(json.dumps(data, indent=1))
    return json.loads(f.read_text())
