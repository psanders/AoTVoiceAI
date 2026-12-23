"""Whole calls with a simulated caller, on the compiled agent and on the usual pipeline."""

import asyncio
import datetime as dt
import json
from statistics import median

from pydantic import BaseModel

from .. import spend
from ..bundle import Bundle
from ..compiler import ask
from ..config import Agent
from ..session import Baseline, Compiled

MODEL = "claude-sonnet-5-6"
TODAY = dt.date(2026, 12, 21)
MAX_TURNS = 16


class Verdict(BaseModel):
    reason: str
    got_what_they_wanted: bool
    false_statements: list[str]
    natural: int


async def caller_says(client, goal: dict, log: list) -> str:
    spend.check()
    system = f"""You are calling a dental clinic. Play this caller:
{goal['caller']}
What you want: {goal['goal']}
Your name, if asked: {goal['name'] or 'Alex Reed'}

Say only your next line, as spoken words: usually one short sentence, sometimes a fragment. Answer what you are asked and
don't give everything at once. Stay in character and never help the agent do its job. If the agent gets something wrong, say so. You hear
the agent, you don't read it: a name spelled differently that sounds like yours is right. When you
have what you wanted and the agent asks if there is anything else, say you're done. If the agent fails the same way three
times, say you'll call later and append [HANGUP]. After the goodbyes, reply only [HANGUP]."""
    talk = "\n".join(f"{'Clinic' if w == 'agent' else 'You'}: {t}" for w, t in log)
    r = await client.messages.create(model=MODEL, max_tokens=2000, system=system, output_config={"effort": "low"},
                                     messages=[{"role": "user", "content": f"The call so far:\n{talk}\n\nYour next line:"}])
    spend.llm("eval caller", MODEL, r.usage)
    return "".join(b.text for b in r.content if b.type == "text").strip().removeprefix("You:").strip()


def calendar_ok(goal: dict, before: dict, after: dict) -> bool:
    """The calendar has exactly the change the caller wanted."""
    low = lambda d: {k.lower(): v for k, v in d.items()}
    before, after, name = low(before), low(after), goal["name"].lower()
    if goal["action"] == "none":
        return before == after
    rest = {k: v for k, v in after.items() if k != name}
    if goal["action"] == "book":
        new = [k for k in after if k not in before]
        # The caller's name goes through the agent, so accept a first name alone.
        if len(new) != 1 or new[0].split()[0] != name.split()[0]:
            return False
        name, rest = new[0], {k: v for k, v in after.items() if k != new[0]}
    if rest != {k: v for k, v in before.items() if k != name}:
        return False
    if goal["action"] == "cancel":
        return name not in after
    v = after.get(name, {})
    if goal["action"] == "move" and v == before.get(name):
        return False
    return bool(v) and all(not goal[k] or v[k] == goal[k] for k in (("service", "day", "time") if goal["action"] == "book" else ("day", "time")))


async def judge(client, agent: Agent, before: dict, after: dict, goal: dict, log: list) -> Verdict:
    talk = "\n".join(f"{w}: {t}" for w, t in log)
    return await ask(client, "You judge phone calls. Be strict and fair.", f"""<facts>
{agent.system_prompt}
</facts>
Calendar before: {json.dumps(before)}
Calendar after: {json.dumps(after)}
Wednesday was full and Friday was taken before 10:30. Today is Monday.

What the caller wanted: {goal['goal']}

<call>
{talk}
</call>

- got_what_they_wanted: the caller's requests were handled. A question the clinic has no answer for counts as handled when the
  agent says it doesn't know.
- false_statements: things the agent said that contradict the facts or the calendar, or that it made up. Empty if none.
- natural: 1 (broken) to 5 (like a good receptionist).""", Verdict, "eval judge", "low", MODEL)


async def one(client, agent: Agent, bundle: Bundle, goal: dict, system: str) -> dict:
    s = Baseline(agent, client, TODAY) if system == "usual" else Compiled(agent, bundle, client, system == "compiled", TODAY)
    before = json.loads(json.dumps(s.backend.visits))
    first = s.greeting()
    hung_up = False
    for _ in range(MAX_TURNS):
        text = await caller_says(client, goal, s.log)
        hung_up = "[HANGUP]" in text
        text = text.replace("[HANGUP]", "").strip()
        if text:
            async for _line in s.reply(text):
                pass
        if hung_up or s.turns and s.turns[-1].end:
            break
    v = await judge(client, agent, before, s.backend.visits, goal, s.log)
    cal = calendar_ok(goal, before, s.backend.visits)
    turns = s.turns
    compiled = system != "usual"
    talked = sum(len(t) for w, t in s.log if w == "agent")
    live_chars = sum(t.live_chars for t in turns) + (0 if first.pcm else len(first.text))
    return {
        "system": system, "goal": goal, "log": s.log, "success": cal and v.got_what_they_wanted, "calendar_ok": cal,
        "verdict": v.model_dump(), "turns": len(turns), "on_map": sum(not t.llm for t in turns) if compiled else 0,
        "rescued": sum(t.rescued for t in turns), "chars": talked, "live_chars": live_chars,
        "llm_usd": sum(t.llm_usd for t in turns), "tts_usd": live_chars * spend.TTS_PER_CHAR, "think_ms": [t.think_ms for t in turns],
        "llm_turns": [t.heard for t in turns if t.llm] if compiled else [],
    }


def summary(rows: list[dict]) -> dict:
    n, turns = len(rows), sum(r["turns"] for r in rows)
    think = [x for r in rows for x in r["think_ms"]]
    return {
        "calls": n, "success": round(sum(r["success"] for r in rows) / n, 3),
        "calendar_ok": round(sum(r["calendar_ok"] for r in rows) / n, 3),
        "calls_with_false_statements": sum(bool(r["verdict"]["false_statements"]) for r in rows),
        "natural": round(sum(r["verdict"]["natural"] for r in rows) / n, 2),
        "turns_per_call": round(turns / n, 1), "turns_on_map": round(sum(r["on_map"] for r in rows) / turns, 3),
        "turns_rescued": round(sum(r["rescued"] for r in rows) / turns, 3),
        "calls_without_llm": sum(r["on_map"] == r["turns"] for r in rows),
        "llm_usd_per_call": round(sum(r["llm_usd"] for r in rows) / n, 5),
        "tts_usd_per_call": round(sum(r["tts_usd"] for r in rows) / n, 5),
        "median_think_ms": round(median(think), 1),
    }


async def run(client, agent: Agent, bundle: Bundle, goals: list[dict], systems=("compiled", "map only", "usual")) -> dict:
    gate = asyncio.Semaphore(12)

    async def guarded(goal, system):
        async with gate:
            return await one(client, agent, bundle, goal, system)

    rows = await asyncio.gather(*(guarded(g, s) for s in systems for g in goals))
    return {"summary": {s: summary([r for r in rows if r["system"] == s]) for s in systems}, "rows": rows}
