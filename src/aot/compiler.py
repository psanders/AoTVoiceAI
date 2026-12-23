"""Prompt in, bundle out. The LLM and the TTS do their work here, once."""

import asyncio
import json
import random
import re
import time
import wave
from collections.abc import Callable
from pathlib import Path

import anthropic
import httpx
import yaml
from pydantic import BaseModel

from . import spend, tts
from .bundle import CLIP_LIMIT, clip_file, expand
from .config import Agent
from .graph import COMMON, CONTROLS, OFF_MAP, Draft, Graph, build, problems
from .nlu import Matcher

MODEL = "claude-opus-5-6"

RULES = f"""You compile the prompt of a phone agent into a conversation graph. During the call no LLM runs: a small
program follows your graph and plays lines recorded in advance. What you leave out can't be said.

How the program runs a task
- It walks the steps from the first. A collect step asks for its slot, and is skipped when the caller already gave it.
  A confirm step says a summary and waits for yes. A call step runs a tool and follows one of its outcomes.
- When the caller corrects a value, every step that used it runs again by itself. Don't plan for corrections.
- Values the caller gives early ("a cleaning on Friday at two") fill their slots by themselves.

Fields
- slots: one per value the caller gives. `tool` and `parameter` say where its type comes from. When several tools take
  the same value, make one slot and share it.
- tasks: what the caller can get done. Every tool must be used. One task can't have two slots of the same kind.
- steps: fill the fields of that kind of step and leave the others as "" or [].
  - collect: slot, say (the question), invalid_say (the value is outside the allowed ones: say what is allowed and ask
    again). For a free value such as a name, invalid_say answers "that's not my name": apologize briefly and ask them
    to spell it.
  - confirm: say (the summary, as a question). When it comes before a tool that writes down a free value no earlier tool
    has checked, read the value back in a sentence of its own, after the first one: "So that's {{day}} at {{time}}. The
    name is {{name}}. Shall I book it?"
  - call: tool, arguments (slot = the parameter name, source = the slot that fills it) and outcomes, exactly the ones
    the tool declares.
- outcomes, then:
  - continue: go to the next step. say is "" unless something must be said. Not allowed in the last step.
  - finish: the task is over. say reports the result. The program then asks if there is anything else, so don't.
  - ask_again: say explains the problem and asks for new values. slots lists the slots to clear (source is ""). The
    first one is what the caller is expected to answer.
  - offer: say proposes the values the tool returned, as a yes or no question. slots maps slot to the returned field.
- answers: every fact in the prompt a caller could ask about, one answer per question. Split topics: hours and address
  are two answers. No variables. If a question needs a tool, it is a task, not an answer.
- synonyms: for every value of every choice slot, other words a caller would use for it. Not for days or times.
- common: exactly these lines. {json.dumps(COMMON)}

Lines
- They are heard on the phone. Short, warm, plain words, one question at a time, following the prompt's style.
- Write numbers and prices the way they are said. No symbols, no lists, no digits.
- {{variable}} inserts a value: a slot already collected or a field a tool returned in an earlier or this same outcome. Days are said
  "Friday", times "nine thirty", choices as their value.
- Every combination of variables in a line is recorded in advance, so use as few variables per line as you can, and
  a free value only where a confirm reads it back. A line with more than {CLIP_LIMIT} combinations can't be recorded.
- When a line reports on a value the caller gave (a full day, a taken time), say the value, not "that day". The caller
  can only notice a misheard value when it is said.
- Follow the order and the rules the prompt gives for each task.
"""


class Phrases(BaseModel):
    intent: str
    phrases: list[str]


class Examples(BaseModel):
    items: list[Phrases]


async def ask(client, system: str, prompt: str, schema, what: str, effort: str = "medium", model: str = MODEL):
    spend.check()
    for _ in range(2):
        async with client.messages.stream(
            model=model, max_tokens=64000, system=system, output_format=schema, output_config={"effort": effort},
            messages=[{"role": "user", "content": prompt}],
        ) as s:
            r = await s.get_final_message()
        spend.llm(what, model, r.usage)
        if r.stop_reason == "end_turn":
            return r.parsed_output
    raise RuntimeError(f"{what}: no usable output ({r.stop_reason})")


def _source(agent: Agent) -> str:
    tools = [t.model_dump(exclude={"operation"}) for t in agent.tools]
    return (f"<prompt>\n{agent.system_prompt}\n</prompt>\n\n<tools>\n{yaml.safe_dump(tools, sort_keys=False)}</tools>\n\n"
            f"The call opens with: {agent.first_message}\nIt closes with: {agent.goodbye_message}")


async def draft(client, agent: Agent, log: Callable, old: Draft | None = None) -> Draft:
    src = _source(agent)
    if old:  # stable names and wording keep clips, evals and logs comparable between compiles
        src += ("\n\nThis agent was compiled before. Keep its names, and keep every line that is still right word for word. "
                f"Change what breaks a rule above or no longer fits the prompt:\n{old.model_dump_json()}")
    d = await ask(client, RULES, src, Draft, "compile", "high")
    for n in range(4):
        bad = problems(agent, d)
        if not bad:
            return d
        log(f"  repair {n + 1}: {len(bad)} problems, e.g. {bad[0]}")
        d = await ask(client, RULES, f"{src}\n\nYour last graph:\n{d.model_dump_json()}\n\nIt has these problems. Return the "
                      "whole graph with them fixed:\n- " + "\n- ".join(bad), Draft, "compile", "high")
    if bad := problems(agent, d):
        raise RuntimeError("the graph is still broken:\n- " + "\n- ".join(bad))
    return d


async def phrasings(client, agent: Agent, g: Graph, per: int) -> dict[str, list[str]]:
    """How callers would say each intent. This is what the matcher learns from."""
    system = (
        "You write training sentences for the intent matcher of a phone agent. Write what real callers say, as a speech "
        "recognizer would write it down: different ages and moods, fragments, fillers, indirect requests, long rambling "
        "ones and very short ones. Vary the words, not only the details. In about a third, wrap the point in something else, as "
        "people do: a reason, an aside, a word to someone in the room, a false start. Every sentence must clearly belong to its intent "
        "and to no other intent in the list.")
    intents = {**g.intents(), OFF_MAP: (
        "anything the agent can't handle with the intents above: related questions the prompt has no answer for, requests "
        "it can't serve, chit-chat, complaints, unclear speech. Include many that share words with the other intents")}
    listing = "\n".join(f"- {k}: {v}" for k, v in intents.items())
    names = list(intents)
    groups = [names[i:i + 5] for i in range(0, len(names) - 1, 5)] + [[OFF_MAP]]

    async def one(group):
        n = per * 5 if group == [OFF_MAP] else per
        out = await ask(client, system, f"{_source(agent)}\n\nAll the intents:\n{listing}\n\nWrite {n} sentences for each of "
                        f"these: {', '.join(group)}", Examples, "phrasings", "low")
        return {i.intent: i.phrases for i in out.items if i.intent in group}

    got: dict[str, list[str]] = {}
    for part in await asyncio.gather(*(one(x) for x in groups)):
        got |= part
    if missing := set(names) - {k for k, v in got.items() if len(v) >= 5}:
        raise RuntimeError(f"no phrasings for {missing}")
    return {k: list(dict.fromkeys(v)) for k, v in got.items()}


async def record(agent: Agent, texts: list[str], folder: Path, log: Callable) -> int:
    folder.mkdir(parents=True, exist_ok=True)
    todo = [t for t in dict.fromkeys(texts) if not (folder / clip_file(agent.voice, t)).exists()]
    gate, done = asyncio.Semaphore(8), 0
    async with httpx.AsyncClient() as client:
        async def one(text):
            nonlocal done
            async with gate:
                pcm = await tts.speak(client, agent.voice, text)
            tmp = folder / (clip_file(agent.voice, text) + ".tmp")
            with wave.open(str(tmp), "wb") as w:
                w.setnchannels(1), w.setsampwidth(2), w.setframerate(tts.RATE)
                w.writeframes(pcm)
            tmp.rename(tmp.with_suffix(""))
            done += 1
            if done % 100 == 0:
                log(f"  {done}/{len(todo)} clips")
        await asyncio.gather(*(one(t) for t in todo))
    return len(todo)


def train(examples: dict[str, list[str]], out: Path) -> Matcher:
    rng, keep, held = random.Random(7), {}, {}
    for k, v in examples.items():
        v = rng.sample(v, len(v))
        n = max(1, len(v) // 5)
        held[k], keep[k] = v[:n], v[n:]
    m = Matcher.train(keep, held)
    m.save(out / "matcher.npz")
    return m


async def compile_agent(agent: Agent, out: Path, limit: int = CLIP_LIMIT, per: int = 60, reuse: bool = False,
                        log: Callable = print) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    t0, before = time.time(), spend.total()
    async with anthropic.AsyncAnthropic() as client:
        if reuse and (out / "draft.json").exists():
            log("1/4 reusing the graph")
            d = Draft.model_validate_json((out / "draft.json").read_text())
            if bad := problems(agent, d):
                raise RuntimeError("the graph is broken:\n- " + "\n- ".join(bad))
        else:
            log("1/4 writing the graph")
            f = out / "draft.json"
            d = await draft(client, agent, log, Draft.model_validate_json(f.read_text()) if f.exists() else None)
            (out / "draft.json").write_text(d.model_dump_json(indent=2))
        g = build(agent, d)
        (out / "graph.json").write_text(json.dumps({"voice": agent.voice, "graph": g.model_dump()}, indent=2))
        ex = out / "examples.json"
        if ex.exists() and (reuse or set(json.loads(ex.read_text())) == {*g.intents(), OFF_MAP}):
            log("2/4 reusing the phrasings")
            examples = json.loads(ex.read_text())
        else:
            log("2/4 writing phrasings")
            examples = await phrasings(client, agent, g, per)
            ex.write_text(json.dumps(examples, indent=1))
    # A synonym that shows up when callers say yes, no or never mind ("let me check") would be heard by mistake.
    small = " | ".join(p.lower() for c in CONTROLS for p in examples[c] if c != "inform")
    for v, words in g.synonyms.items():
        g.synonyms[v] = [w for w in words if not re.search(r"\b" + re.escape(w.lower()) + r"\b", small)]
    (out / "graph.json").write_text(json.dumps({"voice": agent.voice, "graph": g.model_dump()}, indent=2))
    log("3/4 training the matcher")
    m = train(examples, out)
    clips, live = expand(g, limit)
    texts = [t for v in clips.values() for t in v]
    log(f"4/4 recording {len(set(texts))} clips")
    new = await record(agent, texts, out / "clips", log)
    wanted = {clip_file(agent.voice, t) for t in texts}
    for f in (out / "clips").glob("*.wav"):
        if f.name not in wanted:
            f.unlink()
    report = {
        "agent": agent.name, "tasks": list(g.tasks), "answers": list(g.answers),
        "phrasings": sum(map(len, examples.values())), "lines": len(g.lines()),
        "clips": len(wanted), "clips_recorded_now": new,
        "clips_per_line": {k: len(v) for k, v in clips.items() if len(v) > 1}, "live_lines": live,
        "min_prob": round(m.min_prob, 2), "min_sim": round(m.min_sim, 2),
        "megabytes": round(sum(f.stat().st_size for f in out.rglob("*") if f.is_file()) / 1e6, 1),
        "seconds": round(time.time() - t0), "usd": round(spend.total() - before, 4),
    }
    (out / "report.json").write_text(json.dumps(report, indent=2))
    return report
