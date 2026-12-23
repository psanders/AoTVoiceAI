"""Prompt in, bundle out. The LLM and the TTS do their work here, once."""

import asyncio
import json
import random
import re
import time
import wave
from collections import Counter
from collections.abc import Callable
from pathlib import Path

import anthropic
import httpx
import yaml
from pydantic import BaseModel

from . import spend, tts
from . import values as V
from .bundle import CLIP_LIMIT, clip_file, expand
from .config import Agent
from .graph import COMMON, CONTROLS, OFF_MAP, Draft, Graph, build, names_in, problems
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
- slots: one per value the caller gives. `tool` and `parameter` say where its type comes from. min_words is 1, or 2 for a name when the prompt
  asks for the full name or for first and last. When several tools take
  the same value, make one slot and share it.
- tasks: what the caller can get done. Every tool must be used. One task can't have two slots of the same kind.
- steps: fill the fields of that kind of step and leave the others as "" or [].
  - collect: slot, say (the question), invalid_say (the value is outside the allowed ones: say what is allowed and ask
    again). For a free value such as a name, invalid_say answers "that's not my name": apologize briefly and ask them
    to spell it. When the slot has min_words 2, also partial_say: the caller gave only a part of it, such as a first name.
    Ask for the rest: "And your last name?" Otherwise it is "".
  - confirm: say (the summary, as a question). It reads back every value the next tool writes down that no earlier tool has
    checked, the service included. When it comes before a tool that writes down a free value no earlier tool
    has checked, read the value back in a sentence of its own, after the first one: "So that's a {{service}} on {{day}} at
    {{time}}. The name is {{name}}. Shall I book it?"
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


TIMES = 8  # how often each moment comes up in the calls we write
WAYS = 6  # the most ways to say one thing
VARIED = 50  # the most recordings one way may need. Lines with more keep one wording


class Moment(BaseModel):
    """A point of a call where the agent speaks."""
    key: str
    note: str
    """What the reply has to do."""
    callers: list[str]
    """What a caller may just have said."""
    asks: bool | None
    """The reply must end in a question, must not, or may."""
    facts: str
    """The line it stands for."""


class Reply(BaseModel):
    id: str
    say: str


class Side(BaseModel):
    replies: list[Reply]


class Rating(BaseModel):
    number: int
    usual: int


class Verdict(BaseModel):
    key: str
    good: list[Rating]


class Verdicts(BaseModel):
    items: list[Verdict]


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


def moments(g: Graph, examples: dict[str, list[str]]) -> dict[str, Moment]:
    """Where the agent speaks. The greeting and the goodbye stay as their owner wrote them."""
    out, lines, more = {}, g.lines(), "+common.anything_else"
    alone = "Stop there, with no question and no offer: the program asks its own question right after."
    offer = "You may also offer more help, or just stop."

    def add(key, note, callers, asks, facts):
        if _count(g, facts) <= VARIED:
            out[key] = Moment(key=key, note=note, callers=callers, asks=asks, facts=facts)
    for a in g.answers:
        add(f"answer.{a}{more}", f"Answer. {offer}", examples[a], None, lines[f"answer.{a}"])
        add(f"answer.{a}", f"Answer. {alone}", examples[a], False, lines[f"answer.{a}"])
    add(f"common.welcome{more}", f"{COMMON['welcome']} {offer}", examples["thanks"], None, lines["common.welcome"])
    add(f"common.stopped{more}", f"{COMMON['stopped']} {offer}", examples["stop_task"], None, lines["common.stopped"])
    add("common.welcome", f"{COMMON['welcome']} {alone}", examples["thanks"], False, lines["common.welcome"])
    line = lines["common.how_help"]  # also said in the middle of a call, after a yes to "anything else?"
    add("common.how_help", f"{COMMON['how_help']} The call has already started, so don't greet.", examples["affirm"], True, line)
    for name, intent in (("what_change", "deny"), ("not_understood", OFF_MAP), ("give_up", OFF_MAP), ("anything_else", "inform")):
        line = lines[f"common.{name}"]
        after = " It follows straight on from your own words, so don't open with a reaction." if name == "anything_else" else ""
        add(f"common.{name}", COMMON[name] + after, examples[intent], line.endswith("?"), line)
    for t in g.tasks:
        for n in (n for n in lines if n.startswith(t + ".")):
            again = "You just answered something else. Come back to the question you were waiting on, briefly, so it follows on: "
            part = "They gave only a part, such as a first name. Ask for the rest: "
            does = again if n.endswith(".again") else part if n.endswith(".partial") else "Do what this does: "
            add(n, does + lines[n], examples[t] if n == f"{t}.0" else ["(answers you)"], lines[n].endswith("?"), lines[n])
    return out


def _count(g: Graph, text: str) -> int:
    n = 1
    for s in (g.variables[v] for v in names_in(text)):
        n *= VARIED + 1 if V.kind(s) == "open" else len(s["enum"])
    return n


def whole_calls(g: Graph, ms: dict[str, Moment], need: set[str]) -> list[list[tuple[str, str]]]:
    """Calls through the graph, as (what the caller says, line id), until the moments we need have come up often enough."""
    rng, seen, lines, more, calls = random.Random(7), Counter(), g.lines(), "+common.anything_else", []
    rare = lambda keys: min(keys, key=lambda k: (seen[k], rng.random()))
    tasks = list(g.tasks.values())
    while min(seen[k] for k in need) < TIMES and len(calls) < 25 * len(tasks):
        call: list[tuple[str, str]] = []

        def turn(key, answers=True):
            seen[key] += 1
            call.append(("" if not answers else rng.choice(ms[key].callers) if key in ms else "(answers you)", key))
        answers = [f"answer.{a}" for a in g.answers]
        if rng.random() < 0.2:
            turn("common.how_help")
        for _ in range(rng.choice([0, 1, 2, 3])):
            turn(rare([a + more for a in answers]))
        short = sorted(k for k in need if seen[k] < TIMES)
        wants = [t for t in tasks if any(k.startswith(t.name + ".") for k in short)] or tasks
        task = wants[len(calls) % len(wants)]
        for i, s in enumerate(task.steps):
            here = f"{task.name}.{i}"
            if s.kind == "call":
                said = [f"{here}.{o.outcome}" for o in s.outcomes if o.say]
                if said and (rng.random() < 0.6 or short or s.outcomes[0].then == "finish"):
                    turn(key := rare(said))
                    if f"{key}.again" in lines and (f"{key}.again" in short or rng.random() < 0.6):
                        turn(rare([*answers, "common.not_understood"]))
                        turn(f"{key}.again", False)
                continue
            turn(here)
            if s.kind == "collect" and rng.random() < 0.4:
                turn(f"{here}.invalid")
            if s.partial_say:
                turn(f"{here}.partial")
            if f"{here}.again" in short or rng.random() < 0.5:
                turn(rare([*answers, "common.welcome", "common.not_understood"]))
                turn(f"{here}.again", False)
            if s.kind == "confirm" and rng.random() < 0.4:
                turn("common.what_change")
        turn(rare([f"common.welcome{more}", f"common.stopped{more}", "common.anything_else", "common.give_up", rare([a + more for a in answers])]))
        calls.append(call)
    return calls


def usable(m: Moment, way: str) -> bool:
    """It has the same values, asks or tells as it should, and can be read out loud."""
    if m.asks is None and "?" in way and "else" not in way.split("?")[-2].split(".")[-1].lower():
        return False  # "Would you like to book one?": the graph only knows what to do with a yes to a general offer
    return (bool(way) and sorted(names_in(way)) == sorted(names_in(m.facts)) and (m.asks is None or ("?" in way) == m.asks)
            and (not m.asks or way.endswith("?")) and not re.search(r"[0-9$%&*#—\n]", way))


PLAY = """You are the voice of a phone agent, described below. You get several calls. In each, a program has decided what every
reply of yours must do. Write your side of each call, from start to end, the way a very good receptionist would really say it.

- Read the whole call first. Every reply has to sound right after what was said before it, in that call.
- Talk like a person: react to what the caller said when it is natural, and just answer when it isn't. Vary how you open and how
  long you talk. Many good replies are only a few words.
- Within a call don't use the same phrase twice: not to open, not to ask, not to offer more help. Offer more help only now and then.
- The calls are different days: don't settle on one way to do the same thing.
- Your words are recorded and played in other calls at the same point. So never mention what only this caller said, such as a
  name, a reason or a service that isn't in the note, and don't point back ("as I said", "again").
- Do all of what the note says and nothing more. Every fact in it stays. Add no other facts, offers or promises.
- An offer of more help is general ("anything else?"), never about one thing ("would you like to book one?").
- Keep each {placeholder} exactly as it is, once. Numbers as words. No symbols and no dashes."""

CHECK = """You check what a phone agent may say. For each moment you get the line that is known to be right, what the reply has
to do, and numbered replies. Return only the good ones. A reply is good when it
- tells the caller everything the line does, and nothing that isn't in the line or the prompt. Friendly words are fine, and so
  is offering more help when the note allows it.
- fits every caller at that moment, whatever they said just before, and makes sense the first time and the third time.
- asks for the same thing as the line, so the same answers fit it.
- sounds natural on the phone.
For each good one give `usual`, from 1 to 100: out of 100 calls, how likely this agent is to say it about like this here."""


async def replies(client, agent: Agent, g: Graph, examples: dict, file: Path, log: Callable) -> dict[str, list[tuple[str, int]]]:
    """How the agent would say everything, taken from whole calls. Kept in a file until the agent or the graph changes."""
    ms = moments(g, examples)
    old = json.loads(file.read_text()) if file.exists() else {}
    got = {k: v for k, v in old.items() if k in ms and v["of"] == [ms[k].note, ms[k].facts]}
    new = set(ms) - set(got)
    if not new:
        return {k: [(w, n) for w, n in v["ways"]] for k, v in got.items() if v["ways"]}
    calls, lines, said = whole_calls(g, ms, new), g.lines(), {k: Counter() for k in new}
    log(f"  {len(new)} moments are new or changed")
    log(f"  writing the agent's side of {len(calls)} calls, {sum(k in new for c in calls for _, k in c)} replies")

    usual = lambda key: got[key]["ways"][0][0] if got.get(key, {}).get("ways") else lines[key.split("+")[0]]

    def script(n: int, call) -> str:
        out = [f"CALL {n}", f"you: {agent.first_message}"]
        for i, (caller, key) in enumerate(call):
            out += [f"caller: {caller}"] * bool(caller) + [f"[{n}.{i}] {ms[key].note} The facts: {ms[key].facts}" if key in new else f"you: {usual(key)}"]
        return "\n".join(out)
    async with asyncio.TaskGroup() as tg:
        parts = [tg.create_task(ask(client, PLAY, f"{_source(agent)}\n\n" + "\n\n".join(script(n, calls[n]) for n in range(i, min(i + 8, len(calls)))) +
                                    "\n\nWrite a reply for every [number], with that number as its id.", Side, "playing calls")) for i in range(0, len(calls), 8)]
    for r in (r for p in parts for r in p.result().replies):
        n, i = map(int, r.id.strip("[]").split("."))
        key = calls[n][i][1]
        if key in new and usable(ms[key], r.say.strip()):
            said[key][r.say.strip()] += 1
    ways = {k: list(c) for k, c in said.items()}
    show = lambda k: f"{k}\nline: {ms[k].facts}\nit has to: {ms[k].note}\n" + "\n".join(f"{i}. {w}" for i, w in enumerate(ways[k]))
    keys = [k for k in ms if ways.get(k)]
    checked = await asyncio.gather(*(ask(client, CHECK, f"{_source(agent)}\n\n" + "\n\n".join(map(show, keys[i:i + 20])), Verdicts, "checking replies")
                                     for i in range(0, len(keys), 20)))
    fresh = {}
    for v in (v for c in checked for v in c.items if v.key in ways):
        good = sorted(((ways[v.key][r.number], max(1, r.usual)) for r in v.good if r.number < len(ways[v.key])), key=lambda x: -x[1])
        if good:
            fresh[v.key] = good[:min(WAYS, max(2, 200 // _count(g, ms[v.key].facts)))]
    log(f"  kept {sum(map(len, fresh.values()))} of {sum(map(len, ways.values()))}; one wording only: {sorted(new - set(fresh)) or 'none'}")
    got |= {k: {"of": [ms[k].note, ms[k].facts], "ways": fresh.get(k, [])} for k in new}
    file.write_text(json.dumps(got, indent=1))
    return {k: [(w, n) for w, n in v["ways"]] for k, v in got.items() if v["ways"]}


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
        g.replies = await replies(client, agent, g, examples, out / "replies.json", log)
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
        "ways": sum(len(g.ways(k)) for k in {**g.lines(), **g.replies}),
        "clips": len(wanted), "clips_recorded_now": new,
        "clips_per_line": {k: len(v) for k, v in clips.items() if len(v) > 1}, "live_lines": live,
        "min_prob": round(m.min_prob, 2), "min_sim": round(m.min_sim, 2),
        "megabytes": round(sum(f.stat().st_size for f in out.rglob("*") if f.is_file()) / 1e6, 1),
        "seconds": round(time.time() - t0), "usd": round(spend.total() - before, 4),
    }
    (out / "report.json").write_text(json.dumps(report, indent=2))
    return report
