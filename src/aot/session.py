"""One call, in text. The bot and the evals both use this."""

import datetime as dt
import json
import re
import time
from collections.abc import AsyncIterator
from dataclasses import dataclass, field

import anthropic

from . import spend
from . import values as V
from .bundle import Bundle
from .config import Agent
from .runtime import Runtime, Say


@dataclass
class Line:
    """Something to say. `pcm` is a recorded clip; without it the text has to be spoken live."""
    text: str
    pcm: bytes | None = None


@dataclass
class TurnStats:
    heard: str
    said: list[str] = field(default_factory=list)
    calls: list = field(default_factory=list)
    llm: bool = False
    rescued: bool = False
    """The LLM found the way back to the graph instead of answering."""
    live_chars: int = 0
    llm_usd: float = 0.0
    think_ms: float = 0.0
    """Until the first words are ready to be played or spoken."""
    end: bool = False


def _sentences(buffer: str) -> tuple[list[str], str]:
    parts = re.split(r"(?<=[.!?])\s+", buffer)
    return parts[:-1], parts[-1]


FALLBACK = """

---
A program is running this call from a script and got stuck on the caller's last words. Handle that one turn. Write one of:

GO {"topic": "...", "details": {...}}
  when the caller wants something the script covers, or gave a detail it can use. The script takes over.
SAY <one short spoken sentence>
  otherwise. Use only facts from above, and if you don't know, say so. Don't ask a question and don't offer to do
  anything: the program asks its own question right after you. Plain text, numbers as words.

Topics:
TOPICS
- continue: the caller only gave details

Details you may include, only when the caller said them:
DETAILS

Write nothing before GO or SAY, and nothing after."""


class Compiled:
    """The compiled agent."""

    def __init__(self, agent: Agent, bundle: Bundle, llm: anthropic.AsyncAnthropic | None = None, fallback: bool = True,
                 today: dt.date | None = None):
        self.agent, self.bundle, self.llm = agent, bundle, llm
        self.backend = agent.backend()
        self.rt = Runtime(bundle.graph, bundle.matcher, self.backend, today)
        self.fallback = fallback and llm is not None
        self.log: list[tuple[str, str]] = []
        self.turns: list[TurnStats] = []

    def _line(self, say: Say) -> Line:
        return Line(self.bundle.text(say), self.bundle.clip(say))

    def _emit(self, st: TurnStats, line: Line, start: float) -> Line:
        if not st.said:
            st.think_ms = (time.perf_counter() - start) * 1000
        st.said.append(line.text)
        if line.pcm is None:
            st.live_chars += len(line.text)
        return line

    def greeting(self) -> Line:
        line = self._line(Say("greeting"))
        self.log.append(("agent", line.text))
        return line

    async def reply(self, text: str) -> AsyncIterator[Line]:
        start = time.perf_counter()
        st = TurnStats(heard=text)
        self.turns.append(st)
        self.log.append(("caller", text))
        try:
            t = self.rt.turn(text)
            st.calls, st.end = t.calls, t.end
            for s in t.say:
                yield self._emit(st, self._line(s), start)
            if t.off_map:
                if self.fallback:
                    async for line in self._live(st, text):
                        yield self._emit(st, line, start)
                else:
                    end = self.rt.misses >= 3
                    for s in [Say("common.give_up")] if end else [Say("common.not_understood"), *self.rt.resume()]:
                        yield self._emit(st, self._line(s), start)
                    st.end = end
        finally:
            if st.said:
                self.log.append(("agent", " ".join(st.said)))

    def _prompt(self) -> str:
        g = self.bundle.graph
        topics = "\n".join(f"- {k}: {v}" for k, v in g.intents().items() if k not in ("greet", "inform", "thanks"))
        details = "\n".join(f"- {k}: {', '.join(s['enum']) if 'enum' in s else s.get('description', 'text')}" for k, s in g.slots.items())
        return self.agent.system_prompt + FALLBACK.replace("TOPICS", topics).replace("DETAILS", details)

    async def _live(self, st: TurnStats, text: str) -> AsyncIterator[Line]:
        spend.check()
        st.llm = True
        state = {"task": self.rt.task.name if self.rt.task else None, "known": self.rt.slots,
                 "the script was asking": self.bundle.text(self.rt.pending.say) if self.rt.pending.say else None}
        talk = "\n".join(f"{who}: {what}" for who, what in self.log)
        said, buf, mode = False, "", ""
        async with self.llm.messages.stream(
            model=self.agent.model, max_tokens=300, thinking={"type": "disabled"},
            system=[{"type": "text", "text": self._prompt(), "cache_control": {"type": "ephemeral"}}],
            messages=[{"role": "user", "content": f"Today is {self.rt.today:%A}.\nScript state: {json.dumps(state)}\n\nThe call so far:\n{talk}"}],
        ) as s:
            async for chunk in s.text_stream:
                buf += chunk
                if not mode and (m := re.match(r"\s*(GO|SAY)\b\s*", buf)):
                    mode, buf = m.group(1), buf[m.end():]
                if mode == "SAY":
                    ready, buf = _sentences(buf)
                    for r in ready:
                        said = True
                        yield Line(r)
            r = await s.get_final_message()
        st.llm_usd += spend.llm("fallback", self.agent.model, r.usage)
        if mode == "SAY" and buf.strip():
            said = True
            yield Line(buf.strip())
        if mode == "GO" and (t := self._route(buf, text)):
            st.calls += t.calls
            st.end, st.rescued = t.end, True
            for x in t.say:
                yield self._line(x)
            return
        if not said:
            yield self._line(Say("common.not_understood"))
        for x in self.rt.resume():
            yield self._line(x)

    def _route(self, raw: str, heard: str):
        g = self.bundle.graph
        try:
            d = json.JSONDecoder().raw_decode(raw.strip())[0]
            topic, details = d.get("topic"), d.get("details") or {}
        except (ValueError, AttributeError):
            return None
        slots = {k: v for k, v in details.items() if k in g.slots and isinstance(v, str) and v
                 and (V.kind(g.slots[k]) == "open" or v in g.slots[k]["enum"])}
        t = self.rt.route(topic if topic in g.intents() else None, slots, heard)
        return t if t.say else None


BASELINE = """

---
This is a live phone call. Your words go straight to a speech engine: plain text, no lists or symbols, numbers as words.
Use the tools for anything about the calendar. When the caller is done, say "{goodbye}" and call end_call.
Today is {today}."""


class Baseline:
    """The usual way: the LLM on every turn, with the same prompt and tools."""

    def __init__(self, agent: Agent, llm: anthropic.AsyncAnthropic, today: dt.date | None = None):
        self.agent, self.llm, self.backend = agent, llm, agent.backend()
        self.system = agent.system_prompt + BASELINE.format(goodbye=agent.goodbye_message, today=f"{today or dt.date.today():%A}")
        self.tools = [{"name": t.name, "description": t.description, "input_schema": t.parameters} for t in agent.tools]
        self.tools.append({"name": "end_call", "description": "Hang up.", "input_schema": {"type": "object", "properties": {}}})
        self.messages: list = [{"role": "user", "content": "(the call starts)"}]
        self.log: list[tuple[str, str]] = []
        self.turns: list[TurnStats] = []

    def greeting(self) -> Line:
        self.messages.append({"role": "assistant", "content": self.agent.first_message})
        self.log.append(("agent", self.agent.first_message))
        return Line(self.agent.first_message)

    def call_tool(self, name: str, args: dict) -> dict:
        try:
            outcome, fields = getattr(self.backend, name)(**args)
            return {"result": outcome, **fields}
        except (TypeError, KeyError, ValueError, AttributeError) as e:
            return {"result": "error", "message": f"bad call: {e}"}

    async def reply(self, text: str) -> AsyncIterator[Line]:
        spend.check()
        start = time.perf_counter()
        st = TurnStats(heard=text, llm=True)
        self.turns.append(st)
        self.log.append(("caller", text))
        self.messages.append({"role": "user", "content": text})
        for _ in range(6):
            buf = ""
            async with self.llm.messages.stream(
                model=self.agent.model, max_tokens=400, thinking={"type": "disabled"}, system=self.system, tools=self.tools,
                messages=self.messages, cache_control={"type": "ephemeral"},
            ) as s:
                async for chunk in s.text_stream:
                    buf += chunk
                    ready, buf = _sentences(buf)
                    for x in ready:
                        yield self._emit(st, x, start)
                r = await s.get_final_message()
            if buf.strip():
                yield self._emit(st, buf.strip(), start)
            st.llm_usd += spend.llm("baseline", self.agent.model, r.usage)
            self.messages.append({"role": "assistant", "content": r.content or "(silence)"})
            if r.stop_reason != "tool_use":
                break
            results = []
            for b in r.content:
                if b.type != "tool_use":
                    continue
                if b.name == "end_call":
                    st.end, res = True, {"result": "ok"}
                else:
                    res = self.call_tool(b.name, b.input)
                    st.calls.append((b.name, b.input, res["result"]))
                results.append({"type": "tool_result", "tool_use_id": b.id, "content": json.dumps(res)})
            self.messages.append({"role": "user", "content": results})
            if st.end:
                break
        self.log.append(("agent", " ".join(st.said)))

    def _emit(self, st: TurnStats, text: str, start: float) -> Line:
        if not st.said:
            st.think_ms = (time.perf_counter() - start) * 1000
        st.said.append(text)
        st.live_chars += len(text)
        return Line(text)
