"""One call: the stages wired together, in text. The bot and the evals both use this."""

import datetime as dt
import json
import random
import time
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass, field

import anthropic

from . import spend
from .bundle import Bundle
from .config import Agent
from .contracts import Ask, Done, Go, Line, Message, Reading, Speech, Turn
from .fallback import LiveLLM, sentences
from .reader import Reader
from .router import Router
from .runtime import Runtime, Say
from .voice import VoiceRouter


def as_dict(m: Message) -> dict:
    return {"stage": type(m).__name__, "at": round(time.time(), 3), **m.model_dump()}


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


class Compiled:
    """The compiled agent."""

    def __init__(self, agent: Agent, bundle: Bundle, llm: anthropic.AsyncAnthropic | None = None, fallback: bool = True,
                 today: dt.date | None = None):
        self.agent, self.bundle = agent, bundle
        self.backend = agent.backend()
        self.today = today or dt.date.today()
        self.reader = Reader(bundle.graph, bundle.matcher, self.today, agent.intent_confidence)
        self.rt = Runtime(bundle.graph, self.backend)
        self.llm = LiveLLM(agent, bundle.graph, llm) if fallback and llm else None
        self.router = Router(llm=self.llm is not None)
        self.voice = VoiceRouter(bundle.clip)
        self.log: list[tuple[str, str]] = []
        self.turns: list[TurnStats] = []
        self.used: dict[str, list[str]] = {}
        """How each reply was said so far in this call."""
        self.last: list[Line] = []
        """Our last reply."""
        self.asked: tuple[str, int] = ("", 0)
        """The question we are waiting on, and how many times in a row we asked it."""
        self.trace: list[dict] = []
        """Every message between stages, to replay one stage on its own."""
        self.watch: Callable[[dict], None] = lambda m: None
        """Called with each message as it happens."""

    def note(self, m: Message) -> Message:
        self.trace.append(as_dict(m))
        self.watch(self.trace[-1])
        return m

    def read(self, text: str) -> Reading:
        return self.reader.read(text, self.rt.state())

    def _way(self, key: str) -> str:
        """One of the agent's own ways to say this. Low temperature: the usual one. High: as varied as the model was.
        It doesn't say the same thing twice while it has another way, as a model that sees the conversation wouldn't."""
        ways, used, t = self.bundle.graph.ways(key), self.used.setdefault(key, []), self.agent.temperature
        if t <= 0:
            return ways[0][0]
        if len(used) >= len(ways):
            del used[:-1]
        left = [(w, n) for w, n in ways if w not in used] or ways
        top = max(n for _, n in left)
        used.append(random.choices([w for w, _ in left], [(n / top) ** (1 / t) for _, n in left])[0])
        return used[-1]

    def _lines(self, turn: int, say: list[Say] | str) -> list[Line]:
        if isinstance(say, str):
            texts = [say]
        else:
            name = lambda s: s.line + (".again" if s.again else "")
            whole = "+".join(map(name, say))
            if self.rt.pending.say in say:
                line = self.rt.pending.say.line
                self.asked = (line, self.asked[1] + 1 if self.asked[0] == line else 1)
            groups = [(whole, {k: v for s in say for k, v in s.vars.items()})] if whole in self.bundle.graph.replies else [(name(s), s.vars) for s in say]
            texts = [t for key, vars in groups for t in self.bundle.texts(self._way(key), vars)]
        return [self.voice.pick(self.note(Speech(turn=turn, text=t, voice=self.agent.voice))) for t in texts]

    def greeting(self) -> Line:
        line = self._lines(0, [Say("greeting")])[0]
        self.log.append(("agent", line.text))
        return line

    async def reply(self, turn: Turn | str) -> AsyncIterator[Line]:
        start = time.perf_counter()
        if isinstance(turn, str):
            turn = Turn(id=len(self.turns) + 1, text=turn, ended_by="text")
        self.note(turn)
        self.note(self.rt.state())
        reading = self.note(self.read(turn.text))
        route = self.note(self.router.route(turn, reading))
        if route.lane == "again":
            for line in self.last:
                yield line
            self.note(Done(turn=turn.id, llm=False, tools=[], think_ms=0))
            return
        st = TurnStats(heard=turn.text)
        self.turns.append(st)
        self.log.append(("caller", turn.text))
        self.last = []
        try:
            async for say in self._say(turn, reading, route, st):
                lines = self._lines(turn.id, say)
                if not st.said:
                    st.think_ms = (time.perf_counter() - start) * 1000
                st.said += [x.text for x in lines]
                self.last += lines  # all of it, so that repeating a reply that was cut off still ends in its question
                for line in lines:
                    if line.pcm is None:
                        st.live_chars += len(line.text)
                    yield line
        finally:
            if st.said:
                self.log.append(("agent", " ".join(st.said)))
            self.note(Done(turn=turn.id, llm=st.llm, tools=[(name, outcome) for name, _, outcome in st.calls], think_ms=round(st.think_ms)))

    async def _say(self, turn: Turn, reading: Reading, route, st: TurnStats) -> AsyncIterator[list[Say] | str]:
        if route.lane == "quiet":
            return
        move = self.rt.take(turn.text, reading)
        st.calls, st.end = move.calls, move.end
        if move.say:
            yield move.say
        if not move.declined:
            return
        if self.note(self.router.declined()).lane == "sorry":
            st.end = self.rt.misses >= 3
            yield [Say("common.give_up")] if st.end else [Say("common.not_understood"), *self.rt.resume()]
            return
        st.llm, said = True, False
        waiting = self.rt.pending.say
        asked = self.asked[1] if self.rt.task and waiting and self.asked[0] == waiting.line else 0
        ask = self.note(Ask(today=f"{self.today:%A}", state=self.rt.state(), asking=self.bundle.text(waiting) if waiting else None, asked=asked, talk=self.log))
        async for x in self.llm.answer(ask):
            if isinstance(x, Go):
                back = self.rt.route(self.note(x).topic, x.details, turn.text)
                if back:
                    st.llm_usd = self.llm.usd
                    st.calls, st.end, st.rescued = st.calls + back.calls, back.end, True
                    if back.say:
                        yield back.say
                    return
            else:
                said = True
                yield x
        st.llm_usd = self.llm.usd
        if said and x.endswith("?"):  # it asked in its own words, for a question they heard too often
            return
        rest = [*([] if said else [Say("common.not_understood")]), *self.rt.resume()]
        if rest:
            yield rest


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
                    ready, buf = sentences(buf)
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
