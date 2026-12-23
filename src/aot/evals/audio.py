"""Whole calls over real audio: a caller with another voice, in real time, through both Pipecat pipelines."""

import asyncio
import time
from statistics import median

import anthropic
import httpx
import numpy as np
from pipecat.frames.frames import BotStartedSpeakingFrame, BotStoppedSpeakingFrame, InputAudioRawFrame, MetricsFrame, OutputAudioRawFrame, TranscriptionFrame
from pipecat.metrics.metrics import LLMUsageMetricsData, TTSUsageMetricsData
from pipecat.observers.base_observer import BaseObserver
from pipecat.transports.base_input import BaseInputTransport
from pipecat.transports.base_output import BaseOutputTransport
from pipecat.transports.base_transport import BaseTransport, TransportParams
from pipecat.workers.runner import WorkerRunner

from .. import spend, tts
from ..bot import build, greet, make_session
from ..bundle import Bundle
from ..config import Agent
from .calls import MAX_TURNS, TODAY, calendar_ok, caller_says, judge

CALLER_VOICES = ["aura-2-orion-en", "aura-2-helena-en"]
IN_RATE, STEP = 16000, 0.02
QUIET = 300  # peak level under which a chunk counts as silence
AT_ONCE = 6
CALL_LIMIT = 300
PATIENCE = 6  # seconds of silence before the caller speaks again


class In(BaseInputTransport):
    """The caller's phone: always sending, speech or silence, in real time."""

    def __init__(self, params, line):
        super().__init__(params)
        self.line = line

    async def start(self, frame):
        await super().start(frame)
        await self.set_transport_ready(frame)
        self._mic = self.create_task(self._send())

    async def cleanup(self):
        if getattr(self, "_mic", None):
            await self.cancel_task(self._mic)
            self._mic = None
        await super().cleanup()

    async def _send(self):
        size, due = int(IN_RATE * STEP) * 2, time.monotonic()
        while True:
            pcm, self.line.to_send = self.line.to_send[:size], self.line.to_send[size:]
            if pcm and not self.line.to_send:
                self.line.caller_done = time.monotonic() + STEP
                self.line.spoken.set()
            await self.push_audio_frame(InputAudioRawFrame(audio=pcm.ljust(size, b"\0"), sample_rate=IN_RATE, num_channels=1))
            due += STEP
            await asyncio.sleep(max(0, due - time.monotonic()))


class Out(BaseOutputTransport):
    """The caller's ear: plays at real speed and notes when the agent is first heard."""

    def __init__(self, params, line):
        super().__init__(params)
        self.line, self._due = line, 0.0

    async def start(self, frame):
        await super().start(frame)
        await self.set_transport_ready(frame)

    async def write_frame(self, frame) -> bool:
        now = time.monotonic()
        if isinstance(frame, BotStartedSpeakingFrame):
            self.line.agent_quiet.clear()
        elif isinstance(frame, BotStoppedSpeakingFrame):
            self.line.agent_quiet.set()
        elif isinstance(frame, OutputAudioRawFrame):
            if self.line.caller_done and np.abs(np.frombuffer(frame.audio, np.int16)).max(initial=0) > QUIET:
                self.line.waits.append(max(now, self._due) - self.line.caller_done)
                self.line.caller_done = None
            self._due = max(self._due, now) + len(frame.audio) / 2 / frame.sample_rate
            await asyncio.sleep(max(0, self._due - time.monotonic()))
        return True


class PhoneLine(BaseTransport):
    def __init__(self):
        super().__init__()
        p = TransportParams(audio_in_enabled=True, audio_out_enabled=True)
        self.to_send, self.caller_done, self.waits = b"", None, []
        self.spoken, self.agent_quiet = asyncio.Event(), asyncio.Event()
        self._in, self._out = In(p, self), Out(p, self)

    async def agent_done(self):
        """Until the agent has spoken, or has stayed quiet for so long that the caller goes on."""
        while not self.agent_quiet.is_set():
            if self.caller_done and time.monotonic() - self.caller_done > PATIENCE:
                self.caller_done = None
                self.agent_quiet.set()
            await asyncio.sleep(0.05)

    def input(self):
        return self._in

    def output(self):
        return self._out


class Notes(BaseObserver):
    """What the recognizer heard, and what the usual pipeline used."""

    def __init__(self, line):
        super().__init__()
        self.line, self.stt_waits = line, []
        self.heard, self.tts_chars, self.llm_usd, self._seen = [], 0, 0.0, set()

    async def on_push_frame(self, data):
        f = data.frame
        if f.id in self._seen:
            return
        if isinstance(f, TranscriptionFrame):
            self._seen.add(f.id)
            self.heard.append(f.text)
            if self.line.caller_done:  # the recognizer has decided that the caller is done
                self.stt_waits.append(time.monotonic() - self.line.caller_done)
        elif isinstance(f, MetricsFrame):
            self._seen.add(f.id)
            for m in f.data:
                if isinstance(m, TTSUsageMetricsData):
                    self.tts_chars += m.value
                    spend.tts("audio usual", m.value)
                elif isinstance(m, LLMUsageMetricsData):
                    self.llm_usd += spend.llm("audio usual", m.model, _Usage(m.value))


class _Usage:
    def __init__(self, u):
        # Pipecat reports Anthropic's input without cached tokens in prompt_tokens.
        self.input_tokens, self.output_tokens = u.prompt_tokens, u.completion_tokens
        self.cache_read_input_tokens, self.cache_creation_input_tokens = u.cache_read_input_tokens, u.cache_creation_input_tokens


def trim(pcm: bytes) -> bytes:
    """Speech only, so that the end of the audio is the end of the words."""
    loud = np.flatnonzero(np.abs(np.frombuffer(pcm, np.int16).astype(int)) > QUIET)
    return pcm[loud[0] * 2 : (loud[-1] + 1) * 2] if len(loud) else pcm


def said_log(session, worker) -> list[tuple[str, str]]:
    if session.log:
        return session.log
    out = []
    for m in worker.llm_context.get_messages()[1:]:
        c = m.get("content")
        if m["role"] in ("user", "assistant") and isinstance(c, str) and c.strip():
            out.append(("agent" if m["role"] == "assistant" else "caller", c))
    return out


async def one(client, http, agent: Agent, bundle: Bundle | None, goal: dict, voice: str) -> dict:
    session, line, notes = make_session(agent, bundle, client, True, TODAY), PhoneLine(), None
    notes = Notes(line)
    before = {k: dict(v) for k, v in session.backend.visits.items()}
    worker = build(session, line, http, [notes])
    runner = WorkerRunner(handle_sigint=False)
    await runner.add_workers(worker)
    running = asyncio.create_task(runner.run())
    said: list[str] = []
    told: list[tuple[str, str]] = []
    start = time.monotonic()

    async def caller():
        await worker.queue_frames([greet(session)])
        for _ in range(MAX_TURNS):
            await line.agent_done()
            # The caller hears the agent, and knows what they said themselves.
            agent_said = [x for x in said_log(session, worker) if x[0] == "agent"]
            told.extend(agent_said[sum(who == "agent" for who, _ in told):])
            text = await caller_says(client, goal, told)
            hang_up = "[HANGUP]" in text
            text = text.replace("[HANGUP]", "").strip()
            if text:
                pcm = trim(await tts.speak(http, voice, text, "eval caller", IN_RATE))
                await line.agent_quiet.wait()
                said.append(text)
                told.append(("caller", text))
                line.spoken.clear()
                line.agent_quiet.clear()
                line.to_send = pcm
                await line.spoken.wait()
            if hang_up:
                await asyncio.sleep(3)
                return

    talking = asyncio.create_task(caller())
    problem = ""
    try:
        done, _ = await asyncio.wait({talking, running}, timeout=CALL_LIMIT, return_when=asyncio.FIRST_COMPLETED)
        if not done:
            problem = "timed out"
        elif running in done and not notes.heard:
            problem = "the pipeline stopped before hearing anything"
        elif talking in done and talking.exception():
            raise talking.exception()
    finally:
        talking.cancel()
        if not running.done():
            await worker.cancel()
        await asyncio.wait({running}, timeout=10)
    secs = time.monotonic() - start
    spend.stt("audio", secs)
    log = said_log(session, worker)
    v = await judge(client, agent, before, session.backend.visits, goal, log)
    cal, compiled = calendar_ok(goal, before, session.backend.visits), bundle is not None
    chars = sum(t.live_chars for t in session.turns) if compiled else notes.tts_chars
    return {
        "system": "compiled" if compiled else "usual", "goal": goal, "log": log, "said": said, "heard": notes.heard, "problem": problem,
        "waits": [round(w, 3) for w in line.waits], "stt_waits": [round(w, 3) for w in notes.stt_waits], "secs": round(secs, 1), "calendar_ok": cal,
        "success": cal and v.got_what_they_wanted, "verdict": v.model_dump(),
        "turns": len(session.turns) if compiled else len(notes.heard), "llm_turns": sum(t.llm for t in session.turns) if compiled else None,
        "llm_usd": sum(t.llm_usd for t in session.turns) if compiled else notes.llm_usd, "tts_usd": chars * spend.TTS_PER_CHAR,
        "stt_usd": secs / 60 * spend.STT_PER_MIN,
    }


def summary(rows: list[dict]) -> dict:
    n, waits = len(rows), sorted(w for r in rows for w in r["waits"])
    return {
        "calls": n, "success": round(sum(r["success"] for r in rows) / n, 3), "calendar_ok": round(sum(r["calendar_ok"] for r in rows) / n, 3),
        "calls_with_false_statements": sum(bool(r["verdict"]["false_statements"]) for r in rows),
        "natural": round(sum(r["verdict"]["natural"] for r in rows) / n, 2), "broken_or_timed_out": sum(bool(r["problem"]) for r in rows),
        "answers_timed": len(waits), "median_wait_ms": round(median(waits) * 1000) if waits else None,
        "p95_wait_ms": round(waits[int(len(waits) * 0.95)] * 1000) if waits else None,
        "median_recognizer_ms": round(median(w for r in rows for w in r["stt_waits"]) * 1000) if waits else None,
        "calls_without_llm": sum(r["llm_turns"] == 0 for r in rows), "secs_per_call": round(sum(r["secs"] for r in rows) / n, 1),
        "llm_usd_per_call": round(sum(r["llm_usd"] for r in rows) / n, 5), "tts_usd_per_call": round(sum(r["tts_usd"] for r in rows) / n, 5),
        "stt_usd_per_call": round(sum(r["stt_usd"] for r in rows) / n, 5),
    }


async def run(client: anthropic.AsyncAnthropic, agent: Agent, bundle: Bundle, goals: list[dict]) -> dict:
    from loguru import logger
    logger.remove()
    logger.add("runs/audio.log", level="WARNING", mode="w")
    gate = asyncio.Semaphore(AT_ONCE)

    async with httpx.AsyncClient() as http:
        async def guarded(i, goal, b):
            name = f"call {i} {'compiled' if b else 'usual'}"
            async with gate:
                for attempt in (1, 2):
                    # A problem in this test harness must not stop the other calls, or count against an agent.
                    task = asyncio.create_task(one(client, http, agent, b, goal, CALLER_VOICES[i % 2]))
                    await asyncio.wait({task}, timeout=CALL_LIMIT + 60)
                    if task.done() and not task.exception():
                        r = task.result()
                        print(f"{name}: {r['secs']} s {r['problem']}", flush=True)
                        return r
                    why = repr(task.exception()) if task.done() else "stuck"
                    task.cancel()
                    failures.append({"call": i, "system": name.split()[-1], "attempt": attempt, "why": why})
                    print(f"{name}: harness problem on try {attempt}: {why[:300]}", flush=True)

        failures: list[dict] = []
        rows = [r for r in await asyncio.gather(*(guarded(i, g, b) for i, g in enumerate(goals) for b in (bundle, None))) if r]
    return {"summary": {s: summary([r for r in rows if r["system"] == s]) for s in ("compiled", "usual")}, "rows": rows,
            "harness_failures": failures}
