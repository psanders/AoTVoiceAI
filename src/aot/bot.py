"""The two pipelines in Pipecat. The recognizer is the same in both.

compiled: transport > Ears (Flux + turn merger) > user turns > Brain (router, graph, clips) > transport
usual:    transport > Flux > user turns > Claude > Deepgram TTS > transport

Only plumbing lives here. The decisions are in the stages; see contracts.py.
"""

import argparse
import asyncio
import datetime as dt
import json
import os
import time
from dataclasses import dataclass
from pathlib import Path

import anthropic
import httpx
from loguru import logger
from pipecat.adapters.llm.schemas.function_schema import FunctionSchema
from pipecat.frames.frames import (
    DataFrame,
    EndWorkerFrame,
    FunctionCallResultProperties,
    InterruptionFrame,
    LLMContextFrame,
    OutputTransportMessageFrame,
    TTSAudioRawFrame,
    TTSSpeakFrame,
    TTSStartedFrame,
    TTSStoppedFrame,
    TTSTextFrame,
)
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineParams, PipelineWorker
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import LLMContextAggregatorPair
from pipecat.processors.frame_processor import FrameProcessor
from pipecat.services.anthropic.llm import AnthropicLLMService
from pipecat.services.deepgram.flux.stt import DeepgramFluxSTTService
from pipecat.services.deepgram.tts import DeepgramTTSService
from pipecat.utils.text.base_text_aggregator import TextType

from . import tts
from .bundle import Bundle
from .config import Agent, load_agent, load_env
from .contracts import Heard, Line, Playing, Turn, Waited
from .session import Baseline, Compiled, as_dict
from .turns import TurnMerger
from .voice import audio

EARLY = 0.6  # how sure Flux must be that the caller may be done for us to check the words
GIVE_UP_MS = 2000  # silence after an unfinished sentence, before the agent speaks anyway
KINDS = {"StartOfTurn": "start", "Update": "update", "EagerEndOfTurn": "pause", "TurnResumed": "resume", "EndOfTurn": "end"}


class Ears(DeepgramFluxSTTService):
    """Flux events to the turn merger, and its decisions back to Flux and the pipeline."""

    def __init__(self, turns: TurnMerger, session: Compiled, **kwargs):
        super().__init__(**kwargs)
        self._turns, self._session = turns, session

    async def _handle_turn_info(self, data):
        if data.get("event") not in KINDS:
            return
        h = Heard(kind=KINDS[data["event"]], text=data.get("transcript") or "", stream_turn=data.get("turn_index") or 0,
                  start_ms=round((data.get("audio_window_start") or 0) * 1000), end_ms=round((data.get("audio_window_end") or 0) * 1000),
                  timed_out=data.get("trigger") == "timeout")
        if h.kind != "update":
            self._session.note(h)
        if h.timed_out:
            logger.info(f"Waited {GIVE_UP_MS} ms for the rest of: {h.text}")
        answered = self._turns.answered(h)
        if h.kind == "update" and not answered:
            self._session.watch(as_dict(h))
        turn = self._turns.hear(h)
        if turn and turn.ended_by == "words":
            # Asking Flux to end the turn takes 0.3 s or more, so go ahead and tell it at the same time.
            await self.force_end_turn()
            await self._handle_end_of_turn(turn.text, {**data, "trigger": "manual"})
        elif turn and answered:
            await self._handle_start_of_turn(turn.text)
            await self._handle_end_of_turn(turn.text, data)
        elif not answered and h.kind != "pause" and not (h.kind == "update" and self._turns.pausing):
            await super()._handle_turn_info(data)


@dataclass
class GreetFrame(DataFrame):
    """The caller is connected."""


class Brain(FrameProcessor):
    """Takes the place of the LLM and TTS services."""

    def __init__(self, session: Compiled, turns: TurnMerger, http: httpx.AsyncClient):
        super().__init__()
        self.session, self.turns = session, turns
        self._live = lambda text: tts.stream(http, session.agent.voice, text)
        self._speaking: asyncio.Task | None = None
        self._replied_at, self._spoke_at = 0.0, 0.0

    async def process_frame(self, frame, direction):
        await super().process_frame(frame, direction)
        if isinstance(frame, InterruptionFrame):
            self._spoke_at = time.monotonic()
            await self._stop()
            await self.push_frame(frame, direction)
        elif isinstance(frame, GreetFrame):
            self._speaking = self.create_task(self._greet())
        elif isinstance(frame, LLMContextFrame):
            await self._stop()
            since = self._spoke_at - self._replied_at
            turn = self.turns.take(_last_user_text(frame.context), round(since * 1000) if self.session.last and since >= 0 else None)
            self._speaking = self.create_task(self._reply(turn))
        else:
            await self.push_frame(frame, direction)

    async def cleanup(self):
        await self._stop()
        await super().cleanup()

    async def _stop(self):
        if self._speaking and not self._speaking.done():
            await self.cancel_task(self._speaking)
        self._speaking = None

    async def _greet(self):
        await self.push_frame(TTSStartedFrame())
        await self._say(0, self.session.greeting())
        await self.push_frame(TTSStoppedFrame())

    async def _reply(self, turn: Turn):
        await self.push_frame(TTSStartedFrame())
        self._replied_at = time.monotonic()
        async for line in self.session.reply(turn):
            await self._say(turn.id, line)
        await self.push_frame(TTSStoppedFrame())
        if self.session.turns and self.session.turns[-1].end:
            await self.push_frame(EndWorkerFrame())

    async def _say(self, turn: int, line: Line):
        playing = as_dict(Playing(turn=turn, text=line.text, live=line.pcm is None, secs=line.pcm and round(len(line.pcm) / 2 / tts.RATE, 2)))
        self.session.trace.append(playing)
        # This queues behind the audio of the sentence before, so the screen changes when this one starts.
        await self.push_frame(OutputTransportMessageFrame(playing))
        await self.push_frame(TTSTextFrame(line.text, TextType.SENTENCE))
        async for pcm in audio(line, self._live):
            await self.push_frame(TTSAudioRawFrame(audio=pcm, sample_rate=tts.RATE, num_channels=1))


def _last_user_text(context: LLMContext) -> str:
    content = next((m["content"] for m in reversed(context.get_messages()) if m["role"] == "user"), "")
    return content if isinstance(content, str) else " ".join(p.get("text", "") for p in content)


def _tools(session: Baseline, llm: AnthropicLLMService) -> list[FunctionSchema]:
    async def run(params):
        await params.result_callback(session.call_tool(params.function_name, dict(params.arguments)))

    async def end_call(params):
        await params.result_callback({"result": "ok"}, properties=FunctionCallResultProperties(run_llm=False))
        await params.llm.push_frame(EndWorkerFrame())

    out = []
    for t in session.tools:
        schema = t["input_schema"]
        llm.register_function(t["name"], end_call if t["name"] == "end_call" else run)
        out.append(FunctionSchema(name=t["name"], description=t["description"], properties=schema["properties"], required=schema.get("required", [])))
    return out


def build(session: Compiled | Baseline, transport, http: httpx.AsyncClient, observers=(), idle_secs: float = 60) -> PipelineWorker:
    agent, key = session.agent, os.environ["DEEPGRAM_API_KEY"]
    flux = DeepgramFluxSTTService.Settings(model=agent.stt_model)
    if isinstance(session, Compiled):
        flux.eager_eot_threshold, flux.eot_threshold, flux.eot_timeout_ms = EARLY, 1.0, GIVE_UP_MS
        turns = TurnMerger(session.read)
        stt = Ears(turns, session, api_key=key, settings=flux)
        context, middle = LLMContext(), [Brain(session, turns, http)]
    else:
        stt = DeepgramFluxSTTService(api_key=key, settings=flux)
        llm = AnthropicLLMService(
            api_key=os.environ["ANTHROPIC_API_KEY"],
            settings=AnthropicLLMService.Settings(
                model=agent.model, system_instruction=session.system, max_tokens=400, enable_prompt_caching=True,
                thinking=AnthropicLLMService.ThinkingConfig(type="disabled"),
            ),
        )
        context = LLMContext([{"role": "user", "content": "(the call starts)"}], _tools(session, llm))
        middle = [llm, DeepgramTTSService(api_key=key, settings=DeepgramTTSService.Settings(voice=agent.voice))]
    pair = LLMContextAggregatorPair(context)
    worker = PipelineWorker(
        Pipeline([transport.input(), stt, pair.user(), *middle, transport.output(), pair.assistant()]),
        params=PipelineParams(audio_in_sample_rate=16000, audio_out_sample_rate=tts.RATE, enable_metrics=True, enable_usage_metrics=True),
        observers=list(observers), idle_timeout_secs=idle_secs,
    )
    worker.llm_context = context
    return worker


def greet(session: Compiled | Baseline):
    return GreetFrame() if isinstance(session, Compiled) else TTSSpeakFrame(session.agent.first_message)


def make_session(agent: Agent, bundle: Bundle | None, client: anthropic.AsyncAnthropic, fallback: bool = True, today: dt.date | None = None):
    return Compiled(agent, bundle, client, fallback, today) if bundle else Baseline(agent, client, today)


async def bot(runner_args):
    """One browser call."""
    from pipecat.transports.base_transport import TransportParams
    from pipecat.transports.smallwebrtc.transport import SmallWebRTCTransport
    from pipecat.workers.runner import WorkerRunner

    args = runner_args.cli_args
    agent = load_agent(args.agent)
    async with anthropic.AsyncAnthropic() as client, httpx.AsyncClient() as http:
        session = make_session(agent, None if args.usual else Bundle(Path(args.bundle)), client, not args.no_fallback)
        transport = SmallWebRTCTransport(
            webrtc_connection=runner_args.webrtc_connection,
            params=TransportParams(audio_in_enabled=True, audio_out_enabled=True),
        )
        worker = build(session, transport, http, idle_secs=120)
        if not args.usual:
            session.watch = runner_args.webrtc_connection.send_app_message

        @transport.event_handler("on_app_message")
        async def message(_transport, m, _sender):
            if not args.usual and isinstance(m, dict) and m.get("stage") == "Waited":
                session.trace.append(as_dict(Waited(turn=m["turn"], ms=m["ms"], response_ms=m["response_ms"])))

        @transport.event_handler("on_client_connected")
        async def connected(_transport, _client):
            await worker.queue_frames([greet(session)])

        @transport.event_handler("on_client_disconnected")
        async def disconnected(_transport, _client):
            await worker.cancel()

        runner = WorkerRunner(handle_sigint=False)
        await runner.add_workers(worker)
        await runner.run()
        if not args.usual:
            path = Path("runs/calls") / f"{dt.datetime.now():%m%d-%H%M%S}.jsonl"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("".join(json.dumps(x) + "\n" for x in session.trace))
            logger.info(f"Every message of this call: {path}")


def main():
    from html import escape

    from fastapi.responses import HTMLResponse
    from pipecat.runner.run import app
    from pipecat.runner.run import main as serve

    @app.get("/", include_in_schema=False)
    async def playground():
        name = load_agent(p.parse_known_args()[0].agent).name
        page = (Path(__file__).parent / "playground/index.html").read_text().replace("{{agent}}", escape(name))
        return HTMLResponse(page, headers={"Cache-Control": "no-store"})

    p = argparse.ArgumentParser(prog="aot talk")
    p.add_argument("agent", nargs="?", default="examples/dental/agent.yaml")
    p.add_argument("-b", "--bundle", default="build/dental")
    p.add_argument("--usual", action="store_true", help="talk to the usual pipeline instead: Claude and TTS on every turn")
    p.add_argument("--no-fallback", action="store_true", help="never use the LLM, even when the graph has no answer")
    load_env()
    serve(p)


if __name__ == "__main__":
    main()
