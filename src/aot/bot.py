"""The two pipelines in Pipecat. Speech to text and turn taking are the same in both.

compiled: transport > Deepgram Flux > user turns > Brain (graph + clips) > transport
usual:    transport > Deepgram Flux > user turns > Claude > Deepgram TTS > transport
"""

import argparse
import asyncio
import datetime as dt
import os
from dataclasses import dataclass
from pathlib import Path

import anthropic
import httpx
from pipecat.adapters.llm.schemas.function_schema import FunctionSchema
from pipecat.frames.frames import (
    DataFrame,
    EndWorkerFrame,
    FunctionCallResultProperties,
    InterruptionFrame,
    LLMContextFrame,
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
from .session import Baseline, Compiled, Line

CHUNK = tts.RATE * 2 // 25  # 40 ms


@dataclass
class GreetFrame(DataFrame):
    """The caller is connected."""


class Brain(FrameProcessor):
    """Takes the place of the LLM and TTS services."""

    def __init__(self, session: Compiled, http: httpx.AsyncClient):
        super().__init__()
        self.session, self.http = session, http
        self._speaking: asyncio.Task | None = None

    async def process_frame(self, frame, direction):
        await super().process_frame(frame, direction)
        if isinstance(frame, InterruptionFrame):
            await self._stop()
            await self.push_frame(frame, direction)
        elif isinstance(frame, GreetFrame):
            self._speaking = self.create_task(self._greet())
        elif isinstance(frame, LLMContextFrame):
            await self._stop()
            self._speaking = self.create_task(self._reply(_last_user_text(frame.context)))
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
        await self._say(self.session.greeting())
        await self.push_frame(TTSStoppedFrame())

    async def _reply(self, text: str):
        await self.push_frame(TTSStartedFrame())
        async for line in self.session.reply(text):
            await self._say(line)
        await self.push_frame(TTSStoppedFrame())
        if self.session.turns[-1].end:
            await self.push_frame(EndWorkerFrame())

    async def _say(self, line: Line):
        await self.push_frame(TTSTextFrame(line.text, TextType.SENTENCE))
        if line.pcm is not None:
            for i in range(0, len(line.pcm), CHUNK):
                await self._audio(line.pcm[i : i + CHUNK])
            return
        rest = b""
        async for chunk in tts.stream(self.http, self.session.agent.voice, line.text):
            rest += chunk
            even = len(rest) // 2 * 2
            await self._audio(rest[:even])
            rest = rest[even:]

    async def _audio(self, pcm: bytes):
        if pcm:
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
    stt = DeepgramFluxSTTService(api_key=key, settings=DeepgramFluxSTTService.Settings(model=agent.stt_model))
    if isinstance(session, Compiled):
        context, middle = LLMContext(), [Brain(session, http)]
    else:
        llm = AnthropicLLMService(
            api_key=os.environ["ANTHROPIC_API_KEY"],
            settings=AnthropicLLMService.Settings(
                model=agent.model, system_instruction=session.system, max_tokens=400, enable_prompt_caching=True,
                thinking=AnthropicLLMService.ThinkingConfig(type="disabled"),
            ),
        )
        context = LLMContext([{"role": "user", "content": "(the call starts)"}], _tools(session, llm))
        middle = [llm, DeepgramTTSService(api_key=key, settings=DeepgramTTSService.Settings(voice=agent.voice))]
    turns = LLMContextAggregatorPair(context)
    worker = PipelineWorker(
        Pipeline([transport.input(), stt, turns.user(), *middle, transport.output(), turns.assistant()]),
        params=PipelineParams(audio_in_sample_rate=16000, audio_out_sample_rate=tts.RATE, enable_metrics=True, enable_usage_metrics=True),
        observers=list(observers), idle_timeout_secs=idle_secs,
    )
    worker.llm_context = context
    return worker


def greet(session: Compiled | Baseline):
    return GreetFrame() if isinstance(session, Compiled) else TTSSpeakFrame(session.agent.first_message)


def make_session(agent: Agent, bundle: Bundle | None, client: anthropic.AsyncAnthropic, fallback: bool = True, today: dt.date | None = None):
    return Compiled(agent, bundle, client, fallback, today) if bundle else Baseline(agent, client, today)


ARGS = argparse.Namespace(agent="examples/dental/agent.yaml", bundle="build/dental", usual=False, no_fallback=False)


async def bot(runner_args):
    """One browser call."""
    from pipecat.transports.base_transport import TransportParams
    from pipecat.transports.smallwebrtc.transport import SmallWebRTCTransport
    from pipecat.workers.runner import WorkerRunner

    agent = load_agent(ARGS.agent)
    async with anthropic.AsyncAnthropic() as client, httpx.AsyncClient() as http:
        session = make_session(agent, None if ARGS.usual else Bundle(Path(ARGS.bundle)), client, not ARGS.no_fallback)
        transport = SmallWebRTCTransport(
            webrtc_connection=runner_args.webrtc_connection,
            params=TransportParams(audio_in_enabled=True, audio_out_enabled=True),
        )
        worker = build(session, transport, http, idle_secs=120)

        @transport.event_handler("on_client_connected")
        async def connected(_transport, _client):
            await worker.queue_frames([greet(session)])

        @transport.event_handler("on_client_disconnected")
        async def disconnected(_transport, _client):
            await worker.cancel()

        runner = WorkerRunner(handle_sigint=False)
        await runner.add_workers(worker)
        await runner.run()


def main():
    from pipecat.runner.run import main as serve

    p = argparse.ArgumentParser(prog="aot talk")
    p.add_argument("agent", nargs="?", default=ARGS.agent)
    p.add_argument("-b", "--bundle", default=ARGS.bundle)
    p.add_argument("--usual", action="store_true", help="talk to the usual pipeline instead: Claude and TTS on every turn")
    p.add_argument("--no-fallback", action="store_true", help="never use the LLM, even when the graph has no answer")
    load_env()
    serve(p)


if __name__ == "__main__":
    # The runner parses the command line; read our own flags first, because it calls bot() without them.
    q = argparse.ArgumentParser(add_help=False)
    q.add_argument("agent", nargs="?", default=ARGS.agent)
    q.add_argument("-b", "--bundle", default=ARGS.bundle)
    q.add_argument("--usual", action="store_true")
    q.add_argument("--no-fallback", action="store_true")
    q.parse_known_args(namespace=ARGS)
    main()
