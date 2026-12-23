"""Records one real call (agent, tool calls and live LLM) with its audio, for the playground prototype. Run from the repo root."""

import asyncio
import base64
import datetime as dt
import json
import subprocess
import tempfile
import wave
from pathlib import Path

import anthropic
import httpx
import numpy as np

from aot import tts
from aot.bundle import Bundle
from aot.config import load_agent, load_env
from aot.session import Compiled

HERE = Path(__file__).parent
CALLER = "aura-2-helena-en"
# What the caller says, and what the recognizer hears.
CALL = [
    ("Hi, I'd like to book a cleaning.",) * 2, ("Tuesday at ten.",) * 2,
    ("Do you give student discounts?",) * 2, ("Sofia Bennett.", "Safia Bennett."),
    ("No, it's Sofia. S, O, F, I, A.", "No, it's Sofia, s o f i a."), ("Yes, please.",) * 2, ("No, that's all. Thank you!", "No. That's all. Thank you."),
]


def pack(pcm: bytes) -> dict:
    """The sound as AAC, and how loud its low, middle and high tones are, 50 times a second."""
    a = np.frombuffer(pcm[: len(pcm) // 2 * 2], np.int16).astype(float) / 32768
    hop, bands = tts.RATE // 50, []
    for i in range(0, len(a) - hop, hop):
        f = np.abs(np.fft.rfft(a[i : i + hop * 2] * np.hanning(len(a[i : i + hop * 2])), hop * 2))
        bands.append([f[2:12].mean(), f[12:50].mean(), f[50:200].mean()])
    b = np.array(bands)
    b = np.clip(b / (np.percentile(b, 96, axis=0) + 1e-6), 0, 1.2)
    with tempfile.TemporaryDirectory() as d:
        with wave.open(d + "/a.wav", "wb") as w:
            w.setnchannels(1), w.setsampwidth(2), w.setframerate(tts.RATE)
            w.writeframes((a * 32767).astype(np.int16).tobytes())
        subprocess.run(["afconvert", "-f", "m4af", "-d", "aac", "-b", "48000", d + "/a.wav", d + "/a.m4a"], check=True)
        m4a = Path(d + "/a.m4a").read_bytes()
    return {"secs": round(len(a) / tts.RATE, 3), "bands": np.round(b, 2).tolist(), "src": "data:audio/mp4;base64," + base64.b64encode(m4a).decode()}


async def main():
    load_env()
    agent, bundle = load_agent("examples/dental/agent.yaml"), Bundle("build/dental")
    async with anthropic.AsyncAnthropic() as llm, httpx.AsyncClient() as http:
        s = Compiled(agent, bundle, llm, True, dt.date(2026, 12, 21))

        async def line(x):
            return {"text": x.text, "live": x.pcm is None, **pack(x.pcm or await tts.speak(http, agent.voice, x.text, "playground"))}

        out = {"greeting": await line(s.greeting()), "turns": []}
        for said, heard in CALL:
            n = len(s.trace)
            lines = [x async for x in s.reply(heard)]
            new, st = s.trace[n:], s.turns[-1]
            get = lambda k: next((m for m in new if m["stage"] == k), {})
            out["turns"].append({
                "said": said, "heard": heard, "caller": pack(await tts.speak(http, CALLER, said, "playground")),
                "intents": get("Reading")["intents"], "values": get("Reading")["values"], "llm": st.llm, "rescued": st.rescued,
                "tools": [[t, o] for t, _, o in st.calls], "think_ms": round(st.think_ms), "read_ms": round((get("Reading")["at"] - get("CallState")["at"]) * 1000),
                "lines": [await line(x) for x in lines],
            })
            print(heard, "|", out["turns"][-1]["intents"], out["turns"][-1]["tools"], "llm" if st.llm else "graph", out["turns"][-1]["think_ms"], "ms |", " / ".join(("LIVE " if x.pcm is None else "") + x.text for x in lines))
    (HERE / "call.js").write_text("window.CALL = " + json.dumps(out) + ";\n")


asyncio.run(main())
