"""A WebSocket around one Session per call.

First message, JSON: {"type": "start", "encoding": "mulaw" | "alaw" | "pcm16", "sample_rate": 8000, "state": "..."}
Then binary messages with raw audio, any size. {"type": "state", "state": "..."} says where the conversation is now.
{"type": "stop"} ends the call. Events come back as JSON, one per message.
"""

import argparse
import asyncio
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from websockets.asyncio.server import serve
from websockets.exceptions import ConnectionClosed

from .audio import ENCODINGS, RATE
from .engine import Agent, Model, Session


async def call(ws, model: Model, agent: Agent, pool: ThreadPoolExecutor) -> None:
    async def fail(why: str) -> None:
        await ws.send(json.dumps({"type": "error", "message": why}))
        await ws.close(1008)

    s = None
    loop = asyncio.get_running_loop()
    try:
        async for m in ws:
            if isinstance(m, bytes):
                if s is None:
                    return await fail("send a start message before audio")
                for e in await loop.run_in_executor(pool, s.feed, m):
                    await ws.send(json.dumps(e))
                continue
            try:
                m = json.loads(m)
                kind = m["type"]
            except (ValueError, KeyError, TypeError):
                return await fail("text messages must be JSON objects with a type")
            if kind == "start":
                if m.get("encoding", "mulaw") not in ENCODINGS:
                    return await fail(f"encoding must be one of {', '.join(ENCODINGS)}")
                if m.get("sample_rate", RATE) != RATE:
                    return await fail(f"sample_rate must be {RATE}")
                s = Session(model, agent, m.get("encoding", "mulaw"), str(m.get("state", "*")))
                await ws.send(json.dumps({"type": "ready", "intents": agent.labels}))
            elif kind == "state" and s:
                s.state = str(m.get("state", "*"))
            elif kind == "stop":
                return
            else:
                return await fail(f"unexpected message {kind!r}")
    except ConnectionClosed:
        pass


async def run(model: Model, agent: Agent, host: str, port: int, workers: int) -> None:
    pool = ThreadPoolExecutor(workers)
    async with serve(lambda ws: call(ws, model, agent, pool), host, port, max_size=2 ** 20):
        print(f"listening on ws://{host}:{port}", flush=True)
        await asyncio.Future()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("model", type=Path, help="folder with model.onnx and front.npz")
    p.add_argument("agent", type=Path, help="folder with intents.npz and actions.json")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()
    try:
        asyncio.run(run(Model(a.model), Agent(a.agent), a.host, a.port, a.workers))
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
