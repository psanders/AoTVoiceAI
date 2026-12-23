"""Send a recording to the service at the speed of a phone call and print what comes back.

Usage: call.py <file: raw 8 kHz mu-law> [ws://127.0.0.1:8765]
"""
import asyncio, json, sys, time
from pathlib import Path

from websockets.asyncio.client import connect


async def main(file, url="ws://127.0.0.1:8765"):
    audio = Path(file).read_bytes()
    async with connect(url) as ws:
        await ws.send(json.dumps({"type": "start", "encoding": "mulaw", "sample_rate": 8000}))
        t0 = time.perf_counter()

        async def show():
            async for m in ws:
                e = json.loads(m)
                if e["type"] != "ready":
                    print(f"{time.perf_counter() - t0:6.2f} s ", e, flush=True)

        reader = asyncio.create_task(show())
        for i in range(0, len(audio), 160):  # 20 ms, one RTP packet's worth
            await ws.send(audio[i: i + 160])
            await asyncio.sleep(max(0, t0 + (i + 160) / 8000 - time.perf_counter()))
        await asyncio.sleep(0.5)
        reader.cancel()


asyncio.run(main(*sys.argv[1:]))
