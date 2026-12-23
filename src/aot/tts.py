"""Deepgram TTS: whole clips at compile time, and a stream for live lines."""

import asyncio
import os
from collections.abc import AsyncIterator

import httpx

from . import spend

RATE = 24000
URL = "https://api.deepgram.com/v1/speak"


def _req(voice: str, rate: int = RATE) -> dict:
    return {
        "params": {"model": voice, "encoding": "linear16", "sample_rate": rate, "container": "none"},
        "headers": {"Authorization": f"Token {os.environ['DEEPGRAM_API_KEY']}"},
    }


async def speak(client: httpx.AsyncClient, voice: str, text: str, what: str = "clips", rate: int = RATE) -> bytes:
    spend.check()
    for attempt in range(4):
        try:
            r = await client.post(URL, json={"text": text}, timeout=60, **_req(voice, rate))
        except (httpx.RemoteProtocolError, httpx.ConnectError):  # an idle connection was closed, or the network blinked
            if attempt == 3:
                raise
            await asyncio.sleep(attempt)
            continue
        if r.status_code != 429 and r.status_code < 500:
            break
        await asyncio.sleep(2 ** attempt)
    r.raise_for_status()
    spend.tts(what, len(text))
    return r.content


async def stream(client: httpx.AsyncClient, voice: str, text: str, what: str = "live") -> AsyncIterator[bytes]:
    spend.check()
    for last in (False, True):
        started = False
        try:
            async with client.stream("POST", URL, json={"text": text}, timeout=30, **_req(voice)) as r:
                r.raise_for_status()
                spend.tts(what, len(text))
                async for chunk in r.aiter_bytes(RATE * 2 // 25):  # 40 ms
                    started = True
                    yield chunk
            return
        except httpx.RemoteProtocolError:  # Deepgram closed an idle connection
            if last or started:
                raise
