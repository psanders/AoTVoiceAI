"""Stage: a recording when we have one for the same voice and text, live speech when we don't."""

from collections.abc import AsyncIterator, Callable

from . import tts
from .contracts import Line, Speech

CHUNK = tts.RATE * 2 // 25  # 40 ms


class VoiceRouter:
    def __init__(self, clip: Callable[[str, str], bytes | None]):
        self._clip = clip

    def pick(self, s: Speech) -> Line:
        return Line(s.text, self._clip(s.voice, s.text))


async def audio(line: Line, live: Callable[[str], AsyncIterator[bytes]]) -> AsyncIterator[bytes]:
    """The line's samples in small pieces, always whole samples."""
    if line.pcm is not None:
        for i in range(0, len(line.pcm), CHUNK):
            yield line.pcm[i : i + CHUNK]
        return
    rest = b""
    async for chunk in live(line.text):
        rest += chunk
        even = len(rest) // 2 * 2
        if even:
            yield rest[:even]
        rest = rest[even:]
