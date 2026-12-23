"""The TTS router alone."""

import asyncio

from aot.contracts import Line, Speech
from aot.voice import CHUNK, VoiceRouter, audio


def test_a_recording_needs_the_same_voice_and_words():
    v = VoiceRouter(lambda voice, text: b"pcm" if (voice, text) == ("ana", "Hello.") else None)
    pick = lambda voice, text: v.pick(Speech(turn=1, text=text, voice=voice)).pcm
    assert pick("ana", "Hello.") == b"pcm"
    assert pick("ana", "Hello!") is None and pick("bob", "Hello.") is None


def test_audio():
    asked = []

    async def live(text):
        asked.append(text)
        for c in (b"abc", b"d", b"ef"):
            yield c

    async def get(line):
        return [c async for c in audio(line, live)]

    clip = bytes(CHUNK + 10)
    assert [len(c) for c in asyncio.run(get(Line("x", clip)))] == [CHUNK, 10] and not asked
    got = asyncio.run(get(Line("Hi.")))
    assert b"".join(got) == b"abcdef" and all(len(c) % 2 == 0 for c in got) and asked == ["Hi."]
