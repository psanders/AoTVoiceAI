"""A compiled agent on disk: graph.json, matcher.npz, clips/ and report.json."""

import hashlib
import itertools
import json
import wave
from pathlib import Path

import numpy as np

from . import values as V
from .graph import Graph, names_in
from .nlu import Matcher
from .runtime import Say

CLIP_LIMIT = 250


def clip_file(voice: str, text: str) -> str:
    return hashlib.sha256(f"{voice}\n{text}".encode()).hexdigest()[:20] + ".wav"


def expand(graph: Graph, limit: int = CLIP_LIMIT) -> tuple[dict[str, list[str]], dict[str, str]]:
    """Every sentence to record per line, and the lines that stay live with the reason."""
    clips, live = {}, {}
    texts = [*graph.lines().items(), *((k, w) for k, ways in graph.replies.items() for w, _ in ways)]
    for line, text in ((k, p) for k, w in dict.fromkeys(texts) for p in graph.parts(w)):
        names = names_in(text)
        schemas = [graph.variables[n] for n in names]
        if any(V.kind(s) == "open" for s in schemas):
            live[line] = f"open value: {text}"
            continue
        count = 1
        for s in schemas:
            count *= len(s["enum"])
        if count > limit:
            live[line] = f"{count} combinations"
            continue
        clips.setdefault(line, []).extend(
            render(graph, text, dict(zip(names, c))) for c in itertools.product(*(s["enum"] for s in schemas)))
    return clips, live


def render(graph: Graph, text: str, vars: dict[str, str]) -> str:
    for n in names_in(text):
        text = text.replace("{" + n + "}", V.spoken(graph.variables[n], vars[n]))
    return text[:1].upper() + text[1:]


def _trim(pcm: bytes, rate: int, quiet: int = 300) -> bytes:
    """Drop the silence before the first word. Clips start with 0.1 to 0.5 s of it, and the caller would wait through it."""
    loud = np.flatnonzero(np.abs(np.frombuffer(pcm, np.int16).astype(int)) > quiet)
    return pcm[max(0, loud[0] - rate // 50) * 2 :] if len(loud) else pcm


class Bundle:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        d = json.loads((self.path / "graph.json").read_text())
        self.graph, self.voice = Graph.model_validate(d["graph"]), d["voice"]
        self.matcher = Matcher.load(self.path / "matcher.npz")

    def texts(self, text: str, vars: dict[str, str]) -> list[str]:
        """What to say, in the pieces it was recorded in."""
        return [render(self.graph, p, vars) for p in self.graph.parts(text)]

    def text(self, say: Say) -> str:
        return " ".join(self.texts(self.graph.lines()[say.line], say.vars))

    def clip(self, voice: str, text: str) -> bytes | None:
        """The recording of these words in this voice, if there is one."""
        f = self.path / "clips" / clip_file(voice, text)
        if not f.exists():
            return None
        with wave.open(str(f)) as w:
            return _trim(w.readframes(w.getnframes()), w.getframerate())
