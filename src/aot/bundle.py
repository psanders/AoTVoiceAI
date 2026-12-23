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

CLIP_LIMIT = 200


def clip_file(voice: str, text: str) -> str:
    return hashlib.sha256(f"{voice}\n{text}".encode()).hexdigest()[:20] + ".wav"


def expand(graph: Graph, limit: int = CLIP_LIMIT) -> tuple[dict[str, list[str]], dict[str, str]]:
    """Every sentence to record per line, and the lines that stay live with the reason."""
    clips, live = {}, {}
    for line, text in graph.lines().items():
        names = names_in(text)
        schemas = [graph.variables[n] for n in names]
        if any(V.kind(s) == "open" for s in schemas):
            live[line] = "it has an open value"
            continue
        count = 1
        for s in schemas:
            count *= len(s["enum"])
        if count > limit:
            live[line] = f"{count} combinations"
            continue
        clips[line] = [render(graph, line, dict(zip(names, c))) for c in itertools.product(*(s["enum"] for s in schemas))]
    return clips, live


def render(graph: Graph, line: str, vars: dict[str, str]) -> str:
    text = graph.lines()[line]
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

    def text(self, say: Say) -> str:
        return render(self.graph, say.line, say.vars)

    def clip(self, say: Say) -> bytes | None:
        """The recorded audio, or None when this line has to be spoken live."""
        f = self.path / "clips" / clip_file(self.voice, self.text(say))
        if not f.exists():
            return None
        with wave.open(str(f)) as w:
            return _trim(w.readframes(w.getnframes()), w.getframerate())
