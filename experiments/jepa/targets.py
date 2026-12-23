"""The text side: target embeddings, the compiled matcher's weights, and embeddings of Whisper's transcripts if present.
Run with the project's Python. Usage: targets.py <build dir> <data dir>
"""
import json, sys
from pathlib import Path

import numpy as np

from aot.nlu import Matcher, embed

build, d = map(Path, sys.argv[1:3])
m = Matcher.load(build / "matcher.npz")
texts = lambda n: [r["text"] for r in json.loads((d / f"{n}.json").read_text())]
np.savez(d / "text.npz", train=embed(texts("train")), test=embed(texts("test")), labels=np.array(m.labels), coef=m.coef, bias=m.bias)
if (d / "test.whisper.json").exists():
    np.save(d / "whisper_text.npy", embed(json.loads((d / "test.whisper.json").read_text())))
