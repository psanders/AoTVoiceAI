"""Sentence embeddings of the dataset's transcripts and of every Whisper transcript. Run with the project's Python.

Usage: minds_text.py <data dir>
"""
import json, sys
from pathlib import Path

import numpy as np

from aot.nlu import embed

d = Path(sys.argv[1])
say = {"text": [r["text"] for r in json.loads((d / "rows.json").read_text())], **{f.name[4:-5]: json.loads(f.read_text()) for f in sorted(d.glob("stt.*.json"))}}
np.savez(d / "emb.npz", **{k: embed([t if t.strip(" .") else "silence" for t in v]) for k, v in say.items()})
print({k: len(v) for k, v in say.items()})
