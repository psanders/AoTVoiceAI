"""Does the latent keep the value (which weekday), or only the intent?

Usage: value.py <data dir> <seed>
"""
import json, sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression

import predictor as P

d, seed = Path(sys.argv[1]), int(sys.argv[2])
said = json.loads((d / "weekday.json").read_text())
names = sorted(set(said["train"]))
y = np.array([names.index(v) for v in said["train"]])
gold = np.array([names.index(v) for v in said["test"]])
t = np.load(d / "text.npz")
idx, _, feats, _ = P.load(d, "train")
ti, _, tf, _ = P.load(d, "test")
g = gold[ti]; day = g != names.index("none")


def show(name, got):
    print(f"{name:44s} right day {np.mean(got[day] == g[day]):.3f} of {day.sum()} clips   made-up day {np.mean(got[~day] != names.index('none')):.3f}", flush=True)


if seed == 0:
    lr = LogisticRegression(C=20, max_iter=3000, class_weight="balanced").fit(t["train"], y)
    show("perfect text embedding -> weekday", lr.predict(t["test"])[ti])
    v = np.load(d / "pred.embed.0.npz")["full"]
    show("predicted embedding -> weekday", lr.predict(v / np.linalg.norm(v, axis=1, keepdims=True)))
    show("whisper-tiny transcript + rules", np.array([names.index(w) for w in said["whisper"]]))
net = P.fit("direct", feats, idx, t["train"], y, len(names), seed)
show(f"audio -> weekday head (seed {seed})", P.predict(net, tf).argmax(1))
