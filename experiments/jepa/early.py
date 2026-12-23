"""Guessing before the caller finishes: how often can we act early, and how often would that be right?

Usage: early.py <data dir>
"""
import json, sys
from pathlib import Path

import numpy as np

d = Path(sys.argv[1])
t = np.load(d / "text.npz")
labels = t["labels"].tolist()
rows = json.loads((d / "test.json").read_text())
idx = np.load(d / "test.npz")["idx"]
ok = np.array([[l in set(r["intents"]) | set(r["also_ok"]) for l in labels] for r in rows])[idx]
print("share of clips where the top guess passes the bar -> how many of those are right (mean of seeds)")
for tag in ("embed", "embed.cuts", "direct", "direct.cuts"):
    for heard in ("0.25", "0.5", "0.75", "full"):
        cells = []
        for bar in (0.5, 0.7, 0.9):
            cov, acc = [], []
            for f in sorted(d.glob(f"pred.{tag}.[0-9]*.npz")):
                z = np.load(f)[heard]
                if tag.startswith("embed"):
                    z = z / np.linalg.norm(z, axis=1, keepdims=True) @ t["coef"].T + t["bias"]
                p = np.exp(z - z.max(1, keepdims=True)); p /= p.sum(1, keepdims=True)
                k, c = p.argmax(1), p.max(1) >= bar
                cov.append(c.mean()); acc.append(ok[np.arange(len(k)), k][c].mean() if c.any() else np.nan)
            cells.append(f"bar {bar}: {np.mean(cov):.2f} -> {np.nanmean(acc):.2f}")
        print(f"{tag:12s} heard {heard:5s}", "   ".join(cells))
