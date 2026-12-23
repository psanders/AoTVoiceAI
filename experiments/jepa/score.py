"""Intent accuracy on phrasings and voices never trained on. Same labels and same matcher for every row.

Usage: score.py <data dir>
"""
import collections, json, re, sys
from pathlib import Path

import numpy as np


def main(d):
    d = Path(d)
    t = np.load(d / "text.npz")
    labels, W, b = t["labels"].tolist(), t["coef"], t["bias"]
    rows = json.loads((d / "test.json").read_text())
    z = np.load(d / "test.npz")
    idx, voice = z["idx"], z["voice"]
    ok = [set(r["intents"]) | set(r["also_ok"]) for r in rows]
    unit = lambda v: v / np.linalg.norm(v, axis=1, keepdims=True)
    hit = lambda lab: np.array([labels[l] in ok[i] for l, i in zip(lab, idx)])

    def show(name, h, extra=""):
        # clips of one phrase are not independent, so the interval resamples phrases
        per = collections.defaultdict(list)
        for i, x in zip(idx, h):
            per[i].append(x)
        m = np.array([np.mean(v) for v in per.values()])
        bs = np.random.default_rng(0).choice(m, (4000, len(m))).mean(1)
        print(f"{name:46s} {h.mean():.3f}  [{np.quantile(bs, .025):.3f}, {np.quantile(bs, .975):.3f}] ", extra)
        return h

    text = show("perfect text -> matcher", hit((unit(t["test"]) @ W.T + b).argmax(1)[idx]))
    if (d / "whisper_text.npy").exists():
        w = unit(np.load(d / "whisper_text.npy"))
        show("whisper-tiny transcript -> matcher", hit((w @ W.T + b).argmax(1)))
    for tag in ("embed", "embed.cuts", "direct", "direct.cuts"):
        runs = sorted(d.glob(f"pred.{tag}.[0-9]*.npz"))
        if not runs:
            continue
        P = [np.load(r) for r in runs]
        for heard in sorted(P[0].files, key=lambda k: 1 if k == "full" else float(k)):
            hs, cos = [], []
            for p in P:
                v = p[heard]
                if tag.startswith("embed"):
                    v = unit(v)
                    cos.append((v * t["test"][idx]).sum(1).mean())
                    v = v @ W.T + b
                hs.append(hit(v.argmax(1)))
            h = np.mean(hs, 0)
            show(f"{tag}, heard {heard}", h, f"seeds {[round(float(x.mean()), 3) for x in hs]}" + (f" cos {np.mean(cos):.2f}" if cos else ""))
            if heard == "full":
                print("   by voice", {v: round(float(h[voice == v].mean()), 3) for v in sorted(set(voice))},
                      "by moment", {c: round(float(h[[rows[i]["context"] == c for i in idx]].mean()), 2) for c in dict.fromkeys(r["context"] for r in rows)})


if __name__ == "__main__":
    main(*sys.argv[1:])
