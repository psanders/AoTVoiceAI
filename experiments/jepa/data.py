"""Speak every phrasing with the Mac's own voices, at phone quality. Costs nothing and sends nothing out.

Usage: data.py <examples.json> <dev.understanding.json> <out dir>
"""
import json, random, subprocess, sys, warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from scipy.io import wavfile

warnings.filterwarnings("ignore")
RATE, BATCH = 8000, 20
TRAIN = ["Samantha", "Daniel", "Karen", "Rishi", "Kathy", "Eddy (English (US))", "Flo (English (UK))", "Reed (English (US))", "Shelley (English (UK))"]
TEST = ["Tara", "Moira", "Tessa"]  # voices and accents (Indian, Irish, South African) never trained on
PER_PHRASE = 3


def split(x: np.ndarray) -> list[np.ndarray]:
    """Cut on pauses of 1.2 seconds or more."""
    w = RATE // 100
    loud = np.abs(x[: len(x) // w * w].astype(np.int32)).reshape(-1, w).max(1) > 150
    on, out, start, last = np.flatnonzero(loud), [], None, None
    for i in on:
        if start is None:
            start = i
        elif i - last > 120:
            out.append((start, last))
            start = i
        last = i
    out.append((start, last))
    return [x[max(0, a - 10) * w: (b + 10) * w] for a, b in out]


def say(job):
    voice, rows, wav = job
    text = " [[slnc 1500]] ".join(t.replace("[", "").replace("]", "").strip(" .") + "." for _, t in rows)
    subprocess.run(["say", "-v", voice, "-o", str(wav), f"--data-format=LEI16@{RATE}", text], check=True)
    clips = split(wavfile.read(wav)[1])
    wav.unlink()
    return [(i, voice, c) for (i, _), c in zip(rows, clips)] if len(clips) == len(rows) else []


def main(examples, dev, out):
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(7)
    ex = json.loads(Path(examples).read_text())
    train = [{"text": t, "intent": k} for k, v in ex.items() for t in v]
    test = [{k: u[k] for k in ("text", "context", "intents", "also_ok", "weekday", "time", "choice", "name")} for u in json.loads(Path(dev).read_text())]
    for name, rows, voices, per in (("train", train, TRAIN, PER_PHRASE), ("test", test, TEST, len(TEST))):
        todo = {v: [] for v in voices}
        for i, r in enumerate(rows):
            for v in rng.sample(voices, per):
                todo[v].append((i, r["text"]))
        jobs = [(v, rs[a: a + BATCH], out / f"{name}-{j}-{a}.wav") for j, (v, rs) in enumerate(todo.items()) for a in range(0, len(rs), BATCH)]
        with ThreadPoolExecutor(5) as p:
            got = list(p.map(say, jobs))
        # a batch that split wrong is spoken again one sentence at a time
        again = [(j[0], [r], j[2].with_suffix(f".{n}.wav")) for j, g in zip(jobs, got) if not g for n, r in enumerate(j[1])]
        with ThreadPoolExecutor(5) as p:
            got += list(p.map(say, again))
        clips = [c for g in got for c in g]
        np.savez(out / f"{name}.npz", idx=np.array([c[0] for c in clips]), voice=np.array([c[1] for c in clips]),
                 start=np.cumsum([0] + [len(c[2]) for c in clips]), audio=np.concatenate([c[2] for c in clips]))
        (out / f"{name}.json").write_text(json.dumps(rows))
        print(name, "phrases", len(rows), "clips", len(clips), "of", len(rows) * per, "redone", len(again),
              "minutes", round(sum(len(c[2]) for c in clips) / RATE / 60, 1), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
