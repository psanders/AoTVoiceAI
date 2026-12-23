"""The same comparison on real people: MINDS-14 (PolyAI, CC BY 4.0), English, 14 banking intents, 8 kHz.
Train on two accents, test on the third, so no speaker is on both sides. Phrases in the test accent are dropped from training.

Usage: minds.py prepare <raw dir with en-*.parquet> <data dir>      real clips and the same sentences in macOS voices
       minds.py stt <data dir> <whisper model> <tag> [language]                 transcripts
       minds.py train <data dir> <real|synth|both> <embed|direct> <seed>
       minds.py score <data dir>
"""
import base64, io, json, os, random, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import numpy as np

ACCENTS = ["en-AU", "en-GB", "en-US"]


def save(d, name, clips):
    np.savez(d / f"{name}.npz", idx=np.array([c[0] for c in clips]), voice=np.array([c[1] for c in clips]),
             start=np.cumsum([0] + [len(c[2]) for c in clips]), audio=np.concatenate([c[2] for c in clips]).astype(np.int16))


def mulaw(b):
    u = ~np.frombuffer(b, np.uint8)
    m = (((u & 15).astype(np.int32) << 3) + 132) << ((u >> 4) & 7).astype(np.int32)
    return np.where(u & 128, 132 - m, m - 132).astype(np.int16)


def prepare(raw, d):
    from data import TRAIN, BATCH, say
    raw, d = Path(raw), Path(d); d.mkdir(parents=True, exist_ok=True)
    rows, clips = [], []
    for a in ACCENTS:
        q = f"select to_base64(audio.bytes) b, english_transcription t, intent_class y from '{raw / (a + '.parquet')}'"
        for r in json.loads(subprocess.run(["duckdb", "-json", "-c", q], check=True, capture_output=True, text=True).stdout):
            w = base64.b64decode(r["b"])
            assert w[20:22] == b"\x07\x00" and w[24:28] == (8000).to_bytes(4, "little"), "expected 8 kHz mu-law"
            clips.append((len(rows), a, mulaw(w[w.index(b"data") + 8:])))
            rows.append({"text": r["t"], "intent": r["y"], "accent": a})
    save(d, "real", clips)
    (d / "rows.json").write_text(json.dumps(rows))
    print("real", len(clips), "minutes", round(sum(len(c[2]) for c in clips) / 480000), flush=True)
    rng, todo = random.Random(7), {v: [] for v in TRAIN}
    for i, r in enumerate(rows):
        if r["text"].strip():
            for v in rng.sample(TRAIN, 2):
                todo[v].append((i, r["text"]))
    jobs = [(v, rs[a: a + BATCH], d / f"s{j}-{a}.wav") for j, (v, rs) in enumerate(todo.items()) for a in range(0, len(rs), BATCH)]
    with ThreadPoolExecutor(5) as p:
        got = list(p.map(say, jobs))
        got += list(p.map(say, [(j[0], [r], j[2].with_suffix(f".{n}.wav")) for j, g in zip(jobs, got) if not g for n, r in enumerate(j[1])]))
    save(d, "synth", [c for g in got for c in g])
    print("synth", sum(map(len, got)))


def stt(d, model, tag, language="en"):
    import torch
    from transformers import WhisperFeatureExtractor, WhisperForConditionalGeneration, WhisperTokenizer
    import features as F
    d = Path(d)
    _, _, xs = F.clips(d, "real")
    fx, tok = (c.from_pretrained(model, local_files_only=True) for c in (WhisperFeatureExtractor, WhisperTokenizer))
    m = WhisperForConditionalGeneration.from_pretrained(model, local_files_only=True, dtype=torch.float16).to("mps").eval()
    out, t = [""] * len(xs), time.time()
    order = np.argsort([len(x) for x in xs])
    for a in range(0, len(order), 24):
        ids = order[a: a + 24]
        f = fx([F.up(xs[i]) for i in ids], sampling_rate=16000, return_tensors="pt").input_features.to("mps", torch.float16)
        with torch.no_grad():
            g = m.generate(f, language=language, task="transcribe", max_new_tokens=120)
        for i, s in zip(ids, tok.batch_decode(g, skip_special_tokens=True)):
            out[i] = s
    (d / f"stt.{tag}.json").write_text(json.dumps(out))
    print(tag, round(time.time() - t), "s")


def sides(rows, accent):
    test = np.array([i for i, r in enumerate(rows) if r["accent"] == accent])
    seen = {rows[i]["text"].strip().lower() for i in test}
    return np.array([i for i, r in enumerate(rows) if r["accent"] != accent and r["text"].strip().lower() not in seen]), test


def train(d, source, kind, seed):
    import predictor as P
    d, seed = Path(d), int(seed)
    rows = json.loads((d / "rows.json").read_text())
    Y, y = np.load(d / "emb.npz")["text"], np.array([r["intent"] for r in rows])
    ri, _, rf, _ = P.load(d, "real")
    si, _, sf, _ = P.load(d, "synth")
    cut = {h: P.load(d, "real", h)[2] for h in ("0.25", "0.5", "0.75")}
    for accent in ACCENTS:
        out = d / f"pred.{source}.{kind}.{seed}.{accent}.npz"
        if out.exists():
            continue
        t0, (tr, te) = time.time(), sides(rows, accent)
        idx, feats = [], []
        for on, i, f in ((source != "synth", ri, rf), (source != "real", si, sf)):
            if on:
                k = np.flatnonzero(np.isin(i, tr)); idx.append(i[k]); feats += [f[j] for j in k]
        idx = np.concatenate(idx)
        net = P.fit(kind, feats, idx, Y, y, 14, seed, cuts=True, epochs=max(8, round(1500 * 64 / len(feats))))
        res = {h: P.predict(net, [c[i] for i in te]) for h, c in {**cut, "full": rf}.items()}
        np.savez(out, test=te, **res)
        print(source, kind, seed, accent, "clips", len(feats), round(time.time() - t0), "s", flush=True)


def score(d):
    from sklearn.linear_model import LogisticRegression
    d = Path(d)
    rows, E = json.loads((d / "rows.json").read_text()), np.load(d / "emb.npz")
    y, acc = np.array([r["intent"] for r in rows]), np.array([r["accent"] for r in rows])
    unit = lambda v: v / np.linalg.norm(v, axis=1, keepdims=True)
    fit = lambda X, t: LogisticRegression(C=20, max_iter=3000, class_weight="balanced").fit(X[t], y[t])
    lr = {a: fit(E["text"], sides(rows, a)[0]) for a in ACCENTS}

    def show(name, h, extra=""):
        bs = np.random.default_rng(0).choice(h, (4000, len(h))).mean(1)
        print(f"{name:52s} {h.mean():.3f} [{np.quantile(bs, .025):.3f}, {np.quantile(bs, .975):.3f}]  "
              + " ".join(f"{a[3:]} {h[acc == a].mean():.2f}" for a in ACCENTS), extra)

    for k in E.files:
        for own in ([False] if k == "text" else [False, True]):  # own: the matcher also learns from this STT's transcripts
            h = np.zeros(len(rows))
            for a in ACCENTS:
                tr, te = sides(rows, a)
                h[te] = (fit(E[k], tr) if own else lr[a]).predict(E[k][te]) == y[te]
            show(f"{'dataset transcript' if k == 'text' else k} -> matcher{' trained on its transcripts' if own else ''}", h)
    for source in ("real", "synth", "both"):
        for kind in ("direct", "embed"):
            seeds = sorted({f.name.split(".")[3] for f in d.glob(f"pred.{source}.{kind}.*.npz")})
            for heard in ("0.25", "0.5", "0.75", "full") if seeds else ():
                H, bars = [], {b: [] for b in (0.7, 0.9)}
                for s in seeds:
                    h, conf = np.zeros(len(rows)), np.zeros(len(rows))
                    for a in ACCENTS:
                        z = np.load(d / f"pred.{source}.{kind}.{s}.{a}.npz")
                        v = z[heard] if kind == "direct" else unit(z[heard]) @ lr[a].coef_.T + lr[a].intercept_
                        p = np.exp(v - v.max(1, keepdims=True)); p /= p.sum(1, keepdims=True)
                        h[z["test"]], conf[z["test"]] = p.argmax(1) == y[z["test"]], p.max(1)
                    H.append(h)
                    for b in bars:
                        bars[b].append((np.mean(conf >= b), h[conf >= b].mean()))
                show(f"audio, trained on {source}, {kind}, heard {heard}", np.mean(H, 0), f"seeds {[round(x.mean(), 3) for x in H]} "
                     + " ".join(f"bar {b}: {np.mean([x[0] for x in v]):.2f} -> {np.mean([x[1] for x in v]):.2f}" for b, v in bars.items()))


if __name__ == "__main__":
    globals()[sys.argv[1]](*sys.argv[2:])
