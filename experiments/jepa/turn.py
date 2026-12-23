"""One small model, two answers: what the caller means (JEPA-style embedding) and whether they are done.
End of turn is learned from the places where real callers paused and then went on.

Usage: turn.py build <data dir>        cut-up clips and their features
       turn.py train <data dir> <accent left out | none> <out.pt> [more data dirs, used whole] [asked=ctx.npz] [steps=N]
       turn.py score <data dir> <accent> <model.pt>
"""
import json, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import numpy as np

import minds as M

R, MAX = 8000, 20  # sample rate, seconds of audio the model looks back on
CHECKS = (0.3, 0.5, 0.7)  # seconds of silence after which we ask


def speech(x):
    """Speech runs as (start, end) in samples, split at pauses of 0.3 s or more."""
    e = np.sqrt((x[: len(x) // 80 * 80].astype(np.float32).reshape(-1, 80) ** 2).mean(1)) + 1
    top = np.quantile(e, .95)  # capped at a quarter of it: a one-word clip may have no silence to compare with
    on = np.flatnonzero(e > max(min(np.quantile(e, .1) * 2.5, top * .25), top * .06))
    cut = np.flatnonzero(np.diff(on) >= 30)
    return [(int(a) * 80, int(b + 1) * 80) for a, b in zip(on[np.r_[0, cut + 1]], on[np.r_[cut, len(on) - 1]])]


def pad(x, end, want, rng):
    """The clip up to `end` plus `want` seconds of silence: its own when there is enough, else its own noise floor."""
    need = end + int(want * R)
    if need <= len(x):
        return x[:need], True
    seg = x[: len(x) // 800 * 800].reshape(-1, 800)
    quiet = seg[np.argsort((seg.astype(np.float32) ** 2).mean(1))[:3]]
    fill = np.concatenate([quiet[rng.integers(3)] for _ in range((need - len(x)) // 800 + 1)])
    return np.concatenate([x, fill])[:need], False


def tail(x):
    return x[-MAX * R:]


def build(d):
    import features as F
    import torch
    from transformers import WhisperFeatureExtractor, WhisperForConditionalGeneration
    d, rng = Path(d), np.random.default_rng(1)
    items, meta = [], []  # meta: row, real?, done?, silence, natural?, which pause (-1 end, -2 mid speech), length of that pause

    def add(x, *m):
        items.append(tail(x)); meta.append(m)

    for real, name in ((1, "real"), (0, "synth")):
        if not (d / f"{name}.npz").exists():
            continue
        idx, _, xs = F.clips(d, name)
        for i, f in zip(idx, xs):
            x = (f * 32768).astype(np.int16)
            if not real:
                x = x + rng.normal(0, rng.choice([2, 8, 25]), len(x)).astype(np.int16)
            runs = speech(x)
            for s in (rng.uniform(.15, .45), rng.uniform(.45, 1.0)):
                y, nat = pad(x, runs[-1][1], s, rng); add(y, i, real, 1, s, nat, -1, 0)
            a, b = runs[0][0], runs[-1][1]
            add(x[: a + int((b - a) * rng.uniform(.2, .95))], i, real, 0, 0, 1, -2, 0)
            for k in range(len(runs) - 1):
                gap = (runs[k + 1][0] - runs[k][1]) / R
                for s in (rng.uniform(.15, min(gap, .45)), rng.uniform(.2, min(gap, 1.0))):
                    add(x[: runs[k][1] + int(s * R)], i, real, 0, s, 1, k, gap)
                if real:
                    for s in CHECKS:
                        if gap >= s:
                            add(x[: runs[k][1] + int(s * R)], i, 2, 0, s, 1, k, gap)
            if real:
                for s in CHECKS:
                    y, nat = pad(x, runs[-1][1], s, rng); add(y, i, 2, 1, s, nat, -1, 0)
    print("clips", len(items), "real pauses", len({(m[0], m[5]) for m in meta if m[1] == 2 and not m[2]}), flush=True)
    fx = WhisperFeatureExtractor.from_pretrained(F.NAME, local_files_only=True)
    enc = WhisperForConditionalGeneration.from_pretrained(F.NAME, local_files_only=True, dtype=torch.float32).to("mps").eval().model.encoder
    out, t = [None] * len(items), time.time()
    order = np.argsort([len(x) for x in items])
    from predictor import pool
    for a in range(0, len(order), 64):
        ids = order[a: a + 64]
        n = [int(np.ceil(len(items[i]) / R * 50)) for i in ids]
        f = fx([F.up(items[i].astype(np.float32) / 32768) for i in ids], sampling_rate=16000, return_tensors="pt").input_features[:, :, : 2 * (max(n) + 10)].to("mps")
        with torch.no_grad():
            h = F.encode(enc, f).cpu().numpy()
        for i, k, r in zip(ids, n, h):
            out[i] = pool(r[:k])
        if a % 6400 == 0:
            torch.mps.empty_cache()
    np.savez(d / "turn.npz", meta=np.array(meta, np.float32), start=np.cumsum([0] + [len(o) for o in out]), feat=np.concatenate(out))
    print("features", round(time.time() - t), "s")


def load(d):
    z = np.load(d / "turn.npz")
    f, s = z["feat"], z["start"]
    return z["meta"], [f[s[i]: s[i + 1]] for i in range(len(s) - 1)]


# What a caller may be answering when they say each kind of thing. Anything not listed can open a call.
AFTER = {"affirm": "confirm confirm_move confirm_cancel offer", "deny": "confirm confirm_move confirm_cancel offer more", "done": "more", "goodbye": "more",
         "thanks": "more", "stop": "confirm ask_day ask_time ask_name", "stop_task": "confirm ask_day ask_time ask_name",
         "repeat": "confirm offer ask_day ask_time ask_name ask_service more", "day": "ask_day", "time": "ask_time", "service": "ask_service",
         "name": "ask_name", "any": "ask_day ask_time ask_name ask_service", "inform": "ask_day ask_time ask_name ask_service"}


def questions(rows, ctx):
    """For each row, the agent lines it could follow, as positions in ctx."""
    names = ctx["names"].tolist()
    at = lambda want: [i for i, n in enumerate(names) if n in want]
    return [at(AFTER.get(r.get("kind", r.get("intent")), "start more" if "accent" not in r else "start").split()) for r in rows]


def train(d, accent, out, *more, steps=3500):
    asked = next((np.load(m[6:]) for m in more if m.startswith("asked=")), None)
    steps = next((int(m[6:]) for m in more if m.startswith("steps=")), steps)
    more = [m for m in more if "=" not in m]
    import torch, torch.nn.functional as F
    from torch import nn
    import predictor as P
    torch.manual_seed(0); np.random.seed(0)
    d = Path(d)
    rows = json.loads((d / "rows.json").read_text())
    Y = np.load(d / "emb.npz")["whisper-medium"]  # what the normal pipeline would have heard: no human labels
    meta, feats = load(d)
    keep = np.arange(len(rows)) if accent == "none" else M.sides(rows, accent)[0]
    use = np.flatnonzero(np.isin(meta[:, 0], keep) & (meta[:, 1] < 2))
    after = questions(rows, asked) if asked is not None else None
    for x in more:
        x = Path(x)
        m2, f2 = load(x)
        k = np.flatnonzero(m2[:, 1] < 2)
        m2[:, 0] += len(Y)
        if after is not None:
            after += questions(json.loads((x / "rows.json").read_text()), asked)
        use = np.r_[use, k + len(feats)]
        Y, meta, feats = np.concatenate([Y, np.load(x / "emb.npz")["whisper-medium"]]), np.concatenate([meta, m2]), feats + f2
    row, done, sil = meta[use, 0].astype(int), meta[use, 2], meta[use, 3]
    size = np.array([len(feats[i]) for i in use])
    # real clips are fewer and harder, and an ending has to weigh as much as a pause
    w = np.where(meta[use, 1] == 1, 2.0, 1.0)
    net = P.Predictor(385, asked=asked is not None).to(P.DEV).train()
    opt = torch.optim.AdamW(net.parameters(), 6e-4, weight_decay=0.05)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, 6e-4, total_steps=steps, pct_start=0.1)
    pos = torch.tensor(float((w * (sil > 0) * (1 - done)).sum() / (w * done).sum()), device=P.DEV)
    t0 = time.time()
    for step in range(steps):
        c = np.random.choice(len(use), 512, p=w / w.sum())
        c = c[np.argsort(size[c])]; k = np.random.randint(8) * 64
        c = c[k: k + 64]
        x, m = P.batch(feats, use[c])
        c_ = None
        if after is not None:
            c_ = np.zeros((len(c), 384), np.float32)
            for j, r in enumerate(row[c]):
                u = np.random.rand()  # sometimes unknown, sometimes unrelated, so the question can't decide by itself
                if u > .3:
                    c_[j] = asked["vectors"][np.random.randint(len(asked["names"])) if u < .5 else np.random.choice(after[r])]
            c_ = torch.from_numpy(c_).to(P.DEV)
        o = net(x, m, c_)
        t, v = torch.from_numpy(Y[row[c]]).to(P.DEV), F.normalize(o[:, :384], dim=-1)
        same = torch.from_numpy(row[c][:, None] == row[c][None]).to(P.DEV).float()
        nce = lambda s: -(same / same.sum(1, keepdim=True) * F.log_softmax(s / 0.07, 1)).sum(1).mean()
        ask = torch.from_numpy((sil[c] > 0).astype(np.float32)).to(P.DEV)
        eot = F.binary_cross_entropy_with_logits(o[:, 384], torch.from_numpy(done[c]).to(P.DEV), pos_weight=pos, reduction="none")
        loss = nce(v @ t.T) + nce(t @ v.T) + 2 * (1 - (v * t).sum(1)).mean() + 2 * (eot * ask).sum() / ask.sum().clamp(min=1)
        opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); sch.step()
        torch.mps.empty_cache()
        if step % 500 == 499:
            print(step + 1, round(time.time() - t0), "s", round(float(loss.detach()), 2), flush=True)
    torch.save(net.state_dict(), out)


def score(d, accent, model):
    import torch
    import predictor as P
    from sklearn.linear_model import LogisticRegression
    d = Path(d)
    rows, E = json.loads((d / "rows.json").read_text()), np.load(d / "emb.npz")
    y = np.array([r["intent"] for r in rows])
    tr, te = M.sides(rows, accent)
    meta, feats = load(d)
    w = torch.load(model)
    net = P.Predictor(385, asked="asked.weight" in w).to(P.DEV); net.load_state_dict(w); net.eval()
    use = np.flatnonzero(np.isin(meta[:, 0], te) & (meta[:, 1] == 2))
    o = P.predict(net, [feats[i] for i in use]); m = meta[use]
    p = 1 / (1 + np.exp(-o[:, 384]))
    lr = LogisticRegression(C=20, max_iter=3000, class_weight="balanced").fit(E["whisper-medium"][tr], y[tr])
    ends = m[:, 2] == 1
    v = o[ends & (m[:, 3] == np.float32(.3)), :384]
    print(f"{accent}: intent at the end of the turn {np.mean(lr.predict(v / np.linalg.norm(v, axis=1, keepdims=True)) == y[m[ends & (m[:, 3] == np.float32(.3)), 0].astype(int)]):.3f}")
    from sklearn.metrics import roc_auc_score
    for s in CHECKS:
        k = (m[:, 3] == np.float32(s)) & (m[:, 4] == 1)  # only silence that was really recorded
        print(f"  after {s} s of silence: ends {int((k & ends).sum())}, pauses {int((k & ~ends).sum())}, AUC {roc_auc_score(m[k, 2], p[k]):.3f}")
    gaps = {(int(r[0]), int(r[5])): r[6] for r in m[~ends]}
    n = len(te)
    print("  policy                      callers cut off   wait after the last word (median, mean)")
    for T in (.5, .8, 1.2, 1.6):
        print(f"  timer {T} s                   {len({c for (c, _), g in gaps.items() if g >= T}) / n:.2f}              {T:.2f}  {T:.2f}")
    P_ = {(int(r[0]), int(r[5]), round(float(r[3]), 1)): q for r, q in zip(m, p)}
    for T in (1.2, 1.6):
        for thr in (.5, .7, .9, .95):
            cut = {c for (c, k), g in gaps.items() if g >= T or any(P_.get((c, k, s), 0) >= thr for s in CHECKS)}
            wait = [next((s for s in CHECKS if P_[(int(c), -1, s)] >= thr), T) for c in te if (int(c), -1, .3) in P_]
            print(f"  model at {thr}, timer {T}      {len(cut) / n:.2f}              {np.median(wait):.2f}  {np.mean(wait):.2f}")


if __name__ == "__main__":
    globals()[sys.argv[1]](*sys.argv[2:])
