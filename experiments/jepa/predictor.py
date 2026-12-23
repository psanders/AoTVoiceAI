"""Three small heads on the same frozen ear, compared on voices and phrasings never trained on.

embed   audio to the sentence embedding of what was said (the JEPA-style target), read by the existing text matcher
direct  audio to the intent label, no embedding in between
value   audio to the weekday that was said, to see what the latent keeps besides the intent

Usage: predictor.py <data dir> <embed|direct> <seed> [--cuts]
"""
import json, random, sys, time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

DEV = "mps"


class Predictor(nn.Module):
    def __init__(self, out, d=256, inp=384, asked=False):
        super().__init__()
        self.inp = nn.Linear(inp, d)
        self.pos = nn.Parameter(torch.randn(700, d) * 0.02)
        self.cls = nn.Parameter(torch.randn(1, 1, d) * 0.02)
        self.asked = nn.Linear(384, d) if asked else None  # embedding of the agent's last line; zeros when unknown
        layer = nn.TransformerEncoderLayer(d, 4, 4 * d, dropout=0.2, activation="gelu", batch_first=True, norm_first=True)
        self.body = nn.TransformerEncoder(layer, 3, enable_nested_tensor=False)
        self.out = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, out))

    def forward(self, x, mask, asked=None):
        h = self.inp(x) + self.pos[: x.shape[1]]
        first = self.cls.expand(len(x), 1, -1)
        if self.asked:
            first = torch.cat([first, self.asked(x.new_zeros(len(x), 384) if asked is None else asked)[:, None]], 1)
        h = torch.cat([first, h], 1)
        m = torch.cat([torch.zeros(len(x), first.shape[1], dtype=torch.bool, device=x.device), mask], 1)
        return self.out(self.body(h, src_key_padding_mask=m)[:, 0])


def load(d, name, heard="full"):
    z = np.load(d / f"{name}.feat.{heard}.npz")
    f, s = z["feat"], z["start"]
    return z["idx"], z["voice"], [pool(f[s[i]: s[i + 1]]) for i in range(len(s) - 1)], z["seconds"]


def pool(f):
    """Frames averaged in pairs: 25 a second is plenty and half the work."""
    return f[: len(f) // 2 * 2].astype(np.float32).reshape(-1, 2, 384).mean(1).astype(np.float16)


def batch(feats, ids):
    rows = [feats[i] for i in ids]
    T = max(map(len, rows))
    x, m = np.zeros((len(rows), T, 384), np.float32), np.ones((len(rows), T), bool)
    for i, r in enumerate(rows):
        x[i, : len(r)], m[i, : len(r)] = r, False
    return torch.from_numpy(x).to(DEV), torch.from_numpy(m).to(DEV)


def fit(kind, feats, idx, Y, y, n_labels, seed, cuts=False, epochs=14):
    """With cuts, half the clips are cut short while the target stays the whole sentence: predict what is not said yet."""
    torch.manual_seed(seed); rng = random.Random(seed); np.random.seed(seed)
    net = Predictor(Y.shape[1] if kind == "embed" else n_labels).to(DEV)
    steps = epochs * (len(feats) // 64 + 1)
    opt = torch.optim.AdamW(net.parameters(), 6e-4, weight_decay=0.05)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, 6e-4, total_steps=steps, pct_start=0.1)
    w = torch.tensor(len(y) / np.bincount(y, minlength=n_labels) / n_labels, dtype=torch.float32, device=DEV).sqrt()
    size = np.array([len(f) for f in feats])
    net.train()
    for _ in range(epochs):
        order = np.argsort(size + np.random.uniform(0, 30, len(size)))
        bs = [order[a: a + 64] for a in range(0, len(order), 64)]
        rng.shuffle(bs)
        for ids in bs:
            fs = {i: feats[i][: max(10, int(len(feats[i]) * rng.uniform(0.2, 1)))] if cuts and rng.random() < 0.5 else feats[i] for i in ids}
            x, m = batch(fs, ids)
            out = net(x, m)
            if kind == "direct":
                loss = F.cross_entropy(out, torch.from_numpy(y[idx[ids]]).to(DEV), weight=w)
            else:
                t = torch.from_numpy(Y[idx[ids]]).to(DEV)
                o = F.normalize(out, dim=-1)
                same = torch.from_numpy(idx[ids][:, None] == idx[ids][None]).to(DEV).float()
                nce = lambda s: -(same / same.sum(1, keepdim=True) * F.log_softmax(s / 0.07, 1)).sum(1).mean()
                loss = nce(o @ t.T) + nce(t @ o.T) + 2 * (1 - (o * t).sum(1)).mean()
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); sch.step()
        if DEV == "mps":
            torch.mps.empty_cache()  # batch shapes vary, and the cache of old ones filled the memory
    return net.eval()


@torch.no_grad()
def predict(net, feats):
    out = []
    for a in range(0, len(feats), 64):
        out.append(net(*batch(feats, range(a, min(a + 64, len(feats))))).cpu().numpy())
    return np.concatenate(out)


def main(d, kind, seed, *flags):
    d, seed, cuts = Path(d), int(seed), "--cuts" in flags
    t = np.load(d / "text.npz")
    labels = t["labels"].tolist()
    rows = json.loads((d / "train.json").read_text())
    y = np.array([labels.index(r["intent"]) for r in rows])
    idx, _, feats, _ = load(d, "train")
    t0 = time.time()
    net = fit(kind, feats, idx, t["train"], y, len(labels), seed, cuts)
    tag = f"{kind}{'.cuts' if cuts else ''}.{seed}"
    torch.save(net.state_dict(), d / f"{tag}.pt")
    res = {}
    for f in sorted(d.glob("test.feat.*.npz")):
        heard = f.name[len("test.feat."): -4]
        _, _, tf, _ = load(d, "test", heard)
        res[heard] = predict(net, tf)
    np.savez(d / f"pred.{tag}.npz", **res)
    print(tag, "params", sum(p.numel() for p in net.parameters()), "train", round(time.time() - t0), "s")


if __name__ == "__main__":
    main(*sys.argv[1:])
