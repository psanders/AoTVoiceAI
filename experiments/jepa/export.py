"""The trained model and one agent, as the files the listener service loads.

Usage: export.py model <turn.pt | random> <out folder>
       export.py agent <data dir> <accent left out | none> <out folder>
"""
import json, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import numpy as np

INTENTS = ["abroad", "address", "app_error", "atm_limit", "balance", "business_loan", "card_issues", "cash_deposit",
           "direct_debit", "freeze", "high_value_payment", "joint_account", "latest_transactions", "pay_bill"]


def model(pt, out):
    import torch
    from scipy.signal import firwin
    from torch import nn
    from transformers import WhisperFeatureExtractor, WhisperForConditionalGeneration
    import features as F, predictor as P
    torch.manual_seed(0)
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    w = torch.load(pt, map_location="cpu") if pt != "random" else None
    net = P.Predictor(385, asked=w is None or "asked.weight" in w)
    if w:
        net.load_state_dict(w)
    # attn_implementation: plain operations export cleanly
    enc = WhisperForConditionalGeneration.from_pretrained(F.NAME, local_files_only=True, dtype=torch.float32, attn_implementation="eager").model.encoder

    class Whole(nn.Module):
        def __init__(self):
            super().__init__(); self.enc, self.net = enc, net

        def forward(self, mel, asked):
            h = F.encode(self.enc, mel)[:, :-10]
            h = (h[:, ::2] + h[:, 1::2]) / 2
            first = torch.cat([self.net.cls, self.net.asked(asked)[:, None]], 1) if self.net.asked else self.net.cls
            h = torch.cat([first, self.net.inp(h) + self.net.pos[: h.shape[1]]], 1)
            for l in self.net.body.layers:
                h = l(h)
            return self.net.out(h[:, 0])

    whole = Whole().eval()
    torch.backends.mha.set_fastpath_enabled(False)
    x = torch.randn(1, 80, 2 * (150 + 10))
    q = torch.nn.functional.normalize(torch.randn(1, 384), dim=1)
    torch.onnx.export(whole, (x, q), str(out / "model.onnx"), input_names=["mel", "asked"], output_names=["out"], dynamo=True, external_data=False,
                      dynamic_shapes={"mel": {2: 4 * torch.export.Dim("quarter", min=8, max=510)}, "asked": None})
    fx = WhisperFeatureExtractor.from_pretrained(F.NAME, local_files_only=True)
    np.savez(out / "front.npz", filters=np.asarray(fx.mel_filters, np.float32), fir=(firwin(41, 0.5, window=("kaiser", 5.0)) * 2).astype(np.float32))
    # the exported file has to say the same as the training code, from raw audio, at several lengths
    sys.path.insert(0, str(Path(__file__).parents[2] / "listener/src"))
    from listener.engine import Model
    m, worst = Model(out), 0
    rng = np.random.default_rng(0)
    for n in (5000, 24000, 61234, 160000):
        a = (np.cumsum(rng.normal(0, 200, n)) % 9000 - 4500).astype(np.int16)
        k = -(-n // 160); k += k % 2
        f = fx(F.up(a.astype(np.float32) / 32768), sampling_rate=16000, return_tensors="pt").input_features[:, :, : 2 * (k + 10)]
        with torch.no_grad():
            h = torch.from_numpy(P.pool(F.encode(enc, f)[0, :k].numpy()).astype(np.float32))[None]
            o = net.eval()(h, torch.zeros(1, h.shape[1], dtype=torch.bool), q)[0].numpy()
        v, p = m(a, q[0].numpy())
        worst = max(worst, 1 - float(v @ o[:-1] / np.linalg.norm(o[:-1])), abs(p - 1 / (1 + np.exp(-o[-1]))))
    print("exported, largest difference from the training code", round(worst, 5), "size MB", round((out / "model.onnx").stat().st_size / 1e6, 1))
    assert worst < 0.01


def agent(d, accent, out):
    from sklearn.linear_model import LogisticRegression
    import minds as M
    d, out = Path(d), Path(out); out.mkdir(parents=True, exist_ok=True)
    rows = json.loads((d / "rows.json").read_text())
    keep = np.arange(len(rows)) if accent == "none" else M.sides(rows, accent)[0]
    y = np.array([r["intent"] for r in rows])
    lr = LogisticRegression(C=20, max_iter=3000, class_weight="balanced").fit(np.load(d / "emb.npz")["whisper-medium"][keep], y[keep])
    np.savez(out / "intents.npz", labels=np.array(INTENTS), coef=lr.coef_.astype(np.float32), bias=lr.intercept_.astype(np.float32))
    (out / "actions.json").write_text(json.dumps({"*": {i: f"start:{i}" for i in INTENTS}, "confirm_freeze": {"freeze": "call:freeze_card"}}, indent=1))
    print("agent", len(keep), "phrases")


if __name__ == "__main__":
    globals()[sys.argv[1]](*sys.argv[2:])
