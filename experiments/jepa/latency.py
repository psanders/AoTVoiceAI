"""One clip at a time on the CPU with two threads: ear + predictor, against a Whisper-tiny transcript.

Usage: latency.py <data dir>
"""
import sys, time
from pathlib import Path

import numpy as np
import torch
from transformers import WhisperFeatureExtractor, WhisperForConditionalGeneration

import features as F
import predictor as P

torch.set_num_threads(2)
d = Path(sys.argv[1])
P.DEV = "cpu"
_, _, xs = F.clips(d, "test")
xs = [F.up(x) for x in xs[::15]]
fx = WhisperFeatureExtractor.from_pretrained(F.NAME, local_files_only=True)
m = WhisperForConditionalGeneration.from_pretrained(F.NAME, local_files_only=True, dtype=torch.float32).eval()
t = np.load(d / "text.npz")
net = P.Predictor(384); net.load_state_dict(torch.load(d / "embed.0.pt", map_location="cpu")); net.eval()
a, b = [], []
with torch.no_grad():
    for i, x in enumerate(xs):
        n = min(int(np.ceil(len(x) / 16000 * 50)), 600)
        s = time.perf_counter()
        f = fx(x, sampling_rate=16000, return_tensors="pt", padding="longest", pad_to_multiple_of=320).input_features
        v = net(*P.batch([P.pool(F.encode(m.model.encoder, f)[0, :n].numpy())], [0]))
        (t["coef"] @ (v[0] / v[0].norm()).numpy() + t["bias"]).argmax()
        a.append(time.perf_counter() - s)
        s = time.perf_counter()
        m.generate(fx(x, sampling_rate=16000, return_tensors="pt").input_features, language="en", task="transcribe", max_new_tokens=80)
        b.append(time.perf_counter() - s)
a, b = np.array(a[2:]) * 1000, np.array(b[2:]) * 1000
print("clips", len(a), "median seconds of audio", round(float(np.median([len(x) / 16000 for x in xs])), 1))
print("audio -> embedding -> intent  median ms", round(np.median(a)), "p95", round(np.quantile(a, .95)))
print("whisper-tiny transcript       median ms", round(np.median(b)), "p95", round(np.quantile(b, .95)))
print("parameters: ear", sum(p.numel() for p in m.model.encoder.parameters()), "predictor", sum(p.numel() for p in net.parameters()))
