"""Frozen Whisper-tiny encoder features (the "ear"), for whole clips and for clips cut short, plus its transcripts.

Usage: features.py <data dir> <train|test> [seconds heard | full] [--transcribe]
"""
import json, os, sys, time
from pathlib import Path

import numpy as np
import torch
from transformers import WhisperFeatureExtractor, WhisperForConditionalGeneration, WhisperTokenizer

DEV = "mps"
NAME = "openai/whisper-tiny"
MAX_S = int(os.environ.get("MAX_S", 12))


def clips(d: Path, name: str):
    z = np.load(d / f"{name}.npz")
    a, s = z["audio"].astype(np.float32) / 32768, z["start"]
    return z["idx"], z["voice"], [a[s[i]: s[i + 1]] for i in range(len(s) - 1)]


def up(x):  # 8 kHz phone audio to the 16 kHz Whisper wants
    from scipy.signal import resample_poly
    return resample_poly(x, 2, 1).astype(np.float32)


def encode(enc, mel):
    """Whisper's encoder without padding to 30 seconds."""
    x = torch.nn.functional.gelu(enc.conv1(mel))
    x = torch.nn.functional.gelu(enc.conv2(x)).permute(0, 2, 1)
    x = x + enc.embed_positions.weight[: x.shape[1]]
    for l in enc.layers:
        x = l(x, None)
        x = x[0] if isinstance(x, tuple) else x
    return enc.layer_norm(x)


@torch.no_grad()
def main(d, name, heard="full", *flags):
    d = Path(d)
    idx, voice, xs = clips(d, name)
    full = np.array([len(x) / 8000 for x in xs])
    if heard != "full":  # a share of the clip, such as 0.5
        xs = [x[: max(1600, int(len(x) * float(heard)))] for x in xs]
    fx = WhisperFeatureExtractor.from_pretrained(NAME, local_files_only=True)
    model = WhisperForConditionalGeneration.from_pretrained(NAME, local_files_only=True, dtype=torch.float32).to(DEV).eval()
    if "--transcribe" in flags:
        tok = WhisperTokenizer.from_pretrained(NAME, local_files_only=True)
        out = []
        for a in range(0, len(xs), 32):
            f = fx([up(x) for x in xs[a: a + 32]], sampling_rate=16000, return_tensors="pt").input_features.to(DEV)
            out += tok.batch_decode(model.generate(f, language="en", task="transcribe", max_new_tokens=80), skip_special_tokens=True)
        (d / f"{name}.whisper.json").write_text(json.dumps(out))
    n_frames = [min(int(np.ceil(len(x) / 8000 * 50)), MAX_S * 50) for x in xs]
    feats, order = [None] * len(xs), np.argsort(n_frames)
    t = time.time()
    for a in range(0, len(order), 64):
        ids = order[a: a + 64]
        T = n_frames[ids[-1]] + 10
        f = fx([up(xs[i]) for i in ids], sampling_rate=16000, return_tensors="pt").input_features[:, :, : 2 * T].to(DEV)
        h = encode(model.model.encoder, f).cpu().numpy().astype(np.float16)
        for i, row in zip(ids, h):
            feats[i] = row[: n_frames[i]]
    np.savez(d / f"{name}.feat.{heard}.npz", idx=idx, voice=voice, seconds=full,
             start=np.cumsum([0] + [len(f) for f in feats]), feat=np.concatenate(feats))
    print(name, heard, len(feats), "clips", round(time.time() - t, 1), "s")


if __name__ == "__main__":
    main(*sys.argv[1:])
