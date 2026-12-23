"""Phone audio to the features the model expects. The same numbers as Whisper's own extractor, without torch."""

import numpy as np

RATE = 8000


def _mulaw() -> np.ndarray:
    u = ~np.arange(256, dtype=np.uint8)
    m = (((u & 15).astype(np.int32) << 3) + 132) << ((u >> 4) & 7).astype(np.int32)
    return np.where(u & 128, 132 - m, m - 132).astype(np.int16)


def _alaw() -> np.ndarray:
    a = np.arange(256, dtype=np.uint8) ^ 0x55
    exp, man = ((a >> 4) & 7).astype(np.int32), ((a & 15).astype(np.int32) << 4) + 8
    m = np.where(exp > 0, (man + 256) << np.maximum(exp - 1, 0), man)
    return np.where(a & 128, m, -m).astype(np.int16)


TABLES = {"mulaw": _mulaw(), "alaw": _alaw()}
ENCODINGS = (*TABLES, "pcm16")


def decode(data: bytes, encoding: str) -> np.ndarray:
    return np.frombuffer(data, "<i2") if encoding == "pcm16" else TABLES[encoding][np.frombuffer(data, np.uint8)]


def log_mel(x: np.ndarray, frames: int, filters: np.ndarray, fir: np.ndarray) -> np.ndarray:
    """8 kHz samples to a log-mel of `frames` 10 ms steps, padded with silence."""
    up = np.zeros(len(x) * 2, np.float32)
    up[::2] = x.astype(np.float32) / 32768
    up = np.convolve(up, fir)[len(fir) // 2:][: len(up)]
    up = np.pad(up, (0, max(0, frames * 160 + 400 - len(up))))
    up = np.pad(up, (200, 0), mode="reflect")
    w = np.lib.stride_tricks.sliding_window_view(up, 400)[::160][:frames] * np.hanning(401)[:-1]
    m = np.log10(np.maximum((np.abs(np.fft.rfft(w)) ** 2) @ filters, 1e-10))
    return ((np.maximum(m, m.max() - 8) + 4) / 4).T.astype(np.float32)
