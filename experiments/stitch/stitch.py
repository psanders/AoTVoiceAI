"""Can these two clips be played back to back and still sound like one utterance?

    from stitch import check, join
    v = check(a, b)                  # whole sentence, then whole sentence
    v = check(a, b, inside=True, reference=r)   # "So that's" + "Monday at nine."
                                     # r: any one-take that starts with the words of a ("So that's Friday at one.")
    v.ok, v.reasons, v.gap, v.gain_db
    audio = join(a, b, v)

Clips are mono int16 numpy arrays. Pass them as recorded, without trimming the silence.
The limits below come from recordings of one voice (aura-2-thalia-en). See README.md.
"""

import sys
import wave
from dataclasses import dataclass, field
from functools import cache

import numpy as np

# Set by hand, close to what the same voice does when it says everything in one take.
# level: B against A in dB. pitch: middle of B against middle of A in semitones.
# step: loudness right after the join against right before, in dB. tone: difference in average spectrum, in dB.
LIMITS = {
    "sentence": {"level": (-4.5, 3.0), "pitch": (-6.0, 7.5), "tone": (0.0, 9.0)},
    "inside": {"level": (-9.0, 1.5), "pitch": (-9.5, 4.0), "tone": (0.0, 13.0), "step": (-5.0, 11.0)},
}
PAUSE = {"sentence": 0.50, "inside": 0.03}  # seconds of quiet between the last sound of A and the first of B
MAX_GAIN = 6.0
MAX_DRAG = 1.45  # how much slower than in the reference the end of A may be
FADE = 0.008


@dataclass
class Verdict:
    ok: bool
    reasons: list[str]
    gap: float
    """Seconds of quiet to add between the clips as recorded. Negative: take that much away."""
    gain_db: float
    """What to apply to B. 0 when the levels already agree."""
    end_a: float
    start_b: float
    pause: float
    measured: dict = field(default_factory=dict)


def _frames(x, size, hop):
    x = np.pad(x, size // 2)
    return np.lib.stride_tricks.sliding_window_view(x, size)[::hop]


def _levels(x, rate):
    return 10 * np.log10((_frames(x, rate // 50, rate // 100) ** 2).mean(1) + 1e-10)  # every 10 ms


def _speech(level):
    """Frames that are speech: within 20 dB of the loud parts, for 30 ms or more. Breaths stay below."""
    on = level > max(np.percentile(level, 90) - 20, -45)
    e = np.flatnonzero(np.diff(np.r_[0, on.astype(int), 0]))
    for i, j in zip(e[::2], e[1::2]):
        if j - i < 3:
            on[i:j] = False
    return on


def _pitch(x, rate, lo=75, hi=420):
    """Semitones over 200 Hz every 10 ms, nan where nothing is voiced. Autocorrelation at about 12 kHz."""
    k = max(1, rate // 12000)
    r = rate / k
    f = _frames(np.convolve(x, np.ones(k) / k, "same")[::k], int(r * 0.04), int(r / 100))
    size = f.shape[1]
    win = np.hanning(size)
    f = (f - f.mean(1, keepdims=True)) * win
    n = 1 << (2 * size - 1).bit_length()
    corr = lambda y: np.fft.irfft(np.abs(np.fft.rfft(y, n)) ** 2, n)[..., :size]
    ac, w = corr(f), corr(win)
    ac = ac / (ac[:, :1] + 1e-9) / (w / w[0] + 1e-3)
    seg = ac[:, int(r / hi) : int(r / lo)]
    top = seg.max(1)
    mid = seg[:, 1:-1]
    peak = (mid >= seg[:, :-2]) & (mid >= seg[:, 2:]) & (mid > 0.9 * top[:, None])  # first good peak: no octave errors
    lag = np.where(peak.any(1), peak.argmax(1) + 1, seg.argmax(1)) + int(r / hi)
    return np.where((top > 0.6) & (f.std(1) > 0.003), 12 * np.log2(r / lag / 200), np.nan)


@cache
def _bank(rate):
    hz = np.fft.rfftfreq(1024, 1 / rate)
    e = 700 * (10 ** (np.linspace(0, 2595 * np.log10(1 + min(8000, rate / 2) / 700), 26) / 2595) - 1)
    return np.clip(np.minimum((hz - e[:-2, None]) / (e[1:-1] - e[:-2])[:, None], (e[2:, None] - hz) / (e[2:] - e[1:-1])[:, None]), 0, None)


def _tone(x, rate, on):
    """Average spectrum of the speech, in 24 mel bands."""
    f = _frames(x, rate // 40, rate // 100)[: len(on)][on[: len(x) * 100 // rate + 1]]
    p = np.abs(np.fft.rfft(f * np.hanning(f.shape[1]), 1024)) ** 2
    return (10 * np.log10(p @ _bank(rate).T + 1e-8)).mean(0)


def _db(level):
    return 10 * np.log10(np.mean(10 ** (level / 10)))


def _mel(x, rate, start, stop):
    f = _frames(x, rate // 40, rate // 100)[start:stop]
    p = np.abs(np.fft.rfft(f * np.hanning(f.shape[1]), 1024)) ** 2
    return 10 * np.log10(p @ _bank(rate).T + 1e-8)


def drag(a: np.ndarray, reference: np.ndarray, rate: int = 24000) -> float:
    """How drawn out the last 0.25 s of A is, against the same words in a one-take that starts like A. 1 is the same.

    A phrase recorded alone ends like a finished sentence: its last word is longer. Lines the two up by sound (DTW)."""
    x, y = (np.asarray(c, np.float32) / 32768 for c in (a, reference))
    (i, j), p = np.flatnonzero(_speech(_levels(x, rate)))[[0, -1]], np.flatnonzero(_speech(_levels(y, rate)))[0]
    m, r = _mel(x, rate, i, j + 1), _mel(y, rate, max(0, p - 3), p + int(1.6 * (j - i)) + 20)
    d = np.sqrt((((m - m.mean(0))[:, None] - (r - r.mean(0))[None]) ** 2).mean(2))
    cost, back = np.full(d.shape[1], 1e9), []
    cost[:6] = d[0, :6]
    for row in d[1:]:  # each frame of A stays, moves one, or moves two frames in the reference
        ways = np.stack([cost + row, np.r_[1e9, cost[:-1]] + row, np.r_[1e9, 1e9, cost[:-2]] + 1.2 * row])
        back.append(ways.argmin(0))
        cost = ways.min(0)
    path = [int(cost.argmin())]
    for step in reversed(back):
        path.append(path[-1] - int(step[path[-1]]))
    tail = min(25, len(path) - 1)
    return tail / max(1, path[0] - path[tail])


def check(a: np.ndarray, b: np.ndarray, rate: int = 24000, inside: bool = False, reference: np.ndarray | None = None) -> Verdict:
    kind = "inside" if inside else "sentence"
    x, y = (np.asarray(c, np.float32) / 32768 for c in (a, b))
    la, lb = _levels(x, rate), _levels(y, rate)
    oa, ob = _speech(la), _speech(lb)
    if not oa.any() or not ob.any():
        return Verdict(False, ["a clip has no speech"], 0.0, 0.0, len(a) / rate, 0.0, 0.0)
    ea, sb = int(np.flatnonzero(oa)[-1]) + 1, int(np.flatnonzero(ob)[0])
    end_a, start_b = min(ea / 100, len(a) / rate), sb / 100
    m = {"level": _db(lb[ob]) - _db(la[oa]), "pitch": float(np.nanmedian(_pitch(y, rate)) - np.nanmedian(_pitch(x, rate)))}
    m["tone"] = float(np.std(_tone(x, rate, oa) - _tone(y, rate, ob)))
    m["step"] = _db(lb[sb : sb + 20]) - _db(la[max(0, ea - 20) : ea])
    lim = LIMITS[kind]
    lo, hi = lim["level"]
    gain = float(np.clip(np.clip(m["level"], lo + 1, hi - 1) - m["level"], -MAX_GAIN, MAX_GAIN)) if not lo <= m["level"] <= hi else 0.0
    after = {**m, "level": m["level"] + gain, "step": m["step"] + gain}
    words = {"level": "loudness", "pitch": "pitch", "tone": "voice color", "step": "loudness at the join"}
    reasons = [f"{words[k]}: {after[k]:+.1f}, natural is {lo:+.1f} to {hi:+.1f}" for k, (lo, hi) in lim.items() if not lo <= after[k] <= hi]
    if np.isnan(m["pitch"]):
        reasons.append("no pitch found in a clip")
    if not inside and len(a) / rate - end_a < 0.005:
        reasons.append("the first clip stops in the middle of a sound")
    if inside and reference is not None:
        m["drag"] = drag(a, reference, rate)
        if m["drag"] > MAX_DRAG:
            reasons.append(f"the first clip ends too slowly for the middle of a sentence: {m['drag']:.2f} times the reference")
    pause = PAUSE[kind]
    gap = pause - (len(a) / rate - end_a) - start_b
    return Verdict(not reasons, reasons, round(gap, 3), round(gain, 1), end_a, start_b, pause, {k: round(float(v), 2) for k, v in m.items()})


def join(a: np.ndarray, b: np.ndarray, v: Verdict, rate: int = 24000) -> np.ndarray:
    """Play A, a pause of the right length, then B. The pause is the clips' own quiet, so the background doesn't drop out."""
    x, y = np.asarray(a, np.float32), np.asarray(b, np.float32) * 10 ** (v.gain_db / 20)
    n = int(FADE * rate)
    end, start = int(v.end_a * rate), int(v.start_b * rate)
    want = int(v.pause * rate) + n
    tail = x[end : end + want]
    head = y[max(0, start - (want - len(tail)) - n) : start] if len(tail) < want else y[max(0, start - n) : start]
    parts = [x[:end], tail]
    missing = want - len(tail) - len(head) + n
    if missing > n:  # not enough quiet recorded: play the longest piece of it forwards and backwards
        quiet = max(tail, head, key=len)
        if len(quiet) > 4 * n:
            loop = np.concatenate([quiet[::-1], quiet])
            parts.append(np.tile(loop, missing // len(loop) + 1)[:missing])
        else:
            parts.append(np.zeros(missing, np.float32))
    parts.append(np.concatenate([head, y[start:]]))
    out = parts[0]
    ramp = np.linspace(0, 1, n, dtype=np.float32)
    for p in parts[1:]:
        if len(p) < n or len(out) < n:
            out = np.concatenate([out, p])
            continue
        out = np.concatenate([out[:-n], out[-n:] * (1 - ramp) + p[:n] * ramp, p[n:]])
    return np.clip(np.round(out), -32768, 32767).astype(np.int16)


def read(path) -> tuple[np.ndarray, int]:
    with wave.open(str(path)) as w:
        return np.frombuffer(w.readframes(w.getnframes()), np.int16), w.getframerate()


if __name__ == "__main__":  # stitch.py a.wav b.wav [--inside] [out.wav]
    args = [s for s in sys.argv[1:] if s != "--inside"]
    (a, rate), (b, _) = read(args[0]), read(args[1])
    v = check(a, b, rate, "--inside" in sys.argv)
    print("yes" if v.ok else "no", v)
    if len(args) > 2:
        with wave.open(args[2], "wb") as w:
            w.setnchannels(1), w.setsampwidth(2), w.setframerate(rate)
            w.writeframes(join(a, b, v, rate).tobytes())
