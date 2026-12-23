"""Short answers, dev phrasings and the other session's 24 clips, in two Deepgram voices never trained on.
Each clip: 1 s of faint noise, the speech, 0.3 s of faint noise. The top intent has to be one of the accepted ones.

Usage: short_score.py <out dir of short.py> <agent folder> <listener-check folder> <name=model folder> ...
"""
import json, sys
from pathlib import Path

HERE = Path(__file__).parent
sys.path[:0] = [str(HERE), str(HERE.parents[1] / "listener/src")]
import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly

from listener.engine import Agent, Model
from turn import speech

out, agent, check = Path(sys.argv[1]), Agent(sys.argv[2]), Path(sys.argv[3])
rng = np.random.default_rng(0)
s = np.load(out / "states.npz")
STATES = {n: (v, p) for n, v, p in zip(s["names"].tolist(), s["asked"], s["prior"])}
rows, T = json.loads((out / "test/rows.json").read_text()), np.load(out / "test/emb.npz")["whisper-medium"]
z = np.load(out / "test/synth.npz")
items = [(rows[i]["set"], rows[i]["ctx"], rows[i]["text"], set(rows[i]["ok"]), z["audio"][z["start"][k]: z["start"][k + 1]], T[i]) for k, i in enumerate(z["idx"])]
at = {"none": "start", "more": "more", "confirm": "confirm", "slot": ""}
for c in json.loads((check / "clips.json").read_text()):
    rate, x = wavfile.read(check / c["file"])
    ctx = at[c["state"]["asked"]] or "ask_" + c["state"]["slot"]
    items.append(("other session", ctx if ctx in STATES else "start", c["text"], set(c["reader_in_context"] or ["inform"]), resample_poly(x.astype(np.float32), 8000, rate).astype(np.int16), None))


def pick(v, ctx, prior):
    z = agent.coef @ v + agent.bias + (STATES[ctx][1] if prior else 0)
    p = np.exp(z - z.max()); p /= p.sum()
    return agent.labels[int(p.argmax())], float(p.max())


def show(name, got):
    for which in ("short", "dev", "other session"):
        k = [(g, p, it) for (g, p), it in zip(got, items) if it[0] == which and g]
        if not k:
            continue
        ok = np.array([g in it[3] for g, _, it in k]); sure = np.array([p >= .7 for _, p, _ in k])
        yes = [(g, p, it) for g, p, it in k if "affirm" in it[3] and "deny" not in it[3]]
        no = [(g, p, it) for g, p, it in k if "deny" in it[3] and "affirm" not in it[3]]
        bad = sum(g in ("deny", "stop_task", "goodbye") for g, _, _ in yes) + sum(g == "affirm" for g, _, _ in no)
        worst = sum(g in ("deny", "stop_task", "goodbye") and p >= .7 for g, p, _ in yes) + sum(g == "affirm" and p >= .7 for g, p, _ in no)
        print(f"{name:34s} {which:14s} right {ok.mean():.3f} of {len(k):3d} | sure {sure.mean():.2f}, right when sure {ok[sure].mean() if sure.any() else 0:.3f} | "
              f"yes right {np.mean([g in it[3] for g, _, it in yes]):.2f} no right {np.mean([g in it[3] for g, _, it in no]) if no else 0:.2f} | yes and no swapped {bad} of {len(yes) + len(no)}, while sure {worst}")


for prior in (False, True):
    show(f"perfect text{', state prior' if prior else ''}", [pick(it[5], it[1], prior) if it[5] is not None else (None, 0) for it in items])
for arg in sys.argv[4:]:
    name, folder = arg.split("=")
    m = Model(folder, 4)
    clips = []
    for it in items:
        x = it[4]; r = speech(x); x = x[r[0][0]: r[-1][1]]
        clips.append(np.concatenate([rng.normal(0, 5, 8000), x, rng.normal(0, 5, 2400)]).astype(np.int16))
    plain = [m(x) for x in clips]
    show(name, [pick(v, it[1], False) for (v, _), it in zip(plain, items)])
    show(f"{name}, state prior", [pick(v, it[1], True) for (v, _), it in zip(plain, items)])
    if m.context:
        both = [m(x, STATES[it[1]][0]) for x, it in zip(clips, items)]
        show(f"{name}, hears question", [pick(v, it[1], False) for (v, _), it in zip(both, items)])
        last = [pick(v, it[1], True) for (v, _), it in zip(both, items)]
        show(f"{name}, question + prior", last)
        print(f"  ends the turn after 0.3 s (0.7 or more): short {np.mean([d >= .7 for (_, d), it in zip(both, items) if it[0] == 'short']):.2f}, dev {np.mean([d >= .7 for (_, d), it in zip(both, items) if it[0] == 'dev']):.2f}")
        print("  wrong while sure:", [(it[1], it[2], g, round(p, 2)) for (g, p), it in zip(last, items) if p >= .7 and g not in it[3] and it[0] != "dev"][:14])
