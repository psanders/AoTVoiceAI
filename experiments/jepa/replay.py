"""Real calls the model never heard, through the service's own engine, 20 ms at a time as a phone line delivers them.

Usage: replay.py <data dir> <accent> <model folder> <agent folder> [clips] [done threshold] [timer ms]
"""
import json, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

HERE = Path(__file__).parent
sys.path[:0] = [str(HERE), str(HERE.parents[1] / "listener/src")]
import numpy as np


def one(job):
    from listener.engine import Agent, Model, Session, Settings
    from turn import pad, speech
    d, md, ag, ids, done, timer = job
    model, agent, ms = Model(md), Agent(ag), []

    def timed(x, asked=None):
        t = time.perf_counter(); r = model(x, asked); ms.append((len(x) / 8000, (time.perf_counter() - t) * 1000)); return r

    z = np.load(Path(d) / "real.npz"); a, s = z["audio"], z["start"]
    out = []
    for i in ids:
        x = a[s[i]: s[i + 1]]
        end = speech(x)[-1][1]
        x, _ = pad(x, end, 2.5, np.random.default_rng(0))
        ses, ev = Session(timed, agent, "pcm16", settings=Settings(done=done, timer_ms=timer)), []
        b = x.astype("<i2").tobytes()
        for k in range(0, len(b), 320):
            ev += ses.feed(b[k: k + 320])
        final = [e for e in ev if e.get("final")]
        early = [e for e in ev if e["type"] == "intent" and not e["final"]]
        ends = [e for e in ev if e["type"] == "end_of_turn"]
        if not final:
            out.append((int(i), None, None, None, None, None, 0, None, None)); continue
        out.append((int(i), final[0]["best_guess"], final[0]["intent"], ends[0]["at_ms"] - end / 8, early[0]["intent"] if early else None,
                    end / 8 - early[0]["at_ms"] if early else None, len(ends), final[-1]["best_guess"], final[-1]["intent"]))
    return out, ms


def main(d, accent, md, ag, n="240", done="0.7", timer="1600"):
    rows = json.loads((Path(d) / "rows.json").read_text())
    from export import INTENTS
    ids = [i for i, r in enumerate(rows) if r["accent"] == accent]
    ids = np.random.default_rng(0).permutation(ids)[: int(n)]
    with ProcessPoolExecutor(5) as p:
        got = list(p.map(one, [(d, md, ag, c, float(done), int(timer)) for c in np.array_split(ids, 5)]))
    r, ms = [x for g in got for x in g[0]], np.array([x for g in got for x in g[1]])
    want = {i: INTENTS[rows[i]["intent"]] for i in ids}
    heard = [x for x in r if x[1]]
    whole = [x for x in heard if x[3] >= 0]
    print(f"{len(r)} calls, done at {done}, timer {timer} ms. No turn found: {len(r) - len(heard)}")
    print(f"  cut off before the last word: {1 - len(whole) / len(heard):.3f}")
    print(f"  wait after the last word, when not cut off: median {np.median([x[3] for x in whole]):.0f} ms, mean {np.mean([x[3] for x in whole]):.0f} ms")
    print(f"  right intent at the first end of turn: {np.mean([x[1] == want[x[0]] for x in heard]):.3f}, when not cut off {np.mean([x[1] == want[x[0]] for x in whole]):.3f}")
    last = [x for x in heard if x[8]]
    print(f"  after any reopened turn: right {np.mean([x[7] == want[x[0]] for x in heard]):.3f}, sure enough {len(last) / len(heard):.3f}, right when sure {np.mean([x[8] == want[x[0]] for x in last]):.3f}")
    sure = [x for x in heard if x[2]]
    print(f"  sure enough to act: {len(sure) / len(heard):.3f}, right when it acts {np.mean([x[2] == want[x[0]] for x in sure]):.3f}")
    e = [x for x in heard if x[4]]
    print(f"  early intent: {len(e) / len(heard):.3f} of calls, right {np.mean([x[4] == want[x[0]] for x in e]):.3f}, median {np.median([x[5] for x in e]):.0f} ms before the last word")
    for a, b in ((0, 5), (5, 10), (10, 21)):
        k = (ms[:, 0] >= a) & (ms[:, 0] < b)
        print(f"  model time with {a} to {b} s heard: median {np.median(ms[k, 1]):.0f} ms, p95 {np.quantile(ms[k, 1], .95):.0f} ms (one thread, five calls at once)")


if __name__ == "__main__":
    main(*sys.argv[1:])
