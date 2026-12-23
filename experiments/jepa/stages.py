"""What it takes to go from the normal pipeline to the JEPA-style model: data needed, labels, new intents, language.
Only the embedding target. English is tested on the accent left out; Spanish on phrases left out.

Usage: stages.py spanish <raw dir> <es data dir>
       stages.py train <en data dir> <es data dir>       every run, one after another; finished ones are skipped
       stages.py score <en data dir> <es data dir>
"""
import json, random, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import numpy as np

import minds as M

ES_VOICES = ["Mónica", "Paulina", "Eddy (Spanish (Mexico))", "Flo (Spanish (Spain))", "Reed (Spanish (Mexico))", "Shelley (Spanish (Spain))"]
UNSEEN = {"en-AU": [0, 1, 2, 3, 4], "en-GB": [5, 6, 7, 8, 9], "en-US": [10, 11, 12, 13]}


def spanish(raw, d):
    import base64, subprocess
    from data import BATCH, say
    raw, d = Path(raw), Path(d); d.mkdir(parents=True, exist_ok=True)
    q = f"select to_base64(audio.bytes) b, transcription t, intent_class y from '{raw / 'es-ES.parquet'}'"
    rows, clips = [], []
    for r in json.loads(subprocess.run(["duckdb", "-json", "-c", q], check=True, capture_output=True, text=True).stdout):
        w = base64.b64decode(r["b"])
        assert w[20:22] == b"\x07\x00" and w[24:28] == (8000).to_bytes(4, "little")
        clips.append((len(rows), "es-ES", M.mulaw(w[w.index(b"data") + 8:])))
        rows.append({"text": r["t"], "intent": r["y"], "accent": "es-ES"})
    M.save(d, "real", clips)
    (d / "rows.json").write_text(json.dumps(rows))
    rng, todo = random.Random(7), {v: [] for v in ES_VOICES}
    for i, r in enumerate(rows):
        for v in rng.sample(ES_VOICES, 3):
            todo[v].append((i, r["text"]))
    jobs = [(v, rs[a: a + BATCH], d / f"s{j}-{a}.wav") for j, (v, rs) in enumerate(todo.items()) for a in range(0, len(rs), BATCH)]
    with ThreadPoolExecutor(5) as p:
        got = list(p.map(say, jobs))
        got += list(p.map(say, [(j[0], [r], j[2].with_suffix(f".{n}.wav")) for j, g in zip(jobs, got) if not g for n, r in enumerate(j[1])]))
    M.save(d, "synth", [c for g in got for c in g])
    print("spanish real", len(clips), "synth", sum(map(len, got)))


def halves(rows):
    """Two folds of phrases; the same phrase never lands in both."""
    texts = sorted({r["text"] for r in rows}); random.Random(3).shuffle(texts)
    a = set(texts[: len(texts) // 2])
    side = np.array([r["text"] in a for r in rows])
    return [(np.flatnonzero(side), np.flatnonzero(~side)), (np.flatnonzero(~side), np.flatnonzero(side))]


def train(en, es):
    import predictor as P
    en, es = Path(en), Path(es)
    rows, rs = (json.loads((d / "rows.json").read_text()) for d in (en, es))
    E, S = np.load(en / "emb.npz"), np.load(es / "emb.npz")
    n = len(rows)
    ri, _, rf, _ = P.load(en, "real"); si, _, sf, _ = P.load(en, "synth")
    eri, _, erf, _ = P.load(es, "real"); esi, _, esf, _ = P.load(es, "synth")
    pools = {"real": (ri, rf), "synth": (si, sf), "es-synth": (esi + n, esf)}

    def run(name, parts, Y, te, feats):
        out = en / f"stage.{name}.npz"
        if out.exists():
            return
        t0, idx, fs = time.time(), [], []
        for pool, keep in parts:
            i, f = pools[pool]
            k = np.flatnonzero(np.isin(i, keep)); idx.append(i[k]); fs += [f[j] for j in k]
        net = P.fit("embed", fs, np.concatenate(idx), Y, np.zeros(1, int), 1, 0, cuts=True, epochs=max(8, round(1500 * 64 / len(fs))))
        np.savez(out, test=te, pred=P.predict(net, [feats[i] for i in te]))
        print(name, "clips", len(fs), round(time.time() - t0), "s", flush=True)

    Y = np.concatenate([E["text"], S["text"]])
    # Spanish first: it answers the open question
    everyone = np.arange(n)
    run("es.english-only", [("real", everyone), ("synth", everyone)], Y, np.arange(len(rs)), erf)
    for f, (tr, te) in enumerate(halves(rs)):
        run(f"es.plus-synth.{f}", [("real", everyone), ("synth", everyone), ("es-synth", tr + n)], Y, te, erf)
        run(f"es.synth-only.{f}", [("es-synth", tr + n)], Y, te, erf)
    for a in M.ACCENTS:
        tr, te = M.sides(rows, a)
        order = np.random.default_rng(5).permutation(tr)
        for k in (100, 300):
            run(f"curve{k}.{a}", [("real", order[:k]), ("synth", tr)], Y, te, rf)
        run(f"pipeline.{a}", [("real", tr), ("synth", tr)], E["whisper-medium"], te, rf)
        known = np.array([i for i in tr if rows[i]["intent"] not in UNSEEN[a]])
        run(f"unseen.{a}", [("real", known), ("synth", known)], Y, te, rf)


def score(en, es):
    from sklearn.linear_model import LogisticRegression
    en, es = Path(en), Path(es)
    rows, rs = (json.loads((d / "rows.json").read_text()) for d in (en, es))
    E, S = np.load(en / "emb.npz"), np.load(es / "emb.npz")
    y, ys = (np.array([r["intent"] for r in x]) for x in (rows, rs))
    fit = lambda X, t: LogisticRegression(C=20, max_iter=3000, class_weight="balanced").fit(X, t)
    unit = lambda v: v / np.linalg.norm(v, axis=1, keepdims=True)

    def show(name, h):
        h = np.asarray(h, float)
        bs = np.random.default_rng(0).choice(h, (4000, len(h))).mean(1)
        print(f"{name:62s} {h.mean():.3f} [{np.quantile(bs, .025):.3f}, {np.quantile(bs, .975):.3f}] n={len(h)}")

    def english(tag, Yt="text", only=None):
        got = []
        for a in M.ACCENTS:
            f = en / f"stage.{tag}.{a}.npz"
            if not f.exists():
                return
            z, tr = np.load(f), M.sides(rows, a)[0]
            ok = fit(E[Yt][tr], y[tr]).predict(unit(z["pred"])) == y[z["test"]]
            new = np.isin(y[z["test"]], UNSEEN[a])
            got.append(ok if only is None else ok[new == only])
        show(f"english, {tag}{'' if only is None else ', intents never heard' if only else ', intents heard'}", np.concatenate(got))

    english("curve100"); english("curve300"); english("pipeline", "whisper-medium")
    english("unseen", only=True); english("unseen", only=False)
    m_en = fit(E["text"], y)
    for k in S.files:
        show(f"spanish transcript ({k}), matcher from English phrases", m_en.predict(S[k]) == ys)
        h = np.zeros(len(rs))
        for tr, te in halves(rs):
            h[te] = fit(np.r_[E["text"], S["text"][tr]], np.r_[y, ys[tr]]).predict(S[k][te]) == ys[te]
        show(f"spanish transcript ({k}), matcher from both languages", h)
    f = en / "stage.es.english-only.npz"
    if f.exists():
        show("spanish audio, model trained on English only", m_en.predict(unit(np.load(f)["pred"])) == ys)
    for tag in ("es.plus-synth", "es.synth-only"):
        h, done = np.zeros(len(rs)), 0
        for i, (tr, te) in enumerate(halves(rs)):
            if (f := en / f"stage.{tag}.{i}.npz").exists():
                m = fit(np.r_[E["text"], S["text"][tr]], np.r_[y, ys[tr]])
                h[te], done = m.predict(unit(np.load(f)["pred"])) == ys[te], done + 1
        if done == 2:
            show(f"spanish audio, {tag}", h)


if __name__ == "__main__":
    globals()[sys.argv[1]](*sys.argv[2:])
