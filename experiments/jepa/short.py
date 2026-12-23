"""Short answers, and what the agent had just asked. Spoken by macOS voices and by Deepgram (costs money, stops at LIMIT).

Usage: short.py texts <build/dental> <dev.understanding.json> <out dir> [file with more sentences to keep out]
       short.py deepgram <out dir>          needs DEEPGRAM_API_KEY; run with the project's Python; resumes where it stopped
       short.py embed <build/dental> <out dir>       after pack; run with the project's Python and PYTHONPATH=src
       short.py pack <out dir>              macOS voices, then train/ and test/ folders for turn.py
"""
import asyncio, json, os, random, re, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import numpy as np

LIMIT, PER_CHAR = 2.90, 0.030 / 1000
HELD_OUT = ["aura-2-helena-en", "aura-2-orion-en"]  # and thalia, the agent's own voice, is never used
VOICES = [f"aura-2-{v}-en" for v in """amalthea andromeda apollo arcas aries asteria athena atlas aurora callista cora cordelia delia draco
electra harmonia hera hermes hyperion iris janus juno jupiter luna mars minerva neptune odysseus""".split()]

YES = "yes|yeah|yep|yup|sure|okay|ok|uh huh|right|correct|absolutely|definitely|of course|perfect|great|sounds good|that's right|that works|that's fine|please do|yes ma'am|for sure".split("|")
YES_TAIL = "|please|go ahead|that works for me|that's right|that's correct|do that|let's do it|book that|book it for me|move it|you can cancel it|cancel that one|thank you|that sounds good|I'll take it|put me down".split("|")
NO = "no|nope|nah|no thanks|not really|no no|uh no|no sorry|actually no|no ma'am|I don't think so".split("|")
NO_TAIL = "|that's wrong|that's not it|that doesn't work|I can't do that|that's too early|that's too late|the other one|not that day|that's not what I said|don't do that".split("|")
DONE = "that's everything|that is all|that'll be it|nothing else|all set|I'm all set thanks|that's all I needed|nope nothing else|no that's everything|we're done".split("|")
STOP = "never mind|forget it|actually forget it|stop|let's not|leave it|cancel this|I changed my mind|scrap that|don't worry about it|hold off on that|let me call back later".split("|")
AGAIN = "what|sorry|pardon me|say that again|can you repeat that|come again please|what did you say|I missed that|one more time|huh what was that".split("|")
DAYS = "monday tuesday wednesday thursday friday tomorrow today".split()
TIMES = "nine|nine thirty|ten|ten thirty|eleven|eleven thirty|noon|twelve thirty|one|one thirty|two|two thirty|three|three thirty|four|four thirty".split("|")
SERVICES = ["cleaning", "checkup", "whitening"]
NAMES = "Laura Bennett|Kevin Ortiz|Susan Park|David Kim|Rachel Green|Omar Haddad|Linda Novak|Peter Walsh|Grace Liu|Tom Fischer|Nina Rossi|Carlos Vega|Anita Desai|Jack Murphy|Elena Petrova|Sam Whitaker".split("|")

# context, sentence, labels that are right. Written apart from the lists above and never spoken in training.
TEST = [(c, t, l.split()) for c, l, ts in [
    ("confirm", "affirm", "yeah that's perfect|yes book it|sure thing go for it|yep that's the one|okay let's go with that|mm hmm that's good|yes that's the right time|alright do it|yeah please|correct go ahead and book"),
    ("confirm_cancel", "affirm cancel_visit", "yes cancel it please|yeah go ahead and cancel|yep get rid of it|sure cancel it"),
    ("confirm_move", "affirm move_visit", "yes move it please|yeah switch it|okay that new time is good"),
    ("offer", "affirm inform", "yeah I can do that|that one's fine|sure that time is okay|I guess that works"),
    ("confirm", "deny", "no that's the wrong day|nope not that time|no wait that's not right|uh no I said something else|no I don't want that one"),
    ("offer", "deny", "no that won't work|nah too late for me|no I can't make that"),
    ("more", "deny goodbye", "no I'm good|nope that's all|that's it for today|no nothing more|I think that's all"),
    ("confirm", "stop_task deny", "oh never mind then|forget about it|you know what let's stop"),
    ("ask_day", "inform", "friday please|how about monday|let's say wednesday|thursday I think|maybe tuesday"),
    ("ask_time", "inform", "around ten please|two in the afternoon|let's do nine thirty|eleven is good|four if you have it"),
    ("ask_service", "inform", "a checkup please|just the cleaning|whitening I guess|it's for a cleaning"),
    ("ask_name", "inform", "Hannah Doyle|it's Marcus Reed|my name is Julia Stone|under Victor Chan please"),
    ("confirm", "repeat", "sorry what was that|can you say it again|what time did you say"),
    ("more", "thanks goodbye deny", "okay thank you|great thanks a lot"),
] for t in ts.split("|")]

norm = lambda t: re.sub(r"[^a-z' ]", "", t.lower()).strip()


def texts(build, dev, out, *more):
    build, out, rng = Path(build), Path(out), random.Random(11)
    out.mkdir(parents=True, exist_ok=True)
    ex = json.loads((build / "examples.json").read_text())
    dev = json.loads(Path(dev).read_text())
    keep_out = {norm(t) for _, t, _ in TEST} | {norm(u["text"]) for u in dev} | {norm(t) for f in more for t in Path(f).read_text().splitlines()}
    rows = {}

    def add(kind, ts):
        for t in ts:
            t = " ".join(t.split())
            if norm(t) not in keep_out:
                rows.setdefault(norm(t), {"text": t, "kind": kind})

    pairs = lambda a, b, n: rng.sample([f"{x}, {y}" if y else x for x in a for y in b], n)
    add("affirm", YES + pairs(YES, YES_TAIL, 130)); add("deny", NO + pairs(NO, NO_TAIL, 70)); add("done", DONE)
    add("stop", STOP + pairs(["actually", "you know what", "um"], STOP, 20)); add("repeat", AGAIN)
    say = lambda vs, forms, n: rng.sample([f.format(v) for v in vs for f in forms], n)
    add("day", DAYS + say(DAYS, ["{} please", "on {}", "{} works", "{} would be great", "can we do {}", "um, {}", "{} is good for me"], 38))
    add("time", TIMES + say(TIMES, ["{} please", "at {}", "{} works for me", "can I come at {}", "um, {}", "{} is fine", "{} o'clock"], 70))
    add("service", SERVICES + say(SERVICES, ["a {}", "the {} please", "I need a {}", "just a {}", "{} please", "um, the {}"], 14))
    add("name", NAMES + say(NAMES, ["it's {}", "my name is {}", "{} please", "this is {}", "under {}"], 40))
    kind = {"affirm": "affirm", "deny": "deny", "stop_task": "stop", "repeat": "repeat", "goodbye": "done", "thanks": "done", "inform": "any", "greet": "start"}
    for k, v in ex.items():
        add(kind.get(k, "start"), [t for t in v if len(t.split()) <= 5] if k in kind else rng.sample(v, 14))
    rows = list(rows.values())
    jobs = []  # which voice says which sentence; the test set comes first, so the limit can't take it away
    test = [{"text": t, "ctx": c, "ok": l, "set": "short"} for c, t, l in TEST]
    test += [{"text": u["text"], "ctx": u["context"], "ok": u["intents"] + u["also_ok"], "set": "dev"} for u in dev]
    for i, r in enumerate(test):
        jobs += [["test", i, v, r["text"]] for v in HELD_OUT]
    train = [["train", i, v, r["text"]] for i, r in enumerate(rows) for v in rng.sample(VOICES, 2 if len(r["text"].split()) <= 5 else 1)]
    rng.shuffle(train)
    (out / "texts.json").write_text(json.dumps({"train": rows, "test": test, "jobs": jobs + train}))
    print("train sentences", len(rows), "test", len(test), "clips", len(jobs) + len(train), "estimated usd", round(sum(len(j[3]) for j in jobs + train) * PER_CHAR, 2))


async def _deepgram(out):
    import httpx
    out = Path(out); clips = out / "dg"; clips.mkdir(exist_ok=True)
    book, sem, stop = out / "spend.jsonl", asyncio.Semaphore(8), []
    spent = sum(json.loads(l)["usd"] for l in book.read_text().splitlines()) if book.exists() else 0.0

    async def one(c, where, i, v, text):
        nonlocal spent
        f = clips / f"{where}-{i}-{v}.pcm"
        if f.exists() or stop:
            return
        async with sem:
            usd = len(text) * PER_CHAR
            if stop or spent + usd > LIMIT:
                stop.append("limit"); return
            spent += usd  # counted before asking, so parallel requests can't pass the limit together
            for wait in (1, 3, 8, None):
                r = await c.post("https://api.deepgram.com/v1/speak", json={"text": text}, timeout=60,
                                 params={"model": v, "encoding": "linear16", "sample_rate": 8000, "container": "none"},
                                 headers={"Authorization": f"Token {os.environ['DEEPGRAM_API_KEY']}"})
                if r.status_code != 429 and r.status_code < 500 or wait is None:
                    break
                await asyncio.sleep(wait)
            if r.status_code != 200:
                stop.append(f"{r.status_code} for {v}: {r.text[:200]}"); return
            f.write_bytes(r.content)
            with book.open("a") as b:
                b.write(json.dumps({"what": "listener speech", "usd": usd, "chars": len(text)}) + "\n")

    jobs = json.loads((out / "texts.json").read_text())["jobs"]
    async with httpx.AsyncClient(limits=httpx.Limits(max_connections=8)) as c:
        await asyncio.gather(*(one(c, *j) for j in jobs))
    print("clips", len(list(clips.iterdir())), "of", len(jobs), "usd", round(spent, 2), "stopped by", stop[:1] or "nothing")


def deepgram(out):
    asyncio.run(_deepgram(out))


def pack(out):
    from concurrent.futures import ThreadPoolExecutor
    from data import BATCH, TRAIN, say
    from minds import save
    out, rng = Path(out), random.Random(5)
    t = json.loads((out / "texts.json").read_text())
    got = {"train": [], "test": []}
    for f in sorted((out / "dg").iterdir()):
        where, i, v = f.stem.split("-", 2)
        got[where].append((int(i), v, np.frombuffer(f.read_bytes(), "<i2")))
    todo = {v: [] for v in TRAIN}
    for i, r in enumerate(t["train"]):
        for v in rng.sample(TRAIN, 2):
            todo[v].append((i, r["text"]))
    (out / "train").mkdir(exist_ok=True); (out / "test").mkdir(exist_ok=True)
    jobs = [(v, rs[a: a + BATCH], out / f"s{j}-{a}.wav") for j, (v, rs) in enumerate(todo.items()) for a in range(0, len(rs), BATCH)]
    with ThreadPoolExecutor(5) as p:
        mac = list(p.map(say, jobs))
        mac += list(p.map(say, [(j[0], [r], j[2].with_suffix(f".{n}.wav")) for j, g in zip(jobs, mac) if not g for n, r in enumerate(j[1])]))
    mac = [c for g in mac for c in g]
    print("deepgram train", len(got["train"]), "macos", len(mac), "test", len(got["test"]))
    save(out / "train", "synth", got["train"] + mac); save(out / "test", "synth", got["test"])
    for w in ("train", "test"):
        (out / w / "rows.json").write_text(json.dumps(t[w]))


# state -> which of the agent's lines ask it, by the end of the line's id in the graph
LINES = {"start": ["greeting", "common.how_help"], "more": ["common.anything_else"],
         "ask_service": ["book_visit.0", "book_visit.0.invalid"], "ask_day": ["book_visit.1", "book_visit.1.invalid", "move_visit.2", "find_opening.0", "book_visit.3.full"],
         "ask_time": ["book_visit.2", "book_visit.2.invalid", "move_visit.3"], "ask_name": ["book_visit.4", "move_visit.0", "cancel_visit.0"],
         "confirm": ["book_visit.5"], "confirm_move": ["move_visit.5"], "confirm_cancel": ["cancel_visit.2"], "offer": ["book_visit.3.taken", "move_visit.4.taken"]}
INVITES = {"start": "", "more": "deny goodbye thanks affirm", "ask_service": "inform", "ask_day": "inform", "ask_time": "inform", "ask_name": "inform",
           "confirm": "affirm deny", "confirm_move": "affirm deny", "confirm_cancel": "affirm deny", "offer": "affirm deny inform"}
PULL = 1.5  # added to the invited intents' scores: about 4.5 times likelier. Set before any test was run


def embed(build, out):
    """Text side, with the project's Python: targets, the agent's questions, and the agent folder's states.npz."""
    from aot.graph import Graph
    from aot.nlu import embed as e
    build, out = Path(build), Path(out)
    lines = Graph(**json.loads((build / "graph.json").read_text())["graph"]).lines()
    fills = [dict(day="Tuesday", time="ten", service="cleaning", offer_day="Thursday", offer_time="two thirty", current_day="Friday", current_time="nine"),
             dict(day="Wednesday", time="three thirty", service="checkup", offer_day="Monday", offer_time="eleven", current_day="Thursday", current_time="four")]
    said = [(n, lines[k].format(**f)) for n, ks in LINES.items() for k in ks for f in fills]
    v = e([t for _, t in said])
    np.savez(out / "ctx.npz", names=np.array([n for n, _ in said]), vectors=v)
    labels = np.load(build / "matcher.npz")["labels"].tolist()
    np.savez(out / "states.npz", names=np.array(list(LINES)), asked=np.array([v[[i for i, (m, _) in enumerate(said) if m == n][0]] for n in LINES]),
             prior=np.array([[PULL * (l in INVITES[n].split()) for l in labels] for n in LINES], np.float32))
    for w in ("train", "test"):
        np.savez(out / w / "emb.npz", **{"whisper-medium": e([r["text"] for r in json.loads((out / w / "rows.json").read_text())])})
    print("questions", len(said), "states", len(LINES))


if __name__ == "__main__":
    globals()[sys.argv[1]](*sys.argv[2:])
