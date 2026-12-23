"""Does the runtime understand phrasings it has never seen?"""

import datetime as dt
import time

from ..bundle import Bundle
from ..config import Agent
from ..graph import OFF_MAP
from ..reader import Reader
from ..runtime import Runtime
from ..values import INVALID, kind
from .cases import CONTEXTS

MONDAY = dt.date(2026, 12, 21)


def grade(u: dict, declined: bool, t, graph, before: dict, after: dict, used: set) -> str:
    """right, missed (sent to the fallback) or wrong (the caller hears the wrong thing)."""
    want, ok = set(u["intents"]), set(u["intents"]) | set(u["also_ok"])
    if declined:
        return "right" if OFF_MAP in ok else "missed"
    # "durations" also answers "duration_checkup", and the other way around.
    ok |= {a for a in graph.answers for w in ok if w in graph.answers and ("_" in a) != ("_" in w)
           and a.split("_")[0].rstrip("s") == w.split("_")[0].rstrip("s")}
    real = set(graph.tasks) | set(graph.answers)
    got = set(t.intents) & real
    if want == {OFF_MAP}:
        return "right" if got and got <= ok else "wrong"
    if got - ok:
        return "wrong"
    if want & real and not got & ok:
        return "wrong"
    changed = {"name" if kind(graph.slots[s]) == "open" else kind(graph.slots[s]) for s in after if after[s] != before.get(s)}
    open_days = next(s["enum"] for s in graph.slots.values() if kind(s) == "weekday")
    open_times = next(s["enum"] for s in graph.slots.values() if kind(s) == "time")
    for k, allowed in (("weekday", open_days), ("time", open_times), ("choice", None), ("name", None)):
        if ("open" if k == "name" else k) not in used:
            continue  # this task has no use for it
        w, g = u[k].lower(), t.values.get("open" if k == "name" else k, "").lower()
        if allowed and w and w not in allowed:
            w = INVALID
        if not w and k not in changed:
            continue  # heard a value nobody asked about, and nothing changed
        if w != g and (w or g != INVALID):
            return "wrong"
    if want == {"affirm"} | want & ok and "affirm" in want and "deny" in t.intents or want == {"deny"} and "affirm" in t.intents:
        return "wrong"
    return "right"


def run(agent: Agent, bundle: Bundle, cases: list[dict]) -> dict:
    reader, rows = Reader(bundle.graph, bundle.matcher, MONDAY), []
    for u in cases:
        rt = Runtime(bundle.graph, agent.backend())
        for before in CONTEXTS[u["context"]][0]:
            rt.take(before, reader.read(before, rt.state()))
        was, task = dict(rt.slots), rt.task
        start = time.perf_counter()
        t = reader.read(u["text"], rt.state())
        ms = (time.perf_counter() - start) * 1000
        declined = not t.aside and rt.take(u["text"], t).declined
        task = rt.task or task
        used = {kind(bundle.graph.slots[s.slot]) for s in task.steps if s.kind == "collect"} if task else set()
        rows.append({**u, "grade": grade(u, declined, t, bundle.graph, was, rt.slots, used), "got": t.intents, "got_slots": t.values, "ms": ms})
    n = len(rows)
    ms = sorted(r["ms"] for r in rows)
    count = lambda g, rs=rows: sum(r["grade"] == g for r in rs)
    on_map = [r for r in rows if OFF_MAP not in r["intents"]]
    return {
        "cases": n, "right": round(count("right") / n, 3), "missed": round(count("missed") / n, 3), "wrong": round(count("wrong") / n, 3),
        "right_when_on_map": round(count("right", on_map) / len(on_map), 3),
        "median_ms": round(ms[n // 2], 1), "p95_ms": round(ms[int(n * 0.95)], 1), "rows": rows,
    }
