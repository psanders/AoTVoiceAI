"""Which weekday is in each phrase, by the runtime's own rules. Run with the project's Python.

Usage: value_labels.py <data dir>
"""
import datetime as dt, json, sys
from pathlib import Path

from aot import values as V

DAYS = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]


def day(text):
    got = V.parse_weekday(V.normalize(text), DAYS, dt.date(2026, 12, 21), "")
    return got if got in DAYS else "none"


d = Path(sys.argv[1])
said = {n: [day(r["text"]) for r in json.loads((d / f"{n}.json").read_text())] for n in ("train", "test")}
said["whisper"] = [day(t) for t in json.loads((d / "test.whisper.json").read_text())]
(d / "weekday.json").write_text(json.dumps(said))
from collections import Counter
for k, v in said.items():
    print(k, Counter(v))
