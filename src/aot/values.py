"""Slot values without a model: what kind they are, how to hear them, how to say them."""

import datetime as dt
import re

WEEKDAYS = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]
ONES = "zero one two three four five six seven eight nine ten eleven twelve".split()
NUM = {w: i for i, w in enumerate(ONES)}
ORD = {w: i for i, w in enumerate(
    "first second third fourth fifth sixth seventh eighth ninth tenth eleventh twelfth thirteenth fourteenth "
    "fifteenth sixteenth seventeenth eighteenth nineteenth twentieth".split(), 1)}
INVALID = "__invalid__"


def kind(schema: dict) -> str:
    """weekday | time | choice | open, from the tool's JSON schema."""
    values = schema.get("enum")
    if not values:
        return "open"
    if all(v in WEEKDAYS for v in values):
        return "weekday"
    if all(re.fullmatch(r"\d\d:\d\d", v) for v in values):
        return "time"
    return "choice"


def spoken(schema: dict, value: str) -> str:
    k = kind(schema)
    if k == "weekday":
        return value.capitalize()
    if k == "time":
        h, m = map(int, value.split(":"))
        if (h, m) == (12, 0):
            return "noon"
        hour = ONES[(h - 1) % 12 + 1]
        minute = {0: "", 15: " fifteen", 30: " thirty", 45: " forty-five"}.get(m, f" {m}")
        return hour + minute
    return value.replace("_", " ")


def normalize(text: str) -> str:
    t = text.lower().replace("’", "'")
    t = re.sub(r"\b([ap])\.\s?m\b\.?", r"\1m", t)
    return re.sub(r"[^\w\s:'?.!,]", " ", t)


def find_weekdays(t: str, today: dt.date) -> list[tuple[int, str]]:
    """Every day mentioned, with its position. Days the caller only uses to name an existing visit are skipped."""
    out = []
    for m in re.finditer(r"\b(" + "|".join(WEEKDAYS) + r")s?\b", t):
        before, after = t[: m.start()], t[m.end():]
        if re.search(r"(\bfrom|\bmy|\bnot( on)?|n't do|can't make( it)?( on)?)\s*$", before) or re.match(
            r"('s)?\s+(visit|appointment|cleaning|checkup|one|booking)\b", after) and re.search(r"\b(my|the)\s*$", before):
            continue
        out.append((m.start(), m.group(1)))
    for pat, delta in ((r"\bday after tomorrow\b", 2), (r"(?<!after )\btomorrow\b", 1), (r"\btoday\b", 0)):
        for m in re.finditer(pat, t):
            out.append((m.start(), WEEKDAYS[(today.weekday() + delta) % 7]))
    for m in re.finditer(r"\bthe (\d{1,2})(?:st|nd|rd|th)\b|\bthe (" + "|".join(ORD) + r")\b(?! (one|time|opening|slot|available))", t):
        n = int(m.group(1)) if m.group(1) else ORD[m.group(2)]
        hit = [today + dt.timedelta(days=i) for i in range(8) if (today + dt.timedelta(days=i)).day == n]
        if m.group(1) or hit and m.group(2) not in ("first", "second", "third"):
            out.append((m.start(), WEEKDAYS[hit[0].weekday()] if hit else INVALID))
    return sorted(out)


def parse_weekday(t: str, values: list[str], today: dt.date) -> str | None:
    days = find_weekdays(t, today)
    if not days:
        return None
    # "Thursday, no, Friday" and "from Thursday to Friday": the last one wins.
    day = days[-1][1]
    return day if day in values else INVALID


_H = r"(\d{1,2}|" + "|".join(ONES[1:]) + r")"
_M = r"(?::(\d\d)|[ -](fifteen|thirty|forty[ -]five|15|30|45))?"


def _hour(s: str) -> int:
    return int(s) if s.isdigit() else NUM[s]


def parse_time(t: str, values: list[str], expecting: bool = False) -> str | None:
    found: list[tuple[int, int, int, str]] = []  # position, hour, minute, half of the day
    for m in re.finditer(r"\b(noon|midday)\b", t):
        found.append((m.start(), 12, 0, "pm"))
    spans = []
    for m in re.finditer(r"\b(half past|quarter past|quarter to) " + _H + r"\b", t):
        h, spans = _hour(m.group(2)), spans + [m.span()]
        found.append((m.start(), *{"half past": (h, 30), "quarter past": (h, 15), "quarter to": ((h - 2) % 12 + 1, 45)}[m.group(1)], ""))
    for m in re.finditer(r"\b(at|around|about|for|by|to|say|make it|the)?\s?\b" + _H + _M + r"\b(?!:)(\s?o'?\s?clock)?\s?(am|pm|in the morning|in the afternoon)?", t):
        if any(a <= m.start(2) < b for a, b in spans):
            continue
        lead, h, m1, m2, clock, half = m.groups()
        after = t[m.end():]
        if re.match(r"\s*(dollars|minutes|hours|days|people|kids|visits|appointments|weeks|of|st|nd|rd|th|year)\b", after):
            continue
        strong = m1 or m2 or clock or half or lead in ("at", "around", "about", "by", "say", "make it")
        if not (strong or expecting):
            continue
        if not strong and h == "one" and not re.fullmatch(r"\W*(maybe |how about |um )?one\W*(please)?\W*", t):
            continue  # "the first one", "that one"
        hour = _hour(h)
        if not 1 <= hour <= 23:
            continue
        minute = int(m1) if m1 else {None: 0, "fifteen": 15, "15": 15, "thirty": 30, "30": 30}.get(m2, 45)
        found.append((m.start(), hour, minute, (half or "").replace("in the morning", "am").replace("in the afternoon", "pm")))
    if not found:
        return None
    _, h, minute, half = sorted(found)[-1]
    options = [h] if h > 12 else [h % 12, h % 12 + 12]
    if half == "am":
        options = options[:1]
    elif half == "pm":
        options = options[-1:]
    for o in options:
        if f"{o:02d}:{minute:02d}" in values:
            return f"{o:02d}:{minute:02d}"
    return INVALID


def parse_choice(t: str, synonyms: dict[str, list[str]]) -> str | None:
    best = None
    for value, words in synonyms.items():
        for w in {value.replace("_", " "), *words}:
            m = list(re.finditer(r"\b" + re.escape(w.lower()) + r"(s|es)?\b", t))
            if m and (best is None or (m[-1].start(), len(w)) > best[:2]):
                best = (m[-1].start(), len(w), value)
    return best[2] if best else None


_NAME_LEAD = r"(?:my name is|my name's|the name is|the name's|name is|it's under|it is under|it's for|under the name(?: of)?|under|this is|i am|i'm|it's|it is|that's|that would be|for)"
_NOT_NAME = set("a an the and or but calling looking trying hoping going not sorry sure yes no yeah okay ok fine good just here there to in at on it that this i you we me my your is are was can could would will do does please thanks thank hi hello hey um uh well so actually want need have like about what when where how who why which one booked booking visit appointment cleaning checkup whitening new patient free available all done set".split()) | set(WEEKDAYS)


def parse_name(text: str, expecting: bool = False) -> str | None:
    """A name after "my name is", or the whole reply when we just asked for it."""
    raw = re.sub(r"[^\w\s'’.,-]", " ", text).strip()
    m = re.search(r"\b(?:my name is|my name's|the name is|the name's|name is|under the name of|under the name|under|this is)\s+(.+)", raw, re.I)
    cand = m.group(1) if m else None
    if cand is None and expecting:
        cand = re.sub(r"^(?:(?:oh|sure|yes|yeah|okay|ok|um|uh|well|of course|hi|hello)[\s,.]+)*", "", raw, flags=re.I)
        cand = re.sub(r"^" + _NAME_LEAD + r"\s+", "", cand, flags=re.I)
    if not cand:
        return None
    words = []
    for w in re.split(r"[.,]\s|\s+", cand):
        w = w.strip(".,'’-")
        if not w or w.lower() in _NOT_NAME or not re.fullmatch(r"[^\W\d_][\w'’-]*", w):
            break
        words.append(w)
    limit = 3 if m or expecting else 0
    if not words or len(words) > limit + 1:
        return None
    if expecting and not m and len(re.findall(r"\w+", cand)) > len(words) + 3:
        return None  # a sentence, not a name
    return " ".join(w[0].upper() + w[1:] for w in words)
