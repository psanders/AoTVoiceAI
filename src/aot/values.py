"""Slot values without a model: what kind they are, how to hear them, how to say them."""

import datetime as dt
import re
from difflib import SequenceMatcher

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


def _dropped(before: str) -> bool:
    """The value that follows is one the caller does not want ("not a", "instead of the")."""
    return bool(re.search(r"\b(not|instead of|rather than|n't do|can't (make|do)( it)?)( (on|a|an|the|at|my))?\s*$", before))


def find_weekdays(t: str, today: dt.date, nouns: str = "") -> list[tuple[int, str]]:
    """Every day mentioned, with its position. Days the caller only uses to name an existing visit are skipped."""
    out = []
    nouns = "visit|appointment|booking|one" + ("|" + nouns if nouns else "")
    for m in re.finditer(r"\b(" + "|".join(WEEKDAYS) + r")\b(?!'s\b(?! (good|fine|great|better|ok|okay|perfect)))", t):
        # "Wednesdays I have the kids" is about the caller's week, not the visit.
        before, after = t[: m.start()], t[m.end():]
        if _dropped(before) or re.search(r"(\bfrom|\bmy|\bmy (\w+ )?(" + nouns + r") (on|for|is|is on)|\bthe one on)\s*$", before) or re.match(
            r"('s)?\s+(" + nouns + r")\b", after) and re.search(r"\b(my|the)\s*$", before):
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


def parse_weekday(t: str, values: list[str], today: dt.date, nouns: str = "") -> str | None:
    days = find_weekdays(t, today, nouns)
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
    # "my ten o'clock on Thursday to Friday": only what comes after "to Friday" can be the new time.
    if m := re.search(r"\bto (" + "|".join(WEEKDAYS) + r"|tomorrow)\b", t):
        t = t[m.start():]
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
        if _dropped(t[: m.start()]) or re.search(r"\b(until|till|til|by|before|(class|work|school|meeting)( is)? at)\s*$", t[: m.start(2)]):
            continue  # about the caller's day, not the visit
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
            m = [x for x in re.finditer(r"\b" + re.escape(w.lower()) + r"(s|es)?\b", t) if not _dropped(t[: x.start()])]
            if m and (best is None or (m[-1].start(), len(w)) > best[:2]):
                best = (m[-1].start(), len(w), value)
    return best[2] if best else None


_LEAD = r"(?:my name is|my name's|the name is|the name's|name is|under the name of|under the name|put it under|it's under|under|this is)"
_SOFT = r"(?:it's|it is|that's|that would be|i'm|i am|it's for|for)"
_FILLER = r"(?:(?:oh|sure|yes|yeah|yep|okay|ok|um|uh|er|well|now|so|of course|hi|hello|hey)\b[\s,]*)*"
_NOT_NAME = set("""a an the and or but calling looking trying hoping going not sorry sure yes no yeah yep nope okay ok fine good just
here there to in at on it that this i you we me my your is are was can could would will do does please thanks thank hi hello hey um uh
well so actually want need have like about what when where how who why which one two three booked booking visit appointment new patient
free available all done set it's that's i'm i've i'd i'll what's he she they with for under from of same again dear honey pardon what
never mind nothing whatever anything something put name spelled capital goodbye bye wait hold hang let's can't don't won't maybe
still already again right great perfect problem emergency really very pretty bit quick late early now then tomorrow today morning
afternoon noon should did has had been be if because cause does going gonna thirteen fourteen fifteen sixteen seventeen eighteen
nineteen twenty thirty forty fifty hundred o'clock am pm noon half past quarter correct ah oh""".split()) | set(WEEKDAYS) | set(ONES)


def _name_words(s: str) -> list[str]:
    words = []
    for w in s.split():
        w = w.strip(".,'’-")
        if not w or w.lower() in _NOT_NAME or not re.fullmatch(r"[^\W\d_]{2,}(['’-][^\W\d_]+)*", w):
            break
        words.append(w)
    return words


def parse_name(text: str, expecting: bool = False) -> str | None:
    """A name after "my name is", or a reply that is only a name when we just asked for it."""
    raw = re.sub(r"\s+", " ", re.sub(r"\.{2,}|…|\s*[—–]\s*|\s-\s", ". ", text.replace("’", "'")))
    found: list[tuple[int, int, str]] = []  # how explicit, words, name
    for m in re.finditer(r"\b" + _LEAD + r"\s+(?:" + _SOFT + r"\s+)?", raw, re.I):
        words = _name_words(re.split(r"[.,?!;]", raw[m.end():])[0])[:3]
        # "this is urgent" and "under insurance" are not names, so ask for a capital unless we expect one.
        if words and (expecting or words[0][0].isupper() or "name" in m.group().lower()):
            found.append((2, len(words), " ".join(words)))
    for m in re.finditer(r"\b" + _SOFT + r"\s+", raw, re.I):
        words = _name_words(re.split(r"[.,?!;]", raw[m.end():])[0])[:3]
        if words and all(w[0].isupper() for w in words) and (expecting or len(words) > 1):
            found.append((2, len(words), " ".join(words)))
    if expecting:
        for clause in re.split(r"[.,?!;]\s*|\s+(?:and|but)\s+|\s+(?=it's |that's )", raw):
            c = re.sub(r"^" + _FILLER, "", clause.strip(), flags=re.I)
            c = re.sub(r"^" + _SOFT + r"\s+", "", c, flags=re.I).strip()
            words = _name_words(c)
            if words and len(words) <= 3 and (len(words) == len(c.split()) or len(words) == 2):
                found.append((1, len(words), " ".join(words)))
    if not found:
        return None
    name = max(found, key=lambda f: (min(f[1], 2), f[0]))[2]
    name = re.sub(r"\b(\w+)(?: \1\b)+", r"\1", name, flags=re.I)  # "Leo, Leo Ramirez"
    return " ".join(w[0].upper() + w[1:] for w in name.split())


_AS_IN = re.compile(r"\b([a-z])\s+(?:as in|for|like)\s+\w+", re.I)
_LETTERS = re.compile(r"(?<![\w'])[a-z](?:[\s,.-]+[a-z](?![\w']))+", re.I)


def spelled(text: str) -> tuple[list[str], str]:
    """Words the caller spelled out ("s o f i a", "f as in Frank", "double t"), and the rest of the sentence."""
    t = _AS_IN.sub(r"\1", re.sub(r"\bdouble[\s-]+([a-z])\b", r"\1 \1", text, flags=re.I))
    runs = [re.sub(r"[^a-z]", "", m.group().lower()) for m in _LETTERS.finditer(t)]
    return ([r for r in runs if len(r) > 2], _LETTERS.sub(" ", t)) if any(len(r) > 2 for r in runs) else ([], text)


def _alike(a: str, b: str) -> float:
    return SequenceMatcher(None, a.lower(), b.lower()).ratio()


def _spell_into(name: str, run: str) -> str:
    """Put spelled letters where they belong: in place of the word they resemble, or of the whole name."""
    words = name.split()
    if not words:
        return run.capitalize()
    if any(w.lower().startswith(run) for w in words):
        return name  # already right, or they were cut off before the last letters
    options = []
    for r in (run, run[1:]) if len(run) > 3 else (run,):  # "with an o s o f i a"
        options += [(_alike(r, w), len(r), [*words[:i], r.capitalize(), *words[i + 1 :]]) for i, w in enumerate(words)]
        if len(words) == 2:
            cut = max(range(1, len(r)), key=lambda c: _alike(r[:c], words[0]) + _alike(r[c:], words[1]))
            options.append((_alike(r, "".join(words)), len(r), [r[:cut].capitalize(), r[cut:].capitalize()]))
    return " ".join(max(options)[2])


def fix_name(text: str, before: str, asked: bool) -> str | None:
    """The name after a correction. INVALID when the caller only says that it is wrong, None when they don't talk about it.

    `asked`: we just asked for the name, so a bare word is one."""
    runs, rest = spelled(text)
    rest = re.sub(r"\b(?:and )?not [A-Z][\w'-]*", " ", rest.replace("’", "'"))  # "Sofia, not Safia"
    rest = re.sub(r"^\W*(?:(?:no|nope|yes|yeah|actually|sorry|but)\b[\s,.]*)+", "", rest, flags=re.I)
    said = parse_name(rest, True)
    if runs:  # "Priya, p r i y a, Nair"
        said = max(said or "", parse_name(re.sub(r"[\s,.]+", " ", rest), True) or "", key=lambda n: len(n.split()))
    if said and not asked and not all(re.search(r"\b" + re.escape(w) + r"\b", rest) for w in said.split()):
        said = None  # "go ahead" has no capitals, so it is not a name
    words = before.split()
    if said and " " not in said and len(words) > 1:
        i = max(range(len(words)), key=lambda i: _alike(said, words[i]))
        if m := re.search(r"\b(first|last|sur)\s?name\b", rest, re.I):
            i = 0 if m.group(1).lower() == "first" else len(words) - 1
        elif _alike(said, words[i]) < 0.5:
            i = -1
        said = " ".join([*words[:i], said, *words[i + 1 :]]) if i >= 0 else said if asked or runs else None
    elif said and " " not in said and not asked and not runs and _alike(said, before) < 0.5:
        said = None
    if runs:
        fits = lambda n: max((_alike(r, w) for r in runs for w in [*n.split(), n.replace(" ", "")]), default=0)
        name = max(before, said or "", key=fits)
        for r in runs:
            name = _spell_into(name, r)
        return name
    if said:
        return said
    for s in re.split(r"(?<=[.?!])\s+", re.sub(r"^\W*no\b[.,\s]+(?=(the|my) name\W*$)", "wrong ", text, flags=re.I)):
        if re.search(r"(?<!other )\bname\b(?! of)", s, re.I) and re.search(r"\b(not|isn't|wrong|incorrect|misspelled)\b", s, re.I):
            return INVALID
    return None
