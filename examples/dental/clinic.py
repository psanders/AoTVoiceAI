"""A fake calendar for one week. Each call gets its own copy, so evals can check what changed."""

import difflib

DAYS = ["monday", "tuesday", "wednesday", "thursday", "friday"]
TIMES = [f"{h:02d}:{m}" for h in range(9, 17) for m in ("00", "30")]


class Backend:
    def __init__(self):
        self.visits = {
            "Maria Lopez": {"service": "cleaning", "day": "thursday", "time": "10:00"},
            "John Carter": {"service": "checkup", "day": "tuesday", "time": "14:00"},
            "Emily Stone": {"service": "whitening", "day": "monday", "time": "11:30"},
        }
        # Wednesday is full. Friday morning opens at 10:30.
        self.blocked = {("wednesday", t) for t in TIMES} | {("friday", t) for t in ("09:00", "09:30", "10:00")}
        self.log = []

    def _open(self, day, time):
        return (day, time) not in self.blocked and all((v["day"], v["time"]) != (day, time) for v in self.visits.values())

    def _find(self, name):
        by = {k.lower(): k for k in self.visits}
        hit = difflib.get_close_matches(name.lower(), by, 1, 0.75)  # STT spells names its own way
        if not hit:
            hit = [k for k in by if name.lower() in k.split()][:1]
        return by[hit[0]] if hit else None

    def check_availability(self, day, time):
        if self._open(day, time):
            return "open", {}
        free = [t for t in TIMES if self._open(day, t)]
        if not free:
            return "full", {}
        near = min(free, key=lambda t: abs(TIMES.index(t) - TIMES.index(time)))
        return "taken", {"offer_day": day, "offer_time": near}

    def first_opening(self, day):
        free = [t for t in TIMES if self._open(day, t)]
        return ("found", {"first_time": free[0]}) if free else ("full", {})

    def book_visit(self, service, day, time, name):
        self.visits[name] = {"service": service, "day": day, "time": time}
        return "booked", {}

    def find_visit(self, name):
        k = self._find(name)
        if not k:
            return "not_found", {}
        v = self.visits[k]
        return "found", {"current_service": v["service"], "current_day": v["day"], "current_time": v["time"]}

    def move_visit(self, name, day, time):
        self.visits[self._find(name)].update(day=day, time=time)
        return "moved", {}

    def cancel_visit(self, name):
        del self.visits[self._find(name)]
        return "canceled", {}
