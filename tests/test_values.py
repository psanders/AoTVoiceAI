import datetime as dt

import pytest

from aot import values as V

T = [f"{h:02d}:{m}" for h in range(9, 17) for m in ("00", "30")]
D = V.WEEKDAYS[:5]
WED = dt.date(2026, 12, 23)


@pytest.mark.parametrize("text,expecting,want", [
    ("friday at 9", False, "09:00"), ("at two thirty", False, "14:30"), ("2 pm", False, "14:00"), ("2:30 p.m.", False, "14:30"),
    ("half past ten", False, "10:30"), ("noon works", False, "12:00"), ("nine", True, "09:00"), ("nine", False, None),
    ("at 7", False, V.INVALID), ("is it 90 dollars", True, None), ("for 2 people", True, None), ("the first one", True, None),
    ("let's do 10 o'clock", False, "10:00"), ("not at 9, at 11", False, "11:00"), ("9 in the morning", False, "09:00"),
    ("at 9:10", False, V.INVALID),
    ("three thirty, she's in school until three", True, "15:30"), ("I need to be back by two", True, None),
    ("move my 10 o'clock to Friday at 11", False, "11:00"), ("maybe four", True, "16:00"),
])
def test_time(text, expecting, want):
    assert V.parse_time(V.normalize(text), T, expecting) == want


@pytest.mark.parametrize("text,want", [
    ("Friday please", "friday"), ("tomorrow", "thursday"), ("day after tomorrow", "friday"), ("Saturday", V.INVALID),
    ("move my Thursday visit to Friday", "friday"), ("move my Thursday visit", None), ("from monday to tuesday", "tuesday"),
    ("Thursday might do, since Wednesday's when I have Tommy", "thursday"), ("Thursday, because Wednesdays I have the kids", "thursday"),
    ("Friday's good", "friday"), ("my cleaning on Thursday", None), ("a cleaning for my son Tyler on Thursday", "thursday"), ("Tuesday instead of Monday", "tuesday"),
    ("Thursday, no, Friday", "friday"), ("the 25th", "friday"), ("the first one", None), ("hello", None), ("not Monday", None),
])
def test_day(text, want):
    assert V.parse_weekday(V.normalize(text), D, WED, "cleaning|checkup") == want


@pytest.mark.parametrize("text,expecting,want", [
    ("My name is Ana Perez.", False, "Ana Perez"), ("Ana Perez", True, "Ana Perez"), ("It's John Carter", True, "John Carter"),
    ("Leo. Leo Ramirez... yeah, buddy, one sec.", True, "Leo Ramirez"), ("John Carter, dear, same as it's always been", True, "John Carter"),
    ("uh put it under jake it's jake miller", True, "Jake Miller"), ("it's kevin brooks um is there parking", True, "Kevin Brooks"),
    ("Hi, it's Priya Shah, I'd like a cleaning", False, "Priya Shah"), ("Pardon?", True, None), ("Leo Ramirez — L-E-O — sorry, one sec", True, "Leo Ramirez"), ("it's pretty urgent", False, None),
    ("rachel kim should i come in early", True, "Rachel Kim"),
    ("Sure, it's Maria Lopez.", True, "Maria Lopez"), ("this is Bob and I want a cleaning", False, "Bob"), ("Friday at nine", True, None),
    ("I don't want to give my name", True, None), ("this is a problem", False, None), ("Ana Perez", False, None),
])
def test_name(text, expecting, want):
    assert V.parse_name(text, expecting) == want
