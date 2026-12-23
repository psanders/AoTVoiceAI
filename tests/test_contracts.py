"""Stages may share messages, never each other."""

import ast
from pathlib import Path

import pytest
from pydantic import ValidationError

from aot.contracts import Turn

SRC = Path(__file__).parents[1] / "src/aot"
MAY_USE = {
    "contracts": set(),
    "turns": {"contracts"},
    "router": {"contracts"},
    "reader": {"contracts", "values", "graph"},
    "runtime": {"contracts", "values", "graph"},
    "fallback": {"contracts", "config", "graph", "spend"},
    "voice": {"contracts", "tts"},
}


@pytest.mark.parametrize("stage", MAY_USE)
def test_a_stage_does_not_import_another(stage):
    used = set()
    for n in ast.walk(ast.parse((SRC / f"{stage}.py").read_text())):
        if isinstance(n, ast.ImportFrom) and n.level:
            used |= {n.module.split(".")[0]} if n.module else {a.name for a in n.names}
    assert used <= MAY_USE[stage]


def test_messages_refuse_what_they_do_not_know():
    with pytest.raises(ValidationError):
        Turn(id=1, text="x", ended_by="words", intent="book")
    with pytest.raises(ValidationError):
        Turn(id=1, text="x", ended_by="guess")
