"""One plain sentence or two about how a turn was answered. No LLM: it only says what the stages did."""

from .contracts import Line, Reading, Route


def tell(reading: Reading, route: Route, tools: list[tuple[str, str]], lines: list[Line], llm: bool = False, rescued: bool = False,
         slot: str = "") -> str:
    """`slot` is what we had asked for, the name of an open value."""
    got = [_plain(slot if k == "open" else k) for k in reading.values if k != "choice"]
    if route.lane == "quiet":
        return "That wasn't for the agent, so it stayed quiet." if reading.aside else "Nothing new to answer, so it stayed quiet."
    if route.lane == "again":
        return "The caller talked over the answer, so it was said again."
    if not lines:
        return "The caller spoke again before there was an answer."
    if llm and not rescued:
        back = lines[-1].pcm is not None and lines[0].pcm is None
        return "This wasn't planned for, so the live LLM answered." + (" Then back to the graph." if back else "")
    if tools:
        name, outcome = tools[-1]
        did = f"{_plain(name).capitalize()}: {_plain(outcome)}."
    elif all(got) and got and "off_map" not in reading.intents:
        did = f"Got the {_list(got)}."
    else:
        did = "The graph had the answer."
    return f"{did} {'The live LLM only worked out what they meant.' if rescued else 'No LLM.'} {_voice(lines)}"


def _voice(lines: list[Line]) -> str:
    live = [x for x in lines if x.pcm is None]
    if not live:
        return "Every word was recorded before the call."
    if len(live) == len(lines):
        return "It was spoken live."
    return "Only one sentence was spoken live." if len(live) == 1 else f"{len(live)} of {len(lines)} sentences were spoken live."


def _plain(name: str) -> str:
    return name.replace("_", " ")


def _list(names: list[str]) -> str:
    return names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]
