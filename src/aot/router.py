"""Stage: who takes this turn. Only the graph knows what it can handle, so it may decline and the turn comes back here."""

from .contracts import Reading, Route, Turn

SAME_BREATH_MS = 1000  # words this soon after our reply starts can't be an answer to it


class Router:
    def __init__(self, llm: bool):
        self.llm = llm

    def route(self, turn: Turn, reading: Reading) -> Route:
        if turn.since_reply_ms is not None and turn.since_reply_ms < SAME_BREATH_MS and reading.filler:
            return Route(lane="again", why="they talked over our reply without changing it")
        if reading.aside:
            return Route(lane="quiet", why="not meant for us")
        return Route(lane="graph", why="first choice")

    def declined(self) -> Route:
        return Route(lane="llm", why="the graph declined") if self.llm else Route(lane="sorry", why="the graph declined and the LLM is off")
