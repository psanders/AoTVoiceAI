"""The messages between stages. A stage takes one, gives the next, and knows nothing else about its neighbors.

ears > Heard > TurnMerger > Turn > Reader > Reading > Router > Route > graph or live LLM > Speech > VoiceRouter > Line

They are frozen and refuse unknown fields, so a stage that breaks the contract fails where it happened.
"""

from dataclasses import dataclass
from typing import Literal

from pydantic import BaseModel, ConfigDict


class Message(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class CallState(Message):
    """Where the call is. The graph owns it; the other stages only see this copy."""
    task: str | None = None
    asked: Literal["none", "slot", "confirm", "offer", "change", "more"] = "none"
    slot: str = ""
    """The slot we asked for, when `asked` is "slot"."""
    known: dict[str, str] = {}
    part: str = ""
    """The part of a name we have, while we wait for the rest."""
    wrong: str = ""
    """What we had for an open slot, such as a name, before the caller said it was wrong."""
    just_answered: list[str] = []
    """The questions our last line answered."""


class Heard(Message):
    """One event from an ear. Times are positions in the call's audio, never the time of arrival."""
    kind: Literal["start", "update", "pause", "resume", "end"]
    """pause: the caller may be done. end: the ear is sure, or gave up waiting."""
    text: str = ""
    stream_turn: int
    """The ear's own turn number. Only the merger numbers the turns of the call."""
    start_ms: int = 0
    end_ms: int = 0
    timed_out: bool = False


class Turn(Message):
    """What the caller said, once they are done."""
    id: int
    text: str
    ended_by: Literal["words", "ear", "timeout", "text"]
    """words: the sentence was complete. text: it never was audio."""
    start_ms: int = 0
    end_ms: int = 0
    since_reply_ms: int | None = None
    """How long after our last reply began they started speaking."""


class Reading(Message):
    """What a sentence means, given where the call is."""
    intents: list[str]
    values: dict[str, str]
    complete: bool
    """They have said something we can act on, so there is no need to wait for more."""
    aside: bool
    """Not meant for us: "hang on, guys"."""
    filler: bool
    """Changes nothing: "please do" after a yes."""


class Route(Message):
    lane: Literal["graph", "llm", "quiet", "again", "sorry"]
    """again: repeat our last reply. sorry: say we didn't get it."""
    why: str


class Ask(Message):
    """One turn for the live LLM."""
    today: str
    state: CallState
    asking: str | None
    asked: int = 0
    """How many times in a row we asked it already."""
    """The question the graph is waiting on."""
    talk: list[tuple[str, str]]


class Go(Message):
    """The live LLM hands the turn back to the graph."""
    topic: str | None
    details: dict[str, str] = {}


class Speech(Message):
    """One sentence to say."""
    turn: int
    text: str
    voice: str


class Playing(Message):
    """A sentence starts playing."""
    turn: int
    text: str
    live: bool
    """Spoken by TTS now, instead of a recording."""
    secs: float | None = None
    """How long it lasts, when we know."""


class Done(Message):
    """How a turn was answered."""
    turn: int
    llm: bool
    tools: list[tuple[str, str]]
    """Each tool we used and what came back."""
    think_ms: int
    """From the caller's words to our first sentence, without recognizing or playing audio."""


class Waited(Message):
    """How long an answer took, measured in the caller's browser."""
    turn: int
    ms: int
    """From their last sound to our first: what the caller feels, with the time to recognize the speech."""
    response_ms: int
    """From the end of their turn to our first sound: the agent's own part, and what the playground shows."""


@dataclass
class Line:
    """A sentence ready to play. `pcm` is a recording; without it the text is spoken live."""
    text: str
    pcm: bytes | None = None
