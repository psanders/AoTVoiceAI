"""Stage: decide when the caller is done, and number the turns. No audio, no network, no Pipecat."""

from collections.abc import Callable

from .contracts import Heard, Reading, Turn


class TurnMerger:
    def __init__(self, read: Callable[[str], Reading]):
        self._read = read
        self._count = 0
        self._ready: list[Turn] = []
        self._early: tuple[int, str] | None = None  # the ear's turn we ended before it did, and its words
        self.pausing = False

    def answered(self, h: Heard) -> bool:
        """We already ended this turn; the ear just doesn't know yet."""
        return bool(self._early and self._early[0] == h.stream_turn)

    def hear(self, h: Heard) -> Turn | None:
        """The turn, when this event ends one."""
        if self.answered(h):
            if h.kind != "end":
                return None
            words, self._early = self._early[1], None
            more = " ".join(h.text.split()[len(words.split()):])
            # They kept talking: the first part is answered, so take the rest.
            return self._end(h, more, "ear") if more and not self._read(more).filler else None
        # The ear often corrects the last words during the pause, so look at every update.
        if h.kind == "pause" or h.kind == "update" and self.pausing and h.text:
            self.pausing = not self._read(h.text).complete
            if self.pausing:
                return None
            self._early = (h.stream_turn, h.text)
            return self._end(h, h.text, "words")
        self.pausing = False
        return self._end(h, h.text, "timeout" if h.timed_out else "ear") if h.kind == "end" and h.text else None

    def _end(self, h: Heard, text: str, by: str) -> Turn:
        self._count += 1
        t = Turn(id=self._count, text=text, ended_by=by, start_ms=h.start_ms, end_ms=h.end_ms)
        self._ready.append(t)
        return t

    def take(self, text: str, since_reply_ms: int | None = None) -> Turn:
        """Everything since the last take, as one turn. `text` is what the pipeline collected."""
        parts, self._ready = self._ready, []
        if not parts:
            self._count += 1
            return Turn(id=self._count, text=text, ended_by="text", since_reply_ms=since_reply_ms)
        return parts[-1].model_copy(update={"text": text, "start_ms": parts[0].start_ms, "since_reply_ms": since_reply_ms})
