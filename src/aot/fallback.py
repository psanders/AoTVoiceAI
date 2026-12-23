"""Stage: the live LLM, for one turn the graph declined."""

import json
import re
from collections.abc import AsyncIterator

import anthropic

from . import spend
from .config import Agent
from .contracts import Ask, Go
from .graph import Graph

PROMPT = """

---
A program is running this call from a script and got stuck on the caller's last words. Handle that one turn. Write one of:

GO {"topic": "...", "details": {...}}
  when the caller wants something the script covers, or gave a detail it can use. The script takes over.
SAY <one or two short spoken sentences>
  otherwise. Use only facts from above, and if you don't know, say so. Answer what they really want to know. When they can't
  decide or ask what is right for them, never just say it is fine: give them something that helps to choose, such as what each
  option is in a few plain words, or how they differ in price or time. ENDING Plain text, numbers as words.

Topics:
TOPICS
- continue: the caller only gave details

Details you may include, only when the caller said them:
DETAILS

Write nothing before GO or SAY, and nothing after."""


TWICE = 2
NO_QUESTION = "Don't ask a question and don't offer to do\n  anything: the program asks its own question right after you."
OWN_QUESTION = ("The caller has heard the script's question several times, so it won't\n  be asked again. End with your own short "
                "question that makes it easy to answer, in other words.")


def sentences(buffer: str) -> tuple[list[str], str]:
    parts = re.split(r"(?<=[.!?])\s+", buffer)
    return parts[:-1], parts[-1]


def parse_go(raw: str) -> Go | None:
    try:
        d = json.JSONDecoder().raw_decode(raw.strip())[0]
        topic, details = d.get("topic"), d.get("details") or {}
        return Go(topic=topic if isinstance(topic, str) else None, details={k: v for k, v in details.items() if isinstance(v, str) and v})
    except (ValueError, AttributeError):
        return None


class LiveLLM:
    def __init__(self, agent: Agent, graph: Graph, client: anthropic.AsyncAnthropic):
        self.model, self.client = agent.model, client
        topics = "\n".join(f"- {k}: {v}" for k, v in graph.intents().items() if k not in ("greet", "inform", "thanks"))
        details = "\n".join(f"- {k}: {', '.join(s['enum']) if 'enum' in s else s.get('description', 'text')}" for k, s in graph.slots.items())
        self.system = agent.system_prompt + PROMPT.replace("TOPICS", topics).replace("DETAILS", details)
        self.usd = 0.0
        """What the last answer cost."""

    async def answer(self, ask: Ask) -> AsyncIterator[str | Go]:
        """Sentences to say, or one Go."""
        spend.check()
        state = {"task": ask.state.task, "known": ask.state.known, "the script was asking": ask.asking}
        talk = "\n".join(f"{who}: {what}" for who, what in ask.talk)
        self.usd, buf, mode = 0.0, "", ""
        end = OWN_QUESTION if ask.asked >= TWICE else NO_QUESTION
        keep = lambda s: s and (ask.asked >= TWICE or not s.endswith("?"))  # one question per reply: the recorded one, or this
        async with self.client.messages.stream(
            model=self.model, max_tokens=300, thinking={"type": "disabled"},
            system=[{"type": "text", "text": self.system.replace("ENDING", end), "cache_control": {"type": "ephemeral"}}],
            messages=[{"role": "user", "content": f"Today is {ask.today}.\nScript state: {json.dumps(state)}\n\nThe call so far:\n{talk}"}],
        ) as s:
            async for chunk in s.text_stream:
                buf += chunk
                if not mode and (m := re.match(r"\s*(GO|SAY)\b\s*", buf)):
                    mode, buf = m.group(1), buf[m.end():]
                if mode == "SAY":
                    ready, buf = sentences(buf)
                    for r in ready:
                        if keep(r):
                            yield r
            r = await s.get_final_message()
        self.usd = spend.llm("fallback", self.model, r.usage)
        if mode == "SAY" and keep(buf.strip()):
            yield buf.strip()
        if mode == "GO" and (go := parse_go(buf)):
            yield go
