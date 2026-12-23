import json
import time
from pathlib import Path

import anthropic

from .. import spend
from ..bundle import Bundle
from ..config import Agent
from . import calls, cases, understanding

RUNS = Path(__file__).parents[3] / "runs"


async def run_evals(agent: Agent, path: Path, which: str, only: str | None, quiet: bool, limit: int = 8) -> None:
    bundle, before, out = Bundle(path), spend.total(), {}
    async with anthropic.AsyncAnthropic(max_retries=5) as client:
        if only in (None, "understanding"):
            r = understanding.run(agent, bundle, await cases.load(client, agent, bundle.graph, which, "understanding"))
            out["understanding"] = r
            print("understanding", json.dumps({k: v for k, v in r.items() if k != "rows"}))
            if not quiet:
                for x in r["rows"]:
                    if x["grade"] != "right":
                        want = {k: x[k] for k in ("weekday", "time", "choice", "name") if x[k]}
                        print(f"  {x['grade']:6} [{x['context']}] {x['text']!r}\n         want {x['intents']} {want}  got {x['got']} {x['got_slots']}")
        if only in (None, "calls"):
            r = await calls.run(client, agent, bundle, await cases.load(client, agent, bundle.graph, which, "calls"))
            out["calls"] = r
            for k, v in r["summary"].items():
                print(k, json.dumps(v))
            if not quiet:
                for x in r["rows"]:
                    if x["system"] == "compiled":
                        for h in x["llm_turns"]:
                            print("  llm turn:", h)
                    if not x["success"] or x["verdict"]["false_statements"]:
                        print(f"  {'FAIL' if not x['success'] else 'false'} {x['system']}: {x['goal']['goal'][:110]}\n     {x['verdict']['reason'][:260]} {x['verdict']['false_statements']}")
        if only == "audio":
            from .audio import run as run_audio
            r = await run_audio(client, agent, bundle, (await cases.load(client, agent, bundle.graph, which, "calls"))[:limit])
            out["audio"] = r
            for k, v in r["summary"].items():
                print(k, json.dumps(v))
    RUNS.mkdir(exist_ok=True)
    f = RUNS / f"{time.strftime('%m%d-%H%M%S')}-{which}{'-' + only if only else ''}.json"
    f.write_text(json.dumps(out, indent=1))
    print(f"saved {f.name}, spent ${spend.total() - before:.2f}, total ${spend.total():.2f}")
