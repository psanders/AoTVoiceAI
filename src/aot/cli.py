import argparse
import asyncio
import json
import sys
from pathlib import Path

from .config import load_agent, load_env


def main() -> None:
    p = argparse.ArgumentParser(prog="aot", description="Ahead-of-Time Voice AI")
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("compile", help="turn an agent YAML into a bundle")
    c.add_argument("agent")
    c.add_argument("-o", "--out", default="build/dental")
    c.add_argument("--clip-limit", type=int, default=200, help="most clips for one line; past it the line is spoken live")
    c.add_argument("--reuse", action="store_true", help="keep the graph and phrasings already in the bundle")
    e = sub.add_parser("eval", help="measure the bundle, and compare it with the usual pipeline")
    e.add_argument("agent")
    e.add_argument("-b", "--bundle", default="build/dental")
    e.add_argument("--set", default="dev", help="which cases to run: dev for tuning, test for the final numbers")
    e.add_argument("--only", choices=["understanding", "calls", "audio"], help="run one part")
    e.add_argument("--quiet", action="store_true", help="print totals only")
    e.add_argument("--audio-calls", type=int, default=8, help="how many calls to run over real audio")
    t = sub.add_parser("talk", help="talk to the agent in the browser", add_help=False)
    args, rest = p.parse_known_args()
    if args.cmd == "talk":
        import os
        os.execv(sys.executable, [sys.executable, "-m", "aot.bot", *rest, "-t", "webrtc"])
    if rest:
        p.error(f"unknown arguments: {' '.join(rest)}")
    load_env()
    if args.cmd == "eval":
        from .evals.run import run_evals
        asyncio.run(run_evals(load_agent(args.agent), Path(args.bundle), args.set, args.only, args.quiet, args.audio_calls))
    if args.cmd == "compile":
        from .compiler import compile_agent
        r = asyncio.run(compile_agent(load_agent(args.agent), Path(args.out), args.clip_limit, reuse=args.reuse))
        json.dump(r, sys.stdout, indent=2)
        print()
