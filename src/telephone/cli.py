"""The `telephone` command."""

from __future__ import annotations

import argparse
import io
import json
import re
import sys
from pathlib import Path
from typing import Any

from telephone.blame import judge
from telephone.facts import PACK
from telephone.models import KEY_VARIABLE, ChatModel, ModelError, holds_secret_name
from telephone.teams import DEMO_FACTS, ROW, TEAMS, demo_trace, run_team
from telephone.types import Fact, Result, Status, Trace

KNOWN = (*PACK, *DEMO_FACTS)


def main(argv: list[str] | None = None) -> int:
    """Return 0 if all went well, 1 if too few facts arrived for --fail-under, 2 if something went wrong."""
    _use_safe_output()
    args = _parser().parse_args(argv)
    try:
        return args.command(args)
    except (ModelError, OSError, ValueError) as error:
        print(f"telephone: {error}", file=sys.stderr)
        return 2


def _use_safe_output() -> None:
    """Windows may write in an old encoding that has no emoji. Files and pipes get UTF-8, a console gets a "?"."""
    for stream in (sys.stdout, sys.stderr):
        if isinstance(stream, io.TextIOWrapper):
            stream.reconfigure(encoding=None if stream.isatty() else "utf-8", errors="replace")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="telephone", description="Find out which AI agent in a team loses a fact.")
    commands = parser.add_subparsers(required=True, metavar="command")
    shown = argparse.ArgumentParser(add_help=False)
    shown.add_argument("--format", choices=("text", "markdown", "html", "json"), default="text")
    shown.add_argument(
        "--fail-under",
        type=_percent,
        metavar="PERCENT",
        help="exit with 1 if fewer of the facts reach the end unharmed, counted over all runs together",
    )

    demo = commands.add_parser("demo", parents=[shown], help="show a scripted example, without a model")
    demo.set_defaults(command=_demo)

    run = commands.add_parser(
        "run",
        parents=[shown],
        help="test a team of agents on a real model",
        epilog=f"If the server needs a key, set the environment variable {KEY_VARIABLE}.",
    )
    run.add_argument("--url", required=True, help="OpenAI-compatible server, such as http://localhost:1234/v1")
    run.add_argument("--model", required=True, help="name of the model on that server")
    run.add_argument("--team", choices=TEAMS, default=ROW.name)
    run.add_argument("--runs", type=_count, default=1, metavar="N", help="how often to repeat the test")
    run.add_argument(
        "--timeout", type=_count, default=1800, metavar="SECONDS", help="how long to wait for one reply (1800)"
    )
    run.add_argument(
        "--temperature", type=float, default=0, metavar="T", help="0 repeats itself; 0.7 or so shows the spread"
    )
    run.add_argument(
        "--set",
        type=_setting,
        action="append",
        default=[],
        metavar="NAME=VALUE",
        help="another field for the request, such as reasoning_effort=none or max_tokens=2000",
    )
    run.add_argument("--facts", type=_pick, default=PACK, metavar="ID,...", help="only these facts")
    run.add_argument("--out", type=Path, metavar="FOLDER", help="save a trace of every run here")
    run.set_defaults(command=_run)

    check = commands.add_parser("check", parents=[shown], help="judge a saved trace")
    check.add_argument("traces", nargs=1, metavar="trace.json")
    check.set_defaults(command=_read)

    compare = commands.add_parser("compare", parents=[shown], help="judge saved traces side by side")
    compare.add_argument("traces", nargs="+", metavar="trace.json")
    compare.set_defaults(command=_read)

    commands.add_parser("facts", help="list the facts that can be planted").set_defaults(command=_facts)
    return parser


def _demo(args: argparse.Namespace) -> int:
    return _show([judge(demo_trace(), DEMO_FACTS)], args)


def _run(args: argparse.Namespace) -> int:
    model = ChatModel(
        args.url, args.model, timeout=args.timeout, temperature=args.temperature, extra=dict(args.set) or None
    )
    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
    results = []
    for number in range(1, args.runs + 1):
        print(f"Run {number} of {args.runs} ...", file=sys.stderr)
        trace = run_team(TEAMS[args.team], model, args.facts)
        if args.out:
            path = _free_path(args.out, f"{args.team}-{args.model}")
            trace.save(path)
            print(f"Saved {path}", file=sys.stderr)
        results.append(judge(trace, args.facts))
    return _show(results, args)


def _read(args: argparse.Namespace) -> int:
    results = [_judge_file(path) for path in args.traces]
    if len({frozenset(result.trace.facts) for result in results}) > 1:
        raise ValueError("These traces follow different facts, so comparing them would be unfair.")
    return _show(results, args)


def _facts(args: argparse.Namespace) -> int:
    for fact in PACK:
        print(f"{fact.id} ({fact.kind}): {fact.text}")
    return 0


def _show(results: list[Result], args: argparse.Namespace) -> int:
    from telephone.report import render

    used = {fact for result in results for fact in result.trace.facts}
    print(render(results, tuple(fact for fact in KNOWN if fact.id in used), args.format))
    ends = [result.final(fact) for result in results for fact in result.trace.facts]
    kept = ends.count(Status.KEPT)
    if args.fail_under is None or 100 * kept >= args.fail_under * len(ends):
        return 0
    print(f"Only {kept} of {len(ends)} facts arrived unharmed, under {args.fail_under:g}%.", file=sys.stderr)
    return 1


def _judge_file(path: str) -> Result:
    try:
        trace = Trace.load(path)
        texts = [trace.source, *trace.facts]
        texts += [text for step in trace.steps for text in (step.agent, step.output, *step.received)]
        if not all(isinstance(text, str) for text in texts) or not isinstance(trace.info, dict):
            raise TypeError
    except (ValueError, KeyError, TypeError, AttributeError):
        raise ValueError(f"{path} is not a trace saved by telephone.") from None
    if not trace.facts:  # Otherwise --fail-under would pass a trace that proves nothing
        raise ValueError(f"{path}: The trace follows no facts.")
    try:
        return judge(trace, KNOWN)
    except ValueError as error:
        raise ValueError(f"{path}: {error}") from None


def _free_path(folder: Path, name: str) -> Path:
    """A file name that is not taken, so that no earlier measurement is overwritten."""
    name = re.sub(r"[^\w.-]+", "-", name)
    number = 1
    while (path := folder / f"{name}-{number}.json").exists():
        number += 1
    return path


def _pick(text: str) -> tuple[Fact, ...]:
    wanted = {name.strip() for name in text.split(",") if name.strip()}
    if unknown := wanted - {fact.id for fact in PACK}:
        raise argparse.ArgumentTypeError(f"unknown: {', '.join(sorted(unknown))}. See: telephone facts")
    if not wanted:
        raise argparse.ArgumentTypeError("name at least one fact")
    return tuple(fact for fact in PACK if fact.id in wanted)


def _setting(text: str) -> tuple[str, Any]:
    name, sign, value = text.partition("=")
    if not (name and sign):
        raise argparse.ArgumentTypeError("write it as name=value")
    try:
        value = json.loads(value)
    except ValueError:
        if value.lstrip().startswith(("{", "[")):  # As plain text, it could hide a key from the check below
            raise argparse.ArgumentTypeError(f"the value of {name} is not valid JSON") from None
    if holds_secret_name({name: value}):
        raise argparse.ArgumentTypeError(f"settings are saved with the run, so put no key here, but in {KEY_VARIABLE}")
    return name, value


def _count(text: str) -> int:
    if not text.isdecimal() or int(text) < 1:
        raise argparse.ArgumentTypeError("must be a whole number from 1")
    return int(text)


def _percent(text: str) -> float:
    try:
        value = float(text)
    except ValueError:
        value = -1
    if not 0 <= value <= 100:
        raise argparse.ArgumentTypeError("must be a number from 0 to 100")
    return value
