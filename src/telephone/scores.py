"""Count, over one or more runs, what became of the facts: by agent, by kind of fact and by fact."""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Any

from telephone.types import SOURCE, Fact, Result, Status


@dataclass(frozen=True)
class Tally:
    """How many facts ended in each state."""

    kept: int = 0
    weakened: int = 0
    missing: int = 0
    changed: int = 0

    @classmethod
    def of(cls, statuses: Iterable[Status]) -> Tally:
        return cls(**{status.value: count for status, count in Counter(statuses).items()})

    @property
    def total(self) -> int:
        return self.kept + self.weakened + self.missing + self.changed

    @property
    def lost(self) -> int:
        """All that were not kept in full."""
        return self.total - self.kept


@dataclass(frozen=True)
class Score:
    """The count over all runs, and the count of each run that had something to count."""

    name: str
    total: Tally
    runs: tuple[Tally, ...]

    @property
    def lowest(self) -> Tally | None:
        return min(self.runs, key=_share, default=None)

    @property
    def highest(self) -> Tally | None:
        return max(self.runs, key=_share, default=None)


@dataclass(frozen=True)
class FactScore:
    fact: str
    arrived: Tally  # One count for each run, by the state at the end
    first_lost: dict[str, int]  # Agent, and in how many runs it was the first to lose the fact


@dataclass(frozen=True)
class Scores:
    """The runs of one team with one model."""

    team: str
    model: str
    scripted: bool
    runs: int
    arrived: Score  # The facts at the end of the runs
    agents: tuple[Score, ...]  # Only facts that the agent was given in full
    kinds: tuple[Score, ...]  # The same facts, by kind instead of by agent
    facts: tuple[FactScore, ...]


def given(result: Result) -> dict[tuple[int, str], Status]:
    """The best state in which each turn was given each fact, by position of the step and fact id."""
    states: dict[tuple[int, str], Status] = {}
    for fact in result.trace.facts:
        now = {SOURCE: Status.KEPT}  # `judge` refuses a source that does not fully say the fact
        for position, step in enumerate(result.trace.steps):
            received = (now[name] for name in step.received)
            states[position, fact] = min(received, key=lambda s: s.rank, default=Status.MISSING)
            now[step.agent] = result.findings[position, fact].status
    return states


def counted_turns(result: Result) -> dict[tuple[str, str], int]:
    """For each agent and fact, the position of the turn that the agent is judged on.

    That is its last turn in which it was given the fact in full. So a fact counts once however often the
    agent speaks, and an opening message such as "please start" is not held against an agent that has the
    fact right later. An agent that was never given the fact in full has no entry.
    """
    turns: dict[tuple[str, str], int] = {}
    for (position, fact), state in given(result).items():
        if state == Status.KEPT:
            turns[result.trace.steps[position].agent, fact] = position  # Positions rise, so the last one stays
    return turns


def label(info: dict[str, Any]) -> tuple[str, str, bool]:
    """The team, the model, and whether the replies were written by hand instead of by a model."""
    team, model = (_words(info.get(key)) or f"{key} not recorded" for key in ("team", "model"))
    scripted = bool(info.get("scripted")) or any(
        re.search(r"\bscripted\b", _words(info.get(key)), re.IGNORECASE) for key in ("team", "model", "kind", "mode")
    )
    return team, model, scripted


def score(results: Sequence[Result], facts: Iterable[Fact]) -> list[Scores]:
    """One entry for each team and model, in the order in which they first appear."""
    known = {fact.id: fact for fact in facts}
    groups: dict[tuple[str, str, bool], list[Result]] = {}
    for result in results:
        if unknown := set(result.trace.facts) - known.keys():
            raise ValueError(f"A run names facts that were not given: {', '.join(sorted(unknown))}")
        groups.setdefault(label(result.trace.info), []).append(result)
    return [_score_group(*key, group, known) for key, group in groups.items()]


def _score_group(team: str, model: str, scripted: bool, results: list[Result], known: dict[str, Fact]) -> Scores:
    # Per run: agent, fact and what the agent made of it, in the order in which the turns were taken
    judged = [
        [(agent, fact, result.findings[position, fact].status) for (agent, fact), position in _in_order(result)]
        for result in results
    ]
    ends = [{fact: result.final(fact) for fact in result.trace.facts} for result in results]
    first: dict[str, Counter[str]] = {}
    for run in judged:
        seen: set[str] = set()
        for agent, fact, status in run:
            if status != Status.KEPT and fact not in seen:
                seen.add(fact)
                first.setdefault(fact, Counter())[agent] += 1
    agents = dict.fromkeys(step.agent for result in results for step in result.trace.steps)
    planted = [fact for fact in known if any(fact in end for end in ends)]
    kinds = dict.fromkeys(known[fact].kind for fact in planted)
    return Scores(
        team=team,
        model=model,
        scripted=scripted,
        runs=len(results),
        arrived=_add_up("arrived", [list(end.values()) for end in ends]),
        agents=tuple(_add_up(name, [[s for a, _, s in run if a == name] for run in judged]) for name in agents),
        kinds=tuple(
            _add_up(kind, [[s for _, f, s in run if known[f].kind == kind] for run in judged]) for kind in kinds
        ),
        facts=tuple(
            FactScore(
                fact,
                Tally.of(end[fact] for end in ends if fact in end),
                dict(first.get(fact, Counter()).most_common()),
            )
            for fact in planted
        ),
    )


def _in_order(result: Result) -> list[tuple[tuple[str, str], int]]:
    return sorted(counted_turns(result).items(), key=lambda item: item[1])


def _add_up(name: str, runs: list[list[Status]]) -> Score:
    return Score(name, Tally.of(s for run in runs for s in run), tuple(Tally.of(run) for run in runs if run))


def _share(tally: Tally) -> float:
    return tally.kept / tally.total


def _words(value: Any) -> str:
    if isinstance(value, dict):
        return ", ".join(f"{key}: {item}" for key, item in value.items())
    if isinstance(value, list | tuple | set):
        return ", ".join(str(item) for item in value)
    return "" if value is None else str(value).strip()
