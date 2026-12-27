"""Count, over one or more runs, what became of the facts: by agent, by kind of fact and by fact."""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Any

from tuephonic.types import SOURCE, Fact, Result, Status, Trace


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
    blamed: int = 0  # Lost here, and not whole at the end because of it
    carried: int = 0  # Not kept here, but another text on the way had it in full
    silent: int = 0  # Runs in which the agent's text mentions none of the facts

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
    first_lost: dict[str, int]  # Agent, and in how many runs it lost the fact for the end. Two can do so side by side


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


def agent_names(trace: Trace) -> list[str]:
    """Who spoke at each position. The adapters call the second turn of "lead" "lead (2)": that is still the lead."""
    names: list[str] = []
    for step in trace.steps:
        again = re.fullmatch(r"(.+) \((?:[2-9]|[1-9]\d+)\)", step.agent, re.DOTALL)
        names.append(again[1] if again and again[1] in names else step.agent)
    return names


def culprits(result: Result) -> set[tuple[int, str]]:
    """The turns, by position and fact id, because of which a fact is not whole at the end.

    Found by going back from the last text: a turn that was given the fact in full is where it was lost. If it was
    not, the search goes on in the texts it was given. What an agent left out while another one carried it on is
    therefore not held against it.
    """
    states, last = given(result), len(result.trace.steps) - 1
    read: list[list[int]] = []  # The positions of the texts that each turn was given
    spoken: dict[str, int] = {}
    for position, step in enumerate(result.trace.steps):
        read.append([spoken[name] for name in step.received if name in spoken])
        spoken[step.agent] = position
    found = set()
    for fact in result.trace.facts:
        if result.final(fact) == Status.KEPT:
            continue
        to_visit, visited = [last], set()
        while to_visit:
            position = to_visit.pop()
            if position in visited:
                continue
            visited.add(position)
            if states[position, fact] == Status.KEPT:
                found.add((position, fact))
            else:
                to_visit += read[position]
    return found


def was_carried(result: Result, blamed: set[tuple[int, str]], position: int, fact: str) -> bool:
    """Whether another text on the way had a fact in full that this turn was given but did not keep."""
    if result.final(fact) == Status.KEPT:
        return True
    was_given = given(result)[position, fact] == Status.KEPT
    return was_given and (position, fact) not in blamed and any(fact == lost for _, lost in blamed)


def is_silent(result: Result, position: int) -> bool:
    """Whether the text mentions none of several facts, as when a reviewer only answers "Fine."."""
    findings = [result.findings[position, fact] for fact in result.trace.facts]
    return len(findings) > 1 and all(f.status == Status.MISSING and not f.quote for f in findings)


def counted_turns(result: Result) -> dict[tuple[str, str], int]:
    """For each agent and fact, the position of the turn that the agent is judged on.

    That is the turn because of which the fact did not arrive, or else its last turn in which it was given the
    fact in full. So a fact counts once however often the agent speaks, and an opening message such as "please
    start" is not held against an agent that has the fact right later. An agent that was never given the fact in
    full has no entry.
    """
    agents, turns = agent_names(result.trace), {}
    for (position, fact), state in given(result).items():
        if state == Status.KEPT:
            turns[agents[position], fact] = position  # Positions rise, so the last one stays
    turns.update({(agents[position], fact): position for position, fact in sorted(culprits(result))})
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
    runs = [_judge_run(result) for result in results]
    ends = [{fact: result.final(fact) for fact in result.trace.facts} for result in results]
    first = Counter((j.fact, j.agent) for run in runs for j in run if j.blamed)
    agents = dict.fromkeys(name for result in results for name in agent_names(result.trace))
    planted = [fact for fact in known if any(fact in end for end in ends)]
    kinds = dict.fromkeys(known[fact].kind for fact in planted)
    return Scores(
        team=team,
        model=model,
        scripted=scripted,
        runs=len(results),
        arrived=Score("arrived", Tally.of(s for end in ends for s in end.values()), _each(e.values() for e in ends)),
        agents=tuple(_add_up(name, [[j for j in run if j.agent == name] for run in runs]) for name in agents),
        kinds=tuple(_add_up(kind, [[j for j in run if known[j.fact].kind == kind] for run in runs]) for kind in kinds),
        facts=tuple(
            FactScore(
                fact,
                Tally.of(end[fact] for end in ends if fact in end),
                {agent: count for (lost, agent), count in first.most_common() if lost == fact},
            )
            for fact in planted
        ),
    )


@dataclass(frozen=True)
class _Judged:
    """What one agent made of one fact that it was given in full, in one run."""

    agent: str
    fact: str
    status: Status
    blamed: bool
    carried: bool
    silent: bool


def _judge_run(result: Result) -> list[_Judged]:
    blamed = culprits(result)
    judged = []
    for (agent, fact), position in counted_turns(result).items():
        status = result.findings[position, fact].status
        carried = status != Status.KEPT and was_carried(result, blamed, position, fact)
        judged.append(_Judged(agent, fact, status, (position, fact) in blamed, carried, is_silent(result, position)))
    return judged


def _add_up(name: str, runs: list[list[_Judged]]) -> Score:
    every = [judged for run in runs for judged in run]
    return Score(
        name,
        Tally.of(judged.status for judged in every),
        _each((judged.status for judged in run) for run in runs),
        blamed=sum(judged.blamed for judged in every),
        carried=sum(judged.carried for judged in every),
        silent=sum(bool(run) and all(judged.silent for judged in run) for run in runs),
    )


def _each(runs: Iterable[Iterable[Status]]) -> tuple[Tally, ...]:
    return tuple(tally for run in runs if (tally := Tally.of(run)).total)


def _share(tally: Tally) -> float:
    return tally.kept / tally.total


def _words(value: Any) -> str:
    if isinstance(value, dict):
        return ", ".join(f"{key}: {item}" for key, item in value.items())
    if isinstance(value, list | tuple | set):
        return ", ".join(str(item) for item in value)
    return "" if value is None else str(value).strip()
