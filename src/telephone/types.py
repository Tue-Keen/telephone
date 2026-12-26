"""The words the rest of the project is built from."""

from __future__ import annotations

import json
import os
import re
from dataclasses import asdict, dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Any

SOURCE = "source"
"""The name that stands for the original text in `Step.received`."""


class Status(StrEnum):
    """What became of a fact in one text, from best to worst."""

    KEPT = "kept"
    WEAKENED = "weakened"  # The main point is there, but a limit, exception or doubt is gone.
    MISSING = "missing"  # The text does not speak of it.
    CHANGED = "changed"  # The text says something else: worse than silence.

    @property
    def rank(self) -> int:
        return list(Status).index(self)


@dataclass(frozen=True)
class Part:
    """One thing that a text must still say. Any of the patterns will do."""

    name: str  # In plain words, for the report: "only on orders over $500"
    patterns: tuple[str, ...]  # Regular expressions, matched without regard to case
    other: tuple[str, ...] = ()  # If the part is not said, ANY of these means something else is said in its place


@dataclass(frozen=True)
class Fact:
    id: str
    kind: str  # number, limit, condition, exception, negation, doubt or date
    text: str  # The sentence that is planted in the source
    topic: tuple[str, ...]  # A sentence speaks of this fact if it matches ANY of these
    core: Part  # Without this the fact is not there
    limits: tuple[Part, ...] = ()  # Without one of these it is weakened
    wrong: tuple[str, ...] = ()  # In a sentence on the topic, ANY of these means it was changed


@dataclass(frozen=True)
class Finding:
    """What one text did to one fact."""

    fact: str
    status: Status
    lost: tuple[str, ...] = ()  # Names of the parts that are gone
    quote: str = ""  # The words of the text that this rests on


@dataclass
class Step:
    """One agent's turn: who it was, what it was given, and what it passed on."""

    agent: str
    output: str
    received: tuple[str, ...] = (SOURCE,)  # Names of earlier agents, or SOURCE
    seconds: float | None = None
    tokens: int | None = None


@dataclass
class Trace:
    """One run of a team, in the order in which the agents finished."""

    source: str
    facts: tuple[str, ...]  # Ids of the planted facts
    steps: list[Step] = field(default_factory=list)
    info: dict[str, Any] = field(default_factory=dict)  # Team, model and so on, for the report

    def save(self, path: str | Path) -> None:
        """Write the whole file or none: a failure leaves what was there before."""
        text = json.dumps(asdict(self), ensure_ascii=False, indent=2)
        text = re.sub("[\ud800-\udfff]", "\ufffd", text)  # Half an emoji, which no file can hold
        path = Path(path).resolve()  # A link stays a link
        unfinished = path.with_name(f"{path.name}.{os.getpid()}.part")
        try:
            unfinished.write_text(text, encoding="utf-8")
            unfinished.replace(path)
        finally:
            unfinished.unlink(missing_ok=True)

    @classmethod
    def load(cls, path: str | Path) -> Trace:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        steps = [Step(**{**step, "received": tuple(step.get("received", (SOURCE,)))}) for step in data["steps"]]
        return cls(data["source"], tuple(data["facts"]), steps, data.get("info", {}))


@dataclass(frozen=True)
class Loss:
    """The moment a fact got worse: this agent was given it in a better state than it passed on."""

    fact: str
    agent: str
    before: Status
    after: Status
    lost: tuple[str, ...]
    quote: str


@dataclass(frozen=True)
class Result:
    """Everything a report needs about one trace."""

    trace: Trace
    findings: dict[tuple[int, str], Finding]  # By position of the step, and fact id
    losses: tuple[Loss, ...]

    def final(self, fact: str) -> Status:
        """How the fact arrived at the end of the chain."""
        return self.findings[len(self.trace.steps) - 1, fact].status
