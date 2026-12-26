"""Record a team that you run yourself, in any framework."""

from __future__ import annotations

import functools
import inspect
import time
from collections.abc import Callable, Iterable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from telephone.blame import judge
from telephone.check import check
from telephone.facts import PACK, briefing
from telephone.types import SOURCE, Fact, Result, Status, Step, Trace


class Recorder:
    """Give `.source` to your first agent, and note what every agent passes on.

    recorder = Recorder()
    notes = researcher(recorder.source)
    recorder.step("researcher", notes)
    recorder.step("writer", writer(notes), received="researcher")
    recorder.result().losses

    Name in `skip` the agents that are not meant to pass facts on, such as a reviewer who only comments or a
    manager. They are not recorded, and whoever got their text counts as given what they were given.
    """

    def __init__(
        self,
        facts: Iterable[Fact] = PACK,
        source: str | None = None,
        info: dict[str, Any] | None = None,
        skip: str | Iterable[str] = (),
    ) -> None:
        self.facts = tuple(facts)
        if not self.facts:
            raise ValueError("Give at least one fact to follow.")
        self.source = briefing(self.facts) if source is None else source
        if unsaid := [fact.id for fact in self.facts if check(fact, self.source, self.facts).status != Status.KEPT]:
            raise ValueError(f"The source does not fully say these facts: {', '.join(unsaid)}")
        self.skip = frozenset([skip] if isinstance(skip, str) else skip)
        self._given: dict[str, tuple[str, ...]] = {}  # What each skipped agent was given
        self._before: tuple[str, ...] = (SOURCE,)  # What the next agent is given if nobody says
        date = datetime.now(UTC).isoformat(timespec="seconds")
        self.trace = Trace(self.source, tuple(fact.id for fact in self.facts), info={"date": date, **(info or {})})

    def step(
        self,
        agent: str,
        output: str,
        received: str | Iterable[str] | None = None,
        seconds: float | None = None,
        tokens: int | None = None,
    ) -> None:
        """Note one agent's turn. `received` names the earlier agents whose text it was given, or SOURCE.

        Left out, it is the agent before, or the source for the first one. That can miss a loss, but it
        never accuses an agent of losing something that the agent before had already lost.
        """
        if agent == SOURCE:
            raise ValueError(f"An agent cannot be called {SOURCE!r}: that is the name of the original text.")
        if agent not in self.skip and not isinstance(output, str):
            raise TypeError(f"{agent} passed on {type(output).__name__}, not text. Give its text to .step() yourself.")
        names = self._names(received)
        if unknown := set(names) - {SOURCE, *(step.agent for step in self.trace.steps)}:
            raise ValueError(f"{agent} received text from {', '.join(sorted(unknown))}, which has not spoken yet.")
        if agent in self.skip:
            self._given[agent] = self._before = names
        else:
            self.trace.steps.append(Step(agent, output, names, seconds, tokens))
            self._before = (agent,)

    def wrap(
        self, name: str, function: Callable[..., Any] | None = None, *, received: str | Iterable[str] | None = None
    ) -> Callable[..., Any]:
        """Record every call of a function that returns an agent's text. It may be async.

        Use it as `writer = recorder.wrap("writer", writer)` or as the decorator `@recorder.wrap("writer")`.
        """
        if function is None:
            return lambda function: self.wrap(name, function, received=received)
        call = getattr(function, "__call__", None)  # noqa: B004  An object can have an async __call__

        if inspect.iscoroutinefunction(function) or inspect.iscoroutinefunction(call):

            @functools.wraps(function)
            async def recorded(*args: Any, **kwargs: Any) -> Any:
                names, started = self._names(received), time.perf_counter()
                output = await function(*args, **kwargs)
                self.step(name, output, names, round(time.perf_counter() - started, 3))
                return output

        else:

            @functools.wraps(function)
            def recorded(*args: Any, **kwargs: Any) -> Any:
                names, started = self._names(received), time.perf_counter()
                output = function(*args, **kwargs)
                self.step(name, output, names, round(time.perf_counter() - started, 3))
                return output

        return recorded

    def result(self) -> Result:
        return judge(self.trace, self.facts)

    def save(self, path: str | Path) -> None:
        self.trace.save(path)

    def _names(self, received: str | Iterable[str] | None) -> tuple[str, ...]:
        """Asked when an agent starts, so that agents working side by side do not seem to feed each other."""
        if received is None:
            return self._before
        names = (received,) if isinstance(received, str) else received
        return tuple(dict.fromkeys(given for name in names for given in self._given.get(name, (name,))))
