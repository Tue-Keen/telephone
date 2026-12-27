"""Find the agent that made a fact worse."""

from __future__ import annotations

from collections.abc import Iterable

from tuephonic.check import check
from tuephonic.types import SOURCE, Fact, Finding, Loss, Result, Status, Trace


def judge(trace: Trace, facts: Iterable[Fact]) -> Result:
    """Compare what each agent was given with what it passed on.

    An agent that never had the fact in good shape is not to blame for passing it on in bad shape. If it
    was given several texts, the best of them counts, because it could have used that one.
    """
    if not trace.steps:
        raise ValueError("The trace has no steps, so there is nothing to judge.")
    planted = [fact for fact in facts if fact.id in trace.facts]
    if unknown := set(trace.facts) - {fact.id for fact in planted}:
        raise ValueError(f"The trace names facts that were not given: {', '.join(sorted(unknown))}")
    findings: dict[tuple[int, str], Finding] = {}
    losses: list[Loss] = []
    for fact in planted:
        now = {SOURCE: check(fact, trace.source, planted)}
        if now[SOURCE].status != Status.KEPT:
            raise ValueError(f"The source itself does not fully say {fact.id!r}, so no agent can be judged on it.")
        for position, step in enumerate(trace.steps):
            if missing := [name for name in step.received if name not in now]:
                raise ValueError(f"{step.agent} received text from {missing[0]!r}, which has not spoken yet.")
            before = min((now[name].status for name in step.received), key=lambda s: s.rank, default=Status.MISSING)
            after = check(fact, step.output, planted)
            findings[position, fact.id] = now[step.agent] = after
            if after.status.rank > before.rank:
                losses.append(Loss(fact.id, step.agent, before, after.status, after.lost, after.quote))
    return Result(trace, findings, tuple(losses))
