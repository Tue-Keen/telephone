"""Make a Trace from a plain list of chat messages, the shape in which most frameworks can export a run."""

from __future__ import annotations

import json
from collections.abc import Collection, Iterable, Iterator, Mapping
from pathlib import Path
from typing import Any

from telephone.types import SOURCE, Fact, Step, Trace

HUMAN = {"user", "human", "user_proxy"}
NOT_AN_AGENT = {"system", "developer", "tool", "function"}


def is_agent(role: str, name: str) -> bool:
    """Teams often pass an agent's words on in the role of the user, so a name says more than a role."""
    role, name = role.lower(), name.lower()
    return role not in NOT_AN_AGENT and name not in HUMAN and bool(name or role not in HUMAN)


def text_parts(content: Any) -> Iterator[str]:
    """The texts in a message. One word ("APPROVE", "TERMINATE") is a signal, not a text that passes facts on."""
    if isinstance(content, str):
        if len(content.split()) > 1:
            yield content
    elif isinstance(content, Mapping):
        if content.get("type") not in ("reasoning", "thinking"):
            text = content.get("text")
            yield from text_parts(text.get("value") if isinstance(text, Mapping) else text)
    elif isinstance(content, list | tuple):
        for part in content:
            yield from text_parts(part)


def unique_name(agent: str, taken: Collection[str]) -> str:
    """A second turn gets its own name, so that it stays clear which of its texts another agent was given."""
    name, turn = agent, 1
    while name in taken:
        turn += 1
        name = f"{agent} ({turn})"
    return name


def _read(path: Path) -> list[Any]:
    text = path.read_text(encoding="utf-8-sig")
    try:
        data = json.loads(text)
    except json.JSONDecodeError:  # Not one document, so one message on each line
        return [json.loads(line) for line in text.split("\n") if line.strip()]
    if isinstance(data, Mapping):
        data = data.get("messages", [data])
    return data


def _first(message: Mapping[str, Any], *keys: str) -> str:
    return next((value for key in keys if isinstance(value := message.get(key), str) and value), "")


def trace_messages(
    messages: Iterable[Mapping[str, Any]] | str | Path,
    facts: Iterable[Fact],
    *,
    source: str | None = None,
    shared: bool = False,
    skip: Collection[str] = (),
    info: dict[str, Any] | None = None,
) -> Trace:
    """Make a Trace from messages, or from the path of a JSON or JSONL file with messages.

    The source is what the user says before the first agent speaks, unless you give it. Messages do not tell
    who read what, so each agent is taken to answer the one before it. Set `shared` only if every agent really
    was given the whole conversation: then each is held to the best text in it. Name in `skip` the agents that
    are not meant to pass facts on, such as a reviewer who only approves.

    What one agent says in a row, also around its tool calls, is one turn. After a later message from the user
    nothing counts as received, because the user may have asked about something else.
    """
    if isinstance(messages, str | Path):
        messages = _read(Path(messages))
    steps: list[Step] = []
    asked: list[str] = []
    human = previous = speaker = None
    for number, message in enumerate(messages, 1):
        text = "\n".join(text_parts(message.get("content", message.get("raw"))))
        role, name = _first(message, "role", "type"), _first(message, "name", "agent", "source")
        if not text or role.lower() in NOT_AN_AGENT:
            continue
        if not role and not name:
            raise ValueError(f"Message {number} has neither a role nor a name, so its speaker is unknown.")
        if not steps and not asked and role.lower() in HUMAN and (source is None or source in text):
            human = name  # Whoever opens the conversation is the user, whatever the name
        if name == human or not is_agent(role, name):
            if steps:
                previous, speaker = (), None
            else:
                asked.append(text)
            continue
        agent = name or role
        if agent in skip:
            speaker = None
        elif agent == speaker:
            steps[-1].output += "\n" + text
        else:
            earlier = (SOURCE, *(step.agent for step in steps))
            received = earlier if shared else earlier[-1:] if previous is None else previous
            steps.append(Step(unique_name(agent, earlier), text, received))
            previous, speaker = None, agent
    source = source or "\n".join(asked)
    if not source:
        raise ValueError("No message from the user comes before the first agent. Give the original text as `source`.")
    return Trace(source, tuple(fact.id for fact in facts), steps, info or {})
