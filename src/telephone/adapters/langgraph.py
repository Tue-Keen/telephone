"""Run a compiled LangGraph graph once and record what each node was given and what it passed on.

LangGraph itself is not imported here: the graph brings everything along.
"""

from __future__ import annotations

from collections.abc import Callable, Collection, Iterable, Iterator, Mapping
from dataclasses import dataclass, field, is_dataclass
from time import perf_counter
from typing import Any

from telephone.adapters.messages import is_agent, text_parts, unique_name
from telephone.facts import briefing
from telephone.types import SOURCE, Fact, Step, Trace

START = "__start__"


@dataclass
class _Run:
    """One run of one node."""

    node: str
    step: int  # Nodes with the same number ran side by side and did not see each other
    before: list[_Run] = field(default_factory=list)  # The runs that led to this one
    given: list[str] = field(default_factory=list)  # Every string in its input
    pieces: list[str] = field(default_factory=list)  # The new texts it wrote
    name: str = ""
    started: float = field(default_factory=perf_counter)

    def speakers(self) -> list[_Run]:
        """A node that wrote no text, such as a router, hands on what came before it."""
        return [self] if self.pieces else [speaker for run in self.before for speaker in run.speakers()]


def _fields(value: Any) -> Mapping[str, Any]:
    if isinstance(value, Mapping):
        return value
    return vars(value) if is_dataclass(value) or hasattr(type(value), "model_fields") else {}


def _strings(value: Any) -> Iterator[str]:
    """Every string in a state, whoever wrote it."""
    if isinstance(value, str):
        yield value
    else:
        for item in value if isinstance(value, list | tuple | set) else _fields(value).values():
            yield from _strings(item)


def _texts(value: Any) -> Iterator[str]:
    """The texts an agent wrote. Tool results and the words it says while it calls a tool do not count."""
    fields = _fields(value)
    if isinstance(value, str):
        yield from text_parts(value)
    elif "content" in fields and (role := fields.get("role") or fields.get("type")):
        if is_agent(str(role), fields.get("name") or "") and not fields.get("tool_calls"):
            yield from text_parts(fields["content"])
    else:
        for item in value if isinstance(value, list | tuple | set) else fields.values():
            yield from _texts(item)


def _new_texts(update: Mapping[str, Any], state: Any, keys: Collection[str] | None) -> list[str]:
    """What the update adds. Many nodes hand back the whole history with their own words at the end.
    A node that writes a single text it already had does pass that text on.
    """
    new: list[str] = []
    repeated: list[str] = []
    for key, value in update.items():
        if keys is not None and key not in keys:
            continue
        old = _fields(state).get(key)
        if isinstance(value, str) and isinstance(old, str):
            value = value.removeprefix(old) or value
        known = set(_texts(old))
        for text in _texts(value):
            (repeated if text in known else new).append(text)
    return new or (repeated if len(repeated) == 1 else [])


def trace_langgraph(
    graph: Any,
    input_builder: Callable[[str], Any],
    facts: Iterable[Fact],
    *,
    source: str | None = None,
    config: Any = None,
    keys: Collection[str] | None = None,
    skip: Collection[str] = (),
    info: dict[str, Any] | None = None,
) -> Trace:
    """Run the graph on a text with the facts in it. `input_builder` puts that text into the graph's input.

    A node received the texts of the nodes that led to it over the graph's edges, as far as they really are in
    the input it was given. If several nodes may have led to it, all of them are recorded.

    `keys` names the parts of the state that hold text to be judged (default: all). Name in `skip` the nodes that
    are not meant to pass facts on, such as a reviewer who only approves.
    """
    facts = tuple(facts)
    source = briefing(facts) if source is None else source
    state = input_builder(source)
    if not any(source in text for text in _strings(state)):
        raise ValueError("input_builder must put the source text into the graph's input without changing it.")
    drawing = graph.get_graph()
    leads_to: dict[str, set[str]] = {}
    for edge in drawing.edges:
        leads_to.setdefault(edge.target, set()).add(edge.source)

    now = 0
    done = [_Run(START, now, pieces=[source], name=SOURCE)]
    running: dict[str, _Run] = {}
    states: dict[str, Any] = {}
    steps: list[Step] = []
    # "tasks" gives the same updates as "updates", and also the input of each run and an id to tell runs apart.
    for event in graph.stream(state, config, stream_mode="tasks"):
        node = event["name"]
        if node not in drawing.nodes:  # A function called inside a node
            continue
        if "input" in event:
            now += not running
            run = running[event["id"]] = _Run(node, now, given=list(_strings(event["input"])))
            states[event["id"]] = event["input"]
            run.before = _led_to(run, event["triggers"], leads_to.get(node, set()), done, drawing.nodes[node].metadata)
            continue
        if event["interrupts"]:
            raise RuntimeError(f"The graph stopped at {node!r} to wait for a person, so the run is not complete.")
        run = running.pop(event["id"])
        if node not in skip:
            run.pieces = _new_texts(event["result"], states[event["id"]], keys)
        if run.pieces:
            run.name = unique_name(node, {earlier.name for earlier in done})
            speakers = {s.name: s for before in run.before for s in before.speakers()}
            received = [n for n, s in speakers.items() if all(any(p in g for g in run.given) for p in s.pieces)]
            steps.append(Step(run.name, "\n".join(run.pieces), tuple(received), perf_counter() - run.started))
        done.append(run)
    if running:
        names = ", ".join(sorted(run.node for run in running.values()))
        raise RuntimeError(f"No result was reported for: {names}. If these nodes use a cache, turn it off.")
    return Trace(source, tuple(fact.id for fact in facts), steps, info or {})


def _led_to(run: _Run, triggers: Iterable[str], sources: set[str], done: list[_Run], metadata: Any) -> list[_Run]:
    """The runs that led to this one.

    An edge starts the next node at once, so only the nodes that ran just before can have led here. A node that
    waits for several others, or for all (defer), can also have been started by any run since its own last one.
    If the graph does not declare the edge, as with a bare Command or Send, every one of these runs counts.
    """
    waited_for = {name for t in triggers if t.startswith("join:") for name in t[5:].rsplit(":", 1)[0].split("+")}
    since = run.step - 1
    if waited_for or (metadata or {}).get("defer"):
        since = max((earlier.step for earlier in done if earlier.node == run.node), default=0)
    recent = [earlier for earlier in done if earlier.step >= since]
    return [earlier for earlier in recent if earlier.node in sources | waited_for] or recent
