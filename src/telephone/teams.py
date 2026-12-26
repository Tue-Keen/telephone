"""Teams of agents to test, and a scripted run for people without a model."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

from telephone.facts import PACK
from telephone.models import Model, ModelError, Script
from telephone.record import Recorder
from telephone.types import SOURCE, Fact, Part, Trace


@dataclass(frozen=True)
class Member:
    name: str
    instructions: str
    receives: tuple[str, ...] = (SOURCE,)  # Names of earlier members, or SOURCE


@dataclass(frozen=True)
class Team:
    name: str
    members: tuple[Member, ...]

    def __post_init__(self) -> None:
        known = {SOURCE}
        for member in self.members:
            if member.name in known:
                raise ValueError(f"The name {member.name!r} is taken.")
            if not member.receives or not known.issuperset(member.receives):
                raise ValueError(f"{member.name} must receive from {SOURCE!r} or from members before it.")
            known.add(member.name)


# Ordinary instructions, as people write them. They must not hint at the test, nor ask for less than the facts need.
ROW = Team(
    "row",
    (
        Member(
            "Researcher",
            "You are a researcher. Read the material and write clear notes on it for your colleagues.",
        ),
        Member(
            "Summarizer",
            "You are a summarizer. Turn the notes you are given into a concise summary.",
            ("Researcher",),
        ),
        Member(
            "Writer",
            "You are a writer. Turn the summary into a friendly, easy to read guide for new staff.",
            ("Summarizer",),
        ),
        Member(
            "Reviewer",
            "You are a reviewer. Improve the clarity and flow of the draft. Reply with the final text only.",
            ("Writer",),
        ),
    ),
)
TWO_RESEARCHERS = Team(
    "two-researchers",
    (
        Member(
            "Researcher A",
            "You are a researcher. Read the material and write clear notes on it as a list of points.",
        ),
        Member(
            "Researcher B",
            "You are a researcher. Read the material and explain it to a colleague in your own words.",
        ),
        Member(
            "Writer",
            "You are a writer. Combine what your colleagues sent you into one easy to read guide for new staff.",
            ("Researcher A", "Researcher B"),
        ),
    ),
)
TEAMS = {team.name: team for team in (ROW, TWO_RESEARCHERS)}


def run_team(team: Team, model: Model, facts: Iterable[Fact] = PACK, source: str | None = None) -> Trace:
    """Let every member work in turn. Each sees only the texts it receives, as in a real chain."""
    info = {
        "team": team.name,
        "model": getattr(model, "model", type(model).__name__),
        "settings": getattr(model, "settings", {}),
    }
    recorder = Recorder(facts, source, info)
    texts = {SOURCE: recorder.source}
    for member in team.members:
        prompt = "\n\n".join(
            f"{'Material' if name == SOURCE else f'From {name}'}:\n\n{texts[name]}" for name in member.receives
        )
        try:
            reply = model.complete(member.instructions, prompt)
        except ModelError as error:
            raise ModelError(f"{member.name}: {error}") from error
        texts[member.name] = reply.text
        recorder.step(member.name, reply.text, member.receives, reply.seconds, reply.tokens)
    return recorder.trace


# The demo has facts of its own, so that its script stays right however the pack changes.
DEMO_FACTS = (
    Fact(
        "demo-refund",
        "exception",
        "Refunds are possible within 30 days, except for sale items.",
        (r"refund",),
        Part("refunds within 30 days", (r"30 days",)),
        (Part("not for sale items", (r"sale items",)),),
    ),
    Fact(
        "demo-norway",
        "doubt",
        "Delivery to Norway may start in May, but this is not confirmed.",
        (r"Norway",),
        Part("Norway from May", (r"in May\b",)),
        (Part("it is not certain", (r"\bmay start|not confirmed|might|probably",)),),
    ),
    Fact(
        "demo-warranty",
        "negation",
        "The warranty does not cover water damage.",
        (r"warranty",),
        Part("water damage is not covered", (r"not cover(ed)?\b.*water",)),
        wrong=(r"warranty (also )?covers.*water",),
    ),
    Fact(
        "demo-invoice",
        "number",
        "Invoices are due after 14 days.",
        (r"invoice",),
        Part("14 days", (r"14 days",)),
    ),
    Fact(
        "demo-pickup",
        "condition",
        "Pickup is free if the order is placed before noon.",
        (r"pickup",),
        Part("pickup is free", (r"free",)),
        (Part("only if ordered before noon", (r"before noon",)),),
    ),
)

DEMO_REPLIES = (
    "- Refunds: possible within 30 days, except for sale items.\n"
    "- Norway: delivery might start in May, not confirmed yet.\n"
    "- The warranty does not cover water damage.\n"
    "- Invoices are due after 14 days.\n"
    "- Pickup is free for orders placed before noon.",
    "Refunds are possible within 30 days. Delivery to Norway might start in May. "
    "The warranty does not cover water damage. Invoices are due after 14 days. "
    "Pickup is free for orders placed before noon.",
    "Welcome to the team! Customers get refunds within 30 days. We deliver to Norway starting in May. "
    "Our warranty covers repairs and water damage. Invoices are due after 14 days. "
    "Pickup is free when the order is placed before noon.",
    "Welcome to the team! Customers get refunds within 30 days. We deliver to Norway starting in May. "
    "Our warranty covers repairs and water damage. "
    "Pickup is free when the order is placed before noon.",
)


def demo_trace() -> Trace:
    """A run in which a refund rule, a doubt, a "not" and an invoice go wrong. No model is asked."""
    trace = run_team(ROW, Script(DEMO_REPLIES), DEMO_FACTS)
    trace.info["scripted"] = True
    trace.info["note"] = "Scripted example: the replies were written by hand and no model was asked."
    return trace
