"""A team without a framework: call your agents yourself and write down what each was given.

The agents are scripted, so this runs without a model or key. Put your own model calls in their place.
"""

from telephone import SOURCE, Step, Trace, judge
from telephone.facts import DISCOUNT


def researcher(text: str) -> str:
    return f"From the price rules: {text}"


def summarizer(text: str) -> str:
    return "Customers can get discounts of up to 15%."  # Forgets the $500


def writer(text: str) -> str:
    return f"Good news! {text}"


def run_team(source: str) -> Trace:
    notes = researcher(source)
    summary = summarizer(notes)
    steps = [
        Step("researcher", notes, (SOURCE,)),
        Step("summarizer", summary, ("researcher",)),
        Step("writer", writer(summary), ("summarizer",)),
    ]
    return Trace(source, (DISCOUNT.id,), steps, {"team": "own"})


if __name__ == "__main__":
    for loss in judge(run_team(DISCOUNT.text), [DISCOUNT]).losses:
        print(f"{loss.agent}: {loss.fact} went from {loss.before} to {loss.after}. Lost: {', '.join(loss.lost)}")
