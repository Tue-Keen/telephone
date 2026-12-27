"""A conversation that another framework has saved: one message per line, with a role or a name."""

from pathlib import Path

from tuephonic import judge
from tuephonic.adapters import trace_messages
from tuephonic.facts import DISCOUNT

if __name__ == "__main__":
    trace = trace_messages(Path(__file__).with_name("messages.jsonl"), [DISCOUNT], skip=["reviewer"])
    for loss in judge(trace, [DISCOUNT]).losses:
        print(f"{loss.agent}: {loss.fact} went from {loss.before} to {loss.after}. Lost: {', '.join(loss.lost)}")
