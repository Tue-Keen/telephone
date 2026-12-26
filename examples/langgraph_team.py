"""A LangGraph team with two parallel researchers. Needs `pip install langgraph`, but no model or key."""

from typing import TypedDict

from langgraph.graph import END, START, StateGraph

from telephone import judge
from telephone.adapters import trace_langgraph
from telephone.facts import DISCOUNT


class State(TypedDict, total=False):
    task: str
    prices: str
    market: str
    report: str


def price_researcher(state: State) -> State:
    return {"prices": f"From the price rules: {state['task']}"}


def market_researcher(state: State) -> State:
    return {"market": "Other shops give discounts of 15% as well."}


def writer(state: State) -> State:
    return {"report": "Every order gets a discount of up to 15%."}  # Forgets the $500


def build():
    graph = StateGraph(State)
    for node in (price_researcher, market_researcher, writer):
        graph.add_node(node)
    graph.add_edge(START, "price_researcher")
    graph.add_edge(START, "market_researcher")
    graph.add_edge(["price_researcher", "market_researcher"], "writer")
    graph.add_edge("writer", END)
    return graph.compile()


if __name__ == "__main__":
    trace = trace_langgraph(build(), lambda source: {"task": source}, [DISCOUNT], skip=["market_researcher"])
    for loss in judge(trace, [DISCOUNT]).losses:
        print(f"{loss.agent}: {loss.fact} went from {loss.before} to {loss.after}. Lost: {', '.join(loss.lost)}")
