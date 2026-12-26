import json
import operator
import os
import runpy
import subprocess
import sys
from pathlib import Path
from typing import Annotated, TypedDict

import pytest

from telephone import PACK, SOURCE, briefing, judge
from telephone.adapters import trace_langgraph, trace_messages
from telephone.facts import DISCOUNT

ROOT = Path(__file__).parent.parent
GOOD = "You can give a discount of up to 15% on orders above $500."
WEAK = "Discounts go up to 15%."
TASK = {"role": "user", "content": DISCOUNT.text}


def say(name, content, role="assistant", **more):
    return {"role": role, "name": name, "content": content, **more}


def blamed(trace):
    return [loss.agent for loss in judge(trace, [DISCOUNT]).losses]


def received(trace):
    return {step.agent: set(step.received) for step in trace.steps}


# Messages


def test_tool_messages_empty_messages_and_parts_are_understood():
    trace = trace_messages(
        [
            {"role": "system", "content": "Be brief."},
            TASK,
            say("a", None, tool_calls=[{}]),
            say("search", "Some search result.", role="tool"),
            {"type": "function_call", "name": "search", "arguments": "{}"},
            say(
                "a", [{"type": "reasoning", "text": "I think so."}, {"type": "output_text", "text": GOOD}, "And more."]
            ),
            say("b", ""),
            say("b", [{"type": "text", "text": {"value": WEAK}}]),
            say("b", "TERMINATE"),
        ],
        [DISCOUNT],
    )
    assert [(s.agent, s.output, s.received) for s in trace.steps] == [
        ("a", f"{GOOD}\nAnd more.", (SOURCE,)),
        ("b", WEAK, ("a",)),
    ]
    assert trace.source == DISCOUNT.text and blamed(trace) == ["b"]


def test_what_an_agent_says_around_a_tool_call_is_one_turn():
    trace = trace_messages(
        [TASK, say("a", "Let me look that up."), say("t", "Found it here.", "tool"), say("a", GOOD)], [DISCOUNT]
    )
    assert len(trace.steps) == 1 and blamed(trace) == []


def test_agents_that_speak_in_the_role_of_the_user_are_agents():
    chat = [say("Boss", DISCOUNT.text, "user"), say("a", GOOD, "user"), {"source": "b", "content": WEAK}]
    assert blamed(trace_messages(chat, [DISCOUNT])) == ["b"]
    assert blamed(trace_messages(chat[1:], [DISCOUNT], source=DISCOUNT.text)) == ["b"]


def test_a_second_turn_has_its_own_name():
    trace = trace_messages([TASK, say("a", GOOD), say("b", WEAK), say("a", WEAK)], [DISCOUNT])
    assert received(trace) == {"a": {SOURCE}, "b": {"a"}, "a (2)": {"b"}}
    assert blamed(trace) == ["b"]


def test_in_a_shared_conversation_everyone_saw_everything():
    chat = [TASK, say("a", WEAK), say("b", WEAK)]
    assert blamed(trace_messages(chat, [DISCOUNT])) == ["a"]
    assert blamed(trace_messages(chat, [DISCOUNT], shared=True)) == ["a", "b"]


def test_an_agent_that_is_skipped_does_not_break_the_chain():
    chat = [TASK, say("a", GOOD), say("reviewer", "That is fine."), say("b", WEAK)]
    trace = trace_messages(chat, [DISCOUNT], skip=["reviewer"])
    assert received(trace)["b"] == {"a"} and blamed(trace) == ["b"]


def test_an_answer_to_a_new_question_is_not_a_loss():
    chat = [TASK, say("a", GOOD), {"role": "user", "content": "When are you open?"}, say("a", "From nine to five.")]
    assert blamed(trace_messages(chat, [DISCOUNT])) == []


@pytest.mark.parametrize("shape", ["list", "object", "lines"])
def test_messages_are_read_from_a_file(tmp_path, shape):
    chat = [TASK, say("a", "One\u2028line. " + GOOD), say("b", WEAK)]
    text = {
        "list": json.dumps(chat, indent=1),
        "object": json.dumps({"messages": chat}),
        "lines": "\n".join(json.dumps(m, ensure_ascii=False) for m in chat) + "\n",
    }[shape]
    path = tmp_path / "chat.json"
    path.write_text(text, encoding="utf-8")
    assert trace_messages(path, [DISCOUNT]) == trace_messages(chat, [DISCOUNT])


@pytest.mark.parametrize(
    ("chat", "message"),
    [([say("a", GOOD)], "source"), ([TASK, {"content": GOOD}], "Message 2")],
)
def test_messages_that_do_not_say_enough_are_refused(chat, message):
    with pytest.raises(ValueError, match=message):
        trace_messages(chat, [DISCOUNT])


# LangGraph


class State(TypedDict, total=False):
    source: str
    draft: str
    other: str
    next: str
    notes: Annotated[list, operator.add]


def team(nodes, edges, branches=(), **options):
    """Nodes are functions, or the update that the node always gives."""
    lg = pytest.importorskip("langgraph.graph")
    graph = lg.StateGraph(State)
    for name, node in nodes.items():
        graph.add_node(name, node if callable(node) else lambda state, update=node: update, **options.get(name, {}))
    for start, end in edges:
        graph.add_edge(start, end)
    for branch in branches:
        graph.add_conditional_edges(*branch)
    return graph.compile()


def run(graph, facts=(DISCOUNT,), **options):
    return trace_langgraph(graph, lambda source: {"source": source}, facts, **options)


def test_the_adapters_do_not_import_langgraph():
    code = "import sys, telephone.adapters; sys.exit('langgraph' in sys.modules)"
    subprocess.run([sys.executable, "-c", code], check=True, env={**os.environ, "PYTHONPATH": str(ROOT / "src")})


def test_a_chain_is_judged_by_its_edges_though_the_state_is_shared():
    graph = team(
        {"a": {"notes": [GOOD]}, "b": {"notes": [WEAK]}, "c": {"notes": [WEAK]}},
        [("__start__", "a"), ("a", "b"), ("b", "c")],
    )
    trace = run(graph)
    assert received(trace) == {"a": {SOURCE}, "b": {"a"}, "c": {"b"}}
    assert blamed(trace) == ["b"]


def test_every_pack_survives_a_team_that_copies():
    graph = team({"a": lambda s: {"draft": s["source"]}}, [("__start__", "a")])
    trace = run(graph, PACK)
    assert trace.source == briefing(PACK) and judge(trace, PACK).losses == ()


def test_parallel_branches_do_not_see_each_other_and_a_join_sees_both():
    graph = team(
        {
            "a": {"draft": GOOD},
            "b1": {"notes": [WEAK]},
            "b2": {"notes": [GOOD]},
            "b3": {"other": GOOD},
            "c": {"draft": WEAK},
        },
        [("__start__", "a"), ("a", "b1"), ("a", "b2"), ("b2", "b3"), (["b1", "b3"], "c")],
    )
    trace = run(graph)
    assert received(trace) == {"a": {SOURCE}, "b1": {"a"}, "b2": {"a"}, "b3": {"b2"}, "c": {"b1", "b3"}}
    assert blamed(trace) == ["b1", "c"]


def test_a_loop_is_held_to_what_led_to_it_each_time():
    graph = team(
        {"writer": lambda s: {"notes": [f"Draft: {WEAK}"]}, "critic": lambda s: {"other": f"Shorten it. {WEAK}"}},
        [("__start__", "writer"), ("writer", "critic")],
        [("critic", lambda s: "writer" if len(s["notes"]) < 2 else "__end__", ["writer", "__end__"])],
    )
    trace = run(graph)
    assert received(trace) == {
        "writer": {SOURCE},
        "critic": {"writer"},
        "writer (2)": {"critic"},
        "critic (2)": {"writer (2)"},
    }
    assert blamed(trace) == ["writer"]


def test_only_the_branch_that_was_taken_counts_and_a_router_hands_on():
    graph = team(
        {
            "a": {"draft": WEAK},
            "router": {"next": "left"},
            "left": {"other": WEAK},
            "right": {"other": GOOD},
            "c": {"draft": WEAK},
        },
        [("__start__", "a"), ("a", "router"), ("left", "c"), ("right", "c")],
        [("router", lambda s: s["next"], ["left", "right"])],
    )
    trace = run(graph)
    assert received(trace) == {"a": {SOURCE}, "left": {"a"}, "c": {"left"}}
    assert blamed(trace) == ["a"]


def test_a_node_is_not_blamed_for_text_that_was_not_in_its_input():
    types = pytest.importorskip("langgraph.types")
    graph = team(
        {
            "plan": {"draft": GOOD},
            "worker": lambda s: {"notes": [f"Part {s['next']} is done."]},
            "end": {"draft": GOOD},
        },
        [("__start__", "plan"), ("worker", "end")],
        [("plan", lambda s: [types.Send("worker", {"next": n}) for n in "12"], ["worker"])],
    )
    trace = run(graph)
    assert received(trace) == {
        "plan": {SOURCE},
        "worker": set(),
        "worker (2)": set(),
        "end": {"worker", "worker (2)"},
    }
    assert blamed(trace) == []


def test_edges_that_the_graph_does_not_declare():
    types = pytest.importorskip("langgraph.types")
    graph = team(
        {"a": lambda s: types.Command(update={"draft": GOOD}, goto="b"), "b": {"other": WEAK}, "c": {"draft": WEAK}},
        [("__start__", "a"), ("b", "c")],
    )
    trace = run(graph)
    assert received(trace) == {"a": {SOURCE}, "b": {"a"}, "c": {"b"}}
    assert blamed(trace) == ["b"]


def test_a_deferred_node_sees_all_that_led_to_it():
    graph = team(
        {"a": {"draft": GOOD}, "b": {"notes": [WEAK]}, "b2": {"other": WEAK}, "c": {"notes": [WEAK]}},
        [("__start__", "a"), ("__start__", "b"), ("b", "b2"), ("a", "c"), ("b2", "c")],
        c={"defer": True},
    )
    assert received(run(graph))["c"] == {"a", "b2"}


def test_only_new_text_counts():
    graph = team(
        {"a": lambda s: {"draft": GOOD}, "b": lambda s: {"draft": f"{s['draft']}\n{WEAK}", "source": s["source"]}},
        [("__start__", "a"), ("a", "b")],
    )
    trace = run(graph)
    assert trace.steps[-1].output.strip() == WEAK and blamed(trace) == ["b"]


def test_chat_messages_in_the_state():
    messages = pytest.importorskip("langchain_core.messages")
    call = {"name": "search", "args": {}, "id": "1"}
    turns = [
        messages.AIMessage("Let me look that up.", tool_calls=[call]),
        messages.AIMessage([{"type": "text", "text": GOOD}]),
    ]
    graph = team(
        {
            "a": lambda s: {"notes": [turns[len(s["notes"]) // 2]]},
            "tools": {"notes": [messages.ToolMessage("Nothing was found.", tool_call_id="1")]},
            "b": {"notes": [messages.HumanMessage(WEAK, name="b")]},
        },
        [("__start__", "a"), ("tools", "a")],
        [("a", lambda s: "tools" if s["notes"][-1].tool_calls else "b", ["tools", "b"])],
    )
    trace = run(graph)
    assert received(trace) == {"a": {SOURCE}, "b": {"a"}} and blamed(trace) == ["b"]


def test_keys_and_skip_leave_out_what_is_not_meant_to_carry_facts():
    graph = team(
        {"a": {"draft": GOOD, "other": "Some title"}, "reviewer": {"other": "That is fine."}, "b": {"draft": GOOD}},
        [("__start__", "a"), ("a", "reviewer"), ("reviewer", "b")],
    )
    assert blamed(run(graph)) == ["reviewer"]
    for options in ({"keys": ["draft"]}, {"skip": ["reviewer"]}):
        assert [step.agent for step in run(graph, **options).steps] == ["a", "b"]


def test_a_run_that_cannot_be_trusted_is_refused():
    types = pytest.importorskip("langgraph.types")
    graph = team({"a": lambda s: {"draft": types.interrupt("Is this right?")}}, [("__start__", "a")])
    with pytest.raises(ValueError, match="without changing it"):
        trace_langgraph(graph, lambda source: {"source": source.upper()}, [DISCOUNT])
    with pytest.raises(RuntimeError):
        run(graph)


# Examples


@pytest.mark.parametrize(
    ("name", "agent"), [("own_team", "summarizer"), ("messages_file", "summarizer"), ("langgraph_team", "writer")]
)
def test_the_examples_run_and_name_the_right_agent(name, agent, capsys):
    if name == "langgraph_team":
        pytest.importorskip("langgraph")
    runpy.run_path(str(ROOT / "examples" / f"{name}.py"), run_name="__main__")
    assert capsys.readouterr().out.startswith(f"{agent}: discount went from kept to weakened")
