import pytest

from tuephonic import SOURCE, Status, Step, Trace, judge
from tuephonic.facts import DISCOUNT

GOOD = "You can give a discount of up to 15% on orders above $500."
WEAK = "Discounts go up to 15%."
BAD = "Every order gets at least 15% discount."


def run(*steps: Step):
    return judge(Trace(DISCOUNT.text, ("discount",), list(steps)), [DISCOUNT])


def test_the_agent_that_drops_a_limit_is_named_and_the_next_one_is_not():
    result = run(
        Step("researcher", GOOD),
        Step("summarizer", WEAK, ("researcher",)),
        Step("writer", WEAK, ("summarizer",)),
    )
    (loss,) = result.losses
    assert (loss.agent, loss.before, loss.after) == ("summarizer", Status.KEPT, Status.WEAKENED)
    assert loss.lost == ("only on orders over $500",) and loss.quote == WEAK
    assert result.final("discount") == Status.WEAKENED


def test_a_fact_can_get_worse_twice():
    result = run(Step("a", WEAK), Step("b", BAD, ("a",)))
    assert [(loss.agent, loss.after) for loss in result.losses] == [
        ("a", Status.WEAKENED),
        ("b", Status.CHANGED),
    ]


def test_the_best_text_an_agent_was_given_counts():
    steps = Step("a", WEAK), Step("b", GOOD), Step("c", WEAK, ("a", "b"))
    assert [loss.agent for loss in run(*steps).losses] == ["a", "c"]


def test_nobody_is_blamed_when_nothing_is_lost():
    assert run(Step("a", GOOD), Step("b", GOOD, ("a", SOURCE))).losses == ()


@pytest.mark.parametrize(
    ("trace", "message"),
    [
        (Trace(DISCOUNT.text, ("discount",)), "no steps"),
        (Trace(WEAK, ("discount",), [Step("a", GOOD)]), "source itself"),
        (Trace(DISCOUNT.text, ("discount", "other"), [Step("a", GOOD)]), "other"),
        (Trace(DISCOUNT.text, ("discount",), [Step("a", GOOD, ("ghost",))]), "ghost"),
    ],
)
def test_a_trace_that_cannot_be_judged_is_refused(trace, message):
    with pytest.raises(ValueError, match=message):
        judge(trace, [DISCOUNT])


def test_a_trace_survives_saving(tmp_path):
    trace = Trace(DISCOUNT.text, ("discount",), [Step("a", GOOD, seconds=1.5)], {"model": "é"})
    trace.save(tmp_path / "t.json")
    assert Trace.load(tmp_path / "t.json") == trace
