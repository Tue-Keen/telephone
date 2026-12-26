import pytest

from telephone import SOURCE, Fact, Part, Status, Step, Trace, judge
from telephone.scores import Tally, counted_turns, given, score

COLOUR = Fact("colour", "number", "The door is red.", ("door",), Part("red", ("red",)), (), ("blue",))
PRICE = Fact(
    "price",
    "limit",
    "The fee is at most 9 euros.",
    ("fee",),
    Part("9 euros", ("9 euros",)),
    (Part("at most", ("most",)),),
)
FACTS = (COLOUR, PRICE)
GOOD = "The door is red.\nThe fee is at most 9 euros."
WEAK = "The door is red.\nThe fee is 9 euros."
BAD = "The door is blue.\nThe fee is 9 euros."


def run(*steps, **info):
    return judge(Trace(GOOD, ("colour", "price"), list(steps), {"team": "Trio", "model": "m1", **info}), FACTS)


def chain(*outputs, **info):
    names = ("reader", "summarizer", "writer")
    sources = (SOURCE, *names)
    return run(*(Step(n, o, (s,)) for n, o, s in zip(names, outputs, sources, strict=False)), **info)


def by_name(scores):
    return {score.name: score for score in scores}


def test_an_agent_is_only_judged_on_facts_it_was_given_in_full():
    (group,) = score([chain(GOOD, WEAK, "Nothing.")], FACTS)
    agents = by_name(group.agents)
    assert agents["reader"].total == Tally(kept=2)
    assert agents["summarizer"].total == Tally(kept=1, weakened=1)
    assert agents["writer"].total == Tally(missing=1)
    assert group.arrived.total == Tally(missing=2)
    assert by_name(group.kinds)["number"].total == Tally(kept=2, missing=1)
    assert [(f.fact, f.first_lost) for f in group.facts] == [("colour", {"writer": 1}), ("price", {"summarizer": 1})]


def test_an_agent_that_never_got_a_good_fact_is_listed_with_nothing_to_judge():
    (group,) = score([chain("Nothing.", "Nothing.")], FACTS)
    assert by_name(group.agents)["summarizer"].total.total == 0
    assert by_name(group.agents)["summarizer"].lowest is None


def test_several_runs_keep_their_spread():
    (group,) = score([chain(GOOD, GOOD), chain(GOOD, WEAK), chain(GOOD, BAD)], FACTS)
    assert group.runs == 3
    assert group.arrived.total == Tally(kept=3, weakened=2, changed=1)
    assert (group.arrived.lowest.kept, group.arrived.highest.kept) == (0, 2)
    summarizer = by_name(group.agents)["summarizer"]
    assert (summarizer.total.kept, summarizer.lowest.kept, summarizer.highest.kept) == (3, 0, 2)
    price = group.facts[1]
    assert price.arrived == Tally(kept=1, weakened=2) and price.first_lost == {"summarizer": 2}


def test_an_agent_that_speaks_twice_counts_once_and_its_last_chance_decides():
    result = run(
        Step("lead", "Please start."),
        Step("reader", GOOD),
        Step("lead", GOOD, ("lead", "reader")),
    )
    assert counted_turns(result)["lead", "price"] == 2
    (group,) = score([result], FACTS)
    assert by_name(group.agents)["lead"].total == Tally(kept=2)
    assert group.facts[0].first_lost == {}


def test_a_second_turn_without_the_fact_does_not_excuse_the_first():
    result = run(Step("lead", "Please start."), Step("reader", "Hello.", ("lead",)), Step("lead", "Bye.", ("reader",)))
    (group,) = score([result], FACTS)
    assert by_name(group.agents)["lead"].total == Tally(missing=2)
    assert by_name(group.agents)["reader"].total.total == 0


def test_in_a_team_that_is_not_a_chain_the_best_text_counts():
    result = run(Step("a", BAD), Step("b", GOOD), Step("c", WEAK, ("a", "b")), Step("d", WEAK, ()))
    assert given(result)[2, "price"] == Status.KEPT
    (group,) = score([result], FACTS)
    assert by_name(group.agents)["c"].total == Tally(kept=1, weakened=1)
    assert by_name(group.agents)["d"].total.total == 0


def test_what_was_given_agrees_with_the_judge():
    result = run(
        Step("a", WEAK), Step("b", GOOD), Step("a", BAD, ("a", "b")), Step("c", BAD, ("a",)), Step("d", "", ())
    )
    before = given(result)
    worse = [
        (fact, step.agent, before[i, fact], result.findings[i, fact].status)
        for fact in result.trace.facts
        for i, step in enumerate(result.trace.steps)
        if result.findings[i, fact].status.rank > before[i, fact].rank
    ]
    assert worse == [(loss.fact, loss.agent, loss.before, loss.after) for loss in result.losses]


def test_teams_models_and_scripted_runs_are_not_mixed():
    groups = score([chain(GOOD), chain(GOOD, model="m2"), chain(GOOD, scripted=True), chain(BAD)], FACTS)
    assert [(g.model, g.scripted, g.runs) for g in groups] == [("m1", False, 2), ("m2", False, 1), ("m1", True, 1)]


def test_a_fact_that_was_not_given_is_named():
    with pytest.raises(ValueError, match="price"):
        score([chain(GOOD)], [COLOUR])
