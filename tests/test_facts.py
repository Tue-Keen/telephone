import random
import re
from collections import Counter

import pytest

from telephone import PACK, SOURCE, Status, Step, Trace, briefing, check, judge
from telephone.check import normal
from telephone.facts import FILLER, OPENING

KINDS = {"number", "limit", "condition", "exception", "negation", "doubt", "date"}


def matches(fact, text):
    return any(re.search(pattern, normal(text), re.IGNORECASE) for pattern in fact.topic)


def test_the_pack_has_20_facts_with_2_to_4_of_each_kind():
    kinds = Counter(fact.kind for fact in PACK)
    assert len(PACK) == len({fact.id for fact in PACK}) == 20
    assert set(kinds) == KINDS and all(2 <= count <= 4 for count in kinds.values())


@pytest.mark.parametrize("fact", PACK, ids=lambda fact: fact.id)
def test_a_fact_matches_its_own_topic_and_no_other(fact):
    assert [other.id for other in PACK if matches(other, fact.text)] == [fact.id]


@pytest.mark.parametrize("line", [OPENING, *FILLER])
def test_the_filler_speaks_of_no_fact(line):
    assert [fact.id for fact in PACK if matches(fact, line)] == []


def test_the_briefing_is_short_and_says_every_fact():
    text = briefing()
    assert len(text.split()) < 600
    assert all(fact.text in text and check(fact, text).status == Status.KEPT for fact in PACK)


def test_any_choice_of_facts_makes_a_source_that_can_be_judged():
    dice = random.Random(7)
    choices = [(fact,) for fact in PACK] + [tuple(dice.sample(PACK, dice.randint(2, 20))) for _ in range(100)]
    for facts in choices:
        text = briefing(facts)
        said = {fact.id for fact in PACK if check(fact, text).status == Status.KEPT}
        silent = {fact.id for fact in PACK if check(fact, text).status == Status.MISSING}
        assert said == {fact.id for fact in facts} and len(said) + len(silent) == 20


def test_the_whole_pack_can_be_judged_and_a_faithful_agent_is_not_blamed():
    trace = Trace(briefing(), tuple(fact.id for fact in PACK), [Step("copyist", briefing(), (SOURCE,))])
    assert judge(trace, PACK).losses == ()
