import pytest

from tuephonic import PACK, SOURCE, Status, briefing, judge
from tuephonic.models import ModelError, Script
from tuephonic.teams import DEMO_FACTS, TEAMS, Member, Team, demo_trace, run_team


@pytest.mark.parametrize("team", TEAMS.values(), ids=TEAMS)
def test_every_member_gets_what_it_should_and_nothing_else(team):
    replies = {member.name: f"Text of {member.name}." for member in team.members}
    script = Script(replies.values())
    trace = run_team(team, script, PACK)
    assert [(step.agent, step.output, step.received) for step in trace.steps] == [
        (member.name, replies[member.name], member.receives) for member in team.members
    ]
    for member, (system, prompt) in zip(team.members, script.asked, strict=True):
        assert system == member.instructions
        for name, text in {SOURCE: briefing(), **replies}.items():
            assert (text in prompt) == (name in member.receives)


def test_a_team_that_repeats_everything_loses_nothing():
    team = TEAMS["row"]
    trace = run_team(team, Script([briefing()] * len(team.members)))
    assert judge(trace, PACK).losses == ()
    assert trace.info["team"] == "row" and {"model", "date", "settings"} <= trace.info.keys()


def test_a_source_that_lacks_a_fact_is_refused_before_the_model_is_asked():
    script = Script(["x"])
    with pytest.raises(ValueError, match=PACK[0].id):
        run_team(TEAMS["row"], script, PACK, "Nothing here.")
    assert script.asked == []


def test_the_member_whose_model_failed_is_named():
    with pytest.raises(ModelError, match="Summarizer"):
        run_team(TEAMS["row"], Script(["one"]))


@pytest.mark.parametrize(
    "members",
    [
        (Member("a", "", ("b",)), Member("b", "")),
        (Member("a", ""), Member("a", "")),
        (Member(SOURCE, ""),),
        (Member("a", "", ()),),
    ],
)
def test_a_team_that_cannot_work_is_refused(members):
    with pytest.raises(ValueError):
        Team("broken", members)


def test_the_demo_shows_every_kind_of_loss_and_says_it_is_scripted():
    trace = demo_trace()
    result = judge(trace, DEMO_FACTS)
    assert [(loss.fact, loss.agent, loss.after) for loss in result.losses] == [
        ("demo-refund", "Summarizer", Status.WEAKENED),
        ("demo-norway", "Writer", Status.WEAKENED),
        ("demo-warranty", "Writer", Status.CHANGED),
        ("demo-invoice", "Reviewer", Status.MISSING),
    ]
    assert result.final("demo-pickup") == Status.KEPT
    assert "Scripted" in trace.info["note"] and "no model" in trace.info["model"]
    assert all(step.seconds is None and step.tokens is None for step in trace.steps)
    assert not {fact.id for fact in DEMO_FACTS} & {fact.id for fact in PACK}
