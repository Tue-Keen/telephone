import asyncio

import pytest

from telephone import PACK, SOURCE, Trace, briefing
from telephone.record import Recorder

NOTHING = "Nothing to say."


def received(recorder):
    return [(step.agent, step.received) for step in recorder.trace.steps]


def test_the_agent_that_lost_the_facts_is_named(tmp_path):
    recorder = Recorder()
    assert recorder.source == briefing()
    recorder.step("a", recorder.source)
    recorder.step("b", NOTHING, received="a", seconds=1.5, tokens=3)
    recorder.step("c", NOTHING)
    assert received(recorder) == [("a", (SOURCE,)), ("b", ("a",)), ("c", ("b",))]
    assert [(loss.fact, loss.agent) for loss in recorder.result().losses] == [(fact.id, "b") for fact in PACK]
    recorder.save(tmp_path / "t.json")
    assert Trace.load(tmp_path / "t.json") == recorder.trace


def test_wrapped_functions_are_recorded_and_still_work():
    recorder = Recorder()

    @recorder.wrap("upper", received=SOURCE)
    def upper(text, end=""):
        """Shout."""
        return text.upper() + end

    lower = recorder.wrap("lower", str.lower)
    assert upper("a", end="!") == "A!" and lower("B") == "b"
    assert upper.__name__ == "upper" and upper.__doc__ == "Shout."
    assert received(recorder) == [("upper", (SOURCE,)), ("lower", ("upper",))]
    assert all(step.seconds >= 0 for step in recorder.trace.steps)


def test_async_agents_side_by_side_do_not_seem_to_feed_each_other():
    recorder = Recorder()

    class Agent:
        async def __call__(self, text):
            await asyncio.sleep(0)
            return text

    @recorder.wrap("b")
    async def b(text):
        await asyncio.sleep(0)
        return text

    async def work():
        return await asyncio.gather(recorder.wrap("a", Agent())("1"), b("2"))

    assert asyncio.run(work()) == ["1", "2"]
    assert sorted(received(recorder)) == [("a", (SOURCE,)), ("b", (SOURCE,))]


def test_a_failing_agent_is_not_recorded():
    recorder = Recorder()
    with pytest.raises(ZeroDivisionError):
        recorder.wrap("a", lambda: 1 / 0)()
    assert recorder.trace.steps == []


def test_what_cannot_be_recorded_is_refused():
    recorder = Recorder()
    with pytest.raises(ValueError, match="ghost"):
        recorder.step("a", "x", received="ghost")
    with pytest.raises(ValueError, match=SOURCE):
        recorder.step(SOURCE, "x")
    with pytest.raises(TypeError, match="dict"):
        recorder.wrap("a", dict)()
    with pytest.raises(ValueError, match="at least one"):
        Recorder([])
    with pytest.raises(ValueError, match=PACK[0].id):
        Recorder(source=NOTHING)
