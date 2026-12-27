import asyncio
from pathlib import Path

import pytest

from tuephonic import PACK, SOURCE, Trace, briefing
from tuephonic.record import Recorder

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


@pytest.mark.parametrize("wrapped", [False, True])
@pytest.mark.parametrize("said", ["b", None])
def test_a_skipped_agent_is_not_recorded_and_does_not_break_the_chain(wrapped, said):
    recorder = Recorder(skip=("boss", "reviewer"))

    def turn(agent, output, received=None):
        if wrapped:
            recorder.wrap(agent, lambda: output, received=received)()
        else:
            recorder.step(agent, output, received)

    turn("boss", "Go ahead.")
    turn("a", recorder.source, said and "boss")
    turn("reviewer", True)  # It need not even be text
    turn("boss", "Go on.", said and "reviewer")
    turn("b", NOTHING, said and ("boss", "a"))
    turn("reviewer", "Fine.")
    assert received(recorder) == [("a", (SOURCE,)), ("b", ("a",))]
    assert {loss.agent for loss in recorder.result().losses} == {"b"}


def test_a_skipped_agent_hands_on_all_that_it_was_given():
    recorder = Recorder(skip="manager")
    recorder.step("a", NOTHING)
    recorder.step("b", recorder.source, received=SOURCE)
    recorder.step("manager", "Merge these.", received=("a", "b"))
    recorder.step("c", NOTHING, received="manager")
    assert received(recorder)[-1] == ("c", ("a", "b"))


def test_an_async_agent_can_be_skipped():
    recorder = Recorder(skip=["reviewer"])

    @recorder.wrap("reviewer")
    async def reviewer(text):
        return "Fine."

    assert asyncio.run(reviewer("x")) == "Fine." and recorder.trace.steps == []


def test_half_an_emoji_can_be_saved(tmp_path):
    recorder = Recorder()
    recorder.step("a", "Hi \ud83d there 📞")
    recorder.save(tmp_path / "t.json")
    assert Trace.load(tmp_path / "t.json").steps[0].output == "Hi \ufffd there 📞"


@pytest.mark.parametrize("broken", ["write_text", "replace"])
def test_a_failed_save_leaves_the_old_file_and_nothing_else(tmp_path, monkeypatch, broken):
    recorder = Recorder()
    recorder.save(tmp_path / "t.json")
    before = (tmp_path / "t.json").read_text(encoding="utf-8")

    def fail(path, *_, **__):
        path.write_bytes(b"half")
        raise OSError("disk full")

    monkeypatch.setattr(Path, broken, fail)
    recorder.step("a", NOTHING)
    with pytest.raises(OSError, match="disk full"):
        recorder.save(tmp_path / "t.json")
    assert [path.name for path in tmp_path.iterdir()] == ["t.json"]
    assert (tmp_path / "t.json").read_text(encoding="utf-8") == before
