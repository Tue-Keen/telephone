import io
import json
import sys
from types import SimpleNamespace

import pytest

from telephone import PACK, Step, Trace, briefing, cli
from telephone.models import Script
from telephone.record import Recorder
from telephone.teams import DEMO_FACTS, demo_trace


@pytest.fixture(autouse=True)
def shown(monkeypatch):
    """A stand-in for the report. It keeps what it was asked to show."""
    shown = []

    def render(results, facts, format):
        shown.append((results, facts, format))
        return "the report 📞"

    monkeypatch.setitem(sys.modules, "telephone.report", SimpleNamespace(render=render))
    return shown


@pytest.fixture
def model(monkeypatch):
    """Every member repeats the source, so nothing is lost."""
    monkeypatch.setattr(cli, "ChatModel", lambda url, name, **_: Script([briefing()] * 100))


RUN = ["run", "--url", "http://localhost:1/v1", "--model", "some/model:7b"]


def test_the_demo_is_shown(shown, capsys):
    assert cli.main(["demo", "--format", "html"]) == 0
    ((results, facts, format),) = shown
    assert len(results) == 1 and facts == DEMO_FACTS and format == "html"
    assert capsys.readouterr().out == "the report 📞\n"


@pytest.mark.parametrize(("percent", "code"), [("20", 0), ("20.1", 1), ("0", 0)])
def test_too_few_facts_fail_a_build(percent, code):
    assert cli.main(["demo", "--fail-under", percent]) == code  # One of the five demo facts arrives


def test_runs_are_saved_judged_and_never_overwritten(shown, model, tmp_path):
    out = tmp_path / "new" / "folder"
    for _ in range(2):
        assert cli.main([*RUN, "--runs", "2", "--out", str(out), "--fail-under", "100"]) == 0
    assert sorted(path.name for path in out.iterdir()) == [f"row-some-model-7b-{n}.json" for n in range(1, 5)]
    assert len(shown[0][0]) == 2 and shown[0][1] == PACK
    assert cli.main(["compare", *map(str, out.iterdir())]) == 0
    assert len(shown[-1][0]) == 4


def test_facts_and_team_can_be_chosen(shown, model, monkeypatch):
    monkeypatch.setattr(cli, "ChatModel", lambda url, name, **_: Script([PACK[-1].text] * 3))
    assert cli.main([*RUN, "--facts", PACK[-1].id, "--team", "two-researchers"]) == 0
    ((results, facts, _),) = shown
    assert facts == (PACK[-1],) and len(results[0].trace.steps) == 3


@pytest.mark.parametrize(
    "wrong",
    [
        ["--set", "api_key=1"],
        ["--set", "Authorization=Bearer 1"],
        ["--set", "auth=1"],
        ["--set", 'extra_headers={"Authorization": "1"}'],
        ["--set", 'provider={"api_key": "1"}'],
        ["--set", 'a=[{"b": {"access_token": "1"}}]'],
        ["--set", "provider={'api_key': '1'}"],
        ["--set", "x"],
        ["--facts", "nonsense"],
        ["--facts", ","],
        ["--runs", "0"],
        ["--fail-under", "nan"],
        ["--team", "x"],
    ],
)
def test_wrong_options_are_refused(wrong, model):
    with pytest.raises(SystemExit) as stop:
        cli.main([*RUN, *wrong])
    assert stop.value.code == 2


def test_a_saved_trace_is_checked(shown, tmp_path):
    demo_trace().save(tmp_path / "t.json")
    assert cli.main(["check", str(tmp_path / "t.json")]) == 0
    assert len(shown[0][0][0].losses) == 4


@pytest.mark.parametrize("text", ["not json", "[]", "{}", json.dumps({"source": None, "facts": [], "steps": [{}]})])
def test_a_file_that_is_no_trace_is_refused(text, tmp_path, capsys):
    (tmp_path / "t.json").write_text(text)
    assert cli.main(["check", str(tmp_path / "t.json")]) == 2
    assert "t.json is not a trace" in capsys.readouterr().err


@pytest.mark.parametrize("wrong", [{"source": None}, {"info": []}, {"facts": [1]}, {"steps": [{"agent": "a"}]}])
def test_a_trace_with_wrong_contents_is_refused(wrong, tmp_path, capsys):
    good = {"source": "x", "facts": ["demo-pickup"], "steps": [{"agent": "a", "output": "x"}], "info": {}}
    (tmp_path / "t.json").write_text(json.dumps(good | wrong))
    assert cli.main(["check", str(tmp_path / "t.json")]) == 2
    assert "t.json is not a trace" in capsys.readouterr().err


def test_a_mistake_in_our_own_code_is_not_blamed_on_the_file(monkeypatch, tmp_path):
    demo_trace().save(tmp_path / "t.json")
    monkeypatch.setattr(cli, "judge", lambda *_: {}["oops"])
    with pytest.raises(KeyError, match="oops"):
        cli.main(["check", str(tmp_path / "t.json")])


def test_a_trace_without_facts_does_not_pass(tmp_path, capsys):
    Trace("text", (), [Step("a", "text")]).save(tmp_path / "t.json")
    assert cli.main(["check", str(tmp_path / "t.json"), "--fail-under", "80"]) == 2
    assert "no facts" in capsys.readouterr().err


def test_a_missing_file_and_a_missing_server_end_without_a_traceback(monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("no_proxy", "*")
    assert cli.main(["check", str(tmp_path / "none.json")]) == 2
    assert cli.main(["run", "--url", "http://127.0.0.1:1/v1", "--model", "m"]) == 2
    assert "Is the server running" in capsys.readouterr().err


def test_traces_with_different_facts_are_not_compared(tmp_path, capsys):
    demo_trace().save(tmp_path / "a.json")
    recorder = Recorder()
    recorder.step("a", recorder.source)
    recorder.save(tmp_path / "b.json")
    assert cli.main(["compare", str(tmp_path / "a.json"), str(tmp_path / "b.json")]) == 2
    assert "different facts" in capsys.readouterr().err


def test_the_facts_are_listed(capsys):
    assert cli.main(["facts"]) == 0
    assert all(fact.id in line and fact.text in line for fact, line in zip(PACK, _lines(capsys), strict=True))


def _lines(capsys):
    return capsys.readouterr().out.splitlines()


@pytest.mark.parametrize(("console", "expected"), [(True, b"the report ?"), (False, "the report 📞".encode())])
def test_an_old_windows_encoding_does_not_crash(monkeypatch, console, expected):
    stream = io.TextIOWrapper(io.BytesIO(), encoding="cp1252")
    stream.isatty = lambda: console
    monkeypatch.setattr(sys, "stdout", stream)
    assert cli.main(["demo"]) == 0
    stream.flush()
    assert stream.buffer.getvalue().strip() == expected


def test_settings_reach_the_model(shown, monkeypatch):
    seen = {}
    monkeypatch.setattr(cli, "ChatModel", lambda url, name, **more: seen.update(more) or Script([briefing()] * 4))
    assert cli.main([*RUN, "--temperature", "0.7", "--set", "max_tokens=90", "--set", "reasoning_effort=none"]) == 0
    assert seen == {"timeout": 1800, "temperature": 0.7, "extra": {"max_tokens": 90, "reasoning_effort": "none"}}
