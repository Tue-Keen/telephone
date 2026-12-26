import json
import re
from html.parser import HTMLParser

import pytest
from test_scores import BAD, FACTS, GOOD, WEAK, chain, run

from telephone import Fact, Part, Step, Trace, judge
from telephone.report import render

FORMATS = ("text", "markdown", "html", "json")
NASTY = (
    "The door | is `red` <script>alert(1)</script> <img src=x onerror=y> "
    '[a](http://evil.test) **b** & "c" \x1b[31m\u202e'
)


@pytest.mark.parametrize("format", FORMATS)
def test_one_run_says_who_lost_what_and_how(format):
    page = render([chain(GOOD, BAD, BAD)], FACTS, format)
    assert "The Summarizer lost facts: 2 of the 2 facts it was given in full" in page
    assert "Trio" in page and "m1" in page
    assert "The fee is at most 9 euros." in page and "The fee is 9 euros." in page
    assert "at most" in page
    assert "red (the text now says something else)" in page
    assert "scripted" not in page.lower() or format == "json"


@pytest.mark.parametrize("format", FORMATS[:3])
def test_every_mark_comes_with_a_word_or_letter(format):
    page = render([chain(GOOD, WEAK, "The door is blue.")], FACTS, format)
    page = re.sub(r"<[^>]+>", "", page)
    for symbol, word in (("✅", "kept"), ("⚠️", "weakened"), ("❌", "changed"), ("⬜", "missing")):
        assert f"{symbol} {word[0].upper() if format == 'text' else word}" in page


@pytest.mark.parametrize("format", FORMATS[:3])
@pytest.mark.parametrize("runs", [1, 2])
def test_a_scripted_example_says_so(format, runs):
    assert "scripted example" in render([chain(GOOD, scripted=True)] * runs, FACTS, format)


@pytest.mark.parametrize("format", FORMATS[:3])
def test_several_runs_show_counts_and_spread(format):
    runs = [chain(GOOD, GOOD), chain(GOOD, BAD), chain(GOOD, WEAK, model="m2")]
    page = render(runs, FACTS, format)
    for words in (
        "2 teams or models",
        "over 3 runs",
        "2 of 4 (50%)",
        "0 of 2",
        "2 of 2",
        "only 1 run",
        "may be chance",
    ):
        assert words in page
    assert "summarizer (1 of 2 runs)" in page
    assert page.count("%") == 1 or format == "html"  # One run gets no percentage


def test_runs_on_different_facts_are_not_compared_silently():
    other = judge(Trace("The door is red.", ("colour",), [Step("a", "The door is red.")], {"model": "m2"}), FACTS)
    assert "not tested on the same facts" in render([chain(GOOD), other], FACTS, "text")


def test_the_headline_names_a_tie_and_does_not_praise_too_much():
    tie = render([chain(WEAK, "The door is blue.")], FACTS, "text")
    assert "The Reader and the Summarizer lost the most: 1 fact each" in tie
    assert "Every fact arrived whole: 2 of 2" in render([chain(GOOD)], FACTS, "text")
    cut_off = render([run(Step("a", GOOD), Step("b", "Hello.", ()))], FACTS, "text")
    assert "but only 0 of 2 arrived whole" in cut_off


def test_turns_are_told_apart_and_a_repaired_loss_is_explained():
    page = render([run(Step("lead", "Please start."), Step("lead", GOOD))], FACTS, "text")
    assert "lead (turn 1)" in page and "lead (turn 2)" in page
    assert "Only that later turn is counted" in " ".join(page.split())


def test_a_loss_that_was_already_a_loss_says_so():
    page = render([chain(WEAK, BAD)], FACTS, "text")
    assert "The Reader and the Summarizer lost the most" in page
    page = " ".join(render([chain(WEAK, "The door is red.")], FACTS, "text").split())
    assert "already weakened when it reached summarizer" in page


class Tags(HTMLParser):
    def __init__(self):
        super().__init__()
        self.open, self.seen = [], []

    def handle_starttag(self, tag, attrs):
        self.seen.append((tag, dict(attrs)))
        if tag != "meta":
            self.open.append(tag)

    def handle_endtag(self, tag):
        assert self.open.pop() == tag


def nasty(runs=1):
    fact = Fact(NASTY, NASTY, NASTY, ("door",), Part(NASTY, ("red",)), (Part(NASTY, ("onerror",)),))
    info = {"team": NASTY, "model": NASTY}
    steps = [Step(NASTY, NASTY), Step("b" + NASTY, "The door is `red` | <b>\n\n# x", (NASTY,))]
    return [judge(Trace(NASTY, (NASTY,), steps, info), [fact])] * runs, [fact]


@pytest.mark.parametrize("runs", [1, 2])
def test_html_is_one_safe_file(runs):
    page = render(*nasty(runs), "html")
    tags = Tags()
    tags.feed(page)
    assert tags.open == []
    assert not {tag for tag, _ in tags.seen} & {"script", "img", "a", "b", "link", "iframe"}
    assert not any(name.startswith("on") or name in ("src", "href") for _, attrs in tags.seen for name in attrs)
    assert "url(" not in page and "@import" not in page
    assert "prefers-color-scheme:dark" in page and "\x1b" not in page and "\u202e" not in page


@pytest.mark.parametrize("runs", [1, 2])
def test_markdown_keeps_its_tables_and_shows_text_as_text(runs):
    page = render(*nasty(runs), "markdown")
    tables = [block.splitlines() for block in page.split("\n\n") if block.startswith("| ")]
    assert tables
    for table in tables:
        assert len({len(re.findall(r"(?<!\\)\|", line)) for line in table}) == 1
    assert not re.search(r"<(?!br>)", page)
    assert not re.search(r"(?<!\\)`|(?<!\\)\[|://", page.replace(r"\://", ""))


@pytest.mark.parametrize("runs", [1, 2])
def test_text_cannot_steer_a_terminal(runs):
    assert not re.search(r"[\x00-\x09\x0b-\x1f\x7f-\x9f\u202e]", render(*nasty(runs), "text"))


def test_json_holds_the_whole_story():
    data = json.loads(render([chain(GOOD, WEAK), chain(GOOD, BAD)], FACTS, "json"))
    (group,) = data["scores"]
    assert group["arrived"]["total"] == {"kept": 1, "weakened": 2, "missing": 0, "changed": 1}
    assert len(group["arrived"]["runs"]) == group["runs"] == 2
    assert data["runs"][1]["turns"][1] == {"agent": "summarizer", "facts": {"colour": "changed", "price": "weakened"}}
    assert data["runs"][0]["losses"][0]["agent"] == "summarizer"


def test_a_very_long_quote_is_marked_as_shortened():
    page = render([chain("The fee is 9 euros " + "and more " * 200)], FACTS, "html")
    assert "(shortened)" in page


def test_wrong_use_is_refused():
    with pytest.raises(ValueError, match="Choose one of: text, markdown, html, json"):
        render([chain(GOOD)], FACTS, "pdf")
    with pytest.raises(ValueError, match="no results"):
        render([], FACTS, "text")
