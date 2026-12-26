"""Turn results into a report that people can read: text, Markdown, HTML or JSON.

The report is first built as a list of plain blocks. Each format then writes the same blocks, and is the only
place where text is escaped, so nothing from a trace can reach the page in another way.
"""

from __future__ import annotations

import html
import json
import re
import textwrap
import unicodedata
from collections import Counter
from collections.abc import Callable, Iterable, Sequence
from dataclasses import asdict, dataclass

from telephone.scores import (
    Score,
    Scores,
    Tally,
    agent_names,
    counted_turns,
    culprits,
    given,
    is_silent,
    label,
    score,
    was_carried,
)
from telephone.types import Fact, Finding, Result, Status

SYMBOLS = {Status.KEPT: "✅", Status.WEAKENED: "⚠️", Status.CHANGED: "❌", Status.MISSING: "⬜"}
MEANINGS = {
    Status.KEPT: "the fact is there in full",
    Status.WEAKENED: "the main point is there, but a limit, exception or doubt is gone",
    Status.CHANGED: "the text says something else",
    Status.MISSING: "the text does not say it",
}
HOW_IT_WORKS = (
    "Fixed rules looked for certain words; no model judged the texts. An unusual wording can be misread, "
    "so read what the agent wrote before you blame it."
)
WHAT_COUNTS = "Only facts that the agent was given in full are counted. It is not judged on the others."
ONLY_COMMENTS = "If it only comments, leave it out with skip= in the adapter, or do not record it."
MADE_UP_FOR = (
    "The headline holds these against nobody. If the other text was written later and from this one alone, the rules "
    "have probably misread one of the two."
)
LONGEST_QUOTE = 600


@dataclass(frozen=True)
class Heading:
    text: str
    level: int = 2


@dataclass(frozen=True)
class Note:
    text: str


@dataclass(frozen=True)
class Legend:
    """What the four marks mean."""


@dataclass(frozen=True)
class Table:
    """The first cell of a row names it. A status is shown as a mark with a word or letter."""

    head: tuple[str, ...]
    rows: tuple[tuple[str | Status, ...], ...]
    details: tuple[str, ...] = ()  # A longer text for each row name, where there is room


@dataclass(frozen=True)
class Lost:
    fact: str
    agent: str
    turn: str  # The agent, with the number of the turn if it spoke more than once
    before: Status
    after: Status
    planted: str
    wrote: str
    gone: str
    note: str
    blamed: bool  # The fact is not whole at the end because of this turn
    carried: bool  # Another agent carried the fact past this turn
    silent: bool  # The whole text mentions none of the facts


Block = Heading | Note | Legend | Table | Lost


@dataclass(frozen=True)
class Report:
    headline: str
    about: str
    blocks: tuple[Block, ...]


def render(results: list[Result], facts: Iterable[Fact], format: str) -> str:
    """Write a report on one run, or a comparison of several."""
    writers = {"text": _text, "markdown": _markdown, "html": _html}
    if format != "json" and format not in writers:
        raise ValueError(f"Unknown format {format!r}. Choose one of: {', '.join([*writers, 'json'])}")
    if not results:
        raise ValueError("There are no results to report on.")
    facts = tuple(facts)
    scores = score(results, facts)
    if format == "json":
        return _json(results, facts, scores)
    report = _one_run(results[0], facts, scores[0]) if len(results) == 1 else _several_runs(scores, facts)
    return writers[format](report)


# What the report says


def _one_run(result: Result, facts: tuple[Fact, ...], scores: Scores) -> Report:
    planted = [fact for fact in facts if fact.id in result.trace.facts]
    turns = _turn_names(result)
    grid = Table(
        ("Fact", *turns),
        tuple((f.id, *(result.findings[i, f.id].status for i in range(len(turns)))) for f in planted),
        tuple(fact.text for fact in planted),
    )
    blocks: list[Block] = [
        *_others_at_the_end(scores),
        Heading("Each fact, agent by agent"),
        Legend(),
        grid,
        *_what_was_lost(_losses(result, planted)),
        Heading("How each agent did"),
        Note(WHAT_COUNTS),
        *_tallies("Agent", scores.agents, spread=False),
        Note(HOW_IT_WORKS),
    ]
    return Report(_headline(scores), _about(scores), tuple(blocks))


def _several_runs(groups: list[Scores], facts: tuple[Fact, ...]) -> Report:
    runs = sum(group.runs for group in groups)
    blocks: list[Block] = [
        Heading("How many facts arrived whole"),
        Table(
            ("Team and model", "Runs", "Arrived whole", "Lowest run", "Highest run", "Weakened", "Changed", "Missing"),
            tuple((_who(g), str(g.runs), _share_of_runs(g), *_spread(g.arrived, g.runs), *_rest(g)) for g in groups),
        ),
    ]
    if len(groups) > 1:
        headline = f"{len(groups)} teams or models side by side, over {runs} runs"
        about = f"Compared: {'; '.join(_who(group) for group in groups)}."
        blocks.append(
            Note(
                "A difference between two rows that is smaller than the gap between the lowest and highest run "
                "of one row may be chance. One run shows no gap at all."
            )
        )
        if len({frozenset(fact.fact for fact in group.facts) for group in groups}) > 1:
            blocks.append(Note("The rows were not tested on the same facts, so they cannot be compared directly."))
    else:
        headline, about = _headline(groups[0]), _about(groups[0])
    texts = {fact.id: fact.text for fact in facts}
    level = 3 if len(groups) > 1 else 2
    for group in groups:
        if len(groups) > 1:
            blocks += [Heading(f"{_who(group)}, {_runs(group.runs)}"), Note(f"{_headline(group)}.")]
        blocks += [
            Heading("How each agent did", level),
            Note(WHAT_COUNTS),
            *_tallies("Agent", group.agents, spread=group.runs > 1),
            *(
                Note(f"{_silent_text(agent.name)} in {agent.silent} of {_runs(group.runs)}. {ONLY_COMMENTS}")
                for agent in group.agents
                if agent.silent
            ),
            Heading("Which kinds of fact were lost", level),
            Note("The same counts by kind. A fact counts once for each agent that was given it in full."),
            *_tallies("Kind", group.kinds, spread=group.runs > 1),
            Heading("Who lost each fact first", level),
            Note("Only runs in which the fact did not arrive whole. Two agents side by side can both have lost it."),
            Table(
                ("Fact", "Arrived whole", "First lost by"),
                tuple(
                    (
                        fact.fact,
                        f"{fact.arrived.kept} of {_runs(fact.arrived.total)}",
                        ", ".join(f"{who} ({n} of {_runs(fact.arrived.total)})" for who, n in fact.first_lost.items())
                        or ("no agent" if not fact.arrived.lost else "not known"),
                    )
                    for fact in group.facts
                ),
                tuple(texts[fact.fact] for fact in group.facts),
            ),
        ]
    return Report(headline, about, (*blocks, Note(HOW_IT_WORKS)))


def _headline(scores: Scores) -> str:
    """First what arrived, then the agent because of which the most did not arrive in full."""
    end = scores.arrived.total
    over = f"Over {scores.runs} runs, " if scores.runs > 1 else ""
    if not end.lost:
        return f"{over}{'every' if over else 'Every'} fact arrived whole: {_kept(end)}"
    arrived = f"{over}{end.kept} of {_facts(end.total)} arrived whole"
    losers = [agent for agent in scores.agents if agent.blamed]
    if not losers:
        return f"{arrived}. No agent can be named for the rest, because the run does not say where a text came from"
    most = max(agent.blamed for agent in losers)
    top = [agent for agent in losers if agent.blamed == most]
    if len(top) == 1:
        (agent,) = top
        if agent.silent == len(agent.runs):
            return f"{arrived}. {_silent_text(agent.name)}"
        verb = "lost" if len(losers) == 1 else "lost the most:"
        return f"{arrived}. {_the(agent.name)} {verb} {most} of the {_facts(agent.total.total)} it was given in full"
    names = [_the(agent.name) for agent in top]
    names = [names[0], *(name[0].lower() + name[1:] for name in names[1:])]
    who = f"{', '.join(names[:-1])} and {names[-1]}"
    given_in_full = {agent.total.total for agent in top}
    if len(given_in_full) == 1:
        share = f"{most} of the {_facts(given_in_full.pop())} each was given in full"
    else:
        share = f"{_facts(most)} each"
    return f"{arrived}. {who} lost {'' if len(top) == len(losers) else 'the most: '}{share}"


def _silent_text(agent: str) -> str:
    return f"{_the(agent)}'s text mentions none of the facts"


def _others_at_the_end(scores: Scores) -> list[Block]:
    end = scores.arrived.total
    rest = [f"{getattr(end, s)} {s}" for s in ("weakened", "changed", "missing") if getattr(end, s)]
    return [Note(f"The others at the end: {', '.join(rest)}.")] if rest else []


def _what_was_lost(losses: list[Lost]) -> list[Block]:
    """In full what did harm, and in one line each what another agent made up for or a mere comment left out."""
    silent = dict.fromkeys(lost.turn for lost in losses if lost.silent)
    full = [lost for lost in losses if not lost.silent and not lost.carried]
    blocks: list[Block] = [
        Heading("What was lost, and where"),
        *(Note(f"{_silent_text(turn)}. {ONLY_COMMENTS}") for turn in silent),
        *full,
    ]
    if not silent and not full:
        blocks.append(Note("Nothing was lost on the way to the end."))
    carried: dict[str, list[str]] = {}
    for lost in losses:
        if lost.carried and not lost.silent:
            carried.setdefault(lost.turn, []).append(f"{lost.fact} ({lost.after})")
    if carried:
        blocks += [Heading("Not in full here, but another text on the way had it"), Note(MADE_UP_FOR)]
        blocks += [Note(f"{turn}: {', '.join(facts)}.") for turn, facts in carried.items()]
    return blocks


def _losses(result: Result, planted: list[Fact]) -> list[Lost]:
    before, counted, blamed = given(result), counted_turns(result), culprits(result)
    agents, turns = agent_names(result.trace), _turn_names(result)
    found = []
    for fact in planted:
        for position, agent in enumerate(agents):
            was, now = before[position, fact.id], result.findings[position, fact.id]
            if now.status.rank <= was.rank:
                continue
            note, judged = "", counted.get((agent, fact.id)) == position
            if was != Status.KEPT:
                note = f"The fact was already {was} when it reached {agent}, so it is not in this agent's count."
            elif not judged:
                note = f"{agent} was given the fact in full in another turn too. Only that turn is counted."
            wrote = now.quote or "(nothing about this)"
            found.append(
                Lost(
                    fact=fact.id,
                    agent=agent,
                    turn=turns[position],
                    before=was,
                    after=now.status,
                    planted=fact.text,
                    wrote=wrote,
                    gone=_gone(now),
                    note=note,
                    blamed=(position, fact.id) in blamed,
                    carried=was_carried(result, blamed, position, fact.id),
                    silent=is_silent(result, position),
                )
            )
    return found


def _gone(finding: Finding) -> str:
    if finding.status == Status.CHANGED:
        return f"{finding.lost[0]} (the text now says something else)"
    if finding.status == Status.MISSING and finding.quote:
        return f"the main point: {finding.lost[0]} (the subject does come up)"
    if finding.status == Status.MISSING:
        return "the whole fact"
    return "; ".join(finding.lost)


def _tallies(name: str, scores: tuple[Score, ...], spread: bool) -> list[Block]:
    """The counts, with a column for what another agent carried if there is anything to show in it."""
    carried = any(s.carried for s in scores)
    head = (name, "Given in full", "Kept", "Weakened", "Changed", "Missing")
    rows = tuple(
        (
            s.name,
            *(str(n) for n in (s.total.total, s.total.kept, s.total.weakened, s.total.changed, s.total.missing)),
            *((str(s.carried),) * carried),
            *(_spread(s, len(s.runs)) if spread else ()),
        )
        for s in scores
    )
    table = Table((*head, *(("Made up for",) * carried), *(("Lowest run", "Highest run") * spread)), rows)
    meaning = "Made up for: not in full in this agent's text, but another text on the way had the fact in full."
    return [table, *([Note(meaning)] * carried)]


def _spread(scores: Score, runs: int) -> tuple[str, str]:
    if runs < 2 or not scores.lowest or not scores.highest:
        return ("only 1 run",) * 2 if runs == 1 else ("not judged",) * 2
    return _kept(scores.lowest), _kept(scores.highest)


def _share_of_runs(group: Scores) -> str:
    total = group.arrived.total
    return _kept(total) + (f" ({_percent(total)})" if group.runs > 1 and total.total else "")


def _percent(tally: Tally) -> str:
    """Never "100%" if something was lost, and never "0%" if something was kept."""
    rounded = round(100 * tally.kept / tally.total)
    if rounded == 100 and tally.lost:
        return "over 99%"
    return "under 1%" if rounded == 0 and tally.kept else f"{rounded}%"


def _rest(group: Scores) -> tuple[str, str, str]:
    total = group.arrived.total
    return str(total.weakened), str(total.changed), str(total.missing)


def _kept(tally: Tally) -> str:
    return f"{tally.kept} of {tally.total}"


def _who(scores: Scores) -> str:
    return f"{scores.team}, {scores.model}" + (" (scripted example)" if scores.scripted else "")


def _about(scores: Scores) -> str:
    text = f"Team: {scores.team}. Model: {scores.model}. {_runs(scores.runs)}."
    return text + (" This is a scripted example: no model wrote these replies." if scores.scripted else "")


def _the(agent: str) -> str:
    return agent if agent.lower().startswith("the ") else f"The {agent[:1].upper()}{agent[1:]}"


def _facts(number: int) -> str:
    return f"{number} fact" if number == 1 else f"{number} facts"


def _runs(number: int) -> str:
    return f"{number} run" if number == 1 else f"{number} runs"


def _turn_names(result: Result) -> list[str]:
    agents = agent_names(result.trace)
    often, seen, names = Counter(agents), Counter(), []
    for agent in agents:
        seen[agent] += 1
        names.append(f"{agent} (turn {seen[agent]})" if often[agent] > 1 else agent)
    return names


# How each format writes it


def _clean(text: str) -> str:
    """One line, without characters that could steer a terminal or turn the reading direction."""
    text = " ".join(str(text).split())
    return "".join(
        c
        for c in text
        if unicodedata.category(c) not in ("Cc", "Cs")
        and c not in "\u202a\u202b\u202c\u202d\u202e\u2066\u2067\u2068\u2069"
    )


def _short(quote: str) -> str:
    quote = _clean(quote)
    return quote if len(quote) <= LONGEST_QUOTE else f"{quote[:LONGEST_QUOTE].rstrip()} … (shortened)"


def _title(lost: Lost) -> str:
    did = {Status.WEAKENED: "weakened", Status.CHANGED: "changed", Status.MISSING: "left out"}[lost.after]
    return f"{lost.turn} {did} “{lost.fact}”"


def _width(text: str) -> int:
    """Columns that the text takes in a terminal."""
    wide = sum(2 if unicodedata.east_asian_width(c) in "WF" else 0 if unicodedata.combining(c) else 1 for c in text)
    return wide  # The sign for "weakened" is a narrow character plus one that makes it wide: together 2


def _text(report: Report) -> str:
    def wrap(text: str, first: str = "", rest: str = "") -> str:
        return textwrap.fill(_clean(text), 88, initial_indent=first, subsequent_indent=rest, break_on_hyphens=False)

    def table(block: Table) -> str:
        rows = [
            [f"{SYMBOLS[c]} {c.value[0].upper()}" if isinstance(c, Status) else _clean(c) for c in row]
            for row in (block.head, *block.rows)
        ]
        widths = [max(_width(cell) for cell in column) for column in zip(*rows, strict=True)]
        rows.insert(1, ["-" * width for width in widths])
        return "\n".join(
            "  ".join(cell + " " * (width - _width(cell)) for cell, width in zip(row, widths, strict=True)).rstrip()
            for row in rows
        )

    parts = [wrap(report.headline), wrap(report.about)]
    for block in report.blocks:
        match block:
            case Heading(text, level):
                parts.append(f"{wrap(text)}\n{'=-'[level - 2] * min(88, _width(_clean(text)))}")
            case Note(text):
                parts.append(wrap(text))
            case Legend():
                parts.append("\n".join(f"{SYMBOLS[s]} {s.value[0].upper()} = {s}: {MEANINGS[s]}" for s in MEANINGS))
            case Table():
                parts.append(table(block))
            case Lost():
                lines = [
                    wrap(f"{SYMBOLS[block.after]} {_title(block)}"),
                    wrap(block.planted, "   Planted:  ", " " * 13),
                    wrap(_short(block.wrote), "   Wrote:    ", " " * 13),
                    wrap(block.gone, "   Gone:     ", " " * 13),
                ]
                parts.append("\n".join([*lines, *([wrap(block.note, "   ", "   ")] if block.note else [])]))
    return "\n\n".join(parts) + "\n"


def _md(text: str) -> str:
    """Make every character count as itself: no HTML, no links, no table borders, no code, no mentions."""
    text = re.sub(r"([\\`*_\[\]|~#])", r"\\\1", _clean(text))
    text = re.sub(r":(?=//)", r"\:", re.sub(r"(?i)\b(www)\.", r"\1\.", text))
    text = html.escape(text, quote=False)
    return re.sub(r"@|\\#(?=\d)", r"\g<0>&#8203;", text)  # An invisible space, or GitHub notifies @name and links #12


def _markdown(report: Report) -> str:
    def cell(value: str | Status) -> str:
        return f"{SYMBOLS[value]} {value}" if isinstance(value, Status) else _md(value)

    def table(block: Table) -> str:
        rows = [[cell(value) for value in row] for row in block.rows]
        for row, detail in zip(rows, block.details, strict=False):
            row[0] = f"**{row[0]}**<br>{_md(detail)}"
        lines = [[_md(name) for name in block.head], ["---"] * len(block.head), *rows]
        return "\n".join(f"| {' | '.join(line)} |" for line in lines)

    parts = [f"# {_md(report.headline)}", _md(report.about)]
    for block in report.blocks:
        match block:
            case Heading(text, level):
                parts.append(f"{'#' * level} {_md(text)}")
            case Note(text):
                parts.append(_md(text))
            case Legend():
                parts.append("\n".join(f"- {SYMBOLS[s]} **{s}**: {MEANINGS[s]}" for s in MEANINGS))
            case Table():
                parts.append(table(block))
            case Lost():
                lines = [
                    f"### {SYMBOLS[block.after]} {_md(_title(block))}",
                    f"- **Planted:** {_md(block.planted)}",
                    f"- **{_md(block.agent)} wrote:** {_md(_short(block.wrote))}",
                    f"- **What is gone:** {_md(block.gone)}",
                ]
                note = [f"- **Note:** {_md(block.note)}"] if block.note else []
                parts.append("\n".join([lines[0], "", *lines[1:], *note]))
    return "\n\n".join(parts) + "\n"


STYLE = """
:root{color-scheme:light dark;--page:#fff;--ink:#17202b;--soft:#55606d;--line:#d5dbe1;--panel:#f1f4f7;
--band:#ffd21f;--band-ink:#17202b;--kept:#0a6b57;--weakened:#8f5200;--changed:#b4182d;--missing:#5b6672}
@media (prefers-color-scheme:dark){:root{--page:#151b23;--ink:#e9edf1;--soft:#a5b0bc;--line:#36414d;--panel:#1e2630;
--band:#1e2630;--band-ink:#ffd21f;--kept:#58c9ab;--weakened:#f0ae4e;--changed:#ff8590;--missing:#a5b0bc}}
*{box-sizing:border-box}
body{margin:0;background:var(--page);color:var(--ink);overflow-wrap:anywhere;
font:1rem/1.55 "Avenir Next",Avenir,"Segoe UI",Roboto,"Helvetica Neue",sans-serif}
header>div,main{max-width:66rem;margin:auto;padding:0 1.5rem}
header{background:var(--band);color:var(--band-ink)}
header>div{padding-top:3rem;padding-bottom:2rem}
h1{font-size:clamp(1.6rem,4vw,2.5rem);line-height:1.12;letter-spacing:-.02em;font-weight:800;max-width:30ch;
margin:0 0 1rem;text-wrap:balance}
header p{margin:0;max-width:70ch}
main{padding-top:1.5rem;padding-bottom:4rem}
main>p{max-width:70ch}
h2{font-size:1.35rem;line-height:1.25;margin:3rem 0 .75rem}
h3{font-size:1.05rem;margin:2rem 0 .5rem}
article h3{margin:0 0 .75rem}
.legend{display:grid;grid-template-columns:repeat(auto-fit,minmax(9.5rem,1fr));gap:1rem 1.5rem;padding:0;
margin:0 0 1.25rem;list-style:none;color:var(--soft);font-size:.9rem;line-height:1.4}
table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}
th,td{text-align:left;vertical-align:top;padding:.65rem .75rem .65rem 0;border-bottom:1px solid var(--line)}
thead th{font-size:.9rem;color:var(--soft);vertical-align:bottom}
tbody th small{display:block;font-size:.9rem;font-weight:400;line-height:1.4;color:var(--soft);max-width:46ch}
.mark{white-space:nowrap;font-weight:600;color:var(--c)}
.mark::after{content:"";display:block;margin-top:.3rem;border-top:4px var(--stroke) var(--c)}
.legend .mark{width:6.5rem;margin-bottom:.4rem}
.kept{--c:var(--kept);--stroke:solid}.weakened{--c:var(--weakened);--stroke:dashed}
.changed{--c:var(--changed);--stroke:double}.missing{--c:var(--missing);--stroke:dotted}
article{border-left:4px var(--stroke) var(--c);background:var(--panel);padding:1.1rem 1.25rem;margin:0 0 1rem}
dl{display:grid;grid-template-columns:1fr 1fr;gap:1rem 2rem;margin:0}
dt{font-size:.9rem;color:var(--soft)}
dd{margin:0}
.gone{grid-column:1/-1}.gone dd{font-weight:600}
@media (max-width:44rem){
header>div,main{padding-left:1rem;padding-right:1rem}header>div{padding-top:2rem;padding-bottom:1.5rem}
dl{grid-template-columns:1fr}
table,tbody{display:block}.marks{--cell:6.2rem}.numbers{--cell:4.6rem}.words{--cell:9rem}
thead{position:absolute;width:1px;height:1px;overflow:hidden;clip-path:inset(50%)}
tbody tr{display:grid;grid-template-columns:repeat(auto-fill,minmax(var(--cell),1fr));gap:.6rem .75rem;
padding:.9rem 0;border-bottom:1px solid var(--line)}
tbody th,tbody td{display:block;padding:0;border:0}
tbody th{grid-column:1/-1}
tbody td::before{content:attr(data-of);display:block;font-size:.8rem;line-height:1.3;color:var(--soft)}
}
@media print{article,tr{break-inside:avoid}}
""".strip()


def _html(report: Report) -> str:
    def esc(text: str) -> str:
        return html.escape(_clean(text))

    def mark(status: Status) -> str:
        return f'<span aria-hidden="true">{SYMBOLS[status]}</span> {status}'

    def cell(value: str | Status, of: str) -> str:
        # The roles are spelled out because the phone layout would otherwise take them away
        start = f'<td role="cell" data-of="{esc(of)}">'
        inner = f'<div class="mark {value}">{mark(value)}</div>' if isinstance(value, Status) else esc(value)
        return f"{start}{inner}</td>"

    def table(block: Table) -> str:
        head = "".join(f'<th role="columnheader" scope="col">{esc(name)}</th>' for name in block.head)
        rows = []
        for number, (name, *values) in enumerate(block.rows):
            detail = f"<small>{esc(block.details[number])}</small>" if block.details else ""
            cells = "".join(cell(value, of) for value, of in zip(values, block.head[1:], strict=True))
            rows.append(f'<tr role="row"><th role="rowheader" scope="row">{esc(name)}{detail}</th>{cells}</tr>')
        body = "\n".join(rows)
        marks = any(isinstance(value, Status) for row in block.rows for value in row)
        kind = "marks" if marks else "words" if block.details else "numbers"
        return (
            f'<table role="table" class="{kind}"><thead role="rowgroup"><tr role="row">{head}</tr></thead>\n'
            f'<tbody role="rowgroup">{body}</tbody></table>'
        )

    def lost(block: Lost) -> str:
        note = f'<div class="gone"><dt>Note</dt><dd>{esc(block.note)}</dd></div>' if block.note else ""
        return (
            f'<article class="{block.after}"><h3><span aria-hidden="true">{SYMBOLS[block.after]}</span> '
            f"{esc(_title(block))}</h3><dl>"
            f"<div><dt>Planted</dt><dd>{esc(block.planted)}</dd></div>"
            f"<div><dt>{esc(block.agent)} wrote</dt><dd>{esc(_short(block.wrote))}</dd></div>"
            f'<div class="gone"><dt>What is gone</dt><dd>{esc(block.gone)}</dd></div>{note}</dl></article>'
        )

    writers: dict[type, Callable[..., str]] = {
        Heading: lambda block: f"<h{block.level}>{esc(block.text)}</h{block.level}>",
        Note: lambda block: f"<p>{esc(block.text)}</p>",
        Legend: lambda _: (
            '<ul class="legend">'
            + "".join(f'<li><div class="mark {s}">{mark(s)}</div>{MEANINGS[s]}</li>' for s in MEANINGS)
            + "</ul>"
        ),
        Table: table,
        Lost: lost,
    }
    body = "\n".join(writers[type(block)](block) for block in report.blocks)
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'">
<title>{esc(report.headline)}</title>
<style>
{STYLE}
</style>
</head>
<body>
<header><div><h1>{esc(report.headline)}</h1><p>{esc(report.about)}</p></div></header>
<main>
{body}
</main>
</body>
</html>
"""


def _json(results: Sequence[Result], facts: tuple[Fact, ...], scores: list[Scores]) -> str:
    runs = []
    for result in results:
        team, model, scripted = label(result.trace.info)
        planted = [fact for fact in facts if fact.id in result.trace.facts]
        runs.append(
            {
                "team": team,
                "model": model,
                "scripted": scripted,
                "turns": [
                    {"agent": agent, "facts": {f.id: result.findings[i, f.id].status for f in planted}}
                    for i, agent in enumerate(agent_names(result.trace))
                ],
                "losses": [asdict(lost) for lost in _losses(result, planted)],
            }
        )
    data = {
        "scores": [{"headline": _headline(group), **asdict(group)} for group in scores],
        "runs": runs,
        "how_it_works": HOW_IT_WORKS,
    }
    return json.dumps(data, ensure_ascii=False, indent=2).encode("utf-8", "replace").decode("utf-8") + "\n"
