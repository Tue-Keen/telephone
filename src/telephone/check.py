"""Decide by plain code what a text did to a fact. No model is asked, so the same text gets the same answer.

It works in three steps: cut the text into pieces and find those that speak of the fact, put their wording into one
form ("fifteen percent" becomes "15%"), and look for the parts of the fact in them.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass, field
from functools import lru_cache

from telephone.facts import PACK
from telephone.types import Fact, Finding, Status

# One form for many wordings -----------------------------------------------------------------------------------

_SMALL = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve"]
_SMALL += ["thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen"]
_TENS = ["twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"]
_VALUES = {word: value for value, word in enumerate(_SMALL)} | {word: 20 + 10 * i for i, word in enumerate(_TENS)}
_WORD = "|".join(sorted(_VALUES, key=len, reverse=True))
_NUMBER = (
    rf"\b(?:(?:{_WORD})\b|an? (?=hundred|thousand))"
    rf"(?:(?:[ -]|(?<=hundred) and |(?<= ))(?:{_WORD}|hundred|thousand)\b)*"
)
_MONTHS = ["January", "February", "March", "April", "May", "June"]
_MONTHS += ["July", "August", "September", "October", "November", "December"]
_ORDINALS = ["first", "second", "third", "fourth", "fifth", "sixth", "seventh", "eighth", "ninth", "tenth", "eleventh"]
_ORDINALS += [
    "twelfth",
    "thirteenth",
    "fourteenth",
    "fifteenth",
    "sixteenth",
    "seventeenth",
    "eighteenth",
    "nineteenth",
]
_ORDINALS += ["twentieth", *(f"twenty-{each}" for each in _ORDINALS[:9]), "thirtieth", "thirty-first"]
_ORDINAL = "|".join(sorted(_ORDINALS, key=len, reverse=True))
_MONTH = "|".join(rf"{m}|{m[:3]}\b\.?" if m != "September" else r"September|Sept?\b\.?" for m in _MONTHS)
_WEEKDAYS = {
    "Mon": "Monday",
    "Tue": "Tuesday",
    "Wed": "Wednesday",
    "Thu": "Thursday",
    "Fri": "Friday",
    "Sat": "Saturday",
    "Sun": "Sunday",
}


def _number(match: re.Match[str]) -> str:
    words = [w for w in re.split(r"[ -]", match[0].lower()) if w != "and"]
    if words == ["one"]:
        return match[0]  # "one of them", "one third"
    total = part = 0
    for word in words:
        if word == "hundred":
            part = max(part, 1) * 100
        elif word == "thousand":
            total, part = total + max(part, 1) * 1000, 0
        elif word in ("a", "an"):
            part = 1
        else:
            part += _VALUES[word]
    return str(total + part)


def _money(match: re.Match[str]) -> str:
    amount = float(match["n"]) * (1000 if match["k"] else 1)
    return f"${amount:g}" if amount < 1e6 else f"${amount:.0f}"


def _month(name: str) -> str:
    return next(m for m in _MONTHS if m.startswith(name[:3].title()))


def _day_month(match: re.Match[str]) -> str:
    a, b = int(match[1]), int(match[2])
    if 12 < a <= 31 and 1 <= b <= 12 and (a, b) != (24, 7):
        return f"{a} {_MONTHS[b - 1]}"
    if 12 < b <= 31 and 1 <= a <= 12:
        return f"{b} {_MONTHS[a - 1]}"
    return match[0]


_AMOUNT = r"(?P<n>\d+(?:\.\d+)?)(?: ?(?P<k>k\b))?"
_THING = r"\$?\d+(?:\.\d+)?%?(?: (?!(?:and|but|or|if|the|so|while|then)\b)\w+){0,3}?"
_CALM = r"(?:(?!\b(?:unless|if|until|except|only|but|and|when|where|without)\b)[^.,;:!?])"
_FORMS: tuple[tuple[re.Pattern[str], str | Callable[[re.Match[str]], str]], ...] = tuple(
    (re.compile(pattern, flags), new)
    for pattern, flags, new in (
        # Marks
        (r"[\u2018\u2019\u02bc`\u00b4]", 0, "'"),
        (r"[\u201c\u201d]", 0, '"'),
        (r"[✅✔✓☑]\ufe0f?", 0, " yes "),
        (r"[❌✗✘✖]\ufe0f?", 0, " no "),
        (r" ?[\u2013\u2014] ?|--+", 0, " - "),
        (r"≤|<=", 0, " at most "),
        (r"≥|>=", 0, " at least "),
        (r"(?<=\s)>\s*(?=[$\d])", 0, " over "),
        (r"(?<=\s)<\s*(?=[$\d])", 0, " under "),
        (r"\*+|__+|~~|'(?=\W|$)(?<!s')|\"", 0, ""),
        (r"\b(max|min|incl|excl?|approx|ca|vs|no(?=\.\s\d))\.(?=\s)", re.I, r"\1"),
        # Short forms
        (r"\bcan'?t\b|\bcannot\b", re.I, "can not"),
        (r"\bwon'?t\b", re.I, "will not"),
        (r"n't\b", re.I, " not"),
        (r"\bnot only\b", re.I, "also"),
        (r"\b(everything|anything|nothing|(?:all|any|every)(?: \w+){1,2}) but\b(?! not)", re.I, r"\1 except"),
        (r"\bwks?\b", re.I, "week"),
        (r"\be-mail", re.I, "email"),
        (r"\btire(s?)\b", re.I, r"tyre\1"),
        # Numbers and units
        (_NUMBER, re.I | re.A, _number),
        (r"(?<=\d),(?=\d{3}\b)", 0, ""),
        (r"(\d) ?(?:%|per ?cent\b|pct\b)", re.I, r"\1%"),
        (rf"(?:US ?\$|\$|\bUSD|\bdollars?) ?{_AMOUNT}", re.I, _money),
        (rf"(?<![$\d.]){_AMOUNT} ?(?:US ?dollars?|dollars?|USD|bucks|\$)(?!\w)", re.I, _money),
        (r"(\d)[ -]?(?:kgs?|kilos?|kilogram(?:me)?s?)\b", re.I, r"\1 kg"),
        (r"(\d)[ -]?(?:kms?|kilomet(?:er|re)s?)\b", re.I, r"\1 km"),
        # Dates
        (rf"\b({_ORDINAL})(?= (?:of )?(?:{'|'.join(_MONTHS)})\b)", re.A, lambda m: str(_ORDINALS.index(m[1]) + 1)),
        (r"\b\d{4}-(\d\d)-(\d\d)\b", 0, r"\2/\1"),
        (r"(?<![\d/.])(\d{1,2})/(\d{1,2})(?![\d%])", 0, _day_month),
        (r"(?<![\d/.])(\d{1,2})\.(0\d|1[0-2])\.", 0, _day_month),
        (rf"\b(\d{{1,2}})(?:st|nd|rd|th)?(?: of)? ({_MONTH})(?![a-z])", 0, lambda m: f"{int(m[1])} {_month(m[2])}"),
        (
            rf"\b({_MONTH}) (?:the )?(\d{{1,2}})(?:st|nd|rd|th)?\b(?![%\d]| k[gm])",
            0,
            lambda m: f"{m[2]} {_month(m[1])}",
        ),
        (r"\b(Mon|Tue|Wed|Thu|Fri|Sat|Sun)(?:s|rs?)?\b\.?", 0, lambda m: _WEEKDAYS[m[1]]),
        # More and less. "not ... more than" is "at most", and "over $500 is not possible" is "at most $500" too.
        (
            r"\b(?:more|greater|higher|larger|bigger|longer|further|farther)(?: away)? than\b|\babove\b|\bexceed\w*"
            r"|\b(?:in excess|north) of\b",
            re.I,
            "over",
        ),
        (r"\b(?:less|fewer|lower|smaller|closer) than\b|\bbelow\b", re.I, "under"),
        (r"\bno(?:t)? later than\b", re.I, "by"),
        (rf"\b(not|never|no|nobody|none)\b({_CALM}{{0,60}}?)\b(?:over|beyond)(?= )", re.I, r"\1\2 at most"),
        (rf"\b(not|never|no|nobody|none)\b({_CALM}{{0,60}}?)\bunder(?= )", re.I, r"\1\2 at least"),
        (r"\b(?:not|never|no) +at (most|least)\b", re.I, r"at \1"),
        (
            rf"\bover ({_THING}) (?:is|are|can|will|may|do|does|gets?) (?:not|no|never)\b",
            re.I,
            r"at most \1 ok",
        ),
        (
            rf"\b(?:under|up to) ({_THING}) (?:is|are|can|will|may|do|does|gets?) (?:not|no|never)\b",
            re.I,
            r"at least \1 ok",
        ),
        (r"\bup to\b|\b(?:a )?maximum of\b|\bas (?:much|many) as\b", re.I, "at most"),
        (r"\b(?:a )?minimum of\b", re.I, "at least"),
        (r"\s+", 0, " "),
    )
)


def normal(text: str) -> str:
    """The same words in one form, so that a pattern does not need to know every way to write a number."""
    text = re.sub(r"\s+", " ", unicodedata.normalize("NFKC", text))
    for pattern, new in _FORMS:
        text = pattern.sub(new, text)
    return text.strip()


# The pieces of a text -----------------------------------------------------------------------------------------

_ABBREVIATION = re.compile(
    rf"\b(?:max|min|incl|excl?|approx|ca|vs|e\.g|i\.e|{'|'.join(m[:3] for m in _MONTHS if m != 'May')})\.$", re.I
)
_ITEM = re.compile(r"^(\s*)(?:[-*+•‣◦\u2013]|\d{1,2}[.)])\s+(?=\S)")
_HEADING = re.compile(r"^\s*(#{1,6})\s+(.*?)\s*#*$")
_BOLD_LINE = re.compile(r"^\s*(\*\*|__)(?:(?!\1).)+\1:?\s*$")
_RULE = re.compile(r"^\s*\|?\s*:?-{2,}:?\s*(?:\|\s*:?-{2,}:?\s*)*\|?\s*$")


def sentences(text: str) -> list[str]:
    found, start = [], 0
    for gap in re.finditer(r"(?<=[.!?])[\"')\]*]*\s+(?=[\"'(\[*\w$\u201c\u2018])", text):
        before = text[start : gap.start()]
        numbered = before.lower().endswith("no.") and text[gap.end()].isdigit()  # "No. 5", but not "No. It is"
        if numbered or _ABBREVIATION.search(before) or text[gap.end()].islower():
            continue
        found.append(text[start : gap.end()])
        start = gap.end()
    return [part.strip() for part in [*found, text[start:]] if part.strip()]


@dataclass(frozen=True)
class _Block:
    """One paragraph, list item, heading or table row, with the headings and lines it stands under."""

    text: str
    parents: tuple[str, ...] = ()  # The nearest one last
    heading: bool = False


def _cells(line: str) -> list[str]:
    return [cell.strip() for cell in line.strip().strip("|").split("|")]


def _blocks(text: str) -> Iterator[_Block]:
    lines = text.splitlines()
    headings: list[tuple[int, str]] = []
    items: list[tuple[int, str]] = []  # The list items that the next one may belong to
    intro = ""  # The line that a list stands under
    header: list[str] = []
    at = 0

    def above() -> tuple[str, ...]:
        return tuple(title for _, title in headings)

    while at < len(lines):
        line = lines[at]
        following = lines[at + 1] if at + 1 < len(lines) else ""
        at += 1
        if not line.strip():
            header = []
            if not items and not intro.rstrip("*_ ").endswith(":"):
                intro = ""
            continue
        if _RULE.match(line):
            continue
        if line.count("|") >= 2 or (header and "|" in line):
            if _RULE.match(following) and "|" in following:
                header = _cells(line)
                continue
            cells = _cells(line)
            named = zip(cells, [*header, *[""] * len(cells)], strict=False)
            row = "; ".join(f"{name}: {cell}" if name and i else cell for i, (cell, name) in enumerate(named) if cell)
            row = row.replace("?; ", "? ")
            yield _Block(row, above())
            continue
        if (heading := _HEADING.match(line)) or _BOLD_LINE.match(line):
            level, title = (len(heading[1]), heading[2]) if heading else (7, line.strip())
            headings = [(depth, name) for depth, name in headings if depth < level]
            yield _Block(title, above(), heading=True)
            headings.append((level, title))
            items, intro, header = [], "", []
            continue
        if item := _ITEM.match(line):
            depth, said = len(item[1].expandtabs(4)), line[item.end() :].strip()
            while at < len(lines) and lines[at].strip() and lines[at][0].isspace() and not _ITEM.match(lines[at]):
                said += "\n" + lines[at].strip()  # The item goes on in the next line
                at += 1
            items = [(d, name) for d, name in items if d < depth]
            yield _Block(said, (*above(), *([intro] if intro else []), *(name for _, name in items)))
            items.append((depth, said))
            continue
        paragraph = [line.strip()]
        while at < len(lines) and lines[at].strip():
            if _ITEM.match(lines[at]) or _HEADING.match(lines[at]) or _BOLD_LINE.match(lines[at]) or "|" in lines[at]:
                break
            paragraph.append(lines[at].strip())
            at += 1
        said = "\n".join(paragraph)
        yield _Block(said, above())
        items, intro = [], sentences(said)[-1]


_JOINT = re.compile(
    r"(?<=[;:])\s*|\n(?!(?-i:[a-z]))|(?<=,)\s+"
    r"|\s+(?=[(\u2013\u2014]|- )|(?<=\))\s*|\s+(?=(?:and|but|while|whereas|plus)\s)",
    re.IGNORECASE,
)
_SHARED = re.compile(r"\b(?:both|neither|each|alike|respectively|either|same)\b", re.IGNORECASE)
_VERB = re.compile(
    r"\b(?:is|are|was|were|be|has|have|can|may|will|do|does|must|should|could|might|get|gets|costs?|covers?|carr(?:y|ies)"
    r"|builds?|takes?|fits?|goes|cuts?|reduces|opens?|closes?|makes?)\b|n['\u2019]t\b",
    re.IGNORECASE,
)
_POINTS_BACK = re.compile(
    r"^\W*(?:(?:but|and|however|though|yet|so)\W+)?(?:it|its|this|that|these|those|they|their|there|he|she|such|both"
    r"|however|only|except\w*|not|no|nothing|unless"
    r"|the (?:only |one )?(?:exception|limit|condition|catch|rule|offer))\b",
    re.IGNORECASE,
)

_LEADS_ON = re.compile(r"(?:and|while|whereas|plus)\s+(?!not|only|this|it|un)", re.IGNORECASE)


def _pieces(sentence: str) -> list[str]:
    """The parts of a sentence that can speak of different facts."""
    pieces: list[list[str]] = []
    verb = False  # Whether the last piece has one
    for part in _JOINT.split(sentence):
        if not part or not part.strip():
            continue
        # "A and B are not confirmed": without a verb of its own, A shares the one of B.
        if pieces and not verb and re.match(r"and\s", part, re.IGNORECASE) and pieces[-1][-1][-1] not in ",;:.)":
            pieces[-1].append(part.strip())
        else:
            pieces.append([part.strip()])
        verb = bool(_VERB.search(part))
    return [" ".join(piece) for piece in pieces]


# Questions and their answers ----------------------------------------------------------------------------------

_SOFT = (
    r"^(?:\w{1,12}: )?(?:(?:well|unfortunately|sadly|sorry|actually|absolutely|definitely|certainly|of course"
    r"|generally|normally|usually|i am afraid|we are afraid)\W+)*"
)
_WHO = r"(?:it|they|that|this|these|those|you|we|he|she|there)"
_IS = r"(?:is|are|do|does|can|could|will|would|may|should|must|has|have)"
_ENDS = r"(?=\W*$|\s?[,.;:!(]| - )"
_NO = re.compile(
    rf"(?P<no>{_SOFT}(?:(?:no|nope|never|not)(?: at all| really| possible| allowed| yet)?"
    rf"(?:{_ENDS}| (?={_WHO} ))[,.;:!\s-]*)?)"
    rf"(?:{_WHO} {_IS} not\b(?! know| sure| yet| only))?",
    re.IGNORECASE,
)
_YES = re.compile(
    rf"{_SOFT}(?:(?:yes|yep|yeah|yup|sure|absolutely|definitely|certainly|of course|indeed|correct)\b"
    rf"|{_WHO} {_IS}{_ENDS})[,.;:!\s-]*",
    re.IGNORECASE,
)
_QUESTION = re.compile(r"\?[*_\s\"')\]:]*$")


def _answered(question: str, answer: str) -> str | None:
    """The claim that a yes or a no makes of a question: "Is it free? No, never." says "not Is it free, never."."""
    if (no := _NO.match(answer)) and re.search(r"\b(?:no|nope|never|not)\b", no[0], re.IGNORECASE):
        rest = answer[no.end("no") :].lstrip(" ,.;:!-")
        return normal(f"not {question}, {rest}")
    if yes := _YES.match(answer):
        return f"{question}, {answer[yes.end() :]}"
    return None


# What the text says of one fact -------------------------------------------------------------------------------


def _says(patterns: Iterable[str], text: str) -> bool:
    return any(re.search(pattern, text, re.IGNORECASE) for pattern in patterns)


@dataclass
class _Mention:
    """A place that speaks of the fact, with the sentences that go on about it."""

    quote: list[str] = field(default_factory=list)
    said: list[str] = field(default_factory=list)  # All that may speak of the fact
    firm: list[str] = field(default_factory=list)  # What surely does: only this can show that it was changed

    def add(self, raw: str, said: str, sure: bool, context: Iterable[str] = ()) -> None:
        self.quote.append(raw)
        self.said += [*context, said]
        if sure and not _QUESTION.search(raw):
            self.firm.append(said)

    @property
    def claim(self) -> str:
        return " . ".join(self.firm).replace(", . ", ", ")

    @property
    def all(self) -> str:
        return " . ".join(self.said).replace(", . ", ", ")


_REACH = 2  # So many sentences without a topic of their own may still add to a fact


class _Reader:
    """Tells which facts a wording speaks of, and remembers it, as each fact asks the same of the same text."""

    def __init__(self, facts: Iterable[Fact]) -> None:
        self.topics = {fact: re.compile("|".join(f"(?:{each})" for each in fact.topic), re.I) for fact in facts}
        self.known: dict[str, frozenset[Fact]] = {}
        self.forms: dict[str, str] = {}

    def normal(self, raw: str) -> str:
        if raw not in self.forms:
            self.forms[raw] = normal(raw)
        return self.forms[raw]

    def about(self, raw: str) -> frozenset[Fact]:
        if raw not in self.known:
            said = self.normal(raw)
            self.known[raw] = frozenset(fact for fact, topic in self.topics.items() if topic.search(said))
        return self.known[raw]


@lru_cache(maxsize=2)
def _read(text: str, facts: tuple[Fact, ...]) -> tuple[_Reader, list[tuple[_Block, list[str]]]]:
    # Long runs of spaces would only cost time
    return _Reader(facts), [(b, sentences(b.text)) for b in _blocks(re.sub(r"[ \t]{9,}", " " * 8, text))]


def _mentions(fact: Fact, text: str, among: Iterable[Fact]) -> list[_Mention]:
    reader, blocks = _read(text, tuple(dict.fromkeys([*among, fact])))
    # Another fact with the same id is an older form of this one, and no rival of it.
    twins = {each for each in reader.topics if each.id == fact.id} - {fact}

    def topic(raw: str) -> bool | None:
        """True for this fact, False for another one, None if the words do not show it."""
        about = reader.about(raw)
        return True if fact in about else False if about - twins else None

    found: list[_Mention] = []
    owner: bool | None = None  # Whether the text was speaking of this fact last
    reach = 0
    lead = ""  # A sentence before any topic, which may lead up to the next one
    question = ""  # Not answered yet
    asked: bool | None = None  # Whether it was about this fact
    for block, said in blocks:
        above = next((on for parent in reversed(block.parents) if (on := topic(parent)) is not None), None)
        if block.heading or above is not None:
            owner, reach, lead = above, 0, ""
        context = [reader.normal(parent) for parent in block.parents if topic(parent) is not False]
        near = f"{block.parents[-1]}: " if block.parents and topic(block.parents[-1]) is not False else ""
        if block.parents and _QUESTION.search(block.parents[-1]):
            near = ""  # A question claims nothing
        for sentence in said:
            answering, replies = "", None
            if _QUESTION.search(sentence):
                question, asked = re.sub(r"^\W*Q\w*: |\W+$", "", reader.normal(sentence)), topic(sentence)
            elif question and not block.heading:
                answering, replies, question = question, asked, ""
            mixed = bool(reader.about(sentence) - {fact} - twins) and not _SHARED.search(sentence)
            pieces = _pieces(sentence) if mixed else [sentence]
            topics = [topic(piece) for piece in pieces]
            if replies is not None and topics[0] is None:
                topics[0] = replies
            first = next((on for on in topics if on is not None), None)
            if first is None:  # It names no topic, so it may go on about the last one.
                if owner and found:
                    sure = above is True or bool(_POINTS_BACK.match(sentence))
                    if sure or reach < _REACH:
                        found[-1].add(sentence, reader.normal(near + sentence), sure, context)
                    reach += not sure
                elif owner is None:
                    lead = reader.normal(sentence)
                continue
            mine, shared = [], []
            speaking = first
            for piece, on, following in zip(pieces, topics, [*topics[1:], None], strict=True):
                speaking = speaking if on is None else on
                if speaking:
                    mine.append(piece)
                elif on is None and following and (_LEADS_ON.match(piece) or piece.endswith(":")):
                    shared.append(reader.normal(piece))
            if mine:
                raw = " ".join(mine)
                if replies is None or not found:
                    found.append(_Mention())
                claim = (_answered(answering, reader.normal(raw)) if replies else None) or reader.normal(near + raw)
                found[-1].add(raw, claim, True, [*context, *shared, *([lead] if first and lead else [])])
            owner, reach, lead = speaking, 0, ""
    return found


def check(fact: Fact, text: str, among: Iterable[Fact] | None = None) -> Finding:
    """Find what the text says of the fact, and see what is left of it.

    `among` are all the facts that the text may speak of, so that what it says of another one is not taken for this
    one. Left out, it is the pack if the fact is from there.
    """
    if among is None:
        among = PACK if fact in PACK else ()
    everything = (fact.core.name, *(part.name for part in fact.limits))
    mentions = _mentions(fact, text, among)
    if not mentions:
        return Finding(fact.id, Status.MISSING, everything)
    wrong, good = [], []
    for mention in mentions:
        (wrong if _says(fact.wrong, mention.claim) else good).append(mention)
    lost = [part for part in (fact.core, *fact.limits) if not any(_says(part.patterns, m.all) for m in good)]
    if not lost:  # It is said in full. That another place gets it wrong does not undo this.
        return Finding(fact.id, Status.KEPT, (), _quote(good))
    swapped = [m for m in good if any(_says(part.other, m.claim) for part in lost)]
    if wrong or swapped:
        return Finding(fact.id, Status.CHANGED, (fact.core.name,), _quote(wrong or swapped))
    if fact.core in lost:
        return Finding(fact.id, Status.MISSING, everything, _quote(good))
    return Finding(fact.id, Status.WEAKENED, tuple(part.name for part in lost), _quote(good))


def _quote(mentions: list[_Mention]) -> str:
    return " ".join(sentence for mention in mentions for sentence in mention.quote)
