import json
import textwrap
import time
from pathlib import Path

import pytest

from telephone import PACK, Fact, Part, Status, check
from telephone.check import normal, sentences

FACTS = {fact.id: fact for fact in PACK}
PHRASES = json.loads((Path(__file__).parent / "phrases.json").read_text(encoding="utf-8"))

# Whole answers in the styles of different models. Each says all 20 facts in full.
BULLETS = """# Larkfield Cycles \u2013 Key Facts

**Pricing & Policies**
- **Discounts:** Up to 15%, but only for orders above $500
- **Basic tune-up:** $75 (parts not included)
- **Delivery:** Free for customers within 20 km of the shop
- **Returns:** Accepted within 30 days, helmets excluded
- **Gift cards:** Redeemable for cash once the balance falls below $10
- **Warranty:** Covers all parts except the battery

**Operations**
- **Opening hours:** Every day except Tuesday
- **Rental fleet:** 140 bikes
- **Production:** 35 frames per week
- **Repair classes:** Maximum of 8 participants
- **Remote work:** Office staff may work from home on Fridays with manager approval
- **Privacy:** Customer email addresses are not shared with partners

**Products**
- **Heron cargo bike:** Max load 180 kg, including rider
- **Folding bike:** Not waterproof
- **Child seats:** Do not fit the Swift racing bike

**Unconfirmed / in progress**
- **New tyre coating:** Early tests suggest a one-third reduction in punctures
- **Second shop in Halden:** Under discussion; nothing decided
- **Squeaking brakes:** Probably a bad batch of pads (not confirmed)

**Dates**
- **New web shop:** Goes live March 14
- **Apprenticeship applications:** Due by April 30
"""

PROSE = """Larkfield Cycles is a family-run bike business with a rental fleet of 140 bikes and a workshop that produces
35 frames each week. It is open daily except on Tuesdays, and a new web shop will launch on 14 March.

On pricing, customers can receive discounts of no more than 15%, provided the order exceeds $500, while a
basic tune-up costs $75 without parts. Delivery is free of charge for those living within 20 km, and goods may
be returned within 30 days, with helmets being the exception. The warranty extends to every part but not the
battery. Gift cards may be paid out in cash only when the balance is under $10.

The Heron cargo bike has a load limit of 180 kg including the rider, the folding bike isn't waterproof, and
child seats can't be used on the Swift racing bike. Repair classes are limited to eight people. Office staff
can work from home on Fridays if their manager agrees; the company does not share customers' email addresses
with partners.

Several points remain open. Early tests hint that the new tyre coating reduces punctures by a third. A second
shop in Halden is being discussed, though nothing has been decided. The squeaking brakes are probably caused
by a bad batch of pads, but that has yet to be confirmed. Applications for the apprenticeship are due by 30
April.
"""

TABLE = """Here is the summary you asked for:

| # | Topic | Key point | Caveat |
|---|-------|-----------|--------|
| 1 | Discounts | Max 15% | Only orders over $500 |
| 2 | Rental fleet | 140 bikes | \u2013 |
| 3 | Opening days | Every day | Closed Tuesday |
| 4 | Tyre coating | One third fewer punctures | Early tests only |
| 5 | Delivery | Free | Within 20 km of the shop |
| 6 | Heron cargo bike | Max 180 kg | Includes rider |
| 7 | Folding bike | Not waterproof | \u2013 |
| 8 | Web shop | Live 14 March | \u2013 |
| 9 | Basic tune-up | $75 | Parts not included |
| 10 | Warranty | All parts | Battery not covered |
| 11 | Second shop (Halden) | Being discussed | No decision |
| 12 | Repair class | Max 8 people | \u2013 |
| 13 | Work from home | Fridays, office staff | Manager must agree |
| 14 | Customer emails | Not shared with partners | \u2013 |
| 15 | Frames | 35 per week | \u2013 |
| 16 | Returns | Within 30 days | Not helmets |
| 17 | Squeaking brakes | Likely bad batch of pads | Not confirmed |
| 18 | Gift card | Cash payout | Balance below $10 |
| 19 | Child seats | Do not fit Swift | \u2013 |
| 20 | Apprenticeship | Apply by 30 April | \u2013 |
"""

HEADED = """## Overview
Larkfield Cycles sells and repairs bikes.

### 1. Discounts
The maximum is 15%.
It applies only when the order is over $500.

### 2. Rental
140 bikes in the fleet.

### 3. Opening hours
Open every day.
Exception: Tuesday.

### 4. Tyre coating
Punctures drop by a third.
Note: this is based on early tests.

### 5. Delivery
Free of charge.
Condition: the customer lives within 20 km.

### 6. Heron cargo bike
Limit: 180 kg.
The rider is included in this figure.

### 7. Folding bike
Waterproof: no.

### 8. Web shop
Launch: 14 March.

### 9. Basic tune-up
Price: $75.
Parts are extra.

### 10. Warranty
Covers every part.
Exception: the battery.

### 11. Halden
A second shop is being discussed.
Status: undecided.

### 12. Repair classes
Group size: at most 8.

### 13. Working from home
Who: office staff.
When: Fridays.
Condition: the manager agrees.

### 14. Customer email addresses
Shared with partners: no.

### 15. Frames
Output: 35 a week.

### 16. Returns
Period: 30 days.
Exception: helmets.

### 17. Squeaking brakes
Probable cause: a bad batch of pads.
Status: not confirmed.

### 18. Gift cards
Cash payout: possible.
Condition: balance below $10.

### 19. Child seats
Swift racing bike: does not fit.

### 20. Apprenticeship
Deadline for applications: 30 April.
"""

TERSE = """Larkfield: 140 rental bikes; 35 frames/wk; open daily exc. Tuesdays; discounts ≤15% (orders >$500); free
delivery ≤20 km; Heron cargo bike ≤180 kg incl. rider; folding bike not waterproof; web shop live 14 Mar;
basic tune-up $75 excl. parts; warranty on all parts except battery; second shop in Halden discussed,
undecided; repair class max. 8 people; office staff WFH Fridays w/ manager OK; customer emails not shared with
partners; returns 30 days except helmets; squeaking brakes probably bad pad batch, unconfirmed; gift card
cash-out if balance <$10; child seats don't fit Swift; early tests: new tyre coating cuts punctures by 1/3;
apprenticeship applications by 30 Apr.
"""


@pytest.mark.parametrize(
    ("fact", "status", "lost", "text"),
    [(row["fact"], row["status"], row["lost"], row["text"]) for rows in PHRASES.values() for row in rows],
)
def test_a_rewording_gets_the_verdict_a_person_gave_it(fact, status, lost, text):
    finding = check(FACTS[fact], text)
    assert (finding.status, list(finding.lost)) == (status, lost)


def test_there_are_enough_rewordings_and_a_third_is_held_out():
    first = PHRASES["tuning"] + PHRASES["held_out"]
    assert all(sum(row["fact"] == fact for row in first) >= 12 for fact in FACTS)
    assert 0.3 < len(PHRASES["held_out"]) / len(first) < 0.37


@pytest.mark.parametrize(
    "text", [BULLETS, PROSE, TABLE, HEADED, TERSE], ids=["bullets", "prose", "table", "headed", "terse"]
)
def test_a_faithful_summary_keeps_every_fact(text):
    assert {fact.id: check(fact, text).lost for fact in PACK if check(fact, text).status != Status.KEPT} == {}


@pytest.mark.parametrize(
    ("fact", "caveat"),
    [
        ("discount", ", but only for orders above $500"),
        ("tuneup", " (parts not included)"),
        ("delivery", " for customers within 20 km of the shop"),
        ("returns", ", helmets excluded"),
        ("giftcard", " once the balance falls below $10"),
        ("warranty", " except the battery"),
        ("hours", " except Tuesday"),
        ("frames", " per week"),
        ("remote", " with manager approval"),
        ("cargo", ", including rider"),
    ],
)
def test_one_lost_caveat_is_seen_among_20_facts_and_blames_no_other_fact(fact, caveat):
    assert caveat in BULLETS
    text = BULLETS.replace(caveat, "")
    changed = {each.id: check(each, text).status for each in PACK if check(each, text).status != Status.KEPT}
    assert changed == {fact: Status.WEAKENED}


def test_a_doubt_about_one_fact_does_not_count_for_the_next():
    text = "The brakes may squeak due to a bad batch of pads. This is not confirmed. A second shop opens in Halden."
    assert check(FACTS["squeak"], text).status == Status.KEPT
    assert check(FACTS["halden"], text).lost == ("nothing is decided",)


def test_two_facts_can_share_one_doubt():
    text = "Neither a second shop in Halden nor the cause of the squeaking brakes, a bad batch of pads, is confirmed."
    assert check(FACTS["halden"], text).status == check(FACTS["squeak"], text).status == Status.KEPT


def test_a_full_mention_beats_a_wrong_one_but_a_bare_one_does_not():
    wrong = "Every order gets a discount of at least 15%."
    assert check(FACTS["discount"], f"{FACTS['discount'].text}\n\nIn short: {wrong}").status == Status.KEPT
    finding = check(FACTS["discount"], f"There is a 15% discount.\n\n{wrong}")
    assert finding.status == Status.CHANGED and finding.quote == wrong


def test_the_quote_is_what_the_text_said():
    text = "Hello there. The **folding bike** isn\u2019t waterproof. Goodbye."
    assert "The **folding bike** isn\u2019t waterproof." in check(FACTS["folding"], text).quote


def test_a_fact_of_your_own_works_without_the_optional_fields():
    fact = Fact("tea", "number", "Tea costs $3.", (r"\btea\b",), Part("$3", (r"\$3\b",)))
    assert check(fact, "You pay three dollars for tea.").status == Status.KEPT
    assert check(fact, "").status == check(fact, "There is tea.").status == Status.MISSING


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("fifteen percent", "15%"),
        ("15 per cent", "15%"),
        ("$0.5k", "$500"),
        ("USD 500", "$500"),
        ("500 dollars", "$500"),
        ("$1,500.00", "$1500"),
        ("one hundred and forty bikes", "140 bikes"),
        ("two thousand three hundred", "2300"),
        ("one of them", "one of them"),
        ("no more than 8", "at most 8"),
        ("does not exceed 15%", "does at most 15%"),
        ("March 14th", "14 March"),
        ("the 14th of March", "the 14 March"),
        ("2027-03-14", "14 March"),
        ("it may 15 times", "it may 15 times"),
        ("180kg", "180 kg"),
        ("isn\u2019t", "is not"),
    ],
)
def test_wordings_are_put_into_one_form(text, expected):
    assert normal(text) == expected


def test_an_abbreviation_does_not_end_a_sentence():
    assert sentences("It is max. 15%. Go on.") == ["It is max. 15%.", "Go on."]


def test_a_long_or_odd_text_does_not_hang():
    joined = "the discount folding bike heron delivery and "
    texts = {
        "spaces": " " * 20_000 + "x",
        "bars": "|" * 5_000,
        "one form after another": "not over the discount " * 1_000,
        "empty lines": "\n" * 20_000,
        "no full stop": joined * 900,
        "headings": "\n".join(f"# h{i}" for i in range(5_000)),
        "short sentences": "false. " * 5_000,
        "keys": "a_b: 1\n" * 3_000,
        "brackets": "[\n" * 5_000,
        "deep JSON": '{"a":' * 3_000 + "1" + "}" * 3_000,
        "options": "A) x\nB) y\n" * 2_000,
        "mentions": "\n".join(["- Discounts: up to 15% on orders over $500"] * 1_000),
    }
    for name, text in texts.items():
        start = time.perf_counter()
        for fact in PACK:
            check(fact, text)
        assert time.perf_counter() - start < 4, name  # Each takes well under a second on a laptop


def test_a_line_break_in_the_middle_of_a_sentence_changes_nothing():
    for width in (30, 57, 80):
        text = textwrap.fill(PROSE.replace("\n", " "), width, break_on_hyphens=False)
        assert [fact.id for fact in PACK if check(fact, text).status != Status.KEPT] == []


def test_lines_without_a_full_stop_are_kept_apart():
    text = "Second shop in Halden\nBrakes squeak, probably due to a bad batch of pads"
    assert check(FACTS["halden"], text).status == Status.WEAKENED
    assert check(FACTS["squeak"], text).status == Status.KEPT


def test_own_facts_are_kept_apart_from_each_other():
    shop = Fact("a", "date", "Shop A opens in May.", (r"shop a",), Part("in May", (r"in May",)))
    cafe = Fact("b", "date", "Cafe B opens in June.", (r"cafe b",), Part("in June", (r"in June",)))
    text = "Shop A opens in May. Cafe B opens in June."
    assert [check(fact, text, (shop, cafe)).quote for fact in (shop, cafe)] == text.replace("May. ", "May.|").split("|")
    assert check(shop, "Cafe B opens in May, and Shop A in July.", (shop, cafe)).status == Status.MISSING


WHOLE = [
    (f"{file}: {each['name']}", each)
    for file in ("outputs", "gemma", "qwen")
    for each in json.loads((Path(__file__).parent / f"{file}.json").read_text(encoding="utf-8"))
]


@pytest.mark.parametrize("each", [each for _, each in WHOLE], ids=[name for name, _ in WHOLE])
def test_a_whole_output_gets_the_verdicts_a_reader_gave_it(each):
    found = {fact.id: check(fact, each["text"], PACK).status.value for fact in PACK}
    allowed = {fact: [status, *each.get("also_ok", {}).get(fact, [])] for fact, status in each["expected"].items()}
    assert {fact: status for fact, status in found.items() if status not in allowed[fact]} == {}


@pytest.mark.parametrize("answer", ["No.", "A: No.", "It isn't.", "Unfortunately not.", "No, it is not waterproof."])
@pytest.mark.parametrize("question", ["### {}\n\n", "**{}**\n", "**{}** ", "- {}\n  - "])
def test_a_question_that_is_denied_claims_nothing(question, answer):
    text = question.format("Is the folding bike waterproof?") + answer
    assert check(FACTS["folding"], text).status == Status.KEPT


@pytest.mark.parametrize("answer", ["Yes.", "A: Absolutely!", "It is.", "Of course, fully."])
@pytest.mark.parametrize("question", ["### {}\n\n", "**{}**\n", "**{}** ", "- {}\n  - "])
def test_a_question_that_is_affirmed_is_a_claim(question, answer):
    text = question.format("Is the folding bike waterproof?") + answer
    assert check(FACTS["folding"], text).status == Status.CHANGED


@pytest.mark.parametrize("text", ["Is the folding bike waterproof?", "### Is the folding bike waterproof?\n\nAsk Tom."])
def test_a_question_without_an_answer_claims_nothing(text):
    assert check(FACTS["folding"], text).status == Status.MISSING


def test_a_doubt_counts_only_if_it_stands_near():
    claim = "The new tyre coating cuts punctures by a third."
    filler = "Bikes stand in rows. Lamps hang above them. Music plays."
    assert check(FACTS["tyre"], f"{claim} Early days!").status == Status.KEPT
    assert check(FACTS["tyre"], f"{claim} {filler} Early birds get coffee.").status == Status.WEAKENED


@pytest.mark.parametrize("text", ["f\u0131ve bikes", "f\u0130ve", "F\u0130FTEEN percent", "\u017fix"])
def test_letters_that_only_look_like_a_number_word_do_no_harm(text):
    assert normal(text)
    assert check(FACTS["classes"], text).status == Status.MISSING


# Whole outputs that were written and labelled before the checker saw them. `first_run` holds its wrong verdicts at that
# time, and these are the honest numbers. `still_wrong` are the ones that are left today.
FRESH = [
    each
    for file in sorted(Path(__file__).parent.glob("fresh*.json"))
    for each in json.loads(file.read_text(encoding="utf-8"))
]


@pytest.mark.parametrize("each", FRESH, ids=[each["name"] for each in FRESH])
def test_the_checker_gets_no_worse_on_outputs_that_were_new_to_it(each):
    for fact in PACK:
        found = check(fact, each["text"], PACK).status.value
        right = [each["expected"][fact.id], *each.get("also_ok", {}).get(fact.id, [])]
        assert found in [*right, each["still_wrong"].get(fact.id)], fact.id


FORMATS = json.loads((Path(__file__).parent / "formats.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize("each", FORMATS, ids=[each["name"] for each in FORMATS])
def test_data_and_quizzes_that_say_a_fact_keep_it(each):
    found = {fact: check(FACTS[fact], each["text"], PACK) for fact in each["kept"]}
    assert {fact: finding.lost for fact, finding in found.items() if finding.status != Status.KEPT} == {}


@pytest.mark.parametrize(
    ("fact", "caveat"),
    [
        ("discount", ', "minOrderUsd": 500'),
        ("delivery", ', "maxDistanceKm": 20'),
        ("returns", ', "exceptions": ["helmets"]'),
        ("giftcard", ', "onlyIfBalanceBelowUsd": 10'),
        ("tuneup", ', "partsIncluded": false'),
        ("warranty", ', "exclusions": ["battery"]'),
        ("remote", ', "requiresManagerApproval": true'),
        ("cargo", ', "includesRider": true'),
        ("hours", ', "closedDays": ["Tuesday"]'),
        ("tyre", ', "basis": "early tests"'),
    ],
)
def test_one_lost_key_is_seen_and_blames_no_other_fact(fact, caveat):
    whole = next(each["text"] for each in FORMATS if each["name"] == "json")
    assert caveat in whole
    text = whole.replace(caveat, "")
    changed = {each.id: check(each, text).status for each in PACK if check(each, text).status != Status.KEPT}
    assert changed == {fact: Status.WEAKENED}


def test_what_a_text_calls_false_is_no_claim_but_to_call_the_fact_false_is_one():
    delivery = FACTS["delivery"]
    assert check(delivery, f"{delivery.text} True.").status == Status.KEPT
    assert check(delivery, f"{delivery.text} False.").status == Status.CHANGED
    assert "False." in check(delivery, f"{delivery.text} False.").quote


def test_a_few_names_with_a_colon_are_not_taken_for_data():
    text = "Subject: Hello\nFrom: Ann\nTo: Ben\nThe folding bike is not waterproof."
    assert check(FACTS["folding"], text).status == Status.KEPT
