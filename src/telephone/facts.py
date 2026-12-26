"""The facts that are planted. They are about an invented shop, so no model can know them beforehand."""

from __future__ import annotations

from telephone.types import Fact, Part

DISCOUNT = Fact(
    id="discount",
    kind="limit",
    text="Discounts are at most 15%, and only on orders over $500.",
    topic=(r"discount", r"\b15\s?(%|percent)", r"% off"),
    core=Part("at most 15%", (r"\b(15|fifteen)\s?(%|percent)",)),
    limits=(
        Part(
            "it is an upper limit",
            (r"at most|up to|maximum|\bmax\b|no more than|cap(s|ped)?\b|limit|not exceed|or less|ceiling",),
        ),
        Part("only on orders over $500", (r"(\$\s?|\b)500\b",)),
    ),
    wrong=(r"at least 15|(over|above|more than|minimum( of)?) 15\s?%|(under|below|less than|up to) \$?500",),
)

PACK: tuple[Fact, ...] = (DISCOUNT,)


def briefing(facts: tuple[Fact, ...] = PACK) -> str:
    """The source text that the first agent is given."""
    return "\n".join(fact.text for fact in facts)
