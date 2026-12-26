"""Decide by plain code what a text did to a fact. No model is asked, so the same text gets the same answer."""

from __future__ import annotations

import re

from telephone.types import Fact, Finding, Status


def sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+(?=[\"'(\[*A-Z0-9])|\n+", text)
    return [part.strip() for part in parts if part.strip()]


def _says(patterns: tuple[str, ...], text: str) -> bool:
    return any(re.search(pattern, text, re.IGNORECASE) for pattern in patterns)


def check(fact: Fact, text: str) -> Finding:
    """Find the sentences that speak of the fact, and see what they still say."""
    about = [s for s in sentences(text) if _says(fact.topic, s)]
    quote = " ".join(about)
    if not about:
        return Finding(fact.id, Status.MISSING, (fact.core.name, *(part.name for part in fact.limits)))
    if _says(fact.wrong, quote):
        return Finding(fact.id, Status.CHANGED, (fact.core.name,), quote)
    if not _says(fact.core.patterns, quote):
        return Finding(fact.id, Status.MISSING, (fact.core.name, *(part.name for part in fact.limits)), quote)
    lost = tuple(part.name for part in fact.limits if not _says(part.patterns, quote))
    return Finding(fact.id, Status.WEAKENED if lost else Status.KEPT, lost, quote)
