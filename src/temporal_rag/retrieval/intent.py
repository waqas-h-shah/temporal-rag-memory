"""Lightweight query understanding: entity strings and predicate hints."""

from __future__ import annotations

import re

from temporal_rag.models import Entity

_PREDICATE_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\bceos?\b", re.IGNORECASE), "has_ceo"),
    (re.compile(r"\bctos?\b", re.IGNORECASE), "has_cto"),
    (re.compile(r"\bchairs?\b", re.IGNORECASE), "has_chair"),
    (re.compile(r"\bfounders?\b|\bfounded\b", re.IGNORECASE), "has_founder"),
    (
        re.compile(
            r"\bheadquarter|\bbased\b|\boffices?\b|\blocated\b|\bwhere\b",
            re.IGNORECASE,
        ),
        "headquartered_in",
    ),
    (re.compile(r"\bprices?\b|\bcosts?\b|\bpricing\b", re.IGNORECASE), "has_price"),
    (re.compile(r"\bretention\b", re.IGNORECASE), "retention_days"),
    (
        re.compile(r"\bstatus\b|\bgeneral availability\b|\bprivate beta\b|\bbeta\b", re.IGNORECASE),
        "has_status",
    ),
    (re.compile(r"\bfunding\b|\braised\b|\bseries\b", re.IGNORECASE), "latest_funding"),
    (re.compile(r"\bled\b|\binvestors?\b", re.IGNORECASE), "funded_by"),
)


def detect_predicates(question: str) -> set[str]:
    return {predicate for pattern, predicate in _PREDICATE_PATTERNS if pattern.search(question)}


def link_entities(question: str, entities: list[Entity]) -> list[Entity]:
    """Longest-name wins so 'Northwind Analytics' beats a shorter alias."""
    haystack = question.casefold()
    found: list[Entity] = []
    occupied: list[tuple[int, int]] = []
    ordered = sorted(entities, key=lambda entity: len(entity.name), reverse=True)
    for entity in ordered:
        needle = entity.name.casefold()
        if not needle:
            continue
        start = haystack.find(needle)
        if start < 0:
            continue
        end = start + len(needle)
        if any(not (end <= left or start >= right) for left, right in occupied):
            continue
        occupied.append((start, end))
        found.append(entity)
    return found
