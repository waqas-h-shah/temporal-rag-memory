"""Deterministic fact extractor for offline runs and CI.

Patterns are intentionally narrow. They cover the roles, prices, places,
and policies in the sample timeline, and they reuse the date resolver so
"as of Q2 2025" and "until Jan 2026" become real validity bounds.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from datetime import datetime

from temporal_rag.clock import ensure_utc, to_iso
from temporal_rag.extraction.dates import TimeWindow, extract_window
from temporal_rag.models import ExtractedFact

_NAME = r"[A-Z][A-Za-z0-9&'.-]*(?:\s+[A-Z][A-Za-z0-9&'.-]*){0,4}"
_ROLE = r"CEO|CTO|Chair|Founder"
_STATUS = r"private beta|general availability"

_SENTENCE = re.compile(r"[^.!?\n]+[.!?]?", re.MULTILINE)


def split_sentences(text: str) -> list[str]:
    parts = [part.strip() for part in _SENTENCE.findall(text)]
    return [part for part in parts if part]


def chunk_text(text: str, size: int = 480) -> list[str]:
    """Pack sentences into retrieval chunks without splitting words."""
    cleaned = text.strip()
    if not cleaned:
        return []
    if len(cleaned) <= size:
        return [cleaned]
    chunks: list[str] = []
    buffer = ""
    for sentence in split_sentences(cleaned):
        if len(sentence) > size:
            if buffer:
                chunks.append(buffer)
                buffer = ""
            for start in range(0, len(sentence), size):
                chunks.append(sentence[start : start + size].strip())
            continue
        if buffer and len(buffer) + 1 + len(sentence) > size:
            chunks.append(buffer)
            buffer = sentence
        else:
            buffer = f"{buffer} {sentence}".strip()
    if buffer:
        chunks.append(buffer)
    return chunks


class RuleBasedExtractor:
    """Regex extractor. Confidence is fixed because the rules are checked in tests."""

    method = "rules"

    def extract(self, text: str, *, observed_at: datetime, doc_id: str) -> list[ExtractedFact]:
        del doc_id  # provenance is attached by the ingestion service
        observed_at = ensure_utc(observed_at)
        found: list[ExtractedFact] = []
        last_org: str | None = None
        for sentence in split_sentences(text):
            window = extract_window(sentence, observed_at)
            produced, last_org = _apply_rules(sentence, window, observed_at, last_org)
            found.extend(produced)
        return _dedupe(found)


Rule = Callable[[re.Match[str], TimeWindow, datetime, str | None], list[ExtractedFact]]


def _apply_rules(
    sentence: str,
    window: TimeWindow,
    observed_at: datetime,
    last_org: str | None,
) -> tuple[list[ExtractedFact], str | None]:
    produced: list[ExtractedFact] = []
    for pattern, builder in _RULES:
        match = pattern.search(sentence)
        if match is None:
            continue
        facts = builder(match, window, observed_at, last_org)
        produced.extend(facts)
        for fact in facts:
            if fact.predicate in {
                "headquartered_in",
                "latest_funding",
                "retention_days",
                "has_ceo",
            }:
                last_org = fact.subject
            elif fact.predicate == "founded":
                last_org = fact.object
            elif fact.predicate == "funded_by":
                last_org = fact.subject
    return produced, last_org


def _window_bounds(
    window: TimeWindow, observed_at: datetime
) -> tuple[str | None, str | None, bool, bool]:
    valid_from = to_iso(window.valid_from) if window.valid_from else None
    valid_to = to_iso(window.valid_to) if window.valid_to else None
    if valid_from is None and valid_to is None:
        valid_from = to_iso(observed_at)
    return (
        valid_from,
        valid_to,
        window.valid_from_explicit or valid_from is not None,
        window.valid_to_explicit,
    )


def _fact(
    subject: str,
    predicate: str,
    obj: str,
    window: TimeWindow,
    observed_at: datetime,
    confidence: float = 0.86,
) -> ExtractedFact:
    valid_from, valid_to, from_explicit, to_explicit = _window_bounds(window, observed_at)
    return ExtractedFact(
        subject=_clean(subject),
        predicate=predicate,
        object=_clean(obj),
        confidence=confidence,
        valid_from=valid_from,
        valid_to=valid_to,
        valid_from_explicit=from_explicit and window.valid_from_explicit,
        valid_to_explicit=to_explicit,
    )


def _clean(value: str) -> str:
    return value.strip(" ,.;:")


def _role_predicate(role: str) -> str:
    return {
        "ceo": "has_ceo",
        "cto": "has_cto",
        "chair": "has_chair",
        "founder": "has_founder",
    }[role.casefold()]


def _build_founded(
    match: re.Match[str], window: TimeWindow, observed_at: datetime, last_org: str | None
) -> list[ExtractedFact]:
    del last_org
    person = match.group("person")
    org = match.group("org")
    return [
        _fact(person, "founded", org, window, observed_at),
        _fact(org, "has_founder", person, window, observed_at),
    ]


def _build_hq(
    match: re.Match[str], window: TimeWindow, observed_at: datetime, last_org: str | None
) -> list[ExtractedFact]:
    del last_org
    return [
        _fact(match.group("org"), "headquartered_in", match.group("place"), window, observed_at)
    ]


def _build_role(
    match: re.Match[str], window: TimeWindow, observed_at: datetime, last_org: str | None
) -> list[ExtractedFact]:
    del last_org
    predicate = _role_predicate(match.group("role"))
    return [_fact(match.group("org"), predicate, match.group("person"), window, observed_at)]


def _build_price(
    match: re.Match[str], window: TimeWindow, observed_at: datetime, last_org: str | None
) -> list[ExtractedFact]:
    del last_org
    amount = match.group("amount")
    if "." in amount:
        amount = amount.rstrip("0").rstrip(".")
    return [_fact(match.group("product"), "has_price", amount, window, observed_at)]


def _build_status(
    match: re.Match[str], window: TimeWindow, observed_at: datetime, last_org: str | None
) -> list[ExtractedFact]:
    del last_org
    return [
        _fact(
            match.group("product"),
            "has_status",
            match.group("status").casefold(),
            window,
            observed_at,
        )
    ]


def _build_retention(
    match: re.Match[str], window: TimeWindow, observed_at: datetime, last_org: str | None
) -> list[ExtractedFact]:
    del last_org
    return [_fact(match.group("org"), "retention_days", match.group("days"), window, observed_at)]


def _build_funding(
    match: re.Match[str], window: TimeWindow, observed_at: datetime, last_org: str | None
) -> list[ExtractedFact]:
    del last_org
    return [
        _fact(match.group("org"), "latest_funding", match.group("round"), window, observed_at, 0.84)
    ]


def _build_led(
    match: re.Match[str], window: TimeWindow, observed_at: datetime, last_org: str | None
) -> list[ExtractedFact]:
    if last_org is None:
        return []
    return [_fact(last_org, "funded_by", match.group("investor"), window, observed_at, 0.8)]


_RULES: list[tuple[re.Pattern[str], Rule]] = [
    (
        re.compile(rf"\b(?P<person>{_NAME})\s+founded\s+(?P<org>{_NAME})\b"),
        _build_founded,
    ),
    (
        re.compile(rf"\b(?P<org>{_NAME})\s+is\s+headquartered\s+in\s+(?P<place>{_NAME})\b"),
        _build_hq,
    ),
    (
        re.compile(
            rf"\b(?P<person>{_NAME})\s+serves\s+as\s+(?P<role>{_ROLE})\s+of\s+(?P<org>{_NAME})\b"
        ),
        _build_role,
    ),
    (
        re.compile(
            rf"\bthe\s+price\s+of\s+(?P<product>{_NAME})\s+is\s+\$(?P<amount>\d+(?:\.\d+)?)\b",
            re.IGNORECASE,
        ),
        _build_price,
    ),
    (
        re.compile(
            rf"\b(?P<product>{_NAME})\s+entered\s+(?P<status>{_STATUS})\b",
            re.IGNORECASE,
        ),
        _build_status,
    ),
    (
        re.compile(
            rf"\bthe\s+data\s+retention\s+policy\s+of\s+(?P<org>{_NAME})\s+is\s+(?P<days>\d+)\s+days\b",
            re.IGNORECASE,
        ),
        _build_retention,
    ),
    (
        re.compile(
            rf"\b(?P<org>{_NAME})\s+raised\s+a\s+(?P<round>Series\s+[A-D])\b",
            re.IGNORECASE,
        ),
        _build_funding,
    ),
    (
        re.compile(rf"\b(?P<investor>{_NAME})\s+led\s+the\s+round\b"),
        _build_led,
    ),
]


def _dedupe(facts: list[ExtractedFact]) -> list[ExtractedFact]:
    seen: set[tuple] = set()
    unique: list[ExtractedFact] = []
    for fact in facts:
        key = (fact.subject, fact.predicate, fact.object, fact.valid_from, fact.valid_to)
        if key in seen:
            continue
        seen.add(key)
        unique.append(fact)
    return unique
