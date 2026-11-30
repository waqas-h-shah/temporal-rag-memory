"""Resolve temporal phrases against a document timestamp.

Absolute phrases ("Q2 2025", "March 2026", "Jan 2026") carry their own
calendar meaning. Relative phrases ("last quarter", "yesterday") are
anchored to ``observed_at``. Qualifiers decide whether the expression
opens a validity window, closes one, or bounds it.

End instants are exclusive. "until Jan 2026" therefore resolves to
``valid_to = 2026-01-01``. "from March 2024 to June 2025" includes June.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

from temporal_rag.clock import ensure_utc

_MONTHS = {
    "jan": 1,
    "january": 1,
    "feb": 2,
    "february": 2,
    "mar": 3,
    "march": 3,
    "apr": 4,
    "april": 4,
    "may": 5,
    "jun": 6,
    "june": 6,
    "jul": 7,
    "july": 7,
    "aug": 8,
    "august": 8,
    "sep": 9,
    "sept": 9,
    "september": 9,
    "oct": 10,
    "october": 10,
    "nov": 11,
    "november": 11,
    "dec": 12,
    "december": 12,
}

_MONTH = (
    r"(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|"
    r"Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|Sep(?:t(?:ember)?)?|"
    r"Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)"
)
_ISO = r"\d{4}-\d{2}-\d{2}"
_MDY = rf"{_MONTH}\s+\d{{1,2}},\s+\d{{4}}"
_MY = rf"{_MONTH}\s+\d{{4}}"
_QUARTER = r"Q[1-4]\s+\d{4}"
_YEAR = r"\d{4}"
_REL = (
    r"today|yesterday|tomorrow|last month|next month|this month|"
    r"last quarter|this quarter|next quarter|last year|next year|this year"
)
_EXPR = rf"(?:{_ISO}|{_MDY}|{_MY}|{_QUARTER}|{_REL}|{_YEAR})"

_FROM_TO = re.compile(
    rf"\bfrom\s+(?P<a>{_EXPR})\s+(?:to|until|through)\s+(?P<b>{_EXPR})\b",
    re.IGNORECASE,
)
_STARTING = re.compile(
    rf"\b(?:starting|effective|beginning)\s+(?P<expr>{_EXPR})\b",
    re.IGNORECASE,
)
_UNTIL = re.compile(
    rf"\b(?:until|through|before)\s+(?P<expr>{_EXPR})\b",
    re.IGNORECASE,
)
_AS_OF = re.compile(rf"\bas of\s+(?P<expr>{_EXPR})\b", re.IGNORECASE)
_ON = re.compile(rf"\bon\s+(?P<expr>{_EXPR})\b", re.IGNORECASE)
_IN = re.compile(rf"\b(?:in|during)\s+(?P<expr>{_EXPR})\b", re.IGNORECASE)


@dataclass(frozen=True)
class ResolvedExpr:
    start: datetime
    end: datetime | None
    is_period: bool


@dataclass(frozen=True)
class TimeWindow:
    valid_from: datetime | None
    valid_to: datetime | None
    valid_from_explicit: bool
    valid_to_explicit: bool
    phrase: str | None


def extract_window(text: str, anchor: datetime) -> TimeWindow:
    """Pick the most specific temporal qualifier in ``text``."""
    anchor = ensure_utc(anchor)
    match = _FROM_TO.search(text)
    if match:
        left = _resolve(match.group("a"), anchor)
        right = _resolve(match.group("b"), anchor)
        valid_to = right.end if right.is_period else right.start
        return TimeWindow(left.start, valid_to, True, True, match.group(0))

    match = _UNTIL.search(text)
    if match:
        expr = _resolve(match.group("expr"), anchor)
        return TimeWindow(None, expr.start, False, True, match.group(0))

    match = _STARTING.search(text)
    if match:
        expr = _resolve(match.group("expr"), anchor)
        return TimeWindow(expr.start, None, True, False, match.group(0))

    match = _AS_OF.search(text)
    if match:
        expr = _resolve(match.group("expr"), anchor)
        return TimeWindow(expr.start, None, True, False, match.group(0))

    match = _ON.search(text)
    if match:
        expr = _resolve(match.group("expr"), anchor)
        return TimeWindow(expr.start, None, True, False, match.group(0))

    match = _IN.search(text)
    if match:
        expr = _resolve(match.group("expr"), anchor)
        if expr.is_period and expr.end is not None:
            return TimeWindow(expr.start, expr.end, True, True, match.group(0))
        day_end = expr.start + timedelta(days=1)
        return TimeWindow(expr.start, day_end, True, True, match.group(0))

    return TimeWindow(None, None, False, False, None)


def _resolve(raw: str, anchor: datetime) -> ResolvedExpr:
    text = " ".join(raw.strip().split())
    lowered = text.casefold()
    if re.fullmatch(_ISO, text):
        start = _at(*_ymd(text))
        return ResolvedExpr(start, None, False)
    month_day = re.fullmatch(rf"({_MONTH})\s+(\d{{1,2}}),\s+(\d{{4}})", text, re.IGNORECASE)
    if month_day:
        month = _MONTHS[month_day.group(1).casefold()]
        start = _at(int(month_day.group(3)), month, int(month_day.group(2)))
        return ResolvedExpr(start, None, False)
    month_year = re.fullmatch(rf"({_MONTH})\s+(\d{{4}})", text, re.IGNORECASE)
    if month_year:
        month = _MONTHS[month_year.group(1).casefold()]
        year = int(month_year.group(2))
        start = _at(year, month, 1)
        return ResolvedExpr(start, _add_months(start, 1), True)
    quarter = re.fullmatch(r"Q([1-4])\s+(\d{4})", text, re.IGNORECASE)
    if quarter:
        start, end = _quarter_bounds(int(quarter.group(1)), int(quarter.group(2)))
        return ResolvedExpr(start, end, True)
    if re.fullmatch(_YEAR, text):
        year = int(text)
        return ResolvedExpr(_at(year, 1, 1), _at(year + 1, 1, 1), True)
    return _resolve_relative(lowered, anchor)


def _resolve_relative(text: str, anchor: datetime) -> ResolvedExpr:
    if text == "today":
        start = _at(anchor.year, anchor.month, anchor.day)
        return ResolvedExpr(start, None, False)
    if text == "yesterday":
        day = _at(anchor.year, anchor.month, anchor.day) - timedelta(days=1)
        return ResolvedExpr(day, None, False)
    if text == "tomorrow":
        day = _at(anchor.year, anchor.month, anchor.day) + timedelta(days=1)
        return ResolvedExpr(day, None, False)
    if text == "this month":
        start = _at(anchor.year, anchor.month, 1)
        return ResolvedExpr(start, _add_months(start, 1), True)
    if text == "last month":
        start = _add_months(_at(anchor.year, anchor.month, 1), -1)
        return ResolvedExpr(start, _add_months(start, 1), True)
    if text == "next month":
        start = _add_months(_at(anchor.year, anchor.month, 1), 1)
        return ResolvedExpr(start, _add_months(start, 1), True)
    if text == "this quarter":
        return _period_quarter(anchor, 0)
    if text == "last quarter":
        return _period_quarter(anchor, -1)
    if text == "next quarter":
        return _period_quarter(anchor, 1)
    if text == "this year":
        return ResolvedExpr(_at(anchor.year, 1, 1), _at(anchor.year + 1, 1, 1), True)
    if text == "last year":
        return ResolvedExpr(_at(anchor.year - 1, 1, 1), _at(anchor.year, 1, 1), True)
    if text == "next year":
        return ResolvedExpr(_at(anchor.year + 1, 1, 1), _at(anchor.year + 2, 1, 1), True)
    raise ValueError(f"Unrecognized temporal expression: {text}")


def _period_quarter(anchor: datetime, delta: int) -> ResolvedExpr:
    index = (anchor.year * 4 + (anchor.month - 1) // 3) + delta
    year, quarter_index = divmod(index, 4)
    start, end = _quarter_bounds(quarter_index + 1, year)
    return ResolvedExpr(start, end, True)


def _quarter_bounds(quarter: int, year: int) -> tuple[datetime, datetime]:
    start_month = {1: 1, 2: 4, 3: 7, 4: 10}[quarter]
    start = _at(year, start_month, 1)
    return start, _add_months(start, 3)


def _add_months(value: datetime, months: int) -> datetime:
    month_index = value.month - 1 + months
    year = value.year + month_index // 12
    month = month_index % 12 + 1
    return _at(year, month, 1)


def _at(year: int, month: int, day: int) -> datetime:
    return datetime(year, month, day, tzinfo=UTC)


def _ymd(text: str) -> tuple[int, int, int]:
    year, month, day = text.split("-")
    return int(year), int(month), int(day)
