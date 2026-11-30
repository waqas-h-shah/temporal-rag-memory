"""UTC helpers. Every timestamp in the engine is timezone-aware UTC."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any


def ensure_utc(value: datetime) -> datetime:
    """Return an aware UTC datetime. Naive values are interpreted as UTC."""
    if value.tzinfo is None or value.utcoffset() is None:
        return value.replace(tzinfo=UTC)
    return value.astimezone(UTC)


def to_iso(value: datetime) -> str:
    """Fixed-width ISO-8601 so lexicographic order matches chronological order."""
    return ensure_utc(value).isoformat(timespec="microseconds")


def from_iso(value: str) -> datetime:
    text = value.strip()
    if text.endswith("Z"):
        text = f"{text[:-1]}+00:00"
    return ensure_utc(datetime.fromisoformat(text))


def parse_datetime(value: Any) -> datetime:
    if isinstance(value, datetime):
        return ensure_utc(value)
    if isinstance(value, str):
        return from_iso(value)
    raise TypeError(f"Cannot parse datetime from {type(value).__name__}")
