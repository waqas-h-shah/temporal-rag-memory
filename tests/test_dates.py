"""Relative and absolute temporal phrases."""

from __future__ import annotations

from datetime import UTC, datetime

from temporal_rag.extraction.dates import extract_window

ANCHOR = datetime(2025, 5, 15, tzinfo=UTC)


def test_as_of_quarter_opens_at_quarter_start() -> None:
    window = extract_window("As of Q2 2025, the price of Lumen is $79.", ANCHOR)
    assert window.valid_from == datetime(2025, 4, 1, tzinfo=UTC)
    assert window.valid_to is None
    assert window.valid_from_explicit is True


def test_starting_month_is_open_ended() -> None:
    window = extract_window("Starting March 2026, the price of Lumen is $99.", ANCHOR)
    assert window.valid_from == datetime(2026, 3, 1, tzinfo=UTC)
    assert window.valid_to is None


def test_until_month_is_exclusive_at_month_start() -> None:
    window = extract_window(
        "Until Jan 2026, the data retention policy of Northwind Analytics is 90 days.",
        ANCHOR,
    )
    assert window.valid_from is None
    assert window.valid_to == datetime(2026, 1, 1, tzinfo=UTC)
    assert window.valid_to_explicit is True


def test_from_month_to_month_includes_the_end_month() -> None:
    window = extract_window("From March 2024 to June 2025, the price of Lumen is $49.", ANCHOR)
    assert window.valid_from == datetime(2024, 3, 1, tzinfo=UTC)
    assert window.valid_to == datetime(2025, 7, 1, tzinfo=UTC)


def test_in_quarter_is_bounded() -> None:
    window = extract_window("In Q3 2024, Lumen entered private beta.", ANCHOR)
    assert window.valid_from == datetime(2024, 7, 1, tzinfo=UTC)
    assert window.valid_to == datetime(2024, 10, 1, tzinfo=UTC)


def test_relative_phrases_use_the_document_timestamp() -> None:
    last_quarter = extract_window("Starting last quarter, the price of Lumen is $79.", ANCHOR)
    assert last_quarter.valid_from == datetime(2025, 1, 1, tzinfo=UTC)
    yesterday = extract_window("On yesterday, Maya Chen founded Northwind Analytics.", ANCHOR)
    assert yesterday.valid_from == datetime(2025, 5, 14, tzinfo=UTC)
    next_year = extract_window("Starting next year, the price of Lumen is $99.", ANCHOR)
    assert next_year.valid_from == datetime(2026, 1, 1, tzinfo=UTC)
