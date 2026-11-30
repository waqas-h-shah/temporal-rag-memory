"""Shared test constants. Imported by tests; fixtures stay in conftest."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

from temporal_rag.clock import to_iso

ROOT = Path(__file__).resolve().parents[1]
SEED = ROOT / "data" / "sample_timeline.json"
FROZEN = datetime(2026, 11, 30, tzinfo=UTC)


def iso(year: int, month: int, day: int, hour: int = 0) -> str:
    return to_iso(datetime(year, month, day, hour, tzinfo=UTC))
