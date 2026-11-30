"""SQLite bi-temporal reads and supersession."""

from __future__ import annotations

from collections import defaultdict

import pytest
from tests.conftest import iso

from temporal_rag.models import FactAssertion
from temporal_rag.store.intervals import overlaps
from temporal_rag.store.sqlite_store import SqliteTemporalStore


def _assert(store: SqliteTemporalStore, **kwargs) -> None:
    defaults = {
        "subject": "Lumen",
        "predicate": "has_price",
        "confidence": 0.9,
        "source_doc_id": "doc",
        "extraction_method": "rules",
        "functional": True,
    }
    defaults.update(kwargs)
    store.assert_fact(FactAssertion(**defaults))


def test_point_in_time_and_belief_time(store: SqliteTemporalStore) -> None:
    _assert(
        store,
        object="49",
        valid_from=iso(2024, 9, 1),
        valid_to=None,
        ingested_at=iso(2024, 9, 1),
        source_doc_id="price-49",
    )
    _assert(
        store,
        object="79",
        valid_from=iso(2025, 6, 1),
        valid_to=iso(2025, 12, 1),
        ingested_at=iso(2025, 6, 1),
        source_doc_id="promo",
    )

    august = store.visible_facts(valid_at=iso(2025, 8, 1), known_at=iso(2025, 8, 1))
    assert [fact.object for fact in august] == ["79"]

    after_promo = store.visible_facts(valid_at=iso(2026, 1, 15), known_at=iso(2026, 1, 15))
    assert [fact.object for fact in after_promo] == ["49"]

    before_we_knew = store.visible_facts(valid_at=iso(2025, 8, 1), known_at=iso(2025, 5, 1))
    assert [fact.object for fact in before_we_knew] == ["49"]

    early_world = store.visible_facts(valid_at=iso(2025, 1, 1), known_at=iso(2026, 1, 1))
    assert [fact.object for fact in early_world] == ["49"]


def test_superseded_row_remains_in_the_audit(store: SqliteTemporalStore) -> None:
    _assert(
        store,
        object="Austin",
        subject="Northwind Analytics",
        predicate="headquartered_in",
        valid_from=iso(2024, 1, 15),
        valid_to=None,
        ingested_at=iso(2024, 1, 15),
        source_doc_id="founding",
    )
    _assert(
        store,
        object="Seattle",
        subject="Northwind Analytics",
        predicate="headquartered_in",
        valid_from=iso(2026, 1, 15),
        valid_to=None,
        ingested_at=iso(2026, 1, 15),
        source_doc_id="move",
    )
    audit = store.audit_facts(entity="Northwind Analytics", known_at=iso(2026, 2, 1))
    assert any(fact.superseded_at is not None and fact.object == "Austin" for fact in audit)
    believed = [
        fact for fact in audit if fact.superseded_at is None or fact.superseded_at > iso(2026, 2, 1)
    ]
    windows = sorted(
        (fact.object, fact.valid_from[:10], None if fact.valid_to is None else fact.valid_to[:10])
        for fact in believed
    )
    assert windows == [
        ("Austin", "2024-01-15", "2026-01-15"),
        ("Seattle", "2026-01-15", None),
    ]


def test_replay_is_idempotent(store: SqliteTemporalStore) -> None:
    payload = dict(
        object="Maya Chen",
        subject="Northwind Analytics",
        predicate="has_ceo",
        valid_from=iso(2024, 6, 1),
        valid_to=None,
        ingested_at=iso(2024, 6, 1),
        source_doc_id="ceo",
    )
    first = store.assert_fact(
        FactAssertion(confidence=0.8, extraction_method="rules", functional=True, **payload)
    )
    second = store.assert_fact(
        FactAssertion(confidence=0.8, extraction_method="rules", functional=True, **payload)
    )
    assert first.action == "inserted"
    assert second.action == "noop"
    assert store.counts()["facts"] == 1


def test_visible_functional_intervals_do_not_overlap(store: SqliteTemporalStore) -> None:
    _assert(
        store, object="0", valid_from=iso(2024, 1, 15), valid_to=None, ingested_at=iso(2024, 1, 15)
    )
    _assert(
        store, object="49", valid_from=iso(2024, 9, 1), valid_to=None, ingested_at=iso(2024, 9, 1)
    )
    _assert(
        store, object="79", valid_from=iso(2025, 6, 1), valid_to=None, ingested_at=iso(2025, 6, 1)
    )
    beliefs = store.beliefs(known_at=iso(2026, 1, 1), subject="Lumen", predicate="has_price")
    grouped: dict[tuple[str, str], list] = defaultdict(list)
    for fact in beliefs:
        grouped[(fact.subject, fact.predicate)].append(fact)
    for group in grouped.values():
        for index, left in enumerate(group):
            for right in group[index + 1 :]:
                assert not overlaps(
                    left.valid_from, left.valid_to, right.valid_from, right.valid_to
                )


def test_cannot_supersede_a_later_ingestion(store: SqliteTemporalStore) -> None:
    from temporal_rag.errors import TemporalOrderError

    _assert(
        store,
        object="49",
        valid_from=iso(2024, 9, 1),
        valid_to=None,
        ingested_at=iso(2025, 6, 1),
        source_doc_id="later",
    )
    with pytest.raises(TemporalOrderError):
        _assert(
            store,
            object="79",
            valid_from=iso(2025, 1, 1),
            valid_to=None,
            ingested_at=iso(2024, 1, 1),
            source_doc_id="earlier",
        )
    still = store.visible_facts(valid_at=iso(2025, 8, 1), known_at=iso(2025, 8, 1))
    assert [fact.object for fact in still] == ["49"]


def test_entity_lookup_is_case_insensitive(store: SqliteTemporalStore) -> None:
    created = store.upsert_entity("Northwind Analytics", "organization")
    again = store.upsert_entity("northwind analytics", "other")
    assert again.id == created.id
    assert again.name == "Northwind Analytics"
    assert again.entity_type == "organization"
