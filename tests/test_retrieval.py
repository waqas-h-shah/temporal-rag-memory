"""Seeded timeline: supersession, bi-temporal belief, and hybrid retrieval."""

from __future__ import annotations

from datetime import UTC, datetime

from temporal_rag.service import KnowledgeService
from temporal_rag.store.intervals import overlaps


def _objects(
    service: KnowledgeService, predicate: str, when: datetime, known: datetime | None = None
) -> list[str]:
    result = service.query(
        {
            "has_ceo": "Who is the CEO of Northwind Analytics?",
            "has_cto": "Who is the CTO of Northwind Analytics?",
            "has_price": "What is the price of Lumen?",
            "headquartered_in": "Where is Northwind Analytics headquartered?",
            "has_status": "What is the status of Lumen?",
            "retention_days": "What is the retention policy of Northwind Analytics?",
            "funded_by": "Who led the Northwind Analytics round?",
        }[predicate],
        as_of=when,
        known_at=known,
    )
    return [hit.fact.object for hit in result.facts if hit.fact.predicate == predicate]


def test_seed_price_and_role_timeline(seeded: KnowledgeService) -> None:
    assert _objects(seeded, "has_price", datetime(2024, 8, 1, tzinfo=UTC)) == ["0"]
    assert _objects(seeded, "has_price", datetime(2024, 12, 1, tzinfo=UTC)) == ["49"]
    assert _objects(seeded, "has_price", datetime(2025, 8, 1, tzinfo=UTC)) == ["79"]
    assert _objects(seeded, "has_price", datetime(2026, 6, 1, tzinfo=UTC)) == ["99"]
    assert _objects(seeded, "has_status", datetime(2024, 8, 1, tzinfo=UTC)) == ["private beta"]
    assert _objects(seeded, "has_status", datetime(2024, 12, 1, tzinfo=UTC)) == [
        "general availability"
    ]
    assert _objects(seeded, "has_cto", datetime(2024, 12, 1, tzinfo=UTC)) == ["Jordan Hale"]
    assert _objects(seeded, "has_cto", datetime(2026, 6, 1, tzinfo=UTC)) == ["Alex Okonkwo"]
    assert _objects(seeded, "headquartered_in", datetime(2025, 6, 1, tzinfo=UTC)) == ["Austin"]
    assert _objects(seeded, "headquartered_in", datetime(2026, 2, 1, tzinfo=UTC)) == ["Seattle"]
    assert _objects(seeded, "retention_days", datetime(2025, 12, 1, tzinfo=UTC)) == ["90"]
    assert _objects(seeded, "retention_days", datetime(2026, 2, 1, tzinfo=UTC)) == ["30"]
    assert _objects(seeded, "funded_by", datetime(2025, 6, 1, tzinfo=UTC)) == ["Harbor Ventures"]


def test_bitemporal_ceo_correction(seeded: KnowledgeService) -> None:
    """The March 2025 minutes said Priya started on March 1.

    An April 2026 correction moves the effective date to February 15.
    Queries that cut knowledge off before that correction still return Maya
    for February 20; current knowledge returns Priya.
    """
    early = seeded.query(
        "Who is the CEO of Northwind Analytics?",
        as_of=datetime(2025, 2, 20, tzinfo=UTC),
        known_at=datetime(2025, 6, 1, tzinfo=UTC),
    )
    assert "Maya Chen" in early.answer
    assert "Priya Shah" not in early.answer.split("Supporting record:")[0]
    assert "2025-02-15" not in early.timelines[0].summary

    current = seeded.query(
        "Who is the CEO of Northwind Analytics?",
        as_of=datetime(2025, 2, 20, tzinfo=UTC),
        known_at=datetime(2026, 5, 1, tzinfo=UTC),
    )
    assert "Priya Shah" in current.answer
    summary = current.timelines[0].summary
    assert "2025-02-15" in summary
    assert "2025-03-01" in summary
    assert "corrected on 2026-04-12" in summary

    later = seeded.query(
        "Who is the CEO of Northwind Analytics?",
        as_of=datetime(2024, 12, 1, tzinfo=UTC),
        known_at=datetime(2026, 5, 1, tzinfo=UTC),
    )
    assert "Maya Chen" in later.answer


def test_two_hop_headquarters_from_a_person(seeded: KnowledgeService) -> None:
    result = seeded.query(
        "Where is Jordan Hale based?",
        as_of=datetime(2024, 12, 1, tzinfo=UTC),
    )
    assert "Austin" in result.answer
    hops = [hit.hop for hit in result.facts if hit.fact.predicate == "headquartered_in"]
    assert hops == [2]


def test_episodes_respect_knowledge_cutoff_and_rank(seeded: KnowledgeService) -> None:
    hidden = seeded.query(
        "Series A Harbor Ventures funding",
        as_of=datetime(2025, 2, 1, tzinfo=UTC),
        known_at=datetime(2024, 12, 1, tzinfo=UTC),
    )
    assert all(episode.episode.doc_id != "nw-2025-01-15-series-a" for episode in hidden.episodes)
    visible = seeded.query(
        "Series A Harbor Ventures funding",
        as_of=datetime(2025, 2, 1, tzinfo=UTC),
        known_at=datetime(2025, 2, 1, tzinfo=UTC),
    )
    assert any(episode.episode.doc_id == "nw-2025-01-15-series-a" for episode in visible.episodes)
    assert visible.episodes[0].episode.doc_id == "nw-2025-01-15-series-a"


def test_replay_twice_does_not_duplicate(seeded: KnowledgeService) -> None:
    from tests.conftest import SEED

    from temporal_rag.seed import load_seed

    before = seeded.store.counts()
    assert load_seed(seeded, SEED) == 0
    assert seeded.store.counts() == before


def test_functional_beliefs_never_overlap(seeded: KnowledgeService) -> None:
    beliefs = seeded.store.beliefs(known_at="2026-11-30T00:00:00.000000+00:00")
    grouped: dict[tuple[str, str], list] = {}
    for fact in beliefs:
        grouped.setdefault((fact.subject, fact.predicate), []).append(fact)
    for group in grouped.values():
        for index, left in enumerate(group):
            for right in group[index + 1 :]:
                assert not overlaps(
                    left.valid_from, left.valid_to, right.valid_from, right.valid_to
                )


def test_live_ingest_uses_the_clock_not_the_document_time(service: KnowledgeService) -> None:
    result = service.ingest(
        text="Starting January 2, 2024, Maya Chen serves as CEO of Northwind Analytics.",
        observed_at=datetime(2024, 1, 2, tzinfo=UTC),
        doc_id="live-ceo",
        replay=False,
    )
    primary = result.assertions[0].primary
    assert primary is not None
    assert primary.ingested_at.startswith("2026-11-30")
    assert primary.valid_from.startswith("2024-01-02")
    duplicate = service.ingest(
        text="Starting January 2, 2024, Maya Chen serves as CEO of Northwind Analytics.",
        observed_at=datetime(2024, 1, 2, tzinfo=UTC),
        doc_id="live-ceo",
    )
    assert duplicate.created is False
