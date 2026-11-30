"""Conflict plans: residuals, merges, and multi-valued predicates."""

from __future__ import annotations

from temporal_rag.models import FactAssertion, TemporalFact
from temporal_rag.store.intervals import overlaps, plan_assertion

FROM = "2024-09-01T00:00:00.000000+00:00"
MID = "2025-06-01T00:00:00.000000+00:00"
END = "2025-12-01T00:00:00.000000+00:00"
OPEN_INGEST = "2024-09-01T00:00:00.000000+00:00"
REV_INGEST = "2025-06-01T00:00:00.000000+00:00"


def _fact(
    object_value: str, valid_from: str, valid_to: str | None, fact_id: str = "old"
) -> TemporalFact:
    return TemporalFact(
        id=fact_id,
        subject="Lumen",
        predicate="has_price",
        object=object_value,
        confidence=0.9,
        source_doc_id="doc-old",
        valid_from=valid_from,
        valid_to=valid_to,
        ingested_at=OPEN_INGEST,
        functional=True,
    )


def _assertion(object_value: str, valid_from: str, valid_to: str | None) -> FactAssertion:
    return FactAssertion(
        subject="Lumen",
        predicate="has_price",
        object=object_value,
        confidence=0.9,
        source_doc_id="doc-new",
        valid_from=valid_from,
        valid_to=valid_to,
        ingested_at=REV_INGEST,
        extraction_method="rules",
        functional=True,
    )


def test_middle_split_keeps_prefix_and_suffix() -> None:
    current = [_fact("49", FROM, None)]
    plan = plan_assertion(current, _assertion("79", MID, END))
    assert plan.noop is False
    assert plan.supersede_ids == ("old",)
    residuals = [item for item in plan.inserts if item.extraction_method == "interval_residual"]
    assert [(item.valid_from, item.valid_to, item.object) for item in residuals] == [
        (FROM, MID, "49"),
        (END, None, "49"),
    ]
    assert all(item.ingested_at == REV_INGEST for item in residuals)
    primary = next(item for item in plan.inserts if item.extraction_method != "interval_residual")
    assert (primary.valid_from, primary.valid_to, primary.object) == (MID, END, "79")


def test_exact_cover_is_a_noop() -> None:
    current = [_fact("49", FROM, None, fact_id="kept")]
    plan = plan_assertion(current, _assertion("49", FROM, None))
    assert plan.noop is True
    assert plan.inserts == ()


def test_subset_same_object_does_not_churn() -> None:
    current = [_fact("49", FROM, None)]
    plan = plan_assertion(current, _assertion("49", MID, END))
    assert plan.noop is True


def test_multi_valued_predicate_does_not_supersede() -> None:
    current = [
        TemporalFact(
            id="py",
            subject="Maya Chen",
            predicate="knows",
            object="Python",
            confidence=0.7,
            source_doc_id="d",
            valid_from=FROM,
            valid_to=None,
            ingested_at=OPEN_INGEST,
            functional=False,
        )
    ]
    incoming = FactAssertion(
        subject="Maya Chen",
        predicate="knows",
        object="Go",
        confidence=0.7,
        source_doc_id="d2",
        valid_from=FROM,
        valid_to=None,
        ingested_at=REV_INGEST,
        functional=False,
    )
    plan = plan_assertion(current, incoming)
    assert plan.supersede_ids == ()
    assert len(plan.inserts) == 1
    assert plan.inserts[0].object == "Go"


def test_adjacent_same_object_merges() -> None:
    current = [_fact("49", FROM, MID)]
    plan = plan_assertion(current, _assertion("49", MID, END))
    assert plan.noop is False
    primary = plan.inserts[0]
    assert primary.valid_from == FROM
    assert primary.valid_to == END


def test_touching_different_objects_do_not_overlap() -> None:
    assert overlaps(FROM, MID, MID, END) is False
    assert overlaps(FROM, END, MID, None) is True
