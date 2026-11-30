"""Pure bi-temporal interval arithmetic and conflict planning.

Half-open windows ``[start, end)`` keep adjacent facts from overlapping.
``end is None`` means the window is unbounded. Transaction time is not
modified here; the store stamps ``superseded_at`` when it applies a plan.
"""

from __future__ import annotations

from dataclasses import dataclass

from temporal_rag.errors import InvalidInterval
from temporal_rag.models import FactAssertion, TemporalFact


def overlaps(
    left_start: str,
    left_end: str | None,
    right_start: str,
    right_end: str | None,
) -> bool:
    """True when two half-open intervals share any instant."""
    right_reaches_left = right_end is None or right_end > left_start
    left_reaches_right = left_end is None or left_end > right_start
    return right_reaches_left and left_reaches_right


def touches_or_overlaps(
    left_start: str,
    left_end: str | None,
    right_start: str,
    right_end: str | None,
) -> bool:
    if overlaps(left_start, left_end, right_start, right_end):
        return True
    return left_end == right_start or right_end == left_start


def contains(start: str, end: str | None, instant: str) -> bool:
    return start <= instant and (end is None or instant < end)


def _union_end(ends: list[str | None]) -> str | None:
    if any(end is None for end in ends):
        return None
    present = [end for end in ends if end is not None]
    return max(present) if present else None


@dataclass(frozen=True)
class AssertionPlan:
    """Writes required to record one assertion without overlapping beliefs.

    ``noop`` means the current belief already covers the incoming window.
    ``supersede_ids`` are current rows that must be closed at the new
    transaction time. ``inserts`` are the replacement belief plus any
    residual slices of contradicted facts that remain true outside the
    new window.
    """

    noop: bool
    supersede_ids: tuple[str, ...]
    inserts: tuple[FactAssertion, ...]


def _connected_same_object(
    current: list[TemporalFact],
    new: FactAssertion,
) -> list[TemporalFact]:
    """Same-object facts that touch the incoming window, including chains."""
    selected: list[TemporalFact] = []
    pending = [
        fact
        for fact in current
        if fact.object == new.object
        and touches_or_overlaps(fact.valid_from, fact.valid_to, new.valid_from, new.valid_to)
    ]
    while pending:
        fact = pending.pop()
        if fact in selected:
            continue
        selected.append(fact)
        for other in current:
            if other in selected or other.object != new.object:
                continue
            if touches_or_overlaps(
                other.valid_from,
                other.valid_to,
                fact.valid_from,
                fact.valid_to,
            ):
                pending.append(other)
    return selected


def plan_assertion(current: list[TemporalFact], new: FactAssertion) -> AssertionPlan:
    """Plan supersession for one ``(subject, predicate)`` family.

    ``current`` must be the non-superseded beliefs for that pair. When
    ``new.functional`` is false, a different object does not invalidate
    existing values; only an overlapping same-object window is merged.
    """
    if new.valid_to is not None and new.valid_from >= new.valid_to:
        raise InvalidInterval(
            f"Empty validity window for {new.subject} {new.predicate} {new.object}: "
            f"[{new.valid_from}, {new.valid_to})"
        )

    family = [
        fact
        for fact in current
        if fact.subject == new.subject
        and fact.predicate == new.predicate
        and fact.superseded_at is None
    ]
    same = _connected_same_object(family, new)
    merged_from = min([new.valid_from, *(fact.valid_from for fact in same)])
    merged_to = _union_end([new.valid_to, *(fact.valid_to for fact in same)])

    conflicts: list[TemporalFact] = []
    if new.functional:
        conflicts = [
            fact
            for fact in family
            if fact.object != new.object
            and overlaps(fact.valid_from, fact.valid_to, merged_from, merged_to)
        ]

    already_held = (
        len(same) == 1
        and not conflicts
        and same[0].valid_from == merged_from
        and same[0].valid_to == merged_to
    )
    if already_held:
        return AssertionPlan(noop=True, supersede_ids=(), inserts=())

    if not same and not conflicts:
        return AssertionPlan(
            noop=False,
            supersede_ids=(),
            inserts=(_replacement(new, merged_from, merged_to, derived_from_id=None),),
        )

    derived = same[0].id if len(same) == 1 else None
    inserts: list[FactAssertion] = [_replacement(new, merged_from, merged_to, derived)]
    supersede = [*same, *conflicts]
    for fact in conflicts:
        inserts.extend(_residuals(fact, merged_from, merged_to, new.ingested_at))

    return AssertionPlan(
        noop=False,
        supersede_ids=tuple(fact.id for fact in supersede),
        inserts=tuple(inserts),
    )


def _replacement(
    new: FactAssertion,
    valid_from: str,
    valid_to: str | None,
    derived_from_id: str | None,
) -> FactAssertion:
    return new.model_copy(
        update={
            "valid_from": valid_from,
            "valid_to": valid_to,
            "derived_from_id": derived_from_id,
        }
    )


def _residuals(
    fact: TemporalFact,
    new_from: str,
    new_to: str | None,
    ingested_at: str,
) -> list[FactAssertion]:
    """Keep the portions of a contradicted fact that the new window does not cover.

    Residuals are ingested at the revision's transaction time. Copying the
    original ``ingested_at`` would make both the closed row and the slice
    visible together at earlier knowledge cutoffs.
    """
    pieces: list[FactAssertion] = []
    if fact.valid_from < new_from:
        pieces.append(_residual(fact, fact.valid_from, new_from, ingested_at))
    if new_to is not None and (fact.valid_to is None or fact.valid_to > new_to):
        pieces.append(_residual(fact, new_to, fact.valid_to, ingested_at))
    return pieces


def _residual(
    fact: TemporalFact,
    valid_from: str,
    valid_to: str | None,
    ingested_at: str,
) -> FactAssertion:
    return FactAssertion(
        subject=fact.subject,
        predicate=fact.predicate,
        object=fact.object,
        confidence=fact.confidence,
        source_doc_id=fact.source_doc_id,
        valid_from=valid_from,
        valid_to=valid_to,
        ingested_at=ingested_at,
        extraction_method="interval_residual",
        derived_from_id=fact.id,
        functional=fact.functional,
    )
