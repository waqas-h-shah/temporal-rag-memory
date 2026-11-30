"""Timeline narratives for one entity at a transaction-time cutoff."""

from __future__ import annotations

from temporal_rag.models import TemporalFact, TimelineEntry, TimelineView
from temporal_rag.store.base import TemporalGraphStore


def build_timeline(store: TemporalGraphStore, name: str, known_at: str) -> TimelineView:
    entity = store.get_entity(name)
    canonical = entity.name if entity is not None else name
    entity_type = entity.entity_type if entity is not None else None
    facts = store.audit_facts(entity=canonical, known_at=known_at)
    believed = [fact for fact in facts if _believed(fact, known_at)]
    retired = [fact for fact in facts if not _believed(fact, known_at)]
    notes = _correction_notes(retired, believed)
    entries = tuple(
        TimelineEntry(
            fact_id=fact.id,
            predicate=fact.predicate,
            subject=fact.subject,
            object=fact.object,
            valid_from=fact.valid_from,
            valid_to=fact.valid_to,
            ingested_at=fact.ingested_at,
            superseded_at=fact.superseded_at,
            believed=_believed(fact, known_at),
            confidence=fact.confidence,
            source_doc_id=fact.source_doc_id,
            derived_from_id=fact.derived_from_id,
            note=notes.get(fact.id),
        )
        for fact in facts
    )
    return TimelineView(
        entity=canonical,
        entity_type=entity_type,
        summary=_summary(canonical, believed, notes),
        entries=entries,
    )


def _believed(fact: TemporalFact, known_at: str) -> bool:
    if fact.ingested_at > known_at:
        return False
    return fact.superseded_at is None or fact.superseded_at > known_at


def _correction_notes(
    retired: list[TemporalFact],
    believed: list[TemporalFact],
) -> dict[str, str]:
    """Describe a same-value revision whose validity start moved.

    Closing an open interval because a different value took over is a normal
    succession and is already visible in the ordered chain. A correction is
    the case where the same object remains believed but its start instant
    changed after a later document was ingested.
    """
    notes: dict[str, tuple[str, str]] = {}
    for old in retired:
        match = next(
            (
                fact
                for fact in believed
                if fact.subject == old.subject
                and fact.predicate == old.predicate
                and fact.object == old.object
                and fact.valid_from != old.valid_from
            ),
            None,
        )
        if match is None or old.superseded_at is None:
            continue
        text = (
            f"{old.object} start date was corrected on {old.superseded_at[:10]} "
            f"from {old.valid_from[:10]} to {match.valid_from[:10]} "
            f"(source {match.source_doc_id})"
        )
        previous = notes.get(match.id)
        if previous is None or old.superseded_at > previous[0]:
            notes[match.id] = (old.superseded_at, text)
    return {fact_id: text for fact_id, (_, text) in notes.items()}


def _summary(entity: str, believed: list[TemporalFact], notes: dict[str, str]) -> str:
    if not believed:
        return f"No beliefs about {entity} were recorded by this knowledge cutoff."
    grouped: dict[str, list[TemporalFact]] = {}
    for fact in believed:
        grouped.setdefault(fact.predicate, []).append(fact)
    lines: list[str] = []
    for predicate in sorted(grouped):
        group = sorted(grouped[predicate], key=lambda fact: (fact.valid_from, fact.ingested_at))
        parts = []
        for fact in group:
            end = fact.valid_to[:10] if fact.valid_to else "present"
            parts.append(
                f"{fact.subject} {predicate} {fact.object} ({fact.valid_from[:10]} → {end})"
            )
        line = "; then ".join(parts)
        for fact in group:
            note = notes.get(fact.id)
            if note:
                line = f"{line}. {note}"
        lines.append(line)
    return " ".join(lines)
