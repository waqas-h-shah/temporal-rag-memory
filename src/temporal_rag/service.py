"""Ingestion and query façade used by the API and the seed loader."""

from __future__ import annotations

import logging
from collections.abc import Callable
from datetime import UTC, datetime
from uuid import uuid4

from temporal_rag.clock import ensure_utc, to_iso
from temporal_rag.extraction.rules import chunk_text
from temporal_rag.models import (
    AssertResult,
    ExtractedFact,
    FactAssertion,
    IngestResult,
    QueryResult,
    TimelineView,
)
from temporal_rag.predicates import LITERAL_PREDICATES, OBJECT_KIND, SUBJECT_TYPE
from temporal_rag.retrieval.explain import build_timeline
from temporal_rag.retrieval.hybrid import TemporalRetriever
from temporal_rag.retrieval.rank import embed
from temporal_rag.store.base import TemporalGraphStore

logger = logging.getLogger(__name__)

Clock = Callable[[], datetime]


class KnowledgeService:
    def __init__(
        self,
        store: TemporalGraphStore,
        extractor,
        clock: Clock | None = None,
        retriever: TemporalRetriever | None = None,
    ) -> None:
        self.store = store
        self.extractor = extractor
        self.clock = clock or (lambda: datetime.now(UTC))
        self.retriever = retriever or TemporalRetriever(store)

    def ingest(
        self,
        *,
        text: str,
        observed_at: datetime,
        source: str = "api",
        doc_id: str | None = None,
        replay: bool = False,
    ) -> IngestResult:
        """Ingest one document.

        ``replay=True`` stamps transaction time with ``observed_at`` so a
        historical corpus can be loaded in order. Live calls use the clock,
        which is what makes a later correction a new transaction.
        """
        observed_at = ensure_utc(observed_at)
        document_id = doc_id or str(uuid4())
        if self.store.has_document(document_id):
            existing = tuple(
                episode for episode in self.store.list_episodes() if episode.doc_id == document_id
            )
            return IngestResult(doc_id=document_id, created=False, episodes=existing)

        extracted = self.extractor.extract(text, observed_at=observed_at, doc_id=document_id)
        warnings: list[str] = []
        canonical: list[ExtractedFact] = []
        for fact in extracted:
            canonical.append(self._canonicalize(fact))
        if not canonical:
            warnings.append("No facts extracted from document")

        ingested_at = to_iso(observed_at if replay else ensure_utc(self.clock()))
        names = _entity_names(canonical)
        episodes = []
        chunks = chunk_text(text) or [text.strip()]
        for index, chunk in enumerate(chunks):
            in_chunk = tuple(name for name in names if name.casefold() in chunk.casefold())
            episodes.append(
                self.store.add_episode(
                    doc_id=document_id,
                    chunk_index=index,
                    text=chunk,
                    observed_at=to_iso(observed_at),
                    source=source,
                    ingested_at=ingested_at,
                    entity_names=in_chunk,
                    embedding=embed(chunk),
                )
            )

        assertions: list[AssertResult] = []
        method = getattr(self.extractor, "method", "auto")
        for fact in canonical:
            bounds = _bounds(fact, observed_at)
            if bounds is None:
                message = (
                    f"Skipped {fact.subject} {fact.predicate} {fact.object}: "
                    "validity window is empty"
                )
                logger.info(message)
                warnings.append(message)
                continue
            valid_from, valid_to = bounds
            assertions.append(
                self.store.assert_fact(
                    FactAssertion(
                        subject=fact.subject,
                        predicate=fact.predicate,
                        object=fact.object,
                        confidence=fact.confidence,
                        source_doc_id=document_id,
                        valid_from=valid_from,
                        valid_to=valid_to,
                        ingested_at=ingested_at,
                        extraction_method=method,
                        functional=True,
                    )
                )
            )
        return IngestResult(
            doc_id=document_id,
            created=True,
            episodes=tuple(episodes),
            assertions=tuple(assertions),
            warnings=tuple(warnings),
        )

    def query(
        self,
        question: str,
        *,
        as_of: datetime | None = None,
        known_at: datetime | None = None,
        limit: int = 8,
    ) -> QueryResult:
        now = ensure_utc(self.clock())
        valid_at = ensure_utc(as_of) if as_of is not None else now
        belief_at = ensure_utc(known_at) if known_at is not None else now
        return self.retriever.retrieve(
            question,
            as_of=to_iso(valid_at),
            known_at=to_iso(belief_at),
            limit=limit,
        )

    def timeline(self, name: str, known_at: datetime | None = None) -> TimelineView | None:
        belief_at = ensure_utc(known_at) if known_at is not None else ensure_utc(self.clock())
        view = build_timeline(self.store, name, to_iso(belief_at))
        if view.entity_type is None and not view.entries:
            return None
        return view

    def snapshot(self, as_of: datetime | None = None, known_at: datetime | None = None) -> dict:
        now = ensure_utc(self.clock())
        valid_at = to_iso(ensure_utc(as_of) if as_of is not None else now)
        belief_at = to_iso(ensure_utc(known_at) if known_at is not None else now)
        facts = self.store.visible_facts(valid_at=valid_at, known_at=belief_at)
        catalog = {entity.name: entity for entity in self.store.list_entities()}
        nodes: dict[str, dict[str, str]] = {}
        edges: list[dict] = []
        for fact in facts:
            _ensure_node(nodes, catalog, fact.subject)
            if fact.predicate in LITERAL_PREDICATES:
                target = f"literal:{fact.predicate}:{fact.object}"
                nodes.setdefault(
                    target,
                    {"id": target, "name": fact.object, "entity_type": "literal"},
                )
            else:
                target = fact.object
                _ensure_node(nodes, catalog, fact.object)
            edges.append(
                {
                    "id": fact.id,
                    "source": fact.subject,
                    "target": target,
                    "predicate": fact.predicate,
                    "object": fact.object,
                    "confidence": fact.confidence,
                    "valid_from": fact.valid_from,
                    "valid_to": fact.valid_to,
                    "ingested_at": fact.ingested_at,
                    "source_doc_id": fact.source_doc_id,
                }
            )
        return {
            "as_of": valid_at,
            "known_at": belief_at,
            "nodes": list(nodes.values()),
            "edges": edges,
        }

    def _canonicalize(self, fact: ExtractedFact) -> ExtractedFact:
        subject_type = SUBJECT_TYPE.get(fact.predicate, "other")
        subject = self.store.upsert_entity(fact.subject, subject_type).name
        kind = OBJECT_KIND.get(fact.predicate, "literal")
        obj = fact.object
        if kind.startswith("entity:"):
            obj = self.store.upsert_entity(fact.object, kind.split(":", 1)[1]).name
        if subject == fact.subject and obj == fact.object:
            return fact
        return fact.model_copy(update={"subject": subject, "object": obj})


def _bounds(fact: ExtractedFact, observed_at: datetime) -> tuple[str, str | None] | None:
    observed = to_iso(ensure_utc(observed_at))
    valid_from = fact.valid_from
    valid_to = fact.valid_to
    if valid_from is None:
        if valid_to is None or observed < valid_to:
            valid_from = observed
        else:
            return None
    if valid_to is not None and valid_from >= valid_to:
        return None
    return valid_from, valid_to


def _entity_names(facts: list[ExtractedFact]) -> tuple[str, ...]:
    names: set[str] = set()
    for fact in facts:
        names.add(fact.subject)
        kind = OBJECT_KIND.get(fact.predicate, "literal")
        if kind.startswith("entity:"):
            names.add(fact.object)
    return tuple(sorted(names))


def _ensure_node(nodes: dict[str, dict[str, str]], catalog, name: str) -> None:
    if name in nodes:
        return
    entity = catalog.get(name)
    nodes[name] = {
        "id": name,
        "name": name,
        "entity_type": entity.entity_type if entity is not None else "other",
    }
