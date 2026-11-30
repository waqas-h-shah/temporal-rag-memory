"""Repository contract. SQLite implements it; graph or Postgres adapters can follow."""

from __future__ import annotations

from typing import Protocol

from temporal_rag.models import AssertResult, Entity, Episode, FactAssertion, TemporalFact


class TemporalGraphStore(Protocol):
    """Persistence port for entities, episodes, and versioned facts.

    Read methods take ``known_at`` (transaction time) and, when the question
    is about the world rather than the record, ``valid_at`` (valid time).
    A fact is visible at ``known_at`` when it had been ingested and not yet
    superseded. It holds at ``valid_at`` when that instant falls inside its
    validity window.
    """

    def upsert_entity(self, name: str, entity_type: str) -> Entity: ...

    def get_entity(self, name: str) -> Entity | None: ...

    def list_entities(self) -> list[Entity]: ...

    def has_document(self, doc_id: str) -> bool: ...

    def add_episode(
        self,
        *,
        doc_id: str,
        chunk_index: int,
        text: str,
        observed_at: str,
        source: str,
        ingested_at: str,
        entity_names: tuple[str, ...] = (),
        embedding: tuple[float, ...] | None = None,
    ) -> Episode: ...

    def list_episodes(self, known_at: str | None = None) -> list[Episode]: ...

    def assert_fact(self, assertion: FactAssertion) -> AssertResult: ...

    def beliefs(
        self,
        *,
        known_at: str,
        subject: str | None = None,
        predicate: str | None = None,
    ) -> list[TemporalFact]: ...

    def visible_facts(
        self,
        *,
        valid_at: str,
        known_at: str,
        subject: str | None = None,
        predicate: str | None = None,
        entity: str | None = None,
    ) -> list[TemporalFact]: ...

    def audit_facts(self, *, entity: str, known_at: str | None = None) -> list[TemporalFact]: ...

    def counts(self) -> dict[str, int]: ...
