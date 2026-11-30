"""Bi-temporal domain model.

Valid time (``valid_from``, ``valid_to``) is when a fact held in the world.
Transaction time (``ingested_at``, ``superseded_at``) is when this system
recorded or retired that belief. Intervals are half-open: ``[valid_from, valid_to)``.
``valid_to is None`` and ``superseded_at is None`` mean the interval is still open.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class Entity(BaseModel):
    model_config = ConfigDict(frozen=True)

    id: str
    name: str
    entity_type: str
    aliases: tuple[str, ...] = ()
    created_at: str


class Episode(BaseModel):
    """A timestamped document chunk. Retrieval evidence, not a graph edge."""

    model_config = ConfigDict(frozen=True)

    id: str
    doc_id: str
    chunk_index: int
    text: str
    observed_at: str
    source: str
    ingested_at: str
    entity_names: tuple[str, ...] = ()
    embedding: tuple[float, ...] | None = None


class TemporalFact(BaseModel):
    """One versioned edge. Superseded rows stay in the store as the audit trail."""

    model_config = ConfigDict(frozen=True)

    id: str
    subject: str
    predicate: str
    object: str
    confidence: float = Field(ge=0.0, le=1.0)
    source_doc_id: str
    valid_from: str
    valid_to: str | None = None
    ingested_at: str
    superseded_at: str | None = None
    extraction_method: str = "unknown"
    derived_from_id: str | None = None
    functional: bool = True


class FactAssertion(BaseModel):
    """A candidate belief that has not been written yet."""

    model_config = ConfigDict(frozen=True)

    subject: str
    predicate: str
    object: str
    confidence: float = Field(ge=0.0, le=1.0)
    source_doc_id: str
    valid_from: str
    valid_to: str | None = None
    ingested_at: str
    extraction_method: str = "unknown"
    derived_from_id: str | None = None
    functional: bool = True


class AssertResult(BaseModel):
    model_config = ConfigDict(frozen=True)

    action: Literal["inserted", "merged", "noop"]
    primary: TemporalFact | None = None
    written: tuple[TemporalFact, ...] = ()
    superseded: tuple[TemporalFact, ...] = ()


class ExtractedFact(BaseModel):
    """Extractor output. Missing bounds are filled from the document timestamp."""

    model_config = ConfigDict(frozen=True)

    subject: str
    predicate: str
    object: str
    confidence: float = Field(default=0.8, ge=0.0, le=1.0)
    valid_from: str | None = None
    valid_to: str | None = None
    valid_from_explicit: bool = False
    valid_to_explicit: bool = False


class IngestResult(BaseModel):
    model_config = ConfigDict(frozen=True)

    doc_id: str
    created: bool
    episodes: tuple[Episode, ...] = ()
    assertions: tuple[AssertResult, ...] = ()
    warnings: tuple[str, ...] = ()


class RankedFact(BaseModel):
    model_config = ConfigDict(frozen=True)

    fact: TemporalFact
    score: float
    hop: int
    reason: str


class RankedEpisode(BaseModel):
    model_config = ConfigDict(frozen=True)

    episode: Episode
    score: float
    semantic: float
    lexical: float
    time_decay: float


class TimelineEntry(BaseModel):
    model_config = ConfigDict(frozen=True)

    fact_id: str
    predicate: str
    subject: str
    object: str
    valid_from: str
    valid_to: str | None
    ingested_at: str
    superseded_at: str | None
    believed: bool
    confidence: float
    source_doc_id: str
    derived_from_id: str | None = None
    note: str | None = None


class TimelineView(BaseModel):
    model_config = ConfigDict(frozen=True)

    entity: str
    entity_type: str | None
    summary: str
    entries: tuple[TimelineEntry, ...] = ()


class QueryResult(BaseModel):
    model_config = ConfigDict(frozen=True)

    question: str
    as_of: str
    known_at: str
    answer: str
    facts: tuple[RankedFact, ...] = ()
    episodes: tuple[RankedEpisode, ...] = ()
    timelines: tuple[TimelineView, ...] = ()
