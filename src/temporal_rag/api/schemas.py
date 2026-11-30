"""HTTP request and response models."""

from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, Field, field_validator

from temporal_rag.clock import ensure_utc


class EpisodeIn(BaseModel):
    text: str = Field(min_length=1)
    observed_at: datetime
    source: str = "api"
    doc_id: str | None = None
    replay: bool = Field(
        default=False,
        description=(
            "When true, transaction time is the document timestamp. "
            "Use this to replay a historical corpus in order."
        ),
    )

    @field_validator("observed_at")
    @classmethod
    def _utc(cls, value: datetime) -> datetime:
        return ensure_utc(value)


class QueryIn(BaseModel):
    question: str = Field(min_length=1)
    as_of: datetime | None = Field(
        default=None,
        description="Valid time. What was true in the world at this instant?",
    )
    known_at: datetime | None = Field(
        default=None,
        description="Transaction time. What did the system believe at this instant?",
    )
    limit: int = Field(default=8, ge=1, le=50)

    @field_validator("as_of", "known_at")
    @classmethod
    def _utc(cls, value: datetime | None) -> datetime | None:
        if value is None:
            return None
        return ensure_utc(value)


class FactOut(BaseModel):
    id: str
    subject: str
    predicate: str
    object: str
    confidence: float
    source_doc_id: str
    valid_from: str
    valid_to: str | None = None
    ingested_at: str
    superseded_at: str | None = None
    extraction_method: str
    derived_from_id: str | None = None


class AssertionOut(BaseModel):
    action: str
    primary: FactOut | None = None
    superseded_ids: list[str]
    written: list[FactOut]


class EpisodeOut(BaseModel):
    id: str
    doc_id: str
    chunk_index: int
    text: str
    observed_at: str
    source: str
    ingested_at: str


class IngestOut(BaseModel):
    doc_id: str
    created: bool
    episodes: list[EpisodeOut]
    assertions: list[AssertionOut]
    warnings: list[str]


class FactHit(BaseModel):
    id: str
    subject: str
    predicate: str
    object: str
    confidence: float
    source_doc_id: str
    valid_from: str
    valid_to: str | None
    ingested_at: str
    score: float
    hop: int
    reason: str


class EpisodeHit(BaseModel):
    id: str
    doc_id: str
    text: str
    observed_at: str
    source: str
    score: float
    semantic: float
    lexical: float
    time_decay: float


class TimelineEntryOut(BaseModel):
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


class TimelineOut(BaseModel):
    entity: str
    entity_type: str | None
    known_at: str
    summary: str
    entries: list[TimelineEntryOut]


class QueryOut(BaseModel):
    question: str
    as_of: str
    known_at: str
    answer: str
    facts: list[FactHit]
    episodes: list[EpisodeHit]
    timelines: list[TimelineOut]


class EntityOut(BaseModel):
    id: str
    name: str
    entity_type: str
    aliases: list[str]


class GraphNode(BaseModel):
    id: str
    name: str
    entity_type: str


class GraphEdge(BaseModel):
    id: str
    source: str
    target: str
    predicate: str
    object: str
    confidence: float
    valid_from: str
    valid_to: str | None
    ingested_at: str
    source_doc_id: str


class SnapshotOut(BaseModel):
    as_of: str
    known_at: str
    nodes: list[GraphNode]
    edges: list[GraphEdge]


class HealthOut(BaseModel):
    status: str
    entities: int
    episodes: int
    facts: int
