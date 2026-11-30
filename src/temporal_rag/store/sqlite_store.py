"""SQLite temporal graph store.

Queries are predicates over indexed valid-time and transaction-time columns.
The conflict planner decides what to close and what to insert; this module
only persists that plan inside one transaction.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from uuid import uuid4

from sqlalchemy import Index, String, create_engine, func, or_, select
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, sessionmaker
from sqlalchemy.pool import StaticPool

from temporal_rag.errors import TemporalOrderError
from temporal_rag.models import AssertResult, Entity, Episode, FactAssertion, TemporalFact
from temporal_rag.store.intervals import plan_assertion


class Base(DeclarativeBase):
    pass


class EntityRow(Base):
    __tablename__ = "entities"

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    name: Mapped[str] = mapped_column(String(256), nullable=False)
    normalized_name: Mapped[str] = mapped_column(String(256), nullable=False, unique=True)
    entity_type: Mapped[str] = mapped_column(String(64), nullable=False)
    aliases_json: Mapped[str] = mapped_column(String, nullable=False, default="[]")
    created_at: Mapped[str] = mapped_column(String(40), nullable=False)


class EpisodeRow(Base):
    __tablename__ = "episodes"
    __table_args__ = (
        Index("ix_episodes_doc", "doc_id"),
        Index("ix_episodes_observed", "observed_at"),
        Index("ix_episodes_ingested", "ingested_at"),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    doc_id: Mapped[str] = mapped_column(String(128), nullable=False)
    chunk_index: Mapped[int] = mapped_column(nullable=False)
    text: Mapped[str] = mapped_column(String, nullable=False)
    observed_at: Mapped[str] = mapped_column(String(40), nullable=False)
    source: Mapped[str] = mapped_column(String(128), nullable=False)
    ingested_at: Mapped[str] = mapped_column(String(40), nullable=False)
    entity_names_json: Mapped[str] = mapped_column(String, nullable=False, default="[]")
    embedding_json: Mapped[str | None] = mapped_column(String)


class FactRow(Base):
    __tablename__ = "facts"
    __table_args__ = (
        Index("ix_facts_subject_predicate", "subject", "predicate"),
        Index("ix_facts_valid_from", "valid_from"),
        Index("ix_facts_ingested", "ingested_at"),
        Index("ix_facts_superseded", "superseded_at"),
        Index("ix_facts_object", "object_value"),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    subject: Mapped[str] = mapped_column(String(256), nullable=False)
    predicate: Mapped[str] = mapped_column(String(128), nullable=False)
    object_value: Mapped[str] = mapped_column(String(512), nullable=False)
    confidence: Mapped[float] = mapped_column(nullable=False)
    source_doc_id: Mapped[str] = mapped_column(String(128), nullable=False)
    valid_from: Mapped[str] = mapped_column(String(40), nullable=False)
    valid_to: Mapped[str | None] = mapped_column(String(40))
    ingested_at: Mapped[str] = mapped_column(String(40), nullable=False)
    superseded_at: Mapped[str | None] = mapped_column(String(40))
    extraction_method: Mapped[str] = mapped_column(String(64), nullable=False, default="unknown")
    derived_from_id: Mapped[str | None] = mapped_column(String(36))
    functional: Mapped[bool] = mapped_column(nullable=False, default=True)


def _prepare_sqlite_url(url: str) -> str:
    if not url.startswith("sqlite:///"):
        return url
    path = url.removeprefix("sqlite:///")
    if path and path != ":memory:":
        Path(path).parent.mkdir(parents=True, exist_ok=True)
    return url


class SqliteTemporalStore:
    """SQLAlchemy-backed store. ``sqlite:///:memory:`` uses a static pool so
    FastAPI worker threads share the same in-memory database.
    """

    def __init__(self, url: str = "sqlite:///./data/temporal_rag.db") -> None:
        url = _prepare_sqlite_url(url)
        kwargs: dict = {"future": True}
        if url.startswith("sqlite"):
            kwargs["connect_args"] = {"check_same_thread": False}
            if url in {"sqlite://", "sqlite:///:memory:"} or url.endswith(":memory:"):
                kwargs["poolclass"] = StaticPool
        self.engine = create_engine(url, **kwargs)
        Base.metadata.create_all(self.engine)
        self._session_factory = sessionmaker(bind=self.engine, expire_on_commit=False)

    @contextmanager
    def _session(self) -> Iterator[Session]:
        session = self._session_factory()
        try:
            yield session
            session.commit()
        except Exception:
            session.rollback()
            raise
        finally:
            session.close()

    def upsert_entity(self, name: str, entity_type: str) -> Entity:
        clean = " ".join(name.split())
        if not clean:
            raise ValueError("Entity name is empty")
        normalized = clean.casefold()
        with self._session() as session:
            row = session.scalar(select(EntityRow).where(EntityRow.normalized_name == normalized))
            if row is None:
                row = self._entity_by_alias(session, normalized)
            if row is None:
                row = EntityRow(
                    id=str(uuid4()),
                    name=clean,
                    normalized_name=normalized,
                    entity_type=entity_type or "other",
                    aliases_json="[]",
                    created_at=_stamp(),
                )
                session.add(row)
                session.flush()
            elif row.entity_type == "other" and entity_type and entity_type != "other":
                row.entity_type = entity_type
            return _entity(row)

    def get_entity(self, name: str) -> Entity | None:
        normalized = " ".join(name.split()).casefold()
        with self._session() as session:
            row = session.scalar(select(EntityRow).where(EntityRow.normalized_name == normalized))
            if row is None:
                row = self._entity_by_alias(session, normalized)
            return _entity(row) if row is not None else None

    def list_entities(self) -> list[Entity]:
        with self._session() as session:
            rows = session.scalars(select(EntityRow).order_by(EntityRow.name)).all()
            return [_entity(row) for row in rows]

    def has_document(self, doc_id: str) -> bool:
        with self._session() as session:
            row = session.scalar(select(EpisodeRow.id).where(EpisodeRow.doc_id == doc_id))
            return row is not None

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
    ) -> Episode:
        row = EpisodeRow(
            id=str(uuid4()),
            doc_id=doc_id,
            chunk_index=chunk_index,
            text=text,
            observed_at=observed_at,
            source=source,
            ingested_at=ingested_at,
            entity_names_json=json.dumps(list(entity_names)),
            embedding_json=json.dumps(list(embedding)) if embedding is not None else None,
        )
        with self._session() as session:
            session.add(row)
            session.flush()
            return _episode(row)

    def list_episodes(self, known_at: str | None = None) -> list[Episode]:
        with self._session() as session:
            stmt = select(EpisodeRow).order_by(EpisodeRow.observed_at, EpisodeRow.chunk_index)
            if known_at is not None:
                stmt = stmt.where(EpisodeRow.ingested_at <= known_at)
            return [_episode(row) for row in session.scalars(stmt).all()]

    def assert_fact(self, assertion: FactAssertion) -> AssertResult:
        with self._session() as session:
            rows = session.scalars(
                select(FactRow).where(
                    FactRow.subject == assertion.subject,
                    FactRow.predicate == assertion.predicate,
                    FactRow.superseded_at.is_(None),
                )
            ).all()
            current = [_fact(row) for row in rows]
            plan = plan_assertion(current, assertion)
            if plan.noop:
                return AssertResult(action="noop", primary=None, written=(), superseded=())

            superseded: list[TemporalFact] = []
            by_id = {row.id: row for row in rows}
            for fact_id in plan.supersede_ids:
                existing = by_id[fact_id]
                if assertion.ingested_at < existing.ingested_at:
                    raise TemporalOrderError(
                        f"Cannot supersede fact {fact_id} ingested at {existing.ingested_at} "
                        f"with a belief ingested at {assertion.ingested_at}"
                    )
            for fact_id in plan.supersede_ids:
                row = by_id[fact_id]
                row.superseded_at = assertion.ingested_at
                superseded.append(_fact(row))

            written: list[TemporalFact] = []
            for insert in plan.inserts:
                row = FactRow(
                    id=str(uuid4()),
                    subject=insert.subject,
                    predicate=insert.predicate,
                    object_value=insert.object,
                    confidence=insert.confidence,
                    source_doc_id=insert.source_doc_id,
                    valid_from=insert.valid_from,
                    valid_to=insert.valid_to,
                    ingested_at=insert.ingested_at,
                    superseded_at=None,
                    extraction_method=insert.extraction_method,
                    derived_from_id=insert.derived_from_id,
                    functional=insert.functional,
                )
                session.add(row)
                session.flush()
                written.append(_fact(row))

            primary = next(
                (fact for fact in written if fact.extraction_method != "interval_residual"),
                written[0] if written else None,
            )
            action = "merged" if plan.supersede_ids else "inserted"
            return AssertResult(
                action=action,
                primary=primary,
                written=tuple(written),
                superseded=tuple(superseded),
            )

    def beliefs(
        self,
        *,
        known_at: str,
        subject: str | None = None,
        predicate: str | None = None,
    ) -> list[TemporalFact]:
        with self._session() as session:
            stmt = self._visible_stmt(known_at)
            if subject is not None:
                stmt = stmt.where(FactRow.subject == subject)
            if predicate is not None:
                stmt = stmt.where(FactRow.predicate == predicate)
            stmt = stmt.order_by(FactRow.valid_from, FactRow.predicate)
            return [_fact(row) for row in session.scalars(stmt).all()]

    def visible_facts(
        self,
        *,
        valid_at: str,
        known_at: str,
        subject: str | None = None,
        predicate: str | None = None,
        entity: str | None = None,
    ) -> list[TemporalFact]:
        with self._session() as session:
            stmt = self._visible_stmt(known_at).where(
                FactRow.valid_from <= valid_at,
                or_(FactRow.valid_to.is_(None), FactRow.valid_to > valid_at),
            )
            if subject is not None:
                stmt = stmt.where(FactRow.subject == subject)
            if predicate is not None:
                stmt = stmt.where(FactRow.predicate == predicate)
            if entity is not None:
                stmt = stmt.where(or_(FactRow.subject == entity, FactRow.object_value == entity))
            stmt = stmt.order_by(FactRow.predicate, FactRow.valid_from)
            return [_fact(row) for row in session.scalars(stmt).all()]

    def audit_facts(self, *, entity: str, known_at: str | None = None) -> list[TemporalFact]:
        with self._session() as session:
            stmt = select(FactRow).where(
                or_(FactRow.subject == entity, FactRow.object_value == entity)
            )
            if known_at is not None:
                stmt = stmt.where(FactRow.ingested_at <= known_at)
            stmt = stmt.order_by(FactRow.predicate, FactRow.valid_from, FactRow.ingested_at)
            return [_fact(row) for row in session.scalars(stmt).all()]

    def counts(self) -> dict[str, int]:
        with self._session() as session:
            return {
                "entities": int(session.scalar(select(func.count()).select_from(EntityRow)) or 0),
                "episodes": int(session.scalar(select(func.count()).select_from(EpisodeRow)) or 0),
                "facts": int(session.scalar(select(func.count()).select_from(FactRow)) or 0),
            }

    def _visible_stmt(self, known_at: str):
        return select(FactRow).where(
            FactRow.ingested_at <= known_at,
            or_(FactRow.superseded_at.is_(None), FactRow.superseded_at > known_at),
        )

    def _entity_by_alias(self, session: Session, normalized: str) -> EntityRow | None:
        for row in session.scalars(select(EntityRow)).all():
            aliases = json.loads(row.aliases_json or "[]")
            if any(str(alias).casefold() == normalized for alias in aliases):
                return row
        return None


def _stamp() -> str:
    from datetime import UTC, datetime

    from temporal_rag.clock import to_iso

    return to_iso(datetime.now(UTC))


def _entity(row: EntityRow) -> Entity:
    aliases = tuple(json.loads(row.aliases_json or "[]"))
    return Entity(
        id=row.id,
        name=row.name,
        entity_type=row.entity_type,
        aliases=aliases,
        created_at=row.created_at,
    )


def _episode(row: EpisodeRow) -> Episode:
    embedding = None
    if row.embedding_json:
        embedding = tuple(json.loads(row.embedding_json))
    names = tuple(json.loads(row.entity_names_json or "[]"))
    return Episode(
        id=row.id,
        doc_id=row.doc_id,
        chunk_index=row.chunk_index,
        text=row.text,
        observed_at=row.observed_at,
        source=row.source,
        ingested_at=row.ingested_at,
        entity_names=names,
        embedding=embedding,
    )


def _fact(row: FactRow) -> TemporalFact:
    return TemporalFact(
        id=row.id,
        subject=row.subject,
        predicate=row.predicate,
        object=row.object_value,
        confidence=row.confidence,
        source_doc_id=row.source_doc_id,
        valid_from=row.valid_from,
        valid_to=row.valid_to,
        ingested_at=row.ingested_at,
        superseded_at=row.superseded_at,
        extraction_method=row.extraction_method,
        derived_from_id=row.derived_from_id,
        functional=row.functional,
    )
