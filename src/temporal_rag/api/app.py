"""FastAPI service for ingestion, bi-temporal query, and the timeline demo."""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, JSONResponse

from temporal_rag.api.schemas import (
    AssertionOut,
    EntityOut,
    EpisodeHit,
    EpisodeIn,
    EpisodeOut,
    FactHit,
    FactOut,
    GraphEdge,
    GraphNode,
    HealthOut,
    IngestOut,
    QueryIn,
    QueryOut,
    SnapshotOut,
    TimelineEntryOut,
    TimelineOut,
)
from temporal_rag.clock import ensure_utc
from temporal_rag.config import Settings, resolve_seed_path
from temporal_rag.errors import InvalidInterval, TemporalOrderError
from temporal_rag.extraction.openai_extractor import build_extractor
from temporal_rag.models import AssertResult, TemporalFact
from temporal_rag.seed import load_seed
from temporal_rag.service import KnowledgeService
from temporal_rag.store.sqlite_store import SqliteTemporalStore

logger = logging.getLogger(__name__)
_DEMO = Path(__file__).with_name("demo.html")


def create_app(settings: Settings | None = None) -> FastAPI:
    application = FastAPI(
        title="Temporal RAG",
        summary="Bi-temporal knowledge graph and temporal retrieval",
        version="0.1.0",
        lifespan=_lifespan,
    )
    application.state.settings = settings or Settings()

    @application.exception_handler(TemporalOrderError)
    async def _order_error(_request: Request, exc: TemporalOrderError) -> JSONResponse:
        return JSONResponse(status_code=409, content={"detail": str(exc)})

    @application.exception_handler(InvalidInterval)
    async def _interval_error(_request: Request, exc: InvalidInterval) -> JSONResponse:
        return JSONResponse(status_code=422, content={"detail": str(exc)})

    @application.get("/health", response_model=HealthOut)
    def health(request: Request) -> HealthOut:
        counts = _service(request).store.counts()
        return HealthOut(status="ok", **counts)

    @application.get("/", include_in_schema=False)
    def demo() -> FileResponse:
        return FileResponse(_DEMO)

    @application.get("/entities", response_model=list[EntityOut])
    def entities(request: Request) -> list[EntityOut]:
        return [
            EntityOut(
                id=entity.id,
                name=entity.name,
                entity_type=entity.entity_type,
                aliases=list(entity.aliases),
            )
            for entity in _service(request).store.list_entities()
        ]

    @application.post("/episodes", response_model=IngestOut)
    def ingest(body: EpisodeIn, request: Request) -> IngestOut:
        result = _service(request).ingest(
            text=body.text,
            observed_at=body.observed_at,
            source=body.source,
            doc_id=body.doc_id,
            replay=body.replay,
        )
        return IngestOut(
            doc_id=result.doc_id,
            created=result.created,
            episodes=[
                EpisodeOut(
                    id=episode.id,
                    doc_id=episode.doc_id,
                    chunk_index=episode.chunk_index,
                    text=episode.text,
                    observed_at=episode.observed_at,
                    source=episode.source,
                    ingested_at=episode.ingested_at,
                )
                for episode in result.episodes
            ],
            assertions=[_assertion_out(item) for item in result.assertions],
            warnings=list(result.warnings),
        )

    @application.get("/entities/{name}/timeline", response_model=TimelineOut)
    def timeline(
        name: str,
        request: Request,
        known_at: datetime | None = Query(default=None),
    ) -> TimelineOut:
        service = _service(request)
        parsed = ensure_utc(known_at) if known_at is not None else None
        view = service.timeline(name, known_at=parsed)
        if view is None:
            raise HTTPException(status_code=404, detail=f"Unknown entity: {name}")
        cutoff = (
            parsed.isoformat(timespec="microseconds")
            if parsed is not None
            else ensure_utc(service.clock()).isoformat(timespec="microseconds")
        )
        return _timeline_out(view, cutoff)

    @application.post("/query", response_model=QueryOut)
    def query(body: QueryIn, request: Request) -> QueryOut:
        result = _service(request).query(
            body.question,
            as_of=body.as_of,
            known_at=body.known_at,
            limit=body.limit,
        )
        return QueryOut(
            question=result.question,
            as_of=result.as_of,
            known_at=result.known_at,
            answer=result.answer,
            facts=[
                FactHit(
                    id=hit.fact.id,
                    subject=hit.fact.subject,
                    predicate=hit.fact.predicate,
                    object=hit.fact.object,
                    confidence=hit.fact.confidence,
                    source_doc_id=hit.fact.source_doc_id,
                    valid_from=hit.fact.valid_from,
                    valid_to=hit.fact.valid_to,
                    ingested_at=hit.fact.ingested_at,
                    score=hit.score,
                    hop=hit.hop,
                    reason=hit.reason,
                )
                for hit in result.facts
            ],
            episodes=[
                EpisodeHit(
                    id=hit.episode.id,
                    doc_id=hit.episode.doc_id,
                    text=hit.episode.text,
                    observed_at=hit.episode.observed_at,
                    source=hit.episode.source,
                    score=hit.score,
                    semantic=hit.semantic,
                    lexical=hit.lexical,
                    time_decay=hit.time_decay,
                )
                for hit in result.episodes
            ],
            timelines=[_timeline_out(view, result.known_at) for view in result.timelines],
        )

    @application.get("/graph/snapshot", response_model=SnapshotOut)
    def snapshot(
        request: Request,
        as_of: datetime | None = Query(default=None),
        known_at: datetime | None = Query(default=None),
    ) -> SnapshotOut:
        payload = _service(request).snapshot(
            as_of=ensure_utc(as_of) if as_of is not None else None,
            known_at=ensure_utc(known_at) if known_at is not None else None,
        )
        return SnapshotOut(
            as_of=payload["as_of"],
            known_at=payload["known_at"],
            nodes=[GraphNode(**node) for node in payload["nodes"]],
            edges=[GraphEdge(**edge) for edge in payload["edges"]],
        )

    return application


def _service(request: Request) -> KnowledgeService:
    return request.app.state.service


@asynccontextmanager
async def _lifespan(app: FastAPI):
    settings: Settings = app.state.settings
    store = SqliteTemporalStore(settings.database_url)
    service = KnowledgeService(store, build_extractor(settings))
    app.state.store = store
    app.state.service = service
    if settings.seed_on_startup and store.counts()["episodes"] == 0:
        path = resolve_seed_path(settings.seed_path)
        if path.is_file():
            loaded = load_seed(service, path)
            logger.info("Seeded %s episodes from %s", loaded, path)
        else:
            logger.warning("Seed file not found at %s", path)
    yield


def _fact_out(fact: TemporalFact) -> FactOut:
    return FactOut(
        id=fact.id,
        subject=fact.subject,
        predicate=fact.predicate,
        object=fact.object,
        confidence=fact.confidence,
        source_doc_id=fact.source_doc_id,
        valid_from=fact.valid_from,
        valid_to=fact.valid_to,
        ingested_at=fact.ingested_at,
        superseded_at=fact.superseded_at,
        extraction_method=fact.extraction_method,
        derived_from_id=fact.derived_from_id,
    )


def _assertion_out(result: AssertResult) -> AssertionOut:
    return AssertionOut(
        action=result.action,
        primary=_fact_out(result.primary) if result.primary is not None else None,
        superseded_ids=[fact.id for fact in result.superseded],
        written=[_fact_out(fact) for fact in result.written],
    )


def _timeline_out(view, known_at: str) -> TimelineOut:
    return TimelineOut(
        entity=view.entity,
        entity_type=view.entity_type,
        known_at=known_at,
        summary=view.summary,
        entries=[
            TimelineEntryOut(
                fact_id=entry.fact_id,
                predicate=entry.predicate,
                subject=entry.subject,
                object=entry.object,
                valid_from=entry.valid_from,
                valid_to=entry.valid_to,
                ingested_at=entry.ingested_at,
                superseded_at=entry.superseded_at,
                believed=entry.believed,
                confidence=entry.confidence,
                source_doc_id=entry.source_doc_id,
                derived_from_id=entry.derived_from_id,
                note=entry.note,
            )
            for entry in view.entries
        ],
    )


def main() -> None:
    import uvicorn

    logging.basicConfig(level=logging.INFO)
    uvicorn.run("temporal_rag.api.app:app", host="0.0.0.0", port=8000, reload=False)


app = create_app()
