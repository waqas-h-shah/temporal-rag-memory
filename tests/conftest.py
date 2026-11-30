"""Shared fixtures. The clock is frozen so 'current' queries do not depend on today."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from temporal_rag.api.app import create_app
from temporal_rag.config import Settings
from temporal_rag.extraction.rules import RuleBasedExtractor
from temporal_rag.seed import load_seed
from temporal_rag.service import KnowledgeService
from temporal_rag.store.sqlite_store import SqliteTemporalStore
from tests.helpers import FROZEN, SEED


@pytest.fixture
def store() -> SqliteTemporalStore:
    return SqliteTemporalStore("sqlite:///:memory:")


@pytest.fixture
def service(store: SqliteTemporalStore) -> KnowledgeService:
    return KnowledgeService(store, RuleBasedExtractor(), clock=lambda: FROZEN)


@pytest.fixture
def seeded(service: KnowledgeService) -> KnowledgeService:
    load_seed(service, SEED)
    return service


@pytest.fixture
def client(tmp_path: Path) -> TestClient:
    settings = Settings(
        database_url=f"sqlite:///{tmp_path / 'temporal.db'}",
        seed_on_startup=True,
        seed_path=str(SEED),
        openai_api_key=None,
    )
    application = create_app(settings)
    with TestClient(application) as test_client:
        yield test_client
