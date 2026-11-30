"""Runtime configuration. Environment variables override defaults."""

from __future__ import annotations

from pathlib import Path

from pydantic import AliasChoices, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="TEMPORAL_RAG_",
        env_file=".env",
        extra="ignore",
        populate_by_name=True,
    )

    database_url: str = "sqlite:///./data/temporal_rag.db"
    seed_on_startup: bool = True
    seed_path: str = "data/sample_timeline.json"
    openai_api_key: str | None = Field(
        default=None,
        validation_alias=AliasChoices("OPENAI_API_KEY", "TEMPORAL_RAG_OPENAI_API_KEY"),
    )
    openai_model: str = Field(
        default="gpt-4o-mini",
        validation_alias=AliasChoices("OPENAI_MODEL", "TEMPORAL_RAG_OPENAI_MODEL"),
    )
    openai_base_url: str = Field(
        default="https://api.openai.com/v1",
        validation_alias=AliasChoices("OPENAI_BASE_URL", "TEMPORAL_RAG_OPENAI_BASE_URL"),
    )
    openai_timeout_seconds: float = 30.0


def resolve_seed_path(path: str) -> Path:
    candidate = Path(path)
    if candidate.is_file():
        return candidate
    packaged = Path(__file__).resolve().parents[2] / path
    if packaged.is_file():
        return packaged
    return candidate
