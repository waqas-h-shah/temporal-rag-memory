"""Load the sample company timeline in replay mode."""

from __future__ import annotations

import json
from pathlib import Path

from temporal_rag.clock import from_iso
from temporal_rag.service import KnowledgeService


def load_seed(service: KnowledgeService, path: str | Path) -> int:
    """Insert each episode once. Transaction time equals the document time."""
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    created = 0
    for episode in payload["episodes"]:
        result = service.ingest(
            text=episode["text"],
            observed_at=from_iso(episode["observed_at"]),
            source=episode.get("source", "seed"),
            doc_id=episode["doc_id"],
            replay=True,
        )
        if result.created:
            created += 1
    return created
