"""FastAPI endpoints, including the seeded bi-temporal query."""

from __future__ import annotations

from fastapi.testclient import TestClient


def test_health_and_demo(client: TestClient) -> None:
    health = client.get("/health")
    assert health.status_code == 200
    body = health.json()
    assert body["status"] == "ok"
    assert body["episodes"] == 10
    assert body["facts"] > body["episodes"]
    demo = client.get("/")
    assert demo.status_code == 200
    assert "text/html" in demo.headers["content-type"]
    assert "known_at" in demo.text
    assert "Valid time" in demo.text


def test_timeline_query_and_snapshot(client: TestClient) -> None:
    early = client.post(
        "/query",
        json={
            "question": "Who is the CEO of Northwind Analytics?",
            "as_of": "2025-02-20T00:00:00Z",
            "known_at": "2025-06-01T00:00:00Z",
        },
    )
    assert early.status_code == 200
    assert "Maya Chen" in early.json()["answer"]

    current = client.post(
        "/query",
        json={
            "question": "Who is the CEO of Northwind Analytics?",
            "as_of": "2025-02-20T00:00:00Z",
            "known_at": "2026-05-01T00:00:00Z",
        },
    )
    assert "Priya Shah" in current.json()["answer"]
    summary = current.json()["timelines"][0]["summary"]
    assert "corrected on 2026-04-12" in summary

    timeline = client.get(
        "/entities/Northwind Analytics/timeline",
        params={"known_at": "2026-05-01T00:00:00Z"},
    )
    assert timeline.status_code == 200
    payload = timeline.json()
    assert any(entry["superseded_at"] for entry in payload["entries"])
    assert any(
        entry["believed"] and entry["object"] == "Priya Shah" for entry in payload["entries"]
    )

    missing = client.get("/entities/Not%20A%20Person/timeline")
    assert missing.status_code == 404

    snapshot = client.get(
        "/graph/snapshot",
        params={"as_of": "2024-08-01T00:00:00Z", "known_at": "2026-11-30T00:00:00Z"},
    )
    assert snapshot.status_code == 200
    predicates = {edge["predicate"] for edge in snapshot.json()["edges"]}
    assert "has_ceo" in predicates
    assert "has_cto" not in predicates
    assert "has_price" in predicates
    prices = [
        edge["object"] for edge in snapshot.json()["edges"] if edge["predicate"] == "has_price"
    ]
    assert prices == ["0"]


def test_post_episode_supersedes_and_is_idempotent(client: TestClient) -> None:
    created = client.post(
        "/episodes",
        json={
            "doc_id": "api-price",
            "observed_at": "2026-07-01T00:00:00Z",
            "source": "api",
            "replay": True,
            "text": "Starting July 1, 2026, the price of Lumen is $120.",
        },
    )
    assert created.status_code == 200
    body = created.json()
    assert body["created"] is True
    assertion = next(
        item for item in body["assertions"] if item["primary"]["predicate"] == "has_price"
    )
    assert assertion["action"] == "merged"
    assert assertion["primary"]["object"] == "120"
    assert assertion["superseded_ids"]

    query = client.post(
        "/query",
        json={
            "question": "What is the price of Lumen?",
            "as_of": "2026-08-01T00:00:00Z",
            "known_at": "2026-08-01T00:00:00Z",
        },
    )
    assert "120" in query.json()["answer"]

    again = client.post(
        "/episodes",
        json={
            "doc_id": "api-price",
            "observed_at": "2026-07-01T00:00:00Z",
            "replay": True,
            "text": "Starting July 1, 2026, the price of Lumen is $120.",
        },
    )
    assert again.json()["created"] is False

    empty = client.post(
        "/episodes",
        json={"observed_at": "2026-07-02T00:00:00Z", "text": "No structured claim is present."},
    )
    assert empty.status_code == 200
    assert empty.json()["warnings"]

    invalid = client.post("/episodes", json={"observed_at": "2026-07-02T00:00:00Z", "text": ""})
    assert invalid.status_code == 422
