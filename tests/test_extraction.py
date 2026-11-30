"""Rule extractor, including the offline date phrases."""

from __future__ import annotations

from datetime import UTC, datetime

from temporal_rag.extraction.openai_extractor import (
    FallbackExtractor,
    OpenAIFactExtractor,
    parse_fact_payload,
)
from temporal_rag.extraction.rules import RuleBasedExtractor, chunk_text

OBSERVED = datetime(2025, 10, 1, tzinfo=UTC)


def test_role_price_and_relative_bounds() -> None:
    text = (
        "As of Q2 2025, the price of Lumen is $79. "
        "Starting March 2026, Alex Okonkwo serves as CTO of Northwind Analytics. "
        "Until Jan 2026, the data retention policy of Northwind Analytics is 90 days."
    )
    facts = RuleBasedExtractor().extract(text, observed_at=OBSERVED, doc_id="doc")
    by_predicate = {fact.predicate: fact for fact in facts}
    assert by_predicate["has_price"].object == "79"
    assert by_predicate["has_price"].valid_from.startswith("2025-04-01")
    assert by_predicate["has_price"].valid_to is None
    assert by_predicate["has_cto"].object == "Alex Okonkwo"
    assert by_predicate["has_cto"].subject == "Northwind Analytics"
    assert by_predicate["has_cto"].valid_from.startswith("2026-03-01")
    assert by_predicate["retention_days"].object == "90"
    assert by_predicate["retention_days"].valid_to.startswith("2026-01-01")
    assert by_predicate["retention_days"].valid_from is None


def test_founding_emits_both_directions() -> None:
    text = "On January 15, 2024, Maya Chen founded Northwind Analytics."
    facts = RuleBasedExtractor().extract(
        text,
        observed_at=datetime(2024, 1, 15, tzinfo=UTC),
        doc_id="founding",
    )
    pairs = {(fact.predicate, fact.subject, fact.object) for fact in facts}
    assert ("founded", "Maya Chen", "Northwind Analytics") in pairs
    assert ("has_founder", "Northwind Analytics", "Maya Chen") in pairs


def test_chunks_pack_sentences() -> None:
    text = " ".join(f"Sentence {index} is long enough to wrap." for index in range(40))
    chunks = chunk_text(text, size=120)
    assert len(chunks) > 1
    assert "".join(chunks).replace(" ", "") == text.replace(" ", "")


def test_openai_payload_parser() -> None:
    payload = {
        "choices": [
            {
                "message": {
                    "content": """```json
                    {"facts":[{
                      "subject":"Northwind Analytics",
                      "predicate":"ceo",
                      "object":"Priya Shah",
                      "confidence":0.91,
                      "valid_from":"2025-02-15",
                      "valid_to":null
                    }]}
                    ```"""
                }
            }
        ]
    }
    facts = parse_fact_payload(payload, observed_at=OBSERVED)
    assert len(facts) == 1
    assert facts[0].predicate == "has_ceo"
    assert facts[0].valid_from.startswith("2025-02-15")
    assert facts[0].valid_to is None
    assert facts[0].confidence == 0.91


def test_fallback_uses_rules_when_remote_fails() -> None:
    class Boom(OpenAIFactExtractor):
        def extract(self, text, *, observed_at, doc_id):
            from temporal_rag.extraction.openai_extractor import ExtractorError

            raise ExtractorError("down")

    extractor = FallbackExtractor(Boom("test-key"), RuleBasedExtractor())
    facts = extractor.extract(
        "Starting June 1, 2024, Maya Chen serves as CEO of Northwind Analytics.",
        observed_at=datetime(2024, 6, 1, tzinfo=UTC),
        doc_id="ceo",
    )
    assert facts[0].predicate == "has_ceo"
    assert facts[0].object == "Maya Chen"
