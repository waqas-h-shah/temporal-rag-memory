"""OpenAI-compatible structured extractor.

Used only when an API key is configured. The rule extractor remains the
offline path, and it is also the fallback if the remote call fails.
"""

from __future__ import annotations

import json
import logging
import re
from datetime import datetime
from typing import Any

import httpx

from temporal_rag.clock import ensure_utc, to_iso
from temporal_rag.models import ExtractedFact

logger = logging.getLogger(__name__)

_SYSTEM = """You extract bi-temporal facts from a business document.
Return a JSON object with a single key "facts", a list of objects:
{
  "subject": string,
  "predicate": string,
  "object": string,
  "confidence": number between 0 and 1,
  "valid_from": ISO date or null,
  "valid_to": ISO date or null
}
Prefer these predicates when they fit: founded, has_founder, has_ceo, has_cto,
has_chair, headquartered_in, has_price, has_status, retention_days,
latest_funding, funded_by.
valid_from / valid_to are real-world validity bounds, not the document date.
Use null valid_to when the fact is still open. Resolve quarters and month
names to calendar dates. Do not invent facts that the text does not support.
"""


class ExtractorError(RuntimeError):
    """The structured extractor could not produce facts."""


class OpenAIFactExtractor:
    def __init__(
        self,
        api_key: str,
        model: str = "gpt-4o-mini",
        base_url: str = "https://api.openai.com/v1",
        timeout: float = 30.0,
        client: httpx.Client | None = None,
    ) -> None:
        self.api_key = api_key
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self._client = client

    def extract(self, text: str, *, observed_at: datetime, doc_id: str) -> list[ExtractedFact]:
        observed_at = ensure_utc(observed_at)
        user = f"Document id: {doc_id}\nDocument timestamp: {to_iso(observed_at)}\n\n{text}"
        payload = {
            "model": self.model,
            "temperature": 0,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": _SYSTEM},
                {"role": "user", "content": user},
            ],
        }
        try:
            body = self._post(payload)
        except (httpx.HTTPError, KeyError, IndexError, TypeError) as exc:
            raise ExtractorError("OpenAI fact extraction failed") from exc
        try:
            return parse_fact_payload(body, observed_at=observed_at)
        except (ValueError, KeyError, TypeError) as exc:
            raise ExtractorError("OpenAI fact payload was not usable") from exc

    def _post(self, payload: dict[str, Any]) -> dict[str, Any]:
        if self._client is not None:
            response = self._client.post(
                f"{self.base_url}/chat/completions",
                json=payload,
                headers={"Authorization": f"Bearer {self.api_key}"},
            )
            response.raise_for_status()
            return response.json()
        with httpx.Client(timeout=self.timeout) as client:
            response = client.post(
                f"{self.base_url}/chat/completions",
                json=payload,
                headers={"Authorization": f"Bearer {self.api_key}"},
            )
            response.raise_for_status()
            return response.json()


class FallbackExtractor:
    """Try the remote extractor, then the deterministic one."""

    def __init__(self, primary: OpenAIFactExtractor, secondary: Any) -> None:
        self.primary = primary
        self.secondary = secondary

    def extract(self, text: str, *, observed_at: datetime, doc_id: str) -> list[ExtractedFact]:
        try:
            return self.primary.extract(text, observed_at=observed_at, doc_id=doc_id)
        except ExtractorError:
            logger.warning("Structured extractor failed; using rule extractor")
            return self.secondary.extract(text, observed_at=observed_at, doc_id=doc_id)


def parse_fact_payload(body: dict[str, Any], *, observed_at: datetime) -> list[ExtractedFact]:
    content = body["choices"][0]["message"]["content"]
    data = json.loads(_strip_fence(content))
    facts: list[ExtractedFact] = []
    for raw in data.get("facts", []):
        subject = str(raw["subject"]).strip()
        predicate = _normalize_predicate(str(raw["predicate"]))
        obj = str(raw["object"]).strip()
        if not subject or not predicate or not obj:
            continue
        confidence = min(1.0, max(0.0, float(raw.get("confidence", 0.7))))
        valid_from = _coerce_bound(raw.get("valid_from"))
        valid_to = _coerce_bound(raw.get("valid_to"))
        if valid_from is None and valid_to is None:
            valid_from = to_iso(observed_at)
        facts.append(
            ExtractedFact(
                subject=subject,
                predicate=predicate,
                object=obj,
                confidence=confidence,
                valid_from=valid_from,
                valid_to=valid_to,
                valid_from_explicit=raw.get("valid_from") not in (None, ""),
                valid_to_explicit=raw.get("valid_to") not in (None, ""),
            )
        )
    return facts


def _strip_fence(content: str) -> str:
    text = content.strip()
    fenced = re.search(r"```(?:json)?\s*(.+?)```", text, re.DOTALL)
    if fenced:
        return fenced.group(1).strip()
    return text


def _normalize_predicate(value: str) -> str:
    token = value.strip().lower().replace(" ", "_").replace("-", "_")
    aliases = {
        "ceo": "has_ceo",
        "cto": "has_cto",
        "chair": "has_chair",
        "headquarters": "headquartered_in",
        "hq": "headquartered_in",
        "price": "has_price",
        "status": "has_status",
        "retention": "retention_days",
        "funding": "latest_funding",
        "investor": "funded_by",
        "founder": "has_founder",
    }
    return aliases.get(token, token)


def _coerce_bound(value: Any) -> str | None:
    if value in (None, "", "null"):
        return None
    text = str(value).strip()
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}", text):
        text = f"{text}T00:00:00+00:00"
    if text.endswith("Z"):
        text = f"{text[:-1]}+00:00"
    parsed = ensure_utc(datetime.fromisoformat(text))
    return to_iso(parsed)


def build_extractor(settings: Any) -> Any:
    from temporal_rag.extraction.rules import RuleBasedExtractor

    rules = RuleBasedExtractor()
    key = (getattr(settings, "openai_api_key", None) or "").strip()
    if not key:
        return rules
    primary = OpenAIFactExtractor(
        api_key=key,
        model=settings.openai_model,
        base_url=settings.openai_base_url,
        timeout=settings.openai_timeout_seconds,
    )
    return FallbackExtractor(primary, rules)
