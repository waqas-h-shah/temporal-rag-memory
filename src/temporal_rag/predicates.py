"""Controlled vocabulary shared by extraction, retrieval, and explanations."""

from __future__ import annotations

# Predicates whose object is a literal value rather than an entity.
LITERAL_PREDICATES = frozenset(
    {
        "has_price",
        "has_status",
        "retention_days",
        "latest_funding",
    }
)

SUBJECT_TYPE = {
    "founded": "person",
    "has_founder": "organization",
    "has_ceo": "organization",
    "has_cto": "organization",
    "has_chair": "organization",
    "headquartered_in": "organization",
    "has_price": "product",
    "has_status": "product",
    "retention_days": "organization",
    "latest_funding": "organization",
    "funded_by": "organization",
}

OBJECT_KIND = {
    "founded": "entity:organization",
    "has_founder": "entity:person",
    "has_ceo": "entity:person",
    "has_cto": "entity:person",
    "has_chair": "entity:person",
    "headquartered_in": "entity:place",
    "funded_by": "entity:organization",
    "has_price": "literal",
    "has_status": "literal",
    "retention_days": "literal",
    "latest_funding": "literal",
}

PREDICATE_PHRASE = {
    "has_ceo": "CEO",
    "has_cto": "CTO",
    "has_chair": "chair",
    "has_founder": "founder",
    "headquartered_in": "headquarters",
    "has_price": "price",
    "has_status": "status",
    "retention_days": "data retention",
    "latest_funding": "funding round",
    "funded_by": "lead investor",
    "founded": "founded",
}
