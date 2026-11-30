"""Lexical and hashing-trick semantic scores.

Both rankers run in-process so retrieval tests do not need a model server.
At larger scale the same interface can sit on SQLite FTS5 and a vector index.
"""

from __future__ import annotations

import hashlib
import math
import re
from collections import Counter

_TOKEN = re.compile(r"[a-z0-9]+")
_STOP = frozenset(
    "a an the of is was as on to and for in by or at from with that this be were are".split()
)


def tokenize(text: str) -> list[str]:
    return [token for token in _TOKEN.findall(text.casefold()) if token not in _STOP]


def embed(text: str, dims: int = 256) -> tuple[float, ...]:
    """Signed feature hashing. The vector is L2-normalized for cosine search."""
    vector = [0.0] * dims
    tokens = tokenize(text)
    if not tokens:
        return tuple(vector)
    for token in tokens:
        digest = hashlib.blake2b(token.encode(), digest_size=8).digest()
        index = int.from_bytes(digest[:4], "little") % dims
        sign = 1.0 if digest[4] % 2 == 0 else -1.0
        vector[index] += sign
    norm = math.sqrt(sum(value * value for value in vector))
    if norm == 0:
        return tuple(vector)
    return tuple(value / norm for value in vector)


def cosine(left: tuple[float, ...] | None, right: tuple[float, ...] | None) -> float:
    if not left or not right:
        return 0.0
    return float(sum(a * b for a, b in zip(left, right, strict=False)))


def bm25_scores(
    query: str, documents: list[str], *, k1: float = 1.5, b: float = 0.75
) -> list[float]:
    """Okapi BM25 over a small in-memory corpus."""
    tokenized = [tokenize(document) for document in documents]
    query_terms = tokenize(query)
    if not tokenized or not query_terms:
        return [0.0 for _ in documents]
    total = len(tokenized)
    average = sum(len(tokens) for tokens in tokenized) / total
    document_frequency: Counter[str] = Counter()
    for tokens in tokenized:
        document_frequency.update(set(tokens))
    scores: list[float] = []
    for tokens in tokenized:
        frequency = Counter(tokens)
        length = len(tokens) or 1
        score = 0.0
        for term in query_terms:
            df = document_frequency.get(term, 0)
            if df == 0:
                continue
            idf = math.log(1.0 + (total - df + 0.5) / (df + 0.5))
            tf = frequency[term]
            denom = tf + k1 * (1 - b + b * length / average)
            score += idf * (tf * (k1 + 1)) / denom
        scores.append(score)
    return scores


def time_decay(observed_at: str, as_of: str, *, half_life_days: float = 365.0) -> float:
    """Exponential decay on the absolute distance between evidence and valid time."""
    from temporal_rag.clock import from_iso

    delta_days = abs((from_iso(observed_at) - from_iso(as_of)).total_seconds()) / 86400.0
    if half_life_days <= 0:
        return 1.0
    return math.exp(-math.log(2) * delta_days / half_life_days)


def unit_scale(values: list[float]) -> list[float]:
    peak = max(values) if values else 0.0
    if peak <= 0:
        return [0.0 for _ in values]
    return [value / peak for value in values]
