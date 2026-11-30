"""Temporal hybrid retrieval.

Graph traversal supplies facts that hold at ``as_of`` under knowledge as of
``known_at``. Episode retrieval mixes hashing-trick cosine, BM25, and
time decay, and it hides documents the system had not ingested yet.
"""

from __future__ import annotations

from temporal_rag.models import QueryResult, RankedEpisode, RankedFact, TemporalFact
from temporal_rag.predicates import LITERAL_PREDICATES
from temporal_rag.retrieval.explain import build_timeline
from temporal_rag.retrieval.intent import detect_predicates, link_entities
from temporal_rag.retrieval.rank import bm25_scores, cosine, embed, time_decay, unit_scale
from temporal_rag.store.base import TemporalGraphStore


class TemporalRetriever:
    def __init__(self, store: TemporalGraphStore, *, hops: int = 2) -> None:
        self.store = store
        self.hops = hops

    def retrieve(
        self,
        question: str,
        *,
        as_of: str,
        known_at: str,
        limit: int = 8,
    ) -> QueryResult:
        predicates = detect_predicates(question)
        linked = link_entities(question, self.store.list_entities())
        neighborhood = self._neighborhood(
            [entity.name for entity in linked],
            as_of=as_of,
            known_at=known_at,
        )
        if not neighborhood:
            neighborhood = {
                fact.id: (fact, 1)
                for fact in self.store.visible_facts(valid_at=as_of, known_at=known_at)
            }
        ranked_facts = _rank_facts(neighborhood, predicates)[:limit]
        ranked_episodes = self._rank_episodes(
            question,
            as_of=as_of,
            known_at=known_at,
            entity_names=[entity.name for entity in linked],
            limit=min(limit, 5),
        )
        timelines = []
        seen: set[str] = set()
        for entity in linked:
            if entity.name in seen:
                continue
            seen.add(entity.name)
            timelines.append(build_timeline(self.store, entity.name, known_at))
        if not timelines:
            for ranked in ranked_facts[:2]:
                if ranked.fact.subject in seen:
                    continue
                seen.add(ranked.fact.subject)
                timelines.append(build_timeline(self.store, ranked.fact.subject, known_at))
        answer = _answer(ranked_facts, as_of, known_at)
        return QueryResult(
            question=question,
            as_of=as_of,
            known_at=known_at,
            answer=answer,
            facts=tuple(ranked_facts),
            episodes=tuple(ranked_episodes),
            timelines=tuple(timelines),
        )

    def _neighborhood(
        self,
        names: list[str],
        *,
        as_of: str,
        known_at: str,
    ) -> dict[str, tuple[TemporalFact, int]]:
        found: dict[str, tuple[TemporalFact, int]] = {}
        frontier = set(names)
        visited: set[str] = set()
        for hop in range(1, self.hops + 1):
            next_frontier: set[str] = set()
            for name in list(frontier):
                if name in visited:
                    continue
                visited.add(name)
                for fact in self.store.visible_facts(
                    valid_at=as_of, known_at=known_at, entity=name
                ):
                    found.setdefault(fact.id, (fact, hop))
                    other = fact.object if fact.subject == name else fact.subject
                    if fact.predicate in LITERAL_PREDICATES and other == fact.object:
                        continue
                    next_frontier.add(other)
            frontier = next_frontier - visited
            if not frontier:
                break
        return found

    def _rank_episodes(
        self,
        question: str,
        *,
        as_of: str,
        known_at: str,
        entity_names: list[str],
        limit: int,
    ) -> list[RankedEpisode]:
        episodes = self.store.list_episodes(known_at=known_at)
        if not episodes:
            return []
        query_vector = embed(question)
        semantic = [
            max(0.0, cosine(query_vector, episode.embedding or embed(episode.text)))
            for episode in episodes
        ]
        lexical = unit_scale(bm25_scores(question, [episode.text for episode in episodes]))
        decay = [time_decay(episode.observed_at, as_of) for episode in episodes]
        ranked: list[RankedEpisode] = []
        linked = {name.casefold() for name in entity_names}
        for episode, sem, lex, recency in zip(episodes, semantic, lexical, decay, strict=True):
            blend = 0.45 * sem + 0.35 * lex + 0.20 * recency
            if linked and any(name in episode.text.casefold() for name in linked):
                blend *= 1.15
            ranked.append(
                RankedEpisode(
                    episode=episode,
                    score=blend,
                    semantic=sem,
                    lexical=lex,
                    time_decay=recency,
                )
            )
        ranked.sort(key=lambda item: item.score, reverse=True)
        return ranked[:limit]


def _rank_facts(
    neighborhood: dict[str, tuple[TemporalFact, int]],
    predicates: set[str],
) -> list[RankedFact]:
    ranked: list[RankedFact] = []
    for fact, hop in neighborhood.values():
        hop_weight = 1.0 if hop == 1 else 0.7
        if predicates:
            predicate_weight = 2.4 if fact.predicate in predicates else 0.35
            reason = f"{hop}-hop"
            if fact.predicate in predicates:
                reason += ", predicate match"
        else:
            predicate_weight = 1.0
            reason = f"{hop}-hop"
        score = hop_weight * predicate_weight * fact.confidence
        ranked.append(RankedFact(fact=fact, score=score, hop=hop, reason=reason))
    ranked.sort(key=lambda item: (-item.score, item.fact.predicate, item.fact.valid_from))
    return ranked


def _answer(facts: list[RankedFact], as_of: str, known_at: str) -> str:
    if not facts:
        return f"No recorded facts hold on {as_of[:10]} under knowledge as of {known_at[:10]}."
    lead = _lead(facts[0].fact, as_of, known_at)
    lines = [lead, "Supporting record:"]
    for ranked in facts[:6]:
        fact = ranked.fact
        end = fact.valid_to[:10] if fact.valid_to else "present"
        lines.append(
            f"- {fact.subject} {fact.predicate.replace('_', ' ')} {fact.object} "
            f"[{fact.valid_from[:10]} → {end}; source {fact.source_doc_id}; "
            f"confidence {fact.confidence:.2f}; {ranked.reason}]"
        )
    return "\n".join(lines)


def _lead(fact: TemporalFact, as_of: str, known_at: str) -> str:
    prefix = f"As of {as_of[:10]}, according to beliefs recorded by {known_at[:10]}, "
    phrases = {
        "has_ceo": f"{fact.object} was CEO of {fact.subject}",
        "has_cto": f"{fact.object} was CTO of {fact.subject}",
        "has_chair": f"{fact.object} was chair of {fact.subject}",
        "has_founder": f"{fact.object} was founder of {fact.subject}",
        "founded": f"{fact.subject} founded {fact.object}",
        "headquartered_in": f"{fact.subject} was headquartered in {fact.object}",
        "has_price": f"the price of {fact.subject} was ${fact.object}",
        "has_status": f"{fact.subject} had status {fact.object}",
        "retention_days": f"{fact.subject} retained data for {fact.object} days",
        "latest_funding": f"{fact.subject}'s latest funding round was {fact.object}",
        "funded_by": f"{fact.subject} was funded by {fact.object}",
    }
    body = phrases.get(
        fact.predicate, f"{fact.subject} {fact.predicate.replace('_', ' ')} {fact.object}"
    )
    return prefix + body + "."
