"""Result fusion and reranking (no extra models or API calls).

1. Reciprocal Rank Fusion merges semantic and keyword lists (robust to their different
   score scales): ``score = Σ w / (k + position)``.
2. Rerank: blend normalised RRF with query-term coverage and a heading-match bonus.
3. Maximal Marginal Relevance picks the final set, penalising near-duplicate chunks
   (e.g. overlapping neighbours) so the context covers more distinct evidence.
"""

from __future__ import annotations

import re

from app.retrieval.search import Hit

_WORD_RE = re.compile(r"[a-z0-9]+")
_STOPWORDS = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "but", "by", "can", "do", "does", "did",
        "for", "from", "how", "i", "if", "in", "into", "is", "it", "its", "me", "my", "not",
        "of", "on", "or", "our", "so", "that", "the", "their", "them", "then", "there",
        "these", "they", "this", "to", "was", "we", "were", "what", "when", "where", "which",
        "who", "whom", "why", "will", "with", "you", "your", "about", "tell", "give", "list",
        "show", "explain", "please", "any", "all", "some",
    }
)  # fmt: skip


def terms(text: str) -> set[str]:
    """Content terms, crudely stemmed (prefix of 6) so 'leaves' ~ 'leave'."""
    return {w[:6] for w in _WORD_RE.findall(text.lower()) if w not in _STOPWORDS and len(w) > 1}


def rrf_fuse(
    semantic: list[Hit], keyword: list[Hit], k: int = 60, w_sem: float = 1.0, w_kw: float = 1.0
) -> list[Hit]:
    merged: dict[object, Hit] = {}
    for hit in semantic:
        merged[hit.chunk_id] = hit
    for hit in keyword:
        if hit.chunk_id in merged:
            existing = merged[hit.chunk_id]
            existing.keyword_rank = hit.keyword_rank
            existing.keyword_pos = hit.keyword_pos
        else:
            merged[hit.chunk_id] = hit
    for hit in merged.values():
        s = 0.0
        if hit.semantic_pos is not None:
            s += w_sem / (k + hit.semantic_pos)
        if hit.keyword_pos is not None:
            s += w_kw / (k + hit.keyword_pos)
        hit.signals["rrf"] = s
        hit.score = s
    return sorted(merged.values(), key=lambda h: (-h.score, str(h.chunk_id)))


def rerank(hits: list[Hit], query: str) -> list[Hit]:
    if not hits:
        return hits
    q = terms(query)
    top = max(h.signals.get("rrf", h.score) for h in hits) or 1.0
    for h in hits:
        body = terms(h.content)
        heading = terms(" ".join(h.heading_path) + " " + h.document_title)
        coverage = len(q & body) / len(q) if q else 0.0
        heading_bonus = len(q & heading) / len(q) if q else 0.0
        h.signals["coverage"] = coverage
        h.signals["heading"] = heading_bonus
        h.score = 0.65 * (h.signals.get("rrf", 0.0) / top) + 0.25 * coverage + 0.10 * heading_bonus
    return sorted(hits, key=lambda h: (-h.score, str(h.chunk_id)))


def _jaccard(a: set[str], b: set[str]) -> float:
    return len(a & b) / len(a | b) if a and b else 0.0


def mmr_select(hits: list[Hit], n: int, lam: float = 0.7) -> list[Hit]:
    """Greedy MMR over reranked hits using term-set Jaccard as the redundancy measure."""
    if not hits:
        return []
    top = max(h.score for h in hits) or 1.0
    pool = list(hits)
    sets = {h.chunk_id: terms(h.content) for h in pool}
    chosen: list[Hit] = []
    while pool and len(chosen) < n:

        def value(h: Hit) -> float:
            redundancy = max(
                (_jaccard(sets[h.chunk_id], sets[c.chunk_id]) for c in chosen), default=0.0
            )
            return lam * (h.score / top) - (1 - lam) * redundancy

        best = max(pool, key=lambda h: (value(h), -hits.index(h)))
        chosen.append(best)
        pool.remove(best)
    return chosen
