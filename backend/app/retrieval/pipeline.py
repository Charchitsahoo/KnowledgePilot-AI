"""Hybrid retrieval: query embedding → semantic + keyword search → RRF → rerank → MMR.

Degrades gracefully: if the query can't be embedded (no key, quota, outage), keyword
search alone is used and the result is flagged ``degraded``.
"""

from __future__ import annotations

import logging
import uuid
from dataclasses import dataclass, field
from typing import Literal

from app.core.config import Settings
from app.db.pool import Pool, transaction
from app.embeddings.service import embed_query, vector_literal
from app.gemini.client import GeminiClient, GeminiError
from app.retrieval.fusion import mmr_select, rerank, rrf_fuse
from app.retrieval.search import Hit, keyword_search, semantic_search

logger = logging.getLogger(__name__)
Mode = Literal["hybrid", "semantic", "keyword"]


@dataclass
class RetrievalResult:
    hits: list[Hit]
    mode_used: Mode
    degraded: bool = False
    semantic_count: int = 0
    keyword_count: int = 0
    best_similarity: float | None = None
    notes: list[str] = field(default_factory=list)

    @property
    def has_evidence(self) -> bool:
        return bool(self.hits)


def retrieve(
    pool: Pool,
    settings: Settings,
    client: GeminiClient | None,
    user_id: uuid.UUID,
    query: str,
    *,
    mode: Mode = "hybrid",
    document_ids: list[uuid.UUID] | None = None,
    top_n: int | None = None,
    exclude_chunk_ids: set[uuid.UUID] | None = None,
) -> RetrievalResult:
    top_n = top_n or settings.rerank_top_n
    k = settings.retrieval_candidates
    notes: list[str] = []
    degraded = False

    vector: str | None = None
    if mode in ("hybrid", "semantic"):
        if client is None:
            degraded, notes = True, ["semantic search unavailable: embeddings not configured"]
        else:
            try:
                vector = vector_literal(embed_query(pool, settings, client, user_id, query))
            except GeminiError as exc:
                logger.warning("query embedding failed: %s", type(exc).__name__)
                degraded, notes = True, ["semantic search unavailable: query embedding failed"]

    semantic: list[Hit] = []
    keyword: list[Hit] = []
    with transaction(pool, settings.db_statement_timeout_ms) as conn:
        if vector is not None:
            semantic = semantic_search(
                conn, user_id, vector, k, document_ids, settings.hnsw_ef_search
            )
        if mode in ("hybrid", "keyword") or vector is None:
            keyword = keyword_search(conn, user_id, query, k, document_ids)

    if exclude_chunk_ids:
        semantic = [h for h in semantic if h.chunk_id not in exclude_chunk_ids]
        keyword = [h for h in keyword if h.chunk_id not in exclude_chunk_ids]

    best_similarity = max(
        (h.similarity for h in semantic if h.similarity is not None), default=None
    )
    # Evidence gate: weak semantic matches with no keyword support are not evidence.
    if not keyword and (
        best_similarity is None or best_similarity < settings.min_semantic_similarity
    ):
        semantic = []
        if best_similarity is not None:
            notes.append("no sufficiently similar content found")

    fused = rrf_fuse(
        semantic, keyword, settings.rrf_k, settings.semantic_weight, settings.keyword_weight
    )
    selected = mmr_select(rerank(fused, query), top_n, settings.mmr_lambda)
    used: Mode = "keyword" if vector is None else mode
    return RetrievalResult(
        hits=selected,
        mode_used=used,
        degraded=degraded,
        semantic_count=len(semantic),
        keyword_count=len(keyword),
        best_similarity=best_similarity,
        notes=notes,
    )
