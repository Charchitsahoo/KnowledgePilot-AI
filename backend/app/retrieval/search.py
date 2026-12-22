"""User-scoped semantic (pgvector) and keyword (PostgreSQL full-text) search.

Every query filters on ``user_id`` first; an optional document filter narrows further.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field

from psycopg import Connection
from psycopg.rows import DictRow

_COLUMNS = (
    "ch.id, ch.document_id, ch.ordinal, ch.heading_path, ch.page_start, ch.page_end, "
    "ch.content, ch.token_count, d.title AS document_title, d.filename"
)
_JOIN = "FROM chunks ch JOIN documents d ON d.id = ch.document_id AND d.user_id = ch.user_id"


@dataclass
class Hit:
    chunk_id: uuid.UUID
    document_id: uuid.UUID
    ordinal: int
    heading_path: list[str]
    page_start: int | None
    page_end: int | None
    content: str
    token_count: int
    document_title: str
    filename: str
    similarity: float | None = None  # cosine similarity (semantic)
    keyword_rank: float | None = None  # ts_rank_cd (keyword)
    semantic_pos: int | None = None  # 1-based position in each result list
    keyword_pos: int | None = None
    score: float = 0.0
    signals: dict[str, float] = field(default_factory=dict)

    @staticmethod
    def from_row(row: DictRow) -> Hit:
        return Hit(
            chunk_id=row["id"],
            document_id=row["document_id"],
            ordinal=row["ordinal"],
            heading_path=list(row["heading_path"] or []),
            page_start=row["page_start"],
            page_end=row["page_end"],
            content=row["content"],
            token_count=row["token_count"],
            document_title=row["document_title"] or row["filename"],
            filename=row["filename"],
        )


def _doc_filter(document_ids: list[uuid.UUID] | None) -> tuple[str, list[object]]:
    if not document_ids:
        return "", []
    return " AND ch.document_id = ANY(%s)", [document_ids]


def semantic_search(
    conn: Connection[DictRow],
    user_id: uuid.UUID,
    query_vector: str,
    limit: int,
    document_ids: list[uuid.UUID] | None = None,
    ef_search: int = 100,
) -> list[Hit]:
    conn.execute("SELECT set_config('hnsw.ef_search', %s, true)", (str(ef_search),))
    where, params = _doc_filter(document_ids)
    rows = conn.execute(
        f"SELECT {_COLUMNS}, 1 - (ch.embedding <=> %s::vector) AS similarity {_JOIN} "  # noqa: S608
        f"WHERE ch.user_id = %s AND ch.embedding IS NOT NULL{where} "
        "ORDER BY ch.embedding <=> %s::vector LIMIT %s",
        [query_vector, user_id, *params, query_vector, limit],
    ).fetchall()
    hits = []
    for pos, row in enumerate(rows, start=1):
        hit = Hit.from_row(row)
        hit.similarity = float(row["similarity"])
        hit.semantic_pos = pos
        hits.append(hit)
    return hits


# Natural-language questions rarely have every term in one chunk, so keyword search ORs
# the stemmed query lexemes; ts_rank_cd then favours chunks matching more (and closer) terms.
_OR_QUERY = (
    "(SELECT to_tsquery('simple', string_agg(quote_literal(replace(lexeme, '\\', '')), ' | ')) "
    "FROM unnest(to_tsvector('english', %s)))"
)


def keyword_search(
    conn: Connection[DictRow],
    user_id: uuid.UUID,
    query: str,
    limit: int,
    document_ids: list[uuid.UUID] | None = None,
) -> list[Hit]:
    where, params = _doc_filter(document_ids)
    rows = conn.execute(
        f"WITH q AS (SELECT {_OR_QUERY} AS q) "  # noqa: S608
        f"SELECT {_COLUMNS}, ts_rank_cd(ch.tsv, q.q, 32) AS rank {_JOIN}, q "
        f"WHERE q.q IS NOT NULL AND ch.user_id = %s AND ch.tsv @@ q.q{where} "
        "ORDER BY rank DESC, ch.id LIMIT %s",
        [query, user_id, *params, limit],
    ).fetchall()
    hits = []
    for pos, row in enumerate(rows, start=1):
        hit = Hit.from_row(row)
        hit.keyword_rank = float(row["rank"])
        hit.keyword_pos = pos
        hits.append(hit)
    return hits
