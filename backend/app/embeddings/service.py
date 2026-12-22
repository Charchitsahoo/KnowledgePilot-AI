"""Embed a document's chunks into pgvector.

Flow (idempotent and resumable — safe to call again after an interruption):
1. compute each un-embedded chunk's embedding input + hash (title, heading path, text);
2. copy vectors already in the user's embedding cache server-side (no API call);
3. embed the rest with Gemini in batches, within the user's daily quota and a time budget;
4. after every batch, commit vectors to ``chunks`` and the cache, and log usage;
5. record the document's embedding status: complete / partial / failed / pending.

A Gemini failure never loses the document: it stays searchable by full text and can be
resumed with ``POST /documents/{id}/embed``.
"""

from __future__ import annotations

import hashlib
import json
import logging
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

from psycopg import Connection
from psycopg.rows import DictRow

from app.core.config import Settings
from app.db.pool import Pool, transaction
from app.gemini.client import (
    GeminiClient,
    GeminiConfigError,
    GeminiError,
    GeminiQuotaError,
    TaskType,
)

logger = logging.getLogger(__name__)

MAX_EMBED_INPUT_CHARS = 8000  # well under the model's input limit (~2048 tokens)
DOC_TASK: TaskType = "RETRIEVAL_DOCUMENT"
QUERY_TASK: TaskType = "RETRIEVAL_QUERY"
EmbedStatus = Literal["pending", "partial", "complete", "failed"]


@dataclass
class EmbedResult:
    status: EmbedStatus
    embedded: int  # chunks with a vector after this run
    total: int
    from_cache: int = 0
    from_api: int = 0
    error: str | None = None


def vector_literal(vec: list[float]) -> str:
    return "[" + ",".join(f"{x:.7g}" for x in vec) + "]"


def embedding_input(heading_path: list[str], content: str) -> str:
    prefix = " > ".join(heading_path)
    text = f"{prefix}\n\n{content}" if prefix else content
    return text[:MAX_EMBED_INPUT_CHARS]


def input_hash(user_id: uuid.UUID, model: str, task: str, title: str | None, text: str) -> str:
    payload = json.dumps([str(user_id), model, task, title or "", text], ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def used_today(conn: Connection[DictRow], user_id: uuid.UUID) -> int:
    row = conn.execute(
        "SELECT COALESCE(sum(units), 0) AS n FROM usage_log WHERE user_id = %s "
        "AND kind = 'embed' AND created_at >= date_trunc('day', now())",
        (user_id,),
    ).fetchone()
    return int(row["n"]) if row else 0


def _prepare(
    conn: Connection[DictRow], user_id: uuid.UUID, document_id: uuid.UUID, model: str
) -> tuple[str | None, int]:
    """Set embedding_hash on un-embedded chunks and copy cache hits. Returns (title, hits)."""
    doc = conn.execute(
        "SELECT title FROM documents WHERE id = %s AND user_id = %s", (document_id, user_id)
    ).fetchone()
    title = doc["title"] if doc else None
    rows = conn.execute(
        "SELECT id, heading_path, content FROM chunks "
        "WHERE document_id = %s AND user_id = %s AND embedding IS NULL",
        (document_id, user_id),
    ).fetchall()
    if rows:
        with conn.cursor() as cur:
            cur.executemany(
                "UPDATE chunks SET embedding_hash = %s WHERE id = %s AND user_id = %s",
                [
                    (
                        input_hash(
                            user_id,
                            model,
                            DOC_TASK,
                            title,
                            embedding_input(r["heading_path"], r["content"]),
                        ),
                        r["id"],
                        user_id,
                    )
                    for r in rows
                ],
            )
    hits = conn.execute(
        "UPDATE chunks ch SET embedding = ec.embedding FROM embedding_cache ec "
        "WHERE ch.document_id = %s AND ch.user_id = %s AND ch.embedding IS NULL "
        "AND ec.user_id = ch.user_id AND ec.text_hash = ch.embedding_hash "
        "AND ec.model = %s AND ec.task_type = %s",
        (document_id, user_id, model, DOC_TASK),
    ).rowcount
    if hits:
        conn.execute(
            "UPDATE embedding_cache ec SET last_used_at = now() FROM chunks ch "
            "WHERE ch.document_id = %s AND ch.user_id = %s AND ec.user_id = ch.user_id "
            "AND ec.text_hash = ch.embedding_hash AND ec.model = %s AND ec.task_type = %s",
            (document_id, user_id, model, DOC_TASK),
        )
    return title, max(hits, 0)


def _store_batch(
    conn: Connection[DictRow],
    user_id: uuid.UUID,
    model: str,
    batch: list[DictRow],
    vectors: list[list[float]],
) -> None:
    with conn.cursor() as cur:
        params = [
            (vector_literal(v), r["id"], user_id) for r, v in zip(batch, vectors, strict=True)
        ]
        cur.executemany(
            "UPDATE chunks SET embedding = %s::vector WHERE id = %s AND user_id = %s", params
        )
        cur.executemany(
            "INSERT INTO embedding_cache (user_id, text_hash, model, task_type, embedding) "
            "VALUES (%s, %s, %s, %s, %s::vector) "
            "ON CONFLICT (user_id, text_hash, model, task_type) DO UPDATE SET last_used_at = now()",
            [
                (user_id, r["embedding_hash"], model, DOC_TASK, vector_literal(v))
                for r, v in zip(batch, vectors, strict=True)
            ],
        )
    conn.execute(
        "INSERT INTO usage_log (user_id, kind, model, units) VALUES (%s, 'embed', %s, %s)",
        (user_id, model, len(batch)),
    )


def _finish(
    conn: Connection[DictRow],
    user_id: uuid.UUID,
    document_id: uuid.UUID,
    model: str,
    error: str | None,
    hard_failure: bool,
) -> EmbedResult:
    row = conn.execute(
        "SELECT count(*) AS total, count(embedding) AS embedded FROM chunks "
        "WHERE document_id = %s AND user_id = %s",
        (document_id, user_id),
    ).fetchone()
    total = int(row["total"]) if row else 0
    embedded = int(row["embedded"]) if row else 0
    status: EmbedStatus
    if total and embedded == total:
        status, error = "complete", None
    elif embedded:
        status = "partial"
    else:
        status = "failed" if hard_failure else "pending"
    conn.execute(
        "UPDATE documents SET embedding_status = %s, embedded_chunk_count = %s, "
        "embedding_error = %s, embedding_model = %s WHERE id = %s AND user_id = %s",
        (status, embedded, error, model if embedded else None, document_id, user_id),
    )
    return EmbedResult(status, embedded, total, error=error)


def embed_document(
    pool: Pool,
    settings: Settings,
    client: GeminiClient | None,
    user_id: uuid.UUID,
    document_id: uuid.UUID,
    clock: Callable[[], float] = time.monotonic,
) -> EmbedResult:
    model = settings.embedding_model
    timeout_ms = settings.db_statement_timeout_ms
    deadline = clock() + settings.embed_time_budget_s

    with transaction(pool, timeout_ms) as conn:
        _, from_cache = _prepare(conn, user_id, document_id, model)

    error: str | None = None
    hard_failure = False
    from_api = 0
    if client is None:
        error = "Embeddings are not configured (GEMINI_API_KEY missing)"
    else:
        while True:
            with transaction(pool, timeout_ms) as conn:
                remaining_quota = settings.max_embed_texts_per_user_per_day - used_today(
                    conn, user_id
                )
                if remaining_quota <= 0:
                    pending = conn.execute(
                        "SELECT 1 FROM chunks WHERE document_id = %s AND user_id = %s "
                        "AND embedding IS NULL LIMIT 1",
                        (document_id, user_id),
                    ).fetchone()
                    if pending:
                        error = "Daily embedding quota reached; resume tomorrow"
                    break
                batch = conn.execute(
                    "SELECT ch.id, ch.heading_path, ch.content, ch.embedding_hash, d.title "
                    "FROM chunks ch JOIN documents d ON d.id = ch.document_id "
                    "AND d.user_id = ch.user_id "
                    "WHERE ch.document_id = %s AND ch.user_id = %s AND ch.embedding IS NULL "
                    "AND ch.embedding_hash IS NOT NULL ORDER BY ch.ordinal LIMIT %s",
                    (document_id, user_id, min(settings.embedding_batch_size, remaining_quota)),
                ).fetchall()
            if not batch:
                break
            if clock() >= deadline:
                error = "Embedding time budget reached; resume to continue"
                break
            try:
                vectors = client.embed(
                    [embedding_input(r["heading_path"], r["content"]) for r in batch],
                    model=model,
                    task_type=DOC_TASK,
                    dim=settings.embedding_dim,
                    titles=[r["title"] for r in batch],
                    deadline=deadline,
                )
            except GeminiError as exc:
                logger.warning("embedding failed doc=%s: %s", document_id, type(exc).__name__)
                error = str(exc)
                hard_failure = isinstance(exc, GeminiConfigError)
                break
            with transaction(pool, timeout_ms) as conn:
                _store_batch(conn, user_id, model, batch, vectors)
            from_api += len(batch)

    with transaction(pool, timeout_ms) as conn:
        result = _finish(conn, user_id, document_id, model, error, hard_failure)
    result.from_cache = from_cache
    result.from_api = from_api
    return result


def embed_query(
    pool: Pool, settings: Settings, client: GeminiClient, user_id: uuid.UUID, query: str
) -> list[float]:
    """Embed a search query (RETRIEVAL_QUERY), using the user's cache. Used by Phase 4."""
    model = settings.embedding_model
    text = query[:MAX_EMBED_INPUT_CHARS]
    h = input_hash(user_id, model, QUERY_TASK, None, text)
    with transaction(pool, settings.db_statement_timeout_ms) as conn:
        row = conn.execute(
            "UPDATE embedding_cache SET last_used_at = now() WHERE user_id = %s "
            "AND text_hash = %s AND model = %s AND task_type = %s RETURNING embedding::text AS v",
            (user_id, h, model, QUERY_TASK),
        ).fetchone()
    if row:
        return [float(x) for x in str(row["v"]).strip("[]").split(",")]
    with transaction(pool, settings.db_statement_timeout_ms) as conn:
        if used_today(conn, user_id) >= settings.max_embed_texts_per_user_per_day:
            raise GeminiQuotaError("Daily embedding quota reached")
    (vec,) = client.embed(
        [text],
        model=model,
        task_type=QUERY_TASK,
        dim=settings.embedding_dim,
        deadline=time.monotonic() + settings.gemini_timeout_s,
    )
    with transaction(pool, settings.db_statement_timeout_ms) as conn:
        conn.execute(
            "INSERT INTO embedding_cache (user_id, text_hash, model, task_type, embedding) "
            "VALUES (%s, %s, %s, %s, %s::vector) ON CONFLICT DO NOTHING",
            (user_id, h, model, QUERY_TASK, vector_literal(vec)),
        )
        conn.execute(
            "INSERT INTO usage_log (user_id, kind, model, units) VALUES (%s, 'embed', %s, 1)",
            (user_id, model),
        )
    return vec
