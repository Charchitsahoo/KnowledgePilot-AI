"""Conversations and messages. Every query is scoped by ``user_id``."""

from __future__ import annotations

import uuid
from typing import Any

from psycopg import Connection
from psycopg.rows import DictRow
from psycopg.types.json import Jsonb


def create(conn: Connection[DictRow], user_id: uuid.UUID, title: str) -> DictRow:
    row = conn.execute(
        "INSERT INTO conversations (user_id, title) VALUES (%s, %s) "
        "RETURNING id, title, created_at, updated_at",
        (user_id, title),
    ).fetchone()
    assert row is not None
    return row


def get(
    conn: Connection[DictRow], user_id: uuid.UUID, conversation_id: uuid.UUID
) -> DictRow | None:
    return conn.execute(
        "SELECT id, title, created_at, updated_at FROM conversations "
        "WHERE id = %s AND user_id = %s",
        (conversation_id, user_id),
    ).fetchone()


def list_for_user(
    conn: Connection[DictRow], user_id: uuid.UUID, limit: int, offset: int
) -> list[DictRow]:
    return conn.execute(
        "SELECT id, title, created_at, updated_at FROM conversations WHERE user_id = %s "
        "ORDER BY updated_at DESC, id LIMIT %s OFFSET %s",
        (user_id, limit, offset),
    ).fetchall()


def delete(conn: Connection[DictRow], user_id: uuid.UUID, conversation_id: uuid.UUID) -> bool:
    return (
        conn.execute(
            "DELETE FROM conversations WHERE id = %s AND user_id = %s", (conversation_id, user_id)
        ).rowcount
        == 1
    )


def add_message(
    conn: Connection[DictRow],
    user_id: uuid.UUID,
    conversation_id: uuid.UUID,
    role: str,
    content: str,
    citations: list[dict[str, Any]] | None = None,
    metadata: dict[str, Any] | None = None,
) -> DictRow:
    row = conn.execute(
        "INSERT INTO messages (conversation_id, user_id, role, content, citations, metadata) "
        "VALUES (%s, %s, %s, %s, %s, %s) "
        "RETURNING id, role, content, citations, metadata, created_at",
        (conversation_id, user_id, role, content, Jsonb(citations or []), Jsonb(metadata or {})),
    ).fetchone()
    conn.execute(
        "UPDATE conversations SET updated_at = now() WHERE id = %s AND user_id = %s",
        (conversation_id, user_id),
    )
    assert row is not None
    return row


def messages(
    conn: Connection[DictRow], user_id: uuid.UUID, conversation_id: uuid.UUID, limit: int = 200
) -> list[DictRow]:
    return conn.execute(
        "SELECT id, role, content, citations, metadata, created_at FROM messages "
        "WHERE conversation_id = %s AND user_id = %s ORDER BY created_at, id LIMIT %s",
        (conversation_id, user_id, limit),
    ).fetchall()


def recent_history(
    conn: Connection[DictRow], user_id: uuid.UUID, conversation_id: uuid.UUID, n: int
) -> list[tuple[str, str]]:
    if n <= 0:
        return []
    rows = conn.execute(
        "SELECT role, content FROM messages WHERE conversation_id = %s AND user_id = %s "
        "AND role IN ('user', 'assistant') ORDER BY created_at DESC, id DESC LIMIT %s",
        (conversation_id, user_id, n),
    ).fetchall()
    return [(r["role"], r["content"]) for r in reversed(rows)]


def generations_today(conn: Connection[DictRow], user_id: uuid.UUID) -> int:
    row = conn.execute(
        "SELECT count(*) AS n FROM usage_log WHERE user_id = %s AND kind = 'generate' "
        "AND created_at >= date_trunc('day', now())",
        (user_id,),
    ).fetchone()
    return int(row["n"]) if row else 0


def log_generation(conn: Connection[DictRow], user_id: uuid.UUID, model: str, tokens: int) -> None:
    conn.execute(
        "INSERT INTO usage_log (user_id, kind, model, units) VALUES (%s, 'generate', %s, %s)",
        (user_id, model, max(tokens, 1)),
    )
