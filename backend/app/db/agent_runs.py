"""Persistence for research-agent runs (always scoped by user_id)."""

from __future__ import annotations

import uuid
from typing import Any

from psycopg import Connection
from psycopg.rows import DictRow
from psycopg.types.json import Jsonb

_SUMMARY = "id, task_type, task, status, stop_reason, gemini_calls, duration_ms, created_at"


def create(
    conn: Connection[DictRow],
    user_id: uuid.UUID,
    *,
    task_type: str,
    task: str,
    status: str,
    stop_reason: str,
    steps: list[dict[str, Any]],
    result: dict[str, Any],
    gemini_calls: int,
    duration_ms: int,
) -> DictRow:
    row = conn.execute(
        "INSERT INTO agent_runs (user_id, task_type, task, status, stop_reason, steps, result, "
        "gemini_calls, duration_ms) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s) "
        "RETURNING id, created_at",
        (
            user_id,
            task_type,
            task,
            status,
            stop_reason,
            Jsonb(steps),
            Jsonb(result),
            gemini_calls,
            duration_ms,
        ),
    ).fetchone()
    assert row is not None
    return row


def get(conn: Connection[DictRow], user_id: uuid.UUID, run_id: uuid.UUID) -> DictRow | None:
    return conn.execute(
        f"SELECT {_SUMMARY}, steps, result FROM agent_runs WHERE id = %s AND user_id = %s",
        (run_id, user_id),
    ).fetchone()


def list_for_user(
    conn: Connection[DictRow], user_id: uuid.UUID, limit: int, offset: int
) -> list[DictRow]:
    return conn.execute(
        f"SELECT {_SUMMARY} FROM agent_runs WHERE user_id = %s "
        "ORDER BY created_at DESC LIMIT %s OFFSET %s",
        (user_id, limit, offset),
    ).fetchall()


def delete(conn: Connection[DictRow], user_id: uuid.UUID, run_id: uuid.UUID) -> bool:
    cur = conn.execute("DELETE FROM agent_runs WHERE id = %s AND user_id = %s", (run_id, user_id))
    return cur.rowcount > 0
