"""User data access. All SQL is parameterised; never interpolate user input."""

from __future__ import annotations

import uuid

import psycopg
from psycopg import Connection
from psycopg.rows import DictRow

_USER_COLUMNS = "id, email, is_active, created_at, last_login_at"


class EmailTakenError(Exception):
    pass


def create_user(conn: Connection[DictRow], email: str, password_hash: str) -> DictRow:
    try:
        with conn.transaction():  # savepoint, so the outer transaction stays usable
            row = conn.execute(
                f"INSERT INTO users (email, password_hash) VALUES (%s, %s) "  # noqa: S608
                f"RETURNING {_USER_COLUMNS}",
                (email, password_hash),
            ).fetchone()
    except psycopg.errors.UniqueViolation as exc:
        raise EmailTakenError from exc
    assert row is not None
    return row


def get_user_for_login(conn: Connection[DictRow], email: str) -> DictRow | None:
    return conn.execute(
        "SELECT id, password_hash, is_active FROM users WHERE lower(email) = lower(%s)",
        (email,),
    ).fetchone()


def get_active_user(conn: Connection[DictRow], user_id: uuid.UUID) -> DictRow | None:
    return conn.execute(
        f"SELECT {_USER_COLUMNS} FROM users WHERE id = %s AND is_active",  # noqa: S608
        (user_id,),
    ).fetchone()


def record_login(
    conn: Connection[DictRow], user_id: uuid.UUID, new_password_hash: str | None = None
) -> None:
    if new_password_hash:
        conn.execute(
            "UPDATE users SET last_login_at = now(), password_hash = %s WHERE id = %s",
            (new_password_hash, user_id),
        )
    else:
        conn.execute("UPDATE users SET last_login_at = now() WHERE id = %s", (user_id,))
