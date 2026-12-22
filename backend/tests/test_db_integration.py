"""Integration tests against an isolated Postgres+pgvector test database."""

from __future__ import annotations

import hashlib
import uuid

import psycopg
import pytest
from fastapi.testclient import TestClient

from app.db import migrate

pytestmark = pytest.mark.db

EXPECTED_TABLES = {
    "users",
    "documents",
    "chunks",
    "embedding_cache",
    "conversations",
    "messages",
    "usage_log",
    "schema_migrations",
    "document_contents",
    "agent_runs",
}


# ---------- migrations / schema ----------


def test_migrations_apply_and_are_idempotent(clean_db: str) -> None:
    assert migrate.upgrade(clean_db) == [m.name for m in migrate.discover()]
    assert migrate.upgrade(clean_db) == []
    assert migrate.pending_migrations(clean_db) == []
    with psycopg.connect(clean_db) as conn:
        tables = {
            r[0]
            for r in conn.execute(
                "SELECT tablename FROM pg_tables WHERE schemaname = 'public'"
            ).fetchall()
        }
    assert tables >= EXPECTED_TABLES


def test_verify_detects_tampered_migration(migrated_db: str) -> None:
    with psycopg.connect(migrated_db) as conn:
        conn.execute("UPDATE schema_migrations SET checksum = repeat('0', 64)")
    with pytest.raises(migrate.MigrationError, match="modified"):
        migrate.pending_migrations(migrated_db)


def _user(conn: psycopg.Connection[tuple[object, ...]], email: str) -> uuid.UUID:
    row = conn.execute(
        "INSERT INTO users (email, password_hash) VALUES (%s, 'x') RETURNING id", (email,)
    ).fetchone()
    assert row is not None
    return uuid.UUID(str(row[0]))


def _doc(conn: psycopg.Connection[tuple[object, ...]], user_id: uuid.UUID, h: str) -> uuid.UUID:
    row = conn.execute(
        "INSERT INTO documents (user_id, filename, content_type, file_size_bytes, content_hash) "
        "VALUES (%s, 'a.txt', 'text/plain', 1, %s) RETURNING id",
        (user_id, h),
    ).fetchone()
    assert row is not None
    return uuid.UUID(str(row[0]))


H1 = hashlib.sha256(b"one").hexdigest()


def test_email_unique_case_insensitive(migrated_db: str) -> None:
    with psycopg.connect(migrated_db) as conn:
        _user(conn, "Alice@Example.com")
        with pytest.raises(psycopg.errors.UniqueViolation):
            _user(conn, "alice@example.com")


def test_document_dedup_is_per_user(migrated_db: str) -> None:
    with psycopg.connect(migrated_db) as conn:
        a, b = _user(conn, "a@example.com"), _user(conn, "b@example.com")
        _doc(conn, a, H1)
        _doc(conn, b, H1)  # same content, different user: allowed
        with pytest.raises(psycopg.errors.UniqueViolation):
            _doc(conn, a, H1)


def test_chunk_cannot_reference_other_users_document(migrated_db: str) -> None:
    with psycopg.connect(migrated_db) as conn:
        a, b = _user(conn, "a@example.com"), _user(conn, "b@example.com")
        doc = _doc(conn, a, H1)
        sql = (
            "INSERT INTO chunks (document_id, user_id, ordinal, content, content_hash) "
            "VALUES (%s, %s, %s, 'hello world', %s)"
        )
        conn.execute(sql, (doc, a, 0, H1))
        # Distinct ordinal so only the ownership foreign key can reject the row (a repeated
        # ordinal could trip the (document_id, ordinal) unique key first).
        with pytest.raises(psycopg.errors.ForeignKeyViolation):
            conn.execute(sql, (doc, b, 1, H1))


def test_vector_dimension_enforced_and_fts_generated(migrated_db: str) -> None:
    with psycopg.connect(migrated_db) as conn:
        a = _user(conn, "a@example.com")
        doc = _doc(conn, a, H1)
        vec = "[" + ",".join(["0.1"] * 768) + "]"
        conn.execute(
            "INSERT INTO chunks (document_id, user_id, ordinal, content, content_hash, embedding) "
            "VALUES (%s, %s, 0, 'Neural retrieval systems', %s, %s::vector)",
            (doc, a, H1, vec),
        )
        row = conn.execute(
            "SELECT tsv @@ plainto_tsquery('english', 'retrieval') FROM chunks"
        ).fetchone()
        assert row is not None and row[0] is True
        with pytest.raises(psycopg.errors.DataException):
            conn.execute(
                "INSERT INTO chunks (document_id, user_id, ordinal, content, content_hash, "
                "embedding) VALUES (%s, %s, 1, 'x', %s, %s::vector)",
                (doc, a, H1, "[0.1,0.2,0.3]"),
            )


def test_deleting_user_cascades(migrated_db: str) -> None:
    with psycopg.connect(migrated_db) as conn:
        a = _user(conn, "a@example.com")
        _doc(conn, a, H1)
        conn.execute("DELETE FROM users WHERE id = %s", (a,))
        row = conn.execute("SELECT count(*) FROM documents").fetchone()
        assert row is not None and row[0] == 0


# ---------- auth API ----------


def _register(c: TestClient, email: str = "user@example.com", pw: str = "long-password-1"):
    return c.post("/api/v1/auth/register", json={"email": email, "password": pw})


def test_readiness_ok(db_client: TestClient) -> None:
    r = db_client.get("/health/ready")
    assert r.status_code == 200
    assert r.json() == {"status": "ok", "database": "ok"}


def test_register_login_me_flow(db_client: TestClient) -> None:
    r = _register(db_client, email="  New.User@Example.COM ")
    assert r.status_code == 201, r.text
    assert r.json()["email"] == "new.user@example.com"
    assert "password" not in r.text

    r = db_client.post(
        "/api/v1/auth/login",
        json={"email": "new.user@example.com", "password": "long-password-1"},
    )
    assert r.status_code == 200
    token = r.json()["access_token"]
    assert r.json()["token_type"] == "bearer"

    r = db_client.get("/api/v1/auth/me", headers={"Authorization": f"Bearer {token}"})
    assert r.status_code == 200
    assert r.json()["email"] == "new.user@example.com"
    assert r.json()["last_login_at"] is not None


def test_register_duplicate_email(db_client: TestClient) -> None:
    assert _register(db_client).status_code == 201
    r = _register(db_client, email="USER@example.com")
    assert r.status_code == 409
    assert r.json()["error"]["code"] == "email_taken"


def test_register_weak_password(db_client: TestClient) -> None:
    assert _register(db_client, pw="short").status_code == 422


def test_login_failures_are_indistinguishable(db_client: TestClient) -> None:
    _register(db_client)
    wrong_pw = db_client.post(
        "/api/v1/auth/login", json={"email": "user@example.com", "password": "wrong-password"}
    )
    no_user = db_client.post(
        "/api/v1/auth/login", json={"email": "ghost@example.com", "password": "wrong-password"}
    )
    assert wrong_pw.status_code == no_user.status_code == 401
    assert wrong_pw.json()["error"]["message"] == no_user.json()["error"]["message"]


def test_deactivated_user_token_rejected(db_client: TestClient, migrated_db: str) -> None:
    _register(db_client)
    token = db_client.post(
        "/api/v1/auth/login", json={"email": "user@example.com", "password": "long-password-1"}
    ).json()["access_token"]
    with psycopg.connect(migrated_db) as conn:
        conn.execute("UPDATE users SET is_active = false")
    r = db_client.get("/api/v1/auth/me", headers={"Authorization": f"Bearer {token}"})
    assert r.status_code == 401
