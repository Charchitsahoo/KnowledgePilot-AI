"""Security against a real Postgres: cross-user access (IDOR) on every resource endpoint,
SQL-injection payloads in every free-text input, and per-account login lockout."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import psycopg
import pytest
from fastapi.testclient import TestClient

from tests.fake_gemini import FakeGemini
from tests.test_agent_db import scripted
from tests.test_rag_db import EXPENSES, HANDBOOK, _auth, _make, _upload

pytestmark = pytest.mark.db

SQLI = [
    "' OR '1'='1",
    "'; DROP TABLE documents; --",
    "\\'; SELECT pg_sleep(5); --",
    "leave') | !('x",
    "1 UNION SELECT password_hash FROM users --",
    "&&|| !:* <-> ()",
    "%_%\\",
]


@pytest.fixture
def fake() -> FakeGemini:
    f = FakeGemini()
    f.answer_fn = scripted()
    return f


@pytest.fixture
def client(migrated_db: str, fake: FakeGemini) -> Iterator[TestClient]:
    with _make(
        migrated_db, fake, rate_limit_chat_per_minute=1000, rate_limit_agent_per_minute=1000
    ) as c:
        c.app.state.pool.wait(timeout=10)  # type: ignore[attr-defined]
        yield c


@pytest.fixture
def alice(client: TestClient) -> dict[str, Any]:
    h = _auth(client, "alice@example.com")
    doc = _upload(client, h, HANDBOOK, "handbook.md")
    conv = client.post("/api/v1/chat", headers=h, json={"question": "annual leave"}).json()
    run = client.post("/api/v1/agent/runs", headers=h, json={"task": "annual leave"}).json()
    return {"h": h, "doc": doc["id"], "conv": conv["conversation_id"], "run": run["run_id"]}


def test_other_users_cannot_touch_any_resource(client: TestClient, alice: dict[str, Any]) -> None:
    bob = _auth(client, "bob@example.com")
    _upload(client, bob, EXPENSES, "expenses.md")
    d, c, r = alice["doc"], alice["conv"], alice["run"]
    files = {"file": ("x.md", b"# X\n\nreplacement text body", "text/markdown")}
    attempts = [
        ("GET", f"/api/v1/documents/{d}", {}),
        ("GET", f"/api/v1/documents/{d}/chunks", {}),
        ("POST", f"/api/v1/documents/{d}/reindex", {}),
        ("POST", f"/api/v1/documents/{d}/embed", {}),
        ("PUT", f"/api/v1/documents/{d}/file", {"files": files}),
        ("DELETE", f"/api/v1/documents/{d}", {}),
        ("GET", f"/api/v1/conversations/{c}/messages", {}),
        ("DELETE", f"/api/v1/conversations/{c}", {}),
        ("POST", "/api/v1/chat", {"json": {"question": "leave", "conversation_id": c}}),
        ("GET", f"/api/v1/agent/runs/{r}", {}),
        ("DELETE", f"/api/v1/agent/runs/{r}", {}),
        (
            "POST",
            "/api/v1/agent/runs",
            {"json": {"task": "x", "task_type": "summarize", "document_ids": [d]}},
        ),
    ]
    for method, url, kw in attempts:
        resp = client.request(method, url, headers=bob, **kw)
        assert resp.status_code == 404, (method, url, resp.status_code, resp.text)

    # Listings and searches never include Alice's data.
    assert all(x["id"] != d for x in client.get("/api/v1/documents", headers=bob).json()["items"])
    assert client.get("/api/v1/conversations", headers=bob).json() == []
    assert all(x["id"] != r for x in client.get("/api/v1/agent/runs", headers=bob).json())
    res = client.post(
        "/api/v1/search",
        headers=bob,
        json={"query": "annual leave", "mode": "keyword", "document_ids": [d]},
    )
    assert res.json()["results"] == []
    res = client.post(
        "/api/v1/search", headers=bob, json={"query": "annual leave", "mode": "hybrid"}
    )
    assert all(x["document_id"] != d for x in res.json()["results"])

    # Alice's resources are intact.
    h = alice["h"]
    assert client.get(f"/api/v1/documents/{d}", headers=h).status_code == 200
    assert client.get(f"/api/v1/conversations/{c}/messages", headers=h).status_code == 200
    assert client.get(f"/api/v1/agent/runs/{r}", headers=h).status_code == 200


@pytest.mark.parametrize("payload", SQLI)
def test_sql_injection_payloads_are_inert(
    client: TestClient, alice: dict[str, Any], payload: str, migrated_db: str
) -> None:
    h = alice["h"]
    for mode in ("keyword", "semantic", "hybrid"):
        r = client.post("/api/v1/search", headers=h, json={"query": payload, "mode": mode})
        assert r.status_code == 200, (mode, r.text)
    assert client.post("/api/v1/chat", headers=h, json={"question": payload}).status_code == 200
    up = client.post(
        "/api/v1/documents",
        headers=h,
        files={
            "file": (f"{payload}.md", f"# Title\n\n{payload} body text".encode(), "text/markdown")
        },
    )
    assert up.status_code in (201, 409, 415), up.text  # 415: name sanitised to no extension
    login = client.post(
        "/api/v1/auth/login", json={"email": "alice@example.com", "password": payload}
    )
    assert login.status_code == 401
    with psycopg.connect(migrated_db) as conn:
        tables = {
            r[0]
            for r in conn.execute(
                "SELECT tablename FROM pg_tables WHERE schemaname = 'public'"
            ).fetchall()
        }
        assert {"users", "documents", "chunks"} <= tables
        assert conn.execute("SELECT count(*) FROM users").fetchone()[0] == 1  # type: ignore[index]


def test_account_lockout_after_failed_logins(migrated_db: str) -> None:
    with _make(migrated_db, None, login_max_failures=3) as c:
        c.app.state.pool.wait(timeout=10)  # type: ignore[attr-defined]
        _auth(c, "victim@example.com")
        _auth(c, "other@example.com")
        for _ in range(3):
            bad = c.post(
                "/api/v1/auth/login",
                json={"email": "victim@example.com", "password": "wrong-password"},
            )
            assert bad.status_code == 401
        locked = c.post(
            "/api/v1/auth/login",
            json={"email": "victim@example.com", "password": "long-password-1"},
        )
        assert (
            locked.status_code == 429 and locked.json()["error"]["code"] == "too_many_failed_logins"
        )
        ok = c.post(
            "/api/v1/auth/login", json={"email": "other@example.com", "password": "long-password-1"}
        )
        assert ok.status_code == 200


def test_errors_do_not_leak_internals(client: TestClient, alice: dict[str, Any]) -> None:
    r = client.get("/api/v1/documents/not-a-uuid", headers=alice["h"])
    assert r.status_code == 422
    text = r.text.lower()
    for leak in ("traceback", "psycopg", "select ", "postgresql://", "sqlstate"):
        assert leak not in text
