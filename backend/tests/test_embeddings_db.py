"""Embedding pipeline against an isolated Postgres+pgvector DB, with a fake Gemini."""

from __future__ import annotations

from collections.abc import Iterator

import httpx
import psycopg
import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr

from app.embeddings.service import embed_query
from app.main import create_app
from tests.conftest import make_settings
from tests.fake_gemini import FakeGemini

pytestmark = pytest.mark.db

DOC = (
    b"# Handbook\n\n"
    + b"Employees get 25 days of paid leave per year. " * 30
    + b"\n\n## Travel\n\n"
    + b"Book travel through the portal at least two weeks ahead. " * 30
)


def _client(migrated_db: str, fake: FakeGemini | None, **overrides: object) -> TestClient:
    settings = make_settings(database_url=SecretStr(migrated_db), **overrides)
    app = create_app(settings)
    app.state.gemini = fake.client() if fake else None
    return TestClient(app)


@pytest.fixture
def fake() -> FakeGemini:
    return FakeGemini()


@pytest.fixture
def client(migrated_db: str, fake: FakeGemini) -> Iterator[TestClient]:
    with _client(migrated_db, fake) as c:
        c.app.state.pool.wait(timeout=10)  # type: ignore[attr-defined]
        yield c


def _auth(c: TestClient, email: str = "a@example.com") -> dict[str, str]:
    pw = "long-password-1"
    c.post("/api/v1/auth/register", json={"email": email, "password": pw})
    tok = c.post("/api/v1/auth/login", json={"email": email, "password": pw}).json()
    return {"Authorization": f"Bearer {tok['access_token']}"}


def _upload(c: TestClient, h: dict[str, str], data: bytes = DOC, name: str = "h.md"):  # type: ignore[no-untyped-def]
    return c.post("/api/v1/documents", headers=h, files={"file": (name, data, "text/markdown")})


def _db(dsn: str, sql: str, *params: object) -> list[tuple[object, ...]]:
    with psycopg.connect(dsn) as conn:
        return conn.execute(sql, params).fetchall()  # type: ignore[arg-type]


def test_upload_embeds_all_chunks(client: TestClient, fake: FakeGemini, migrated_db: str) -> None:
    doc = _upload(client, _auth(client)).json()
    assert doc["embedding_status"] == "complete", doc
    assert doc["embedded_chunk_count"] == doc["chunk_count"] > 1
    assert doc["embedding_model"] == "gemini-embedding-001"
    assert fake.texts and all(t.startswith("Handbook") for t in fake.texts)  # heading context

    ((n_null, max_dev),) = _db(
        migrated_db,
        "SELECT count(*) FILTER (WHERE embedding IS NULL), "
        "max(abs(vector_norm(embedding) - 1)) FROM chunks",
    )
    assert n_null == 0 and float(max_dev) < 1e-5  # type: ignore[arg-type]
    ((units,),) = _db(migrated_db, "SELECT sum(units) FROM usage_log WHERE kind = 'embed'")
    assert units == doc["chunk_count"]


def test_vector_similarity_search_finds_matching_chunk(
    client: TestClient, migrated_db: str
) -> None:
    _upload(client, _auth(client))
    ((target_id, vec),) = _db(
        migrated_db, "SELECT id, embedding::text FROM chunks ORDER BY ordinal DESC LIMIT 1"
    )
    ((nearest,),) = _db(
        migrated_db, "SELECT id FROM chunks ORDER BY embedding <=> %s::vector LIMIT 1", vec
    )
    assert nearest == target_id


def test_reindex_reuses_cache_without_api_calls(client: TestClient, fake: FakeGemini) -> None:
    h = _auth(client)
    doc = _upload(client, h).json()
    calls = fake.calls
    r = client.post(f"/api/v1/documents/{doc['id']}/reindex", headers=h).json()
    assert r["version"] == 2 and r["embedding_status"] == "complete"
    assert fake.calls == calls  # every vector came from the cache


def test_cache_is_per_user(client: TestClient, fake: FakeGemini, migrated_db: str) -> None:
    _upload(client, _auth(client, "a@example.com"))
    calls = fake.calls
    doc_b = _upload(client, _auth(client, "b@example.com")).json()
    assert doc_b["embedding_status"] == "complete"
    assert fake.calls > calls  # Bob does not benefit from (or learn about) Alice's cache
    ((users,),) = _db(migrated_db, "SELECT count(DISTINCT user_id) FROM embedding_cache")
    assert users == 2


def test_daily_quota_partial_then_resume(migrated_db: str, fake: FakeGemini) -> None:
    with _client(
        migrated_db, fake, max_embed_texts_per_user_per_day=1, embedding_batch_size=1
    ) as c:
        c.app.state.pool.wait(timeout=10)  # type: ignore[attr-defined]
        h = _auth(c)
        doc = _upload(c, h).json()
        assert doc["embedding_status"] == "partial"
        assert doc["embedded_chunk_count"] == 1
        assert "quota" in doc["embedding_error"].lower()
        c.app.state.settings.max_embed_texts_per_user_per_day = 1000
        r = c.post(f"/api/v1/documents/{doc['id']}/embed", headers=h).json()
        assert r["embedding_status"] == "complete" and r["embedding_error"] is None


def test_gemini_rejection_marks_failed_but_keeps_document(
    migrated_db: str, fake: FakeGemini
) -> None:
    fake.fail_with = lambda _r: httpx.Response(403, json={"error": {"message": "bad key"}})
    with _client(migrated_db, fake) as c:
        c.app.state.pool.wait(timeout=10)  # type: ignore[attr-defined]
        h = _auth(c)
        r = _upload(c, h)
        assert r.status_code == 201
        doc = r.json()
        assert doc["embedding_status"] == "failed" and doc["embedded_chunk_count"] == 0
        assert "bad key" not in doc["embedding_error"]
        # Still stored and listable.
        assert c.get(f"/api/v1/documents/{doc['id']}", headers=h).status_code == 200


def test_transient_failure_is_resumable(migrated_db: str, fake: FakeGemini) -> None:
    fake.fail_with = lambda _r: httpx.Response(503)
    with _client(migrated_db, fake, gemini_max_retries=0) as c:
        c.app.state.pool.wait(timeout=10)  # type: ignore[attr-defined]
        h = _auth(c)
        doc = _upload(c, h).json()
        assert doc["embedding_status"] == "pending"
        fake.fail_with = None
        r = c.post(f"/api/v1/documents/{doc['id']}/embed", headers=h).json()
        assert r["embedding_status"] == "complete"


def test_without_api_key_documents_stay_pending(migrated_db: str) -> None:
    with _client(migrated_db, None) as c:
        c.app.state.pool.wait(timeout=10)  # type: ignore[attr-defined]
        h = _auth(c)
        doc = _upload(c, h).json()
        assert doc["embedding_status"] == "pending" and doc["embedding_error"] is None
        r = c.post(f"/api/v1/documents/{doc['id']}/embed", headers=h)
        assert r.status_code == 503
        assert r.json()["error"]["code"] == "embeddings_not_configured"


def test_embed_endpoint_isolation(client: TestClient) -> None:
    doc = _upload(client, _auth(client, "a@example.com")).json()
    bob = _auth(client, "b@example.com")
    assert client.post(f"/api/v1/documents/{doc['id']}/embed", headers=bob).status_code == 404


def test_embed_query_uses_cache(client: TestClient, fake: FakeGemini) -> None:
    _auth(client)
    app = client.app
    with psycopg.connect(app.state.settings.database_url.get_secret_value()) as conn:  # type: ignore[attr-defined]
        row = conn.execute("SELECT id FROM users LIMIT 1").fetchone()
    assert row is not None
    args = (app.state.pool, app.state.settings, app.state.gemini, row[0])  # type: ignore[attr-defined]
    v1 = embed_query(*args, "how many leave days?")
    calls = fake.calls
    v2 = embed_query(*args, "how many leave days?")
    assert fake.calls == calls
    assert len(v1) == 768 and max(abs(a - b) for a, b in zip(v1, v2, strict=True)) < 1e-6
    assert json_task(fake) == "RETRIEVAL_QUERY"


def json_task(fake: FakeGemini) -> str:
    import json

    return str(json.loads(fake.requests[-1].content)["requests"][0]["taskType"])
