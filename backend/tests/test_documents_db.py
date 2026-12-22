"""Document ingestion API against an isolated Postgres+pgvector test database."""

from __future__ import annotations

from collections.abc import Iterator

import psycopg
import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr

from app.main import create_app
from tests.conftest import make_settings
from tests.factories import docx_paragraph, make_docx, make_pdf

pytestmark = pytest.mark.db

MD = b"# Handbook\n\nWelcome to the handbook.\n\n## Leave\n\nEmployees get 25 days of leave.\n"


def _auth(c: TestClient, email: str) -> dict[str, str]:
    pw = "long-password-1"
    assert c.post("/api/v1/auth/register", json={"email": email, "password": pw}).status_code == 201
    token = c.post("/api/v1/auth/login", json={"email": email, "password": pw}).json()[
        "access_token"
    ]
    return {"Authorization": f"Bearer {token}"}


def _upload(c: TestClient, h: dict[str, str], name: str, data: bytes):  # type: ignore[no-untyped-def]
    return c.post(
        "/api/v1/documents", files={"file": (name, data, "application/octet-stream")}, headers=h
    )


@pytest.fixture
def alice(db_client: TestClient) -> dict[str, str]:
    return _auth(db_client, "alice@example.com")


@pytest.fixture
def bob(db_client: TestClient) -> dict[str, str]:
    return _auth(db_client, "bob@example.com")


def test_upload_markdown_creates_document_and_chunks(
    db_client: TestClient, alice: dict[str, str], migrated_db: str
) -> None:
    r = _upload(db_client, alice, "handbook.md", MD)
    assert r.status_code == 201, r.text
    doc = r.json()
    assert doc["title"] == "Handbook"
    assert doc["source_format"] == "markdown"
    assert doc["content_type"] == "text/markdown"  # from detection, not the client header
    assert doc["status"] == "ready" and doc["version"] == 1
    assert doc["chunk_count"] >= 1 and doc["metadata"]["outline"][1]["text"] == "Leave"

    chunks = db_client.get(f"/api/v1/documents/{doc['id']}/chunks", headers=alice).json()["items"]
    assert len(chunks) == doc["chunk_count"]
    assert chunks[-1]["heading_path"] == ["Handbook", "Leave"]
    assert "25 days" in chunks[-1]["content"]

    # FTS column is populated for chunks
    with psycopg.connect(migrated_db) as conn:
        row = conn.execute(
            "SELECT count(*) FROM chunks WHERE tsv @@ plainto_tsquery('english', 'leave')"
        ).fetchone()
        assert row is not None and row[0] >= 1


@pytest.mark.parametrize(
    ("name", "data", "fmt"),
    [
        ("r.pdf", make_pdf([["1 Overview", "PDF body text here."]]), "pdf"),
        (
            "r.docx",
            make_docx(docx_paragraph("Intro", "Heading1") + docx_paragraph("Docx body.")),
            "docx",
        ),
        ("r.html", b"<h1>Web</h1><p>HTML body.</p>", "html"),
        ("r.txt", b"Plain text body.", "text"),
        ("r.csv", b"a,b\n1,2\n", "csv"),
    ],
)
def test_upload_each_format(
    db_client: TestClient, alice: dict[str, str], name: str, data: bytes, fmt: str
) -> None:
    r = _upload(db_client, alice, name, data)
    assert r.status_code == 201, r.text
    assert r.json()["source_format"] == fmt


def test_duplicate_detection_bytes_and_text(db_client: TestClient, alice: dict[str, str]) -> None:
    first = _upload(db_client, alice, "a.txt", b"Same words.\n\nSecond paragraph.")
    assert first.status_code == 201
    again = _upload(db_client, alice, "copy.txt", b"Same words.\n\nSecond paragraph.")
    assert again.status_code == 409
    assert again.json()["error"]["existing_document_id"] == first.json()["id"]
    # Same text, different bytes/format: still a duplicate.
    other_format = _upload(db_client, alice, "a.md", b"Same words.\n\n\n\nSecond   paragraph.")
    assert other_format.status_code == 409


def test_user_isolation(db_client: TestClient, alice: dict[str, str], bob: dict[str, str]) -> None:
    doc_id = _upload(db_client, alice, "a.md", MD).json()["id"]
    # Bob can upload the same content (dedup is per user) ...
    assert _upload(db_client, bob, "b.md", MD).status_code == 201
    # ... but cannot see, list, re-index, replace or delete Alice's document.
    assert db_client.get(f"/api/v1/documents/{doc_id}", headers=bob).status_code == 404
    assert db_client.get(f"/api/v1/documents/{doc_id}/chunks", headers=bob).status_code == 404
    assert db_client.post(f"/api/v1/documents/{doc_id}/reindex", headers=bob).status_code == 404
    r = db_client.put(
        f"/api/v1/documents/{doc_id}/file",
        headers=bob,
        files={"file": ("x.txt", b"hijack", "text/plain")},
    )
    assert r.status_code == 404
    assert db_client.delete(f"/api/v1/documents/{doc_id}", headers=bob).status_code == 404
    listed = db_client.get("/api/v1/documents", headers=bob).json()
    assert listed["total"] == 1 and all(d["id"] != doc_id for d in listed["items"])
    assert db_client.get(f"/api/v1/documents/{doc_id}", headers=alice).status_code == 200


def test_list_pagination(db_client: TestClient, alice: dict[str, str]) -> None:
    for i in range(3):
        assert _upload(db_client, alice, f"{i}.txt", f"Doc number {i}.".encode()).status_code == 201
    page = db_client.get("/api/v1/documents?limit=2&offset=0", headers=alice).json()
    assert page["total"] == 3 and len(page["items"]) == 2
    assert db_client.get("/api/v1/documents?limit=500", headers=alice).status_code == 422


def test_delete_cascades(db_client: TestClient, alice: dict[str, str], migrated_db: str) -> None:
    doc_id = _upload(db_client, alice, "a.md", MD).json()["id"]
    assert db_client.delete(f"/api/v1/documents/{doc_id}", headers=alice).status_code == 204
    assert db_client.get(f"/api/v1/documents/{doc_id}", headers=alice).status_code == 404
    with psycopg.connect(migrated_db) as conn:
        for table in ("chunks", "document_contents"):
            row = conn.execute(f"SELECT count(*) FROM {table}").fetchone()
            assert row is not None and row[0] == 0
    # After deletion the same file can be uploaded again.
    assert _upload(db_client, alice, "a.md", MD).status_code == 201


def test_reindex_rebuilds_chunks_and_bumps_version(
    db_client: TestClient, alice: dict[str, str]
) -> None:
    doc = _upload(db_client, alice, "a.md", MD).json()
    r = db_client.post(f"/api/v1/documents/{doc['id']}/reindex", headers=alice)
    assert r.status_code == 200
    assert r.json()["version"] == 2
    assert r.json()["chunk_count"] == doc["chunk_count"]


def test_replace_file_new_version(db_client: TestClient, alice: dict[str, str]) -> None:
    doc = _upload(db_client, alice, "a.md", MD).json()
    same = db_client.put(
        f"/api/v1/documents/{doc['id']}/file",
        headers=alice,
        files={"file": ("a.md", MD, "text/markdown")},
    )
    assert same.status_code == 200 and same.json()["version"] == 1  # identical: no-op
    new = MD + b"\n## Remote work\n\nTwo days a week.\n"
    r = db_client.put(
        f"/api/v1/documents/{doc['id']}/file",
        headers=alice,
        files={"file": ("a-v2.md", new, "text/markdown")},
    )
    assert r.status_code == 200, r.text
    assert r.json()["version"] == 2 and r.json()["filename"] == "a-v2.md"
    chunks = db_client.get(f"/api/v1/documents/{doc['id']}/chunks", headers=alice).json()["items"]
    assert any("Two days a week" in c["content"] for c in chunks)
    # Replacing with content identical to another document is a duplicate.
    other = _upload(db_client, alice, "other.txt", b"Other doc.").json()
    r = db_client.put(
        f"/api/v1/documents/{doc['id']}/file",
        headers=alice,
        files={"file": ("o.txt", b"Other doc.", "text/plain")},
    )
    assert r.status_code == 409
    assert r.json()["error"]["existing_document_id"] == other["id"]


def test_rejections(db_client: TestClient, alice: dict[str, str]) -> None:
    r = _upload(db_client, alice, "virus.exe", b"MZ\x90\x00")
    assert r.status_code == 415
    r = _upload(db_client, alice, "fake.pdf", b"not really a pdf")
    assert r.status_code == 415
    r = _upload(db_client, alice, "empty.txt", b"")
    assert r.status_code == 422 and r.json()["error"]["code"] == "empty_document"
    r = _upload(db_client, alice, "scan.pdf", make_pdf([[]]))
    assert r.status_code == 422 and r.json()["error"]["code"] == "empty_document"


@pytest.fixture
def limited_client(migrated_db: str) -> Iterator[TestClient]:
    settings = make_settings(
        database_url=SecretStr(migrated_db),
        max_upload_bytes=200,
        max_documents_per_user=2,
        rate_limit_upload_per_minute=1000,
    )
    with TestClient(create_app(settings)) as c:
        c.app.state.pool.wait(timeout=10)  # type: ignore[attr-defined]
        yield c


def test_size_and_count_limits(limited_client: TestClient) -> None:
    h = _auth(limited_client, "limits@example.com")
    assert _upload(limited_client, h, "big.txt", b"x" * 201).status_code == 413
    assert _upload(limited_client, h, "1.txt", b"one").status_code == 201
    assert _upload(limited_client, h, "2.txt", b"two").status_code == 201
    r = _upload(limited_client, h, "3.txt", b"three")
    assert r.status_code == 422 and r.json()["error"]["code"] == "document_limit_reached"
