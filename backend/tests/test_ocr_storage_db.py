"""Original-file storage and OCR through the API (Postgres; fake Gemini and storage)."""

from __future__ import annotations

from collections.abc import Iterator

import httpx
import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr

from app.main import create_app
from app.storage import StorageError
from tests.conftest import make_settings
from tests.factories import make_pdf
from tests.fake_gemini import FakeGemini

pytestmark = pytest.mark.db

PNG = b"\x89PNG\r\n\x1a\n" + b"\x00" * 64
MD = b"# Handbook\n\n## Leave\n\nEmployees get 25 days of leave.\n"


class MemoryStorage:
    def __init__(self) -> None:
        self.objects: dict[str, tuple[bytes, str]] = {}
        self.fail = False

    def put(self, key: str, data: bytes, content_type: str) -> None:
        if self.fail:
            raise StorageError("down")
        self.objects[key] = (data, content_type)

    def get(self, key: str) -> bytes:
        if self.fail or key not in self.objects:
            raise StorageError("missing")
        return self.objects[key][0]

    def delete(self, keys: list[str]) -> None:
        for k in keys:
            self.objects.pop(k, None)

    def close(self) -> None:
        pass


def _ocr_answer(prompt: str) -> dict[str, object]:
    if prompt.startswith("Transcribe"):
        return {"pages": [{"page": 1, "text": "# Receipt\n\nPaid 48 EUR for the conference."}]}
    return {"answer": "x [S1]", "citations": ["S1"], "insufficient_evidence": False}


@pytest.fixture
def env(migrated_db: str) -> Iterator[tuple[TestClient, FakeGemini, MemoryStorage]]:
    fake = FakeGemini()
    fake.answer_fn = _ocr_answer
    storage = MemoryStorage()
    app = create_app(
        make_settings(database_url=SecretStr(migrated_db), max_ocr_documents_per_user_per_day=2)
    )
    app.state.gemini = fake.client()
    app.state.storage = storage
    with TestClient(app) as c:
        c.app.state.pool.wait(timeout=10)  # type: ignore[attr-defined]
        yield c, fake, storage


def _auth(c: TestClient, email: str) -> dict[str, str]:
    pw = "long-password-1"
    c.post("/api/v1/auth/register", json={"email": email, "password": pw})
    tok = c.post("/api/v1/auth/login", json={"email": email, "password": pw}).json()
    return {"Authorization": f"Bearer {tok['access_token']}"}


def _up(c: TestClient, h: dict[str, str], name: str, data: bytes) -> httpx.Response:
    return c.post("/api/v1/documents", files={"file": (name, data, "x/y")}, headers=h)


def test_image_ocr_store_download_delete(
    env: tuple[TestClient, FakeGemini, MemoryStorage],
) -> None:
    c, _fake, storage = env
    alice, bob = _auth(c, "a@example.com"), _auth(c, "b@example.com")
    r = _up(c, alice, "réçu 1.png", PNG)
    assert r.status_code == 201, r.text
    doc = r.json()
    assert doc["source_format"] == "image" and doc["content_type"] == "image/png"
    assert doc["has_original"] is True and "storage_key" not in doc
    assert doc["metadata"]["ocr"]["pages"] == 1 and doc["title"] == "Receipt"
    (key,) = storage.objects
    assert key.split("/")[0] != "" and "png" not in key  # random key, no filename

    # Searchable like any other document.
    hits = c.post(
        "/api/v1/search", headers=alice, json={"query": "conference EUR", "mode": "keyword"}
    ).json()
    assert hits["results"] and hits["results"][0]["document_id"] == doc["id"]

    dl = c.get(f"/api/v1/documents/{doc['id']}/file", headers=alice)
    assert dl.status_code == 200 and dl.content == PNG
    assert dl.headers["content-type"] == "image/png"
    assert dl.headers["content-disposition"].startswith('attachment; filename="r__u 1.png"')
    assert "filename*=UTF-8''r%C3%A9%C3%A7u%201.png" in dl.headers["content-disposition"]
    assert dl.headers["cache-control"] == "private, no-store"
    assert "sandbox" in dl.headers["content-security-policy"]

    assert c.get(f"/api/v1/documents/{doc['id']}/file", headers=bob).status_code == 404
    assert c.delete(f"/api/v1/documents/{doc['id']}", headers=bob).status_code == 404
    assert storage.objects  # untouched by bob

    assert c.delete(f"/api/v1/documents/{doc['id']}", headers=alice).status_code == 204
    assert storage.objects == {}


def test_replace_swaps_stored_file(env: tuple[TestClient, FakeGemini, MemoryStorage]) -> None:
    c, _fake, storage = env
    h = _auth(c, "a@example.com")
    doc = _up(c, h, "notes.md", MD).json()
    (old,) = storage.objects
    r = c.put(
        f"/api/v1/documents/{doc['id']}/file",
        files={"file": ("notes.md", MD + b"\nMore text about holidays.\n", "x/y")},
        headers=h,
    )
    assert r.status_code == 200, r.text
    (new,) = storage.objects
    assert new != old
    dl = c.get(f"/api/v1/documents/{doc['id']}/file", headers=h)
    assert dl.content.endswith(b"holidays.\n")


def test_storage_down_rejects_upload_without_leaving_rows(
    env: tuple[TestClient, FakeGemini, MemoryStorage],
) -> None:
    c, _fake, storage = env
    h = _auth(c, "a@example.com")
    storage.fail = True
    r = _up(c, h, "notes.md", MD)
    assert r.status_code == 503 and r.json()["error"]["code"] == "storage_unavailable"
    assert c.get("/api/v1/documents", headers=h).json()["total"] == 0
    storage.fail = False
    assert _up(c, h, "notes.md", MD).status_code == 201  # not blocked as a duplicate


def test_duplicate_upload_does_not_leave_orphan_object(
    env: tuple[TestClient, FakeGemini, MemoryStorage],
) -> None:
    c, _fake, storage = env
    h = _auth(c, "a@example.com")
    assert _up(c, h, "notes.md", MD).status_code == 201
    assert _up(c, h, "copy.md", MD).status_code == 409
    assert len(storage.objects) == 1


def test_daily_ocr_limit_only_affects_ocr_uploads(
    env: tuple[TestClient, FakeGemini, MemoryStorage],
) -> None:
    c, fake, _storage = env
    h = _auth(c, "a@example.com")
    assert _up(c, h, "a.pdf", make_pdf([[]])).status_code == 201  # scanned PDF -> OCR
    fake.answer_fn = lambda p: (
        {"pages": [{"page": 1, "text": "Second receipt, 12 EUR."}]}
        if p.startswith("Transcribe")
        else _ocr_answer(p)
    )
    assert _up(c, h, "b.png", PNG).status_code == 201
    third = _up(c, h, "c.png", PNG + b"\x01")
    assert third.status_code == 429 and third.json()["error"]["code"] == "ocr_limit_reached"
    assert _up(c, h, "notes.md", MD).status_code == 201  # normal files are unaffected


def test_without_storage_documents_have_no_original(migrated_db: str) -> None:
    app = create_app(make_settings(database_url=SecretStr(migrated_db)))
    with TestClient(app) as c:
        c.app.state.pool.wait(timeout=10)  # type: ignore[attr-defined]
        h = _auth(c, "a@example.com")
        doc = _up(c, h, "notes.md", MD).json()
        assert doc["has_original"] is False
        r = c.get(f"/api/v1/documents/{doc['id']}/file", headers=h)
        assert r.status_code == 404 and r.json()["error"]["code"] == "file_not_stored"
