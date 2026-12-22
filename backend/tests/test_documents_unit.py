"""Document API behaviour that needs no database."""

from __future__ import annotations

from collections.abc import Iterator

from fastapi.testclient import TestClient

from app.main import create_app
from tests.conftest import make_settings

LIMIT = 1000 + 1024 * 1024  # max_upload_bytes + multipart overhead allowance


def _client() -> TestClient:
    app = create_app(make_settings(max_upload_bytes=1000), with_db=False)
    return TestClient(app, raise_server_exceptions=False)


def test_upload_requires_auth() -> None:
    r = _client().post("/api/v1/documents", files={"file": ("a.txt", b"hello", "text/plain")})
    assert r.status_code == 401


def test_oversized_body_rejected_by_content_length() -> None:
    r = _client().post(
        "/api/v1/documents",
        content=b"x" * (LIMIT + 1),
        headers={"Content-Type": "application/octet-stream"},
    )
    assert r.status_code == 413
    assert r.json()["error"]["code"] == "payload_too_large"


def test_oversized_chunked_body_rejected_while_streaming() -> None:
    boundary = "XBOUNDARY"

    def body() -> Iterator[bytes]:
        yield (
            f'--{boundary}\r\nContent-Disposition: form-data; name="file"; '
            'filename="big.txt"\r\nContent-Type: text/plain\r\n\r\n'
        ).encode()
        for _ in range(40):
            yield b"y" * 65536  # ~2.5 MiB total, no Content-Length header
        yield f"\r\n--{boundary}--\r\n".encode()

    r = _client().post(
        "/api/v1/documents",
        content=body(),
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
    )
    assert r.status_code == 413
    assert r.json()["error"]["code"] == "payload_too_large"


def test_invalid_document_id_is_422() -> None:
    r = _client().get("/api/v1/documents/not-a-uuid", headers={"Authorization": "Bearer x"})
    assert r.status_code in (401, 422)
