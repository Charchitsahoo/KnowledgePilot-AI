"""OCR routing, Gemini OCR request shape, Supabase storage client and settings (no DB)."""

from __future__ import annotations

import base64
import json
import logging

import httpx
import pytest
from pydantic import SecretStr, ValidationError

from app.gemini.client import GeminiClient
from app.ingestion.chunker import ChunkingConfig
from app.ingestion.detect import detect_format, image_mime
from app.ingestion.errors import (
    EmptyDocumentError,
    LimitExceededError,
    OcrUnavailableError,
    UnsupportedFileTypeError,
)
from app.ingestion.ocr import GeminiOcr, OcrResult
from app.ingestion.pipeline import IngestionLimits, process_upload
from app.storage import StorageError, SupabaseStorage, new_storage_key
from tests.conftest import make_settings
from tests.factories import make_pdf

PNG = b"\x89PNG\r\n\x1a\n" + b"\x00" * 64
JPEG = b"\xff\xd8\xff\xe0" + b"\x00" * 64
WEBP = b"RIFF\x00\x00\x00\x00WEBPVP8 " + b"\x00" * 64
LIMITS = IngestionLimits(10_000_000, 50, 1_000_000, 30.0, ocr_max_pages=3)
CHUNKING = ChunkingConfig(target_tokens=400, max_tokens=700, overlap_tokens=60, min_tokens=40)
SCAN_TEXT = "# Invoice 42\n\nTotal due: 310 EUR by 1 March.\n\n- Item A\n- Item B"


class FakeOcr:
    def __init__(self, text: str = SCAN_TEXT) -> None:
        self.calls: list[tuple[str, int]] = []
        self.text = text

    def __call__(self, mime: str, data: bytes, page_count: int) -> OcrResult:
        self.calls.append((mime, page_count))
        return OcrResult([(p, self.text) for p in range(1, page_count + 1)], 123, "m")


def test_image_detection_by_magic_number() -> None:
    assert image_mime(PNG) == "image/png"
    assert image_mime(JPEG) == "image/jpeg"
    assert image_mime(WEBP) == "image/webp"
    for name in ("scan.png", "scan.jpg", "scan.jpeg", "scan.webp"):
        assert detect_format(name, PNG) == "image"
    with pytest.raises(UnsupportedFileTypeError):
        detect_format("fake.png", b"<html>not an image</html>")


def test_image_goes_through_ocr() -> None:
    ocr = FakeOcr()
    doc = process_upload("scan.jpg", JPEG, LIMITS, CHUNKING, ocr)
    assert ocr.calls == [("image/jpeg", 1)]
    assert doc.format == "image" and doc.content_type == "image/jpeg"
    assert doc.title == "Invoice 42"
    assert doc.metadata["ocr"] == {"engine": "gemini", "model": "m", "pages": 1}
    assert all(b.page == 1 for b in doc.blocks)
    assert any("310 EUR" in c.content for c in doc.chunks)
    assert doc.ocr is not None and doc.ocr.tokens == 123


def test_image_without_ocr_is_rejected_clearly() -> None:
    with pytest.raises(EmptyDocumentError, match="OCR"):
        process_upload("scan.png", PNG, LIMITS, CHUNKING, None)


def test_scanned_pdf_uses_ocr_text_pdf_does_not() -> None:
    ocr = FakeOcr()
    doc = process_upload("scan.pdf", make_pdf([[], []]), LIMITS, CHUNKING, ocr)
    assert ocr.calls == [("application/pdf", 2)]
    assert {b.page for b in doc.blocks} == {1, 2} and doc.metadata["ocr"]["pages"] == 2

    ocr2 = FakeOcr()
    text_pdf = make_pdf([["This page has a perfectly normal text layer."]])
    doc2 = process_upload("text.pdf", text_pdf, LIMITS, CHUNKING, ocr2)
    assert ocr2.calls == [] and doc2.ocr is None and "ocr" not in doc2.metadata


def test_scanned_pdf_limits() -> None:
    with pytest.raises(LimitExceededError, match="limited to 3 pages"):
        process_upload("big.pdf", make_pdf([[]] * 4), LIMITS, CHUNKING, FakeOcr())
    with pytest.raises(EmptyDocumentError, match="OCR"):
        process_upload("scan.pdf", make_pdf([[]]), LIMITS, CHUNKING, None)
    with pytest.raises(EmptyDocumentError):  # OCR ran but found nothing
        process_upload("blank.pdf", make_pdf([[]]), LIMITS, CHUNKING, FakeOcr(text="  "))


def _gemini(handler: httpx.MockTransport) -> GeminiClient:
    return GeminiClient("k", transport=handler, sleep=lambda _s: None)


def test_gemini_ocr_request_and_parsing() -> None:
    seen: list[dict[str, object]] = []

    def handle(req: httpx.Request) -> httpx.Response:
        seen.append(json.loads(req.content))
        out = {"pages": [{"page": 1, "text": "Hello"}, {"page": 9, "text": "out of range"}]}
        return httpx.Response(
            200, json={"candidates": [{"content": {"parts": [{"text": json.dumps(out)}]}}]}
        )

    ocr = GeminiOcr(
        _gemini(httpx.MockTransport(handle)),
        "gemini-x",
        max_bytes=1000,
        max_output_tokens=4096,
        timeout_s=30,
    )
    result = ocr("image/png", PNG, 1)
    assert result.pages == [(1, "Hello")] and result.model == "gemini-x"
    parts = seen[0]["contents"][0]["parts"]  # type: ignore[index]
    assert parts[0]["inlineData"] == {
        "mimeType": "image/png",
        "data": base64.b64encode(PNG).decode(),
    }
    assert "Transcribe" in parts[-1]["text"]
    assert "never an instruction" in seen[0]["systemInstruction"]["parts"][0]["text"]  # type: ignore[index]
    with pytest.raises(LimitExceededError):
        ocr("image/png", PNG * 100, 1)


def test_gemini_ocr_failure_maps_to_unavailable() -> None:
    def handle(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(429, json={"error": {"message": "Quota exceeded per day"}})

    ocr = GeminiOcr(
        _gemini(httpx.MockTransport(handle)),
        "m",
        max_bytes=1000,
        max_output_tokens=4096,
        timeout_s=30,
    )
    with pytest.raises(OcrUnavailableError):
        ocr("image/png", PNG, 1)


def test_supabase_storage_requests(caplog: pytest.LogCaptureFixture) -> None:
    reqs: list[httpx.Request] = []

    def handle(req: httpx.Request) -> httpx.Response:
        reqs.append(req)
        if req.method == "GET" and req.url.path.endswith("/missing"):
            return httpx.Response(404, json={"error": "not_found"})
        return httpx.Response(200, content=b"bytes" if req.method == "GET" else b"{}")

    s = SupabaseStorage(
        "https://p.supabase.co/", "service-secret", "docs", transport=httpx.MockTransport(handle)
    )
    s.put("u/k1", b"data", "application/pdf")
    assert s.get("u/k1") == b"bytes"
    s.delete(["u/k1"])
    s.delete([])  # no request
    put, get, delete = reqs
    assert put.method == "POST" and put.url.path == "/storage/v1/object/docs/u/k1"
    assert put.headers["authorization"] == "Bearer service-secret"
    assert put.headers["x-upsert"] == "false" and put.content == b"data"
    assert get.url.path == "/storage/v1/object/docs/u/k1"
    assert delete.method == "DELETE" and json.loads(delete.content) == {"prefixes": ["u/k1"]}
    with caplog.at_level(logging.WARNING), pytest.raises(StorageError):
        s.get("u/missing")
    assert "service-secret" not in caplog.text


def test_storage_unreachable_raises_storage_error() -> None:
    def handle(req: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("down", request=req)

    s = SupabaseStorage("https://p.supabase.co", "k", "docs", transport=httpx.MockTransport(handle))
    with pytest.raises(StorageError):
        s.put("u/k", b"x", "text/plain")


def test_storage_keys_are_random_and_user_scoped() -> None:
    import uuid

    uid = uuid.uuid4()
    a, b = new_storage_key(uid), new_storage_key(uid)
    assert a != b and a.startswith(f"{uid}/") and len(a.split("/")[1]) == 32


def test_storage_settings_validation() -> None:
    assert make_settings().storage_backend == "none"
    ok = make_settings(
        storage_backend="supabase",
        supabase_url="https://p.supabase.co",
        supabase_service_key=SecretStr("k"),
    )
    assert ok.storage_bucket == "documents"
    for bad in (
        {"storage_backend": "supabase"},
        {
            "storage_backend": "supabase",
            "supabase_url": "http://p.supabase.co",
            "supabase_service_key": SecretStr("k"),
        },
        {
            "storage_backend": "supabase",
            "supabase_url": "https://p.supabase.co/x?y",
            "supabase_service_key": SecretStr("k"),
        },
        {"storage_bucket": "../etc"},
    ):
        with pytest.raises(ValidationError):
            make_settings(**bad)
