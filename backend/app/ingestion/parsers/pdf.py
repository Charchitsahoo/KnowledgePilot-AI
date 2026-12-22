"""PDF text-layer extraction with pypdf (pure Python). Scanned pages are counted so the
pipeline can route the file to OCR."""

from __future__ import annotations

import io
import logging
from datetime import datetime
from typing import Any

from pypdf import PdfReader
from pypdf.errors import PyPdfError

from app.ingestion.errors import EmptyDocumentError, ExtractionError, LimitExceededError
from app.ingestion.models import Deadline, ExtractedDocument
from app.ingestion.preprocess import blocks_from_plain_text, normalize_text, strip_repeated_lines

logger = logging.getLogger(__name__)
logging.getLogger("pypdf").setLevel(logging.ERROR)  # malformed PDFs are noisy


def _meta(reader: PdfReader) -> dict[str, Any]:
    out: dict[str, Any] = {}
    try:
        info = reader.metadata
    except Exception:  # noqa: BLE001 - broken metadata must not fail extraction
        return out
    if not info:
        return out
    if info.title and str(info.title).strip():
        out["title"] = normalize_text(str(info.title))[:300]
    if info.author and str(info.author).strip():
        out["author"] = normalize_text(str(info.author))[:300]
    try:
        created = info.creation_date
    except Exception:  # noqa: BLE001
        created = None
    if isinstance(created, datetime):
        out["created"] = created.isoformat()
    return out


_MIN_PAGE_CHARS = 20  # fewer non-space characters than this: treat the page as scanned


def parse_pdf(
    data: bytes, *, max_pages: int, deadline: Deadline, allow_empty: bool = False
) -> ExtractedDocument:
    try:
        reader = PdfReader(io.BytesIO(data), strict=False)
        if reader.is_encrypted:
            # Many PDFs are "encrypted" with an empty user password; anything else is rejected.
            try:
                if not reader.decrypt(""):
                    raise ExtractionError("Password-protected PDFs are not supported")
            except (PyPdfError, NotImplementedError) as exc:
                raise ExtractionError("Password-protected PDFs are not supported") from exc
        page_count = len(reader.pages)
    except ExtractionError:
        raise
    except Exception as exc:  # noqa: BLE001 - pypdf raises many exception types
        raise ExtractionError() from exc

    if page_count > max_pages:
        raise LimitExceededError(f"PDF has {page_count} pages; the limit is {max_pages}")

    pages: list[str] = []
    for page in reader.pages:
        deadline.check()
        try:
            pages.append(normalize_text(page.extract_text() or ""))
        except Exception:  # noqa: BLE001 - skip an unreadable page, keep the rest
            logger.info("pdf page extraction failed; skipping page")
            pages.append("")

    scanned = sum(1 for t in pages if len("".join(t.split())) < _MIN_PAGE_CHARS)
    pages = strip_repeated_lines(pages)
    blocks = []
    for number, text in enumerate(pages, start=1):
        blocks.extend(blocks_from_plain_text(text, page=number))
    if not blocks and not allow_empty:
        raise EmptyDocumentError("No extractable text found (scanned PDF and OCR unavailable)")
    return ExtractedDocument(
        "pdf", blocks, _meta(reader), page_count=page_count, scanned_pages=scanned
    )
