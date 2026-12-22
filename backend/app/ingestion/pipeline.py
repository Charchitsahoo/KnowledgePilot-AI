"""Ingestion pipeline: bytes -> validated format -> structured blocks -> metadata -> chunks.

Runs synchronously inside the request, bounded by size, page, character, chunk and time
limits. Pure (no database access), so it is easy to test and reason about.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Any

from app.ingestion.chunker import ChunkingConfig, chunk_blocks
from app.ingestion.detect import MIME_TYPES, decode_text, detect_format, image_mime
from app.ingestion.errors import EmptyDocumentError, FileTooLargeError, LimitExceededError
from app.ingestion.models import Block, Chunk, Deadline, ExtractedDocument, SourceFormat
from app.ingestion.ocr import OcrEngine, OcrResult, blocks_from_ocr
from app.ingestion.parsers.docx import parse_docx
from app.ingestion.parsers.html import parse_html
from app.ingestion.parsers.markdown import parse_markdown
from app.ingestion.parsers.pdf import parse_pdf
from app.ingestion.parsers.simple import parse_csv, parse_text

EXTRACTOR_VERSION = "1"
_MAX_OUTLINE = 100


@dataclass(frozen=True)
class IngestionLimits:
    max_upload_bytes: int
    max_pdf_pages: int
    max_extracted_chars: int
    timeout_s: float
    ocr_max_pages: int = 20


@dataclass
class ProcessedDocument:
    format: SourceFormat
    content_type: str
    content_hash: str  # sha256 of raw bytes
    text_hash: str  # sha256 of normalised extracted text (cross-format dedup)
    title: str
    metadata: dict[str, Any]
    blocks: list[Block]
    chunks: list[Chunk]
    char_count: int
    ocr: OcrResult | None = None  # set when text came from OCR (for usage accounting)

    @property
    def token_count(self) -> int:
        return sum(c.token_count for c in self.chunks)


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _ocr_document(
    fmt: SourceFormat,
    mime: str,
    data: bytes,
    pages: int,
    ocr: OcrEngine,
    deadline: Deadline,
    metadata: dict[str, Any],
) -> tuple[ExtractedDocument, OcrResult]:
    result = ocr(mime, data, pages)
    deadline.restart()
    blocks = blocks_from_ocr(result, deadline)
    meta = {**metadata, "ocr": {"engine": "gemini", "model": result.model, "pages": pages}}
    return ExtractedDocument(fmt, blocks, meta, page_count=pages), result


def extract(
    filename: str,
    data: bytes,
    limits: IngestionLimits,
    deadline: Deadline,
    ocr: OcrEngine | None = None,
) -> tuple[ExtractedDocument, OcrResult | None]:
    """Parse a file. Scanned PDFs (most pages without a text layer) and images go to OCR."""
    if len(data) > limits.max_upload_bytes:
        raise FileTooLargeError()
    if not data:
        raise EmptyDocumentError("The file is empty")
    fmt = detect_format(filename, data)
    if fmt == "image":
        mime = image_mime(data) or "image/png"
        if ocr is None:
            raise EmptyDocumentError("Images need text recognition (OCR), which is not enabled")
        return _ocr_document("image", mime, data, 1, ocr, deadline, {})
    if fmt == "pdf":
        doc = parse_pdf(data, max_pages=limits.max_pdf_pages, deadline=deadline, allow_empty=True)
        pages = doc.page_count or 0
        mostly_scanned = pages > 0 and doc.scanned_pages * 2 > pages
        if doc.blocks and not mostly_scanned:
            return doc, None
        if ocr is None or pages > limits.ocr_max_pages:
            if doc.blocks:  # partial text layer: better than nothing
                return doc, None
            if ocr is None:
                raise EmptyDocumentError(
                    "No extractable text found. This looks like a scanned PDF and text "
                    "recognition (OCR) is not enabled"
                )
            raise LimitExceededError(
                f"Scanned PDF has {pages} pages; text recognition is limited to "
                f"{limits.ocr_max_pages} pages"
            )
        return _ocr_document("pdf", "application/pdf", data, pages, ocr, deadline, doc.metadata)
    if fmt == "docx":
        return parse_docx(data, deadline=deadline), None
    text = decode_text(data)
    if len(text) > limits.max_extracted_chars:
        raise LimitExceededError("The document contains too much text")
    parser = {"html": parse_html, "markdown": parse_markdown, "csv": parse_csv}.get(fmt, parse_text)
    return parser(text, deadline=deadline), None


def _text_hash(blocks: list[Block]) -> str:
    joined = "\n".join(" ".join(b.text.split()).lower() for b in blocks)
    return sha256(joined.encode("utf-8"))


def build_metadata(
    doc: ExtractedDocument, filename: str, blocks: list[Block]
) -> tuple[str, dict[str, Any]]:
    meta = dict(doc.metadata)
    title = str(meta.pop("title", "") or "").strip()
    if not title:
        first_heading = next((b.text for b in blocks if b.kind == "heading"), "")
        title = first_heading or filename.rsplit(".", 1)[0]
    text = " ".join(b.text for b in blocks)
    meta.update(
        {
            "format": doc.format,
            "original_filename": filename,
            "page_count": doc.page_count,
            "word_count": len(text.split()),
            "char_count": len(text),
            "block_count": len(blocks),
            "outline": [
                {"level": b.level, "text": b.text[:200]} for b in blocks if b.kind == "heading"
            ][:_MAX_OUTLINE],
            "has_tables": any(b.kind == "table" for b in blocks),
            "extractor_version": EXTRACTOR_VERSION,
        }
    )
    return title[:300], meta


def process_upload(
    filename: str,
    data: bytes,
    limits: IngestionLimits,
    chunking: ChunkingConfig,
    ocr: OcrEngine | None = None,
) -> ProcessedDocument:
    deadline = Deadline(limits.timeout_s)
    doc, ocr_result = extract(filename, data, limits, deadline, ocr)
    blocks = [b for b in doc.blocks if b.text.strip()]
    char_count = sum(len(b.text) for b in blocks)
    if char_count == 0:
        raise EmptyDocumentError()
    if char_count > limits.max_extracted_chars:
        raise LimitExceededError("The document contains too much text")
    title, metadata = build_metadata(doc, filename, blocks)
    chunks = chunk_blocks(blocks, chunking, deadline)
    if not chunks:
        raise EmptyDocumentError()
    return ProcessedDocument(
        format=doc.format,
        content_type=(image_mime(data) or "image/png")
        if doc.format == "image"
        else MIME_TYPES[doc.format],
        content_hash=sha256(data),
        text_hash=_text_hash(blocks),
        title=title,
        metadata=metadata,
        blocks=blocks,
        chunks=chunks,
        char_count=char_count,
        ocr=ocr_result,
    )


def rechunk(blocks: list[Block], chunking: ChunkingConfig, timeout_s: float) -> list[Chunk]:
    """Re-index from stored blocks (no original file needed)."""
    chunks = chunk_blocks(blocks, chunking, Deadline(timeout_s))
    if not chunks:
        raise EmptyDocumentError()
    return chunks
