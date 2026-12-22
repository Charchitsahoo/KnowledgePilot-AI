"""File-type detection and decoding.

The client's Content-Type header is never trusted. The extension must be on the allowlist
and the bytes must match it: binary formats are checked by magic number and structure,
text formats must decode cleanly and must not look binary.
"""

from __future__ import annotations

import io
import os
import re
import unicodedata
import zipfile

from app.ingestion.errors import ExtractionError, UnsupportedFileTypeError
from app.ingestion.models import SourceFormat

EXTENSIONS: dict[str, SourceFormat] = {
    ".pdf": "pdf",
    ".docx": "docx",
    ".html": "html",
    ".htm": "html",
    ".md": "markdown",
    ".markdown": "markdown",
    ".txt": "text",
    ".csv": "csv",
    ".png": "image",
    ".jpg": "image",
    ".jpeg": "image",
    ".webp": "image",
}

# Images are identified by magic number; the extension only has to be an image one.
_IMAGE_MAGIC: tuple[tuple[bytes, str], ...] = (
    (b"\x89PNG\r\n\x1a\n", "image/png"),
    (b"\xff\xd8\xff", "image/jpeg"),
)


def image_mime(data: bytes) -> str | None:
    for magic, mime in _IMAGE_MAGIC:
        if data.startswith(magic):
            return mime
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    return None


MIME_TYPES: dict[SourceFormat, str] = {
    "pdf": "application/pdf",
    "docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    "html": "text/html",
    "markdown": "text/markdown",
    "text": "text/plain",
    "csv": "text/csv",
    "image": "image/png",  # placeholder; the real type comes from image_mime()
}

_TEXT_FORMATS: frozenset[SourceFormat] = frozenset({"html", "markdown", "text", "csv"})


def sanitize_filename(filename: str | None) -> str:
    name = os.path.basename((filename or "").replace("\\", "/"))
    name = unicodedata.normalize("NFKC", name)
    name = re.sub(r"[\x00-\x1f\x7f]", "", name).strip().strip(".")
    if len(name) > 200:
        stem, ext = os.path.splitext(name)
        name = stem[: 200 - len(ext)] + ext
    return name or "untitled"


def detect_format(filename: str, data: bytes) -> SourceFormat:
    ext = os.path.splitext(filename.lower())[1]
    fmt = EXTENSIONS.get(ext)
    if fmt is None:
        raise UnsupportedFileTypeError()
    if fmt == "pdf":
        if b"%PDF-" not in data[:1024]:
            raise UnsupportedFileTypeError("File content does not match the .pdf extension")
    elif fmt == "image":
        if image_mime(data) is None:
            raise UnsupportedFileTypeError("File content is not a PNG, JPEG or WebP image")
    elif fmt == "docx":
        if not data.startswith(b"PK\x03\x04"):
            raise UnsupportedFileTypeError("File content does not match the .docx extension")
        try:
            with zipfile.ZipFile(io.BytesIO(data)) as zf:
                if "word/document.xml" not in zf.namelist():
                    raise UnsupportedFileTypeError("Not a Word (.docx) document")
        except zipfile.BadZipFile as exc:
            raise ExtractionError() from exc
    elif data.startswith((b"%PDF-", b"PK\x03\x04")):
        raise UnsupportedFileTypeError("Binary content uploaded with a text file extension")
    return fmt


def decode_text(data: bytes) -> str:
    """Decode a text upload: UTF-8 (with/without BOM), UTF-16 with BOM, else cp1252.
    Rejects content that looks binary."""
    if data.startswith((b"\xff\xfe", b"\xfe\xff")):
        try:
            text = data.decode("utf-16")
        except UnicodeDecodeError as exc:
            raise ExtractionError("Could not decode the text file") from exc
    else:
        if b"\x00" in data[:8192]:
            raise UnsupportedFileTypeError("File appears to be binary, not text")
        try:
            text = data.decode("utf-8-sig")
        except UnicodeDecodeError:
            try:
                text = data.decode("cp1252")
            except UnicodeDecodeError as exc:
                raise ExtractionError("Could not decode the text file (use UTF-8)") from exc
    sample = text[:8192]
    if sample:
        control = sum(1 for c in sample if unicodedata.category(c) == "Cc" and c not in "\n\r\t")
        if control / len(sample) > 0.05:
            raise UnsupportedFileTypeError("File appears to be binary, not text")
    return text


def is_text_format(fmt: SourceFormat) -> bool:
    return fmt in _TEXT_FORMATS
