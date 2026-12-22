"""DOCX extraction using the standard library zip reader and defusedxml.

Avoids python-docx/lxml. defusedxml blocks XXE and entity-expansion attacks, and the
declared uncompressed sizes are checked before decompression (zip-bomb guard).
"""

from __future__ import annotations

import io
import re
import zipfile
from typing import Any
from xml.etree.ElementTree import Element  # noqa: S405 - only the type, parsing is defused

from defusedxml import ElementTree as SafeET

from app.ingestion.errors import EmptyDocumentError, ExtractionError, LimitExceededError
from app.ingestion.models import Block, Deadline, ExtractedDocument
from app.ingestion.preprocess import normalize_inline, normalize_text

W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
_CORE_NS = {
    "dc": "http://purl.org/dc/elements/1.1/",
    "dcterms": "http://purl.org/dc/terms/",
}
_MAX_XML_BYTES = 50 * 1024 * 1024
_MAX_RATIO = 200  # uncompressed / compressed
_HEADING_NAME_RE = re.compile(r"^heading\s*(\d)$")


def _read(zf: zipfile.ZipFile, name: str) -> bytes | None:
    try:
        info = zf.getinfo(name)
    except KeyError:
        return None
    if info.file_size > _MAX_XML_BYTES or (
        info.compress_size and info.file_size / info.compress_size > _MAX_RATIO
    ):
        raise LimitExceededError("DOCX content is too large or suspiciously compressed")
    return zf.read(info)


def _parse_xml(raw: bytes) -> Element:
    try:
        root: Element = SafeET.fromstring(raw)
    except Exception as exc:  # noqa: BLE001 - includes defusedxml security errors
        raise ExtractionError() from exc
    return root


def _style_names(zf: zipfile.ZipFile) -> dict[str, str]:
    raw = _read(zf, "word/styles.xml")
    if raw is None:
        return {}
    names: dict[str, str] = {}
    for style in _parse_xml(raw).iter(f"{W}style"):
        sid = style.get(f"{W}styleId")
        name_el = style.find(f"{W}name")
        if sid and name_el is not None:
            names[sid] = (name_el.get(f"{W}val") or "").strip().lower()
    return names


def _paragraph_text(p: Element) -> str:
    parts: list[str] = []
    for el in p.iter():
        if el.tag == f"{W}t" and el.text:
            parts.append(el.text)
        elif el.tag == f"{W}tab":
            parts.append("\t")
        elif el.tag in (f"{W}br", f"{W}cr"):
            parts.append("\n")
    return "".join(parts)


def _heading_level(p: Element, styles: dict[str, str]) -> int:
    ppr = p.find(f"{W}pPr")
    if ppr is None:
        return 0
    style_el = ppr.find(f"{W}pStyle")
    style_id = style_el.get(f"{W}val", "") if style_el is not None else ""
    name = styles.get(style_id, style_id.lower())
    if name == "title":
        return 1
    m = _HEADING_NAME_RE.match(name)
    if m:
        return max(1, min(int(m.group(1)), 6))
    outline = ppr.find(f"{W}outlineLvl")
    if outline is not None:
        try:
            return max(1, min(int(outline.get(f"{W}val", "9")) + 1, 6))
        except ValueError:
            return 0
    return 0


def _is_list_item(p: Element) -> bool:
    ppr = p.find(f"{W}pPr")
    return ppr is not None and ppr.find(f"{W}numPr") is not None


def _table_text(tbl: Element) -> str:
    rows: list[str] = []
    for tr in tbl.iter(f"{W}tr"):
        cells = [
            normalize_inline(" ".join(_paragraph_text(p) for p in tc.iter(f"{W}p")))
            for tc in tr.findall(f"{W}tc")
        ]
        if any(cells):
            rows.append(" | ".join(cells))
    return "\n".join(rows)


def _core_metadata(zf: zipfile.ZipFile) -> dict[str, Any]:
    raw = _read(zf, "docProps/core.xml")
    if raw is None:
        return {}
    root = _parse_xml(raw)
    out: dict[str, Any] = {}
    for key, path in (
        ("title", "dc:title"),
        ("author", "dc:creator"),
        ("created", "dcterms:created"),
    ):
        el = root.find(path, _CORE_NS)
        if el is not None and el.text and el.text.strip():
            out[key] = normalize_inline(el.text)[:300]
    return out


def parse_docx(data: bytes, *, deadline: Deadline) -> ExtractedDocument:
    try:
        zf = zipfile.ZipFile(io.BytesIO(data))
    except zipfile.BadZipFile as exc:
        raise ExtractionError() from exc
    with zf:
        raw = _read(zf, "word/document.xml")
        if raw is None:
            raise ExtractionError("Not a Word (.docx) document")
        styles = _style_names(zf)
        body = _parse_xml(raw).find(f"{W}body")
        metadata = _core_metadata(zf)

    blocks: list[Block] = []
    if body is not None:
        for i, el in enumerate(body):
            if i % 200 == 0:
                deadline.check()
            if el.tag == f"{W}p":
                level = _heading_level(el, styles)
                if level:
                    text = normalize_inline(_paragraph_text(el))
                    if text:
                        blocks.append(Block("heading", text, level=level))
                    continue
                text = normalize_text(_paragraph_text(el))
                if text:
                    blocks.append(Block("list_item" if _is_list_item(el) else "paragraph", text))
            elif el.tag == f"{W}tbl":
                text = _table_text(el)
                if text:
                    blocks.append(Block("table", text))
    if not blocks:
        raise EmptyDocumentError()
    return ExtractedDocument("docx", blocks, metadata)
