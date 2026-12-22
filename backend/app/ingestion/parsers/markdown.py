"""Markdown extraction with a small line-based parser (no dependency).

Recognises front matter, ATX and setext headings, fenced code, lists, tables,
block quotes and paragraphs. Inline markup is lightly stripped.
"""

from __future__ import annotations

import re
from typing import Any

from app.ingestion.errors import EmptyDocumentError
from app.ingestion.models import Block, Deadline, ExtractedDocument
from app.ingestion.preprocess import normalize_inline, normalize_text

_ATX_RE = re.compile(r"^(#{1,6})\s+(.*?)\s*#*\s*$")
_FENCE_RE = re.compile(r"^(```|~~~)")
_LIST_RE = re.compile(r"^\s{0,3}([-*+]|\d+[.)])\s+")
_TABLE_SEP_RE = re.compile(r"^\s*\|?\s*:?-{3,}:?\s*(\|\s*:?-{3,}:?\s*)*\|?\s*$")
_LINK_RE = re.compile(r"!?\[([^\]]*)\]\([^)]*\)")
_EMPH_RE = re.compile(r"(\*\*|__|\*|_|`)(\S(?:.*?\S)?)\1")


def _inline(text: str) -> str:
    text = _LINK_RE.sub(r"\1", text)
    return _EMPH_RE.sub(r"\2", text)


def _front_matter(lines: list[str]) -> tuple[dict[str, Any], int]:
    if not lines or lines[0].strip() != "---":
        return {}, 0
    meta: dict[str, Any] = {}
    for i in range(1, min(len(lines), 100)):
        line = lines[i]
        if line.strip() in ("---", "..."):
            return meta, i + 1
        key, sep, value = line.partition(":")
        if sep and key.strip().lower() in ("title", "author", "date"):
            v = value.strip().strip("'\"")
            if v:
                meta["created" if key.strip().lower() == "date" else key.strip().lower()] = v[:300]
    return {}, 0  # unterminated: treat as content


def parse_markdown(text: str, *, deadline: Deadline) -> ExtractedDocument:
    lines = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    metadata, i = _front_matter(lines)
    blocks: list[Block] = []
    para: list[str] = []

    def flush() -> None:
        if para:
            t = normalize_text(_inline(" ".join(para)))
            if t:
                blocks.append(Block("paragraph", t))
            para.clear()

    n = len(lines)
    while i < n:
        if i % 500 == 0:
            deadline.check()
        line = lines[i]
        stripped = line.strip()

        if _FENCE_RE.match(stripped):
            flush()
            fence = stripped[:3]
            body: list[str] = []
            i += 1
            while i < n and not lines[i].strip().startswith(fence):
                body.append(lines[i])
                i += 1
            code = "\n".join(body).strip("\n")
            if code.strip():
                blocks.append(Block("code", code))
            i += 1
            continue

        m = _ATX_RE.match(stripped)
        if m:
            flush()
            t = normalize_inline(_inline(m.group(2)))
            if t:
                blocks.append(Block("heading", t, level=len(m.group(1))))
            i += 1
            continue

        if (
            stripped
            and i + 1 < n
            and re.match(r"^(=+|-+)\s*$", lines[i + 1].strip())
            and not para
            and not _LIST_RE.match(line)
        ):
            flush()
            level = 1 if lines[i + 1].strip().startswith("=") else 2
            blocks.append(Block("heading", normalize_inline(_inline(stripped)), level=level))
            i += 2
            continue

        if stripped.startswith("|") and i + 1 < n and _TABLE_SEP_RE.match(lines[i + 1]):
            flush()
            rows = [stripped]
            i += 2
            while i < n and lines[i].strip().startswith("|"):
                rows.append(lines[i].strip())
                i += 1
            cleaned = [
                " | ".join(normalize_inline(_inline(c)) for c in r.strip("|").split("|"))
                for r in rows
            ]
            blocks.append(Block("table", "\n".join(cleaned)))
            continue

        if _LIST_RE.match(line):
            flush()
            item = [_LIST_RE.sub("", line, count=1)]
            i += 1
            while (
                i < n
                and lines[i].strip()
                and lines[i].startswith(("  ", "\t"))
                and not _LIST_RE.match(lines[i])
            ):
                item.append(lines[i].strip())
                i += 1
            t = normalize_text(_inline(" ".join(item)))
            if t:
                blocks.append(Block("list_item", "- " + t))
            continue

        if not stripped:
            flush()
        else:
            para.append(stripped.lstrip("> ").strip() if stripped.startswith(">") else stripped)
        i += 1
    flush()

    if "title" not in metadata:
        first_h1 = next((b.text for b in blocks if b.kind == "heading" and b.level == 1), None)
        if first_h1:
            metadata["title"] = first_h1[:300]
    if not blocks:
        raise EmptyDocumentError()
    return ExtractedDocument("markdown", blocks, metadata)
