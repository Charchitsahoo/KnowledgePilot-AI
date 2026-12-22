"""Text normalisation and light structure recovery for plain-text-like sources."""

from __future__ import annotations

import re
import unicodedata
from collections import Counter

from app.ingestion.models import Block

# C0/C1 control characters except tab and newline; also zero-width and BOM characters.
_CONTROL_RE = re.compile(r"[\x00-\x08\x0b-\x1f\x7f-\x9f\u200b-\u200d\u2060\ufeff]")
_SPACES_RE = re.compile(r"[ \t\u00a0\u2000-\u200a\u202f\u205f\u3000]+")
_HYPHEN_BREAK_RE = re.compile(r"(\w)-\n(\w)")
_MANY_NEWLINES_RE = re.compile(r"\n{3,}")
_LIST_ITEM_RE = re.compile(r"^([-*\u2022\u25aa\u25cf]|\d+[.)])\s+")
_NUMBERED_HEADING_RE = re.compile(r"^(\d+(?:\.\d+){0,4})(\.?)\s+(\S.*)$")


def normalize_text(text: str) -> str:
    """Unicode NFKC (folds ligatures like 'ﬁ'), strip control chars, tidy whitespace."""
    text = unicodedata.normalize("NFKC", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = _CONTROL_RE.sub("", text)
    text = _SPACES_RE.sub(" ", text)
    text = "\n".join(line.strip() for line in text.split("\n"))
    return _MANY_NEWLINES_RE.sub("\n\n", text).strip()


def normalize_inline(text: str) -> str:
    """Normalise text that must stay on one line (headings, cells)."""
    return " ".join(normalize_text(text).split())


def dehyphenate(text: str) -> str:
    """Join words split across lines with a hyphen ('retrie-\\nval' -> 'retrieval')."""
    return _HYPHEN_BREAK_RE.sub(r"\1\2", text)


def _line_signature(line: str) -> str:
    # Short lines (page numbers, "Page 3 of 10", dates) match ignoring digits;
    # longer lines must repeat exactly, so similar body sentences are never dropped.
    s = line.strip().lower()
    return re.sub(r"\d+", "#", s) if len(s) <= 40 else s


def _edge_indices(n: int, edge_lines: int) -> set[int]:
    k = edge_lines if n > 2 * edge_lines else 1  # short pages: only first/last line
    return set(range(min(k, n))) | set(range(max(n - k, 0), n))


def strip_repeated_lines(
    pages: list[str], edge_lines: int = 2, min_ratio: float = 0.6
) -> list[str]:
    """Remove running headers/footers: lines at the top/bottom of a page that recur
    (short lines ignoring digits, e.g. page numbers) on at least ``min_ratio`` of pages."""
    if len(pages) < 3:
        return pages
    split_pages = [[ln for ln in p.split("\n") if ln.strip()] for p in pages]
    counts: Counter[str] = Counter()
    for lines in split_pages:
        counts.update({_line_signature(lines[i]) for i in _edge_indices(len(lines), edge_lines)})
    threshold = max(2, int(len(pages) * min_ratio))
    repeated = {sig for sig, n in counts.items() if n >= threshold}
    cleaned: list[str] = []
    for lines in split_pages:
        edges = _edge_indices(len(lines), edge_lines)
        cleaned.append(
            "\n".join(
                ln
                for i, ln in enumerate(lines)
                if not (i in edges and _line_signature(ln) in repeated)
            )
        )
    return cleaned


def _looks_like_heading(line: str) -> tuple[bool, int]:
    """Conservative heading heuristic for formats without markup (PDF, TXT)."""
    s = line.strip()
    if not s or len(s) > 100 or s.endswith((".", ",", ";", ":", "?", "!")):
        return False, 0
    m = _NUMBERED_HEADING_RE.match(s)
    if m:
        numbers, trailing_dot, rest = m.groups()
        if "." not in numbers and trailing_dot:
            return False, 0  # "1. Something" is treated as a list item
        if rest[:1].islower() or len(rest.split()) > 12:
            return False, 0
        return True, min(numbers.count(".") + 1, 6)
    letters = [c for c in s if c.isalpha()]
    if len(letters) >= 4 and all(c.isupper() for c in letters) and len(s.split()) <= 12:
        return True, 1
    return False, 0


def blocks_from_plain_text(text: str, page: int | None = None) -> list[Block]:
    """Split text into paragraph/heading/list blocks using blank lines and simple cues."""
    blocks: list[Block] = []
    text = dehyphenate(text)
    for para in re.split(r"\n\s*\n", text):
        lines = [ln.strip() for ln in para.split("\n") if ln.strip()]
        if not lines:
            continue
        buf: list[str] = []
        for ln in lines:
            is_heading, level = _looks_like_heading(ln)
            # A heading starts a paragraph or follows a line that ends a sentence.
            if is_heading and (not buf or buf[-1].endswith((".", "!", "?", ":"))):
                _flush_paragraph(buf, blocks, page)
                blocks.append(Block("heading", ln, level=level, page=page))
            elif _LIST_ITEM_RE.match(ln):
                _flush_paragraph(buf, blocks, page)
                blocks.append(Block("list_item", ln, page=page))
            else:
                buf.append(ln)
        _flush_paragraph(buf, blocks, page)
    return blocks


def _flush_paragraph(buf: list[str], blocks: list[Block], page: int | None) -> None:
    if buf:
        blocks.append(Block("paragraph", " ".join(buf), page=page))
        buf.clear()
