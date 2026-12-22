"""HTML extraction with BeautifulSoup's built-in parser (no lxml).

Scripts, styles, navigation and other boilerplate are dropped; block elements are
emitted in document order. Nothing from the page is executed or fetched.
"""

from __future__ import annotations

from typing import Any

from bs4 import BeautifulSoup, Tag

from app.ingestion.errors import EmptyDocumentError
from app.ingestion.models import Block, Deadline, ExtractedDocument
from app.ingestion.preprocess import blocks_from_plain_text, normalize_inline, normalize_text

_DROP = [
    "script",
    "style",
    "noscript",
    "template",
    "iframe",
    "svg",
    "canvas",
    "form",
    "nav",
    "header",
    "footer",
    "aside",
    "button",
    "select",
    "object",
    "embed",
]
_HEADINGS = {f"h{i}": i for i in range(1, 7)}
_BLOCKS = set(_HEADINGS) | {"p", "li", "pre", "blockquote", "table", "dt", "dd", "figcaption"}


def _table_text(table: Tag) -> str:
    rows: list[str] = []
    for tr in table.find_all("tr"):
        cells = [normalize_inline(c.get_text(" ")) for c in tr.find_all(["th", "td"])]
        if any(cells):
            rows.append(" | ".join(cells))
    return "\n".join(rows)


def _has_block_ancestor(el: Tag) -> bool:
    parent = el.parent
    while isinstance(parent, Tag):
        if parent.name in _BLOCKS:
            return True
        parent = parent.parent
    return False


def parse_html(text: str, *, deadline: Deadline) -> ExtractedDocument:
    soup = BeautifulSoup(text, "html.parser")
    metadata: dict[str, Any] = {}
    if soup.title and soup.title.string and soup.title.string.strip():
        metadata["title"] = normalize_inline(soup.title.string)[:300]
    for name in ("author", "description"):
        tag = soup.find("meta", attrs={"name": name})
        if isinstance(tag, Tag):
            content = tag.get("content")
            if isinstance(content, str) and content.strip():
                metadata[name] = normalize_inline(content)[:500]
    lang_root = soup.find("html")
    if isinstance(lang_root, Tag):
        lang = lang_root.get("lang")
        if isinstance(lang, str) and lang.strip():
            metadata["language"] = lang.strip()[:20]

    for el in soup.find_all(_DROP):
        el.decompose()
    root = soup.body or soup

    blocks: list[Block] = []
    for i, el in enumerate(root.find_all(list(_BLOCKS))):
        if i % 200 == 0:
            deadline.check()
        if not isinstance(el, Tag) or _has_block_ancestor(el):
            continue
        name = el.name
        if name in _HEADINGS:
            t = normalize_inline(el.get_text(" "))
            if t:
                blocks.append(Block("heading", t, level=_HEADINGS[name]))
        elif name == "table":
            t = _table_text(el)
            if t:
                blocks.append(Block("table", t))
        elif name == "pre":
            t = el.get_text().strip("\n")
            if t.strip():
                blocks.append(Block("code", t))
        else:
            t = normalize_text(el.get_text(" "))
            if t:
                blocks.append(Block("list_item" if name == "li" else "paragraph", t))

    if not blocks:  # e.g. text directly inside <div>s
        blocks = blocks_from_plain_text(normalize_text(root.get_text("\n")))
    if not blocks:
        raise EmptyDocumentError()
    return ExtractedDocument("html", blocks, metadata)
