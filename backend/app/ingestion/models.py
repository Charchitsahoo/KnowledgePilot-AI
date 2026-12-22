"""Data structures shared by the ingestion pipeline."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Literal

from app.ingestion.errors import IngestionTimeoutError

BlockKind = Literal["heading", "paragraph", "list_item", "table", "code"]
SourceFormat = Literal["pdf", "docx", "html", "markdown", "text", "csv", "image"]

BLOCK_KINDS: frozenset[str] = frozenset({"heading", "paragraph", "list_item", "table", "code"})


@dataclass(frozen=True)
class Block:
    """A structural unit of a document, in reading order.

    ``level`` is the heading level (1 = top) for headings and 0 otherwise.
    ``page`` is the 1-based source page, when the format has pages.
    For tables, the first line is the header row (repeated when a table is split).
    """

    kind: BlockKind
    text: str
    level: int = 0
    page: int | None = None

    def to_json(self) -> dict[str, Any]:
        d: dict[str, Any] = {"k": self.kind, "t": self.text}
        if self.level:
            d["l"] = self.level
        if self.page is not None:
            d["p"] = self.page
        return d

    @staticmethod
    def from_json(d: dict[str, Any]) -> Block:
        kind = str(d["k"])
        if kind not in BLOCK_KINDS:
            raise ValueError(f"unknown block kind {kind!r}")
        page = d.get("p")
        return Block(
            kind=kind,  # type: ignore[arg-type]
            text=str(d["t"]),
            level=int(d.get("l", 0)),
            page=int(page) if page is not None else None,
        )


@dataclass
class ExtractedDocument:
    format: SourceFormat
    blocks: list[Block]
    metadata: dict[str, Any] = field(default_factory=dict)  # title, author, created, ...
    page_count: int | None = None
    scanned_pages: int = 0  # PDF pages with (almost) no text layer: OCR candidates


@dataclass(frozen=True)
class Chunk:
    ordinal: int
    content: str
    heading_path: tuple[str, ...]
    page_start: int | None
    page_end: int | None
    token_count: int
    content_hash: str
    metadata: dict[str, Any]


class Deadline:
    """Cooperative timeout: long-running steps call ``check()`` periodically."""

    def __init__(self, seconds: float, clock: Any = time.monotonic) -> None:
        self._clock = clock
        self._seconds = seconds
        self._expires = clock() + seconds

    def restart(self) -> None:
        """Fresh budget for local work after a slow remote step (OCR has its own timeout)."""
        self._expires = self._clock() + self._seconds

    def check(self) -> None:
        if self._clock() > self._expires:
            raise IngestionTimeoutError()
