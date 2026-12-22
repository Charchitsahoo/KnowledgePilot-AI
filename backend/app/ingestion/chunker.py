"""Structure-aware chunking.

Rules:
* Headings are section boundaries: a chunk never spans two sections, and every chunk
  records its heading path (e.g. ``("Guide", "Install", "Windows")``).
* Blocks are packed into a chunk until ``target_tokens``; a chunk never exceeds
  ``max_tokens``.
* Oversized blocks are split on natural boundaries: sentences for prose, rows for tables
  (the header row is repeated in every piece) and lines for code.
* Consecutive prose chunks in the same section overlap by up to ``overlap_tokens`` of
  trailing sentences, so facts at a boundary stay retrievable.
* A tiny trailing chunk is merged into the previous chunk of the same section if it fits.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field

from app.ingestion.errors import LimitExceededError
from app.ingestion.models import Block, Chunk, Deadline

CHUNKER_VERSION = "1"
_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+(?=[\"'(\[A-Z0-9])")
_PROSE = frozenset({"paragraph", "list_item"})


def estimate_tokens(text: str) -> int:
    """Cheap token estimate (~4 chars/token for English) — avoids a tokenizer dependency
    and Gemini count-tokens API calls. Used only for sizing, never for billing."""
    return max(1, (len(text) + 3) // 4) if text else 0


@dataclass(frozen=True)
class ChunkingConfig:
    target_tokens: int = 400
    max_tokens: int = 700
    overlap_tokens: int = 60
    min_tokens: int = 40
    max_chunks: int = 2000

    @property
    def version(self) -> str:
        return (
            f"v{CHUNKER_VERSION}:t{self.target_tokens}:m{self.max_tokens}"
            f":o{self.overlap_tokens}:n{self.min_tokens}"
        )


@dataclass
class _Piece:
    text: str
    kind: str
    page: int | None
    tokens: int


@dataclass
class _Draft:
    heading_path: tuple[str, ...]
    pieces: list[_Piece] = field(default_factory=list)
    overlap_prefix: str = ""

    @property
    def tokens(self) -> int:
        base = sum(p.tokens for p in self.pieces)
        return base + (estimate_tokens(self.overlap_prefix) if self.overlap_prefix else 0)

    def text(self) -> str:
        parts = [self.overlap_prefix] if self.overlap_prefix else []
        parts += [p.text for p in self.pieces]
        return "\n\n".join(parts)


def split_sentences(text: str) -> list[str]:
    return [s for s in _SENTENCE_RE.split(text) if s.strip()]


def _hard_split(text: str, max_tokens: int) -> list[str]:
    """Split on whitespace into pieces of at most ``max_tokens`` (last resort)."""
    words = text.split()
    out: list[str] = []
    cur: list[str] = []
    cur_len = 0
    limit = max_tokens * 4
    for w in words:
        if cur and cur_len + len(w) + 1 > limit:
            out.append(" ".join(cur))
            cur, cur_len = [], 0
        while len(w) > limit:  # pathological unbroken string
            out.append(w[:limit])
            w = w[limit:]
        cur.append(w)
        cur_len += len(w) + 1
    if cur:
        out.append(" ".join(cur))
    return out


def _pack(units: list[str], target: int, sep: str, header: str = "") -> list[str]:
    out: list[str] = []
    cur: list[str] = []
    for u in units:
        candidate = sep.join(([header] if header else []) + cur + [u])
        if cur and estimate_tokens(candidate) > target:
            out.append(sep.join(([header] if header else []) + cur))
            cur = []
        cur.append(u)
    if cur:
        out.append(sep.join(([header] if header else []) + cur))
    return out


def split_block(block: Block, cfg: ChunkingConfig) -> list[str]:
    """Split one oversized block into pieces of at most ``max_tokens``."""
    if block.kind == "table":
        lines = block.text.split("\n")
        header, rows = lines[0], lines[1:]
        if estimate_tokens(header) * 2 > cfg.target_tokens:
            header = ""  # header too long to repeat usefully
            rows = lines
        pieces = _pack(rows, cfg.target_tokens, "\n", header)
    elif block.kind == "code":
        pieces = _pack(block.text.split("\n"), cfg.target_tokens, "\n")
    else:
        pieces = _pack(split_sentences(block.text), cfg.target_tokens, " ")
    out: list[str] = []
    for p in pieces:  # a single sentence/row/line may still be too long
        out.extend([p] if estimate_tokens(p) <= cfg.max_tokens else _hard_split(p, cfg.max_tokens))
    return out


def _overlap_tail(text: str, overlap_tokens: int) -> str:
    if overlap_tokens <= 0:
        return ""
    tail: list[str] = []
    total = 0
    for s in reversed(split_sentences(text.split("\n\n")[-1])):
        t = estimate_tokens(s)
        if total + t > overlap_tokens:
            break
        tail.insert(0, s)
        total += t
    return " ".join(tail)


def chunk_blocks(
    blocks: list[Block], cfg: ChunkingConfig, deadline: Deadline | None = None
) -> list[Chunk]:
    chunks: list[Chunk] = []
    heading_stack: list[tuple[int, str]] = []
    draft = _Draft(heading_path=())

    def emit(d: _Draft, *, section_end: bool) -> None:
        if not d.pieces:
            return
        text = d.text()
        tokens = estimate_tokens(text)
        prev = chunks[-1] if chunks else None
        if (
            section_end
            and tokens < cfg.min_tokens
            and prev is not None
            and prev.heading_path == d.heading_path
        ):
            # Drop this draft's overlap prefix: it repeats the end of ``prev``.
            merged = prev.content + "\n\n" + "\n\n".join(p.text for p in d.pieces)
            if estimate_tokens(merged) <= cfg.max_tokens:
                chunks[-1] = _make(
                    prev.ordinal,
                    merged,
                    d.heading_path,
                    _pages(prev, d),
                    prev.metadata["block_kinds"],
                    d,
                    has_overlap=prev.metadata["has_overlap"],
                )
                return
        if len(chunks) >= cfg.max_chunks:
            raise LimitExceededError(
                f"Document produces more than {cfg.max_chunks} chunks; split it into smaller files"
            )
        chunks.append(_make(len(chunks), text, d.heading_path, _pages(None, d), [], d))

    def new_draft(carry_overlap: bool) -> _Draft:
        path = tuple(t for _, t in heading_stack)
        nd = _Draft(heading_path=path)
        if carry_overlap and draft.pieces and draft.pieces[-1].kind in _PROSE:
            nd.overlap_prefix = _overlap_tail(draft.pieces[-1].text, cfg.overlap_tokens)
        return nd

    for i, block in enumerate(blocks):
        if deadline is not None and i % 200 == 0:
            deadline.check()
        if block.kind == "heading":
            emit(draft, section_end=True)
            while heading_stack and heading_stack[-1][0] >= block.level:
                heading_stack.pop()
            heading_stack.append((block.level, block.text))
            draft = new_draft(carry_overlap=False)
            continue

        tokens = estimate_tokens(block.text)
        parts = split_block(block, cfg) if tokens > cfg.max_tokens else [block.text]
        for part in parts:
            piece = _Piece(part, block.kind, block.page, estimate_tokens(part))
            if draft.pieces and draft.tokens + piece.tokens > cfg.target_tokens:
                emit(draft, section_end=False)
                draft = new_draft(carry_overlap=piece.kind in _PROSE)
                if draft.tokens + piece.tokens > cfg.max_tokens:
                    draft.overlap_prefix = ""
            draft.pieces.append(piece)
    emit(draft, section_end=True)
    return chunks


def _pages(prev: Chunk | None, d: _Draft) -> tuple[int | None, int | None]:
    pages = [p.page for p in d.pieces if p.page is not None]
    if prev is not None:
        pages += [p for p in (prev.page_start, prev.page_end) if p is not None]
    return (min(pages), max(pages)) if pages else (None, None)


def _make(
    ordinal: int,
    text: str,
    heading_path: tuple[str, ...],
    pages: tuple[int | None, int | None],
    prev_kinds: list[str],
    d: _Draft,
    has_overlap: bool | None = None,
) -> Chunk:
    kinds = list(dict.fromkeys([*prev_kinds, *(p.kind for p in d.pieces)]))
    overlap = bool(d.overlap_prefix) if has_overlap is None else has_overlap
    return Chunk(
        ordinal=ordinal,
        content=text,
        heading_path=heading_path,
        page_start=pages[0],
        page_end=pages[1],
        token_count=estimate_tokens(text),
        content_hash=hashlib.sha256(text.encode("utf-8")).hexdigest(),
        metadata={"block_kinds": kinds, "has_overlap": overlap},
    )
