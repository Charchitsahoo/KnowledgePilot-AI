from __future__ import annotations

import pytest

from app.ingestion.chunker import ChunkingConfig, chunk_blocks, estimate_tokens
from app.ingestion.errors import (
    FileTooLargeError,
    IngestionTimeoutError,
    LimitExceededError,
    UnsupportedFileTypeError,
)
from app.ingestion.models import Block, Deadline
from app.ingestion.pipeline import IngestionLimits, process_upload, rechunk
from tests.factories import make_pdf

CFG = ChunkingConfig(target_tokens=100, max_tokens=160, overlap_tokens=20, min_tokens=15)


def sentence(i: int) -> str:
    return f"Sentence number {i} describes retrieval augmented generation in detail."


def para(start: int, n: int) -> str:
    return " ".join(sentence(i) for i in range(start, start + n))


def test_heading_paths_and_section_boundaries() -> None:
    blocks = [
        Block("heading", "Guide", level=1),
        Block("paragraph", "Intro text for the guide."),
        Block("heading", "Install", level=2),
        Block("paragraph", "Install steps."),
        Block("heading", "Windows", level=3),
        Block("paragraph", "Windows steps."),
        Block("heading", "Usage", level=2),
        Block("paragraph", "Usage text."),
    ]
    chunks = chunk_blocks(blocks, CFG)
    assert [c.heading_path for c in chunks] == [
        ("Guide",),
        ("Guide", "Install"),
        ("Guide", "Install", "Windows"),
        ("Guide", "Usage"),
    ]
    assert [c.ordinal for c in chunks] == [0, 1, 2, 3]


def test_chunks_respect_max_and_overlap() -> None:
    blocks = [Block("paragraph", para(i * 5, 5)) for i in range(12)]
    chunks = chunk_blocks(blocks, CFG)
    assert len(chunks) > 3
    assert all(c.token_count <= CFG.max_tokens for c in chunks)
    assert all(c.token_count == estimate_tokens(c.content) for c in chunks)
    # every chunk after the first in the section starts with the tail of the previous one
    for prev, cur in zip(chunks, chunks[1:], strict=False):
        assert cur.metadata["has_overlap"]
        first_sentence = cur.content.split("\n\n")[0].split(". ")[0]
        assert first_sentence in prev.content


def test_oversized_paragraph_split_on_sentences() -> None:
    chunks = chunk_blocks([Block("paragraph", para(0, 40))], CFG)
    assert len(chunks) > 1
    assert all(c.token_count <= CFG.max_tokens for c in chunks)
    joined = " ".join(c.content for c in chunks)
    assert all(sentence(i) in joined for i in range(40))


def test_oversized_table_repeats_header() -> None:
    rows = "\n".join(f"row {i} | value {i} | some longer description text" for i in range(60))
    chunks = chunk_blocks([Block("table", "Name | Value | Notes\n" + rows)], CFG)
    assert len(chunks) > 1
    assert all(c.content.startswith("Name | Value | Notes\n") for c in chunks)
    assert all(not c.metadata["has_overlap"] for c in chunks)


def test_unbreakable_text_hard_split() -> None:
    chunks = chunk_blocks([Block("paragraph", "x" * 5000)], CFG)
    assert all(c.token_count <= CFG.max_tokens for c in chunks)
    assert sum(len(c.content) for c in chunks) == 5000


def test_tiny_trailing_chunk_merged() -> None:
    blocks = [Block("paragraph", para(0, 7)), Block("paragraph", "Short tail.")]
    chunks = chunk_blocks(blocks, CFG)
    assert chunks[-1].content.endswith("Short tail.")
    assert not any(c.content == "Short tail." for c in chunks)


def test_page_ranges_tracked() -> None:
    blocks = [Block("paragraph", "a " * 30, page=1), Block("paragraph", "b " * 30, page=2)]
    (chunk,) = chunk_blocks(blocks, CFG)
    assert (chunk.page_start, chunk.page_end) == (1, 2)


def test_max_chunks_enforced() -> None:
    cfg = ChunkingConfig(target_tokens=100, max_tokens=160, overlap_tokens=0, max_chunks=2)
    blocks = [Block("heading", f"H{i}", level=1) for i in range(5)]
    blocks = [b for h in blocks for b in (h, Block("paragraph", "text " * 10))]
    with pytest.raises(LimitExceededError):
        chunk_blocks(blocks, cfg)


def test_chunking_is_deterministic() -> None:
    blocks = [Block("paragraph", para(i * 5, 5)) for i in range(6)]
    a, b = chunk_blocks(blocks, CFG), chunk_blocks(blocks, CFG)
    assert [c.content_hash for c in a] == [c.content_hash for c in b]


def test_deadline_enforced() -> None:
    t = [0.0]
    deadline = Deadline(1, clock=lambda: t[0])
    t[0] = 5.0
    with pytest.raises(IngestionTimeoutError):
        chunk_blocks([Block("paragraph", "x")], CFG, deadline)


# ---------- pipeline ----------

LIMITS = IngestionLimits(
    max_upload_bytes=1_000_000, max_pdf_pages=50, max_extracted_chars=100_000, timeout_s=30
)


def test_process_upload_markdown() -> None:
    data = b"# Title\n\nSome text about pgvector.\n\n## Part\n\nMore text."
    doc = process_upload("notes.md", data, LIMITS, CFG)
    assert doc.format == "markdown"
    assert doc.content_type == "text/markdown"
    assert doc.title == "Title"
    assert doc.metadata["outline"] == [{"level": 1, "text": "Title"}, {"level": 2, "text": "Part"}]
    assert doc.metadata["word_count"] > 0
    assert doc.chunks and doc.token_count == sum(c.token_count for c in doc.chunks)


def test_text_hash_matches_across_formats() -> None:
    body = b"First paragraph here.\n\nSecond paragraph here."
    a = process_upload("a.txt", body, LIMITS, CFG)
    b = process_upload("b.md", body, LIMITS, CFG)
    assert a.content_hash == b.content_hash  # same bytes
    assert a.text_hash == b.text_hash
    c = process_upload("c.txt", body + b" Changed.", LIMITS, CFG)
    assert c.text_hash != a.text_hash


def test_process_upload_pdf_title_falls_back_to_filename() -> None:
    doc = process_upload("my-report.pdf", make_pdf([["plain body text"]]), LIMITS, CFG)
    assert doc.title == "my-report"
    assert doc.metadata["page_count"] == 1


def test_process_upload_limits() -> None:
    with pytest.raises(FileTooLargeError):
        process_upload("a.txt", b"x" * 2_000_000, LIMITS, CFG)
    small = IngestionLimits(1_000_000, 50, max_extracted_chars=10, timeout_s=30)
    with pytest.raises(LimitExceededError):
        process_upload("a.txt", b"this is more than ten characters", small, CFG)
    with pytest.raises(UnsupportedFileTypeError):
        process_upload("a.exe", b"MZ", LIMITS, CFG)


def test_rechunk_from_stored_blocks_roundtrip() -> None:
    doc = process_upload("n.md", b"# A\n\n" + para(0, 30).encode(), LIMITS, CFG)
    stored = [Block.from_json(b.to_json()) for b in doc.blocks]
    bigger = ChunkingConfig(target_tokens=300, max_tokens=500, overlap_tokens=20)
    re_chunks = rechunk(stored, bigger, 30)
    assert len(re_chunks) < len(doc.chunks)
    assert bigger.version != CFG.version
