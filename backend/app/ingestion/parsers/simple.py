"""Plain text and CSV extraction."""

from __future__ import annotations

import csv
import io

from app.ingestion.errors import EmptyDocumentError, ExtractionError
from app.ingestion.models import Block, Deadline, ExtractedDocument
from app.ingestion.preprocess import blocks_from_plain_text, normalize_inline, normalize_text

CSV_ROWS_PER_BLOCK = 25
MAX_CSV_FIELD = 10_000


def parse_text(text: str, *, deadline: Deadline) -> ExtractedDocument:
    deadline.check()
    blocks = blocks_from_plain_text(normalize_text(text))
    if not blocks:
        raise EmptyDocumentError()
    return ExtractedDocument("text", blocks, {})


def parse_csv(text: str, *, deadline: Deadline) -> ExtractedDocument:
    """Rows become table blocks of ``CSV_ROWS_PER_BLOCK`` rows; every block starts with
    the header row so each chunk stays self-describing."""
    sample = text[:16384]
    try:
        dialect: type[csv.Dialect] | csv.Dialect = csv.Sniffer().sniff(sample, ",;\t|")
    except csv.Error:
        dialect = csv.excel
    csv.field_size_limit(MAX_CSV_FIELD)
    try:
        rows = [
            [normalize_inline(c) for c in row]
            for row in csv.reader(io.StringIO(text), dialect)
            if any(c.strip() for c in row)
        ]
    except csv.Error as exc:
        raise ExtractionError("Malformed CSV file") from exc
    if not rows:
        raise EmptyDocumentError()

    header, body = rows[0], rows[1:]
    header_line = " | ".join(header)
    blocks: list[Block] = []
    if not body:
        blocks.append(Block("table", header_line))
    for start in range(0, len(body), CSV_ROWS_PER_BLOCK):
        if start % (CSV_ROWS_PER_BLOCK * 40) == 0:
            deadline.check()
        group = body[start : start + CSV_ROWS_PER_BLOCK]
        blocks.append(Block("table", "\n".join([header_line] + [" | ".join(r) for r in group])))
    return ExtractedDocument("csv", blocks, {"columns": header[:100], "row_count": len(body)})
