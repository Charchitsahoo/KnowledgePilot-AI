"""Document and chunk data access.

Every query is scoped by ``user_id`` — a document id alone is never enough to read,
change or delete anything. All SQL is parameterised.
"""

from __future__ import annotations

import uuid

import psycopg
from psycopg import Connection
from psycopg.rows import DictRow
from psycopg.types.json import Jsonb

from app.ingestion.models import Block, Chunk
from app.ingestion.pipeline import ProcessedDocument

DOC_COLUMNS = (
    "id, filename, title, source_format, content_type, file_size_bytes, status, version, "
    "chunk_count, token_count, metadata, chunker_version, embedding_model, "
    "embedding_status, embedded_chunk_count, embedding_error, "
    "storage_key, (storage_key IS NOT NULL) AS has_original, "
    "created_at, updated_at, indexed_at"
)


class DuplicateDocumentError(Exception):
    def __init__(self, existing_id: uuid.UUID | None) -> None:
        super().__init__("duplicate document")
        self.existing_id = existing_id


def count_documents(conn: Connection[DictRow], user_id: uuid.UUID) -> int:
    row = conn.execute(
        "SELECT count(*) AS n FROM documents WHERE user_id = %s", (user_id,)
    ).fetchone()
    return int(row["n"]) if row else 0


def find_duplicate(
    conn: Connection[DictRow],
    user_id: uuid.UUID,
    content_hash: str,
    text_hash: str | None,
    exclude_id: uuid.UUID | None = None,
) -> uuid.UUID | None:
    row = conn.execute(
        "SELECT id FROM documents WHERE user_id = %s AND (content_hash = %s OR text_hash = %s) "
        "AND (%s::uuid IS NULL OR id <> %s::uuid) LIMIT 1",
        (user_id, content_hash, text_hash, exclude_id, exclude_id),
    ).fetchone()
    return row["id"] if row else None


def _insert_chunks(
    conn: Connection[DictRow], document_id: uuid.UUID, user_id: uuid.UUID, chunks: list[Chunk]
) -> None:
    with conn.cursor() as cur:
        cur.executemany(
            "INSERT INTO chunks (document_id, user_id, ordinal, heading_path, page_start, "
            "page_end, content, content_hash, token_count, metadata) "
            "VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)",
            [
                (
                    document_id,
                    user_id,
                    c.ordinal,
                    list(c.heading_path),
                    c.page_start,
                    c.page_end,
                    c.content,
                    c.content_hash,
                    c.token_count,
                    Jsonb(c.metadata),
                )
                for c in chunks
            ],
        )


def _blocks_json(blocks: list[Block]) -> Jsonb:
    return Jsonb([b.to_json() for b in blocks])


def create_document(
    conn: Connection[DictRow],
    user_id: uuid.UUID,
    filename: str,
    file_size: int,
    doc: ProcessedDocument,
    chunker_version: str,
    storage_key: str | None = None,
) -> DictRow:
    try:
        with conn.transaction():
            row = conn.execute(
                "INSERT INTO documents (user_id, filename, content_type, file_size_bytes, "
                "content_hash, text_hash, source_format, status, title, metadata, "
                "chunk_count, token_count, chunker_version, storage_key, indexed_at) "
                "VALUES (%s, %s, %s, %s, %s, %s, %s, 'ready', %s, %s, %s, %s, %s, %s, now()) "
                f"RETURNING {DOC_COLUMNS}",  # noqa: S608 - constant column list
                (
                    user_id,
                    filename,
                    doc.content_type,
                    file_size,
                    doc.content_hash,
                    doc.text_hash,
                    doc.format,
                    doc.title,
                    Jsonb(doc.metadata),
                    len(doc.chunks),
                    doc.token_count,
                    chunker_version,
                    storage_key,
                ),
            ).fetchone()
            assert row is not None
            conn.execute(
                "INSERT INTO document_contents (document_id, user_id, extractor_version, "
                "blocks, char_count) VALUES (%s, %s, %s, %s, %s)",
                (
                    row["id"],
                    user_id,
                    doc.metadata["extractor_version"],
                    _blocks_json(doc.blocks),
                    doc.char_count,
                ),
            )
            _insert_chunks(conn, row["id"], user_id, doc.chunks)
    except psycopg.errors.UniqueViolation as exc:  # lost a race with a concurrent upload
        raise DuplicateDocumentError(None) from exc
    return row


def replace_document_content(
    conn: Connection[DictRow],
    user_id: uuid.UUID,
    document_id: uuid.UUID,
    filename: str,
    file_size: int,
    doc: ProcessedDocument,
    chunker_version: str,
    storage_key: str | None = None,
) -> DictRow | None:
    """Swap in a new version of a document's file: new content, chunks and version."""
    try:
        with conn.transaction():
            row = conn.execute(
                "UPDATE documents SET filename = %s, content_type = %s, file_size_bytes = %s, "
                "content_hash = %s, text_hash = %s, source_format = %s, title = %s, "
                "metadata = %s, chunk_count = %s, token_count = %s, chunker_version = %s, "
                "version = version + 1, status = 'ready', error_message = NULL, "
                "embedding_model = NULL, embedding_status = 'pending', embedded_chunk_count = 0, "
                "embedding_error = NULL, storage_key = %s, indexed_at = now() "
                f"WHERE id = %s AND user_id = %s RETURNING {DOC_COLUMNS}",  # noqa: S608
                (
                    filename,
                    doc.content_type,
                    file_size,
                    doc.content_hash,
                    doc.text_hash,
                    doc.format,
                    doc.title,
                    Jsonb(doc.metadata),
                    len(doc.chunks),
                    doc.token_count,
                    chunker_version,
                    storage_key,
                    document_id,
                    user_id,
                ),
            ).fetchone()
            if row is None:
                return None
            conn.execute(
                "UPDATE document_contents SET extractor_version = %s, blocks = %s, "
                "char_count = %s WHERE document_id = %s AND user_id = %s",
                (
                    doc.metadata["extractor_version"],
                    _blocks_json(doc.blocks),
                    doc.char_count,
                    document_id,
                    user_id,
                ),
            )
            conn.execute(
                "DELETE FROM chunks WHERE document_id = %s AND user_id = %s", (document_id, user_id)
            )
            _insert_chunks(conn, document_id, user_id, doc.chunks)
    except psycopg.errors.UniqueViolation as exc:
        raise DuplicateDocumentError(None) from exc
    return row


def lock_document(
    conn: Connection[DictRow], user_id: uuid.UUID, document_id: uuid.UUID
) -> DictRow | None:
    """Fetch and row-lock a document for the rest of the transaction (serialises
    concurrent re-index/replace of the same document)."""
    return conn.execute(
        f"SELECT {DOC_COLUMNS}, content_hash FROM documents "  # noqa: S608
        "WHERE id = %s AND user_id = %s FOR UPDATE",
        (document_id, user_id),
    ).fetchone()


def get_blocks(
    conn: Connection[DictRow], user_id: uuid.UUID, document_id: uuid.UUID
) -> list[Block] | None:
    row = conn.execute(
        "SELECT blocks FROM document_contents WHERE document_id = %s AND user_id = %s",
        (document_id, user_id),
    ).fetchone()
    if row is None:
        return None
    return [Block.from_json(b) for b in row["blocks"]]


def reindex_document(
    conn: Connection[DictRow],
    user_id: uuid.UUID,
    document_id: uuid.UUID,
    chunks: list[Chunk],
    chunker_version: str,
) -> DictRow | None:
    with conn.transaction():
        conn.execute(
            "DELETE FROM chunks WHERE document_id = %s AND user_id = %s", (document_id, user_id)
        )
        _insert_chunks(conn, document_id, user_id, chunks)
        return conn.execute(
            "UPDATE documents SET chunk_count = %s, token_count = %s, chunker_version = %s, "
            "version = version + 1, status = 'ready', error_message = NULL, "
            "embedding_model = NULL, embedding_status = 'pending', embedded_chunk_count = 0, "
            "embedding_error = NULL, indexed_at = now() "
            f"WHERE id = %s AND user_id = %s RETURNING {DOC_COLUMNS}",  # noqa: S608
            (
                len(chunks),
                sum(c.token_count for c in chunks),
                chunker_version,
                document_id,
                user_id,
            ),
        ).fetchone()


def get_document(
    conn: Connection[DictRow], user_id: uuid.UUID, document_id: uuid.UUID
) -> DictRow | None:
    return conn.execute(
        f"SELECT {DOC_COLUMNS} FROM documents WHERE id = %s AND user_id = %s",  # noqa: S608
        (document_id, user_id),
    ).fetchone()


def list_documents(
    conn: Connection[DictRow], user_id: uuid.UUID, limit: int, offset: int
) -> tuple[list[DictRow], int]:
    rows = conn.execute(
        f"SELECT {DOC_COLUMNS} FROM documents WHERE user_id = %s "  # noqa: S608
        "ORDER BY created_at DESC, id LIMIT %s OFFSET %s",
        (user_id, limit, offset),
    ).fetchall()
    return rows, count_documents(conn, user_id)


def list_chunks(
    conn: Connection[DictRow], user_id: uuid.UUID, document_id: uuid.UUID, limit: int, offset: int
) -> list[DictRow]:
    return conn.execute(
        "SELECT id, ordinal, heading_path, page_start, page_end, content, token_count, metadata "
        "FROM chunks WHERE document_id = %s AND user_id = %s "
        "ORDER BY ordinal LIMIT %s OFFSET %s",
        (document_id, user_id, limit, offset),
    ).fetchall()


def delete_document(
    conn: Connection[DictRow], user_id: uuid.UUID, document_id: uuid.UUID
) -> tuple[bool, str | None]:
    """Delete a document. Returns (deleted, storage key of its original file, if any)."""
    row = conn.execute(
        "DELETE FROM documents WHERE id = %s AND user_id = %s RETURNING storage_key",
        (document_id, user_id),
    ).fetchone()
    return (row is not None, row["storage_key"] if row else None)


def ocr_documents_today(conn: Connection[DictRow], user_id: uuid.UUID) -> int:
    row = conn.execute(
        "SELECT count(*) AS n FROM usage_log WHERE user_id = %s AND kind = 'ocr' "
        "AND created_at >= date_trunc('day', now())",
        (user_id,),
    ).fetchone()
    return int(row["n"]) if row else 0


def log_ocr(conn: Connection[DictRow], user_id: uuid.UUID, model: str, tokens: int) -> None:
    conn.execute(
        "INSERT INTO usage_log (user_id, kind, model, units) VALUES (%s, 'ocr', %s, %s)",
        (user_id, model, max(tokens, 1)),
    )
