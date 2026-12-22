"""Document ingestion and management endpoints.

Processing is synchronous and bounded (size, pages, characters, chunks, time) and the
number of concurrent ingestions per process is capped, so a burst of uploads cannot
exhaust the free-tier instance's memory or CPU.
"""

from __future__ import annotations

import logging
import threading
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Annotated

from fastapi import APIRouter, File, Query, Request, Response, UploadFile, status
from psycopg.rows import DictRow

from app.api.deps import CurrentUser, SettingsDep, enforce_rate_limit, get_pool
from app.core.config import Settings
from app.core.errors import AppError
from app.db import documents as repo
from app.db.pool import transaction
from app.embeddings.service import embed_document
from app.ingestion.chunker import ChunkingConfig
from app.ingestion.detect import sanitize_filename
from app.ingestion.errors import FileTooLargeError
from app.ingestion.pipeline import (
    IngestionLimits,
    ProcessedDocument,
    process_upload,
    rechunk,
    sha256,
)
from app.schemas.documents import (
    ChunkListResponse,
    ChunkResponse,
    DocumentListResponse,
    DocumentResponse,
)

router = APIRouter(prefix="/api/v1/documents", tags=["documents"])
logger = logging.getLogger(__name__)

UploadDep = Annotated[UploadFile, File(description="PDF, DOCX, HTML, Markdown, TXT or CSV")]


def chunking_config(settings: Settings) -> ChunkingConfig:
    return ChunkingConfig(
        target_tokens=settings.chunk_target_tokens,
        max_tokens=settings.chunk_max_tokens,
        overlap_tokens=settings.chunk_overlap_tokens,
        min_tokens=settings.chunk_min_tokens,
        max_chunks=settings.max_chunks_per_document,
    )


def ingestion_limits(settings: Settings) -> IngestionLimits:
    return IngestionLimits(
        max_upload_bytes=settings.max_upload_bytes,
        max_pdf_pages=settings.max_pdf_pages,
        max_extracted_chars=settings.max_extracted_chars,
        timeout_s=settings.ingest_timeout_s,
    )


@contextmanager
def ingestion_slot(request: Request) -> Iterator[None]:
    slots: threading.BoundedSemaphore = request.app.state.ingest_slots
    if not slots.acquire(blocking=False):
        raise AppError(
            503,
            "ingestion_busy",
            "Server is busy processing other documents; retry shortly",
            headers={"Retry-After": "10"},
        )
    try:
        yield
    finally:
        slots.release()


def _read_upload(file: UploadFile, max_bytes: int) -> bytes:
    data = file.file.read(max_bytes + 1)
    if len(data) > max_bytes:
        raise FileTooLargeError()
    return data


def _embed_and_refresh(
    request: Request, settings: Settings, user_id: uuid.UUID, row: DictRow
) -> DictRow:
    """Embed a freshly (re)indexed document within the request's time budget.

    Failures are recorded on the document (embedding_status / embedding_error) and never
    fail the upload: the document is already stored and full-text searchable.
    """
    client = request.app.state.gemini
    if not settings.embed_on_upload or client is None:
        return row
    pool = get_pool(request)
    try:
        embed_document(pool, settings, client, user_id, row["id"])
        with transaction(pool, settings.db_statement_timeout_ms) as conn:
            fresh = repo.get_document(conn, user_id, row["id"])
    except Exception:  # noqa: BLE001 - embedding is best-effort here; resumable later
        logger.exception("auto-embedding failed for document %s", row["id"])
        return row
    return fresh or row


def _not_found() -> AppError:
    return AppError(404, "document_not_found", "Document not found")


def _duplicate(existing: uuid.UUID | None) -> AppError:
    return AppError(
        409,
        "duplicate_document",
        "This document (or one with identical text) has already been uploaded",
        extra={"existing_document_id": str(existing) if existing else None},
    )


def _process(request: Request, settings: Settings, filename: str, data: bytes) -> ProcessedDocument:
    with ingestion_slot(request):
        return process_upload(filename, data, ingestion_limits(settings), chunking_config(settings))


@router.post("", status_code=status.HTTP_201_CREATED, response_model=DocumentResponse)
def upload_document(
    request: Request, settings: SettingsDep, user: CurrentUser, file: UploadDep
) -> DocumentResponse:
    enforce_rate_limit(request.app.state.upload_limiter, f"upload:{user['id']}")
    filename = sanitize_filename(file.filename)
    data = _read_upload(file, settings.max_upload_bytes)
    pool = get_pool(request)
    timeout = settings.db_statement_timeout_ms

    # Cheap checks first, so duplicates and over-quota uploads cost no processing.
    with transaction(pool, timeout) as conn:
        if repo.count_documents(conn, user["id"]) >= settings.max_documents_per_user:
            raise AppError(
                422,
                "document_limit_reached",
                f"Document limit reached ({settings.max_documents_per_user}); delete some first",
            )
        existing = repo.find_duplicate(conn, user["id"], sha256(data), None)
    if existing:
        raise _duplicate(existing)

    processed = _process(request, settings, filename, data)
    cfg = chunking_config(settings)
    with transaction(pool, timeout) as conn:
        existing = repo.find_duplicate(
            conn, user["id"], processed.content_hash, processed.text_hash
        )
        if existing:
            raise _duplicate(existing)
        try:
            row = repo.create_document(
                conn, user["id"], filename, len(data), processed, cfg.version
            )
        except repo.DuplicateDocumentError:
            raise _duplicate(None) from None
    return DocumentResponse.model_validate(_embed_and_refresh(request, settings, user["id"], row))


@router.get("", response_model=DocumentListResponse)
def list_documents(
    request: Request,
    settings: SettingsDep,
    user: CurrentUser,
    limit: Annotated[int, Query(ge=1, le=100)] = 20,
    offset: Annotated[int, Query(ge=0, le=100_000)] = 0,
) -> DocumentListResponse:
    with transaction(get_pool(request), settings.db_statement_timeout_ms) as conn:
        rows, total = repo.list_documents(conn, user["id"], limit, offset)
    return DocumentListResponse(
        items=[DocumentResponse.model_validate(r) for r in rows],
        total=total,
        limit=limit,
        offset=offset,
    )


@router.get("/{document_id}", response_model=DocumentResponse)
def get_document(
    document_id: uuid.UUID, request: Request, settings: SettingsDep, user: CurrentUser
) -> DocumentResponse:
    with transaction(get_pool(request), settings.db_statement_timeout_ms) as conn:
        row = repo.get_document(conn, user["id"], document_id)
    if row is None:
        raise _not_found()
    return DocumentResponse.model_validate(row)


@router.get("/{document_id}/chunks", response_model=ChunkListResponse)
def list_chunks(
    document_id: uuid.UUID,
    request: Request,
    settings: SettingsDep,
    user: CurrentUser,
    limit: Annotated[int, Query(ge=1, le=200)] = 50,
    offset: Annotated[int, Query(ge=0, le=100_000)] = 0,
) -> ChunkListResponse:
    with transaction(get_pool(request), settings.db_statement_timeout_ms) as conn:
        if repo.get_document(conn, user["id"], document_id) is None:
            raise _not_found()
        rows = repo.list_chunks(conn, user["id"], document_id, limit, offset)
    return ChunkListResponse(
        items=[ChunkResponse.model_validate(r) for r in rows], limit=limit, offset=offset
    )


@router.delete("/{document_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_document(
    document_id: uuid.UUID, request: Request, settings: SettingsDep, user: CurrentUser
) -> Response:
    with transaction(get_pool(request), settings.db_statement_timeout_ms) as conn:
        deleted = repo.delete_document(conn, user["id"], document_id)
    if not deleted:
        raise _not_found()
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.post("/{document_id}/reindex", response_model=DocumentResponse)
def reindex_document(
    document_id: uuid.UUID, request: Request, settings: SettingsDep, user: CurrentUser
) -> DocumentResponse:
    """Re-chunk a document from its stored extracted text with the current settings."""
    enforce_rate_limit(request.app.state.upload_limiter, f"upload:{user['id']}")
    pool = get_pool(request)
    timeout = settings.db_statement_timeout_ms
    with transaction(pool, timeout) as conn:
        doc = repo.get_document(conn, user["id"], document_id)
        blocks = repo.get_blocks(conn, user["id"], document_id) if doc else None
    if doc is None or blocks is None:
        raise _not_found()

    cfg = chunking_config(settings)
    with ingestion_slot(request):
        chunks = rechunk(blocks, cfg, settings.ingest_timeout_s)

    with transaction(pool, timeout) as conn:
        current = repo.lock_document(conn, user["id"], document_id)
        if current is None:
            raise _not_found()
        if current["version"] != doc["version"]:
            raise AppError(409, "document_changed", "Document changed during re-index; retry")
        row = repo.reindex_document(conn, user["id"], document_id, chunks, cfg.version)
    if row is None:
        raise _not_found()
    return DocumentResponse.model_validate(_embed_and_refresh(request, settings, user["id"], row))


@router.put("/{document_id}/file", response_model=DocumentResponse)
def replace_document_file(
    document_id: uuid.UUID,
    request: Request,
    settings: SettingsDep,
    user: CurrentUser,
    file: UploadDep,
) -> DocumentResponse:
    """Upload a new version of an existing document; its chunks are rebuilt."""
    enforce_rate_limit(request.app.state.upload_limiter, f"upload:{user['id']}")
    filename = sanitize_filename(file.filename)
    data = _read_upload(file, settings.max_upload_bytes)
    pool = get_pool(request)
    timeout = settings.db_statement_timeout_ms

    with transaction(pool, timeout) as conn:
        doc = repo.lock_document(conn, user["id"], document_id)
    if doc is None:
        raise _not_found()
    if doc["content_hash"] == sha256(data):
        return DocumentResponse.model_validate(doc)  # identical file: nothing to do

    processed = _process(request, settings, filename, data)
    cfg = chunking_config(settings)
    with transaction(pool, timeout) as conn:
        current = repo.lock_document(conn, user["id"], document_id)
        if current is None:
            raise _not_found()
        if current["version"] != doc["version"]:
            raise AppError(409, "document_changed", "Document changed during upload; retry")
        existing = repo.find_duplicate(
            conn, user["id"], processed.content_hash, processed.text_hash, exclude_id=document_id
        )
        if existing:
            raise _duplicate(existing)
        try:
            row = repo.replace_document_content(
                conn, user["id"], document_id, filename, len(data), processed, cfg.version
            )
        except repo.DuplicateDocumentError:
            raise _duplicate(None) from None
    if row is None:
        raise _not_found()
    return DocumentResponse.model_validate(_embed_and_refresh(request, settings, user["id"], row))


@router.post("/{document_id}/embed", response_model=DocumentResponse)
def embed_document_endpoint(
    document_id: uuid.UUID, request: Request, settings: SettingsDep, user: CurrentUser
) -> DocumentResponse:
    """Embed (or resume embedding) chunks that have no vector yet. Idempotent."""
    enforce_rate_limit(request.app.state.upload_limiter, f"upload:{user['id']}")
    client = request.app.state.gemini
    if client is None:
        raise AppError(503, "embeddings_not_configured", "Embeddings are not configured")
    pool = get_pool(request)
    with transaction(pool, settings.db_statement_timeout_ms) as conn:
        if repo.get_document(conn, user["id"], document_id) is None:
            raise _not_found()
    embed_document(pool, settings, client, user["id"], document_id)
    with transaction(pool, settings.db_statement_timeout_ms) as conn:
        row = repo.get_document(conn, user["id"], document_id)
    if row is None:
        raise _not_found()
    return DocumentResponse.model_validate(row)
