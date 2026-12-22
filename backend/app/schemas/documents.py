from __future__ import annotations

import uuid
from datetime import datetime
from typing import Any

from pydantic import BaseModel


class DocumentResponse(BaseModel):
    id: uuid.UUID
    filename: str
    title: str | None
    source_format: str | None
    content_type: str
    file_size_bytes: int
    status: str
    version: int
    chunk_count: int
    token_count: int
    metadata: dict[str, Any]
    chunker_version: str | None
    embedding_model: str | None
    embedding_status: str
    embedded_chunk_count: int
    embedding_error: str | None
    has_original: bool = False  # original file kept in object storage (downloadable)
    created_at: datetime
    updated_at: datetime
    indexed_at: datetime | None


class DocumentListResponse(BaseModel):
    items: list[DocumentResponse]
    total: int
    limit: int
    offset: int


class ChunkResponse(BaseModel):
    id: uuid.UUID
    ordinal: int
    heading_path: list[str]
    page_start: int | None
    page_end: int | None
    content: str
    token_count: int
    metadata: dict[str, Any]


class ChunkListResponse(BaseModel):
    items: list[ChunkResponse]
    limit: int
    offset: int
