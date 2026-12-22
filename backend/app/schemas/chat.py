from __future__ import annotations

import uuid
from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class SearchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: str = Field(min_length=1, max_length=10_000)
    mode: Literal["hybrid", "semantic", "keyword"] = "hybrid"
    document_ids: list[uuid.UUID] | None = Field(default=None, max_length=50)
    limit: int = Field(default=8, ge=1, le=20)


class SearchResult(BaseModel):
    chunk_id: uuid.UUID
    document_id: uuid.UUID
    document_title: str
    heading_path: list[str]
    page_start: int | None
    page_end: int | None
    content: str
    score: float
    similarity: float | None
    keyword_rank: float | None
    signals: dict[str, float]


class SearchResponse(BaseModel):
    results: list[SearchResult]
    mode_used: str
    degraded: bool
    notes: list[str]


class ChatRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    question: str = Field(min_length=1, max_length=10_000)
    conversation_id: uuid.UUID | None = None
    document_ids: list[uuid.UUID] | None = Field(default=None, max_length=50)


class Citation(BaseModel):
    source_id: str
    chunk_id: uuid.UUID
    document_id: uuid.UUID
    document_title: str
    heading_path: list[str]
    page_start: int | None
    page_end: int | None
    snippet: str


class RetrievalInfo(BaseModel):
    mode_used: str
    degraded: bool
    semantic_candidates: int
    keyword_candidates: int
    sources_in_context: int
    best_similarity: float | None
    notes: list[str]


class ChatResponse(BaseModel):
    conversation_id: uuid.UUID
    message_id: uuid.UUID
    answer: str
    citations: list[Citation]
    insufficient_evidence: bool
    grounding_score: float | None
    warnings: list[str]
    retrieval: RetrievalInfo


class ConversationResponse(BaseModel):
    id: uuid.UUID
    title: str | None
    created_at: datetime
    updated_at: datetime


class MessageResponse(BaseModel):
    id: uuid.UUID
    role: str
    content: str
    citations: list[dict[str, Any]]
    metadata: dict[str, Any]
    created_at: datetime
