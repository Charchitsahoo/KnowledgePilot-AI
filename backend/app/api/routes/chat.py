"""Search, grounded chat and conversation history endpoints."""

from __future__ import annotations

import logging
import uuid
from typing import Annotated

from fastapi import APIRouter, Query, Request, Response, status

from app.api.deps import CurrentUser, SettingsDep, enforce_rate_limit, get_pool
from app.core.errors import AppError
from app.db import conversations as convo
from app.db.pool import transaction
from app.gemini.client import GeminiError, GeminiQuotaError
from app.generation.answer import generate_answer
from app.retrieval.context import ContextSource, select_context
from app.retrieval.pipeline import retrieve
from app.schemas.chat import (
    ChatRequest,
    ChatResponse,
    Citation,
    ConversationResponse,
    MessageResponse,
    RetrievalInfo,
    SearchRequest,
    SearchResponse,
    SearchResult,
)

router = APIRouter(prefix="/api/v1", tags=["rag"])
logger = logging.getLogger(__name__)


def _check_length(text: str, limit: int) -> str:
    text = text.strip()
    if not text:
        raise AppError(422, "validation_error", "Question must not be empty")
    if len(text) > limit:
        raise AppError(422, "question_too_long", f"Question exceeds {limit} characters")
    return text


@router.post("/search", response_model=SearchResponse)
def search(
    body: SearchRequest, request: Request, settings: SettingsDep, user: CurrentUser
) -> SearchResponse:
    """Hybrid/semantic/keyword retrieval without generation (no LLM call)."""
    query = _check_length(body.query, settings.max_question_chars)
    result = retrieve(
        get_pool(request),
        settings,
        request.app.state.gemini,
        user["id"],
        query,
        mode=body.mode,
        document_ids=body.document_ids,
        top_n=body.limit,
    )
    return SearchResponse(
        results=[
            SearchResult(
                chunk_id=h.chunk_id,
                document_id=h.document_id,
                document_title=h.document_title,
                heading_path=h.heading_path,
                page_start=h.page_start,
                page_end=h.page_end,
                content=h.content,
                score=round(h.score, 6),
                similarity=h.similarity,
                keyword_rank=h.keyword_rank,
                signals={k: round(v, 6) for k, v in h.signals.items()},
            )
            for h in result.hits
        ],
        mode_used=result.mode_used,
        degraded=result.degraded,
        notes=result.notes,
    )


def _citation(s: ContextSource) -> Citation:
    h = s.hit
    return Citation(
        source_id=s.source_id,
        chunk_id=h.chunk_id,
        document_id=h.document_id,
        document_title=h.document_title,
        heading_path=h.heading_path,
        page_start=h.page_start,
        page_end=h.page_end,
        snippet=h.content[:300],
    )


@router.post("/chat", response_model=ChatResponse)
def chat(
    body: ChatRequest, request: Request, settings: SettingsDep, user: CurrentUser
) -> ChatResponse:
    """Answer a question from the user's documents, with verified citations."""
    enforce_rate_limit(request.app.state.chat_limiter, f"chat:{user['id']}")
    question = _check_length(body.question, settings.max_question_chars)
    client = request.app.state.gemini
    if client is None:
        raise AppError(503, "generation_not_configured", "Answer generation is not configured")
    pool = get_pool(request)
    timeout = settings.db_statement_timeout_ms
    user_id: uuid.UUID = user["id"]

    history: list[tuple[str, str]] = []
    with transaction(pool, timeout) as conn:
        if convo.generations_today(conn, user_id) >= settings.max_chat_requests_per_user_per_day:
            raise AppError(429, "daily_quota_reached", "Daily question limit reached; try tomorrow")
        if body.conversation_id is not None:
            if convo.get(conn, user_id, body.conversation_id) is None:
                raise AppError(404, "conversation_not_found", "Conversation not found")
            history = convo.recent_history(
                conn, user_id, body.conversation_id, settings.max_history_messages
            )

    # Short follow-ups ("and for managers?") are retrieved together with the last question.
    retrieval_query = question
    last_user = next((t for r, t in reversed(history) if r == "user"), None)
    if last_user and len(question.split()) <= 6:
        retrieval_query = f"{last_user} {question}"

    result = retrieve(
        pool, settings, client, user_id, retrieval_query, document_ids=body.document_ids
    )
    sources = select_context(result.hits, settings.max_context_tokens)
    try:
        gen = generate_answer(client, settings, question, sources, history)
    except GeminiQuotaError:
        raise AppError(
            429,
            "generation_quota",
            "The AI service quota is exhausted; retry later",
            headers={"Retry-After": "60"},
        ) from None
    except GeminiError as exc:
        logger.warning(
            "generation failed: %s status=%s detail=%s",
            type(exc).__name__,
            exc.status_code,
            exc.detail,
        )
        raise AppError(
            503, "generation_unavailable", "Could not generate an answer right now; please retry"
        ) from None

    citations = [_citation(s) for s in gen.citations]
    info = RetrievalInfo(
        mode_used=result.mode_used,
        degraded=result.degraded,
        semantic_candidates=result.semantic_count,
        keyword_candidates=result.keyword_count,
        sources_in_context=len(sources),
        best_similarity=result.best_similarity,
        notes=result.notes,
    )
    with transaction(pool, timeout) as conn:
        conversation_id = body.conversation_id or convo.create(conn, user_id, question[:80])["id"]
        convo.add_message(conn, user_id, conversation_id, "user", question)
        msg = convo.add_message(
            conn,
            user_id,
            conversation_id,
            "assistant",
            gen.answer,
            citations=[c.model_dump(mode="json") for c in citations],
            metadata={
                "insufficient_evidence": gen.insufficient_evidence,
                "grounding_score": gen.grounding_score,
                "warnings": gen.warnings,
                "retrieval": info.model_dump(mode="json"),
            },
        )
        if gen.model_called:
            convo.log_generation(conn, user_id, settings.generation_model, gen.tokens_used)

    return ChatResponse(
        conversation_id=conversation_id,
        message_id=msg["id"],
        answer=gen.answer,
        citations=citations,
        insufficient_evidence=gen.insufficient_evidence,
        grounding_score=gen.grounding_score,
        warnings=gen.warnings,
        retrieval=info,
    )


@router.get("/conversations", response_model=list[ConversationResponse])
def list_conversations(
    request: Request,
    settings: SettingsDep,
    user: CurrentUser,
    limit: Annotated[int, Query(ge=1, le=100)] = 20,
    offset: Annotated[int, Query(ge=0, le=100_000)] = 0,
) -> list[ConversationResponse]:
    with transaction(get_pool(request), settings.db_statement_timeout_ms) as conn:
        rows = convo.list_for_user(conn, user["id"], limit, offset)
    return [ConversationResponse.model_validate(r) for r in rows]


@router.get("/conversations/{conversation_id}/messages", response_model=list[MessageResponse])
def list_messages(
    conversation_id: uuid.UUID, request: Request, settings: SettingsDep, user: CurrentUser
) -> list[MessageResponse]:
    with transaction(get_pool(request), settings.db_statement_timeout_ms) as conn:
        if convo.get(conn, user["id"], conversation_id) is None:
            raise AppError(404, "conversation_not_found", "Conversation not found")
        rows = convo.messages(conn, user["id"], conversation_id)
    return [MessageResponse.model_validate(r) for r in rows]


@router.delete("/conversations/{conversation_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_conversation(
    conversation_id: uuid.UUID, request: Request, settings: SettingsDep, user: CurrentUser
) -> Response:
    with transaction(get_pool(request), settings.db_statement_timeout_ms) as conn:
        if not convo.delete(conn, user["id"], conversation_id):
            raise AppError(404, "conversation_not_found", "Conversation not found")
    return Response(status_code=status.HTTP_204_NO_CONTENT)
