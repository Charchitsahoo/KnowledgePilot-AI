"""Research-agent endpoints: run a bounded multi-step task, and browse past runs."""

from __future__ import annotations

import logging
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Annotated, Any

from fastapi import APIRouter, Query, Request, Response, status

from app.agent.runner import AgentOutcome, AgentRequest, run_agent
from app.api.deps import CurrentUser, SettingsDep, enforce_rate_limit, get_pool
from app.api.routes.chat import _check_length, _citation
from app.core.errors import AppError
from app.db import agent_runs
from app.db import conversations as convo
from app.db.pool import transaction
from app.gemini.client import GeminiError, GeminiQuotaError
from app.schemas.agent import AgentRunRequest, AgentRunResponse, AgentRunSummary
from app.schemas.chat import Citation

router = APIRouter(prefix="/api/v1/agent", tags=["agent"])
logger = logging.getLogger(__name__)


@contextmanager
def _agent_slot(request: Request) -> Iterator[None]:
    slots = request.app.state.agent_slots
    if not slots.acquire(blocking=False):
        raise AppError(
            503,
            "agent_busy",
            "The research agent is busy; retry shortly",
            headers={"Retry-After": "10"},
        )
    try:
        yield
    finally:
        slots.release()


def _result_payload(out: AgentOutcome, citations: list[Citation]) -> dict[str, Any]:
    return {
        "answer": out.answer,
        "citations": [c.model_dump(mode="json") for c in citations],
        "insufficient_evidence": out.insufficient_evidence,
        "missing_information": out.missing_information,
        "questions": out.questions,
        "grounding_score": out.grounding_score,
        "warnings": out.warnings,
        "degraded": out.degraded,
    }


def _response(row: dict[str, Any]) -> AgentRunResponse:
    result = row["result"]
    return AgentRunResponse(
        run_id=row["id"],
        task_type=row["task_type"],
        status=row["status"],
        stop_reason=row["stop_reason"],
        steps=row["steps"],
        gemini_calls=row["gemini_calls"],
        duration_ms=row["duration_ms"],
        created_at=row["created_at"],
        answer=result["answer"],
        citations=result["citations"],
        insufficient_evidence=result["insufficient_evidence"],
        missing_information=result["missing_information"],
        questions=result["questions"],
        grounding_score=result["grounding_score"],
        warnings=result["warnings"],
        degraded=result["degraded"],
    )


@router.post("/runs", response_model=AgentRunResponse, status_code=status.HTTP_201_CREATED)
def create_run(
    body: AgentRunRequest, request: Request, settings: SettingsDep, user: CurrentUser
) -> AgentRunResponse:
    """Run the research agent: bounded tool use over the user's documents, then synthesis."""
    enforce_rate_limit(request.app.state.agent_limiter, f"agent:{user['id']}")
    task = _check_length(body.task, settings.max_question_chars)
    if body.task_type == "compare" and len(body.document_ids or []) < 2:
        raise AppError(422, "validation_error", "compare needs at least two document_ids")
    client = request.app.state.gemini
    if client is None:
        raise AppError(503, "generation_not_configured", "Answer generation is not configured")
    pool = get_pool(request)
    user_id: uuid.UUID = user["id"]
    with transaction(pool, settings.db_statement_timeout_ms) as conn:
        if body.document_ids:
            ids = list(dict.fromkeys(body.document_ids))
            owned = conn.execute(
                "SELECT count(*) AS n FROM documents WHERE user_id = %s AND id = ANY(%s)",
                (user_id, ids),
            ).fetchone()
            if owned is None or owned["n"] != len(ids):
                raise AppError(404, "document_not_found", "One or more documents were not found")
        left = settings.max_chat_requests_per_user_per_day - convo.generations_today(conn, user_id)
    if left <= 0:
        raise AppError(429, "daily_quota_reached", "Daily AI request limit reached; try tomorrow")

    req = AgentRequest(
        task,
        body.task_type,
        body.document_ids,
        min(body.num_questions, settings.agent_max_quiz_questions),
    )
    with _agent_slot(request):
        try:
            out = run_agent(pool, settings, client, user_id, req, left)
        except GeminiQuotaError:
            raise AppError(
                429,
                "generation_quota",
                "The AI service quota is exhausted; retry later",
                headers={"Retry-After": "60"},
            ) from None
        except GeminiError as exc:
            logger.warning(
                "agent synthesis failed: %s status=%s detail=%s",
                type(exc).__name__,
                exc.status_code,
                exc.detail,
            )
            raise AppError(
                503,
                "generation_unavailable",
                "Could not complete the research task right now; please retry",
            ) from None

    citations = [_citation(s) for s in out.citations]
    with transaction(pool, settings.db_statement_timeout_ms) as conn:
        row = agent_runs.create(
            conn,
            user_id,
            task_type=body.task_type,
            task=task,
            status=out.status,
            stop_reason=out.stop_reason,
            steps=out.steps,
            result=_result_payload(out, citations),
            gemini_calls=out.gemini_calls,
            duration_ms=out.duration_ms,
        )
    return _response(
        {
            "id": row["id"],
            "created_at": row["created_at"],
            "task_type": body.task_type,
            "status": out.status,
            "stop_reason": out.stop_reason,
            "steps": out.steps,
            "gemini_calls": out.gemini_calls,
            "duration_ms": out.duration_ms,
            "result": _result_payload(out, citations),
        }
    )


@router.get("/runs", response_model=list[AgentRunSummary])
def list_runs(
    request: Request,
    settings: SettingsDep,
    user: CurrentUser,
    limit: Annotated[int, Query(ge=1, le=100)] = 20,
    offset: Annotated[int, Query(ge=0, le=100_000)] = 0,
) -> list[AgentRunSummary]:
    with transaction(get_pool(request), settings.db_statement_timeout_ms) as conn:
        rows = agent_runs.list_for_user(conn, user["id"], limit, offset)
    return [AgentRunSummary.model_validate(r) for r in rows]


@router.get("/runs/{run_id}", response_model=AgentRunResponse)
def get_run(
    run_id: uuid.UUID, request: Request, settings: SettingsDep, user: CurrentUser
) -> AgentRunResponse:
    with transaction(get_pool(request), settings.db_statement_timeout_ms) as conn:
        row = agent_runs.get(conn, user["id"], run_id)
    if row is None:
        raise AppError(404, "agent_run_not_found", "Agent run not found")
    return _response(dict(row))


@router.delete("/runs/{run_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_run(
    run_id: uuid.UUID, request: Request, settings: SettingsDep, user: CurrentUser
) -> Response:
    with transaction(get_pool(request), settings.db_statement_timeout_ms) as conn:
        if not agent_runs.delete(conn, user["id"], run_id):
            raise AppError(404, "agent_run_not_found", "Agent run not found")
    return Response(status_code=status.HTTP_204_NO_CONTENT)
