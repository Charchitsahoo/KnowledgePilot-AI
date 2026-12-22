"""Research-agent request/response models."""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from app.schemas.chat import Citation


class AgentRunRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    task: str = Field(min_length=1, max_length=4000)
    task_type: Literal["answer", "compare", "summarize", "quiz", "gaps"] = "answer"
    document_ids: list[uuid.UUID] | None = Field(default=None, max_length=50)
    num_questions: int = Field(default=5, ge=1, le=25)


class QuizQuestion(BaseModel):
    question: str
    options: list[str]
    answer: str
    explanation: str
    citations: list[str]


class AgentStep(BaseModel):
    step: int
    source: str
    tool: str
    args: dict[str, Any]
    reason: str
    executed: bool
    new_evidence: int
    note: str
    total_evidence: int | None = None
    duration_ms: int | None = None


class AgentRunResponse(BaseModel):
    run_id: uuid.UUID
    task_type: str
    status: str
    stop_reason: str
    answer: str
    citations: list[Citation]
    insufficient_evidence: bool
    missing_information: list[str]
    questions: list[QuizQuestion]
    grounding_score: float | None
    warnings: list[str]
    steps: list[AgentStep]
    gemini_calls: int
    degraded: bool
    duration_ms: int
    created_at: datetime


class AgentRunSummary(BaseModel):
    id: uuid.UUID
    task_type: str
    task: str
    status: str
    stop_reason: str
    gemini_calls: int
    duration_ms: int
    created_at: datetime
