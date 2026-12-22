"""Bounded research-agent loop.

    initial deterministic tool  →  planner loop (LLM picks next tool or finish)
                                →  synthesis (LLM writes result from evidence)
                                →  optional gap-filling round (retrieve_more on reported gaps)

Hard limits, each a guaranteed stop (no unbounded loops):
* ``agent_max_steps`` tool executions per run (initial + planner + gap-filling);
* ``agent_max_gemini_calls`` model calls per run (one is always reserved for synthesis),
  further capped by the user's remaining daily quota;
* ``agent_timeout_s`` wall-clock deadline;
* ``agent_max_evidence_chunks`` evidence pool size;
* repeated identical calls are refused, and two refusals end planning;
* two consecutive steps without new evidence end planning;
* two invalid tool calls end planning;
* at most ``agent_max_synthesis_rounds`` synthesis passes.
The planner can only choose from a fixed tool list with validated arguments, so a prompt
injection in a document can at worst trigger a few extra searches of the user's own data.
"""

from __future__ import annotations

import logging
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Literal

from app.agent import prompts
from app.agent.tools import TOOLS, AgentContext, ToolError, call_signature, parse_document_ids
from app.core.config import Settings
from app.db import conversations as convo
from app.db.pool import Pool, transaction
from app.gemini.client import GeminiClient, GeminiError
from app.generation.answer import NOT_FOUND_ANSWER, grounding_score, validate
from app.retrieval.context import (
    ContextSource,
    format_sources,
    sanitize_source_text,
    select_context,
)
from app.retrieval.search import Hit

logger = logging.getLogger(__name__)

TaskType = Literal["answer", "compare", "summarize", "quiz", "gaps"]
Status = Literal["completed", "partial", "failed"]


@dataclass
class AgentRequest:
    task: str
    task_type: TaskType = "answer"
    document_ids: list[uuid.UUID] | None = None
    num_questions: int = 5


@dataclass
class AgentOutcome:
    status: Status
    stop_reason: str
    answer: str
    citations: list[ContextSource]
    insufficient_evidence: bool
    missing_information: list[str]
    questions: list[dict[str, Any]]
    grounding_score: float | None
    warnings: list[str]
    steps: list[dict[str, Any]]
    gemini_calls: int
    degraded: bool
    duration_ms: int


@dataclass
class _Run:
    ctx: AgentContext
    settings: Settings
    client: GeminiClient
    req: AgentRequest
    clock: Callable[[], float]
    deadline: float
    gemini_budget: int
    steps: list[dict[str, Any]] = field(default_factory=list)
    seen: set[str] = field(default_factory=set)
    gemini_calls: int = 0
    warnings: list[str] = field(default_factory=list)

    @property
    def steps_left(self) -> int:
        return self.settings.agent_max_steps - len([s for s in self.steps if s["executed"]])

    def time_left(self) -> bool:
        return self.clock() < self.deadline

    def can_call_gemini(self, reserve: int = 0) -> bool:
        return self.gemini_calls + reserve < self.gemini_budget and self.time_left()

    def gemini(
        self, *, system: str, prompt: str, schema: dict[str, Any], max_tokens: int
    ) -> dict[str, Any]:
        s = self.settings
        self.gemini_calls += 1
        raw, tokens = self.client.generate_json(
            model=s.generation_model,
            system=system,
            prompt=prompt,
            schema=schema,
            temperature=s.generation_temperature,
            max_output_tokens=max_tokens,
            thinking_budget=s.generation_thinking_budget
            if s.generation_thinking_budget >= 0
            else None,
            deadline=min(self.deadline, self.clock() + s.generation_timeout_s),
        )
        with transaction(self.ctx.pool, s.db_statement_timeout_ms) as conn:
            convo.log_generation(conn, self.ctx.user_id, s.generation_model, tokens)
        return raw

    def execute(self, tool: str, args: dict[str, Any], source: str, reason: str = "") -> int:
        """Run one tool call with loop protection; returns new evidence count (-1 if refused)."""
        record: dict[str, Any] = {
            "step": len(self.steps) + 1,
            "source": source,
            "tool": tool,
            "args": _public_args(args),
            "reason": sanitize_source_text(reason)[:300],
            "executed": False,
            "new_evidence": 0,
            "note": "",
        }
        self.steps.append(record)
        sig = call_signature(tool, args)
        if sig in self.seen:
            record["note"] = "refused: repeated call"
            return -1
        if tool not in TOOLS:
            record["note"] = "refused: unknown tool"
            return -1
        self.seen.add(sig)
        started = self.clock()
        try:
            result = TOOLS[tool](self.ctx, args, self.req.task)
        except ToolError as exc:
            record["note"] = f"invalid call: {exc}"
            return -1
        record.update(
            executed=True,
            new_evidence=result.new_evidence,
            note=result.note,
            total_evidence=len(self.ctx.evidence),
            duration_ms=int((self.clock() - started) * 1000),
        )
        return result.new_evidence


def _public_args(args: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key in ("query", "aspect"):
        if args.get(key):
            out[key] = sanitize_source_text(str(args[key]))[:200]
    if args.get("document_ids"):
        out["document_ids"] = [str(i) for i in args["document_ids"]][:10]
    return out


def _initial_call(req: AgentRequest) -> tuple[str, dict[str, Any]]:
    ids = [str(i) for i in req.document_ids or []]
    if req.task_type == "compare" and len(ids) >= 2:
        return "compare_documents", {"document_ids": ids, "aspect": req.task}
    if req.task_type == "summarize" and ids:
        return "summarize_document", {"document_ids": ids}
    return "search_knowledge", {"query": req.task}


def _plan(run: _Run) -> str:
    """Planner loop. Returns the stop reason."""
    s = run.settings
    with transaction(run.ctx.pool, s.db_statement_timeout_ms) as conn:
        docs = conn.execute(
            "SELECT id, title FROM documents WHERE user_id = %s "
            "AND (%s::uuid[] IS NULL OR id = ANY(%s::uuid[])) ORDER BY created_at DESC LIMIT 50",
            (run.ctx.user_id, run.ctx.scope, run.ctx.scope),
        ).fetchall()
    documents = [(str(d["id"]), d["title"] or "") for d in docs]
    refusals = invalid = no_progress = 0
    while True:
        if run.steps_left <= 0:
            return "max_steps"
        if not run.time_left():
            return "timeout"
        if not run.can_call_gemini(reserve=1):  # keep one call for synthesis
            return "gemini_budget"
        if len(run.ctx.evidence) >= s.agent_max_evidence_chunks:
            return "evidence_limit"
        prompt = prompts.planner_prompt(
            run.req.task,
            run.req.task_type,
            documents,
            list(run.ctx.evidence.values()),
            run.steps,
            run.steps_left,
        )
        try:
            decision = run.gemini(
                system=prompts.PLANNER_SYSTEM,
                prompt=prompt,
                schema=prompts.PLANNER_SCHEMA,
                max_tokens=512,
            )
        except GeminiError as exc:
            logger.warning(
                "planner failed: %s status=%s detail=%s",
                type(exc).__name__,
                exc.status_code,
                exc.detail,
            )
            run.warnings.append("planning stopped early (AI service error)")
            return "planner_error"
        action = str(decision.get("action") or "finish")
        if action == "finish":
            return "planner_finished"
        args = {k: decision.get(k) for k in ("query", "aspect", "document_ids") if decision.get(k)}
        new = run.execute(action, args, "planner", str(decision.get("reason") or ""))
        if new < 0:
            last_note = run.steps[-1]["note"]
            if last_note.startswith("refused"):
                refusals += 1
                if refusals >= 2:
                    return "repeated_calls"
            else:
                invalid += 1
                if invalid >= 2:
                    return "invalid_calls"
            continue
        no_progress = no_progress + 1 if new == 0 else 0
        if no_progress >= 2:
            return "no_new_evidence"


def _ordered_evidence(ctx: AgentContext, task_type: str) -> list[Hit]:
    hits = list(ctx.evidence.values())
    if task_type == "summarize":
        return sorted(hits, key=lambda h: (str(h.document_id), h.ordinal))
    if task_type != "compare":
        return hits
    by_doc: dict[uuid.UUID, list[Hit]] = {}
    for h in hits:
        by_doc.setdefault(h.document_id, []).append(h)
    ordered: list[Hit] = []
    while any(by_doc.values()):  # round-robin so every document gets context budget
        for doc_hits in by_doc.values():
            if doc_hits:
                ordered.append(doc_hits.pop(0))
    return ordered


def _validate_questions(
    raw: object, by_id: dict[str, ContextSource], limit: int
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for q in raw if isinstance(raw, list) else []:
        if not isinstance(q, dict) or len(out) >= limit:
            continue
        question = str(q.get("question") or "").strip()
        options = list(
            dict.fromkeys(str(o).strip() for o in q.get("options") or [] if str(o).strip())
        )
        answer = str(q.get("answer") or "").strip()
        match = next((o for o in options if o.lower() == answer.lower()), None)
        cites = [c for c in q.get("citations") or [] if isinstance(c, str) and c in by_id]
        if not question or not 2 <= len(options) <= 6 or match is None or not cites:
            continue  # malformed or ungrounded question: drop it
        out.append(
            {
                "question": question[:500],
                "options": [o[:300] for o in options],
                "answer": match[:300],
                "explanation": str(q.get("explanation") or "")[:800],
                "citations": list(dict.fromkeys(cites)),
            }
        )
    return out


def _synthesize(
    run: _Run,
) -> tuple[str, list[ContextSource], bool, list[str], list[dict[str, Any]], float | None]:
    s, req = run.settings, run.req
    sources = select_context(_ordered_evidence(run.ctx, req.task_type), s.max_context_tokens)
    raw = run.gemini(
        system=prompts.SYNTHESIS_SYSTEM,
        prompt=prompts.synthesis_prompt(
            req.task, req.task_type, format_sources(sources), req.num_questions
        ),
        schema=prompts.SYNTHESIS_SCHEMA,
        max_tokens=s.generation_max_output_tokens,
    )
    answer, cited, insufficient, warnings = validate(raw, sources)
    run.warnings.extend(w for w in warnings if w not in run.warnings)
    by_id = {c.source_id: c for c in sources}
    questions: list[dict[str, Any]] = []
    if req.task_type == "quiz":
        questions = _validate_questions(raw.get("questions"), by_id, req.num_questions)
        for q in questions:
            for sid in q["citations"]:
                if by_id[sid] not in cited:
                    cited.append(by_id[sid])
        if questions:
            # Grounding lives in each question's citations, not in the one-line description.
            insufficient = bool(raw.get("insufficient_evidence"))
            run.warnings[:] = [w for w in run.warnings if "no valid citations" not in w]
        else:
            insufficient = True
            run.warnings.append("no grounded quiz questions could be generated")
    missing = [
        sanitize_source_text(str(m)).strip()[:300]
        for m in raw.get("missing_information") or []
        if str(m).strip()
    ][:10]
    score = grounding_score(answer, cited)
    return answer, cited, insufficient, missing, questions, score


def run_agent(
    pool: Pool,
    settings: Settings,
    client: GeminiClient,
    user_id: uuid.UUID,
    req: AgentRequest,
    daily_generations_left: int,
    clock: Callable[[], float] = time.monotonic,
) -> AgentOutcome:
    started = clock()
    ctx = AgentContext(pool, settings, client, user_id, req.document_ids)
    if req.document_ids:
        ctx.scope = parse_document_ids(ctx, [str(i) for i in req.document_ids]) or []
    run = _Run(
        ctx,
        settings,
        client,
        req,
        clock,
        started + settings.agent_timeout_s,
        min(settings.agent_max_gemini_calls, daily_generations_left),
    )

    tool, args = _initial_call(req)
    run.execute(tool, args, "initial", "deterministic first step for this task type")
    stop_reason = _plan(run) if settings.agent_use_planner else "planner_disabled"

    answer: str = NOT_FOUND_ANSWER
    cited: list[ContextSource] = []
    insufficient = True
    missing: list[str] = []
    questions: list[dict[str, Any]] = []
    score: float | None = None
    for round_no in range(settings.agent_max_synthesis_rounds):
        if not ctx.evidence:
            missing = ["No relevant content was found in your documents for this task."]
            break
        if not run.can_call_gemini():
            run.warnings.append("AI call budget exhausted before writing the result")
            stop_reason = "gemini_budget"
            break
        answer, cited, insufficient, missing, questions, score = _synthesize(run)
        wants_more = (insufficient or missing) and req.task_type != "gaps"
        last_round = round_no == settings.agent_max_synthesis_rounds - 1
        if not wants_more or last_round or run.steps_left <= 0 or not run.can_call_gemini():
            break
        new = 0
        for gap in missing[:2]:  # retrieve additional evidence for the reported gaps
            if run.steps_left <= 0:
                break
            new += max(
                run.execute(
                    "retrieve_more",
                    {"query": gap},
                    "gap_fill",
                    "fill a gap reported by the synthesis step",
                ),
                0,
            )
        if new == 0:
            break
        stop_reason = "gap_filled"

    status: Status = "partial" if insufficient else "completed"
    if score is not None and score < settings.min_grounding_score and not insufficient:
        run.warnings.append("parts of this result may not be directly supported by the sources")
    return AgentOutcome(
        status=status,
        stop_reason=stop_reason,
        answer=answer,
        citations=cited,
        insufficient_evidence=insufficient,
        missing_information=missing,
        questions=questions,
        grounding_score=score,
        warnings=run.warnings,
        steps=[
            {k: v for k, v in s.items() if k != "executed"} | {"executed": s["executed"]}
            for s in run.steps
        ],
        gemini_calls=run.gemini_calls,
        degraded=ctx.degraded,
        duration_ms=int((clock() - started) * 1000),
    )
