"""Agent tools. Each is deterministic retrieval over the user's own data (no LLM call).

Arguments come from the planner model, so they are validated here: unknown tools are
refused, document ids are checked against the user's documents, strings are bounded.
"""

from __future__ import annotations

import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from app.core.config import Settings
from app.db.pool import Pool, transaction
from app.gemini.client import GeminiClient
from app.retrieval.pipeline import retrieve
from app.retrieval.search import Hit

MAX_QUERY_CHARS = 500
SUMMARY_CHUNKS = 12
COMPARE_CHUNKS_PER_DOC = 4


class ToolError(Exception):
    """Invalid tool call (bad arguments); reported to the planner, never raised to users."""


@dataclass
class AgentContext:
    pool: Pool
    settings: Settings
    client: GeminiClient | None
    user_id: uuid.UUID
    scope: list[uuid.UUID] | None  # document ids the user restricted the run to
    evidence: dict[uuid.UUID, Hit] = field(default_factory=dict)  # insertion = relevance order
    degraded: bool = False

    def add(self, hits: list[Hit], limit: int) -> int:
        new = 0
        for h in hits:
            if h.chunk_id not in self.evidence and len(self.evidence) < limit:
                self.evidence[h.chunk_id] = h
                new += 1
        return new


@dataclass
class ToolResult:
    new_evidence: int
    note: str = ""


def _query(args: dict[str, Any], fallback: str) -> str:
    q = str(args.get("query") or fallback).strip()
    if not q:
        raise ToolError("query is required")
    return q[:MAX_QUERY_CHARS]


def owned_documents(ctx: AgentContext, ids: list[uuid.UUID]) -> list[uuid.UUID]:
    if not ids:
        return []
    with transaction(ctx.pool, ctx.settings.db_statement_timeout_ms) as conn:
        rows = conn.execute(
            "SELECT id FROM documents WHERE user_id = %s AND id = ANY(%s)", (ctx.user_id, ids)
        ).fetchall()
    found = {r["id"] for r in rows}
    return [i for i in ids if i in found]


def parse_document_ids(ctx: AgentContext, raw: object) -> list[uuid.UUID]:
    ids: list[uuid.UUID] = []
    for value in raw if isinstance(raw, list) else []:
        try:
            ids.append(uuid.UUID(str(value)))
        except ValueError:
            continue
    ids = list(dict.fromkeys(ids))[:10]
    if ctx.scope is not None:
        ids = [i for i in ids if i in ctx.scope]
    return owned_documents(ctx, ids)


def _retrieve(
    ctx: AgentContext,
    query: str,
    doc_ids: list[uuid.UUID] | None,
    top_n: int,
    exclude: set[uuid.UUID] | None = None,
) -> list[Hit]:
    result = retrieve(
        ctx.pool,
        ctx.settings,
        ctx.client,
        ctx.user_id,
        query,
        document_ids=doc_ids or ctx.scope,
        top_n=top_n,
        exclude_chunk_ids=exclude,
    )
    ctx.degraded = ctx.degraded or result.degraded
    return result.hits


def search_knowledge(ctx: AgentContext, args: dict[str, Any], task: str) -> ToolResult:
    query = _query(args, task)
    hits = _retrieve(ctx, query, None, ctx.settings.rerank_top_n)
    return ToolResult(ctx.add(hits, ctx.settings.agent_max_evidence_chunks))


def retrieve_more(ctx: AgentContext, args: dict[str, Any], task: str) -> ToolResult:
    """Additional evidence: same retrieval, excluding chunks already gathered."""
    query = _query(args, task)
    hits = _retrieve(ctx, query, None, ctx.settings.rerank_top_n, exclude=set(ctx.evidence))
    return ToolResult(ctx.add(hits, ctx.settings.agent_max_evidence_chunks))


def compare_documents(ctx: AgentContext, args: dict[str, Any], task: str) -> ToolResult:
    doc_ids = parse_document_ids(ctx, args.get("document_ids"))
    if len(doc_ids) < 2:
        raise ToolError("compare_documents needs at least two of the user's document ids")
    aspect = _query({"query": args.get("aspect") or args.get("query")}, task)
    new = 0
    for doc_id in doc_ids:  # balanced evidence: a few chunks from each document
        new += ctx.add(
            _retrieve(ctx, aspect, [doc_id], COMPARE_CHUNKS_PER_DOC),
            ctx.settings.agent_max_evidence_chunks,
        )
    return ToolResult(new, f"compared {len(doc_ids)} documents")


def summarize_document(ctx: AgentContext, args: dict[str, Any], task: str) -> ToolResult:
    """Gather chunks spread evenly across a document (beginning to end) for a summary."""
    doc_ids = parse_document_ids(ctx, args.get("document_ids"))
    if not doc_ids:
        raise ToolError("summarize_document needs one of the user's document ids")
    new = 0
    with transaction(ctx.pool, ctx.settings.db_statement_timeout_ms) as conn:
        for doc_id in doc_ids[:3]:
            rows = conn.execute(
                "WITH c AS (SELECT ch.id, ch.document_id, ch.ordinal, ch.heading_path, "
                "ch.page_start, ch.page_end, ch.content, ch.token_count, "
                "d.title AS document_title, d.filename, "
                "ntile(%s) OVER (ORDER BY ch.ordinal) AS bucket "
                "FROM chunks ch JOIN documents d ON d.id = ch.document_id "
                "AND d.user_id = ch.user_id WHERE ch.user_id = %s AND ch.document_id = %s) "
                "SELECT DISTINCT ON (bucket) * FROM c ORDER BY bucket, ordinal",
                (SUMMARY_CHUNKS, ctx.user_id, doc_id),
            ).fetchall()
            new += ctx.add([Hit.from_row(r) for r in rows], ctx.settings.agent_max_evidence_chunks)
    return ToolResult(new, f"sampled {new} chunks across {len(doc_ids[:3])} document(s)")


ToolFn = Callable[[AgentContext, dict[str, Any], str], ToolResult]

TOOLS: dict[str, ToolFn] = {
    "search_knowledge": search_knowledge,
    "retrieve_more": retrieve_more,
    "compare_documents": compare_documents,
    "summarize_document": summarize_document,
}

TOOL_DESCRIPTIONS = """\
- search_knowledge(query): hybrid search of the user's documents.
- retrieve_more(query): search again for NEW evidence (excludes chunks already gathered); use \
a different or more specific query to fill a gap.
- compare_documents(document_ids, aspect): gather balanced evidence about one aspect from \
2-10 documents.
- summarize_document(document_ids): sample chunks across 1-3 whole documents for a summary.
- finish: stop and write the final result from the gathered evidence."""


def call_signature(tool: str, args: dict[str, Any]) -> str:
    """Normalised identity of a call, used to refuse repeats (loop prevention)."""
    q = " ".join(str(args.get("query") or args.get("aspect") or "").lower().split())
    ids = ",".join(sorted(str(i) for i in args.get("document_ids") or []))
    return f"{tool}|{q}|{ids}"
