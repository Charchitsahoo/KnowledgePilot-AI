"""Run the golden dataset through the real API (in-process) and compute metrics.

Retrieval metrics per mode (keyword / semantic / hybrid), over answerable questions:
hit@1, hit@k, MRR, nDCG@k; plus, for unanswerable questions, how often retrieval
correctly returns nothing ("abstention"). With ``generate=True`` the /chat endpoint is
also evaluated: answer accuracy, citation precision, abstention on unanswerable
questions (insufficient_evidence), grounding score and latency.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

from fastapi.testclient import TestClient

from app.evaluation import metrics as m
from app.evaluation.dataset import Dataset, Question

MODES = ("keyword", "semantic", "hybrid")


@dataclass
class EvalReport:
    k: int
    questions: int
    retrieval: dict[str, dict[str, Any]] = field(default_factory=dict)
    generation: dict[str, Any] | None = None
    per_question: list[dict[str, Any]] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "k": self.k,
            "questions": self.questions,
            "retrieval": self.retrieval,
            "generation": self.generation,
            "notes": self.notes,
            "per_question": self.per_question,
        }


def ingest(client: TestClient, headers: dict[str, str], dataset: Dataset) -> list[dict[str, Any]]:
    docs = []
    for name, data in dataset.corpus.items():
        r = client.post(
            "/api/v1/documents", headers=headers, files={"file": (name, data, "text/markdown")}
        )
        if r.status_code not in (201, 409):
            raise RuntimeError(f"upload of {name} failed: {r.status_code} {r.text[:200]}")
        docs.append(r.json())
    return docs


def _summarise(rows: list[dict[str, Any]], k: int) -> dict[str, Any]:
    answerable = [r for r in rows if r["answerable"]]
    unanswerable = [r for r in rows if not r["answerable"]]
    out: dict[str, Any] = {
        "hit@1": m.avg([m.hit_at_k(r["relevance"], 1) for r in answerable]),
        f"hit@{k}": m.avg([m.hit_at_k(r["relevance"], k) for r in answerable]),
        "mrr": m.avg([m.reciprocal_rank(r["relevance"]) for r in answerable]),
        f"ndcg@{k}": m.avg([m.ndcg_at_k(r["relevance"], k) for r in answerable]),
        "abstention": m.avg([1.0 if not r["relevance"] else 0.0 for r in unanswerable]),
        "degraded": any(r["degraded"] for r in rows),
    }
    for kind in ("lexical", "paraphrase"):
        subset = [r for r in answerable if r["kind"] == kind]
        out[f"{kind}_hit@{k}"] = m.avg([m.hit_at_k(r["relevance"], k) for r in subset])
        out[f"{kind}_mrr"] = m.avg([m.reciprocal_rank(r["relevance"]) for r in subset])
    return out


def evaluate_retrieval(
    client: TestClient, headers: dict[str, str], questions: tuple[Question, ...], mode: str, k: int
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    rows = []
    for q in questions:
        r = client.post(
            "/api/v1/search", headers=headers, json={"query": q.question, "mode": mode, "limit": k}
        )
        r.raise_for_status()
        body = r.json()
        relevance = [m.is_relevant(hit["content"], q.evidence) for hit in body["results"]]
        rows.append(
            {
                "id": q.id,
                "kind": q.kind,
                "answerable": q.answerable,
                "relevance": relevance,
                "rank": m.first_relevant_rank(relevance),
                "degraded": body["degraded"],
            }
        )
    return _summarise(rows, k), rows


def evaluate_generation(
    client: TestClient, headers: dict[str, str], questions: tuple[Question, ...]
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    rows = []
    for q in questions:
        started = time.perf_counter()
        r = client.post("/api/v1/chat", headers=headers, json={"question": q.question})
        latency = time.perf_counter() - started
        if r.status_code != 200:
            rows.append({"id": q.id, "error": r.json().get("error", {}).get("code", r.status_code)})
            continue
        body = r.json()
        cited = [c["snippet"] for c in body["citations"]]
        rows.append(
            {
                "id": q.id,
                "kind": q.kind,
                "answerable": q.answerable,
                "abstained": body["insufficient_evidence"],
                "correct": m.answer_correct(body["answer"], q.answer_contains)
                if q.answerable
                else None,
                "citation_precision": m.citation_precision(cited, q.evidence)
                if q.answerable
                else None,
                "grounding": body["grounding_score"],
                "latency_s": round(latency, 3),
            }
        )
    ok = [r for r in rows if "error" not in r]
    answerable = [r for r in ok if r["answerable"]]
    unanswerable = [r for r in ok if not r["answerable"]]
    summary = {
        "answer_accuracy": m.avg([1.0 if r["correct"] else 0.0 for r in answerable]),
        "answered_rate": m.avg([0.0 if r["abstained"] else 1.0 for r in answerable]),
        "abstention_on_unanswerable": m.avg([1.0 if r["abstained"] else 0.0 for r in unanswerable]),
        "citation_precision": m.avg([r["citation_precision"] for r in answerable]),
        "grounding_score": m.avg([r["grounding"] for r in answerable]),
        "latency_p50_s": _percentile([r["latency_s"] for r in ok], 0.5),
        "latency_max_s": max((r["latency_s"] for r in ok), default=None),
        "errors": len(rows) - len(ok),
    }
    return summary, rows


def _percentile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(q * len(ordered)))]


def run(
    client: TestClient,
    headers: dict[str, str],
    dataset: Dataset,
    *,
    k: int = 5,
    modes: tuple[str, ...] = MODES,
    generate: bool = False,
) -> EvalReport:
    report = EvalReport(k=k, questions=len(dataset.questions))
    by_id: dict[str, dict[str, Any]] = {
        q.id: {"id": q.id, "kind": q.kind} for q in dataset.questions
    }
    for mode in modes:
        summary, rows = evaluate_retrieval(client, headers, dataset.questions, mode, k)
        report.retrieval[mode] = summary
        if summary["degraded"]:
            report.notes.append(f"{mode}: semantic search unavailable, ran as keyword-only")
        for row in rows:
            by_id[row["id"]][f"{mode}_rank"] = row["rank"]
    if generate:
        summary, rows = evaluate_generation(client, headers, dataset.questions)
        report.generation = summary
        for row in rows:
            by_id[row["id"]].update({f"chat_{k2}": v for k2, v in row.items() if k2 != "id"})
    report.per_question = list(by_id.values())
    return report
