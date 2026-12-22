"""Retrieval-quality regression gate: golden dataset through the real API and Postgres.

Embeddings are faked (random but deterministic), so semantic similarity carries no signal
here: the evidence gate drops those matches and hybrid search must still find the answer
through full-text search. Lexical questions therefore have hard thresholds; paraphrased
questions are reported only (they need real embeddings: run ``python -m app.evaluation``).
Set EVAL_REPORT_PATH to also write the JSON report (CI uploads it as an artifact).
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from app.evaluation.dataset import load
from app.evaluation.runner import ingest, run
from tests.fake_gemini import FakeGemini
from tests.test_rag_db import _auth, _make

pytestmark = pytest.mark.db

THRESHOLDS = {"lexical_hit@5": 0.85, "lexical_mrr": 0.7}


def test_retrieval_quality_gate(migrated_db: str) -> None:
    data = load()
    fake = FakeGemini()
    fake.answer_fn = lambda prompt: {
        "answer": "From the sources [S1].",
        "citations": ["S1"],
        "insufficient_evidence": False,
    }
    with _make(migrated_db, fake, rate_limit_chat_per_minute=1000) as client:
        client.app.state.pool.wait(timeout=10)  # type: ignore[attr-defined]
        headers = _auth(client)
        docs = ingest(client, headers, data)
        assert len(docs) == len(data.corpus)
        report = run(client, headers, data, k=5, modes=("keyword", "hybrid"), generate=True)

    out = os.environ.get("EVAL_REPORT_PATH")
    if out:
        Path(out).write_text(json.dumps(report.to_dict(), indent=2), encoding="utf-8")
    print(json.dumps(report.retrieval, indent=2))

    for mode in ("keyword", "hybrid"):
        summary = report.retrieval[mode]
        for metric, minimum in THRESHOLDS.items():
            assert summary[metric] >= minimum, (mode, metric, summary)
        assert summary["degraded"] is False
    gen = report.generation
    assert gen is not None and gen["errors"] == 0
    assert len(report.per_question) == len(data.questions)
