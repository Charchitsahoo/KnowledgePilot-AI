"""Evaluation metrics and golden-dataset integrity (no database)."""

from __future__ import annotations

import math

import pytest

from app.evaluation import metrics as m
from app.evaluation.dataset import load
from app.ingestion.chunker import ChunkingConfig
from app.ingestion.pipeline import IngestionLimits, process_upload


def test_rank_metrics() -> None:
    rel = [False, True, False, True]
    assert m.first_relevant_rank(rel) == 2
    assert m.hit_at_k(rel, 1) == 0.0 and m.hit_at_k(rel, 2) == 1.0
    assert m.reciprocal_rank(rel) == 0.5
    assert m.reciprocal_rank([False, False]) == 0.0
    ideal = 1 + 1 / math.log2(3)
    assert m.ndcg_at_k(rel, 4) == pytest.approx((1 / math.log2(3) + 1 / math.log2(5)) / ideal)
    assert m.ndcg_at_k([True, True], 2) == 1.0
    assert m.ndcg_at_k([False], 1) == 0.0


def test_relevance_and_answers_ignore_case_and_spacing() -> None:
    assert m.is_relevant(
        "Full-time employees receive 27  DAYS of paid\nannual leave",
        ["27 days of paid annual leave"],
    )
    assert not m.is_relevant("28 days", ["27 days"])
    assert m.answer_correct("You get **27** days [S1].", ["27"])
    assert m.answer_correct("It\u2019s twelve weeks", ["it's twelve"])


def test_citation_precision_and_avg() -> None:
    assert m.citation_precision([], ["x"]) is None
    assert m.citation_precision(["has x", "no"], ["x"]) == 0.5
    assert m.avg([None, 1.0, 0.0]) == 0.5
    assert m.avg([None]) is None


def test_golden_dataset_is_consistent() -> None:
    """Every answerable question's evidence lives in exactly one chunk of its document."""
    data = load()
    assert {q.kind for q in data.questions} == {"lexical", "paraphrase", "unanswerable"}
    limits = IngestionLimits(10_000_000, 500, 5_000_000, 30)
    chunks = {
        name: process_upload(name, raw, limits, ChunkingConfig()).chunks
        for name, raw in data.corpus.items()
    }
    for q in data.questions:
        if not q.answerable:
            assert not q.evidence and q.document is None
            continue
        assert q.document is not None
        matching = [c for c in chunks[q.document] if m.is_relevant(c.content, q.evidence)]
        assert len(matching) == 1, q.id
        assert q.answer_contains, q.id
