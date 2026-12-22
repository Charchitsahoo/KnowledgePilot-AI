"""Pure metric functions (no I/O), so they are unit-testable."""

from __future__ import annotations

import math
import re
from collections.abc import Sequence
from statistics import mean

_WS = re.compile(r"\s+")


def normalise(text: str) -> str:
    return _WS.sub(" ", text.replace("\u2019", "'")).strip().lower()


def is_relevant(content: str, evidence: Sequence[str]) -> bool:
    """A retrieved chunk is relevant if it contains any evidence phrase."""
    body = normalise(content)
    return any(normalise(e) in body for e in evidence)


def first_relevant_rank(relevance: Sequence[bool]) -> int | None:
    return next((i + 1 for i, r in enumerate(relevance) if r), None)


def hit_at_k(relevance: Sequence[bool], k: int) -> float:
    return 1.0 if any(relevance[:k]) else 0.0


def reciprocal_rank(relevance: Sequence[bool]) -> float:
    rank = first_relevant_rank(relevance)
    return 1.0 / rank if rank else 0.0


def ndcg_at_k(relevance: Sequence[bool], k: int) -> float:
    """Binary-relevance nDCG@k; the ideal ranking puts every relevant result first."""
    dcg = sum(1.0 / math.log2(i + 2) for i, r in enumerate(relevance[:k]) if r)
    ideal_n = min(sum(relevance), k)
    idcg = sum(1.0 / math.log2(i + 2) for i in range(ideal_n))
    return dcg / idcg if idcg else 0.0


def answer_correct(answer: str, accepted: Sequence[str]) -> bool:
    body = normalise(answer)
    return any(normalise(a) in body for a in accepted)


def citation_precision(cited_contents: Sequence[str], evidence: Sequence[str]) -> float | None:
    """Share of cited sources that actually contain the evidence (None if nothing cited)."""
    if not cited_contents:
        return None
    return sum(is_relevant(c, evidence) for c in cited_contents) / len(cited_contents)


def avg(values: Sequence[float | None]) -> float | None:
    present = [v for v in values if v is not None]
    return round(mean(present), 4) if present else None
