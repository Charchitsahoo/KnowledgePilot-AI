"""Golden evaluation dataset (backend/eval): a small fictional corpus plus labelled questions."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

DEFAULT_DIR = Path(__file__).resolve().parents[2] / "eval"

Kind = Literal["lexical", "paraphrase", "unanswerable"]


@dataclass(frozen=True)
class Question:
    id: str
    kind: Kind
    question: str
    evidence: tuple[str, ...]  # phrases a relevant chunk contains
    document: str | None
    answer_contains: tuple[str, ...]  # any one must appear in a correct answer

    @property
    def answerable(self) -> bool:
        return self.kind != "unanswerable"


@dataclass(frozen=True)
class Dataset:
    corpus: dict[str, bytes]  # filename -> raw bytes
    questions: tuple[Question, ...]


def load(directory: Path = DEFAULT_DIR) -> Dataset:
    corpus = {
        p.name: p.read_bytes() for p in sorted((directory / "corpus").iterdir()) if p.is_file()
    }
    questions: list[Question] = []
    for line in (directory / "questions.jsonl").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        raw = json.loads(line)
        q = Question(
            id=raw["id"],
            kind=raw["kind"],
            question=raw["question"],
            evidence=tuple(raw["evidence"]),
            document=raw["document"],
            answer_contains=tuple(raw["answer_contains"]),
        )
        if q.answerable and (not q.evidence or q.document not in corpus):
            raise ValueError(f"{q.id}: answerable questions need evidence and a corpus document")
        questions.append(q)
    if len({q.id for q in questions}) != len(questions):
        raise ValueError("duplicate question ids")
    return Dataset(corpus, tuple(questions))
