"""Research agent end-to-end against an isolated Postgres+pgvector DB (fake Gemini)."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from typing import Any

import pytest
from fastapi.testclient import TestClient

from tests.fake_gemini import FakeGemini
from tests.test_rag_db import EXPENSES, HANDBOOK, _auth, _make, _upload

pytestmark = pytest.mark.db

Answer = dict[str, Any]


def scripted(
    planner: Callable[[str], Answer] | None = None,
    synth: Callable[[str], Answer] | None = None,
) -> Callable[[str], Answer]:
    """Route fake generateContent calls: planner prompts vs synthesis prompts."""

    def default_synth(_p: str) -> Answer:
        return {
            "answer": "Employees get 25 days of paid annual leave [S1].",
            "citations": ["S1"],
            "insufficient_evidence": False,
            "missing_information": [],
        }

    def fn(prompt: str) -> Answer:
        if prompt.startswith("<instructions>"):
            return (synth or default_synth)(prompt)
        return (planner or (lambda _p: {"action": "finish", "reason": "enough"}))(prompt)

    return fn


@pytest.fixture
def fake() -> FakeGemini:
    return FakeGemini()


def _client(migrated_db: str, fake: FakeGemini, **overrides: object) -> TestClient:
    return _make(migrated_db, fake, **overrides)


@pytest.fixture
def client(migrated_db: str, fake: FakeGemini) -> Iterator[TestClient]:
    with _client(migrated_db, fake) as c:
        c.app.state.pool.wait(timeout=10)  # type: ignore[attr-defined]
        yield c


@pytest.fixture
def alice(client: TestClient) -> dict[str, Any]:
    h = _auth(client)
    hb = _upload(client, h, HANDBOOK, "handbook.md")
    ex = _upload(client, h, EXPENSES, "expenses.md")
    return {"h": h, "handbook": hb["id"], "expenses": ex["id"]}


def _run(c: TestClient, h: dict[str, str], **body: object) -> Any:
    return c.post("/api/v1/agent/runs", headers=h, json=body)


def test_answer_run_is_bounded_cited_and_persisted(
    client: TestClient, alice: dict[str, Any], fake: FakeGemini
) -> None:
    fake.answer_fn = scripted()
    r = _run(client, alice["h"], task="How many days of annual leave do employees get?")
    assert r.status_code == 201, r.text
    body = r.json()
    assert body["status"] == "completed" and body["stop_reason"] == "planner_finished"
    assert body["steps"][0]["tool"] == "search_knowledge" and body["steps"][0]["executed"]
    assert body["gemini_calls"] == 2  # one planner call + one synthesis
    assert "25 days" in body["citations"][0]["snippet"]

    h = alice["h"]
    got = client.get(f"/api/v1/agent/runs/{body['run_id']}", headers=h).json()
    assert got["answer"] == body["answer"] and got["steps"] == body["steps"]
    assert [x["id"] for x in client.get("/api/v1/agent/runs", headers=h).json()] == [body["run_id"]]

    bob = _auth(client, "b@example.com")
    assert client.get(f"/api/v1/agent/runs/{body['run_id']}", headers=bob).status_code == 404
    assert client.delete(f"/api/v1/agent/runs/{body['run_id']}", headers=bob).status_code == 404
    assert client.delete(f"/api/v1/agent/runs/{body['run_id']}", headers=h).status_code == 204


def test_repeated_planner_calls_are_refused(
    client: TestClient, alice: dict[str, Any], fake: FakeGemini
) -> None:
    fake.answer_fn = scripted(
        lambda _p: {"action": "search_knowledge", "query": "annual leave", "reason": "again"}
    )
    body = _run(client, alice["h"], task="annual leave").json()
    assert body["stop_reason"] == "repeated_calls"
    assert [s["note"] for s in body["steps"][-2:]] == ["refused: repeated call"] * 2


def test_runaway_planner_hits_hard_limits(migrated_db: str, fake: FakeGemini) -> None:
    counter = iter(range(1000))
    fake.answer_fn = scripted(
        lambda _p: {"action": "retrieve_more", "query": f"days q{next(counter)}", "reason": "more"}
    )
    with _client(migrated_db, fake, agent_max_steps=3, agent_max_gemini_calls=4) as c:
        c.app.state.pool.wait(timeout=10)  # type: ignore[attr-defined]
        h = _auth(c)
        _upload(c, h, HANDBOOK, "handbook.md")
        body = _run(c, h, task="leave").json()
    assert body["gemini_calls"] <= 4
    assert sum(s["executed"] for s in body["steps"]) <= 3
    assert body["stop_reason"] in {"max_steps", "gemini_budget", "no_new_evidence"}


def test_planner_cannot_reach_other_users_documents(
    client: TestClient, alice: dict[str, Any], fake: FakeGemini
) -> None:
    bob = _auth(client, "b@example.com")
    bob_doc = _upload(client, bob, b"# Secret\n\nBob's salary is 1 million.\n", "s.md")["id"]
    fake.answer_fn = scripted(
        lambda _p: {
            "action": "compare_documents",
            "aspect": "salary",
            "document_ids": [bob_doc, alice["handbook"]],
            "reason": "compare",
        }
    )
    body = _run(client, alice["h"], task="annual leave").json()
    planner_steps = [s for s in body["steps"] if s["source"] == "planner"]
    assert planner_steps[0]["note"].startswith("invalid call")
    assert not planner_steps[0]["executed"]
    assert all(c["document_id"] != bob_doc for c in body["citations"])
    assert all("1 million" not in p for p in fake.prompts)


def test_compare_gathers_evidence_from_each_document(
    client: TestClient, alice: dict[str, Any], fake: FakeGemini
) -> None:
    seen: list[str] = []

    def synth(prompt: str) -> Answer:
        seen.append(prompt)
        return {
            "answer": "Leave is 25 days [S1]; expenses are reimbursed in 30 days [S2].",
            "citations": ["S1", "S2"],
            "insufficient_evidence": False,
            "missing_information": [],
        }

    fake.answer_fn = scripted(synth=synth)
    body = _run(
        client,
        alice["h"],
        task="days",
        task_type="compare",
        document_ids=[alice["handbook"], alice["expenses"]],
    ).json()
    assert body["steps"][0]["tool"] == "compare_documents"
    assert "Handbook" in seen[0] and "Expenses" in seen[0]
    assert "Compare the documents" in seen[0]


def test_compare_requires_two_documents(client: TestClient, alice: dict[str, Any]) -> None:
    r = _run(client, alice["h"], task="x", task_type="compare", document_ids=[alice["handbook"]])
    assert r.status_code == 422


def test_summarize_samples_whole_document(
    client: TestClient, alice: dict[str, Any], fake: FakeGemini
) -> None:
    fake.answer_fn = scripted(
        synth=lambda _p: {
            "answer": "Overview [S1].\n- Remote work [S2]",
            "citations": ["S1", "S2"],
            "insufficient_evidence": False,
            "missing_information": [],
        }
    )
    body = _run(
        client,
        alice["h"],
        task="Summarize",
        task_type="summarize",
        document_ids=[alice["handbook"]],
    ).json()
    assert body["steps"][0]["tool"] == "summarize_document"
    assert {c["document_id"] for c in body["citations"]} == {alice["handbook"]}


def test_quiz_keeps_only_grounded_questions(
    client: TestClient, alice: dict[str, Any], fake: FakeGemini
) -> None:
    q = {
        "question": "How many leave days?",
        "options": ["10", "25", "30", "40"],
        "answer": "25",
        "explanation": "Stated in the handbook.",
        "citations": ["S1"],
    }
    fake.answer_fn = scripted(
        synth=lambda _p: {
            "answer": "Quiz on leave.",
            "citations": [],
            "insufficient_evidence": False,
            "missing_information": [],
            "questions": [q, {**q, "answer": "99"}, {**q, "citations": ["S9"]}],
        }
    )
    body = _run(client, alice["h"], task="annual leave", task_type="quiz", num_questions=3).json()
    assert len(body["questions"]) == 1 and body["questions"][0]["answer"] == "25"
    assert body["citations"] and body["insufficient_evidence"] is False
    assert "exactly 3 questions" in fake.prompts[-1]


def test_gap_filling_retrieves_additional_evidence(migrated_db: str, fake: FakeGemini) -> None:
    rounds: list[int] = []

    def synth(_p: str) -> Answer:
        rounds.append(1)
        if len(rounds) == 1:
            return {
                "answer": "Leave is 25 days [S1].",
                "citations": ["S1"],
                "insufficient_evidence": True,
                "missing_information": ["remote work policy"],
            }
        return {
            "answer": "Leave is 25 days [S1]; remote work two days [S2].",
            "citations": ["S1", "S2"],
            "insufficient_evidence": False,
            "missing_information": [],
        }

    fake.answer_fn = scripted(synth=synth)
    with _client(migrated_db, fake, agent_use_planner=False, rerank_top_n=1) as c:
        c.app.state.pool.wait(timeout=10)  # type: ignore[attr-defined]
        h = _auth(c)
        _upload(c, h, HANDBOOK, "handbook.md")
        body = _run(c, h, task="annual leave days").json()
    gap = [s for s in body["steps"] if s["source"] == "gap_fill"]
    assert gap and gap[0]["tool"] == "retrieve_more" and gap[0]["new_evidence"] >= 1
    assert body["status"] == "completed" and body["stop_reason"] == "gap_filled"
    assert body["gemini_calls"] == 2


def test_gaps_task_reports_missing_information(
    client: TestClient, alice: dict[str, Any], fake: FakeGemini
) -> None:
    fake.answer_fn = scripted(
        synth=lambda _p: {
            "answer": "The handbook covers leave [S1] but not sick leave.",
            "citations": ["S1"],
            "insufficient_evidence": False,
            "missing_information": ["sick leave policy"],
        }
    )
    body = _run(client, alice["h"], task="What is missing about leave?", task_type="gaps").json()
    assert body["missing_information"] == ["sick leave policy"]
    assert not any(s["source"] == "gap_fill" for s in body["steps"])


def test_no_evidence_skips_synthesis(
    client: TestClient, alice: dict[str, Any], fake: FakeGemini
) -> None:
    fake.answer_fn = scripted()
    body = _run(client, alice["h"], task="zebra quantum xylophone").json()
    assert body["status"] == "partial" and body["insufficient_evidence"] is True
    assert body["citations"] == [] and body["missing_information"]
    assert not any(p.startswith("<instructions>") for p in fake.prompts)


def test_agent_respects_daily_quota(migrated_db: str, fake: FakeGemini) -> None:
    fake.answer_fn = scripted()
    with _client(migrated_db, fake, max_chat_requests_per_user_per_day=2) as c:
        c.app.state.pool.wait(timeout=10)  # type: ignore[attr-defined]
        h = _auth(c)
        _upload(c, h, HANDBOOK, "handbook.md")
        assert _run(c, h, task="annual leave").json()["gemini_calls"] == 2
        r = _run(c, h, task="annual leave")
        assert r.status_code == 429 and r.json()["error"]["code"] == "daily_quota_reached"


def test_agent_requires_gemini(migrated_db: str) -> None:
    with _make(migrated_db, None) as c:
        c.app.state.pool.wait(timeout=10)  # type: ignore[attr-defined]
        r = _run(c, _auth(c), task="hi")
        assert r.status_code == 503 and r.json()["error"]["code"] == "generation_not_configured"


def test_foreign_document_ids_are_rejected(
    client: TestClient, alice: dict[str, Any], fake: FakeGemini
) -> None:
    bob = _auth(client, "b@example.com")
    bob_doc = _upload(client, bob, EXPENSES, "e.md")["id"]
    r = _run(client, alice["h"], task="x", task_type="summarize", document_ids=[bob_doc])
    assert r.status_code == 404 and r.json()["error"]["code"] == "document_not_found"
    assert fake.generate_calls == 0
