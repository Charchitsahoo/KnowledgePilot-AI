from __future__ import annotations

import json
import math

import httpx
import pytest

from app.embeddings.service import embedding_input, input_hash, vector_literal
from app.gemini.client import (
    GeminiClient,
    GeminiConfigError,
    GeminiQuotaError,
    GeminiResponseError,
    GeminiUnavailableError,
    TokenBucket,
    l2_normalize,
)
from tests.fake_gemini import FakeGemini


def _embed(client: GeminiClient, texts: list[str], **kw: object) -> list[list[float]]:
    return client.embed(
        texts, model="gemini-embedding-001", task_type="RETRIEVAL_DOCUMENT", dim=768, **kw
    )  # type: ignore[arg-type]


def test_embed_request_shape_and_normalised_output() -> None:
    fake = FakeGemini()
    vecs = _embed(fake.client(), ["alpha", "beta"], titles=["Doc", None])
    assert len(vecs) == 2 and all(len(v) == 768 for v in vecs)
    assert all(math.isclose(math.sqrt(sum(x * x for x in v)), 1.0, rel_tol=1e-9) for v in vecs)

    req = fake.requests[0]
    assert req.url.path == "/v1beta/models/gemini-embedding-001:batchEmbedContents"
    assert req.headers["x-goog-api-key"] == "test-api-key"
    assert "test-api-key" not in str(req.url)  # key never in the URL
    body = json.loads(req.content)
    first = body["requests"][0]
    assert first["model"] == "models/gemini-embedding-001"
    assert first["taskType"] == "RETRIEVAL_DOCUMENT"
    assert first["outputDimensionality"] == 768
    assert first["title"] == "Doc"
    assert "title" not in body["requests"][1]


def test_query_task_never_sends_title() -> None:
    fake = FakeGemini()
    fake.client().embed(["q"], model="m", task_type="RETRIEVAL_QUERY", dim=768, titles=["T"])
    assert "title" not in json.loads(fake.requests[0].content)["requests"][0]


def test_retries_transient_errors_then_succeeds() -> None:
    fake = FakeGemini()
    failures = iter([httpx.Response(503), httpx.Response(500)])
    fake.fail_with = lambda _r: next(failures, None)
    assert len(_embed(fake.client(max_retries=3), ["x"])) == 1
    assert fake.calls == 3


def test_honours_retry_info_delay() -> None:
    fake = FakeGemini()
    slept: list[float] = []
    first = [True]

    def fail(_r: httpx.Request) -> httpx.Response | None:
        if first[0]:
            first[0] = False
            return httpx.Response(
                429,
                json={"error": {"status": "RESOURCE_EXHAUSTED", "details": [{"retryDelay": "7s"}]}},
            )
        return None

    fake.fail_with = fail
    client = GeminiClient("k", transport=httpx.MockTransport(fake.handler), sleep=slept.append)
    _embed(client, ["x"])
    assert 7.0 in slept


def test_daily_quota_is_not_retried() -> None:
    fake = FakeGemini()
    fake.fail_with = lambda _r: httpx.Response(
        429, json={"error": {"message": "Quota exceeded for EmbedContentRequestsPerDay"}}
    )
    with pytest.raises(GeminiQuotaError):
        _embed(fake.client(max_retries=3), ["x"])
    assert fake.calls == 1


@pytest.mark.parametrize("status", [400, 401, 403, 404])
def test_config_errors_not_retried(status: int) -> None:
    fake = FakeGemini()
    fake.fail_with = lambda _r: httpx.Response(status, json={"error": {"message": "secret detail"}})
    with pytest.raises(GeminiConfigError) as exc:
        _embed(fake.client(max_retries=3), ["x"])
    assert fake.calls == 1
    assert "secret detail" not in str(exc.value)


def test_persistent_failure_raises_after_bounded_retries() -> None:
    fake = FakeGemini()
    fake.fail_with = lambda _r: httpx.Response(503)
    with pytest.raises(GeminiUnavailableError):
        _embed(fake.client(max_retries=2), ["x"])
    assert fake.calls == 3


def test_timeout_maps_to_unavailable() -> None:
    def boom(_r: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("slow")

    client = GeminiClient(
        "k", transport=httpx.MockTransport(boom), max_retries=1, sleep=lambda _s: None
    )
    with pytest.raises(GeminiUnavailableError):
        _embed(client, ["x"])


def test_deadline_stops_retries() -> None:
    fake = FakeGemini()
    fake.fail_with = lambda _r: httpx.Response(503)
    t = [0.0]
    client = GeminiClient(
        "k",
        transport=httpx.MockTransport(fake.handler),
        max_retries=5,
        clock=lambda: t[0],
        sleep=lambda s: t.__setitem__(0, t[0] + s),
    )
    with pytest.raises(GeminiUnavailableError):
        _embed(client, ["x"], deadline=2.5)
    assert fake.calls < 6


@pytest.mark.parametrize(
    "payload",
    [
        {"embeddings": []},
        {"embeddings": [{"values": [0.1] * 10}]},
        {"nope": 1},
        {"embeddings": [{"values": [0.0] * 768}]},
    ],
)
def test_malformed_responses_rejected(payload: dict[str, object]) -> None:
    client = GeminiClient(
        "k", transport=httpx.MockTransport(lambda _r: httpx.Response(200, json=payload))
    )
    with pytest.raises(GeminiResponseError):
        _embed(client, ["x"])


def test_batch_size_guard() -> None:
    with pytest.raises(ValueError):
        _embed(FakeGemini().client(), ["x"] * 101)


def test_token_bucket_waits_and_respects_deadline() -> None:
    t = [0.0]
    slept: list[float] = []

    def sleep(s: float) -> None:
        slept.append(s)
        t[0] += s

    bucket = TokenBucket(60, clock=lambda: t[0], sleep=sleep)  # 1 token per second
    for _ in range(60):
        assert bucket.acquire(None)
    assert bucket.acquire(None) and slept  # had to wait for a refill
    assert not bucket.acquire(deadline=t[0] + 0.1)  # can't refill in time


def test_helpers() -> None:
    assert l2_normalize([3.0, 4.0]) == [0.6, 0.8]
    with pytest.raises(GeminiResponseError):
        l2_normalize([0.0, 0.0])
    assert vector_literal([0.5, -0.25]) == "[0.5,-0.25]"
    assert embedding_input(["A", "B"], "text") == "A > B\n\ntext"
    assert embedding_input([], "text") == "text"
    import uuid

    u1, u2 = uuid.uuid4(), uuid.uuid4()
    assert input_hash(u1, "m", "T", "t", "x") != input_hash(u2, "m", "T", "t", "x")
    assert input_hash(u1, "m", "T", "t", "x") == input_hash(u1, "m", "T", "t", "x")
