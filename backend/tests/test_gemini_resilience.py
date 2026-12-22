"""Gemini model lifecycle resilience: retired models, thinkingConfig rejection, diagnostics."""

from __future__ import annotations

import json
import logging
from collections.abc import Callable

import httpx
import pytest

from app.gemini.client import GeminiClient, GeminiConfigError, pick_fallback_model

OK = {
    "candidates": [{"content": {"parts": [{"text": '{"answer": "ok"}'}]}, "finishReason": "STOP"}],
    "usageMetadata": {"totalTokenCount": 7},
}
MODELS = {
    "models": [
        {"name": "models/gemini-2.5-flash", "supportedGenerationMethods": ["generateContent"]},
        {"name": "models/gemini-3.5-flash", "supportedGenerationMethods": ["generateContent"]},
        {"name": "models/gemini-3.5-flash-lite", "supportedGenerationMethods": ["generateContent"]},
        {
            "name": "models/gemini-4.0-flash-preview",
            "supportedGenerationMethods": ["generateContent"],
        },
        {"name": "models/gemini-3.5-pro", "supportedGenerationMethods": ["generateContent"]},
        {"name": "models/gemini-embedding-001", "supportedGenerationMethods": ["embedContent"]},
    ]
}


def _err(status: int, message: str, code: str = "NOT_FOUND") -> httpx.Response:
    return httpx.Response(
        status, json={"error": {"code": status, "message": message, "status": code}}
    )


def _client(handler: Callable[[httpx.Request], httpx.Response]) -> tuple[GeminiClient, list[str]]:
    seen: list[str] = []

    def wrapped(req: httpx.Request) -> httpx.Response:
        seen.append(f"{req.method} {req.url.path}")
        return handler(req)

    return GeminiClient("k", transport=httpx.MockTransport(wrapped), sleep=lambda _s: None), seen


def _gen(
    c: GeminiClient, model: str = "gemini-2.5-flash", budget: int | None = 0
) -> dict[str, object]:
    return c.generate_json(model=model, system="s", prompt="p", schema={}, thinking_budget=budget)[
        0
    ]


def test_pick_fallback_prefers_newest_stable_non_lite_flash() -> None:
    assert pick_fallback_model(MODELS["models"], "gemini-2.5-flash") == "gemini-3.5-flash"
    only_lite = [m for m in MODELS["models"] if "lite" in m["name"] or "2.5" in m["name"]]
    assert pick_fallback_model(only_lite, "gemini-2.5-flash") == "gemini-3.5-flash-lite"
    assert pick_fallback_model([], "x") is None


def test_retired_model_falls_back_and_is_remembered(caplog: pytest.LogCaptureFixture) -> None:
    def handler(req: httpx.Request) -> httpx.Response:
        if req.method == "GET":
            return httpx.Response(200, json=MODELS)
        if "gemini-2.5-flash:" in req.url.path:
            return _err(404, "models/gemini-2.5-flash is not found for API version v1beta")
        return httpx.Response(200, json=OK)

    c, seen = _client(handler)
    with caplog.at_level(logging.WARNING):
        assert _gen(c) == {"answer": "ok"}
    assert seen == [
        "POST /v1beta/models/gemini-2.5-flash:generateContent",
        "GET /v1beta/models",
        "POST /v1beta/models/gemini-3.5-flash:generateContent",
    ]
    assert "using gemini-3.5-flash instead" in caplog.text
    assert "is not found for API version" in caplog.text  # Gemini's message is logged
    assert "k" not in [r.getMessage() for r in caplog.records]
    seen.clear()
    _gen(c)  # second call goes straight to the replacement
    assert seen == ["POST /v1beta/models/gemini-3.5-flash:generateContent"]


def test_thinking_config_rejection_retries_without_it() -> None:
    bodies: list[dict[str, object]] = []

    def handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content)
        bodies.append(body)
        if "thinkingConfig" in body["generationConfig"]:
            return _err(400, "Thinking budget is not supported for this model.", "INVALID_ARGUMENT")
        return httpx.Response(200, json=OK)

    c, _ = _client(handler)
    assert _gen(c) == {"answer": "ok"}
    assert "thinkingConfig" in bodies[0]["generationConfig"]  # type: ignore[operator]
    assert "thinkingConfig" not in bodies[1]["generationConfig"]  # type: ignore[operator]
    _gen(c)
    assert len(bodies) == 3 and "thinkingConfig" not in bodies[2]["generationConfig"]  # type: ignore[operator]


def test_bad_key_is_not_masked_by_fallback() -> None:
    c, seen = _client(lambda _r: _err(403, "API key not valid.", "PERMISSION_DENIED"))
    with pytest.raises(GeminiConfigError) as info:
        _gen(c)
    assert info.value.status_code == 403 and "API key not valid" in info.value.detail
    assert seen == ["POST /v1beta/models/gemini-2.5-flash:generateContent"]  # no model listing


def test_no_replacement_available_raises_original_error() -> None:
    def handler(req: httpx.Request) -> httpx.Response:
        if req.method == "GET":
            return httpx.Response(200, json={"models": []})
        return _err(404, "model not found")

    c, seen = _client(handler)
    with pytest.raises(GeminiConfigError):
        _gen(c)
    assert seen.count("GET /v1beta/models") == 1


def test_fallback_model_also_missing_stops() -> None:
    def handler(req: httpx.Request) -> httpx.Response:
        if req.method == "GET":
            return httpx.Response(200, json=MODELS)
        return _err(404, "model not found")

    c, seen = _client(handler)
    with pytest.raises(GeminiConfigError):
        _gen(c)
    assert len(seen) == 3  # original, listing, one fallback attempt: bounded


def _overloaded() -> httpx.Response:
    return _err(503, "This model is currently experiencing high demand.", "UNAVAILABLE")


def _fb_client(
    handler: Callable[[httpx.Request], httpx.Response], clock: list[float]
) -> tuple[GeminiClient, list[str]]:
    seen: list[str] = []

    def wrapped(req: httpx.Request) -> httpx.Response:
        seen.append(req.url.path.split("/")[-1].split(":")[0])
        return handler(req)

    c = GeminiClient(
        "k",
        transport=httpx.MockTransport(wrapped),
        sleep=lambda _s: None,
        clock=lambda: clock[0],
        max_retries=1,
        fallback_models=["lite", "older"],
    )
    return c, seen


def test_overloaded_model_falls_back_and_cools_down() -> None:
    clock = [0.0]

    def handler(req: httpx.Request) -> httpx.Response:
        return _overloaded() if "/main:" in req.url.path else httpx.Response(200, json=OK)

    c, seen = _fb_client(handler, clock)
    assert _gen(c, model="main") == {"answer": "ok"}
    assert seen == ["main", "main", "lite"]  # retried once, then the first backup
    seen.clear()
    _gen(c, model="main")  # main is cooling down: straight to the backup
    assert seen == ["lite"]
    seen.clear()
    clock[0] = 61.0  # cooldown over: main is tried first again
    _gen(c, model="main")
    assert seen[0] == "main"


def test_all_models_overloaded_raises_unavailable() -> None:
    from app.gemini.client import GeminiUnavailableError

    c, seen = _fb_client(lambda _r: _overloaded(), [0.0])
    with pytest.raises(GeminiUnavailableError):
        _gen(c, model="main")
    assert seen == ["main", "main", "lite", "lite", "older", "older"]  # bounded


def test_rate_limited_model_falls_back_but_bad_key_does_not() -> None:
    def rate_limited(req: httpx.Request) -> httpx.Response:
        if "/main:" in req.url.path:
            return _err(429, "Quota exceeded for metric per minute", "RESOURCE_EXHAUSTED")
        return httpx.Response(200, json=OK)

    c, seen = _fb_client(rate_limited, [0.0])
    assert _gen(c, model="main") == {"answer": "ok"} and seen[-1] == "lite"

    c2, seen2 = _fb_client(lambda _r: _err(403, "API key not valid.", "PERMISSION_DENIED"), [0.0])
    with pytest.raises(GeminiConfigError):
        _gen(c2, model="main")
    assert seen2 == ["main"]


def test_fallback_models_setting() -> None:
    from pydantic import ValidationError

    from tests.conftest import make_settings

    assert make_settings().fallback_models == ["gemini-flash-lite-latest", "gemini-2.5-flash"]
    assert make_settings(generation_fallback_models=" a-1 , ,b ").fallback_models == ["a-1", "b"]
    assert make_settings(generation_fallback_models="").fallback_models == []
    with pytest.raises(ValidationError):
        make_settings(generation_fallback_models="ok,../evil")


def test_hung_model_cannot_use_up_the_whole_time_budget() -> None:
    """Regression (production log): the main model hung until the 60 s deadline, so the
    backups got no time. Each model now gets a share of the remaining time."""
    clock = [0.0]
    timeouts: list[tuple[str, float]] = []

    def handler(req: httpx.Request) -> httpx.Response:
        name = req.url.path.split("/")[-1].split(":")[0]
        read_timeout = float(req.extensions["timeout"]["read"])
        timeouts.append((name, read_timeout))
        if name == "main":
            clock[0] += read_timeout  # hangs until its timeout
            raise httpx.ReadTimeout("hung", request=req)
        return httpx.Response(200, json=OK)

    c, _seen = _fb_client(handler, clock)
    raw, _ = c.generate_json(
        model="main", system="s", prompt="p", schema={}, deadline=clock[0] + 60.0
    )
    assert raw == {"answer": "ok"}
    assert timeouts[0] == ("main", 20.0)  # 60 s shared by 3 models
    assert timeouts[-1][0] == "lite" and timeouts[-1][1] > 15  # the backup still has time


def test_overloaded_model_is_retried_once_when_backups_exist() -> None:
    def handler(req: httpx.Request) -> httpx.Response:
        return _overloaded() if "/main:" in req.url.path else httpx.Response(200, json=OK)

    seen: list[str] = []

    def wrapped(req: httpx.Request) -> httpx.Response:
        seen.append(req.url.path.split("/")[-1].split(":")[0])
        return handler(req)

    c = GeminiClient(
        "k",
        transport=httpx.MockTransport(wrapped),
        sleep=lambda _s: None,
        max_retries=3,
        fallback_models=["lite"],
    )
    _gen(c, model="main")
    assert seen == ["main", "main", "lite"]  # not 4 attempts on the overloaded model
