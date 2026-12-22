"""A fake Gemini embeddings endpoint (httpx.MockTransport) for tests. No network."""

from __future__ import annotations

import hashlib
import json
import random
from collections.abc import Callable

import httpx

from app.gemini.client import GeminiClient


def fake_vector(text: str, dim: int = 3072) -> list[float]:
    """Deterministic pseudo-random vector (unnormalised, full 3072 dims)."""
    rng = random.Random(hashlib.sha256(text.encode()).digest())  # noqa: S311
    return [rng.uniform(-1, 1) for _ in range(dim)]


class FakeGemini:
    def __init__(self) -> None:
        self.calls = 0
        self.texts: list[str] = []
        self.requests: list[httpx.Request] = []
        # Optional override: return a Response instead of embeddings.
        self.fail_with: Callable[[httpx.Request], httpx.Response | None] | None = None

    def handler(self, request: httpx.Request) -> httpx.Response:
        self.calls += 1
        self.requests.append(request)
        if self.fail_with is not None:
            resp = self.fail_with(request)
            if resp is not None:
                return resp
        body = json.loads(request.content)
        texts = [r["content"]["parts"][0]["text"] for r in body["requests"]]
        self.texts.extend(texts)
        return httpx.Response(200, json={"embeddings": [{"values": fake_vector(t)} for t in texts]})

    def client(self, **kwargs: object) -> GeminiClient:
        return GeminiClient(
            "test-api-key",
            transport=httpx.MockTransport(self.handler),
            sleep=lambda _s: None,
            **kwargs,  # type: ignore[arg-type]
        )
