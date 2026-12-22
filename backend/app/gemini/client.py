"""Minimal Gemini REST client (httpx; no SDK dependency).

* API key is sent in the ``x-goog-api-key`` header, never in the URL, and never logged.
* Process-wide token-bucket throttle, bounded retries with exponential backoff + jitter,
  honouring ``Retry-After`` / ``RetryInfo``; every call respects a caller deadline.
* Daily-quota exhaustion is not retried (it won't recover within a request).
* Error messages are generic; raw Gemini responses never reach API clients.
"""

from __future__ import annotations

import json
import logging
import math
import random
import re
import threading
import time
from collections.abc import Callable
from typing import Any, Literal

import httpx

logger = logging.getLogger(__name__)
logging.getLogger("httpx").setLevel(logging.WARNING)

TaskType = Literal["RETRIEVAL_DOCUMENT", "RETRIEVAL_QUERY"]
_RETRYABLE = {408, 429, 500, 502, 503, 504}


class GeminiError(Exception):
    """Base class. ``retryable`` hints whether a later attempt may succeed."""

    retryable = True

    def __init__(self, message: str, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


class GeminiQuotaError(GeminiError):
    """Quota/rate limit exhausted (HTTP 429 that persisted, or a daily quota)."""


class GeminiUnavailableError(GeminiError):
    """Network failure, timeout, 5xx, or the caller's deadline ran out."""


class GeminiConfigError(GeminiError):
    """Bad key, unknown model or rejected request (400/401/403/404): retrying won't help."""

    retryable = False


class GeminiResponseError(GeminiError):
    """Malformed response (e.g. wrong number of embeddings or dimensions)."""

    retryable = False


class TokenBucket:
    def __init__(
        self,
        per_minute: int,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.capacity = float(per_minute)
        self.rate = per_minute / 60.0
        self.tokens = float(per_minute)
        self._clock = clock
        self._sleep = sleep
        self._last = clock()
        self._lock = threading.Lock()

    def acquire(self, deadline: float | None) -> bool:
        """Take one token, waiting if needed. False if it can't be had before ``deadline``."""
        while True:
            with self._lock:
                now = self._clock()
                self.tokens = min(self.capacity, self.tokens + (now - self._last) * self.rate)
                self._last = now
                if self.tokens >= 1:
                    self.tokens -= 1
                    return True
                wait = (1 - self.tokens) / self.rate
            if deadline is not None and now + wait > deadline:
                return False
            self._sleep(wait)


def l2_normalize(vec: list[float]) -> list[float]:
    norm = math.sqrt(sum(x * x for x in vec))
    if norm == 0 or not math.isfinite(norm):
        raise GeminiResponseError("Invalid embedding vector")
    return [x / norm for x in vec]


def _retry_delay(resp: httpx.Response) -> float | None:
    header = resp.headers.get("retry-after")
    if header:
        try:
            return float(header)
        except ValueError:
            pass
    try:
        details = resp.json().get("error", {}).get("details", [])
    except ValueError:
        return None
    for d in details if isinstance(details, list) else []:
        delay = d.get("retryDelay") if isinstance(d, dict) else None
        if isinstance(delay, str) and (m := re.fullmatch(r"(\d+(?:\.\d+)?)s", delay)):
            return float(m.group(1))
    return None


def _is_daily_quota(resp: httpx.Response) -> bool:
    try:
        text = resp.text.lower()
    except Exception:  # noqa: BLE001
        return False
    return "perday" in text or "per day" in text or "requests per day" in text


class GeminiClient:
    def __init__(
        self,
        api_key: str,
        *,
        base_url: str = "https://generativelanguage.googleapis.com",
        timeout_s: float = 30.0,
        max_retries: int = 3,
        requests_per_minute: int = 30,
        transport: httpx.BaseTransport | None = None,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self._http = httpx.Client(
            base_url=base_url,
            timeout=httpx.Timeout(timeout_s, connect=10.0),
            headers={"x-goog-api-key": api_key, "content-type": "application/json"},
            transport=transport,
        )
        self._max_retries = max_retries
        self._bucket = TokenBucket(requests_per_minute, clock, sleep)
        self._clock = clock
        self._sleep = sleep

    def close(self) -> None:
        self._http.close()

    def _post(self, path: str, body: dict[str, Any], deadline: float | None) -> dict[str, Any]:
        last: GeminiError = GeminiUnavailableError("Gemini request failed")
        for attempt in range(self._max_retries + 1):
            if not self._bucket.acquire(deadline):
                raise GeminiQuotaError("Local Gemini request budget exhausted for now")
            remaining = None if deadline is None else deadline - self._clock()
            if remaining is not None and remaining <= 0:
                raise GeminiUnavailableError("Time budget exhausted")
            delay: float | None = None
            try:
                resp = self._http.post(
                    path,
                    json=body,
                    timeout=None if remaining is None else min(remaining, 120.0),
                )
            except httpx.TimeoutException:
                last = GeminiUnavailableError("Gemini request timed out")
            except httpx.TransportError:
                last = GeminiUnavailableError("Could not reach Gemini")
            else:
                if resp.status_code == 200:
                    try:
                        data: dict[str, Any] = resp.json()
                    except ValueError as exc:
                        raise GeminiResponseError("Malformed Gemini response") from exc
                    return data
                logger.warning("gemini error status=%s attempt=%s", resp.status_code, attempt + 1)
                if resp.status_code == 429:
                    if _is_daily_quota(resp):
                        raise GeminiQuotaError("Gemini daily quota exhausted", 429)
                    last = GeminiQuotaError("Gemini rate limit reached", 429)
                    delay = _retry_delay(resp)
                elif resp.status_code in _RETRYABLE:
                    last = GeminiUnavailableError(
                        "Gemini temporarily unavailable", resp.status_code
                    )
                    delay = _retry_delay(resp)
                else:
                    raise GeminiConfigError(
                        "Gemini rejected the request (check API key and model)", resp.status_code
                    )
            if attempt == self._max_retries:
                break
            backoff = delay if delay is not None else min(2**attempt, 16) + random.uniform(0, 0.5)  # noqa: S311
            if deadline is not None and self._clock() + backoff > deadline:
                break
            self._sleep(backoff)
        raise last

    def generate_json(
        self,
        *,
        model: str,
        system: str,
        prompt: str,
        schema: dict[str, Any],
        temperature: float = 0.2,
        max_output_tokens: int = 2048,
        thinking_budget: int | None = 0,
        deadline: float | None = None,
    ) -> tuple[dict[str, Any], int]:
        """Structured (JSON-schema) generation. Returns (parsed object, total tokens)."""
        config: dict[str, Any] = {
            "temperature": temperature,
            "maxOutputTokens": max_output_tokens,
            "responseMimeType": "application/json",
            "responseSchema": schema,
        }
        if thinking_budget is not None and thinking_budget >= 0:
            config["thinkingConfig"] = {"thinkingBudget": thinking_budget}
        body = {
            "systemInstruction": {"parts": [{"text": system}]},
            "contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "generationConfig": config,
        }
        data = self._post(f"/v1beta/models/{model}:generateContent", body, deadline)
        if data.get("promptFeedback", {}).get("blockReason"):
            raise GeminiResponseError("The request was blocked by the model's safety filters")
        candidates = data.get("candidates")
        if not isinstance(candidates, list) or not candidates:
            raise GeminiResponseError("No answer was generated")
        cand = candidates[0]
        if cand.get("finishReason") in ("SAFETY", "RECITATION", "PROHIBITED_CONTENT", "BLOCKLIST"):
            raise GeminiResponseError("The answer was blocked by the model's safety filters")
        parts = cand.get("content", {}).get("parts") or []
        text = "".join(
            p.get("text", "") for p in parts if isinstance(p, dict) and not p.get("thought")
        )
        try:
            parsed = json.loads(text)
        except ValueError as exc:
            raise GeminiResponseError("The model returned an incomplete answer") from exc
        if not isinstance(parsed, dict):
            raise GeminiResponseError("The model returned an unexpected answer format")
        usage = data.get("usageMetadata", {})
        tokens = int(usage.get("totalTokenCount", 0)) if isinstance(usage, dict) else 0
        return parsed, tokens

    def embed(
        self,
        texts: list[str],
        *,
        model: str,
        task_type: TaskType,
        dim: int,
        titles: list[str | None] | None = None,
        deadline: float | None = None,
    ) -> list[list[float]]:
        """Embed up to 100 texts in one batchEmbedContents call. Returns unit vectors."""
        if not texts:
            return []
        if len(texts) > 100:
            raise ValueError("at most 100 texts per batch")
        requests: list[dict[str, Any]] = []
        for i, text in enumerate(texts):
            req: dict[str, Any] = {
                "model": f"models/{model}",
                "content": {"parts": [{"text": text}]},
                "taskType": task_type,
                "outputDimensionality": dim,
            }
            title = titles[i] if titles else None
            if title and task_type == "RETRIEVAL_DOCUMENT":
                req["title"] = title
            requests.append(req)
        data = self._post(
            f"/v1beta/models/{model}:batchEmbedContents", {"requests": requests}, deadline
        )
        embeddings = data.get("embeddings")
        if not isinstance(embeddings, list) or len(embeddings) != len(texts):
            raise GeminiResponseError("Unexpected number of embeddings")
        out: list[list[float]] = []
        for e in embeddings:
            values = e.get("values") if isinstance(e, dict) else None
            if not isinstance(values, list) or len(values) < dim:
                raise GeminiResponseError("Unexpected embedding dimensions")
            # Matryoshka truncation if the full vector came back; always re-normalise.
            out.append(l2_normalize([float(v) for v in values[:dim]]))
        return out
