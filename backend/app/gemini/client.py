"""Minimal Gemini REST client (httpx; no SDK dependency).

* API key is sent in the ``x-goog-api-key`` header, never in the URL, and never logged.
* Process-wide token-bucket throttle, bounded retries with exponential backoff + jitter,
  honouring ``Retry-After`` / ``RetryInfo``; every call respects a caller deadline.
* Daily-quota exhaustion is not retried (it won't recover within a request).
* Error messages are generic; raw Gemini responses never reach API clients.
"""

from __future__ import annotations

import base64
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

    def __init__(self, message: str, status_code: int | None = None, detail: str = "") -> None:
        super().__init__(message)
        self.status_code = status_code
        # Gemini's own error text (for server logs only; never sent to API clients).
        self.detail = detail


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


def _error_detail(resp: httpx.Response) -> str:
    """Gemini's error status + message, for logs. Contains no credentials (key is a header)."""
    try:
        err = resp.json().get("error", {})
        return f"{err.get('status', '')}: {str(err.get('message', ''))[:300]}".strip(": ")
    except (ValueError, AttributeError):
        return resp.text[:300]


# Model names that are not general text models, or not stable enough to fall back to.
_NOT_TEXT = re.compile(
    r"(embed|aqa|imagen|image|veo|tts|audio|live|vision|learnlm|gemma|robotics|"
    r"computer-use|exp|preview|thinking)"
)


def pick_fallback_model(models: list[dict[str, Any]], unavailable: str) -> str | None:
    """Best replacement for a retired model: newest stable Flash (non-Lite first) that
    supports generateContent. Returns the bare model id, or None."""
    candidates: list[tuple[tuple[float, int, int], str]] = []
    for m in models:
        name = str(m.get("name", "")).removeprefix("models/")
        if not name or name == unavailable or _NOT_TEXT.search(name):
            continue
        if "generateContent" not in (m.get("supportedGenerationMethods") or []):
            continue
        version = re.search(r"gemini-(\d+(?:\.\d+)?)", name)
        if not version or "flash" not in name:
            continue
        lite = 1 if "lite" in name else 0
        latest = 1 if name.endswith("-latest") else 0
        # Highest version first, then non-lite, then the stable (non -latest) alias.
        candidates.append(((float(version.group(1)), -lite, -latest), name))
    return max(candidates)[1] if candidates else None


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
        fallback_models: list[str] | None = None,
        overload_cooldown_s: float = 60.0,
    ) -> None:
        # Tried in order when the requested model stays overloaded (503/500/504, timeouts)
        # or rate-limited (429 from Google; quotas are per model) after its retries.
        self._fallback_models = list(fallback_models or [])
        self._overload_cooldown_s = overload_cooldown_s
        self._overloaded_until: dict[str, float] = {}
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
        # Learned at runtime: replacement for a retired model, models rejecting thinkingConfig.
        self._model_alias: dict[str, str] = {}
        self._no_thinking_config: set[str] = set()
        self._lock = threading.Lock()

    def close(self) -> None:
        self._http.close()

    def _post(
        self,
        path: str,
        body: dict[str, Any],
        deadline: float | None,
        max_retries: int | None = None,
    ) -> dict[str, Any]:
        last: GeminiError = GeminiUnavailableError("Gemini request failed")
        retries = self._max_retries if max_retries is None else max_retries
        for attempt in range(retries + 1):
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
                detail = _error_detail(resp)
                logger.warning(
                    "gemini error status=%s attempt=%s path=%s detail=%s",
                    resp.status_code,
                    attempt + 1,
                    path.split(":")[0],
                    detail,
                )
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
                        "Gemini rejected the request (check API key and model)",
                        resp.status_code,
                        detail,
                    )
            if attempt == retries:
                break
            backoff = delay if delay is not None else min(2**attempt, 16) + random.uniform(0, 0.5)  # noqa: S311
            if deadline is not None and self._clock() + backoff > deadline:
                break
            self._sleep(backoff)
        raise last

    def list_models(self) -> list[dict[str, Any]]:
        """Models available to this API key (one request, not retried)."""
        try:
            resp = self._http.get("/v1beta/models", params={"pageSize": 1000}, timeout=15.0)
        except httpx.HTTPError as exc:
            raise GeminiUnavailableError("Could not list Gemini models") from exc
        if resp.status_code != 200:
            raise GeminiConfigError(
                "Could not list Gemini models", resp.status_code, _error_detail(resp)
            )
        models = resp.json().get("models", [])
        return models if isinstance(models, list) else []

    def _resolve_retired_model(self, model: str, unavailable: str) -> str | None:
        try:
            replacement = pick_fallback_model(self.list_models(), unavailable)
        except GeminiError as exc:
            logger.warning("model fallback lookup failed: %s %s", type(exc).__name__, exc.detail)
            return None
        if replacement:
            logger.warning(
                "gemini model %s is unavailable; using %s instead (set GENERATION_MODEL to make "
                "this permanent)",
                unavailable,
                replacement,
            )
            with self._lock:
                self._model_alias[model] = replacement
        return replacement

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
        attachments: list[tuple[str, bytes]] | None = None,
    ) -> tuple[dict[str, Any], int]:
        """Structured (JSON-schema) generation. Returns (parsed object, total tokens).

        If the model is overloaded (Google 503 "high demand", other 5xx, timeouts) or
        rate-limited after its retries, the configured fallback models are tried in order.
        An overloaded model is skipped for ``overload_cooldown_s`` so later requests don't
        wait on it again. Bad requests and bad keys are never retried on other models."""
        candidates = list(dict.fromkeys([model, *self._fallback_models]))
        now = self._clock()
        ready = [m for m in candidates if self._overloaded_until.get(m, 0.0) <= now]
        # If every model is cooling down, still try them all (in order) rather than fail.
        order = ready + [m for m in candidates if m not in ready]
        last: GeminiError | None = None
        for i, current in enumerate(order):
            left = len(order) - i
            # With backups still to try, this model gets only its share of the remaining
            # time and one retry, so a hung or overloaded model can't starve the backups.
            model_deadline = deadline
            if deadline is not None and left > 1:
                model_deadline = self._clock() + max(deadline - self._clock(), 0.0) / left
            retries = min(self._max_retries, 1) if left > 1 else None
            try:
                result = self._generate_with_model(
                    current,
                    system,
                    prompt,
                    schema,
                    temperature,
                    max_output_tokens,
                    thinking_budget,
                    model_deadline,
                    attachments,
                    retries,
                )
            except (GeminiUnavailableError, GeminiQuotaError) as exc:
                if isinstance(exc, GeminiQuotaError) and exc.status_code is None:
                    raise  # our own process-wide throttle: another model won't help
                with self._lock:
                    self._overloaded_until[current] = self._clock() + self._overload_cooldown_s
                last = exc
                if i + 1 < len(order):
                    logger.warning(
                        "gemini model %s unavailable (%s %s); trying %s",
                        current,
                        exc.status_code,
                        exc,
                        order[i + 1],
                    )
                continue
            if current != model:
                logger.info("answered with fallback model %s", current)
            return result
        assert last is not None
        raise last

    def _generate_with_model(
        self,
        model: str,
        system: str,
        prompt: str,
        schema: dict[str, Any],
        temperature: float,
        max_output_tokens: int,
        thinking_budget: int | None,
        deadline: float | None,
        attachments: list[tuple[str, bytes]] | None,
        max_retries: int | None = None,
    ) -> tuple[dict[str, Any], int]:
        """One model, with self-healing for model lifecycle changes: if the model no longer
        exists (404) the newest available Flash model is used instead; if a model rejects
        ``thinkingConfig`` (400 mentioning thinking) it is retried without it. Both are
        remembered."""
        requested = model
        model = self._model_alias.get(model, model)
        fell_back = False
        # Bounded: original, without thinkingConfig, fallback model, fallback without thinking.
        for _ in range(4):
            try:
                return self._generate_once(
                    model,
                    system,
                    prompt,
                    schema,
                    temperature,
                    max_output_tokens,
                    None if model in self._no_thinking_config else thinking_budget,
                    deadline,
                    attachments,
                    max_retries,
                )
            except GeminiConfigError as exc:
                text = exc.detail.lower()
                if (
                    exc.status_code == 400
                    and "thinking" in text
                    and model not in self._no_thinking_config
                ):
                    logger.warning("model %s rejects thinkingConfig; retrying without it", model)
                    with self._lock:
                        self._no_thinking_config.add(model)
                    continue
                if exc.status_code == 404 or (
                    exc.status_code == 400
                    and "model" in text
                    and ("not found" in text or "not supported" in text)
                ):
                    if fell_back:
                        raise
                    fell_back = True
                    replacement = self._resolve_retired_model(requested, unavailable=model)
                    if replacement and replacement != model:
                        model = replacement
                        continue
                raise
        raise GeminiUnavailableError("Gemini request could not be completed")

    def _generate_once(
        self,
        model: str,
        system: str,
        prompt: str,
        schema: dict[str, Any],
        temperature: float,
        max_output_tokens: int,
        thinking_budget: int | None,
        deadline: float | None,
        attachments: list[tuple[str, bytes]] | None = None,
        max_retries: int | None = None,
    ) -> tuple[dict[str, Any], int]:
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
            "contents": [
                {
                    "role": "user",
                    "parts": [
                        *(
                            {
                                "inlineData": {
                                    "mimeType": mime,
                                    "data": base64.b64encode(raw).decode(),
                                }
                            }
                            for mime, raw in attachments or []
                        ),
                        {"text": prompt},
                    ],
                }
            ],
            "generationConfig": config,
        }
        data = self._post(f"/v1beta/models/{model}:generateContent", body, deadline, max_retries)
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
            reason = cand.get("finishReason")
            logger.warning(
                "gemini returned non-JSON text: model=%s finishReason=%s chars=%s",
                model,
                reason,
                len(text),
            )
            raise GeminiResponseError(
                "The model returned an incomplete answer", None, f"finishReason={reason}"
            ) from exc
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
