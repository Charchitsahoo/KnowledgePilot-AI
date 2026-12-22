from __future__ import annotations

import uuid
from datetime import UTC, datetime, timedelta

import jwt
import pytest
from pydantic import SecretStr, ValidationError
from starlette.requests import Request

from app.core.rate_limit import RateLimiter, client_ip
from app.core.security import (
    TokenError,
    create_access_token,
    decode_access_token,
    hash_password,
    verify_password,
)
from tests.conftest import JWT_SECRET, make_settings

# ---------- config ----------


def test_short_jwt_secret_rejected() -> None:
    with pytest.raises(ValidationError):
        make_settings(jwt_secret=SecretStr("too-short"))


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("https://a.app, https://b.app", ["https://a.app", "https://b.app"]),
        ('["https://a.app"]', ["https://a.app"]),
        ("", []),
    ],
)
def test_cors_origins_parsing(raw: str, expected: list[str]) -> None:
    assert make_settings(cors_origins=raw).cors_origins == expected


def test_secrets_not_in_repr() -> None:
    s = make_settings()
    assert JWT_SECRET not in repr(s)


# ---------- passwords ----------


def test_password_hash_roundtrip() -> None:
    h = hash_password("correct horse battery")
    assert h.startswith("$argon2id$")
    assert verify_password("correct horse battery", h)
    assert not verify_password("wrong password!!", h)


def test_verify_password_handles_missing_or_garbage_hash() -> None:
    assert not verify_password("anything", None)
    assert not verify_password("anything", "not-a-hash")


# ---------- JWT ----------


def test_token_roundtrip() -> None:
    uid = uuid.uuid4()
    assert decode_access_token(create_access_token(uid, JWT_SECRET, 5), JWT_SECRET) == uid


def test_token_wrong_secret_rejected() -> None:
    token = create_access_token(uuid.uuid4(), JWT_SECRET, 5)
    with pytest.raises(TokenError):
        decode_access_token(token, "another-secret-" + "y" * 40)


def test_token_expired_rejected() -> None:
    token = create_access_token(uuid.uuid4(), JWT_SECRET, -1)
    with pytest.raises(TokenError):
        decode_access_token(token, JWT_SECRET)


def test_token_alg_none_rejected() -> None:
    now = datetime.now(UTC)
    payload = {
        "sub": str(uuid.uuid4()),
        "iss": "knowledgepilot",
        "iat": now,
        "exp": now + timedelta(minutes=5),
        "type": "access",
    }
    token = jwt.encode(payload, key=None, algorithm="none")
    with pytest.raises(TokenError):
        decode_access_token(token, JWT_SECRET)


def test_token_wrong_type_rejected() -> None:
    now = datetime.now(UTC)
    payload = {
        "sub": str(uuid.uuid4()),
        "iss": "knowledgepilot",
        "iat": now,
        "exp": now + timedelta(minutes=5),
        "type": "refresh",
    }
    with pytest.raises(TokenError):
        decode_access_token(jwt.encode(payload, JWT_SECRET, algorithm="HS256"), JWT_SECRET)


# ---------- rate limiter ----------


class FakeClock:
    def __init__(self) -> None:
        self.t = 1000.0

    def __call__(self) -> float:
        return self.t


def test_rate_limiter_blocks_then_recovers() -> None:
    clock = FakeClock()
    rl = RateLimiter(limit=2, window_s=60, clock=clock)
    assert rl.hit("k") is None
    assert rl.hit("k") is None
    retry = rl.hit("k")
    assert retry is not None and 0 < retry <= 60
    assert rl.hit("other") is None  # keys are independent
    clock.t += 61
    assert rl.hit("k") is None


def test_rate_limiter_bounds_memory() -> None:
    rl = RateLimiter(limit=1, window_s=60, max_keys=3, clock=FakeClock())
    for i in range(10):
        rl.hit(f"k{i}")
    assert len(rl._hits) == 3


def _request(headers: dict[str, str], host: str = "10.0.0.1") -> Request:
    scope = {
        "type": "http",
        "headers": [(k.lower().encode(), v.encode()) for k, v in headers.items()],
        "client": (host, 1234),
    }
    return Request(scope)


def test_client_ip_ignores_xff_unless_trusted() -> None:
    req = _request({"X-Forwarded-For": "1.1.1.1, 2.2.2.2"})
    assert client_ip(req, trust_proxy=False) == "10.0.0.1"
    assert client_ip(req, trust_proxy=True) == "2.2.2.2"  # rightmost hop, not spoofable
