"""Password hashing (argon2id) and JWT access tokens."""

from __future__ import annotations

import uuid
from datetime import UTC, datetime, timedelta

import jwt
from argon2 import PasswordHasher
from argon2.exceptions import InvalidHashError, VerificationError, VerifyMismatchError

_ISSUER = "knowledgepilot"
_hasher = PasswordHasher()  # argon2id with library defaults (RFC 9106 low-memory profile)

# Verified against when the user does not exist, so login timing doesn't reveal accounts.
_DUMMY_HASH = _hasher.hash("knowledgepilot-dummy-password")


class TokenError(Exception):
    pass


def hash_password(password: str) -> str:
    return _hasher.hash(password)


def verify_password(password: str, password_hash: str | None) -> bool:
    try:
        return _hasher.verify(password_hash or _DUMMY_HASH, password) and password_hash is not None
    except (VerifyMismatchError, VerificationError, InvalidHashError):
        return False


def needs_rehash(password_hash: str) -> bool:
    return _hasher.check_needs_rehash(password_hash)


def create_access_token(
    user_id: uuid.UUID, secret: str, expire_minutes: int, algorithm: str = "HS256"
) -> str:
    now = datetime.now(UTC)
    payload = {
        "sub": str(user_id),
        "iss": _ISSUER,
        "iat": now,
        "exp": now + timedelta(minutes=expire_minutes),
        "type": "access",
    }
    return jwt.encode(payload, secret, algorithm=algorithm)


def decode_access_token(token: str, secret: str, algorithm: str = "HS256") -> uuid.UUID:
    try:
        payload = jwt.decode(
            token,
            secret,
            algorithms=[algorithm],  # pinned: rejects "none" and algorithm confusion
            issuer=_ISSUER,
            options={"require": ["sub", "exp", "iat", "iss"]},
        )
    except jwt.PyJWTError as exc:
        raise TokenError("invalid token") from exc
    if payload.get("type") != "access":
        raise TokenError("invalid token type")
    try:
        return uuid.UUID(str(payload["sub"]))
    except ValueError as exc:
        raise TokenError("invalid subject") from exc
