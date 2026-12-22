"""Shared FastAPI dependencies: settings, DB pool, rate limits and the current user."""

from __future__ import annotations

import math
from typing import Annotated

from fastapi import Depends, Request
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from psycopg.rows import DictRow

from app.core.config import Settings
from app.core.errors import AppError
from app.core.rate_limit import RateLimiter, client_ip
from app.core.security import TokenError, decode_access_token
from app.db import users
from app.db.pool import Pool, transaction

_bearer = HTTPBearer(auto_error=False)


def get_settings(request: Request) -> Settings:
    settings: Settings = request.app.state.settings
    return settings


def get_pool(request: Request) -> Pool:
    pool: Pool | None = getattr(request.app.state, "pool", None)
    if pool is None:
        raise AppError(503, "database_unavailable", "Service temporarily unavailable")
    return pool


SettingsDep = Annotated[Settings, Depends(get_settings)]


def enforce_rate_limit(limiter: RateLimiter, key: str) -> None:
    retry_after = limiter.hit(key)
    if retry_after is not None:
        raise AppError(
            429,
            "rate_limited",
            "Too many requests",
            headers={"Retry-After": str(max(1, math.ceil(retry_after)))},
        )


def auth_rate_limit(request: Request, settings: SettingsDep) -> None:
    """Per-IP limit for unauthenticated auth endpoints (brute-force protection)."""
    enforce_rate_limit(request.app.state.auth_limiter, client_ip(request, settings.trust_proxy))


def _unauthorized() -> AppError:
    return AppError(
        401,
        "unauthorized",
        "Invalid or missing credentials",
        headers={"WWW-Authenticate": "Bearer"},
    )


def get_current_user(
    request: Request,
    settings: SettingsDep,
    creds: Annotated[HTTPAuthorizationCredentials | None, Depends(_bearer)],
) -> DictRow:
    if creds is None or creds.scheme.lower() != "bearer":
        raise _unauthorized()
    try:
        user_id = decode_access_token(
            creds.credentials, settings.jwt_secret.get_secret_value(), settings.jwt_algorithm
        )
    except TokenError:
        raise _unauthorized() from None
    with transaction(get_pool(request), settings.db_statement_timeout_ms) as conn:
        user = users.get_active_user(conn, user_id)
    if user is None:
        raise _unauthorized()
    enforce_rate_limit(request.app.state.api_limiter, f"user:{user['id']}")
    return user


CurrentUser = Annotated[DictRow, Depends(get_current_user)]
