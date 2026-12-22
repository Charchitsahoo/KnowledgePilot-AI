from __future__ import annotations

import hashlib
import math

from fastapi import APIRouter, Depends, Request, status

from app.api.deps import CurrentUser, SettingsDep, auth_rate_limit, get_pool
from app.core.errors import AppError
from app.core.security import create_access_token, hash_password, needs_rehash, verify_password
from app.db import users
from app.db.pool import transaction
from app.schemas.auth import LoginRequest, RegisterRequest, TokenResponse, UserResponse

router = APIRouter(prefix="/api/v1/auth", tags=["auth"])


@router.post(
    "/register",
    status_code=status.HTTP_201_CREATED,
    response_model=UserResponse,
    dependencies=[Depends(auth_rate_limit)],
)
def register(body: RegisterRequest, request: Request, settings: SettingsDep) -> UserResponse:
    if not settings.registration_enabled:
        raise AppError(403, "registration_disabled", "Registration is disabled")
    pool = get_pool(request)
    password_hash = hash_password(body.password)  # hash outside the DB transaction
    try:
        with transaction(pool, settings.db_statement_timeout_ms) as conn:
            row = users.create_user(conn, body.email, password_hash)
    except users.EmailTakenError:
        raise AppError(409, "email_taken", "An account with this email already exists") from None
    return UserResponse.model_validate(row)


@router.post("/login", response_model=TokenResponse, dependencies=[Depends(auth_rate_limit)])
def login(body: LoginRequest, request: Request, settings: SettingsDep) -> TokenResponse:
    # Per-account throttle: applies to any email (existing or not), so it reveals nothing.
    account_key = "login:" + hashlib.sha256(body.email.encode()).hexdigest()
    failures = request.app.state.login_failures
    wait = failures.retry_after(account_key)
    if wait is not None:
        raise AppError(
            429,
            "too_many_failed_logins",
            "Too many failed sign-in attempts for this account; try again later",
            headers={"Retry-After": str(max(1, math.ceil(wait)))},
        )
    pool = get_pool(request)
    with transaction(pool, settings.db_statement_timeout_ms) as conn:
        row = users.get_user_for_login(conn, body.email)
    stored_hash = row["password_hash"] if row else None
    # Always run a hash verification so timing doesn't reveal whether the email exists.
    ok = verify_password(body.password, stored_hash)
    if not ok or row is None or not row["is_active"]:
        failures.hit(account_key)
        raise AppError(401, "invalid_credentials", "Invalid email or password")

    new_hash = hash_password(body.password) if needs_rehash(row["password_hash"]) else None
    with transaction(pool, settings.db_statement_timeout_ms) as conn:
        users.record_login(conn, row["id"], new_hash)

    token = create_access_token(
        row["id"],
        settings.jwt_secret.get_secret_value(),
        settings.jwt_expire_minutes,
        settings.jwt_algorithm,
    )
    return TokenResponse(access_token=token, expires_in=settings.jwt_expire_minutes * 60)


@router.get("/me", response_model=UserResponse)
def me(user: CurrentUser) -> UserResponse:
    return UserResponse.model_validate(user)
