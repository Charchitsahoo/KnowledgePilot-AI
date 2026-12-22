"""API behaviour that doesn't need a database."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from app.core.config import Settings
from app.main import create_app
from tests.conftest import make_settings


def test_liveness(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("RENDER_GIT_COMMIT", raising=False)
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok", "version": "dev"}
    assert r.headers["X-Content-Type-Options"] == "nosniff"
    assert len(r.headers["X-Request-ID"]) == 32


def test_request_id_propagated_when_safe(client: TestClient) -> None:
    r = client.get("/health", headers={"X-Request-ID": "abcDEF12-3456"})
    assert r.headers["X-Request-ID"] == "abcDEF12-3456"
    r = client.get("/health", headers={"X-Request-ID": "bad id<script>"})
    assert r.headers["X-Request-ID"] != "bad id<script>"


def test_readiness_without_db_is_503(client: TestClient) -> None:
    assert client.get("/health/ready").status_code == 503


def test_unknown_route_uses_error_envelope(client: TestClient) -> None:
    r = client.get("/nope")
    assert r.status_code == 404
    assert r.json()["error"]["code"] == "not_found"


def test_validation_error_does_not_echo_password(client: TestClient) -> None:
    r = client.post(
        "/api/v1/auth/register", json={"email": "not-an-email", "password": "s3cret-value!"}
    )
    assert r.status_code == 422
    assert r.json()["error"]["code"] == "validation_error"
    assert "s3cret-value!" not in r.text


def test_unexpected_extra_fields_rejected(client: TestClient) -> None:
    r = client.post(
        "/api/v1/auth/login",
        json={"email": "a@example.com", "password": "x", "is_admin": True},
    )
    assert r.status_code == 422


def test_me_requires_token(client: TestClient) -> None:
    r = client.get("/api/v1/auth/me")
    assert r.status_code == 401
    assert r.headers["WWW-Authenticate"] == "Bearer"


def test_me_rejects_garbage_token(client: TestClient) -> None:
    r = client.get("/api/v1/auth/me", headers={"Authorization": "Bearer garbage"})
    assert r.status_code == 401


def test_endpoints_needing_db_return_503_without_pool(client: TestClient) -> None:
    r = client.post(
        "/api/v1/auth/login", json={"email": "a@example.com", "password": "whatever-123"}
    )
    assert r.status_code == 503
    assert r.json()["error"]["code"] == "database_unavailable"


def test_unhandled_exception_is_generic_500(settings: Settings) -> None:
    app = create_app(settings, with_db=False)

    @app.get("/boom")
    def boom() -> None:
        raise RuntimeError("secret internal detail")

    r = TestClient(app, raise_server_exceptions=False).get("/boom")
    assert r.status_code == 500
    body = r.json()["error"]
    assert body["code"] == "internal_error"
    assert "secret internal detail" not in r.text


def test_auth_rate_limit_returns_429() -> None:
    app = create_app(make_settings(rate_limit_auth_per_minute=2), with_db=False)
    c = TestClient(app, raise_server_exceptions=False)
    payload = {"email": "a@example.com", "password": "whatever-123"}
    codes = [c.post("/api/v1/auth/login", json=payload).status_code for _ in range(3)]
    assert codes[:2] == [503, 503]  # allowed through to the (absent) DB
    assert codes[2] == 429


def test_docs_disabled_in_production() -> None:
    app = create_app(make_settings(env="production"), with_db=False)
    c = TestClient(app)
    assert c.get("/docs").status_code == 404
    assert c.get("/openapi.json").status_code == 404


def test_cors_only_allows_configured_origin() -> None:
    app = create_app(make_settings(cors_origins="https://app.example.com"), with_db=False)
    c = TestClient(app)
    ok = c.options(
        "/health",
        headers={"Origin": "https://app.example.com", "Access-Control-Request-Method": "GET"},
    )
    assert ok.headers.get("access-control-allow-origin") == "https://app.example.com"
    bad = c.options(
        "/health",
        headers={"Origin": "https://evil.example.com", "Access-Control-Request-Method": "GET"},
    )
    assert "access-control-allow-origin" not in bad.headers
