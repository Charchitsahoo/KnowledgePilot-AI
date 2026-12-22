"""Deployment configuration and the post-deploy smoke test (no network, no database)."""

from __future__ import annotations

import importlib.util
import json
import re
import sys
from pathlib import Path
from types import ModuleType

import pytest
import yaml
from fastapi.testclient import TestClient

from app.core.config import Settings
from app.main import create_app
from tests.conftest import make_settings

ROOT = Path(__file__).resolve().parents[2]


def _load_smoke() -> ModuleType:
    spec = importlib.util.spec_from_file_location("smoke_test", ROOT / "scripts" / "smoke_test.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules["smoke_test"] = mod
    spec.loader.exec_module(mod)
    return mod


smoke = _load_smoke()

# ---------- render.yaml ----------


@pytest.fixture(scope="module")
def blueprint() -> dict[str, object]:
    return yaml.safe_load((ROOT / "render.yaml").read_text(encoding="utf-8"))  # type: ignore[no-any-return]


def _service(bp: dict[str, object]) -> dict[str, object]:
    (svc,) = bp["services"]  # type: ignore[misc]
    return svc  # type: ignore[no-any-return]


def test_render_deploys_main_only_after_ci(blueprint: dict[str, object]) -> None:
    svc = _service(blueprint)
    assert svc["plan"] == "free" and svc["rootDir"] == "backend"
    assert svc["branch"] == "main" and svc["autoDeployTrigger"] == "checksPass"
    assert svc["healthCheckPath"] == "/health"
    assert "backend/**" in svc["buildFilter"]["paths"]  # type: ignore[index]
    start = str(svc["startCommand"])
    assert start.index("app.db.migrate upgrade") < start.index("uvicorn")
    assert "--workers 1" in start  # in-memory rate limits assume one process


def test_render_secrets_are_never_committed(blueprint: dict[str, object]) -> None:
    env = {e["key"]: e for e in _service(blueprint)["envVars"]}  # type: ignore[union-attr]
    for key in (
        "DATABASE_URL",
        "MIGRATION_DATABASE_URL",
        "GEMINI_API_KEY",
        "CORS_ORIGINS",
        "CORS_ORIGIN_REGEX",
        "STORAGE_BACKEND",
        "SUPABASE_URL",
        "SUPABASE_SERVICE_KEY",
    ):
        assert env[key] == {"key": key, "sync": False}, key
    assert env["JWT_SECRET"] == {"key": "JWT_SECRET", "generateValue": True}
    assert env["ENV"]["value"] == "production" and env["TRUST_PROXY"]["value"] == "true"
    # Every plain value must be accepted by Settings (catches typos and out-of-range limits).
    plain = {
        k.lower(): e["value"] for k, e in env.items() if "value" in e and k != "PYTHON_VERSION"
    }
    make_settings(**plain)


def test_no_secret_looking_values_in_repo_config() -> None:
    # Credentials for anything but the throwaway CI database on localhost would be a leak.
    pattern = re.compile(
        r"(postgres(ql)?://\w+:[^@\s]+@(?!localhost[:/])"
        r"|AIza[0-9A-Za-z_-]{20,}|sk-[A-Za-z0-9]{20,})"
    )
    for path in [
        ROOT / "render.yaml",
        ROOT / "frontend" / "vercel.json",
        *(ROOT / ".github" / "workflows").glob("*.yml"),
    ]:
        text = path.read_text(encoding="utf-8")
        assert not pattern.search(text), path


# ---------- vercel.json ----------


def test_vercel_config() -> None:
    cfg = json.loads((ROOT / "frontend" / "vercel.json").read_text(encoding="utf-8"))
    assert cfg["framework"] == "vite" and cfg["outputDirectory"] == "dist"
    assert cfg["rewrites"] == [{"source": "/((?!assets/).*)", "destination": "/index.html"}]
    headers = {h["key"]: h["value"] for h in cfg["headers"][0]["headers"]}
    csp = headers["Content-Security-Policy"]
    for directive in (
        "default-src 'self'",
        "script-src 'self'",
        "frame-ancestors 'none'",
        "object-src 'none'",
        "connect-src 'self' https://*.onrender.com",
    ):
        assert directive in csp
    assert "unsafe-eval" not in csp and "script-src 'self' 'unsafe-inline'" not in csp
    assert headers["Strict-Transport-Security"].startswith("max-age=31536000")


# ---------- CORS settings ----------


@pytest.mark.parametrize(
    "regex",
    [".*", "https://x.vercel.app", "^https://.*\\.vercel\\.app$", "^http://x$", "^https://a.+$"],
)
def test_unsafe_cors_regex_is_rejected(regex: str) -> None:
    with pytest.raises(ValueError):
        make_settings(cors_origin_regex=regex)


def test_cors_wildcard_rejected_and_trailing_slash_trimmed() -> None:
    with pytest.raises(ValueError):
        make_settings(cors_origins=["*"])
    s: Settings = make_settings(cors_origins=["https://app.example.com/"])
    assert s.cors_origins == ["https://app.example.com"]


def test_cors_regex_allows_preview_deployments_only() -> None:
    app = create_app(
        make_settings(
            cors_origins=["https://kp.vercel.app"],
            cors_origin_regex=r"^https://kp-[a-z0-9-]+-team\.vercel\.app$",
        ),
        with_db=False,
    )
    c = TestClient(app)
    pre = {"Access-Control-Request-Method": "POST"}
    for origin, allowed in [
        ("https://kp.vercel.app", True),
        ("https://kp-git-feature-x-team.vercel.app", True),
        ("https://kp-abc-evil.vercel.app", False),
        ("https://kp-x-team.vercel.app.evil.com", False),
    ]:
        got = c.options("/api/v1/chat", headers={"Origin": origin, **pre}).headers
        assert (got.get("access-control-allow-origin") == origin) is allowed, origin


def test_health_reports_deployed_commit(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("RENDER_GIT_COMMIT", "0123456789abcdef0123")
    assert client.get("/health").json() == {"status": "ok", "version": "0123456789ab"}
    monkeypatch.setenv("RENDER_GIT_COMMIT", "$(evil)")
    assert client.get("/health").json()["version"] == "dev"


# ---------- smoke test script ----------


def _fetch_from(app_client: TestClient):  # type: ignore[no-untyped-def]
    def fetch(method: str, url: str, headers: dict[str, str]) -> object:
        path = url.split("://", 1)[1]
        path = path[path.index("/") :] if "/" in path else "/"
        r = app_client.request(method, path, headers=headers)
        return smoke.Resp(r.status_code, {k.lower(): v for k, v in r.headers.items()}, r.content)

    return fetch


def test_smoke_passes_against_production_config(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RENDER_GIT_COMMIT", "abc123def4567890")
    app = create_app(
        make_settings(env="production", cors_origins=["https://app.example.com"]), with_db=False
    )
    fetch = _fetch_from(TestClient(app))
    report = smoke.Report()
    # Readiness is 503 without a database; everything else must pass.
    smoke.check_backend(
        fetch,
        "https://api.example.com",
        "https://app.example.com",
        "abc123def4567890ffff",
        0,
        report,
    )
    assert report.failures == ["readiness /health/ready (database + pgvector)"]


def test_smoke_flags_insecure_deployment() -> None:
    app = create_app(make_settings(env="development"), with_db=False)  # docs on, no CSP/HSTS
    report = smoke.Report()
    smoke.check_backend(
        _fetch_from(TestClient(app)),
        "https://api.example.com",
        "https://app.example.com",
        None,
        0,
        report,
    )
    for expected in (
        "header Strict-Transport-Security",
        "header Content-Security-Policy",
        "API docs disabled in production",
        "CORS allows the frontend origin",
    ):
        assert expected in report.failures


def test_smoke_waits_for_expected_version() -> None:
    versions = iter(["old111111111", "old111111111", "new222222222"])
    sleeps: list[float] = []

    def fetch(method: str, url: str, headers: dict[str, str]) -> object:
        return smoke.Resp(200, {}, json.dumps({"status": "ok", "version": next(versions)}).encode())

    t = [0.0]

    def sleep(s: float) -> None:
        sleeps.append(s)
        t[0] += s

    resp = smoke.wait_for_backend(
        fetch, "https://x", "new222222222abcdef", 600, sleep=sleep, clock=lambda: t[0]
    )
    assert resp is not None and json.loads(resp.body)["version"] == "new222222222"
    assert sleeps == [15, 15]


def test_smoke_refuses_plain_http() -> None:
    assert smoke.main(["--backend", "http://insecure.example"]) == 2
