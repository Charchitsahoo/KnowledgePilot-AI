#!/usr/bin/env python3
"""Read-only post-deploy smoke test for the deployed backend and frontend.

    python scripts/smoke_test.py --backend https://api.example.com \
        [--frontend https://app.example.com] [--expect-version <git sha>] [--wait 600]

It never creates accounts or data (safe against production). Checks:
  backend:  /health (optionally waits until the expected commit is live), /health/ready,
            security headers, API docs disabled, auth enforced, CORS allows the frontend
            origin and rejects others;
  frontend: index served with CSP/HSTS, SPA deep links fall back to index.html.
Only the Python standard library is used. Exit code 0 = all checks passed.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass, field

USER_AGENT = "knowledgepilot-smoke-test/1.0"


@dataclass
class Resp:
    status: int
    headers: dict[str, str]
    body: bytes

    def json(self) -> object:
        return json.loads(self.body or b"null")


Fetch = Callable[[str, str, dict[str, str]], Resp]


def http_fetch(method: str, url: str, headers: dict[str, str], timeout: float = 90) -> Resp:
    if not url.startswith("https://"):
        raise ValueError("only https URLs are allowed")
    # Scheme checked above, so S310 (file:// or custom schemes) cannot apply.
    req = urllib.request.Request(  # noqa: S310
        url, method=method, headers={"User-Agent": USER_AGENT, **headers}
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:  # noqa: S310
            return Resp(r.status, {k.lower(): v for k, v in r.headers.items()}, r.read())
    except urllib.error.HTTPError as e:
        return Resp(e.code, {k.lower(): v for k, v in e.headers.items()}, e.read())


@dataclass
class Report:
    failures: list[str] = field(default_factory=list)
    passed: int = 0

    def check(self, ok: bool, name: str, detail: str = "") -> bool:
        if ok:
            self.passed += 1
            print(f"  ok    {name}")
        else:
            self.failures.append(name)
            print(f"  FAIL  {name}{': ' + detail if detail else ''}")
        return ok


def wait_for_backend(
    fetch: Fetch,
    backend: str,
    expect: str | None,
    wait_s: float,
    sleep: Callable[[float], None] = time.sleep,
    clock: Callable[[], float] = time.monotonic,
) -> Resp | None:
    """Poll /health until it answers (cold start) and, if given, serves the expected commit."""
    deadline = clock() + wait_s
    last: Resp | None = None
    while True:
        try:
            last = fetch("GET", f"{backend}/health", {})
            if last.status == 200:
                version = str((last.json() or {}).get("version", ""))  # type: ignore[union-attr]
                if not expect or (version != "dev" and expect.startswith(version)):
                    return last
                print(f"  ..    live version {version}, waiting for {expect[:12]}")
        except (OSError, ValueError) as exc:
            print(f"  ..    backend not answering yet ({type(exc).__name__})")
        if clock() >= deadline:
            return last
        sleep(15)


def check_backend(
    fetch: Fetch,
    backend: str,
    frontend: str | None,
    expect: str | None,
    wait_s: float,
    report: Report,
    **kw: object,
) -> None:
    print(f"backend {backend}")
    health = wait_for_backend(fetch, backend, expect, wait_s, **kw)  # type: ignore[arg-type]
    if not report.check(health is not None and health.status == 200, "liveness /health"):
        return
    assert health is not None
    if expect:
        version = str((health.json() or {}).get("version", ""))  # type: ignore[union-attr]
        report.check(
            version != "dev" and expect.startswith(version),
            "expected commit is live",
            f"live={version} expected={expect[:12]}",
        )

    ready = fetch("GET", f"{backend}/health/ready", {})
    report.check(
        ready.status == 200 and (ready.json() or {}).get("database") == "ok",  # type: ignore[union-attr]
        "readiness /health/ready (database + pgvector)",
        f"{ready.status} {ready.body[:120]!r}",
    )

    h = health.headers
    report.check(h.get("x-content-type-options") == "nosniff", "header X-Content-Type-Options")
    report.check(h.get("x-frame-options") == "DENY", "header X-Frame-Options")
    report.check(
        "max-age=" in h.get("strict-transport-security", ""), "header Strict-Transport-Security"
    )
    report.check(
        "default-src 'none'" in h.get("content-security-policy", ""),
        "header Content-Security-Policy",
    )
    report.check(bool(h.get("x-request-id")), "header X-Request-ID")

    report.check(
        fetch("GET", f"{backend}/docs", {}).status == 404, "API docs disabled in production"
    )
    report.check(fetch("GET", f"{backend}/openapi.json", {}).status == 404, "OpenAPI schema hidden")
    unauth = fetch("GET", f"{backend}/api/v1/documents", {})
    report.check(unauth.status == 401, "protected route requires a token", str(unauth.status))

    preflight = {
        "Access-Control-Request-Method": "POST",
        "Access-Control-Request-Headers": "authorization,content-type",
    }
    if frontend:
        ok = fetch("OPTIONS", f"{backend}/api/v1/chat", {"Origin": frontend, **preflight})
        report.check(
            ok.headers.get("access-control-allow-origin") == frontend,
            "CORS allows the frontend origin",
            f"got {ok.headers.get('access-control-allow-origin')!r}; set CORS_ORIGINS on Render",
        )
    evil = fetch(
        "OPTIONS", f"{backend}/api/v1/chat", {"Origin": "https://evil.example", **preflight}
    )
    report.check("access-control-allow-origin" not in evil.headers, "CORS rejects unknown origins")


def check_frontend(fetch: Fetch, frontend: str, report: Report) -> None:
    print(f"frontend {frontend}")
    index = fetch("GET", frontend + "/", {})
    report.check(index.status == 200 and b'<div id="root">' in index.body, "index.html served")
    csp = index.headers.get("content-security-policy", "")
    report.check("frame-ancestors 'none'" in csp, "frontend Content-Security-Policy")
    report.check("max-age=" in index.headers.get("strict-transport-security", ""), "frontend HSTS")
    deep = fetch("GET", frontend + "/research", {})
    report.check(
        deep.status == 200 and b'<div id="root">' in deep.body, "SPA deep link falls back to index"
    )


def main(argv: list[str] | None = None, fetch: Fetch = http_fetch) -> int:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--backend", required=True)
    p.add_argument("--frontend")
    p.add_argument("--expect-version", help="git SHA that must be live (prefix match)")
    p.add_argument("--wait", type=float, default=600, help="seconds to wait for the backend")
    args = p.parse_args(argv)
    for url in (args.backend, args.frontend):
        if url and not url.startswith("https://"):
            print(f"refusing non-https URL: {url}", file=sys.stderr)
            return 2
    backend = args.backend.rstrip("/")
    frontend = args.frontend.rstrip("/") if args.frontend else None
    report = Report()
    check_backend(fetch, backend, frontend, args.expect_version, args.wait, report)
    if frontend:
        check_frontend(fetch, frontend, report)
    print(f"\n{report.passed} passed, {len(report.failures)} failed")
    return 1 if report.failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
