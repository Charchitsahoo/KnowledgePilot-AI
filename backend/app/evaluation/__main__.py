"""CLI: ``python -m app.evaluation [--generate] [--k 5] [--out report.json]``.

Uses the configured DATABASE_URL and GEMINI_API_KEY. It creates a temporary evaluation
user, uploads the golden corpus, runs the questions, writes a JSON report and deletes the
user (and, by cascade, its documents and conversations). It refuses to run when
ENV=production unless --allow-production is given. Generation spends Gemini quota:
about one generateContent call per question.
"""

from __future__ import annotations

import argparse
import json
import secrets
import sys
from pathlib import Path

from fastapi.testclient import TestClient

from app.core.config import get_settings
from app.db.pool import transaction
from app.evaluation import dataset as ds
from app.evaluation.runner import MODES, ingest, run
from app.main import create_app


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m app.evaluation", description=__doc__)
    p.add_argument("--k", type=int, default=5)
    p.add_argument("--modes", default=",".join(MODES))
    p.add_argument("--generate", action="store_true", help="also evaluate /chat answers")
    p.add_argument("--data", type=Path, default=ds.DEFAULT_DIR)
    p.add_argument("--out", type=Path, default=Path("eval-report.json"))
    p.add_argument("--allow-production", action="store_true")
    args = p.parse_args(argv)

    base = get_settings()
    if base.env == "production" and not args.allow_production:
        print("Refusing to run against ENV=production without --allow-production", file=sys.stderr)
        return 2
    # The evaluator makes many requests quickly; lift per-minute limits for this process only.
    settings = base.model_copy(
        update={
            "rate_limit_api_per_minute": 10_000,
            "rate_limit_upload_per_minute": 1_000,
            "rate_limit_chat_per_minute": 1_000,
        }
    )
    data = ds.load(args.data)
    app = create_app(settings)
    email = f"eval-{secrets.token_hex(6)}@example.invalid"
    password = secrets.token_urlsafe(24)
    with TestClient(app) as client:
        app.state.pool.wait(timeout=30)
        client.post("/api/v1/auth/register", json={"email": email, "password": password})
        token = client.post("/api/v1/auth/login", json={"email": email, "password": password})
        token.raise_for_status()
        headers = {"Authorization": f"Bearer {token.json()['access_token']}"}
        try:
            ingest(client, headers, data)
            report = run(
                client,
                headers,
                data,
                k=args.k,
                modes=tuple(x for x in args.modes.split(",") if x),
                generate=args.generate,
            )
        finally:
            with transaction(app.state.pool, settings.db_statement_timeout_ms) as conn:
                conn.execute("DELETE FROM users WHERE email = %s", (email,))
    args.out.write_text(json.dumps(report.to_dict(), indent=2), encoding="utf-8")
    print(json.dumps({"retrieval": report.retrieval, "generation": report.generation}, indent=2))
    for note in report.notes:
        print("note:", note)
    print(f"report written to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
