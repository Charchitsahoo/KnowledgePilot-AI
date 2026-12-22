from __future__ import annotations

import logging
import os

import psycopg
from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse
from psycopg_pool import PoolTimeout

from app.db.pool import Pool, transaction

router = APIRouter(tags=["health"])
logger = logging.getLogger(__name__)


def deployed_version() -> str:
    """Short commit of the running build (Render sets RENDER_GIT_COMMIT), else "dev"."""
    commit = os.environ.get("RENDER_GIT_COMMIT", "").strip()
    return commit[:12] if commit.isalnum() else "dev"


@router.get("/health")
def liveness() -> dict[str, str]:
    """Liveness: process is up. Does not touch the database (keeps Neon asleep).

    ``version`` lets the post-deploy smoke test confirm which commit is live."""
    return {"status": "ok", "version": deployed_version()}


@router.get("/health/ready")
def readiness(request: Request) -> JSONResponse:
    """Readiness: database reachable and pgvector installed."""
    pool: Pool | None = getattr(request.app.state, "pool", None)
    if pool is None:
        return JSONResponse({"status": "unavailable", "database": "not_configured"}, 503)
    try:
        with transaction(pool, 5000) as conn:
            row = conn.execute(
                "SELECT EXISTS (SELECT 1 FROM pg_extension WHERE extname = 'vector') AS v"
            ).fetchone()
    except (PoolTimeout, psycopg.Error) as exc:
        logger.warning("readiness check failed: %s", type(exc).__name__)
        return JSONResponse({"status": "unavailable", "database": "unreachable"}, 503)
    if not row or not row["v"]:
        return JSONResponse({"status": "unavailable", "database": "pgvector_missing"}, 503)
    return JSONResponse({"status": "ok", "database": "ok"})
