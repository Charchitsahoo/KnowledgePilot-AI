"""Postgres connection pooling.

The app uses a small synchronous psycopg pool. FastAPI runs ``def`` endpoints in its
threadpool, which is plenty for a single free-tier instance and avoids event-loop
compatibility issues. Settings are chosen to work with Neon's PgBouncer pooler
(transaction mode): no server-side prepared statements, and per-transaction
``statement_timeout`` via ``set_config(..., is_local => true)`` instead of startup options.
"""

from __future__ import annotations

import logging
from collections.abc import Iterator
from contextlib import contextmanager

from psycopg import Connection
from psycopg.rows import DictRow, dict_row
from psycopg_pool import ConnectionPool

from app.core.config import Settings

logger = logging.getLogger(__name__)

Pool = ConnectionPool[Connection[DictRow]]


def create_pool(settings: Settings) -> Pool:
    pool: Pool = ConnectionPool(
        conninfo=settings.database_url.get_secret_value(),
        connection_class=Connection[DictRow],
        min_size=settings.db_pool_min_size,
        max_size=settings.db_pool_max_size,
        timeout=settings.db_pool_timeout_s,
        max_idle=300,  # release idle connections so Neon can scale to zero
        max_lifetime=1800,
        check=ConnectionPool.check_connection,  # detect connections Neon dropped
        open=False,
        kwargs={
            "row_factory": dict_row,
            "connect_timeout": settings.db_connect_timeout_s,
            "prepare_threshold": None,  # required for PgBouncer transaction pooling
            "application_name": "knowledgepilot",
        },
    )
    # Don't block startup: Neon may be cold. Readiness reports DB state.
    pool.open(wait=False)
    return pool


@contextmanager
def transaction(pool: Pool, statement_timeout_ms: int) -> Iterator[Connection[DictRow]]:
    """Borrow a connection inside a transaction; commit on success, roll back on error."""
    with pool.connection() as conn:
        conn.execute(
            "SELECT set_config('statement_timeout', %s, true)", (str(statement_timeout_ms),)
        )
        yield conn
