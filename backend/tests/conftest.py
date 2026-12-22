"""Test fixtures.

Unit tests run without a database. Tests marked ``db`` need ``TEST_DATABASE_URL`` pointing
at a disposable Postgres with pgvector (CI uses a service container). As a safety guard,
the database name must contain "test": the fixture drops and recreates the public schema.
"""

from __future__ import annotations

import os
from collections.abc import Iterator

import psycopg
import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr

from app.core.config import Settings
from app.db import migrate
from app.main import create_app

TEST_DB_URL = os.environ.get("TEST_DATABASE_URL")
JWT_SECRET = "test-secret-" + "x" * 40


def make_settings(**overrides: object) -> Settings:
    base: dict[str, object] = {
        "env": "test",
        "database_url": SecretStr(TEST_DB_URL or "postgresql://unused@localhost:1/unused_test"),
        "jwt_secret": SecretStr(JWT_SECRET),
        "db_pool_min_size": 0,
        "db_pool_max_size": 4,
        "db_pool_timeout_s": 5.0,
        "db_connect_timeout_s": 5,
        "rate_limit_auth_per_minute": 1000,
        "rate_limit_api_per_minute": 1000,
        "rate_limit_upload_per_minute": 1000,
    }
    base.update(overrides)
    return Settings(_env_file=None, **base)  # type: ignore[arg-type]


@pytest.fixture
def settings() -> Settings:
    return make_settings()


@pytest.fixture
def client(settings: Settings) -> TestClient:
    """App without a database (lifespan not entered, pool stays None)."""
    return TestClient(create_app(settings, with_db=False), raise_server_exceptions=False)


def _require_test_db() -> str:
    if not TEST_DB_URL:
        pytest.skip("TEST_DATABASE_URL not set")
    dbname = psycopg.conninfo.conninfo_to_dict(TEST_DB_URL).get("dbname", "")
    if "test" not in str(dbname):
        pytest.fail("Refusing to run destructive DB tests: database name must contain 'test'")
    return TEST_DB_URL


def reset_database(dsn: str) -> None:
    with psycopg.connect(dsn, autocommit=True) as conn:
        conn.execute("DROP SCHEMA IF EXISTS public CASCADE")
        conn.execute("CREATE SCHEMA public")
        conn.execute("DROP EXTENSION IF EXISTS vector")


@pytest.fixture
def clean_db() -> str:
    """Empty database, migrations NOT applied."""
    dsn = _require_test_db()
    reset_database(dsn)
    return dsn


@pytest.fixture
def migrated_db(clean_db: str) -> str:
    migrate.upgrade(clean_db)
    return clean_db


@pytest.fixture
def db_client(migrated_db: str) -> Iterator[TestClient]:
    app = create_app(make_settings(database_url=SecretStr(migrated_db)))
    with TestClient(app) as c:  # enters lifespan -> opens pool
        app.state.pool.wait(timeout=10)
        yield c
