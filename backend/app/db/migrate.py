"""Minimal, dependency-free SQL migration runner.

Migrations are ordered ``NNNN_name.sql`` files in ``backend/migrations``. All pending
migrations are applied in a single transaction guarded by an advisory lock, so a failed
run leaves the database untouched and concurrent runs cannot interleave. Applied
migrations are checksummed; editing an applied file is detected and rejected.

Usage::

    python -m app.db.migrate upgrade   # apply pending migrations
    python -m app.db.migrate status    # list applied / pending
    python -m app.db.migrate verify    # exit 1 if pending or modified migrations exist

Connection string: ``MIGRATION_DATABASE_URL`` (prefer Neon's *direct* URL), falling back
to ``DATABASE_URL``.
"""

from __future__ import annotations

import hashlib
import os
import re
import sys
from dataclasses import dataclass
from pathlib import Path

import psycopg

MIGRATIONS_DIR = Path(__file__).resolve().parents[2] / "migrations"
_NAME_RE = re.compile(r"^(\d{4})_[a-z0-9_]+\.sql$")
_LOCK_KEY = 727_001  # arbitrary, app-specific advisory lock id


class MigrationError(Exception):
    pass


@dataclass(frozen=True)
class Migration:
    version: int
    name: str
    sql: bytes
    checksum: str


def _checksum(sql: bytes) -> str:
    # Normalise line endings so Windows checkouts produce the same checksum.
    return hashlib.sha256(sql.replace(b"\r\n", b"\n")).hexdigest()


def discover(directory: Path = MIGRATIONS_DIR) -> list[Migration]:
    migrations: list[Migration] = []
    for path in sorted(directory.glob("*.sql")):
        m = _NAME_RE.match(path.name)
        if not m:
            raise MigrationError(f"Invalid migration filename: {path.name}")
        sql = path.read_bytes()
        migrations.append(Migration(int(m.group(1)), path.name, sql, _checksum(sql)))
    versions = [m.version for m in migrations]
    if len(versions) != len(set(versions)):
        raise MigrationError("Duplicate migration version numbers")
    if versions != list(range(1, len(versions) + 1)):
        raise MigrationError("Migration versions must be contiguous starting at 0001")
    return migrations


_CREATE_TABLE = b"""
CREATE TABLE IF NOT EXISTS schema_migrations (
  version    integer PRIMARY KEY,
  name       text NOT NULL,
  checksum   char(64) NOT NULL,
  applied_at timestamptz NOT NULL DEFAULT now()
)
"""


def _applied(conn: psycopg.Connection[tuple[object, ...]]) -> dict[int, tuple[str, str]]:
    rows = conn.execute("SELECT version, name, checksum FROM schema_migrations").fetchall()
    return {int(str(v)): (str(n), str(c)) for v, n, c in rows}


def plan(migrations: list[Migration], applied: dict[int, tuple[str, str]]) -> list[Migration]:
    """Return pending migrations; raise if applied history diverges from files."""
    by_version = {m.version: m for m in migrations}
    for version, (name, checksum) in applied.items():
        m = by_version.get(version)
        if m is None:
            raise MigrationError(f"Applied migration {version:04d} ({name}) missing on disk")
        if m.checksum != checksum:
            raise MigrationError(f"Applied migration {m.name} was modified (checksum mismatch)")
    return [m for m in migrations if m.version not in applied]


def upgrade(dsn: str, directory: Path = MIGRATIONS_DIR) -> list[str]:
    migrations = discover(directory)
    with psycopg.connect(dsn, prepare_threshold=None) as conn, conn.transaction():
        conn.execute("SELECT pg_advisory_xact_lock(%s)", (_LOCK_KEY,))
        conn.execute(_CREATE_TABLE)
        pending = plan(migrations, _applied(conn))
        for m in pending:
            conn.execute(m.sql)  # no params -> simple protocol, multi-statement OK
            conn.execute(
                "INSERT INTO schema_migrations (version, name, checksum) VALUES (%s, %s, %s)",
                (m.version, m.name, m.checksum),
            )
    return [m.name for m in pending]


def pending_migrations(dsn: str, directory: Path = MIGRATIONS_DIR) -> list[str]:
    migrations = discover(directory)
    with psycopg.connect(dsn, prepare_threshold=None) as conn, conn.transaction():
        exists = conn.execute("SELECT to_regclass('schema_migrations') IS NOT NULL").fetchone()
        applied = _applied(conn) if exists and exists[0] else {}
        return [m.name for m in plan(migrations, applied)]


def _dsn() -> str:
    dsn = os.environ.get("MIGRATION_DATABASE_URL") or os.environ.get("DATABASE_URL")
    if not dsn:
        raise MigrationError("Set MIGRATION_DATABASE_URL or DATABASE_URL")
    return dsn


def main(argv: list[str]) -> int:
    cmd = argv[0] if argv else "status"
    try:
        if cmd == "upgrade":
            applied = upgrade(_dsn())
            print("Applied: " + (", ".join(applied) if applied else "nothing (up to date)"))
            return 0
        if cmd in ("status", "verify"):
            pending = pending_migrations(_dsn())
            print("Pending: " + (", ".join(pending) if pending else "none"))
            return 1 if (cmd == "verify" and pending) else 0
        if cmd == "check-files":
            names = [m.name for m in discover()]
            print("Migration files OK: " + ", ".join(names))
            return 0
    except (MigrationError, psycopg.Error) as exc:
        # Print the error class and message only; never the connection string.
        print(f"Migration error: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    print(f"Unknown command: {cmd}", file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
