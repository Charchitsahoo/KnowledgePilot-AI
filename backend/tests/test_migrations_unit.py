from __future__ import annotations

from pathlib import Path

import pytest

from app.db import migrate


def test_repository_migrations_are_valid() -> None:
    migrations = migrate.discover()
    assert migrations, "expected at least one migration"
    assert migrations[0].name == "0001_initial_schema.sql"


def test_checksum_ignores_line_endings() -> None:
    assert migrate._checksum(b"a\r\nb\r\n") == migrate._checksum(b"a\nb\n")


def _write(tmp: Path, name: str, sql: str = "SELECT 1;") -> None:
    (tmp / name).write_text(sql)


def test_rejects_bad_filename(tmp_path: Path) -> None:
    _write(tmp_path, "1_bad.sql")
    with pytest.raises(migrate.MigrationError):
        migrate.discover(tmp_path)


def test_rejects_gaps(tmp_path: Path) -> None:
    _write(tmp_path, "0001_a.sql")
    _write(tmp_path, "0003_c.sql")
    with pytest.raises(migrate.MigrationError):
        migrate.discover(tmp_path)


def test_plan_detects_modified_and_missing(tmp_path: Path) -> None:
    _write(tmp_path, "0001_a.sql")
    _write(tmp_path, "0002_b.sql")
    ms = migrate.discover(tmp_path)
    assert [m.name for m in migrate.plan(ms, {})] == ["0001_a.sql", "0002_b.sql"]
    assert [m.name for m in migrate.plan(ms, {1: ("0001_a.sql", ms[0].checksum)})] == ["0002_b.sql"]
    with pytest.raises(migrate.MigrationError, match="modified"):
        migrate.plan(ms, {1: ("0001_a.sql", "0" * 64)})
    with pytest.raises(migrate.MigrationError, match="missing"):
        migrate.plan(ms, {9: ("0009_z.sql", "0" * 64)})
