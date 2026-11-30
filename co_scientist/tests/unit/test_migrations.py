"""The migration runner applies each migration all or nothing.

`executescript` runs outside a transaction. A migration that stopped halfway
stayed half applied, and the next start marked it done without running the
rest, because the first ALTER that had already run raised "duplicate column
name" and that was read as "already applied" for the whole script.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from co_scientist.config import Config, StorageCfg
from co_scientist.storage import db as db_mod


@pytest.fixture
def cfg(tmp_path: Path) -> Config:
    return Config(storage=StorageCfg(data_dir=str(tmp_path)))


async def _columns(conn, table: str) -> list[str]:
    async with conn.execute(f"PRAGMA table_info({table})") as cur:
        return [r["name"] for r in await cur.fetchall()]


async def _versions(cfg: Config) -> list[int]:
    conn = await db_mod.connect(cfg)
    try:
        async with conn.execute("SELECT version FROM schema_migrations") as cur:
            return sorted(r["version"] for r in await cur.fetchall())
    finally:
        await conn.close()


async def test_a_fresh_database_gets_every_migration(cfg: Config) -> None:
    await db_mod.init_db(cfg)

    assert await _versions(cfg) == [v for v, _, _ in db_mod._discover_migrations()]


async def test_init_is_safe_to_run_again(cfg: Config) -> None:
    await db_mod.init_db(cfg)
    await db_mod.init_db(cfg)

    assert await _versions(cfg) == [v for v, _, _ in db_mod._discover_migrations()]


async def test_a_migration_that_stopped_halfway_is_finished_on_the_next_start(
    cfg: Config, monkeypatch
) -> None:
    """Take a database to version 3, as if the process died after the first
    statement of migration 4."""
    conn = await db_mod.connect(cfg)
    await db_mod._ensure_migrations_table(conn)
    every = db_mod._discover_migrations
    monkeypatch.setattr(db_mod, "_discover_migrations", lambda: [m for m in every() if m[0] <= 3])
    await db_mod._apply_pending(conn)
    monkeypatch.setattr(db_mod, "_discover_migrations", every)
    await conn.execute("ALTER TABLE bench_runs ADD COLUMN goldset_label TEXT")
    await conn.commit()
    await conn.close()

    await db_mod.init_db(cfg)

    conn = await db_mod.connect(cfg)
    try:
        assert {"goldset_label", "goldset_size"} <= set(await _columns(conn, "bench_runs"))
        assert {"gold_hits", "gold_hit_names", "mode"} <= set(
            await _columns(conn, "bench_candidates")
        )
    finally:
        await conn.close()
    assert await _versions(cfg) == [v for v, _, _ in every()]


async def test_a_migration_that_fails_changes_nothing(cfg: Config, tmp_path: Path, monkeypatch) -> None:
    await db_mod.init_db(cfg)
    bad = tmp_path / "9999_broken.sql"
    bad.write_text(
        "CREATE TABLE half_done (id INTEGER PRIMARY KEY);\n"
        "INSERT INTO half_done(id) VALUES (1);\n"
        "INSERT INTO table_that_does_not_exist(id) VALUES (1);\n"
    )
    real = db_mod._discover_migrations
    monkeypatch.setattr(db_mod, "_discover_migrations", lambda: [*real(), (9999, "broken", bad)])

    with pytest.raises(Exception, match="table_that_does_not_exist"):
        await db_mod.init_db(cfg)

    conn = await db_mod.connect(cfg)
    try:
        assert "half_done" not in await db_mod.table_names(conn)
    finally:
        await conn.close()
    assert 9999 not in await _versions(cfg)


async def test_a_migration_another_process_just_applied_is_skipped(
    cfg: Config, monkeypatch
) -> None:
    """Two processes starting together both see version N pending; the one that
    waits for the write lock must not apply it again or fail on its row."""
    await db_mod.init_db(cfg)
    conn = await db_mod.connect(cfg)
    try:
        newest = max(await db_mod._applied_versions(conn))
        await conn.execute("DELETE FROM schema_migrations WHERE version=?", (newest,))
        await conn.commit()
        stale = {v for v in await db_mod._applied_versions(conn)}   # what the loser read first
        other = await db_mod.connect(cfg)
        try:
            await db_mod._apply_pending(other)                      # the winner applies it
        finally:
            await other.close()
        monkeypatch.setattr(db_mod, "_applied_versions", _constant(stale))

        await db_mod._apply_pending(conn)                           # the loser now runs
    finally:
        await conn.close()

    assert newest in await _versions(cfg)


def _constant(value):
    async def _read(conn):
        return value

    return _read


def test_statements_are_split_where_sqlite_would_split_them() -> None:
    script = """
    -- a comment; with a semicolon
    CREATE TABLE a (x TEXT DEFAULT ';');
    CREATE TRIGGER t AFTER INSERT ON a BEGIN
        UPDATE a SET x = 'y';
        UPDATE a SET x = 'z';
    END;
    SELECT 1
    """

    statements = list(db_mod._statements(script))

    assert len(statements) == 3
    assert statements[1].startswith("CREATE TRIGGER") and statements[1].endswith("END;")
    assert statements[2] == "SELECT 1"
