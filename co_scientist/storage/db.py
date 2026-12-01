"""SQLite connection helpers and migration runner.

Single connection per process is fine for our workload (writes serialize on the WAL
anyway). We use aiosqlite for the async API and set PRAGMAs on each connect.
"""

from __future__ import annotations

import sqlite3
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path

import aiosqlite

from ..config import Config

SCHEMA_PATH = Path(__file__).parent / "schema.sql"
MIGRATIONS_DIR = Path(__file__).parent / "migrations"


async def _apply_pragmas(conn: aiosqlite.Connection) -> None:
    await conn.execute("PRAGMA journal_mode=WAL;")
    await conn.execute("PRAGMA synchronous=NORMAL;")
    await conn.execute("PRAGMA foreign_keys=ON;")
    await conn.execute("PRAGMA busy_timeout=5000;")
    await conn.commit()


async def connect(cfg: Config) -> aiosqlite.Connection:
    cfg.db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = await aiosqlite.connect(cfg.db_path)
    conn.row_factory = aiosqlite.Row
    await _apply_pragmas(conn)
    return conn


async def init_db(cfg: Config) -> None:
    """Create the DB if missing and apply pending migrations."""
    conn = await connect(cfg)
    try:
        await _ensure_migrations_table(conn)
        await _apply_pending(conn)
    finally:
        await conn.close()


async def _ensure_migrations_table(conn: aiosqlite.Connection) -> None:
    await conn.execute(
        """CREATE TABLE IF NOT EXISTS schema_migrations (
               version    INTEGER PRIMARY KEY,
               applied_at TEXT NOT NULL,
               name       TEXT NOT NULL
           )"""
    )
    await conn.commit()


async def _applied_versions(conn: aiosqlite.Connection) -> set[int]:
    async with conn.execute("SELECT version FROM schema_migrations") as cur:
        rows = await cur.fetchall()
    return {row["version"] for row in rows}


def _discover_migrations() -> list[tuple[int, str, Path]]:
    """Return [(version, name, path)] sorted by version."""
    out: list[tuple[int, str, Path]] = []
    for p in sorted(MIGRATIONS_DIR.glob("*.sql")):
        stem = p.stem  # e.g. 0001_initial
        version_str, _, name = stem.partition("_")
        out.append((int(version_str), name or "unnamed", p))
    return out


def _statements(script: str) -> Iterator[str]:
    """Split a SQL script into its statements, as SQLite itself would."""
    buffer = ""
    for line in script.splitlines(keepends=True):
        buffer += line
        if sqlite3.complete_statement(buffer):
            yield buffer.strip()
            buffer = ""
    if buffer.strip():
        yield buffer.strip()


async def _apply_pending(conn: aiosqlite.Connection) -> None:
    applied = await _applied_versions(conn)
    for version, name, path in _discover_migrations():
        if version in applied:
            continue
        # v1 special-case: load the canonical schema.sql to avoid duplication.
        source = SCHEMA_PATH if version == 1 else path
        sql = source.read_text(encoding="utf-8")
        await _apply_one(conn, version, name, sql)


async def _apply_one(conn: aiosqlite.Connection, version: int, name: str, sql: str) -> None:
    """Apply one migration and record it, all or nothing.

    `executescript` runs outside any transaction, so a migration that stopped
    halfway stayed half applied, and the next start skipped the rest of it:
    the first ALTER that had already run raised "duplicate column name", which
    was treated as "already applied" for the whole script. Here the migration
    and its row in schema_migrations commit together or not at all.
    """
    await conn.execute("BEGIN IMMEDIATE")
    try:
        # Another process may have applied it while this one waited for the lock.
        async with conn.execute(
            "SELECT 1 FROM schema_migrations WHERE version=?", (version,)
        ) as cur:
            if await cur.fetchone():
                await conn.rollback()
                return
        for statement in _statements(sql):
            try:
                await conn.execute(statement)
            except aiosqlite.OperationalError as e:
                # schema.sql is the current schema, so a fresh database already
                # has the column an early migration adds. Skip that statement
                # and carry on with the rest.
                if "duplicate column name" not in str(e).lower():
                    raise
        await conn.execute(
            "INSERT INTO schema_migrations(version, applied_at, name) VALUES (?, ?, ?)",
            (version, datetime.now(UTC).isoformat(), name),
        )
        await conn.commit()
    except BaseException:
        await conn.rollback()
        raise


async def table_names(conn: aiosqlite.Connection) -> list[str]:
    async with conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table' ORDER BY name"
    ) as cur:
        rows = await cur.fetchall()
    return [r["name"] for r in rows]
