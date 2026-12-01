"""Session repository."""

from __future__ import annotations

import json
from collections.abc import Collection
from datetime import UTC, datetime

import aiosqlite

from ...models import ResearchPlan, Session


def _now() -> str:
    return datetime.now(UTC).isoformat()


async def insert(conn: aiosqlite.Connection, s: Session) -> None:
    await conn.execute(
        """INSERT INTO sessions(
               id, created_at, updated_at, status, research_goal, research_plan,
               config_snapshot, budget_tokens, budget_usd, budget_used_tokens,
               budget_used_usd, wall_deadline, final_overview)
           VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)""",
        (
            s.id,
            s.created_at.isoformat(),
            s.updated_at.isoformat(),
            s.status,
            s.research_goal,
            s.research_plan.model_dump_json(),
            json.dumps(s.config_snapshot),
            s.budget_tokens,
            s.budget_usd,
            s.budget_used_tokens,
            s.budget_used_usd,
            s.wall_deadline.isoformat() if s.wall_deadline else None,
            s.final_overview,
        ),
    )
    await conn.commit()


async def fetch(conn: aiosqlite.Connection, session_id: str) -> Session | None:
    async with conn.execute("SELECT * FROM sessions WHERE id = ?", (session_id,)) as cur:
        row = await cur.fetchone()
    if row is None:
        return None
    return _row_to_session(row)


async def set_status(
    conn: aiosqlite.Connection,
    session_id: str,
    status: str,
    *,
    allowed_from: Collection[str] | None = None,
) -> bool:
    """Set a session's status. Returns False when nothing was changed.

    By default any session is set, so False means that no session has that id.
    With `allowed_from` the change is made only while the session is in one of
    those statuses. The UPDATE itself decides that, so a status written by
    someone else in between (the Supervisor finishing the run) is never
    overwritten from a stale read. False then means no such session or a status
    outside `allowed_from`; a caller that must tell the two apart looks the row up.
    """
    if isinstance(allowed_from, str):
        # A str is a Collection[str] too, and `tuple("aborted")` is eight statuses of one
        # letter: nothing would match, and the False would read as "not in that status".
        raise TypeError(f"allowed_from takes a collection of statuses: pass ({allowed_from!r},)")
    sql = "UPDATE sessions SET status=?, updated_at=? WHERE id=?"
    params: list[str] = [status, _now(), session_id]
    if allowed_from is not None:
        allowed = tuple(allowed_from)
        sql += f" AND status IN ({','.join('?' * len(allowed))})"
        params.extend(allowed)
    cur = await conn.execute(sql, params)
    changed = cur.rowcount > 0
    await conn.commit()
    return changed


async def mark_done(conn: aiosqlite.Connection, session_id: str) -> bool:
    """End a session as `done`, unless the user aborted it: that status stands.

    One statement, so an `abort` that lands while the session finishes cannot be
    overwritten between a read and the write. Returns False if it was kept.
    """
    return await _end(conn, session_id, "done")


async def mark_failed(conn: aiosqlite.Connection, session_id: str) -> bool:
    """End a session as `failed`, the same way: an abort still stands."""
    return await _end(conn, session_id, "failed")


async def _end(conn: aiosqlite.Connection, session_id: str, status: str) -> bool:
    cur = await conn.execute(
        "UPDATE sessions SET status=?, updated_at=? WHERE id=? AND status != 'aborted'",
        (status, _now(), session_id),
    )
    changed = cur.rowcount > 0
    await conn.commit()
    return changed


async def set_wall_deadline(
    conn: aiosqlite.Connection, session_id: str, deadline: datetime
) -> None:
    await conn.execute(
        "UPDATE sessions SET wall_deadline=?, updated_at=? WHERE id=?",
        (deadline.isoformat(), _now(), session_id),
    )
    await conn.commit()


async def add_usage(
    conn: aiosqlite.Connection, session_id: str, tokens: int, usd: float
) -> None:
    await conn.execute(
        """UPDATE sessions
              SET budget_used_tokens = budget_used_tokens + ?,
                  budget_used_usd    = budget_used_usd    + ?,
                  updated_at         = ?
            WHERE id = ?""",
        (tokens, usd, _now(), session_id),
    )
    await conn.commit()


async def set_final_overview(conn: aiosqlite.Connection, session_id: str, rel_path: str) -> None:
    """Record where the overview was written. Leaves `status` to the caller:
    an aborted session must stay aborted."""
    await conn.execute(
        "UPDATE sessions SET final_overview=?, updated_at=? WHERE id=?",
        (rel_path, _now(), session_id),
    )
    await conn.commit()


def _row_to_session(row: aiosqlite.Row) -> Session:
    return Session(
        id=row["id"],
        created_at=datetime.fromisoformat(row["created_at"]),
        updated_at=datetime.fromisoformat(row["updated_at"]),
        status=row["status"],
        research_goal=row["research_goal"],
        research_plan=ResearchPlan.model_validate_json(row["research_plan"]),
        config_snapshot=json.loads(row["config_snapshot"]),
        budget_tokens=row["budget_tokens"],
        budget_usd=row["budget_usd"],
        budget_used_tokens=row["budget_used_tokens"],
        budget_used_usd=row["budget_used_usd"],
        wall_deadline=datetime.fromisoformat(row["wall_deadline"]) if row["wall_deadline"] else None,
        final_overview=row["final_overview"],
    )
