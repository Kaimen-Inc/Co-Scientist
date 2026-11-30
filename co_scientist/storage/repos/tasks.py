"""Durable task queue repository.

Claiming is one UPDATE with a sub-select, so two workers can never take the same
task. Lease TTL is set by the caller.
"""

from __future__ import annotations

import json
import time
from datetime import UTC, datetime

import aiosqlite

from ...models import Task


def _now() -> str:
    return datetime.now(UTC).isoformat()


def _epoch_ms() -> int:
    return int(time.time() * 1000)


async def enqueue(conn: aiosqlite.Connection, task: Task) -> bool:
    """Insert a task; returns True on insert, False if it is already queued.

    "Already queued" is a collision on a unique column (the idempotency key). Any
    other constraint failure, a task for a session that does not exist say, is an
    error and raised. The statement skips a duplicate instead of failing on it: a
    failed INSERT leaves its transaction open, and with it SQLite's write lock.
    """
    cur = await conn.execute(
        """INSERT INTO tasks(
               id, session_id, created_at, agent, action, target_id, payload,
               priority, status, attempts, idempotency_key)
           VALUES (?,?,?,?,?,?,?,?,?,?,?)
           ON CONFLICT DO NOTHING""",
        (
            task.id,
            task.session_id,
            task.created_at.isoformat(),
            task.agent,
            task.action,
            task.target_id,
            json.dumps(task.payload),
            task.priority,
            task.status,
            task.attempts,
            task.idempotency_key,
        ),
    )
    inserted = cur.rowcount == 1
    await conn.commit()
    return inserted


async def claim_one(
    conn: aiosqlite.Connection, session_id: str, worker_id: str, lease_seconds: int
) -> Task | None:
    """Atomically claim the highest-priority pending task for a session.

    Not `UPDATE ... RETURNING`: that statement stays open until its cursor is
    closed, and a commit from any coroutine sharing the connection in that
    window raises "cannot commit transaction - SQL statements in progress".
    """
    expires_at = _epoch_ms() + lease_seconds * 1000
    started_at = _now()
    cur = await conn.execute(
        """UPDATE tasks
              SET status='leased', lease_owner=?, lease_expires_at=?, started_at=?
            WHERE id = (
                SELECT id FROM tasks
                 WHERE session_id=? AND status='pending'
                 ORDER BY priority ASC, created_at ASC
                 LIMIT 1)""",
        (worker_id, expires_at, started_at, session_id),
    )
    claimed = cur.rowcount > 0
    await conn.commit()
    if not claimed:
        return None
    async with conn.execute(
        """SELECT * FROM tasks
            WHERE session_id=? AND status='leased' AND lease_owner=? AND started_at=?""",
        (session_id, worker_id, started_at),
    ) as found:
        row = await found.fetchone()
    return _row_to_task(row) if row else None


async def heartbeat(conn: aiosqlite.Connection, task_id: str, lease_seconds: int) -> None:
    expires_at = _epoch_ms() + lease_seconds * 1000
    await conn.execute(
        "UPDATE tasks SET lease_expires_at=? WHERE id=? AND status IN ('leased','in_progress')",
        (expires_at, task_id),
    )
    await conn.commit()


async def mark_in_progress(conn: aiosqlite.Connection, task_id: str) -> None:
    await conn.execute(
        "UPDATE tasks SET status='in_progress' WHERE id=?", (task_id,)
    )
    await conn.commit()


async def complete(conn: aiosqlite.Connection, task_id: str) -> None:
    await conn.execute(
        "UPDATE tasks SET status='done', finished_at=? WHERE id=?",
        (_now(), task_id),
    )
    await conn.commit()


async def fail(
    conn: aiosqlite.Connection,
    task_id: str,
    error: str,
    *,
    max_attempts: int = 3,
    requeue_backoff_seconds: list[int] | None = None,
) -> str:
    """Increment attempts; either requeue or dead-letter. Returns the final status."""
    _ = requeue_backoff_seconds  # backoff is enforced cooperatively by the scheduler (M5+)
    async with conn.execute(
        "SELECT attempts FROM tasks WHERE id=?", (task_id,)
    ) as cur:
        row = await cur.fetchone()
    if row is None:
        return "missing"
    attempts = row["attempts"] + 1
    if attempts >= max_attempts:
        await conn.execute(
            "UPDATE tasks SET status='dead', attempts=?, last_error=?, finished_at=? WHERE id=?",
            (attempts, error[:4000], _now(), task_id),
        )
        await conn.commit()
        return "dead"
    await conn.execute(
        """UPDATE tasks
              SET status='pending', attempts=?, last_error=?,
                  lease_owner=NULL, lease_expires_at=NULL,
                  started_at=NULL
            WHERE id=?""",
        (attempts, error[:4000], task_id),
    )
    await conn.commit()
    return "pending"


async def cancel_unfinished_for_session(conn: aiosqlite.Connection, session_id: str) -> int:
    """Cancel everything not yet done. Call once no worker is running: a task
    still `leased` or `in_progress` then belongs to a worker that was cancelled."""
    cur = await conn.execute(
        """UPDATE tasks SET status='cancelled'
            WHERE session_id=? AND status IN ('pending','leased','in_progress')""",
        (session_id,),
    )
    n = cur.rowcount
    await conn.commit()
    return n


async def dead_letter_unfinished(
    conn: aiosqlite.Connection, session_id: str, action: str, error: str
) -> int:
    """End the session's unfinished tasks of one action `dead`, with `error` as the reason.

    For work that must not be picked up again. Unlike `cancel_unfinished_for_session`
    this is final: `requeue_cancelled` leaves a dead task alone, and so does a lease
    reclaim. Returns how many were settled.
    """
    cur = await conn.execute(
        """UPDATE tasks SET status='dead', last_error=?, finished_at=?
            WHERE session_id=? AND action=?
              AND status IN ('pending','leased','in_progress','cancelled')""",
        (error[:4000], _now(), session_id, action),
    )
    n = cur.rowcount
    await conn.commit()
    return n


async def requeue_cancelled(conn: aiosqlite.Connection, session_id: str) -> int:
    """Put back the tasks finalizing cancelled, so a resumed session runs them.

    Every stop cancels what did not finish (`cancel_unfinished_for_session`), and
    nothing else ever sets `cancelled`, so these are exactly the tasks the stop
    interrupted or never started. Attempts are kept: a task that kept failing
    still runs out of them. Returns how many were requeued.
    """
    cur = await conn.execute(
        """UPDATE tasks
              SET status='pending', lease_owner=NULL, lease_expires_at=NULL,
                  started_at=NULL, finished_at=NULL
            WHERE session_id=? AND status='cancelled'""",
        (session_id,),
    )
    n = cur.rowcount
    await conn.commit()
    return n


async def reclaim_expired_leases(
    conn: aiosqlite.Connection,
    session_id: str | None = None,
    *,
    max_attempts: int = 3,
    expired_only: bool = True,
) -> dict[str, int]:
    """Reset tasks a worker holds; dead-letter those past max_attempts.

    With `expired_only` (the default) only tasks whose lease has run out are
    taken back. A resume passes False: the run it replaces is gone, and its
    leases last minutes, so honouring them would strand its in-flight tasks.

    Returns {"requeued": n, "dead": m}.
    """
    now_ms = _epoch_ms()
    sess_clause = " AND session_id=?" if session_id else ""
    base_args: tuple = (session_id,) if session_id else ()
    lease_clause = (
        " AND lease_expires_at IS NOT NULL AND lease_expires_at < ?" if expired_only else ""
    )
    lease_args: tuple = (now_ms,) if expired_only else ()
    reason = "lease expired" if expired_only else "run interrupted"

    # First: those that would exceed max_attempts → dead-letter.
    sql_dead = f"""UPDATE tasks
                      SET status='dead',
                          attempts=attempts+1,
                          finished_at=?,
                          last_error=COALESCE(last_error,'') || ' [{reason}; max attempts]'
                    WHERE status IN ('leased','in_progress')
                      AND attempts + 1 >= ?
                      {lease_clause}
                      {sess_clause}"""
    cur = await conn.execute(sql_dead, (_now(), max_attempts, *lease_args, *base_args))
    n_dead = cur.rowcount

    # Then: requeue the rest.
    sql_req = f"""UPDATE tasks
                     SET status='pending',
                         lease_owner=NULL,
                         lease_expires_at=NULL,
                         started_at=NULL,
                         attempts=attempts+1,
                         last_error=COALESCE(last_error,'') || ' [{reason}]'
                   WHERE status IN ('leased','in_progress')
                     {lease_clause}
                     {sess_clause}"""
    cur = await conn.execute(sql_req, (*lease_args, *base_args))
    n_req = cur.rowcount
    await conn.commit()
    return {"requeued": n_req, "dead": n_dead}


async def count_by_status(
    conn: aiosqlite.Connection, session_id: str
) -> dict[str, int]:
    async with conn.execute(
        "SELECT status, COUNT(*) AS n FROM tasks WHERE session_id=? GROUP BY status",
        (session_id,),
    ) as cur:
        rows = await cur.fetchall()
    return {r["status"]: r["n"] for r in rows}


def _row_to_task(row: aiosqlite.Row) -> Task:
    return Task(
        id=row["id"],
        session_id=row["session_id"],
        created_at=datetime.fromisoformat(row["created_at"]),
        started_at=datetime.fromisoformat(row["started_at"]) if row["started_at"] else None,
        finished_at=datetime.fromisoformat(row["finished_at"]) if row["finished_at"] else None,
        agent=row["agent"],
        action=row["action"],
        target_id=row["target_id"],
        payload=json.loads(row["payload"]) if row["payload"] else {},
        priority=row["priority"],
        status=row["status"],
        lease_owner=row["lease_owner"],
        lease_expires_at=row["lease_expires_at"],
        attempts=row["attempts"],
        last_error=row["last_error"],
        idempotency_key=row["idempotency_key"],
    )
