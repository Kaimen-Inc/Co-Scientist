"""Supervisor — durable task scheduler for the multi-agent system.

Responsibilities:
1. Parse the scientist's goal into a ResearchPlan.
2. Bootstrap the session (insert row, reclaim expired leases on resume).
3. Run a bounded asyncio worker pool that claims tasks from the DB-backed queue.
4. Apply follow-up scheduling rules after each task completes.
5. Periodically run `decide_next_steps` when the queue is idle:
   - Tournament refinement.
   - Evolution if the leaderboard is stable.
   - Periodic system-feedback meta-reviews.
6. Check the termination predicate after every task; on stop, cancel pending
   work and run a single final meta-review for the overview.
7. Honor pause / abort via DB-flagged session.status.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import time
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Final

import aiosqlite

from .. import ids
from ..config import Config
from ..llm.budgets import TokenBudget
from ..llm.prompts import render
from ..llm.provider import get_provider
from ..llm.routing import route
from ..llm.types import (
    AgentCallSpec,
    CachedBlock,
    CallContext,
)
from ..logging import bind, get_logger
from ..models import ResearchPlan, Session, Task
from ..orchestrator.events import GLOBAL_BUS
from ..orchestrator.termination import (
    StabilityTracker,
    StopReason,
    should_stop,
    snapshot_top_k,
)
from ..storage import db as db_mod
from ..storage.artifacts import replace_lone_surrogates, session_root, write_text
from ..storage.repos import events as events_repo
from ..storage.repos import feedback as fb_repo
from ..storage.repos import hypotheses as hyp_repo
from ..storage.repos import reviews as rev_repo
from ..storage.repos import sessions as sess_repo
from ..storage.repos import tasks as task_repo
from ..storage.repos import transcripts as transcripts_repo
from ..storage.session_lock import SessionBusy, SessionLock
from ..tools.registry import ToolRegistry
from .base import AgentDeps, BaseAgent
from .evolution import EvolutionAgent
from .generation import GenerationAgent
from .metareview import MetaReviewAgent
from .proximity import ProximityAgent
from .ranking import RankingAgent
from .reflection import ReflectionAgent
from .schemas import RECORD_RESEARCH_PLAN_TOOL

log = get_logger("supervisor")

# How often idle refinement may retry a state that did not change.
_MAX_IDLE_ATTEMPTS = 3

# How long the main loop waits on running tasks before it looks at the session
# again. Without it an abort is only noticed when some task finishes, which for
# a long model call can be minutes.
_POLL_SECONDS = 2.0
# How long cancelled tasks get to clean up (kill a CLI child, close a connection).
_CANCEL_GRACE_SECONDS = 30.0

# Run by `_finalize` itself, once per finalization, and never by the main loop.
_FINAL_OVERVIEW: Final = "GenerateFinalResearchOverview"

# How the plain list that `_stand_in_overview` writes begins. An overview a model wrote
# starts at "# Executive summary" (its prompt says so), so the first line tells them apart.
_STAND_IN_TITLE: Final = "# Research overview"


def _is_stand_in(path: Path) -> bool:
    """Whether the file at `path` is the plain list, not an overview a model wrote."""
    try:
        with path.open(encoding="utf-8", errors="replace") as f:
            return f.readline().startswith(_STAND_IN_TITLE)
    except OSError:
        return False


async def _require_session(conn: aiosqlite.Connection, session_id: str) -> Session:
    session = await sess_repo.fetch(conn, session_id)
    if session is None:
        raise RuntimeError(f"no such session: {session_id}")
    return session


# ----------------------------- public API ----------------------------- #


class NotResumable(RuntimeError):
    """The session exists but `resume` must not run it."""


class Supervisor:
    """One-process Supervisor; CLI invokes via `await supervisor.run_session(...)`."""

    def __init__(self, cfg: Config) -> None:
        self.cfg = cfg

    async def run_session(
        self,
        goal: str,
        *,
        preferences_text: str | None = None,
        n_initial: int = 3,
        wall_clock_seconds: int | None = None,
        resume_session_id: str | None = None,
    ) -> str:
        # Trimmed once, here, for the stored preference and the plan prompt alike: a
        # preferences file holding a newline, or a form field of spaces, is no preference.
        preferences_text = (preferences_text or "").strip() or None
        conn = await db_mod.connect(self.cfg)
        session_id: str | None = None
        lock: SessionLock | None = None
        try:
            if resume_session_id is None:
                session = await self._create_session(conn, goal, preferences_text, wall_clock_seconds)
                session_id = session.id
                lock = self._lock(session.id)
                bind(session_id=session.id)
                # What the run starts: `_enqueue_initial_tasks` cuts the rest at `max_ideas`.
                started = min(n_initial, self.cfg.run.max_ideas)
                log.info(
                    "session_started",
                    goal=goal[:120], session_id=session.id,
                    budget_usd=session.budget_usd, n_initial=started,
                )
                await self._emit(conn, session.id, "session_started", {
                    "goal": goal[:200], "n_initial": started,
                    "budget_usd": session.budget_usd,
                })
                budget = TokenBudget(
                    cfg=self.cfg,
                    budget_tokens=session.budget_tokens,
                    budget_usd=session.budget_usd,
                )
                llm = get_provider(self.cfg, db=conn, budget=budget)
                tools = ToolRegistry(self.cfg).discover()
                deps = AgentDeps(cfg=self.cfg, db=conn, llm=llm, tools=tools)

                plan = await self._parse_goal(deps, session, goal, preferences_text)
                await self._apply_plan(conn, session, plan)
                session = await _require_session(conn, session.id)

                await self._enqueue_initial_tasks(conn, session.id, n_initial)
            else:
                # Before anything is touched: a run that is alive owns its leases.
                lock = self._lock(resume_session_id)
                session = await self._reopen_session(
                    conn, resume_session_id, wall_clock_seconds, n_initial
                )
                session_id = session.id
                bind(session_id=session.id)
                budget = TokenBudget(
                    cfg=self.cfg,
                    budget_tokens=session.budget_tokens,
                    budget_usd=session.budget_usd,
                )
                await self._restore_spend(conn, budget, session.id)
                llm = get_provider(self.cfg, db=conn, budget=budget)
                tools = ToolRegistry(self.cfg).discover()
                deps = AgentDeps(cfg=self.cfg, db=conn, llm=llm, tools=tools)

            tracker = StabilityTracker(
                k=self.cfg.termination.elo_stability_k,
                n=self.cfg.termination.elo_stability_n,
                eps=self.cfg.termination.elo_stability_eps,
                min_ideas=self.cfg.termination.min_ideas_before_stable,
                min_matches=self.cfg.termination.min_matches_before_stable,
            )

            stop_reason = await self._main_loop(conn, deps, session, tracker)
            log.info("main_loop_exit", stop_reason=stop_reason.value if stop_reason else "none")

            await self._finalize(conn, deps, session, stop_reason)
            return session.id
        except Exception:
            # Not BaseException: Ctrl-C leaves the session `running`, which is
            # exactly the state `resume` knows how to pick up.
            if session_id is not None:
                with contextlib.suppress(Exception):
                    await sess_repo.set_status(conn, session_id, "failed")
            raise
        finally:
            if lock is not None:
                lock.release()
            await conn.close()

    async def _restore_spend(
        self, conn: aiosqlite.Connection, budget: TokenBudget, session_id: str
    ) -> None:
        """Count what the session spent before this process, per agent.

        The budget is counted in memory, so a resumed run would otherwise admit every
        call as if nothing had been spent: the final overview of a session that ended
        on its budget would be paid for over the limit, and each agent's share would
        begin again from nothing. `should_stop` reads the database, so the loop alone
        was never at risk.
        Settling with no estimate credits the usage and reserves nothing.
        """
        for agent, used in (await transcripts_repo.usage_by_agent(conn, session_id)).items():
            await budget.settle(
                agent, est_tokens=0, est_usd=0.0,
                actual_usd=float(used["cost_usd"]),
                actual_input_tokens=int(used["input_tokens"]),
                actual_output_tokens=int(used["output_tokens"]),
            )

    def _lock(self, session_id: str) -> SessionLock:
        """The session's lock, held until the caller releases it.

        One process runs a session at a time. `resume` takes a session back from
        the run that owned it, so it must first be sure that run is gone.
        """
        lock = SessionLock(self.cfg, session_id)
        if not lock.acquire():
            raise SessionBusy(f"session {session_id} is already running in another process")
        return lock

    # ----------------------------- session bootstrap ----------------------------- #

    async def _create_session(
        self,
        conn: aiosqlite.Connection,
        goal: str,
        preferences_text: str | None,
        wall_clock_seconds: int | None,
    ) -> Session:
        sid = ids.session_id()
        now = datetime.now(UTC)
        wall = wall_clock_seconds or self.cfg.run.wall_clock_seconds

        plan = ResearchPlan(objective=goal.strip(), preferences=[], idea_attributes=[])
        snap: dict[str, Any] = json.loads(json.dumps(self.cfg.model_dump(exclude={"secrets"})))
        snap["run"]["wall_clock_seconds"] = wall     # what it was created with, not the default
        s = Session(
            id=sid, created_at=now, updated_at=now, status="running",
            research_goal=goal, research_plan=plan,
            config_snapshot=snap,
            budget_tokens=self.cfg.run.budget_tokens, budget_usd=self.cfg.run.budget_usd,
            wall_deadline=now + timedelta(seconds=wall),
        )
        await sess_repo.insert(conn, s)
        if preferences_text:
            await fb_repo.insert(conn, _human_preference(s.id, preferences_text))
        return s

    async def _enqueue_initial_tasks(
        self, conn: aiosqlite.Connection, session_id: str, n: int
    ) -> None:
        # Each task creates one hypothesis, and a session holds at most `max_ideas`.
        if n > self.cfg.run.max_ideas:
            log.warning("initial_tasks_capped", requested=n, max_ideas=self.cfg.run.max_ideas)
            n = self.cfg.run.max_ideas
        # Idempotency keys make this safe to repeat.
        for i in range(n):
            await task_repo.enqueue(conn, Task(
                id=ids.task_id(), session_id=session_id,
                created_at=datetime.now(UTC),
                agent="generation", action="CreateInitialHypotheses",
                payload={"strategy": "literature", "n": 1},
                priority=100, status="pending",
                idempotency_key=f"{session_id}::generation::initial::{i}",
            ))

    async def _reopen_session(
        self,
        conn: aiosqlite.Connection,
        session_id: str,
        wall_clock_seconds: int | None,
        n_initial: int,
    ) -> Session:
        """Make a paused, interrupted or finished session ready to run again.

        Resuming means the run that owned the session is gone (the caller holds
        its lock, so none is alive), so everything it held is taken back: leases
        last minutes and would otherwise strand its in-flight tasks, and a
        session with no pending work looks finished.
        Whatever the last stop cancelled comes back too, or a session that was
        aborted, or ran out of time or budget, would find nothing to do.
        """
        session = await sess_repo.fetch(conn, session_id)
        if session is None:
            raise RuntimeError(f"no such session: {session_id}")
        if session.is_bench_session:
            # A bench keeps its generation calls in a private session, ends it `done` and
            # cancels what it did not finish. Resuming would run those as a research
            # session, with the base config's models instead of the candidate's.
            raise NotResumable(
                f"session {session_id} is the private session of a bench, not a research run"
            )
        log.info("session_resumed", session_id=session.id, status=session.status)

        # An overview the last run did not finish (Ctrl-C or a kill while it was being
        # written) is not work to resume: this run writes a new one when it ends, and
        # taken back with the rest the old task would be claimed first, at priority 1,
        # as an ordinary task: a paid model call whose result is dropped.
        abandoned = await task_repo.dead_letter_unfinished(
            conn, session.id, _FINAL_OVERVIEW,
            error="interrupted before it finished; the resumed run writes a new overview",
        )
        if abandoned:
            log.info("final_overview_abandoned", n=abandoned)

        reclaimed = await task_repo.reclaim_expired_leases(
            conn, session.id, max_attempts=self.cfg.lease.max_attempts, expired_only=False,
        )
        log.info("leases_reclaimed", **reclaimed)
        requeued = await task_repo.requeue_cancelled(conn, session.id)
        log.info("cancelled_tasks_requeued", n=requeued)

        # The CLI has no unpause, so `resume` is it. A paused status left in
        # place would send the new loop straight back to sleep.
        if session.status != "running":
            await sess_repo.set_status(conn, session.id, "running")

        # The deadline is absolute, so time spent paused or down would count
        # against the run, and one resumed after it stopped at once and
        # cancelled every pending task. The spend caps still bound the total.
        wall = wall_clock_seconds or self.cfg.run.wall_clock_seconds
        await sess_repo.set_wall_deadline(
            conn, session.id, datetime.now(UTC) + timedelta(seconds=wall)
        )

        # Interrupted while parsing the goal, before any task was queued.
        if not await task_repo.count_by_status(conn, session.id):
            await self._enqueue_initial_tasks(conn, session.id, n_initial)

        refreshed = await sess_repo.fetch(conn, session.id)
        assert refreshed is not None
        return refreshed

    async def _parse_goal(
        self,
        deps: AgentDeps,
        session: Session,
        goal: str,
        preferences_text: str | None,
    ) -> ResearchPlan:
        prompt = render(
            "parse_goal", goal=goal,
            preferences_text=preferences_text or "",
        )
        r = route(self.cfg, "parse_goal", None)
        spec = AgentCallSpec(
            route=r,
            system_blocks=[CachedBlock("You parse research goals into structured plans.", cache=True)],
            user_blocks=[CachedBlock(prompt, cache=False)],
            tools=[RECORD_RESEARCH_PLAN_TOOL],
            tool_choice={"type": "tool", "name": "record_research_plan"},
            max_output_tokens=1024,
        )
        ctx = CallContext(
            session_id=session.id, task_id=None,
            agent="parse_goal", action="parse_goal", mode=None,
        )
        resp = await deps.llm.call(spec, ctx)
        record: dict[str, Any] | None = None
        for b in resp.raw.content:
            if getattr(b, "type", None) == "tool_use" and getattr(b, "name", "") == "record_research_plan":
                inp = getattr(b, "input", None)
                if isinstance(inp, dict):
                    record = replace_lone_surrogates(inp)    # the plan is stored as JSON text
                    break
        if record is None:
            log.warning("parse_goal_no_record", note="falling back to bare ResearchPlan")
            return ResearchPlan(objective=goal.strip(), preferences=[], idea_attributes=[])
        return ResearchPlan(
            objective=record.get("objective", goal.strip()),
            preferences=record.get("preferences", []),
            constraints=record.get("constraints", []),
            idea_attributes=record.get("idea_attributes", []),
            domain_hint=record.get("domain_hint") or None,
            notes=record.get("notes") or None,
        )

    async def _apply_plan(
        self, conn: aiosqlite.Connection, session: Session, plan: ResearchPlan
    ) -> None:
        await conn.execute(
            "UPDATE sessions SET research_plan=?, updated_at=? WHERE id=?",
            (plan.model_dump_json(), datetime.now(UTC).isoformat(), session.id),
        )
        await conn.commit()

    # ----------------------------- main loop ----------------------------- #

    async def _main_loop(
        self,
        conn: aiosqlite.Connection,
        deps: AgentDeps,
        session: Session,
        tracker: StabilityTracker,
    ) -> StopReason | None:
        sem = asyncio.Semaphore(self.cfg.run.concurrency)
        inflight: set[asyncio.Task] = set()
        worker_seq = 0
        last_decide_at = 0.0
        last_snapshot_match_count = -1

        async def _execute(task_conn: aiosqlite.Connection, t: Task) -> None:
            await task_repo.mark_in_progress(task_conn, t.id)
            await self._emit(task_conn, session.id, "task_started",
                             {"task_id": t.id, "agent": t.agent, "action": t.action,
                              "target": t.target_id})
            agent = self._build_agents(replace(deps, db=task_conn)).get(t.agent)
            if agent is None:
                await task_repo.fail(task_conn, t.id, error=f"no agent: {t.agent}",
                                      max_attempts=self.cfg.lease.max_attempts)
                return
            try:
                result = await agent.execute(t)
            except Exception as e:
                await task_repo.fail(task_conn, t.id, error=str(e),
                                      max_attempts=self.cfg.lease.max_attempts)
                log.exception("task_failed", err=str(e), task_id=t.id, action=t.action)
                await self._emit(task_conn, session.id, "task_failed",
                                 {"task_id": t.id, "err": str(e)[:300]})
                return

            await self._apply_follow_ups(task_conn, session, t, result)
            await task_repo.complete(task_conn, t.id)
            await self._emit(task_conn, session.id, "task_completed",
                             {"task_id": t.id, "kind": result.kind,
                              "follow_hypothesis_ids": result.hypothesis_ids[:5]})

        async def _record_failure(c: aiosqlite.Connection, t: Task, error: str) -> None:
            """Fail the task on `c`, or log that even that could not be recorded.

            The row is then left as it was, `leased` or `in_progress`. Nothing in a
            running loop takes it back (only `resume` does), so without the line
            nobody would know the task is stuck.
            """
            try:
                await task_repo.fail(
                    c, t.id, error=error, max_attempts=self.cfg.lease.max_attempts,
                )
            except Exception as e:
                log.exception(
                    "task_failure_not_recorded", err=str(e), task_id=t.id, failure=error[:300],
                )

        async def _run_task(t: Task) -> None:
            bind(session_id=session.id, task_id=t.id, agent=t.agent)
            async with sem:
                # One connection per running task. Transactions on a connection
                # shared by concurrent tasks interleave: one task's commit lands
                # inside another's multi-statement write, and BEGIN IMMEDIATE
                # fails with "cannot start a transaction within a transaction".
                # Separate connections queue on SQLite's write lock instead.
                try:
                    task_conn = await db_mod.connect(self.cfg)
                except Exception as e:
                    # No connection (a locked database, too many open files).
                    # Left alone this ends the asyncio task, strands the row as
                    # `leased` (nothing in a running loop takes it back, only
                    # `resume` does), and nobody sees why.
                    # The main connection records the failure, so the task is
                    # retried or dead-lettered like any other.
                    log.exception("task_connect_failed", err=str(e), task_id=t.id)
                    await _record_failure(conn, t, f"connect failed: {e}")
                    return
                try:
                    await _execute(task_conn, t)
                except Exception as e:
                    # The bookkeeping around the agent failed (a busy database,
                    # say). Left alone this ends the asyncio task, strands the
                    # row as `in_progress`, and nobody ever sees the error.
                    log.exception("task_bookkeeping_failed", err=str(e), task_id=t.id)
                    await _record_failure(task_conn, t, f"bookkeeping failed: {e}")
                finally:
                    # Nothing is left to do for the task, so a failure to close
                    # must not end the asyncio task in error or replace the
                    # outcome that is being handled.
                    try:
                        await task_conn.close()
                    except Exception as e:
                        log.warning("task_connection_close_failed", err=str(e), task_id=t.id)

        async def _cancel_inflight() -> None:
            nonlocal inflight
            for t in inflight:
                t.cancel()
            if inflight:
                _, stuck = await asyncio.wait(inflight, timeout=_CANCEL_GRACE_SECONDS)
                if stuck:
                    log.warning("tasks_ignored_cancellation", n=len(stuck))
            inflight = set()

        try:
            while True:
                # Check external pause/abort by re-reading session status.
                refreshed = await sess_repo.fetch(conn, session.id)
                external_stop = refreshed is not None and refreshed.status in ("aborted",)
                if refreshed is not None and refreshed.status == "paused":
                    # Wait until unpaused (or aborted).
                    await asyncio.sleep(1.0)
                    continue

                # Termination check (refreshes budget_used_* from the row)
                if refreshed is not None:
                    stop = should_stop(self.cfg, refreshed, tracker, external_stop=external_stop)
                    if stop is not None:
                        if stop == StopReason.EXTERNAL:
                            # An abort means stop now.
                            await _cancel_inflight()
                        elif inflight:
                            # Any other stop lets running tasks finish: they are
                            # paid for and may still change the ranking.
                            await asyncio.wait(inflight)
                        return stop

                # Refill worker slots.
                slots_open = self.cfg.run.concurrency - len(inflight)
                claimed: list[Task] = []
                for _ in range(slots_open):
                    t = await task_repo.claim_one(
                        conn, session.id, worker_id=f"w{worker_seq}",
                        lease_seconds=self.cfg.lease.default_seconds,
                    )
                    if t is None:
                        break
                    worker_seq += 1
                    claimed.append(t)
                for t in claimed:
                    inflight.add(asyncio.create_task(_run_task(t)))

                # Update stability snapshot when match count crossed the threshold.
                snap = await snapshot_top_k(conn, session.id, self.cfg.termination.elo_stability_k)
                if (
                    snap.match_count >= last_snapshot_match_count + self.cfg.termination.match_snapshot_every
                ):
                    tracker.push(snap)
                    last_snapshot_match_count = snap.match_count
                    log.info(
                        "elo_snapshot", match_count=snap.match_count,
                        top_ids=list(snap.top_ids), top_elos=list(snap.top_elos),
                    )

                # If nothing to do at all and the queue is empty, run decide_next_steps
                # at most every ~10s, else exit (only if we have no hypotheses yet either).
                if not inflight and not claimed:
                    pending = await task_repo.count_by_status(conn, session.id)
                    if pending.get("pending", 0) == 0:
                        now = time.monotonic()
                        if now - last_decide_at >= 10.0:
                            last_decide_at = now
                            scheduled = await self._decide_next_steps(conn, session)
                            if scheduled == 0:
                                # truly idle and no progress possible — exit gracefully
                                return StopReason.IDLE
                            continue
                        # Wait briefly so we don't spin
                        await asyncio.sleep(1.0)
                        continue

                if not inflight:
                    # Nothing claimed AND nothing running — but tasks may be pending
                    # in other workers' future claims; brief sleep and retry.
                    await asyncio.sleep(0.1)
                    continue

                _done, still_running = await asyncio.wait(
                    inflight, timeout=_POLL_SECONDS, return_when=asyncio.FIRST_COMPLETED
                )
                inflight = set(still_running)
        except asyncio.CancelledError:
            # The first Ctrl-C lands here. Running tasks are let finish below, so
            # say why nothing seems to happen.
            running = sum(1 for t in inflight if not t.done())
            if running:
                log.warning("interrupted_waiting_for_tasks", running=running,
                            hint="press Ctrl-C again to stop now")
            raise
        finally:
            if inflight:
                # Best effort: let any inflight task finish before returning.
                await asyncio.wait(inflight)

    # ----------------------------- follow-up rules ----------------------------- #

    async def _apply_follow_ups(
        self,
        conn: aiosqlite.Connection,
        session: Session,
        task: Task,
        result,
    ) -> None:
        if result.kind == "hypothesis_created":
            for hid in result.hypothesis_ids:
                await task_repo.enqueue(conn, Task(
                    id=ids.task_id(), session_id=session.id,
                    created_at=datetime.now(UTC),
                    agent="reflection", action="ReviewHypothesis",
                    target_id=hid, payload={"kind": "full"},
                    priority=100, status="pending",
                    idempotency_key=f"{hid}::review::full",
                ))
        elif result.kind == "review_completed":
            for hid in result.hypothesis_ids:
                await task_repo.enqueue(conn, Task(
                    id=ids.task_id(), session_id=session.id,
                    created_at=datetime.now(UTC),
                    agent="ranking", action="AddToTournament",
                    target_id=hid, payload={}, priority=80, status="pending",
                    idempotency_key=f"{hid}::ranking::add",
                ))
        elif result.kind == "added_to_tournament":
            for hid in result.hypothesis_ids:
                await task_repo.enqueue(conn, Task(
                    id=ids.task_id(), session_id=session.id,
                    created_at=datetime.now(UTC),
                    agent="ranking", action="RunTournamentBatch",
                    target_id=None,
                    payload={"focus": hid}, priority=120, status="pending",
                    idempotency_key=f"{hid}::ranking::focus_batch",
                ))
        elif result.kind == "tournament_match_complete":
            n_matches = result.extra.get("total_matches_after")
            _ = n_matches
            # Periodically re-cluster the proximity graph.
            from ..storage.repos import tournaments as tourney_repo

            mc = await tourney_repo.count_matches(conn, session.id)
            if (
                mc > 0
                and mc % self.cfg.vectors.full_recluster_every_matches == 0
            ):
                await task_repo.enqueue(conn, Task(
                    id=ids.task_id(), session_id=session.id,
                    created_at=datetime.now(UTC),
                    agent="proximity", action="UpdateProximityGraph",
                    target_id=None, payload={"rebuild": True},
                    priority=200, status="pending",
                    idempotency_key=f"{session.id}::proximity::{mc}",
                ))

    # ----------------------------- decide_next_steps ----------------------------- #

    async def _decide_next_steps(
        self, conn: aiosqlite.Connection, session: Session
    ) -> int:
        """When the queue empties: refill it with refinement work. Returns # enqueued."""
        from ..storage.repos import tournaments as tourney_repo

        enqueued = 0

        # We anchor idle-refinement idempotency keys on the current match count
        # rather than a fresh task id. Otherwise every idle pass — which can
        # fire every ~10s — would enqueue a *new* tournament/evolution task
        # even when a prior one is still pending, flooding the queue and
        # double-counting work toward the budget.
        anchor_mc = await tourney_repo.count_matches(conn, session.id)

        # Always: one tournament batch to keep refining Elo.
        in_tournament = await hyp_repo.list_for_session(
            conn, session.id, state="in_tournament"
        )
        if len(in_tournament) >= 2 and await self._enqueue_refinement(conn, Task(
            id=ids.task_id(), session_id=session.id,
            created_at=datetime.now(UTC),
            agent="ranking", action="RunTournamentBatch",
            target_id=None, payload={},
            priority=150, status="pending",
            idempotency_key=f"{session.id}::ranking::idle::{anchor_mc}",
        )):
            enqueued += 1

        # If the leaderboard has matured, evolve. The maturity gate and top_k are
        # config-driven so deep runs can lower the gate to grow the pool faster.
        # Past `max_ideas` no new hypothesis is created: the pool is ranked as it stands.
        mature = sum(1 for h in in_tournament if h.matches_played >= 3)
        has_room = await hyp_repo.count_for_session(conn, session.id) < self.cfg.run.max_ideas
        evolve = has_room and mature >= self.cfg.evolution.min_mature
        if evolve and await self._enqueue_refinement(conn, Task(
            id=ids.task_id(), session_id=session.id,
            created_at=datetime.now(UTC),
            agent="evolution", action="EvolveTopHypotheses",
            target_id=None,
            payload={
                "top_k": self.cfg.evolution.top_k,
                "strategies": ["combine", "simplify", "out_of_box"],
            },
            priority=140, status="pending",
            idempotency_key=f"{session.id}::evolution::idle::{anchor_mc}",
        )):
            enqueued += 1

        # Periodic meta-review (every ~5 minutes wall, approximated by match count).
        mc = await tourney_repo.count_matches(conn, session.id)
        async with conn.execute(
            """SELECT COUNT(*) AS n FROM system_feedback
                  WHERE session_id=? AND kind='system_feedback' AND source='meta_review'""",
            (session.id,),
        ) as cur:
            row = await cur.fetchone()
        feedback_count = row["n"] if row else 0
        if mc >= (feedback_count + 1) * 50 and await self._enqueue_refinement(conn, Task(
            id=ids.task_id(), session_id=session.id,
            created_at=datetime.now(UTC),
            agent="metareview", action="GenerateSystemFeedback",
            target_id=None, payload={},
            priority=180, status="pending",
            idempotency_key=f"{session.id}::metareview::feedback::{feedback_count + 1}",
        )):
            enqueued += 1

        return enqueued

    async def _enqueue_refinement(self, conn: aiosqlite.Connection, task: Task) -> bool:
        """Queue idle-time work keyed on the session's current state.

        The key names that state (the match count, the feedback round), so a
        task that finishes without changing it, a batch with no valid match,
        would collide with itself forever. The collision used to be counted as
        scheduled work, so the session never went idle and polled until the
        wall clock ran out. Each retry of the same state gets its own suffix,
        a bounded number of times; once those are spent this returns False.
        """
        for attempt in range(_MAX_IDLE_ATTEMPTS):
            candidate = task.model_copy(update={
                "id": ids.task_id(),
                "idempotency_key": f"{task.idempotency_key}::{attempt}",
            })
            if await task_repo.enqueue(conn, candidate):
                return True
        return False

    # ----------------------------- finalize ----------------------------- #

    async def _finalize(
        self,
        conn: aiosqlite.Connection,
        deps: AgentDeps,
        session: Session,
        stop_reason: StopReason | None,
    ) -> None:
        n_cancel = await task_repo.cancel_unfinished_for_session(conn, session.id)
        if n_cancel:
            log.info("unfinished_tasks_cancelled", n=n_cancel)

        agent = MetaReviewAgent(deps)
        # A session can be finalized more than once (resume after done or
        # abort), so each run needs its own task. With a fixed key the second
        # enqueue was ignored, the model call wrote a transcript for a task
        # row that did not exist, the foreign key failed, and the paid-for
        # overview was thrown away.
        final_task_id = ids.task_id()
        final_task = Task(
            id=final_task_id, session_id=session.id,
            created_at=datetime.now(UTC),
            agent="metareview", action=_FINAL_OVERVIEW,
            target_id=None, payload={}, priority=1, status="pending",
            idempotency_key=f"{session.id}::metareview::final::{final_task_id}",
        )
        await task_repo.enqueue(conn, final_task)
        await task_repo.mark_in_progress(conn, final_task.id)
        try:
            result = await agent.execute(final_task)
            overview_path = result.extra.get("overview_path")
            if overview_path:
                await sess_repo.set_final_overview(conn, session.id, overview_path)
            await task_repo.complete(conn, final_task.id)
        except Exception as e:
            log.exception("final_overview_failed", err=str(e))
            # Dead, not requeued: the plain overview below stands in for it, and a
            # task left in the queue would run again, mid-session, on the next resume.
            await task_repo.fail(conn, final_task.id, error=str(e), max_attempts=1)
            overview_path = await self._stand_in_overview(conn, session)
            await sess_repo.set_final_overview(conn, session.id, overview_path)

        # Every stop ends `done` except an abort, which keeps the status the
        # user set, even one that arrived while the overview was being written,
        # and a run that produced no hypothesis, which `failed`: it had nothing to
        # find, and `done` made the CLI say "Done." and exit 0 for it.
        if stop_reason != StopReason.EXTERNAL:
            if await hyp_repo.list_for_session(conn, session.id):
                await sess_repo.mark_done(conn, session.id)
            else:
                log.warning(
                    "session_without_hypotheses",
                    stop_reason=stop_reason.value if stop_reason else None,
                )
                await sess_repo.mark_failed(conn, session.id)

        await self._emit(conn, session.id, "session_done",
                         {"stop_reason": stop_reason.value if stop_reason else None})

    async def _stand_in_overview(
        self, conn: aiosqlite.Connection, session: Session
    ) -> str:
        """The path of the session's overview when the model could not write one: its
        hypotheses, listed.

        It stands in for an overview and never replaces one a model wrote. A session
        finalized again (resume) that cannot get a new overview, for its budget or a
        provider error, has the one it already has at this same path, which is paid for
        and cannot be written again, so that one stands. A list from an earlier finalize is
        not that: the run went on after it, so it is written again.
        """
        existing = session_root(self.cfg, session.id) / "final" / "overview.md"
        if existing.is_file() and existing.stat().st_size > 0 and not _is_stand_in(existing):
            kept = str(existing.relative_to(self.cfg.data_dir))
            log.warning("final_overview_kept", path=kept)
            return kept
        hyps = await hyp_repo.list_for_session(conn, session.id)
        parts: list[str] = [
            f"# Research overview — session {session.id}",
            f"\n**Goal.** {session.research_goal}\n",
            f"**Hypotheses produced.** {len(hyps)}",
            "",
        ]
        for i, h in enumerate(hyps, 1):
            parts.append(f"## {i}. {h.title or h.id}")
            parts.append(
                f"`{h.id}` — strategy `{h.strategy}` — state `{h.state}` "
                f"— Elo `{h.elo:.0f}`" if h.elo is not None else
                f"`{h.id}` — strategy `{h.strategy}` — state `{h.state}`"
            )
            parts.append(h.summary or "(no summary)")
            reviews = await rev_repo.list_for_hypothesis(conn, h.id)
            if reviews:
                parts.append("\n**Reviews:**")
                for r in reviews:
                    parts.append(
                        f"- *{r.kind}* — verdict `{r.verdict or '?'}` "
                        f"(n={r.scores.novelty}, c={r.scores.correctness}, "
                        f"t={r.scores.testability})"
                    )
            parts.append("")
        body = "\n".join(parts)
        return await write_text(self.cfg, session.id, "final", "overview", ".md", body)

    # ----------------------------- helpers ----------------------------- #

    def _build_agents(self, deps: AgentDeps) -> dict[str, BaseAgent]:
        return {
            "generation": GenerationAgent(deps),
            "reflection": ReflectionAgent(deps),
            "ranking": RankingAgent(deps),
            "evolution": EvolutionAgent(deps),
            "proximity": ProximityAgent(deps),
            "metareview": MetaReviewAgent(deps),
        }

    async def _emit(
        self,
        conn: aiosqlite.Connection,
        session_id: str,
        event: str,
        payload: dict[str, Any] | None = None,
    ) -> None:
        await events_repo.emit(
            conn, session_id=session_id, task_id=None, agent="supervisor",
            event=event, payload=payload,
        )
        await GLOBAL_BUS.publish(session_id, event, payload)


# ----------------------------- helpers ----------------------------- #


def _human_preference(session_id: str, text: str):
    from ..models import SystemFeedback

    return SystemFeedback(
        id=ids.feedback_id(), session_id=session_id,
        created_at=datetime.now(UTC),
        source="human", kind="preference",
        target_id=None, text=text, active=True,
    )
