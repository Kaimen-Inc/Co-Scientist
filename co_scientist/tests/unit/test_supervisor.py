"""Supervisor bootstrap on resume, idle refinement, and task bookkeeping.

The LLM provider and the main loop are replaced where a test is about what
happens around them, so nothing here makes a model call.
"""

from __future__ import annotations

import asyncio
import sqlite3
import time
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime, timedelta
from typing import Any, ClassVar
from unittest.mock import MagicMock

import pytest
from structlog.testing import capture_logs

from co_scientist import ids
from co_scientist.agents import supervisor as supervisor_mod
from co_scientist.agents.base import AgentDeps
from co_scientist.agents.supervisor import NotResumable, Supervisor
from co_scientist.config import Config
from co_scientist.llm.budgets import BudgetExceeded, TokenBudget
from co_scientist.models import (
    Hypothesis,
    ResearchPlan,
    Session,
    Task,
    TaskResult,
    Transcript,
)
from co_scientist.models.session import SessionStatus
from co_scientist.orchestrator.termination import StabilityTracker, StopReason
from co_scientist.storage import db as db_mod
from co_scientist.storage.artifacts import write_text
from co_scientist.storage.repos import events as events_repo
from co_scientist.storage.repos import feedback as fb_repo
from co_scientist.storage.repos import hypotheses as hyp_repo
from co_scientist.storage.repos import sessions as sess_repo
from co_scientist.storage.repos import tasks as task_repo
from co_scientist.storage.repos import transcripts as transcripts_repo
from co_scientist.storage.session_lock import SessionBusy, SessionLock

SID = "ses_sup"


def _now() -> datetime:
    return datetime.now(UTC)


async def _session(
    conn,
    *,
    status: SessionStatus = "running",
    deadline: datetime | None = None,
    config_snapshot: dict[str, Any] | None = None,
) -> Session:
    s = Session(
        id=SID, created_at=_now(), updated_at=_now(), status=status,
        research_goal="goal", research_plan=ResearchPlan(objective="x"),
        config_snapshot=config_snapshot or {}, budget_tokens=1_000_000, budget_usd=100.0,
        wall_deadline=deadline or _now() + timedelta(hours=2),
    )
    await sess_repo.insert(conn, s)
    return s


async def _task(conn, key: str, *, status: str = "pending", **fields: Any) -> str:
    t = Task(
        id=ids.task_id(), session_id=SID, created_at=_now(),
        agent=fields.pop("agent", "generation"),
        action=fields.pop("action", "CreateInitialHypotheses"),
        payload={}, priority=100, status="pending", idempotency_key=key,
    )
    assert await task_repo.enqueue(conn, t)
    if status != "pending":
        lease_ms = fields.pop("lease_ms_from_now", 300_000)
        await conn.execute(
            "UPDATE tasks SET status=?, lease_owner='w0', lease_expires_at=? WHERE id=?",
            (status, int(_now().timestamp() * 1000) + lease_ms, t.id),
        )
        await conn.commit()
    return t.id


async def _hypotheses(conn, n: int) -> None:
    for i in range(n):
        hid = ids.hypothesis_id(SID, "generation/literature", f"h{i}")
        await hyp_repo.insert(conn, Hypothesis(
            id=hid, session_id=SID, created_at=_now(), created_by="generation",
            strategy="literature", title="t", summary="s", full_text="f",
            artifact_path=f"a/{hid}.json", state="reviewed",
        ))
        await hyp_repo.init_tournament(conn, hid, initial_elo=1200)


async def _until(condition: Callable[[], bool], timeout: float = 10) -> None:
    """Wait for `condition`; fail the test rather than hang it."""

    async def poll() -> None:
        while not condition():
            await asyncio.sleep(0.01)

    await asyncio.wait_for(poll(), timeout)


# --------------------------------------------------------------------------- #
# Resume: the state the main loop starts from


@pytest.fixture
def at_loop_entry(tmp_cfg, monkeypatch) -> Callable[[], Awaitable[dict[str, Any]]]:
    """Resume with the loop stubbed out; returns what the loop would have seen."""
    seen: dict[str, Any] = {}

    async def fake_loop(self, conn, deps, session, tracker):
        seen["tasks"] = await task_repo.count_by_status(conn, session.id)
        seen["session"] = await sess_repo.fetch(conn, session.id)
        probe = SessionLock(tmp_cfg, session.id)         # another process asking, in effect
        seen["lock_free_inside"] = probe.acquire()
        probe.release()
        return StopReason.IDLE

    async def no_finalize(self, *args, **kwargs):
        return None

    monkeypatch.setattr(Supervisor, "_main_loop", fake_loop)
    monkeypatch.setattr(Supervisor, "_finalize", no_finalize)
    monkeypatch.setattr(
        "co_scientist.agents.supervisor.get_provider", lambda *a, **k: MagicMock()
    )

    async def resume() -> dict[str, Any]:
        await Supervisor(tmp_cfg).run_session("", resume_session_id=SID)
        return seen

    return resume


async def test_resume_takes_back_tasks_the_dead_run_still_holds(conn, at_loop_entry) -> None:
    """Leases last five minutes, so after a Ctrl-C a prompt resume found every
    in-flight task still leased, saw an empty queue, and finalized an empty
    session as done."""
    await _session(conn)
    await _task(conn, "k1", status="leased")
    await _task(conn, "k2", status="in_progress")

    seen = await at_loop_entry()

    assert seen["tasks"] == {"pending": 2}


async def test_resume_unpauses_a_paused_session(conn, at_loop_entry) -> None:
    """There is no CLI command to unpause, so `resume` is it: the new process
    used to spin in the pause loop for good."""
    await _session(conn, status="paused")
    await _task(conn, "k1")

    seen = await at_loop_entry()

    assert seen["session"].status == "running"


async def test_a_session_records_the_wall_clock_it_ran_with(tmp_cfg: Config, conn) -> None:
    """`--wall-clock 150` set the deadline but the stored config said 7200, which is not what the
    session got, and `status` shows the stored config."""
    sup = Supervisor(tmp_cfg)

    given = await sup._create_session(conn, "a goal", None, 150)
    default = await sup._create_session(conn, "a goal", None, None)

    assert given.wall_deadline is not None and default.wall_deadline is not None
    assert given.config_snapshot["run"]["wall_clock_seconds"] == 150
    assert (given.wall_deadline - given.created_at).total_seconds() == pytest.approx(150)
    assert default.config_snapshot["run"]["wall_clock_seconds"] == tmp_cfg.run.wall_clock_seconds
    assert (default.wall_deadline - default.created_at).total_seconds() == pytest.approx(
        tmp_cfg.run.wall_clock_seconds
    )


async def test_resume_gives_the_run_a_fresh_wall_clock(conn, at_loop_entry) -> None:
    """A session resumed after its deadline stopped at once, and finalizing
    cancelled every pending task."""
    await _session(conn, deadline=_now() - timedelta(hours=1))
    await _task(conn, "k1")

    seen = await at_loop_entry()

    assert seen["session"].wall_deadline > _now() + timedelta(hours=1)


async def test_resume_restarts_a_session_that_never_got_its_first_tasks(
    conn, at_loop_entry
) -> None:
    """Interrupted while parsing the goal: the session row exists, no tasks do."""
    await _session(conn)

    seen = await at_loop_entry()

    assert seen["tasks"] == {"pending": 3}


async def test_resume_does_not_add_initial_tasks_to_a_session_that_has_tasks(
    conn, at_loop_entry
) -> None:
    await _session(conn)
    await _task(conn, "k1", status="in_progress")

    seen = await at_loop_entry()

    assert seen["tasks"] == {"pending": 1}


async def test_resume_brings_back_the_tasks_a_stop_cancelled(conn, at_loop_entry) -> None:
    """Finalizing cancels every task that did not finish, and resume only took
    back leases and seeded a session with no tasks at all. After an abort, or any
    other stop, it found nothing pending, went idle and ended `done` with an empty
    overview, and a hypothesis whose review or ranking task had been cancelled
    stayed unreviewed for good."""
    await _session(conn, status="aborted")
    await _task(conn, "queued")
    await _task(conn, "claimed", status="leased")
    await _task(conn, "running", status="in_progress")
    finished = await _task(conn, "finished")
    await task_repo.complete(conn, finished)
    await conn.execute(
        "UPDATE tasks SET attempts=2, started_at='2026-01-01T00:00:00+00:00',"
        " finished_at='2026-01-01T00:01:00+00:00' WHERE idempotency_key='running'"
    )
    await conn.commit()
    await task_repo.cancel_unfinished_for_session(conn, SID)

    seen = await at_loop_entry()

    assert seen["tasks"] == {"pending": 3, "done": 1}
    async with conn.execute(
        """SELECT status, attempts, lease_owner, lease_expires_at, started_at, finished_at
             FROM tasks WHERE idempotency_key='running'"""
    ) as cur:
        row = await cur.fetchone()
    assert tuple(row) == ("pending", 2, None, None, None, None), "attempts are kept, the rest reset"


async def test_resume_refuses_a_session_another_process_is_running(
    tmp_cfg, conn, at_loop_entry
) -> None:
    """`pause` leaves the original run alive and asleep. A `resume` that took the
    session back from it requeued its draining tasks and started a second loop, so
    both claimed from one queue and every task ran, and was paid for, twice."""
    await _session(conn, status="paused")
    await _task(conn, "claimed", status="leased")
    await _task(conn, "running", status="in_progress")
    live_run = SessionLock(tmp_cfg, SID)
    assert live_run.acquire()

    with pytest.raises(SessionBusy, match=f"{SID} is already running in another process"):
        await at_loop_entry()

    assert await task_repo.count_by_status(conn, SID) == {"leased": 1, "in_progress": 1}
    session = await sess_repo.fetch(conn, SID)
    assert session is not None and session.status == "paused"
    live_run.release()


async def test_a_benchs_private_session_cannot_be_resumed(conn, at_loop_entry) -> None:
    """A bench keeps its generation calls in a private session of its own, ends it `done`
    and cancels what it did not finish. A resume would requeue those and run the
    Supervisor on them with the base config's models, not the candidate's."""
    await _session(conn, status="done", config_snapshot={"bench_id": "bench_x"})
    await _task(conn, "generate-a", status="pending")
    await task_repo.cancel_unfinished_for_session(conn, SID)

    with pytest.raises(NotResumable, match="bench"):
        await at_loop_entry()

    assert await task_repo.count_by_status(conn, SID) == {"cancelled": 1}
    session = await sess_repo.fetch(conn, SID)
    assert session is not None and session.status == "done"


async def _spent(conn, agent: str, usd: float, *, tokens: int = 1_500) -> None:
    """One paid call by `agent`, recorded the way the model clients do."""
    await transcripts_repo.insert(conn, Transcript(
        id=ids.transcript_id(), session_id=SID, task_id=None, agent=agent, action="a",
        model="m", input_tokens=tokens - 500, output_tokens=500, cost_usd=usd,
        started_at=_now(), finished_at=_now(), artifact_path="t.json",
    ))
    await sess_repo.add_usage(conn, SID, tokens, usd)


class _AdmittingLLM:
    """A model client that asks the budget first, as the real ones do."""

    def __init__(self, budget: TokenBudget) -> None:
        self.budget = budget
        self.paid_calls = 0

    async def call(self, spec: Any, ctx: Any) -> Any:
        await self.budget.admit(ctx.agent, est_tokens=1_000, est_usd=10.0)
        self.paid_calls += 1
        return MagicMock()


class _PaidMetaReview:
    """The final overview, reduced to the model call it makes."""

    def __init__(self, deps: AgentDeps) -> None:
        self.deps = deps

    async def execute(self, task: Task) -> TaskResult:
        ctx = MagicMock(agent="metareview")
        await self.deps.llm.call(MagicMock(), ctx)
        return TaskResult(kind="final_overview_generated", extra={"overview_path": "o.md"})


async def test_a_resumed_run_starts_from_what_the_session_already_spent(
    tmp_cfg, conn, monkeypatch
) -> None:
    """The spend caps are counted in memory, so a new process began with an empty
    ledger: a session resumed at 99 of 100 USD admitted every call as if nothing had
    been spent, and each agent's share began again from nothing."""
    await _session(conn)
    await _task(conn, "k1")
    await _spent(conn, "generation", 60.0)
    await _spent(conn, "ranking", 39.0)
    budgets: list[TokenBudget] = []

    def provider(cfg: Any, *, db: Any, budget: TokenBudget) -> Any:
        budgets.append(budget)
        return MagicMock()

    monkeypatch.setattr(supervisor_mod, "get_provider", provider)

    async def idle_loop(self, *args: Any, **kwargs: Any) -> StopReason:
        return StopReason.IDLE

    async def no_finalize(self, *args: Any, **kwargs: Any) -> None:
        return None

    monkeypatch.setattr(Supervisor, "_main_loop", idle_loop)
    monkeypatch.setattr(Supervisor, "_finalize", no_finalize)

    await Supervisor(tmp_cfg).run_session("", resume_session_id=SID)

    (budget,) = budgets
    snap = budget.snapshot()
    assert snap["_global"]["used_usd"] == pytest.approx(99.0)
    assert snap["_global"]["used_tokens"] == 3_000
    assert snap["generation"]["used_usd"] == pytest.approx(60.0)
    assert snap["ranking"]["used_usd"] == pytest.approx(39.0)
    with pytest.raises(BudgetExceeded, match="session budget exhausted"):
        await budget.admit("evolution", est_tokens=1_000, est_usd=2.0)
    with pytest.raises(BudgetExceeded, match="share exhausted"):
        await budget.admit("generation", est_tokens=1, est_usd=0.01)


async def test_a_session_resumed_out_of_budget_makes_no_paid_overview_call(
    tmp_cfg, conn, monkeypatch
) -> None:
    """`should_stop` reads the spend from the database, so the loop ended at once, but
    the final overview was admitted against an empty ledger and paid for, over the limit.
    It ends as it does in a run that hits its budget: the plain overview stands in."""
    await _session(conn)
    await _hypotheses(conn, 1)
    await _task(conn, "k1")
    await _spent(conn, "generation", 100.0)
    llms: list[_AdmittingLLM] = []

    def provider(cfg: Any, *, db: Any, budget: TokenBudget) -> _AdmittingLLM:
        llms.append(_AdmittingLLM(budget))
        return llms[-1]

    monkeypatch.setattr(supervisor_mod, "get_provider", provider)
    monkeypatch.setattr(supervisor_mod, "MetaReviewAgent", _PaidMetaReview)

    await asyncio.wait_for(Supervisor(tmp_cfg).run_session("", resume_session_id=SID), timeout=10)

    (llm,) = llms
    assert llm.paid_calls == 0, "a call was paid for over the session's limit"
    final = await sess_repo.fetch(conn, SID)
    assert final is not None and final.status == "done"
    assert final.final_overview, "the plain overview stands in"
    assert final.budget_used_usd == pytest.approx(100.0)


async def test_a_resumed_session_is_locked_while_it_runs_and_free_after(
    tmp_cfg, conn, at_loop_entry
) -> None:
    await _session(conn)
    await _task(conn, "k1")

    seen = await at_loop_entry()

    assert seen["lock_free_inside"] is False
    after = SessionLock(tmp_cfg, SID)
    assert after.acquire() is True
    after.release()


async def test_a_new_session_is_locked_while_it_runs(tmp_cfg, monkeypatch) -> None:
    """Otherwise `resume` of a session that is only just starting would take it
    over."""
    inside: list[bool] = []

    async def loop(self, conn, deps, session, tracker):
        probe = SessionLock(tmp_cfg, session.id)
        inside.append(probe.acquire())
        probe.release()
        return StopReason.IDLE

    async def plan(self, deps, session, goal, preferences_text):
        return ResearchPlan(objective=goal)

    async def no_finalize(self, *args, **kwargs):
        return None

    monkeypatch.setattr(Supervisor, "_main_loop", loop)
    monkeypatch.setattr(Supervisor, "_parse_goal", plan)
    monkeypatch.setattr(Supervisor, "_finalize", no_finalize)
    monkeypatch.setattr(supervisor_mod, "get_provider", lambda *a, **k: MagicMock())

    sid = await Supervisor(tmp_cfg).run_session("a goal")

    assert inside == [False]
    after = SessionLock(tmp_cfg, sid)
    assert after.acquire() is True
    after.release()


async def _start_with_preferences(
    tmp_cfg: Config, monkeypatch: pytest.MonkeyPatch, preferences_text: str | None
) -> tuple[str, str | None]:
    """Start a new session with the model and the loop stubbed.

    Returns its id and the preferences text the plan call was given.
    """
    given: list[str | None] = []

    async def loop(self, *args, **kwargs):
        return StopReason.IDLE

    async def plan(self, deps, session, goal, preferences_text):
        given.append(preferences_text)
        return ResearchPlan(objective=goal)

    async def no_finalize(self, *args, **kwargs):
        return None

    monkeypatch.setattr(Supervisor, "_main_loop", loop)
    monkeypatch.setattr(Supervisor, "_parse_goal", plan)
    monkeypatch.setattr(Supervisor, "_finalize", no_finalize)
    monkeypatch.setattr(supervisor_mod, "get_provider", lambda *a, **k: MagicMock())

    sid = await Supervisor(tmp_cfg).run_session("a goal", preferences_text=preferences_text)
    return sid, given[0]


@pytest.mark.parametrize("text", [None, "", "   ", "\n", " \t\r\n "])
async def test_a_blank_preferences_text_is_no_preference(
    tmp_cfg, conn, monkeypatch, text
) -> None:
    """A preferences file holding only a newline, or a form field of spaces, was stored
    as a blank "preference" for the agents to read, and handed to the plan prompt, which
    then said nothing where it says "(none provided)"."""
    sid, given = await _start_with_preferences(tmp_cfg, monkeypatch, text)

    assert await fb_repo.active_for_session(conn, sid) == []
    assert not given


async def test_a_preferences_text_is_kept_without_the_whitespace_around_it(
    tmp_cfg, conn, monkeypatch
) -> None:
    """A file's trailing newline is not part of the preference, as it is not of feedback."""
    sid, given = await _start_with_preferences(tmp_cfg, monkeypatch, "  prefer oral drugs\n\n")

    stored = await fb_repo.active_for_session(conn, sid)
    assert [(f.source, f.kind, f.target_id, f.text) for f in stored] == [
        ("human", "preference", None, "prefer oral drugs")
    ]
    assert given == "prefer oral drugs"


async def test_the_lock_is_released_when_the_run_fails(tmp_cfg, conn, monkeypatch) -> None:
    await _session(conn)
    await _task(conn, "k1")

    async def loop(self, *args, **kwargs):
        raise RuntimeError("boom")

    monkeypatch.setattr(Supervisor, "_main_loop", loop)
    monkeypatch.setattr(supervisor_mod, "get_provider", lambda *a, **k: MagicMock())

    with pytest.raises(RuntimeError, match="boom"):
        await Supervisor(tmp_cfg).run_session("", resume_session_id=SID)

    after = SessionLock(tmp_cfg, SID)
    assert after.acquire() is True
    after.release()


async def test_a_session_aborted_early_runs_its_tasks_when_resumed(
    tmp_cfg, conn, monkeypatch
) -> None:
    """Abort and resume through the real loop and finalize: the first run ends
    with every task cancelled, and the resumed one has to run them."""
    monkeypatch.setattr(supervisor_mod, "_POLL_SECONDS", 0.05)
    monkeypatch.setattr(supervisor_mod, "get_provider", lambda *a, **k: MagicMock())
    monkeypatch.setattr(supervisor_mod, "MetaReviewAgent", _FakeMetaReview)
    _FakeMetaReview.runs = []
    await _session(conn)
    await _hypotheses(conn, 1)
    for i in range(3):
        await _task(conn, f"k{i}")
    agents: dict[str, Any] = {"generation": _SlowAgent()}
    monkeypatch.setattr(Supervisor, "_build_agents", lambda self, deps: agents)

    first = asyncio.create_task(Supervisor(tmp_cfg).run_session("", resume_session_id=SID))
    await _until(lambda: agents["generation"].started == 3)
    cli = await db_mod.connect(tmp_cfg)       # `co-scientist abort` is another process
    try:
        await sess_repo.set_status(cli, SID, "aborted")
    finally:
        await cli.close()
    await asyncio.wait_for(first, timeout=10)
    assert await task_repo.count_by_status(conn, SID) == {"cancelled": 3, "done": 1}

    agents["generation"] = quick = _QuickAgent()
    await asyncio.wait_for(Supervisor(tmp_cfg).run_session("", resume_session_id=SID), timeout=10)

    assert quick.ran == 3
    final = await sess_repo.fetch(conn, SID)
    assert final is not None and final.status == "done"


# --------------------------------------------------------------------------- #
# Idle refinement


async def test_idle_refinement_retries_a_no_op_batch_a_bounded_number_of_times(
    tmp_cfg, conn
) -> None:
    """A batch that finishes without a valid match leaves the match count, and
    so the idempotency key, unchanged. The collision used to be counted as
    "scheduled", so the session never went idle and polled until wall-clock."""
    session = await _session(conn)
    await _hypotheses(conn, 2)
    sup = Supervisor(tmp_cfg)

    scheduled = []
    for _ in range(6):
        n = await sup._decide_next_steps(conn, session)
        scheduled.append(n)
        # The batch runs and produces no valid match: finish it, nothing changes.
        await conn.execute("UPDATE tasks SET status='done' WHERE status='pending'")
        await conn.commit()

    assert scheduled == [1, 1, 1, 0, 0, 0]
    counts = await task_repo.count_by_status(conn, SID)
    assert counts == {"done": 3}


async def _mature_pool(conn, n: int) -> None:
    """`n` hypotheses in the tournament, each with the matches that make it mature."""
    await _hypotheses(conn, n)
    await conn.execute("UPDATE hypotheses SET matches_played=3")
    await conn.commit()


async def _pending_agents(conn) -> list[str]:
    async with conn.execute("SELECT agent FROM tasks WHERE status='pending'") as cur:
        return sorted(row["agent"] for row in await cur.fetchall())


async def test_idle_refinement_evolves_a_mature_pool_that_has_room(tmp_cfg, conn) -> None:
    tmp_cfg.evolution.min_mature = 3
    tmp_cfg.run.max_ideas = 4
    session = await _session(conn)
    await _mature_pool(conn, 3)

    await Supervisor(tmp_cfg)._decide_next_steps(conn, session)

    assert await _pending_agents(conn) == ["evolution", "ranking"]


async def test_idle_refinement_creates_no_hypothesis_once_the_session_holds_max_ideas(
    tmp_cfg, conn
) -> None:
    """`max_ideas` only sized the cost estimate, and a mature pool was evolved without end."""
    tmp_cfg.evolution.min_mature = 3
    tmp_cfg.run.max_ideas = 3
    session = await _session(conn)
    await _mature_pool(conn, 3)

    await Supervisor(tmp_cfg)._decide_next_steps(conn, session)

    assert await _pending_agents(conn) == ["ranking"], "the pool is still ranked, and not grown"


async def test_the_initial_tasks_are_cut_to_max_ideas(tmp_cfg, conn) -> None:
    """Each initial task creates one hypothesis, so `--n 100` would hold 100 ideas."""
    tmp_cfg.run.max_ideas = 2
    await _session(conn)

    with capture_logs() as logs:
        await Supervisor(tmp_cfg)._enqueue_initial_tasks(conn, SID, 5)

    assert await task_repo.count_by_status(conn, SID) == {"pending": 2}
    assert [e["requested"] for e in logs if e["event"] == "initial_tasks_capped"] == [5]


async def test_the_session_started_event_names_the_ideas_that_will_start(
    tmp_cfg, conn, monkeypatch
) -> None:
    """`--n 100` against `max_ideas = 60` starts 60: the event the dashboard shows says so."""
    tmp_cfg.run.max_ideas = 2

    sid, _ = await _start_with_preferences(tmp_cfg, monkeypatch, None)   # asks for 3

    started = [e for e in await events_repo.recent(conn, sid) if e["event"] == "session_started"]
    assert [e["payload"]["n_initial"] for e in started] == [2]


async def test_as_many_initial_tasks_as_max_ideas_are_not_cut(tmp_cfg, conn) -> None:
    tmp_cfg.run.max_ideas = 3
    await _session(conn)

    with capture_logs() as logs:
        await Supervisor(tmp_cfg)._enqueue_initial_tasks(conn, SID, 3)

    assert await task_repo.count_by_status(conn, SID) == {"pending": 3}
    assert not [e for e in logs if e["event"] == "initial_tasks_capped"]


async def test_idle_refinement_with_nothing_to_rank_schedules_nothing(tmp_cfg, conn) -> None:
    session = await _session(conn)
    await _hypotheses(conn, 1)

    assert await Supervisor(tmp_cfg)._decide_next_steps(conn, session) == 0


# --------------------------------------------------------------------------- #
# Task bookkeeping


async def test_a_bookkeeping_failure_does_not_strand_the_task(
    tmp_cfg, conn, monkeypatch
) -> None:
    """If anything after the agent returns raises (a locked database, say), the
    asyncio task dies, the row stays `in_progress` for good, and the error is
    never retrieved."""
    session = await _session(conn)
    await _task(conn, "k1")
    sup = Supervisor(tmp_cfg)

    class Agent:
        async def execute(self, task: Task) -> TaskResult:
            return TaskResult(kind="hypothesis_created")

    async def broken_follow_ups(self, *args, **kwargs):
        raise RuntimeError("database is locked")

    monkeypatch.setattr(Supervisor, "_build_agents", lambda self, deps: {"generation": Agent()})
    monkeypatch.setattr(Supervisor, "_apply_follow_ups", broken_follow_ups)

    tracker = StabilityTracker(k=5, n=3, eps=0.0, min_ideas=1, min_matches=1)
    deps = AgentDeps(cfg=tmp_cfg, db=conn, llm=MagicMock(), tools=MagicMock())
    reason = await sup._main_loop(conn, deps, session, tracker)

    assert reason == StopReason.IDLE
    async with conn.execute("SELECT status, attempts FROM tasks") as cur:
        row = await cur.fetchone()
    assert (row["status"], row["attempts"]) == ("dead", tmp_cfg.lease.max_attempts)


@pytest.fixture
def spawned(monkeypatch) -> list[asyncio.Task]:
    """The asyncio tasks started during a test, to ask how each one ended."""
    tasks: list[asyncio.Task] = []
    real = asyncio.create_task

    def create_task(coro: Any, **kwargs: Any) -> asyncio.Task:
        task = real(coro, **kwargs)
        tasks.append(task)
        return task

    monkeypatch.setattr(asyncio, "create_task", create_task)
    return tasks


def _errors(tasks: list[asyncio.Task]) -> list[BaseException]:
    """What the finished tasks died of. Nothing reads these: they go unretrieved."""
    return [e for t in tasks if t.done() and not t.cancelled() and (e := t.exception())]


async def _run_loop(cfg, conn, session: Session) -> StopReason | None:
    deps = AgentDeps(cfg=cfg, db=conn, llm=MagicMock(), tools=MagicMock())
    tracker = StabilityTracker(k=5, n=3, eps=0.0, min_ideas=1, min_matches=1)
    return await Supervisor(cfg)._main_loop(conn, deps, session, tracker)


async def test_a_task_whose_connection_will_not_open_is_failed_not_stranded(
    tmp_cfg, conn, monkeypatch, spawned
) -> None:
    """The task's own connection was opened outside the `try`. When that failed (a
    locked database, too many open files) the asyncio task died with an error
    nobody reads and the row stayed `leased`: the task never ran, was never
    retried, and nothing said why."""
    session = await _session(conn)
    await _task(conn, "k1")
    agent = _QuickAgent()
    monkeypatch.setattr(Supervisor, "_build_agents", lambda self, deps: {"generation": agent})
    real_connect = db_mod.connect
    refused = 0

    async def connect(cfg):
        nonlocal refused
        if not refused:
            refused += 1
            raise sqlite3.OperationalError("database is locked")
        return await real_connect(cfg)

    monkeypatch.setattr(db_mod, "connect", connect)

    assert await _run_loop(tmp_cfg, conn, session) == StopReason.IDLE

    assert agent.ran == 1, "the task is put back and runs on the next claim"
    async with conn.execute("SELECT status, attempts, last_error FROM tasks") as cur:
        row = await cur.fetchone()
    assert (row["status"], row["attempts"]) == ("done", 1)
    assert "database is locked" in row["last_error"], "the failure is on record"
    assert _errors(spawned) == []


async def test_a_task_whose_connection_never_opens_ends_dead_with_the_reason(
    tmp_cfg, conn, monkeypatch, spawned
) -> None:
    session = await _session(conn)
    await _task(conn, "k1")
    agent = _QuickAgent()
    monkeypatch.setattr(Supervisor, "_build_agents", lambda self, deps: {"generation": agent})

    async def connect(cfg):
        raise sqlite3.OperationalError("unable to open database file")

    monkeypatch.setattr(db_mod, "connect", connect)

    assert await _run_loop(tmp_cfg, conn, session) == StopReason.IDLE

    assert agent.ran == 0
    async with conn.execute("SELECT status, attempts, last_error FROM tasks") as cur:
        row = await cur.fetchone()
    assert (row["status"], row["attempts"]) == ("dead", tmp_cfg.lease.max_attempts)
    assert "unable to open database file" in row["last_error"]
    assert _errors(spawned) == []


async def test_a_failure_the_main_connection_cannot_record_is_logged(
    tmp_cfg, conn, monkeypatch, spawned
) -> None:
    """The task's connection would not open, and the main one cannot record the failure
    either. The failure used to be swallowed: the row stays `leased` (nothing in a running
    loop takes it back, only `resume` does) and no line says why."""
    session = await _session(conn)
    await _task(conn, "k1")
    agent = _QuickAgent()
    monkeypatch.setattr(Supervisor, "_build_agents", lambda self, deps: {"generation": agent})

    async def connect(cfg):
        raise sqlite3.OperationalError("unable to open database file")

    async def fail(*args, **kwargs):
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(db_mod, "connect", connect)
    monkeypatch.setattr(task_repo, "fail", fail)

    with capture_logs() as logs:
        assert await _run_loop(tmp_cfg, conn, session) == StopReason.IDLE

    assert agent.ran == 0
    assert await task_repo.count_by_status(conn, SID) == {"leased": 1}
    (lost,) = [entry for entry in logs if entry["event"] == "task_failure_not_recorded"]
    assert "database is locked" in lost["err"]
    assert "unable to open database file" in lost["failure"]
    assert lost["task_id"]
    assert _errors(spawned) == []


async def test_a_bookkeeping_failure_the_task_connection_cannot_record_is_logged(
    tmp_cfg, conn, monkeypatch, spawned
) -> None:
    session = await _session(conn)
    await _task(conn, "k1")
    monkeypatch.setattr(Supervisor, "_build_agents", lambda self, deps: {"generation": _QuickAgent()})

    async def broken_follow_ups(self, *args, **kwargs):
        raise RuntimeError("database is locked")

    async def fail(*args, **kwargs):
        raise OSError("disk I/O error")

    monkeypatch.setattr(Supervisor, "_apply_follow_ups", broken_follow_ups)
    monkeypatch.setattr(task_repo, "fail", fail)

    with capture_logs() as logs:
        assert await _run_loop(tmp_cfg, conn, session) == StopReason.IDLE

    assert await task_repo.count_by_status(conn, SID) == {"in_progress": 1}
    (lost,) = [entry for entry in logs if entry["event"] == "task_failure_not_recorded"]
    assert "disk I/O error" in lost["err"]
    assert "database is locked" in lost["failure"]
    assert _errors(spawned) == []


async def test_a_connection_that_will_not_close_does_not_end_the_task_in_error(
    tmp_cfg, conn, monkeypatch, spawned
) -> None:
    """`close()` ran in a bare `finally`. When it raised, the error escaped the
    asyncio task, where nobody reads it, in place of the outcome being handled."""
    session = await _session(conn)
    await _task(conn, "k1")
    agent = _QuickAgent()
    monkeypatch.setattr(Supervisor, "_build_agents", lambda self, deps: {"generation": agent})
    real_connect = db_mod.connect

    async def connect(cfg):
        opened = await real_connect(cfg)
        real_close = opened.close

        async def close() -> None:
            await real_close()
            raise sqlite3.OperationalError("cannot close")

        monkeypatch.setattr(opened, "close", close)
        return opened

    monkeypatch.setattr(db_mod, "connect", connect)

    assert await _run_loop(tmp_cfg, conn, session) == StopReason.IDLE

    assert agent.ran == 1
    assert await task_repo.count_by_status(conn, SID) == {"done": 1}
    assert _errors(spawned) == []


# --------------------------------------------------------------------------- #
# Abort and finalize


class _FakeMetaReview:
    """Stands in for the real final-overview call: like every model client it
    records a transcript against the task it runs under, so a task row that
    does not exist trips the foreign key."""

    runs: ClassVar[list[str]] = []

    def __init__(self, deps: AgentDeps) -> None:
        self.deps = deps

    async def execute(self, task: Task) -> TaskResult:
        await transcripts_repo.insert(self.deps.db, Transcript(
            id=ids.transcript_id(), session_id=task.session_id, task_id=task.id,
            agent="metareview", action=task.action, model="m",
            started_at=_now(), finished_at=_now(), artifact_path="t.json",
        ))
        _FakeMetaReview.runs.append(task.id)
        return TaskResult(
            kind="final_overview_generated",
            extra={"overview_path": f"final/overview-{len(_FakeMetaReview.runs)}.md"},
        )


@pytest.fixture
def finalizer(tmp_cfg, conn, monkeypatch):
    """`finalize(stop_reason)` against the fake overview agent."""
    _FakeMetaReview.runs = []
    monkeypatch.setattr(supervisor_mod, "MetaReviewAgent", _FakeMetaReview)
    deps = AgentDeps(cfg=tmp_cfg, db=conn, llm=MagicMock(), tools=MagicMock())

    async def finalize(reason: StopReason) -> Session:
        session = await sess_repo.fetch(conn, SID)
        assert session is not None
        await Supervisor(tmp_cfg)._finalize(conn, deps, session, reason)
        final = await sess_repo.fetch(conn, SID)
        assert final is not None
        return final

    return finalize


async def test_an_abort_keeps_the_aborted_status(conn, finalizer) -> None:
    """`set_final_overview` used to set `done` itself, so `abort` was undone the
    moment the session was finalized."""
    await _session(conn, status="aborted")

    final = await finalizer(StopReason.EXTERNAL)

    assert final.status == "aborted"
    assert final.final_overview == "final/overview-1.md"


class _BrokenMetaReview:
    def __init__(self, deps: AgentDeps) -> None:
        self.deps = deps

    async def execute(self, task: Task) -> TaskResult:
        raise RuntimeError("model unavailable")


async def test_a_failed_final_overview_is_dead_lettered_not_requeued(
    conn, finalizer, monkeypatch
) -> None:
    """`fail` puts a task back in the queue until its attempts run out. The overview
    that had just failed, and been replaced by the plain one, sat `pending` in a
    finished session, so the next `resume` claimed it and ran it again, as an
    ordinary task in the middle of the run."""
    await _session(conn)
    await _hypotheses(conn, 1)
    monkeypatch.setattr(supervisor_mod, "MetaReviewAgent", _BrokenMetaReview)

    final = await finalizer(StopReason.ELO_STABLE)

    assert final.status == "done"
    assert final.final_overview, "the plain overview stands in"
    assert await task_repo.count_by_status(conn, SID) == {"dead": 1}
    assert await task_repo.claim_one(conn, SID, "w", 60) is None, "nothing for a resume to run"
    async with conn.execute("SELECT attempts, last_error FROM tasks") as cur:
        row = await cur.fetchone()
    assert row["attempts"] == 1
    assert "model unavailable" in row["last_error"]


async def test_a_failed_final_overview_does_not_replace_the_one_the_session_has(
    tmp_cfg, conn, finalizer, monkeypatch
) -> None:
    """The plain overview is for a session that has none. A resumed session that cannot
    get a new one (its budget, a provider error) had the plain list written over the
    overview it already had, at the same path, and the text that was paid for was gone."""
    await _session(conn)
    await _hypotheses(conn, 1)
    real = await write_text(
        tmp_cfg, SID, "final", "overview", ".md", "# The real overview\n\nA story."
    )
    await sess_repo.set_final_overview(conn, SID, real)
    monkeypatch.setattr(supervisor_mod, "MetaReviewAgent", _BrokenMetaReview)

    with capture_logs() as logs:
        final = await finalizer(StopReason.ELO_STABLE)

    assert final.status == "done"
    assert final.final_overview == real
    assert (tmp_cfg.data_dir / real).read_text(encoding="utf-8") == "# The real overview\n\nA story."
    assert [e["event"] for e in logs if e["event"] == "final_overview_kept"], "says the old one stands"


async def test_an_overview_the_agent_wrote_before_the_call_failed_is_kept_and_pointed_at(
    tmp_cfg, conn, finalizer, monkeypatch
) -> None:
    """The agent writes the overview and the call fails after that, so the session has
    the file and no pointer to it yet: the stand-in must not take its place."""
    await _session(conn)
    real = await write_text(tmp_cfg, SID, "final", "overview", ".md", "# Written, then it failed")
    monkeypatch.setattr(supervisor_mod, "MetaReviewAgent", _BrokenMetaReview)

    final = await finalizer(StopReason.ELO_STABLE)

    assert final.final_overview == real
    assert (tmp_cfg.data_dir / real).read_text(encoding="utf-8") == "# Written, then it failed"


async def test_the_plain_overview_is_written_again_when_the_session_is_finalized_again(
    tmp_cfg, conn, finalizer, monkeypatch
) -> None:
    """Only an overview a model wrote is kept. The plain list is not one: the run went on
    after the finalize that wrote it, so a session whose overview fails again is left with
    the list as it is now, not as it was before the resume."""
    await _session(conn)
    monkeypatch.setattr(supervisor_mod, "MetaReviewAgent", _BrokenMetaReview)

    first = await finalizer(StopReason.ELO_STABLE)
    assert first.final_overview
    assert "**Hypotheses produced.** 0" in (tmp_cfg.data_dir / first.final_overview).read_text(
        encoding="utf-8"
    )

    await _hypotheses(conn, 2)
    with capture_logs() as logs:
        second = await finalizer(StopReason.ELO_STABLE)

    text = (tmp_cfg.data_dir / second.final_overview).read_text(encoding="utf-8")
    assert "**Hypotheses produced.** 2" in text
    assert not [e for e in logs if e["event"] == "final_overview_kept"]


class _InterruptedMetaReview:
    """Ctrl-C while the overview is written: the model call is cancelled."""

    def __init__(self, deps: AgentDeps) -> None:
        self.deps = deps

    async def execute(self, task: Task) -> TaskResult:
        raise asyncio.CancelledError


class _SpyAgent:
    """The agent the main loop runs tasks on; records the actions it is given."""

    def __init__(self) -> None:
        self.actions: list[str] = []

    async def execute(self, task: Task) -> TaskResult:
        self.actions.append(task.action)
        return TaskResult(kind="noop")


async def test_an_overview_interrupted_by_ctrl_c_is_not_run_again_by_the_next_resume(
    tmp_cfg, conn, monkeypatch
) -> None:
    """`_finalize` settles the overview task when the call raises an Exception, but
    Ctrl-C (CancelledError) or a kill leaves it `in_progress`. `resume` took it back
    as a pending task at priority 1, so the new loop claimed it before any research:
    a paid high-thinking call whose result is dropped, as the run writes its own
    overview when it ends."""
    monkeypatch.setattr(supervisor_mod, "_POLL_SECONDS", 0.05)
    monkeypatch.setattr(supervisor_mod, "get_provider", lambda *a, **k: MagicMock())
    await _session(conn)
    await _hypotheses(conn, 1)
    generated = await _task(conn, "generated")
    await task_repo.complete(conn, generated)
    session = await sess_repo.fetch(conn, SID)
    assert session is not None
    deps = AgentDeps(cfg=tmp_cfg, db=conn, llm=MagicMock(), tools=MagicMock())
    monkeypatch.setattr(supervisor_mod, "MetaReviewAgent", _InterruptedMetaReview)
    with pytest.raises(asyncio.CancelledError):
        await Supervisor(tmp_cfg)._finalize(conn, deps, session, StopReason.ELO_STABLE)
    assert await task_repo.count_by_status(conn, SID) == {"done": 1, "in_progress": 1}

    spy = _SpyAgent()
    _FakeMetaReview.runs = []
    monkeypatch.setattr(supervisor_mod, "MetaReviewAgent", _FakeMetaReview)
    monkeypatch.setattr(Supervisor, "_build_agents", lambda self, deps: {"metareview": spy})
    await asyncio.wait_for(Supervisor(tmp_cfg).run_session("", resume_session_id=SID), timeout=10)

    assert spy.actions == [], "the loop ran the overview task the interrupted run left"
    assert len(_FakeMetaReview.runs) == 1, "one overview, written when the resumed run ends"
    final = await sess_repo.fetch(conn, SID)
    assert final is not None and final.status == "done" and final.final_overview


class _AbortedWhileWriting(_FakeMetaReview):
    """`co-scientist abort`, another process, lands while the overview is written."""

    async def execute(self, task: Task) -> TaskResult:
        cli = await db_mod.connect(self.deps.cfg)
        try:
            await sess_repo.set_status(cli, task.session_id, "aborted")
        finally:
            await cli.close()
        return await super().execute(task)


async def test_an_abort_that_arrives_while_the_overview_is_written_is_kept(
    conn, finalizer, monkeypatch
) -> None:
    """The overview is a model call that can take minutes. Only a run that stopped
    because of an abort kept the status: for any other stop, an abort that landed
    in that time was overwritten with `done` when the call returned."""
    await _session(conn)
    monkeypatch.setattr(supervisor_mod, "MetaReviewAgent", _AbortedWhileWriting)

    final = await finalizer(StopReason.ELO_STABLE)

    assert final.status == "aborted"
    assert final.final_overview == "final/overview-1.md"


async def test_any_other_stop_ends_done(conn, finalizer) -> None:
    await _session(conn)
    await _hypotheses(conn, 1)

    final = await finalizer(StopReason.ELO_STABLE)

    assert final.status == "done"
    assert final.final_overview == "final/overview-1.md"


@pytest.mark.parametrize(
    "reason", [StopReason.IDLE, StopReason.BUDGET, StopReason.WALL_CLOCK, StopReason.ELO_STABLE]
)
async def test_a_session_that_produced_no_hypothesis_ends_failed(
    conn, finalizer, reason: StopReason
) -> None:
    """Every generation call can fail and the loop still ends, idle or on a cap. The session
    ended `done`, and the CLI said "Done." and exited 0 for a run that found nothing."""
    await _session(conn)
    await _task(conn, "generation")

    final = await finalizer(reason)

    assert final.status == "failed"


async def test_a_failed_session_that_then_finds_something_ends_done(conn, finalizer) -> None:
    """`failed` is what a finalize that found nothing leaves, not a verdict on the session:
    a resumed run that produced a hypothesis ends `done` like any other."""
    await _session(conn)
    assert (await finalizer(StopReason.IDLE)).status == "failed"

    await _hypotheses(conn, 1)

    assert (await finalizer(StopReason.IDLE)).status == "done"


async def test_a_session_finalized_twice_keeps_the_second_overview(conn, finalizer) -> None:
    """Resuming a finished session finalizes it again. The second final task
    used to collide on its idempotency key and never got a row, so the model
    call failed its transcript's foreign key and the paid-for overview was
    replaced by the plain fallback."""
    await _session(conn)

    await finalizer(StopReason.ELO_STABLE)
    final = await finalizer(StopReason.ELO_STABLE)

    assert len(set(_FakeMetaReview.runs)) == 2
    assert final.final_overview == "final/overview-2.md"


async def test_finalizing_cancels_tasks_a_cancelled_worker_left_behind(conn, finalizer) -> None:
    await _session(conn)
    await _task(conn, "pending")
    await _task(conn, "leased", status="leased")
    await _task(conn, "running", status="in_progress")
    await _task(conn, "finished")
    claimed = await task_repo.claim_one(conn, SID, "w", 60)
    assert claimed is not None
    await task_repo.complete(conn, claimed.id)

    await finalizer(StopReason.ELO_STABLE)

    counts = await task_repo.count_by_status(conn, SID)
    assert counts.pop("done") == 2, "the finished task and the final overview stay done"
    assert counts == {"cancelled": 3}


class _SlowAgent:
    def __init__(self) -> None:
        self.started = 0
        self.cancelled = 0

    async def execute(self, task: Task) -> TaskResult:
        self.started += 1
        try:
            await asyncio.sleep(30)
        except asyncio.CancelledError:
            self.cancelled += 1
            raise
        return TaskResult(kind="noop")


class _QuickAgent:
    def __init__(self) -> None:
        self.ran = 0

    async def execute(self, task: Task) -> TaskResult:
        self.ran += 1
        return TaskResult(kind="noop")


async def test_abort_stops_running_tasks_without_waiting_for_them(
    tmp_cfg, conn, monkeypatch
) -> None:
    """The loop only looked at the session when a task finished, then waited
    for every running task: after `abort`, a long model call kept the process
    alive for as long as it took."""
    monkeypatch.setattr(supervisor_mod, "_POLL_SECONDS", 0.05)
    session = await _session(conn)
    for i in range(4):
        await _task(conn, f"k{i}")
    agent = _SlowAgent()
    monkeypatch.setattr(Supervisor, "_build_agents", lambda self, deps: {"generation": agent})
    deps = AgentDeps(cfg=tmp_cfg, db=conn, llm=MagicMock(), tools=MagicMock())
    tracker = StabilityTracker(k=5, n=3, eps=0.0, min_ideas=1, min_matches=1)

    loop = asyncio.create_task(Supervisor(tmp_cfg)._main_loop(conn, deps, session, tracker))
    await _until(lambda: agent.started >= tmp_cfg.run.concurrency)
    cli = await db_mod.connect(tmp_cfg)       # `co-scientist abort` is another process
    try:
        await sess_repo.set_status(cli, SID, "aborted")
    finally:
        await cli.close()

    asked = time.monotonic()
    reason = await asyncio.wait_for(loop, timeout=5)

    assert reason == StopReason.EXTERNAL
    assert time.monotonic() - asked < 2
    assert agent.cancelled == agent.started == tmp_cfg.run.concurrency
