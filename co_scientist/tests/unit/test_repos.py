"""Roundtrip tests for the storage repositories."""

from __future__ import annotations

import sqlite3
from datetime import UTC, datetime

import pytest

from co_scientist import ids
from co_scientist.models import (
    Hypothesis,
    ResearchPlan,
    Review,
    ReviewScores,
    Session,
    SystemFeedback,
    Task,
    Transcript,
)
from co_scientist.models.hypothesis import HypothesisState
from co_scientist.storage import db as db_mod
from co_scientist.storage.repos import (
    feedback as fb_repo,
)
from co_scientist.storage.repos import (
    hypotheses as hyp_repo,
)
from co_scientist.storage.repos import (
    reviews as rev_repo,
)
from co_scientist.storage.repos import (
    sessions as sess_repo,
)
from co_scientist.storage.repos import (
    tasks as task_repo,
)
from co_scientist.storage.repos import (
    transcripts as transcripts_repo,
)


def _now() -> datetime:
    return datetime.now(UTC)


async def _make_session(conn, sid: str = "ses_test") -> Session:
    s = Session(
        id=sid, created_at=_now(), updated_at=_now(), status="running",
        research_goal="Test goal",
        research_plan=ResearchPlan(objective="x", preferences=["specificity"]),
        config_snapshot={"k": 1}, budget_tokens=10000, budget_usd=1.0,
    )
    await sess_repo.insert(conn, s)
    return s


@pytest.mark.asyncio
async def test_sessions_roundtrip(conn) -> None:
    s = await _make_session(conn)
    s2 = await sess_repo.fetch(conn, s.id)
    assert s2 is not None
    assert s2.research_goal == s.research_goal
    assert s2.research_plan.objective == "x"
    assert s2.research_plan.preferences == ["specificity"]
    assert s2.config_snapshot == {"k": 1}


@pytest.mark.asyncio
@pytest.mark.parametrize("ending", ["done", "failed"])
@pytest.mark.parametrize(
    ("before", "changed"), [("running", True), ("paused", True), ("aborted", False)]
)
async def test_an_ending_marks_a_session_but_never_undoes_an_abort(
    conn, ending: str, before: str, changed: bool
) -> None:
    mark = {"done": sess_repo.mark_done, "failed": sess_repo.mark_failed}[ending]
    s = await _make_session(conn)
    await sess_repo.set_status(conn, s.id, before)

    assert await mark(conn, s.id) is changed

    session = await sess_repo.fetch(conn, s.id)
    assert session is not None and session.status == (ending if changed else "aborted")
    assert await mark(conn, "ses_missing") is False


@pytest.mark.asyncio
async def test_set_status_takes_a_collection_of_statuses_not_a_bare_string(conn) -> None:
    """`tuple("aborted")` is eight one-letter statuses, so a bare string matched nothing
    and the call returned False, as if the session were in another status or absent."""
    s = await _make_session(conn)
    await sess_repo.set_status(conn, s.id, "aborted")

    with pytest.raises(TypeError, match="allowed_from"):
        await sess_repo.set_status(conn, s.id, "paused", allowed_from="aborted")

    assert await sess_repo.set_status(conn, s.id, "paused", allowed_from=("aborted",)) is True
    assert await sess_repo.set_status(conn, s.id, "done", allowed_from=["running"]) is False
    assert await sess_repo.set_status(conn, s.id, "done", allowed_from=()) is False
    session = await sess_repo.fetch(conn, s.id)
    assert session is not None and session.status == "paused"


@pytest.mark.asyncio
async def test_hypothesis_insert_or_ignore_dedupes_on_deterministic_id(conn) -> None:
    s = await _make_session(conn)
    statement = "Hypothesis: X causes Y via Z."
    hid = ids.hypothesis_id(s.id, "generation/literature", statement)
    h = Hypothesis(
        id=hid, session_id=s.id, created_at=_now(),
        created_by="generation", strategy="literature",
        title="t", summary=statement, full_text="long",
        artifact_path=f"artifacts/{s.id}/hypotheses/{hid}.json",
        state="draft",
    )
    assert await hyp_repo.insert(conn, h) is True
    # Same statement → same id → INSERT OR IGNORE returns False
    h2 = Hypothesis(**{**h.model_dump(), "title": "different title"})
    assert await hyp_repo.insert(conn, h2) is False
    fetched = await hyp_repo.fetch(conn, hid)
    assert fetched is not None
    assert fetched.title == "t"  # original wins


@pytest.mark.asyncio
async def test_init_tournament_only_runs_once(conn) -> None:
    s = await _make_session(conn)
    hid = ids.hypothesis_id(s.id, "generation/literature", "h")
    await hyp_repo.insert(conn, Hypothesis(
        id=hid, session_id=s.id, created_at=_now(),
        created_by="generation", strategy="literature",
        title="t", summary="s", full_text="f",
        artifact_path=f"artifacts/{s.id}/hypotheses/{hid}.json", state="reviewed",
    ))
    assert await hyp_repo.init_tournament(conn, hid, initial_elo=1200) is True
    # second call must be a no-op (Elo already set)
    assert await hyp_repo.init_tournament(conn, hid, initial_elo=9999) is False
    h = await hyp_repo.fetch(conn, hid)
    assert h is not None and h.elo == 1200


async def _hypothesis_in_state(conn, state: HypothesisState) -> str:
    s = await _make_session(conn)
    hid = ids.hypothesis_id(s.id, "generation/literature", f"h-{state}")
    await hyp_repo.insert(conn, Hypothesis(
        id=hid, session_id=s.id, created_at=_now(),
        created_by="generation", strategy="literature",
        title="t", summary="s", full_text="f",
        artifact_path=f"artifacts/{s.id}/hypotheses/{hid}.json", state=state,
    ))
    return hid


@pytest.mark.asyncio
@pytest.mark.parametrize("state", ["rejected", "quarantined", "retired"])
async def test_a_hypothesis_taken_out_of_play_never_enters_the_tournament(conn, state) -> None:
    """A human rejects an idea while it is still unranked (Elo is NULL).

    The AddToTournament task Reflection queued earlier then ran, flipped the
    state back to `in_tournament`, and the rejected idea went on to be ranked,
    evolved and reported.
    """
    hid = await _hypothesis_in_state(conn, state)

    assert await hyp_repo.init_tournament(conn, hid, initial_elo=1200) is False

    h = await hyp_repo.fetch(conn, hid)
    assert h is not None
    assert (h.state, h.elo) == (state, None)


@pytest.mark.asyncio
async def test_count_for_session_counts_every_hypothesis_of_that_session_whatever_its_state(
    conn,
) -> None:
    s = await _make_session(conn)
    other = await _make_session(conn, "ses_other")
    for state in ("draft", "in_tournament", "rejected", "retired"):
        hid = ids.hypothesis_id(s.id, "generation/literature", f"h-{state}")
        await hyp_repo.insert(conn, Hypothesis(
            id=hid, session_id=s.id, created_at=_now(),
            created_by="generation", strategy="literature",
            title="t", summary="s", full_text="f",
            artifact_path=f"artifacts/{s.id}/hypotheses/{hid}.json", state=state,
        ))

    assert await hyp_repo.count_for_session(conn, s.id) == 4
    assert await hyp_repo.count_for_session(conn, other.id) == 0
    assert await hyp_repo.count_for_session(conn, "ses_missing") == 0


@pytest.mark.asyncio
async def test_a_pin_survives_entering_the_tournament(conn) -> None:
    hid = await _hypothesis_in_state(conn, "pinned")

    await hyp_repo.init_tournament(conn, hid, initial_elo=1200)

    h = await hyp_repo.fetch(conn, hid)
    assert h is not None
    assert (h.state, h.elo) == ("pinned", 1200)


@pytest.mark.asyncio
async def test_set_state_if_only_applies_when_expected(conn) -> None:
    """set_state_if must only transition from one of the expected source states."""
    s = await _make_session(conn)
    hid = ids.hypothesis_id(s.id, "generation/literature", "h-state")
    await hyp_repo.insert(conn, Hypothesis(
        id=hid, session_id=s.id, created_at=_now(),
        created_by="generation", strategy="literature",
        title="t", summary="s", full_text="f",
        artifact_path=f"artifacts/{s.id}/hypotheses/{hid}.json", state="draft",
    ))
    # draft → reviewed: allowed
    applied = await hyp_repo.set_state_if(
        conn, hid, new_state="reviewed", expected_states=("draft",)
    )
    assert applied is True

    # Promote past reflection into the tournament.
    await hyp_repo.init_tournament(conn, hid, initial_elo=1200)

    # Reflection re-fires: must NOT drag in_tournament → reviewed.
    applied2 = await hyp_repo.set_state_if(
        conn, hid, new_state="reviewed", expected_states=("draft",)
    )
    assert applied2 is False
    h = await hyp_repo.fetch(conn, hid)
    assert h is not None and h.state == "in_tournament"


@pytest.mark.asyncio
async def test_review_id_iteration_collision_blocked(conn) -> None:
    s = await _make_session(conn)
    hid = ids.hypothesis_id(s.id, "generation/literature", "h")
    await hyp_repo.insert(conn, Hypothesis(
        id=hid, session_id=s.id, created_at=_now(),
        created_by="generation", strategy="literature",
        title="t", summary="s", full_text="f",
        artifact_path=f"artifacts/{s.id}/hypotheses/{hid}.json", state="draft",
    ))
    rid = ids.review_id(hid, "full", iteration=0)
    r = Review(
        id=rid, hypothesis_id=hid, session_id=s.id, created_at=_now(),
        kind="full", verdict="missing_piece",
        scores=ReviewScores(novelty=0.7, correctness=0.6, testability=0.5),
        body="ok", artifact_path=f"artifacts/{s.id}/reviews/{rid}.json",
    )
    assert await rev_repo.insert(conn, r) is True
    assert await rev_repo.insert(conn, r) is False   # idempotent


@pytest.mark.asyncio
async def test_task_queue_claim_and_idempotency(conn) -> None:
    s = await _make_session(conn)
    t = Task(
        id=ids.task_id(), session_id=s.id, created_at=_now(),
        agent="reflection", action="ReviewHypothesis", target_id="hyp_z",
        payload={}, priority=100, status="pending",
        idempotency_key="hyp_z::review::full",
    )
    assert await task_repo.enqueue(conn, t) is True
    assert await task_repo.enqueue(conn, t) is False   # idempotency_key collision

    claimed = await task_repo.claim_one(conn, s.id, "w1", lease_seconds=60)
    assert claimed is not None
    assert claimed.id == t.id
    assert claimed.status == "leased"

    # nothing else to claim
    again = await task_repo.claim_one(conn, s.id, "w1", lease_seconds=60)
    assert again is None


def _task(session_id: str, key: str) -> Task:
    return Task(
        id=ids.task_id(), session_id=session_id, created_at=_now(),
        agent="generation", action="CreateInitialHypotheses",
        payload={}, priority=100, status="pending", idempotency_key=key,
    )


@pytest.mark.asyncio
async def test_a_duplicate_enqueue_does_not_hold_the_write_lock(tmp_cfg, conn) -> None:
    """The rejected INSERT opened a transaction that nothing ended, and with it
    SQLite's write lock. Every other connection's write then waited out its busy
    timeout and failed with "database is locked" until this one next committed."""
    s = await _make_session(conn)
    assert await task_repo.enqueue(conn, _task(s.id, "k")) is True
    other = await db_mod.connect(tmp_cfg)
    try:
        await other.execute("PRAGMA busy_timeout=0")

        assert await task_repo.enqueue(conn, _task(s.id, "k")) is False

        assert conn.in_transaction is False
        await other.execute("UPDATE sessions SET status='paused' WHERE id=?", (s.id,))
        await other.commit()
    finally:
        await other.close()
    assert await task_repo.count_by_status(conn, s.id) == {"pending": 1}


@pytest.mark.asyncio
async def test_a_task_for_an_unknown_session_is_an_error_not_a_duplicate(conn) -> None:
    """Every IntegrityError was taken for an idempotency-key collision, so a task
    that could not be stored at all was reported as already queued."""
    with pytest.raises(sqlite3.IntegrityError, match="FOREIGN KEY"):
        await task_repo.enqueue(conn, _task("ses_missing", "k"))


@pytest.mark.asyncio
async def test_dead_lettering_ends_the_unfinished_tasks_of_one_action_for_good(conn) -> None:
    """Only the unfinished tasks of the named action in the named session end `dead`,
    and nothing takes one back: a lease reclaim and `requeue_cancelled` leave it be."""
    s = await _make_session(conn)
    other_session = await _make_session(conn, "ses_other")
    overview = "GenerateFinalResearchOverview"
    unfinished = ("pending", "leased", "in_progress", "cancelled")
    finished = ("done", "dead", "failed")
    for status in (*unfinished, *finished):
        task = _task(s.id, status).model_copy(update={"action": overview})
        assert await task_repo.enqueue(conn, task)
        await conn.execute("UPDATE tasks SET status=? WHERE id=?", (status, task.id))
    assert await task_repo.enqueue(conn, _task(s.id, "another-action"))
    foreign = _task(other_session.id, "another-session").model_copy(update={"action": overview})
    assert await task_repo.enqueue(conn, foreign)
    await conn.commit()

    assert await task_repo.dead_letter_unfinished(conn, s.id, overview, "gave up") == 4

    async with conn.execute(
        "SELECT idempotency_key, status, last_error, finished_at FROM tasks"
    ) as cur:
        rows = {r["idempotency_key"]: r for r in await cur.fetchall()}
    for status in unfinished:
        assert rows[status]["status"] == "dead"
        assert rows[status]["last_error"] == "gave up"
        assert rows[status]["finished_at"] is not None
    for status in finished:
        assert rows[status]["status"] == status and rows[status]["last_error"] is None
    assert rows["another-action"]["status"] == "pending"
    assert rows["another-session"]["status"] == "pending"
    assert await task_repo.requeue_cancelled(conn, s.id) == 0
    assert await task_repo.reclaim_expired_leases(conn, s.id, expired_only=False) == {
        "requeued": 0, "dead": 0,
    }
    assert await task_repo.dead_letter_unfinished(conn, s.id, overview, "again") == 0


@pytest.mark.asyncio
async def test_usage_by_agent_sums_each_agents_calls_in_one_session(conn) -> None:
    s = await _make_session(conn)
    other = await _make_session(conn, "ses_other")

    async def call(session_id: str, agent: str, *, inp: int, out: int, usd: float) -> None:
        await transcripts_repo.insert(conn, Transcript(
            id=ids.transcript_id(), session_id=session_id, task_id=None, agent=agent,
            action="a", model="m", input_tokens=inp, output_tokens=out, cost_usd=usd,
            started_at=_now(), finished_at=_now(), artifact_path="t.json",
        ))

    await call(s.id, "generation", inp=100, out=10, usd=0.5)
    await call(s.id, "generation", inp=200, out=20, usd=0.25)
    await call(s.id, "ranking", inp=5, out=1, usd=0.125)
    await call(other.id, "generation", inp=9_999, out=9_999, usd=99.0)

    assert await transcripts_repo.usage_by_agent(conn, s.id) == {
        "generation": {"input_tokens": 300, "output_tokens": 30, "cost_usd": 0.75},
        "ranking": {"input_tokens": 5, "output_tokens": 1, "cost_usd": 0.125},
    }
    assert await transcripts_repo.usage_by_agent(conn, "ses_nobody") == {}


@pytest.mark.asyncio
async def test_feedback_targeting(conn) -> None:
    s = await _make_session(conn)
    await fb_repo.insert(conn, SystemFeedback(
        id=ids.feedback_id(), session_id=s.id, created_at=_now(),
        source="human", kind="directive", target_id=None,
        text="focus on insulin signaling", active=True,
    ))
    await fb_repo.insert(conn, SystemFeedback(
        id=ids.feedback_id(), session_id=s.id, created_at=_now(),
        source="human", kind="pin", target_id="hyp_keep_me",
        text="pinned", active=True,
    ))
    global_only = await fb_repo.active_for_session(conn, s.id)
    assert len(global_only) == 1
    assert global_only[0].kind == "directive"

    targeted = await fb_repo.active_for_session(conn, s.id, target_id="hyp_keep_me")
    assert {f.kind for f in targeted} == {"directive", "pin"}
