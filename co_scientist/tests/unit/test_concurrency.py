"""Concurrent writers: the Elo ledger, the task queue, and the connection rules.

Several tasks run at once against one SQLite file. These tests pin the ways that
used to corrupt ratings, fail tasks at random, or bias who plays whom.
"""

from __future__ import annotations

import asyncio
import random
from datetime import UTC, datetime
from typing import Any
from unittest.mock import MagicMock

from co_scientist import ids
from co_scientist.agents.base import AgentDeps
from co_scientist.agents.ranking import RankingAgent
from co_scientist.agents.supervisor import Supervisor
from co_scientist.models import (
    Hypothesis,
    ResearchPlan,
    Session,
    Task,
    TaskResult,
    TournamentMatch,
)
from co_scientist.models.hypothesis import HypothesisState
from co_scientist.models.task import TaskAction, TaskAgent
from co_scientist.orchestrator.termination import StabilityTracker, StopReason
from co_scientist.storage.repos import hypotheses as hyp_repo
from co_scientist.storage.repos import sessions as sess_repo
from co_scientist.storage.repos import tasks as task_repo
from co_scientist.storage.repos import tournaments as tourney_repo

SID = "ses_conc"


def _now() -> datetime:
    return datetime.now(UTC)


async def _session(conn) -> None:
    await sess_repo.insert(conn, Session(
        id=SID, created_at=_now(), updated_at=_now(), status="running",
        research_goal="g", research_plan=ResearchPlan(objective="x"),
        config_snapshot={}, budget_tokens=1_000_000, budget_usd=100.0,
    ))


async def _hypothesis(
    conn, name: str, elo: float | None = 1200.0, state: HypothesisState = "reviewed"
) -> str:
    hid = ids.hypothesis_id(SID, "generation/literature", name)
    await hyp_repo.insert(conn, Hypothesis(
        id=hid, session_id=SID, created_at=_now(), created_by="generation",
        strategy="literature", title=name, summary="s", full_text="f",
        artifact_path=f"a/{hid}.json", state=state,
    ))
    if elo is not None:
        await conn.execute("UPDATE hypotheses SET elo=? WHERE id=?", (elo, hid))
        await conn.commit()
    return hid


async def _elo(conn, hid: str) -> float:
    h = await hyp_repo.fetch(conn, hid)
    assert h is not None and h.elo is not None
    return h.elo


# --------------------------------------------------------------------------- #
# Elo ledger


async def test_matches_that_share_a_hypothesis_do_not_lose_updates(conn) -> None:
    """Both matches read A at 1200 before either finished, since a debate takes
    seconds. The second write used to overwrite the first with an absolute
    value, so ratings stopped being zero-sum: 3616 in total instead of 3600."""
    await _session(conn)
    a = await _hypothesis(conn, "a")
    b = await _hypothesis(conn, "b")
    c = await _hypothesis(conn, "c")

    for match_id, loser in (("m1", b), ("m2", c)):
        applied = await tourney_repo.apply_elo_update(
            conn, match_id=match_id, hyp_a=a, hyp_b=loser, winner="a",
            elo_a_before=1200.0, elo_b_before=1200.0,
            elo_a_after=1216.0, elo_b_after=1184.0,
        )
        assert applied

    assert await _elo(conn, a) == 1232.0
    assert await _elo(conn, b) == 1184.0
    assert await _elo(conn, c) == 1184.0
    assert sum([await _elo(conn, h) for h in (a, b, c)]) == 3600.0


async def _match_row(conn, match_id: str) -> tuple[float, float, float, float]:
    async with conn.execute(
        "SELECT elo_a_before, elo_b_before, elo_a_after, elo_b_after"
        " FROM tournament_matches WHERE id=?",
        (match_id,),
    ) as cur:
        row = await cur.fetchone()
    return tuple(row)


async def test_a_match_row_records_the_ratings_the_hypotheses_really_had(conn) -> None:
    """Both matches were worked out from A at 1200, but the second was applied to
    an A that the first had already moved to 1216. Its row kept the worked-out
    1200 -> 1216, so the dashboard showed A at 1216 after a match that left it at
    1232."""
    await _session(conn)
    a = await _hypothesis(conn, "a")
    b = await _hypothesis(conn, "b")
    c = await _hypothesis(conn, "c")

    for match_id, loser in (("m1", b), ("m2", c)):
        await tourney_repo.insert_match(conn, TournamentMatch(
            id=match_id, session_id=SID, created_at=_now(), hyp_a=a, hyp_b=loser,
            mode="pairwise", winner="a", elo_a_before=1200.0, elo_b_before=1200.0,
            elo_a_after=1216.0, elo_b_after=1184.0,
        ))
        await tourney_repo.apply_elo_update(
            conn, match_id=match_id, hyp_a=a, hyp_b=loser, winner="a",
            elo_a_before=1200.0, elo_b_before=1200.0,
            elo_a_after=1216.0, elo_b_after=1184.0,
        )

    assert await _match_row(conn, "m1") == (1200.0, 1200.0, 1216.0, 1184.0)
    assert await _match_row(conn, "m2") == (1216.0, 1200.0, 1232.0, 1184.0)
    assert await _elo(conn, a) == 1232.0


async def test_replaying_a_match_changes_nothing(conn) -> None:
    await _session(conn)
    a = await _hypothesis(conn, "a")
    b = await _hypothesis(conn, "b")
    result: dict[str, Any] = dict(
        match_id="m1", hyp_a=a, hyp_b=b, winner="a",
        elo_a_before=1200.0, elo_b_before=1200.0, elo_a_after=1216.0, elo_b_after=1184.0,
    )

    assert await tourney_repo.apply_elo_update(conn, **result) is True
    assert await tourney_repo.apply_elo_update(conn, **result) is False

    assert (await _elo(conn, a), await _elo(conn, b)) == (1216.0, 1184.0)


# --------------------------------------------------------------------------- #
# Task queue


async def test_claiming_a_task_survives_a_commit_on_the_same_connection(conn) -> None:
    """The claim used to leave an UPDATE ... RETURNING statement open across an
    await, and any commit landing in that window raised "cannot commit
    transaction - SQL statements in progress"."""
    await _session(conn)
    failures: list[BaseException] = []

    for i in range(40):
        await task_repo.enqueue(conn, Task(
            id=ids.task_id(), session_id=SID, created_at=_now(), agent="generation",
            action="CreateInitialHypotheses", payload={}, priority=100, status="pending",
            idempotency_key=f"k{i}",
        ))
        results = await asyncio.gather(
            task_repo.claim_one(conn, SID, f"w{i}", 60), conn.commit(), return_exceptions=True,
        )
        failures += [r for r in results if isinstance(r, BaseException)]

    assert failures == []
    counts = await task_repo.count_by_status(conn, SID)
    assert counts == {"leased": 40}


async def test_claim_returns_the_task_it_claimed(conn) -> None:
    await _session(conn)
    for i, priority in enumerate((120, 100, 110)):
        await task_repo.enqueue(conn, Task(
            id=f"t{i}", session_id=SID, created_at=_now(), agent="generation",
            action="CreateInitialHypotheses", payload={}, priority=priority,
            status="pending", idempotency_key=f"k{i}",
        ))

    first = await task_repo.claim_one(conn, SID, "w0", 60)
    second = await task_repo.claim_one(conn, SID, "w1", 60)

    assert first is not None and second is not None
    assert (first.id, first.status, first.lease_owner) == ("t1", "leased", "w0")
    assert (second.id, second.lease_owner) == ("t2", "w1")


# --------------------------------------------------------------------------- #
# The supervisor's workers


async def test_workers_do_not_share_a_connection(tmp_cfg, conn, monkeypatch) -> None:
    """One agent holds an uncommitted write across an await, as any multi-step
    repo write does, while another applies an Elo update. On one shared
    connection the second hit "cannot start a transaction within a transaction"
    and its paid debate was wasted; on its own connection it waits its turn."""
    await _session(conn)
    a = await _hypothesis(conn, "a", state="pinned")
    b = await _hypothesis(conn, "b", state="pinned")
    # Task agents are a closed set, so the two fakes borrow real agent names.
    specs: list[tuple[TaskAgent, TaskAction]] = [
        ("generation", "CreateInitialHypotheses"),
        ("ranking", "AddToTournament"),
    ]
    for i, (name, action) in enumerate(specs):
        await task_repo.enqueue(conn, Task(
            id=f"t_{name}", session_id=SID, created_at=_now(), agent=name,
            action=action, payload={}, priority=100 + i, status="pending",
            idempotency_key=f"k{i}",
        ))

    class Writer:
        def __init__(self, deps: AgentDeps) -> None:
            self.db = deps.db

        async def execute(self, task: Task) -> TaskResult:
            await self.db.execute(
                "UPDATE sessions SET updated_at=? WHERE id=?", (_now().isoformat(), SID)
            )
            await asyncio.sleep(0.3)             # the write stays uncommitted meanwhile
            await self.db.commit()
            return TaskResult(kind="noop")

    class EloApplier:
        def __init__(self, deps: AgentDeps) -> None:
            self.db = deps.db

        async def execute(self, task: Task) -> TaskResult:
            await asyncio.sleep(0.1)
            await tourney_repo.apply_elo_update(
                self.db, match_id="m1", hyp_a=a, hyp_b=b, winner="a",
                elo_a_before=1200.0, elo_b_before=1200.0,
                elo_a_after=1216.0, elo_b_after=1184.0,
            )
            return TaskResult(kind="noop")

    monkeypatch.setattr(
        Supervisor, "_build_agents",
        lambda self, deps: {"generation": Writer(deps), "ranking": EloApplier(deps)},
    )
    tmp_cfg.run.concurrency = 2
    session = await sess_repo.fetch(conn, SID)
    assert session is not None
    tracker = StabilityTracker(k=5, n=3, eps=0.0, min_ideas=1, min_matches=1)

    deps = AgentDeps(cfg=tmp_cfg, db=conn, llm=MagicMock(), tools=MagicMock())

    reason = await Supervisor(tmp_cfg)._main_loop(conn, deps, session, tracker)

    assert reason == StopReason.IDLE
    async with conn.execute("SELECT id, status, attempts FROM tasks ORDER BY id") as cur:
        rows = [(r["id"], r["status"], r["attempts"]) for r in await cur.fetchall()]
    assert rows == [("t_generation", "done", 0), ("t_ranking", "done", 0)]
    assert await _elo(conn, a) == 1216.0


# --------------------------------------------------------------------------- #
# Who plays whom


async def test_close_elo_sampling_can_reach_every_warm_hypothesis(tmp_cfg) -> None:
    """The sampler stopped enumerating at 20 pairs in list order, so with 40
    hypotheses inside 200 Elo of each other the top of the list played in every
    draw and 19 of the 40 were never drawn."""
    agent = RankingAgent(AgentDeps(cfg=tmp_cfg, db=MagicMock(), llm=MagicMock(), tools=MagicMock()))
    pool = [
        Hypothesis(
            id=f"h{i}", session_id=SID, created_at=_now(), created_by="generation",
            strategy="literature", title="t", summary="s", full_text="f",
            artifact_path="a", elo=1200.0 + i, matches_played=5, state="in_tournament",
        )
        for i in range(40)
    ]
    random.seed(7)

    drawn: set[str] = set()
    for _ in range(600):
        pair = agent._sample_close_elo(None, pool)
        assert pair is not None
        drawn |= {pair[0].id, pair[1].id}

    assert len(drawn) >= 38
