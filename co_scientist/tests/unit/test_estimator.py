"""Tests for the pre-flight cost estimator."""

from __future__ import annotations

import json
from datetime import UTC, datetime

from co_scientist.agents.supervisor import Supervisor
from co_scientist.config import Config
from co_scientist.llm.estimator import estimate
from co_scientist.models import ResearchPlan, Session, Task, TaskResult
from co_scientist.storage.repos import sessions as sess_repo


def test_estimate_emits_warning_when_budget_too_low() -> None:
    cfg = Config()
    cfg.run.budget_usd = 1.0
    est = estimate(cfg)
    assert est.total_usd > cfg.run.budget_usd
    assert est.warning is not None and "exceeds" in est.warning


def test_the_over_budget_warning_names_what_a_run_obeys() -> None:
    """No run stops at `max_ideas` or `max_matches_per_idea`, so lowering them only
    lowers the estimate: the warning must not send the user to them."""
    cfg = Config()
    cfg.run.budget_usd = 1.0
    warning = estimate(cfg).warning
    assert warning is not None
    assert "--budget-usd" in warning
    assert "max_ideas" not in warning
    assert "max_matches_per_idea" not in warning


def test_estimate_no_warning_when_budget_generous() -> None:
    cfg = Config()
    cfg.run.budget_usd = 9999.0
    est = estimate(cfg)
    assert est.warning is None


def test_estimate_rows_include_all_phases() -> None:
    cfg = Config()
    est = estimate(cfg)
    labels = {r.label for r in est.rows}
    assert {
        "parse_goal", "generation", "reflection.full",
        "ranking_pairwise", "metareview.final",
    } <= labels


def test_estimate_scales_with_max_ideas() -> None:
    cfg = Config()
    small = estimate(cfg, max_ideas=10, max_matches_per_idea=4)
    big = estimate(cfg, max_ideas=100, max_matches_per_idea=12)
    assert big.total_usd > small.total_usd * 5


# ----------------------------- only bill what is scheduled ----------------------------- #


def test_estimate_does_not_bill_verification_reviews() -> None:
    """Nothing schedules a verification review, so the estimate must not charge for one.

    The row used to be 60 calls and about 23% of the default estimate, for work
    `Supervisor._apply_follow_ups` never enqueues and `ReflectionAgent.execute`
    rejects with NotImplementedError.
    """
    est = estimate(Config())
    assert "reflection.verification" not in {r.label for r in est.rows}


async def _review_kinds_the_supervisor_schedules(conn) -> set[str]:
    """Drive the real follow-up rule for a new hypothesis and read the queue back."""
    now = datetime.now(UTC)
    session = Session(
        id="ses_est", created_at=now, updated_at=now, status="running",
        research_goal="g", research_plan=ResearchPlan(objective="o"),
        config_snapshot={}, budget_tokens=1_000_000, budget_usd=10.0,
    )
    await sess_repo.insert(conn, session)
    spawning_task = Task(
        id="tsk_gen", session_id=session.id, created_at=now,
        agent="generation", action="CreateInitialHypotheses",
    )
    result = TaskResult(kind="hypothesis_created", hypothesis_ids=["hyp_1"])
    await Supervisor(Config())._apply_follow_ups(conn, session, spawning_task, result)

    async with conn.execute(
        "SELECT payload FROM tasks WHERE session_id=? AND agent='reflection'",
        (session.id,),
    ) as cur:
        rows = await cur.fetchall()
    # ReflectionAgent.execute reads a missing "kind" as "full".
    return {json.loads(r["payload"]).get("kind", "full") for r in rows}


async def test_estimate_bills_exactly_the_review_kinds_the_supervisor_schedules(conn) -> None:
    """Cross-check the estimator against the scheduler, not against itself.

    A row for work nobody schedules inflates the pre-flight number; a scheduled
    kind with no row understates it. Either way this fails and says which.
    """
    scheduled = await _review_kinds_the_supervisor_schedules(conn)
    assert scheduled, "the supervisor scheduled no review for a new hypothesis"

    billed = {
        r.label.split(".", 1)[1]
        for r in estimate(Config()).rows
        if r.label.startswith("reflection.")
    }
    assert billed == scheduled, (
        f"estimate bills review kinds {sorted(billed)} but the supervisor "
        f"schedules {sorted(scheduled)}"
    )
