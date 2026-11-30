"""An evolution task creates one hypothesis per strategy, and never takes a session past `max_ideas`."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any
from unittest.mock import MagicMock

import pytest

from co_scientist import ids
from co_scientist.agents.base import AgentDeps
from co_scientist.agents.evolution import EvolutionAgent
from co_scientist.config import Config
from co_scientist.models import Hypothesis, ResearchPlan, Session, Task, TaskResult
from co_scientist.storage.repos import hypotheses as hyp_repo
from co_scientist.storage.repos import sessions as sess_repo

SID = "ses_evo"
STRATEGIES = ["combine", "simplify", "out_of_box"]


def _now() -> datetime:
    return datetime.now(UTC)


async def _session_holding(conn, n: int) -> None:
    await sess_repo.insert(conn, Session(
        id=SID, created_at=_now(), updated_at=_now(), status="running",
        research_goal="goal", research_plan=ResearchPlan(objective="x"),
        config_snapshot={}, budget_tokens=1_000_000, budget_usd=100.0,
    ))
    for i in range(n):
        hid = ids.hypothesis_id(SID, "generation/literature", f"h{i}")
        await hyp_repo.insert(conn, Hypothesis(
            id=hid, session_id=SID, created_at=_now(), created_by="generation",
            strategy="literature", title="t", summary="s", full_text="f",
            artifact_path=f"a/{hid}.json", state="reviewed",
        ))
        await hyp_repo.init_tournament(conn, hid, initial_elo=1200 + i)


@pytest.fixture
def ran(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """The strategies an evolution task ran. Each stands in for a model call."""
    strategies: list[str] = []

    async def evolve_one(self: EvolutionAgent, session: Any, top: Any, *, strategy: str) -> str:
        strategies.append(strategy)
        return f"hyp_{strategy}"

    monkeypatch.setattr(EvolutionAgent, "_evolve_one", evolve_one)
    return strategies


async def _evolve(tmp_cfg: Config, conn) -> TaskResult:
    agent = EvolutionAgent(AgentDeps(cfg=tmp_cfg, db=conn, llm=MagicMock(), tools=MagicMock()))
    return await agent.execute(Task(
        id=ids.task_id(), session_id=SID, created_at=_now(),
        agent="evolution", action="EvolveTopHypotheses",
        payload={"strategies": STRATEGIES, "top_k": 5},
        priority=140, status="pending", idempotency_key="evo",
    ))


async def test_an_evolution_task_runs_every_strategy_while_there_is_room(
    tmp_cfg: Config, conn, ran: list[str]
) -> None:
    tmp_cfg.run.max_ideas = 6
    await _session_holding(conn, 3)

    result = await _evolve(tmp_cfg, conn)

    assert ran == STRATEGIES
    assert result.kind == "hypothesis_created"
    assert len(result.hypothesis_ids) == 3


async def test_an_evolution_task_runs_only_as_many_strategies_as_there_is_room_for(
    tmp_cfg: Config, conn, ran: list[str]
) -> None:
    tmp_cfg.run.max_ideas = 5
    await _session_holding(conn, 3)

    result = await _evolve(tmp_cfg, conn)

    assert ran == STRATEGIES[:2], "the session holds three and may hold five"
    assert len(result.hypothesis_ids) == 2


async def test_an_evolution_task_creates_nothing_once_the_session_holds_max_ideas(
    tmp_cfg: Config, conn, ran: list[str]
) -> None:
    tmp_cfg.run.max_ideas = 3
    await _session_holding(conn, 3)

    result = await _evolve(tmp_cfg, conn)

    assert ran == []
    assert result.kind == "noop"
    assert result.extra == {"reason": "max_ideas reached"}
