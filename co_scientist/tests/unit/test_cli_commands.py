"""CLI commands, driven the way a user runs them (through `CliRunner`).

These tests are synchronous on purpose: every command calls `asyncio.run`, which
cannot nest inside a running loop. State is seeded with `asyncio.run` as well.
"""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime
from pathlib import Path

import pytest
from typer.testing import CliRunner

from co_scientist import ids
from co_scientist.cli import app
from co_scientist.config import load_config
from co_scientist.models import Hypothesis, ResearchPlan, Session
from co_scientist.models.session import SessionStatus
from co_scientist.storage import db as db_mod
from co_scientist.storage.repos import hypotheses as hyp_repo
from co_scientist.storage.repos import sessions as sess_repo

runner = CliRunner()


@pytest.fixture
def workspace(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """An isolated data dir plus the overlay file that points the CLI at it.

    HOME and the working directory are moved too, because `load_config` also
    reads `~/.co-scientist/config.toml` and `./co-scientist.toml`.
    """
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    overlay = tmp_path / "overlay.toml"
    overlay.write_text(f'[storage]\ndata_dir = "{tmp_path / "data"}"\n')
    return overlay


def _cli(workspace: Path, *args: str):
    return runner.invoke(app, ["--config", str(workspace), *args])


def _seed_session(workspace: Path, *, status: SessionStatus = "running") -> tuple[str, str]:
    """Create a session and one hypothesis in the workspace; return their ids."""
    cfg = load_config(workspace)

    async def _do() -> tuple[str, str]:
        await db_mod.init_db(cfg)
        conn = await db_mod.connect(cfg)
        try:
            now = datetime.now(UTC)
            await sess_repo.insert(conn, Session(
                id="ses_cli", created_at=now, updated_at=now, status=status,
                research_goal="goal", research_plan=ResearchPlan(objective="x"),
                config_snapshot={}, budget_tokens=1000, budget_usd=1.0,
            ))
            hid = ids.hypothesis_id("ses_cli", "generation/literature", "H.")
            await hyp_repo.insert(conn, Hypothesis(
                id=hid, session_id="ses_cli", created_at=now, created_by="generation",
                strategy="literature", title="t", summary="H.", full_text="H.",
                artifact_path="a", elo=1200.0, matches_played=0, state="in_tournament",
            ))
            return "ses_cli", hid
        finally:
            await conn.close()

    return asyncio.run(_do())


def _hypothesis_state(workspace: Path, hid: str) -> str:
    cfg = load_config(workspace)

    async def _do() -> str:
        conn = await db_mod.connect(cfg)
        try:
            h = await hyp_repo.fetch(conn, hid)
            assert h is not None
            return h.state
        finally:
            await conn.close()

    return asyncio.run(_do())


def test_feedback_with_an_unknown_kind_is_a_usage_error(workspace: Path) -> None:
    """It used to reach the model constructor and print a pydantic traceback."""
    sid, _ = _seed_session(workspace)

    result = _cli(workspace, "feedback", sid, "text", "--kind", "bogus")

    assert result.exit_code == 2
    assert "bogus" in result.output
    assert isinstance(result.exception, SystemExit)


def test_feedback_pin_marks_the_hypothesis_pinned(workspace: Path) -> None:
    sid, hid = _seed_session(workspace)

    result = _cli(workspace, "feedback", sid, "promising", "--kind", "pin", "--target", hid)

    assert result.exit_code == 0, result.output
    assert _hypothesis_state(workspace, hid) == "pinned"
