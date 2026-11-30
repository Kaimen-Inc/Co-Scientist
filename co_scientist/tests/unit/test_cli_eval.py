"""`co-scientist eval`: which agents it accepts, and what it needs before it runs.

These drive the real Typer app the way a user types it. Config is injected so
nothing reads the developer's own config files, and logging setup is stubbed
because it would rebind structlog to the runner's soon-closed stdout.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from unittest.mock import AsyncMock

import pytest
from typer.testing import Result

from co_scientist.config import Config

Invoke = Callable[..., Result]


def test_eval_rejects_an_unknown_agent(cli: Invoke) -> None:
    result = cli("eval", "bogus")

    assert result.exit_code != 0
    assert "bogus" in result.output
    # ...and says what would have worked.
    assert "generation" in result.output
    assert "ranking" in result.output


@pytest.mark.parametrize("agent", ["reflection", "overview"])
def test_eval_rejects_an_agent_that_has_a_rubric_but_no_fixtures(
    cli: Invoke, agent: str
) -> None:
    """Both used to be accepted, then report `n_fixtures: 0` and exit 0."""
    result = cli("eval", agent)

    assert result.exit_code != 0
    assert agent in result.output


def test_eval_help_names_only_the_agents_that_have_fixtures(cli: Invoke) -> None:
    result = cli("eval", "--help")

    assert result.exit_code == 0
    assert "generation" in result.output
    assert "ranking" in result.output
    assert "reflection" not in result.output
    assert "overview" not in result.output


def test_eval_offline_runs_an_agent_that_has_fixtures(cli: Invoke) -> None:
    result = cli("eval", "ranking", "--offline")

    assert result.exit_code == 0
    report = json.loads(result.output)
    assert report["agent"] == "ranking"
    assert report["n_fixtures"] >= 1


# --------------------------------------------------------------------------- #
# The judge needs a backend, so `eval` checks for one before it starts.


@pytest.mark.parametrize("args", [("eval", "generation"), ("eval",)])
def test_eval_refuses_to_start_when_the_judge_backend_is_not_ready(
    cli: Invoke, keyless: Config, monkeypatch: pytest.MonkeyPatch, args: tuple[str, ...]
) -> None:
    """Without this, every fixture is judged, fails on the missing key, and is
    reported as a 0.0 score: a full run that measures nothing."""
    ran = AsyncMock()
    monkeypatch.setattr("co_scientist.cli.run_agent", ran)
    monkeypatch.setattr("co_scientist.cli.run_all", ran)

    result = cli(*args)

    assert result.exit_code == 1
    assert "Backend openrouter is not ready" in result.output
    assert "OPENROUTER_API_KEY" in result.output
    ran.assert_not_called()


def test_eval_runs_once_the_judge_backend_is_ready(
    cli: Invoke, keyless: Config, monkeypatch: pytest.MonkeyPatch
) -> None:
    keyless.secrets.OPENROUTER_API_KEY = "sk-or-fake"
    ran = AsyncMock(return_value={"agent": "generation", "n_fixtures": 1})
    monkeypatch.setattr("co_scientist.cli.run_agent", ran)

    result = cli("eval", "generation")

    assert result.exit_code == 0
    ran.assert_awaited_once()


def test_eval_offline_needs_no_backend(cli: Invoke, keyless: Config) -> None:
    """Offline mode makes no judge call, so a missing key must not block it."""
    result = cli("eval", "ranking", "--offline")

    assert result.exit_code == 0
    assert json.loads(result.output)["agent"] == "ranking"
