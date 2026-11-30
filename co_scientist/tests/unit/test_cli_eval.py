"""`co-scientist eval`: which agents it accepts, and what it needs before it runs.

These drive the real Typer app the way a user types it. Config is injected so
nothing reads the developer's own config files, and logging setup is stubbed
because it would rebind structlog to the runner's soon-closed stdout.
"""

from __future__ import annotations

import json
from collections.abc import Callable

import pytest
from typer.testing import CliRunner, Result

from co_scientist.cli import app
from co_scientist.config import Config

Invoke = Callable[..., Result]


@pytest.fixture
def cli(monkeypatch: pytest.MonkeyPatch, tmp_cfg: Config) -> Invoke:
    monkeypatch.setenv("COLUMNS", "200")
    monkeypatch.setattr("co_scientist.cli.setup_logging", lambda level="INFO": None)
    monkeypatch.setattr("co_scientist.cli.load_config", lambda extra=None: tmp_cfg)
    runner = CliRunner()
    return lambda *args: runner.invoke(app, list(args))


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
