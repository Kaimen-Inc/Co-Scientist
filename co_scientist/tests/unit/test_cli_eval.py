"""`co-scientist eval`: which agents it accepts, and what it needs before it runs.

These drive the real Typer app the way a user types it. Config is injected so
nothing reads the developer's own config files, and logging setup is stubbed so
these tests leave the process's logging alone.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from unittest.mock import AsyncMock

import pytest
from typer.testing import Result

from co_scientist.config import Config
from co_scientist.tests.fakes.stub_provider import FailsOnFirstCall, StubProvider

Invoke = Callable[..., Result]

_RANKING_SCORES = {
    "scores": [
        {"name": "verdict_clarity", "score": 4, "rationale": "r"},
        {"name": "reasoning_quality", "score": 4, "rationale": "r"},
        {"name": "order_independence", "score": 4, "rationale": "r"},
    ],
}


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
    ran = AsyncMock(return_value={"agent": "generation", "n_fixtures": 1, "n_scored": 1})
    monkeypatch.setattr("co_scientist.cli.run_agent", ran)

    result = cli("eval", "generation")

    assert result.exit_code == 0
    ran.assert_awaited_once()


def test_eval_offline_needs_no_backend(cli: Invoke, keyless: Config) -> None:
    """Offline mode makes no judge call, so a missing key must not block it."""
    result = cli("eval", "ranking", "--offline")

    assert result.exit_code == 0
    assert json.loads(result.output)["agent"] == "ranking"


# --------------------------------------------------------------------------- #
# A run in which the judge scored nothing measured nothing.


def _use_backend(monkeypatch: pytest.MonkeyPatch, backend: object) -> None:
    monkeypatch.setattr(
        "co_scientist.llm.provider.get_provider",
        lambda cfg, *, db, budget, retry_policy=None: backend,
    )


def test_eval_exits_nonzero_when_no_fixture_was_scored(
    cli: Invoke, keyless: Config, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Every judge call failing used to print `weighted: 0.0` per fixture and exit 0."""
    keyless.secrets.OPENROUTER_API_KEY = "sk-or-fake"

    def no_backend(cfg: Config, *, db: object, budget: object, retry_policy: object = None):
        raise RuntimeError("connection refused")

    monkeypatch.setattr("co_scientist.llm.provider.get_provider", no_backend)

    result = cli("eval", "ranking")

    assert result.exit_code == 1
    report = json.loads(result.stdout)             # stdout stays the report, and only that
    assert report["n_scored"] == 0
    assert report["mean_weighted"] is None
    assert all(r["weighted"] is None for r in report["results"])
    assert "judge unavailable: connection refused" in report["results"][0]["notes"]
    assert "No fixture was scored" in result.stderr


def test_eval_succeeds_when_the_judge_scored_some_fixtures(
    cli: Invoke, keyless: Config, monkeypatch: pytest.MonkeyPatch
) -> None:
    keyless.secrets.OPENROUTER_API_KEY = "sk-or-fake"
    _use_backend(monkeypatch, FailsOnFirstCall("api", "record_rubric_score", _RANKING_SCORES))

    result = cli("eval", "ranking")

    assert result.exit_code == 0
    report = json.loads(result.stdout)
    assert report["n_scored"] == 1
    assert report["mean_weighted"] == pytest.approx(0.8)   # the failed call is not a 0.0 in it
    assert result.stderr == ""


def test_eval_survives_a_judge_that_returns_malformed_scores(
    cli: Invoke, keyless: Config, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A KeyError out of the rubric code used to abort the run with a traceback."""
    keyless.secrets.OPENROUTER_API_KEY = "sk-or-fake"
    _use_backend(
        monkeypatch, StubProvider("api", "record_rubric_score", {"scores": [{"score": 4}]})
    )

    result = cli("eval", "ranking")

    assert isinstance(result.exception, SystemExit)
    assert result.exit_code == 1
    report = json.loads(result.stdout)
    assert "judge returned malformed scores" in report["results"][0]["notes"]
