"""`co-scientist bench`: what it checks before it spends money, and how it reports.

The real Typer app is driven the way a user types it, with `run_bench` replaced
by a stub (the runner has its own tests in test_bench.py).
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any
from unittest.mock import AsyncMock

import pytest
from typer.testing import Result

from co_scientist.bench.runner import BenchOutcome
from co_scientist.config import Config
from co_scientist.llm.provider import BackendStatus

Invoke = Callable[..., Result]

CANDIDATES = ("-c", "a=openrouter:openai/gpt-5", "-c", "b=openrouter:google/gemini-2.5-pro")


def _row(label: str, **overrides: Any) -> dict[str, Any]:
    row: dict[str, Any] = {
        "label": label, "mode": "pipeline", "model": f"model-{label}",
        "n_hypotheses": 1, "wins": 1, "losses": 0, "mean_elo": 1216.0,
        "cost_usd": 0.01, "mean_latency_ms": 900, "error": None,
    }
    return row | overrides


def _outcome(*rows: dict[str, Any]) -> BenchOutcome:
    return BenchOutcome(
        bench_id="bnc_test", candidates=list(rows or (_row("a"), _row("b"))),
        matches_played=2, total_cost_usd=0.02, artifact_path="artifacts/x/bench/bnc_test.json",
    )


@pytest.fixture
def run_bench(monkeypatch: pytest.MonkeyPatch) -> AsyncMock:
    stub = AsyncMock(return_value=_outcome())
    monkeypatch.setattr("co_scientist.bench.run_bench", stub)
    return stub


def _ready(backend: str) -> BackendStatus:
    return BackendStatus(
        backend=backend, binary="", binary_path=None, version=None,
        authenticated=True, detail="ok",
    )


# --------------------------------------------------------------------------- #
# Preflight: every backend the bench touches, before anything is paid for.


def test_bench_refuses_to_start_when_a_candidate_backend_is_not_ready(
    cli: Invoke, keyless: Config, run_bench: AsyncMock
) -> None:
    """Without this, every generation call is made with a dead key and fails."""
    result = cli("bench", "G", *CANDIDATES, "--judge", "openrouter:openai/gpt-5")

    assert result.exit_code == 1
    assert "Backend openrouter is not ready" in result.output
    assert "OPENROUTER_API_KEY" in result.output
    run_bench.assert_not_called()


def test_bench_checks_every_distinct_candidate_backend(
    cli: Invoke, keyless: Config, run_bench: AsyncMock
) -> None:
    """The base config's backend being ready says nothing about a candidate's."""
    keyless.secrets.OPENROUTER_API_KEY = "sk-or-fake"

    result = cli(
        "bench", "G", "-c", "a=openrouter:openai/gpt-5", "-c", "b=groq:llama-3.3-70b",
        "--judge", "openrouter:openai/gpt-5",
    )

    assert result.exit_code == 1
    assert "Backend groq is not ready" in result.output
    assert "GROQ_API_KEY" in result.output
    run_bench.assert_not_called()


def test_bench_checks_the_judge_backend(
    cli: Invoke, keyless: Config, run_bench: AsyncMock
) -> None:
    keyless.secrets.OPENROUTER_API_KEY = "sk-or-fake"

    result = cli("bench", "G", *CANDIDATES, "--judge", "groq:llama-3.3-70b")

    assert result.exit_code == 1
    assert "Backend groq is not ready" in result.output
    run_bench.assert_not_called()


def test_bench_checks_each_backend_once_and_skips_an_unused_judge(
    cli: Invoke, keyless: Config, run_bench: AsyncMock, monkeypatch: pytest.MonkeyPatch
) -> None:
    checked: list[str] = []

    def fake_check(cfg: Config) -> BackendStatus:
        checked.append(cfg.llm.provider)
        return _ready(cfg.llm.provider)

    monkeypatch.setattr("co_scientist.llm.provider.check_backend", fake_check)

    result = cli(
        "bench", "G", "-c", "a=openrouter:x", "-c", "b=openrouter:y", "-c", "c=groq:z",
        "--judge", "mistral:j",
    )
    assert result.exit_code == 0
    assert sorted(checked) == ["groq", "mistral", "openrouter"]

    # With no matches there is no judge call, so its backend is not needed.
    checked.clear()
    result = cli("bench", "G", "-c", "a=openrouter:x", "--matches", "0", "--judge", "mistral:j")
    assert result.exit_code == 0
    assert checked == ["openrouter"]
    assert run_bench.await_count == 2


def test_bench_does_not_touch_the_configured_backend_when_probing_candidates(
    cli: Invoke, keyless: Config, run_bench: AsyncMock, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        "co_scientist.llm.provider.check_backend", lambda cfg: _ready(cfg.llm.provider)
    )
    assert keyless.llm.provider == "openrouter"

    result = cli("bench", "G", "-c", "a=groq:x", "-c", "b=groq:y", "--judge", "groq:j")

    assert result.exit_code == 0
    assert keyless.llm.provider == "openrouter"
    # ...and the run gets the config it was given, unprobed.
    assert run_bench.await_args.args[0].llm.provider == "openrouter"
