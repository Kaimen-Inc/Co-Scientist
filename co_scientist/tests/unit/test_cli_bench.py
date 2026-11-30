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
        "cost_usd": 0.01, "mean_latency_ms": 900, "n_errors": 0, "error": None,
    }
    return row | overrides


def _outcome(*rows: dict[str, Any], **overrides: Any) -> BenchOutcome:
    fields: dict[str, Any] = {
        "bench_id": "bnc_test", "candidates": list(rows or (_row("a"), _row("b"))),
        "matches_played": 2, "total_cost_usd": 0.02,
        "artifact_path": "artifacts/x/bench/bnc_test.json",
        "matches_requested": True,                 # a bench is a tournament unless `--matches 0`
    }
    return BenchOutcome(**(fields | overrides))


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


# --------------------------------------------------------------------------- #
# Preflight: input the bench cannot run with is refused with exit 2, before any
# backend is probed or any money is spent.


def test_bench_rejects_an_unknown_candidate_backend(
    cli: Invoke, keyless: Config, run_bench: AsyncMock
) -> None:
    """`check_backend` maps an unknown name to openrouter, so a typo used to run there."""
    keyless.secrets.OPENROUTER_API_KEY = "sk-or-fake"

    result = cli(
        "bench", "G", "-c", "a=openrouter:openai/gpt-5", "-c", "b=claude_clii:opus",
        "--judge", "openrouter:openai/gpt-5",
    )

    assert result.exit_code == 2
    assert "claude_clii" in result.output
    assert "for candidate b" in result.output
    assert "claude_cli" in result.output              # the known names are listed
    run_bench.assert_not_called()


def test_bench_rejects_an_unknown_judge_backend(
    cli: Invoke, keyless: Config, run_bench: AsyncMock
) -> None:
    keyless.secrets.OPENROUTER_API_KEY = "sk-or-fake"

    result = cli("bench", "G", *CANDIDATES, "--judge", "typo:x")

    assert result.exit_code == 2
    assert "typo" in result.output
    assert "for the judge" in result.output
    run_bench.assert_not_called()


def test_bench_accepts_a_backend_name_in_any_case(
    cli: Invoke, keyless: Config, run_bench: AsyncMock, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`get_provider` and `check_backend` are case-insensitive, so the bench is too."""
    monkeypatch.setattr(
        "co_scientist.llm.provider.check_backend", lambda cfg: _ready(cfg.llm.provider)
    )

    result = cli("bench", "G", "-c", "a=OpenRouter:x", "-c", "b=Groq:y", "--judge", "GROQ:j")

    assert result.exit_code == 0
    assert run_bench.await_args is not None
    assert [c.provider for c in run_bench.await_args.kwargs["candidates"]] == ["openrouter", "groq"]
    assert run_bench.await_args.kwargs["judge_provider"] == "groq"


def test_not_ready_message_names_the_candidates_and_the_judge_that_need_the_backend(
    cli: Invoke, keyless: Config, run_bench: AsyncMock
) -> None:
    keyless.secrets.OPENROUTER_API_KEY = "sk-or-fake"

    result = cli("bench", "G", *CANDIDATES, "--judge", "groq:llama-3.3-70b")
    assert result.exit_code == 1
    assert "Backend groq is not ready (used by the judge)" in result.output

    result = cli(
        "bench", "G", "-c", "a=openrouter:x", "-c", "b=groq:y", "-c", "c=groq:z",
        "--judge", "openrouter:j",
    )
    assert result.exit_code == 1
    assert "Backend groq is not ready (used by candidate b, candidate c)" in result.output
    run_bench.assert_not_called()


def test_bench_unknown_preset_lists_the_available_ones(
    cli: Invoke, keyless: Config, run_bench: AsyncMock
) -> None:
    result = cli("bench", "G", "--preset", "totally-made-up")

    assert result.exit_code == 2
    assert isinstance(result.exception, SystemExit)     # not a KeyError traceback
    assert "totally-made-up" in result.output
    assert "claude-aml" in result.output
    run_bench.assert_not_called()


def test_bench_with_one_candidate_and_matches_is_refused_before_any_probe(
    cli: Invoke, keyless: Config, run_bench: AsyncMock
) -> None:
    """run_bench raised ValueError for this, after the backend probe, as a traceback."""
    keyless.secrets.OPENROUTER_API_KEY = "sk-or-fake"

    result = cli("bench", "G", "-c", "a=openrouter:x", "--judge", "openrouter:j")

    assert result.exit_code == 2
    assert isinstance(result.exception, SystemExit)
    assert "at least two candidates" in result.output
    assert "--matches 0" in result.output
    run_bench.assert_not_called()


def test_bench_with_one_candidate_and_no_matches_is_fine(
    cli: Invoke, keyless: Config, run_bench: AsyncMock
) -> None:
    keyless.secrets.OPENROUTER_API_KEY = "sk-or-fake"

    result = cli("bench", "G", "-c", "a=openrouter:x", "--matches", "0")

    assert result.exit_code == 0
    run_bench.assert_awaited_once()


def _failed(label: str, error: str) -> dict[str, Any]:
    return _row(
        label, n_hypotheses=0, wins=0, losses=0, mean_elo=None, cost_usd=0.0,
        mean_latency_ms=None, n_errors=2, error=error,
    )


# --------------------------------------------------------------------------- #
# Reporting: a bench that produced nothing must not look like a result.


def test_bench_exits_nonzero_when_no_candidate_produced_a_hypothesis(
    cli: Invoke, keyless: Config, run_bench: AsyncMock
) -> None:
    """Every generation raising 401 used to print a table of zeros and exit 0."""
    keyless.secrets.OPENROUTER_API_KEY = "sk-or-fake"
    run_bench.return_value = _outcome(
        _failed("a", "401 Unauthorized: invalid API key"),
        _failed("b", "401 Unauthorized: invalid API key"),
    )

    result = cli("bench", "G", *CANDIDATES, "--judge", "openrouter:openai/gpt-5")

    assert result.exit_code == 1
    assert "No candidate produced a hypothesis" in result.output
    # The evidence is still on screen: what failed, how often, and where it was saved.
    assert "401 Unauthorized: invalid API key" in result.output
    assert "bnc_test" in result.output
    assert "bnc_test.json" in result.output


def test_bench_shows_errors_but_succeeds_when_only_some_candidates_failed(
    cli: Invoke, keyless: Config, run_bench: AsyncMock
) -> None:
    """Two candidates were compared, so a third that failed does not undo that."""
    keyless.secrets.OPENROUTER_API_KEY = "sk-or-fake"
    run_bench.return_value = _outcome(_row("a"), _row("b"), _failed("c", "429 rate limited"))

    result = cli("bench", "G", *CANDIDATES, "--judge", "openrouter:openai/gpt-5")

    assert result.exit_code == 0
    assert "  c: 2 failed, last error: 429 rate limited" in result.output
    assert "  a: " not in result.output         # the healthy candidates get no note
    assert "No candidate produced" not in result.output


def test_bench_exits_nonzero_when_only_one_candidate_produced_a_hypothesis(
    cli: Invoke, keyless: Config, run_bench: AsyncMock
) -> None:
    """No pair has two hypotheses to judge, so no match is played, the judge is never
    asked, and a table of one candidate with exit 0 reads as a result."""
    keyless.secrets.OPENROUTER_API_KEY = "sk-or-fake"
    run_bench.return_value = _outcome(
        _row("a"), _failed("b", "429 rate limited"), matches_played=0
    )

    result = cli("bench", "G", *CANDIDATES, "--judge", "openrouter:openai/gpt-5")

    assert result.exit_code == 1
    assert "b produced no hypothesis" in result.output
    assert "a produced no hypothesis" not in result.output
    assert "The judge gave no valid verdict" not in result.output     # it was not blamed
    # The evidence is still on screen: what failed, and where it was saved.
    assert "  b: 2 failed, last error: 429 rate limited" in result.output
    assert "bnc_test.json" in result.output


def test_bench_that_only_generates_succeeds_with_no_match_played(
    cli: Invoke, keyless: Config, run_bench: AsyncMock
) -> None:
    keyless.secrets.OPENROUTER_API_KEY = "sk-or-fake"
    run_bench.return_value = _outcome(matches_played=0, matches_requested=False)

    result = cli("bench", "G", *CANDIDATES, "--matches", "0")

    assert result.exit_code == 0
    assert "produced no hypothesis" not in result.output


def test_bench_error_text_is_printed_literally_not_as_markup(
    cli: Invoke, keyless: Config, run_bench: AsyncMock
) -> None:
    """Error text often carries brackets; Rich would swallow `[red]` as a style."""
    keyless.secrets.OPENROUTER_API_KEY = "sk-or-fake"
    run_bench.return_value = _outcome(_row("a"), _failed("b", "bad request [red] in body"))

    result = cli("bench", "G", *CANDIDATES, "--judge", "openrouter:openai/gpt-5")

    assert "bad request [red] in body" in result.output


def test_bench_exits_nonzero_when_the_judge_failed_every_match(
    cli: Invoke, keyless: Config, run_bench: AsyncMock
) -> None:
    """A table of untouched Elo ratings and exit 0 is not a comparison."""
    keyless.secrets.OPENROUTER_API_KEY = "sk-or-fake"
    run_bench.return_value = _outcome(
        matches_played=0, match_failures=2,
        last_match_error="401 Unauthorized: invalid judge key",
    )

    result = cli("bench", "G", *CANDIDATES, "--judge", "openrouter:openai/gpt-5")

    assert result.exit_code == 1
    assert "judge: 2 failed, last error: 401 Unauthorized: invalid judge key" in result.output
    assert "The judge gave no valid verdict on any match (2 failed, 0 invalid)" in result.output
    assert "2 judge calls failed" in result.output          # in the table title
    assert "bnc_test.json" in result.output                 # the evidence is still on screen


def test_bench_shows_judge_failures_but_succeeds_when_some_matches_were_judged(
    cli: Invoke, keyless: Config, run_bench: AsyncMock
) -> None:
    keyless.secrets.OPENROUTER_API_KEY = "sk-or-fake"
    run_bench.return_value = _outcome(
        matches_played=1, match_failures=1, last_match_error="429 rate limited [red]",
    )

    result = cli("bench", "G", *CANDIDATES, "--judge", "openrouter:openai/gpt-5")

    assert result.exit_code == 0
    assert "judge: 1 failed, last error: 429 rate limited [red]" in result.output
    assert "1 judge call failed" in result.output
    assert "The judge gave no valid verdict" not in result.output


def test_bench_exits_nonzero_when_the_judge_named_no_winner_on_any_match(
    cli: Invoke, keyless: Config, run_bench: AsyncMock
) -> None:
    """Every verdict invalid moves no Elo: a table of starting ratings, and it used to exit 0."""
    keyless.secrets.OPENROUTER_API_KEY = "sk-or-fake"
    run_bench.return_value = _outcome(matches_played=2, invalid_verdicts=2)

    result = cli("bench", "G", *CANDIDATES, "--judge", "openrouter:openai/gpt-5")

    assert result.exit_code == 1
    assert "The judge gave no valid verdict on any match (0 failed, 2 invalid)" in result.output
    assert "2 invalid verdicts" in result.output            # in the table title
    assert "judge: " not in result.output                   # no failed call, so no error note
    assert "bnc_test.json" in result.output                 # the evidence is still on screen


def test_bench_exits_nonzero_when_every_judge_call_raised_or_named_no_winner(
    cli: Invoke, keyless: Config, run_bench: AsyncMock
) -> None:
    keyless.secrets.OPENROUTER_API_KEY = "sk-or-fake"
    run_bench.return_value = _outcome(
        matches_played=1, invalid_verdicts=1, match_failures=1, last_match_error="503 overloaded",
    )

    result = cli("bench", "G", *CANDIDATES, "--judge", "openrouter:openai/gpt-5")

    assert result.exit_code == 1
    assert "The judge gave no valid verdict on any match (1 failed, 1 invalid)" in result.output
    assert "1 invalid verdict, 1 judge call failed" in result.output
    assert "judge: 1 failed, last error: 503 overloaded" in result.output


def test_bench_shows_invalid_verdicts_but_succeeds_when_some_verdicts_were_valid(
    cli: Invoke, keyless: Config, run_bench: AsyncMock
) -> None:
    keyless.secrets.OPENROUTER_API_KEY = "sk-or-fake"
    run_bench.return_value = _outcome(matches_played=3, invalid_verdicts=1)

    result = cli("bench", "G", *CANDIDATES, "--judge", "openrouter:openai/gpt-5")

    assert result.exit_code == 0
    assert "3 matches (1 invalid verdict)" in result.output
    assert "The judge gave no valid verdict" not in result.output


def test_bench_prints_the_artifact_path_and_gold_hits_verbatim(
    cli: Invoke, keyless: Config, run_bench: AsyncMock
) -> None:
    """`[/old]` is a closing tag with nothing to close: Rich raised MarkupError, after the money was spent."""
    keyless.secrets.OPENROUTER_API_KEY = "sk-or-fake"
    run_bench.return_value = _outcome(
        _row("a", gold_hits=2, gold_hit_names=["drug [gene]", "array[/old]"]),
        _row("b"),
        artifact_path="artifacts/data[gene]/array[/old]/bench/bnc_test.json",
    )

    result = cli(
        "bench", "G", *CANDIDATES, "--judge", "openrouter:openai/gpt-5",
        "--goldset", "aml-repurposing-paper-5",
    )

    assert result.exit_code == 0, result.output
    assert "Artifact: artifacts/data[gene]/array[/old]/bench/bnc_test.json" in result.output
    assert "a surfaced: drug [gene], array[/old]" in result.output


def test_bench_without_errors_prints_no_error_notes(
    cli: Invoke, keyless: Config, run_bench: AsyncMock
) -> None:
    keyless.secrets.OPENROUTER_API_KEY = "sk-or-fake"
    run_bench.return_value = _outcome(_row("a"), _row("b"))

    result = cli("bench", "G", *CANDIDATES, "--judge", "openrouter:openai/gpt-5")

    assert result.exit_code == 0
    assert "failed" not in result.output
    assert "last error" not in result.output
    assert "invalid" not in result.output
    assert "judge" not in result.output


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
    assert run_bench.await_args is not None
    assert run_bench.await_args.args[0].llm.provider == "openrouter"
