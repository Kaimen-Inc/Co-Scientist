"""A config file that cannot mean what it says is an error, not a silent default.

A misspelled `budjet_usd` used to be dropped, so the run went ahead with the
default budget; a wrong type surfaced as a pydantic traceback; and a misspelled
provider quietly became a different vendor's bill.
"""

from __future__ import annotations

import tomllib
from pathlib import Path

import pytest
from pydantic import BaseModel, ValidationError
from typer.testing import CliRunner

from co_scientist.cli import app
from co_scientist.config import (
    RESOURCES_DIR,
    BudgetSharesCfg,
    Config,
    ConfigError,
    ThinkingCfg,
    load_config,
)


def _overlay(tmp_path: Path, text: str) -> Path:
    path = tmp_path / "overlay.toml"
    path.write_text(text, encoding="utf-8")
    return path


def test_a_misspelled_setting_names_the_file_the_key_and_the_likely_fix(tmp_path: Path) -> None:
    overlay = _overlay(tmp_path, "[run]\nbudjet_usd = 5\n")

    with pytest.raises(ConfigError) as caught:
        load_config(overlay)

    message = str(caught.value)
    assert str(overlay) in message
    assert "run.budjet_usd" in message
    assert "unknown setting" in message
    assert "did you mean `budget_usd`?" in message


def test_a_misspelled_section_is_caught_too(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match=r"runn: unknown setting"):
        load_config(_overlay(tmp_path, "[runn]\nbudget_usd = 5\n"))


def test_a_value_of_the_wrong_type_is_a_config_error(tmp_path: Path) -> None:
    overlay = _overlay(tmp_path, '[run]\nbudget_usd = "lots"\n')

    with pytest.raises(ConfigError) as caught:
        load_config(overlay)

    assert str(overlay) in str(caught.value)
    assert "run.budget_usd" in str(caught.value)


def test_every_problem_is_reported_not_just_the_first(tmp_path: Path) -> None:
    overlay = _overlay(tmp_path, '[run]\nbudjet_usd = 5\nconcurency = 2\n')

    with pytest.raises(ConfigError) as caught:
        load_config(overlay)

    assert "run.budjet_usd" in str(caught.value)
    assert "run.concurency" in str(caught.value)


def test_the_file_with_the_problem_is_the_one_named(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The cwd file is fine; the extra file is not."""
    monkeypatch.chdir(tmp_path)
    (tmp_path / "co-scientist.toml").write_text("[run]\nbudget_usd = 3\n", encoding="utf-8")
    extra = _overlay(tmp_path, "[llm]\nprovidr = 'openai'\n")

    with pytest.raises(ConfigError) as caught:
        load_config(extra)

    assert str(extra) in str(caught.value)
    assert "co-scientist.toml: " not in str(caught.value).replace(str(extra), "")


def test_an_unknown_provider_lists_the_ones_that_exist(tmp_path: Path) -> None:
    with pytest.raises(ConfigError) as caught:
        load_config(_overlay(tmp_path, '[llm]\nprovider = "antropic"\n'))

    message = str(caught.value)
    assert "llm.provider" in message
    assert "'antropic'" in message
    assert "anthropic" in message
    assert "claude_cli" in message


def test_a_provider_name_is_normalised(tmp_path: Path) -> None:
    cfg = load_config(_overlay(tmp_path, '[llm]\nprovider = " OpenAI "\n'))

    assert cfg.llm.provider == "openai"


def test_a_blank_provider_still_means_the_default(tmp_path: Path) -> None:
    cfg = load_config(_overlay(tmp_path, '[llm]\nprovider = ""\n'))

    assert cfg.llm.provider == ""


def test_valid_overrides_still_apply(tmp_path: Path) -> None:
    cfg = load_config(_overlay(tmp_path, "[run]\nbudget_usd = 7.5\n\n[llm.claude_cli]\nbinary = 'c'\n"))

    assert cfg.run.budget_usd == 7.5
    assert cfg.llm.claude_cli.binary == "c"


# A count or a duration of 0 stops the run before it starts (`concurrency`), makes
# every call time out at once (`tool_timeout_seconds`), or divides by zero
# (`full_recluster_every_matches`, used as `matches % n` after the first match).
_MUST_BE_POSITIVE = (
    "run.concurrency",
    "run.max_ideas",
    "run.max_matches_per_idea",
    "run.wall_clock_seconds",
    "run.budget_tokens",
    "embeddings.dim",
    "vectors.full_recluster_every_matches",
    "ranking.k_factor_new",
    "ranking.k_factor_warm",
    "termination.elo_stability_k",
    "termination.elo_stability_n",
    "termination.match_snapshot_every",
    "evolution.top_k",
    "tool_loop.generation_max_iters",
    "tool_loop.reflection_max_iters",
    "tool_loop.evolution_max_iters",
    "tool_loop.parallel_cap",
    "tool_loop.tool_timeout_seconds",
    "retry.max_attempts_429",
    "retry.max_attempts_529",
    "retry.max_attempts_5xx",
    "retry.max_attempts_timeout",
    "lease.default_seconds",
    "lease.max_attempts",
    "web_search.max_results",
    "web_fetch.max_bytes",
    "web_fetch.timeout_seconds",
    "llm.claude_cli.timeout_seconds",
    "llm.claude_cli.max_parallel",
    "llm.codex_cli.timeout_seconds",
    "llm.codex_cli.max_parallel",
)

# Where 0 is a real setting ("off", "no wait") but a negative number is not.
_MUST_NOT_BE_NEGATIVE = (
    "ranking.debate_when_matches_lt",
    "ranking.debate_when_elo_delta_lt",
    "termination.min_ideas_before_stable",
    "termination.min_matches_before_stable",
    "evolution.min_mature",
    "retry.base_ms",
    "retry.cap_ms",
    *(f"thinking.{name}" for name in ThinkingCfg.model_fields),
)

_BAD_FLOATS = [
    ("run.budget_usd", "nan"),
    ("run.budget_usd", "inf"),
    ("run.budget_usd", "-5.0"),
    ("run.budget_usd", "0.0"),
    ("termination.elo_stability_eps", "nan"),
    ("termination.elo_stability_eps", "inf"),
    ("termination.elo_stability_eps", "-1.0"),
    ("vectors.dedup_cosine_threshold", "nan"),
    ("vectors.dedup_cosine_threshold", "0.0"),
    ("vectors.dedup_cosine_threshold", "1.5"),
    ("vectors.cluster_threshold", "nan"),
    ("vectors.cluster_threshold", "inf"),
    ("vectors.cluster_threshold", "-0.1"),
    ("ranking.p_new", "nan"),
    ("ranking.p_new", "-0.1"),
    ("ranking.p_new", "1.5"),
    ("ranking.p_close", "nan"),
    ("ranking.p_close", "-0.1"),
    ("ranking.p_close", "1.5"),
    ("web_ui.port", "0"),
    ("web_ui.port", "65536"),
    *(
        (f"budget_shares.{name}", value)
        for name in BudgetSharesCfg.model_fields
        for value in ("nan", "-0.1", "1.5")
    ),
]


def _assert_rejected(tmp_path: Path, dotted: str, value: str) -> None:
    section, key = dotted.rsplit(".", 1)
    overlay = _overlay(tmp_path, f"[{section}]\n{key} = {value}\n")

    with pytest.raises(ConfigError) as caught:
        load_config(overlay)

    assert str(overlay) in str(caught.value)
    assert dotted in str(caught.value)


@pytest.mark.parametrize("dotted", _MUST_BE_POSITIVE)
def test_a_count_or_duration_of_zero_is_rejected(tmp_path: Path, dotted: str) -> None:
    _assert_rejected(tmp_path, dotted, "0")


@pytest.mark.parametrize("dotted", [*_MUST_BE_POSITIVE, *_MUST_NOT_BE_NEGATIVE])
def test_a_negative_count_or_duration_is_rejected(tmp_path: Path, dotted: str) -> None:
    _assert_rejected(tmp_path, dotted, "-1")


@pytest.mark.parametrize(("dotted", "value"), _BAD_FLOATS)
def test_a_float_that_makes_every_comparison_false_or_is_out_of_range_is_rejected(
    tmp_path: Path, dotted: str, value: str
) -> None:
    """`nan` as the budget never refuses a call: `used + est > nan` is False."""
    _assert_rejected(tmp_path, dotted, value)


@pytest.mark.parametrize(
    ("dotted", "value"),
    [
        ("run.budget_usd", "0.01"),
        ("run.concurrency", "1"),
        ("termination.min_ideas_before_stable", "0"),
        ("termination.elo_stability_eps", "0.0"),
        ("thinking.generation_literature", "0"),
        ("retry.base_ms", "0"),
        ("evolution.min_mature", "0"),
        ("ranking.debate_when_matches_lt", "0"),
        ("ranking.p_new", "0.0"),
        ("ranking.p_new", "1.0"),
        ("vectors.dedup_cosine_threshold", "1.0"),
        ("web_ui.port", "1"),
        ("web_ui.port", "65535"),
    ],
)
def test_the_limit_itself_is_allowed(tmp_path: Path, dotted: str, value: str) -> None:
    section, key = dotted.rsplit(".", 1)

    cfg = load_config(_overlay(tmp_path, f"[{section}]\n{key} = {value}\n"))

    assert getattr(getattr(cfg, section), key) == tomllib.loads(f"v = {value}")["v"]


def test_every_problem_in_one_file_is_reported_with_its_bound(tmp_path: Path) -> None:
    overlay = _overlay(tmp_path, "[run]\nbudget_usd = nan\nconcurrency = 0\n")

    with pytest.raises(ConfigError) as caught:
        load_config(overlay)

    message = str(caught.value)
    assert "run.budget_usd: Input should be a finite number" in message
    assert "run.concurrency: Input should be greater than 0" in message


@pytest.mark.parametrize(
    "path", sorted(RESOURCES_DIR.rglob("*.toml")), ids=lambda path: path.name
)
def test_every_shipped_toml_loads_as_a_config(path: Path) -> None:
    """A shipped example must satisfy every rule above, or a fresh install fails to start."""
    load_config(path)


def _sections() -> list[tuple[str, type[BaseModel]]]:
    found = []
    for name, field in Config.model_fields.items():
        model = field.annotation
        if name != "secrets" and isinstance(model, type) and issubclass(model, BaseModel):
            found.append((name, model))
    return found


@pytest.mark.parametrize(("name", "model"), _sections(), ids=[n for n, _ in _sections()])
def test_every_section_rejects_a_key_it_does_not_declare(name: str, model: type[BaseModel]) -> None:
    """Fails for a new section declared with `BaseModel` instead of the strict base."""
    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        model(not_a_setting=1)


def test_the_cli_reports_a_bad_config_without_a_traceback(tmp_path: Path) -> None:
    overlay = _overlay(tmp_path, "[run]\nbudjet_usd = 5\n")

    result = CliRunner().invoke(app, ["--config", str(overlay), "version"])

    assert result.exit_code == 2
    assert "run.budjet_usd" in result.output
    assert "Traceback" not in result.output
    assert isinstance(result.exception, SystemExit)
