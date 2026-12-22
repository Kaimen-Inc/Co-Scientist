"""A config file that cannot mean what it says is an error, not a silent default.

A misspelled `budjet_usd` used to be dropped, so the run went ahead with the
default budget; a wrong type surfaced as a pydantic traceback; and a misspelled
provider quietly became a different vendor's bill.
"""

from __future__ import annotations

import itertools
import tomllib
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from pydantic import BaseModel, ValidationError
from typer.testing import CliRunner

from co_scientist.cli import app
from co_scientist.config import (
    _RETIRED,
    RESOURCES_DIR,
    ROUTE_KEYS,
    WALL_CLOCK_CEILING_SECONDS,
    BudgetSharesCfg,
    Config,
    ConfigError,
    ModelsCfg,
    ThinkingCfg,
    load_config,
)
from co_scientist.llm.routing import route, thinking_budget_for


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


def test_a_stability_guard_above_max_ideas_is_refused(tmp_path: Path) -> None:
    """A session holds at most `max_ideas`, so a guard above it never passes and the ranking
    is re-judged until the wall clock ends the run."""
    overlay = _overlay(tmp_path, "[run]\nmax_ideas = 10\n\n[termination]\nmin_ideas_before_stable = 12\n")

    with pytest.raises(ConfigError) as caught:
        load_config(overlay)

    message = str(caught.value)
    assert "min_ideas_before_stable (12) is above run.max_ideas (10)" in message
    assert "Value error" not in message


def test_a_stability_guard_up_to_max_ideas_is_fine(tmp_path: Path) -> None:
    overlay = _overlay(tmp_path, "[run]\nmax_ideas = 10\n\n[termination]\nmin_ideas_before_stable = 10\n")

    assert load_config(overlay).termination.min_ideas_before_stable == 10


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
    ("web_ui.port", "-1"),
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
        ("web_ui.port", "0"),                    # the OS picks a free port, as `serve --port 0`
        ("web_ui.port", "1"),
        ("web_ui.port", "65535"),
        ("run.wall_clock_seconds", str(WALL_CLOCK_CEILING_SECONDS)),
    ],
)
def test_the_limit_itself_is_allowed(tmp_path: Path, dotted: str, value: str) -> None:
    section, key = dotted.rsplit(".", 1)

    cfg = load_config(_overlay(tmp_path, f"[{section}]\n{key} = {value}\n"))

    assert getattr(getattr(cfg, section), key) == tomllib.loads(f"v = {value}")["v"]


@pytest.mark.parametrize("seconds", [WALL_CLOCK_CEILING_SECONDS + 1, 99999999999999])
def test_a_wall_clock_too_long_for_a_deadline_is_rejected(tmp_path: Path, seconds: int) -> None:
    """Past the ceiling `now + timedelta(seconds=...)` overflows where the run sets its
    deadline, and the command ended in a traceback."""
    _assert_rejected(tmp_path, "run.wall_clock_seconds", str(seconds))


def test_the_longest_wall_clock_still_makes_a_deadline() -> None:
    deadline = datetime.now(UTC) + timedelta(seconds=WALL_CLOCK_CEILING_SECONDS)

    assert deadline.year < 9999


@pytest.mark.parametrize("value", ['""', '"   "', '"\\t"'])
def test_a_blank_web_ui_host_is_rejected(tmp_path: Path, value: str) -> None:
    """An empty host is not "unset": handed to the server it binds every interface, and
    the dashboard it serves has no login."""
    _assert_rejected(tmp_path, "web_ui.host", value)


def test_the_whitespace_around_the_web_ui_host_is_not_part_of_it(tmp_path: Path) -> None:
    cfg = load_config(_overlay(tmp_path, '[web_ui]\nhost = " 0.0.0.0 "\n'))

    assert cfg.web_ui.host == "0.0.0.0"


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


@pytest.mark.parametrize(
    ("dotted", "value"),
    [
        ("web_search.provider", "bravo"),
        ("web_search.provider", ""),
        ("embeddings.provider", "voyge"),
        ("embeddings.provider", ""),
    ],
)
def test_a_provider_the_code_does_not_know_is_rejected(
    tmp_path: Path, dotted: str, value: str
) -> None:
    """Both used to load: `bravo` quietly searched with Tavily, and `voyge` made every
    `make_embedder` call raise, which each caller swallowed, so dedup and clustering
    were off for the whole run."""
    _assert_rejected(tmp_path, dotted, f'"{value}"')


def test_a_misspelled_search_provider_lists_the_ones_that_exist(tmp_path: Path) -> None:
    with pytest.raises(ConfigError) as caught:
        load_config(_overlay(tmp_path, '[web_search]\nprovider = "bravo"\n'))

    assert "'keenable'" in str(caught.value)
    assert "'tavily'" in str(caught.value)
    assert "'brave'" in str(caught.value)


@pytest.mark.parametrize(
    ("section", "given", "expected"),
    [
        ("web_search", " Brave ", "brave"),
        ("embeddings", "Voyage", "voyage"),
        ("embeddings", "HASH", "hash"),
    ],
)
def test_a_provider_name_is_lower_cased_as_the_code_that_reads_it_does(
    tmp_path: Path, section: str, given: str, expected: str
) -> None:
    cfg = load_config(_overlay(tmp_path, f'[{section}]\nprovider = "{given}"\n'))

    assert getattr(cfg, section).provider == expected


def test_a_thinking_mode_that_no_agent_routes_by_is_rejected(tmp_path: Path) -> None:
    overlay = _overlay(tmp_path, '[llm.gemini.thinking_by_mode]\n"generation.literture" = "high"\n')

    with pytest.raises(ConfigError) as caught:
        load_config(overlay)

    message = str(caught.value)
    assert str(overlay) in message
    assert "llm.gemini.thinking_by_mode" in message
    assert "'generation.literture'" in message
    assert "generation.literature" in message.replace("'generation.literture'", "")


def test_the_thinking_budget_name_is_not_a_route_key(tmp_path: Path) -> None:
    """`[thinking] metareview_feedback` is routed as `metareview.system`."""
    overlay = _overlay(tmp_path, '[llm.gemini.thinking_by_mode]\n"metareview.feedback" = "high"\n')

    with pytest.raises(ConfigError, match=r"unknown mode 'metareview\.feedback'"):
        load_config(overlay)


def test_every_route_key_is_accepted_as_a_thinking_mode(tmp_path: Path) -> None:
    body = "".join(f'"{key}" = "low"\n' for key in sorted(ROUTE_KEYS))

    cfg = load_config(_overlay(tmp_path, "[llm.gemini.thinking_by_mode]\n" + body))

    assert set(cfg.llm.gemini.thinking_by_mode) == ROUTE_KEYS


def test_the_commented_example_in_the_shipped_config_is_valid(tmp_path: Path) -> None:
    """It is what a user copies, so a renamed mode must not leave it stale."""
    lines = (RESOURCES_DIR / "default.toml").read_text(encoding="utf-8").splitlines()
    start = lines.index("# [llm.gemini.thinking_by_mode]")
    example = [line.removeprefix("# ") for line in itertools.takewhile(lambda x: x.startswith("#"), lines[start:])]

    cfg = load_config(_overlay(tmp_path, "\n".join(example)))

    assert cfg.llm.gemini.thinking_by_mode


def test_every_route_key_is_a_route_the_router_has() -> None:
    """A key that `thinking_by_mode` accepts but `route()` never produces is a setting that does nothing.

    Every model field gets its own name, so a route with an entry of its own comes
    back with that name, and an unknown one falls through to `generation`. That is
    why the generation modes cannot be told apart this way and are skipped.
    """
    cfg = Config(models=ModelsCfg(**{name: name for name in ModelsCfg.model_fields}))

    for key in sorted(ROUTE_KEYS):
        agent, _, mode = key.partition(".")
        if agent != "generation":
            assert route(cfg, agent, mode or None).model != "generation", key


def test_every_thinking_budget_is_reachable_from_a_route_key() -> None:
    """The other way round: a mode with its own thinking budget can be given a level."""
    names = ThinkingCfg.model_fields
    cfg = Config(thinking=ThinkingCfg(**{name: n for n, name in enumerate(names, start=1)}))

    reached = {thinking_budget_for(cfg, key) for key in ROUTE_KEYS}

    assert set(range(1, len(names) + 1)) <= reached


def test_a_config_that_is_not_utf8_names_the_file(tmp_path: Path) -> None:
    """Windows editors offer "Unicode", which is UTF-16; tomllib raises a bare codec error."""
    path = tmp_path / "overlay.toml"
    path.write_bytes("[run]\nbudget_usd = 5\n".encode("utf-16"))

    with pytest.raises(ConfigError) as caught:
        load_config(path)

    assert str(path) in str(caught.value)
    assert "UTF-8" in str(caught.value)


def test_a_config_path_that_cannot_be_read_names_the_file(tmp_path: Path) -> None:
    """A directory where the file should be: open() raises IsADirectoryError."""
    path = tmp_path / "overlay.toml"
    path.mkdir()

    with pytest.raises(ConfigError) as caught:
        load_config(path)

    assert str(path) in str(caught.value)
    assert "cannot be read" in str(caught.value)


def test_the_cli_reports_a_utf16_config_without_a_traceback(tmp_path: Path) -> None:
    overlay = tmp_path / "overlay.toml"
    overlay.write_bytes("[run]\nbudget_usd = 5\n".encode("utf-16"))

    result = CliRunner().invoke(app, ["--config", str(overlay), "version"])

    assert result.exit_code == 2
    assert overlay.name in result.output
    assert "UTF-8" in result.output
    assert "Traceback" not in result.output
    assert isinstance(result.exception, SystemExit)


def _sections(
    parent: type[BaseModel] = Config, prefix: str = ""
) -> list[tuple[str, type[BaseModel]]]:
    """Every section of the config, nested ones such as `llm.claude_cli` included."""
    found = []
    for name, field in parent.model_fields.items():
        model = field.annotation
        if name != "secrets" and isinstance(model, type) and issubclass(model, BaseModel):
            found.append((f"{prefix}{name}", model))
            found += _sections(model, f"{prefix}{name}.")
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


RETIRED_SECTIONS = {"code_exec", "llm.anthropic"}      # the rest of `_RETIRED` are single keys


def _toml_naming(dotted: str) -> str:
    """A config file that names the retired setting at `dotted`."""
    if dotted in RETIRED_SECTIONS:
        return f"[{dotted}]\nsetting = 1\n"
    table, key = dotted.rsplit(".", 1)
    return f"[{table}]\n{key} = 1\n"


@pytest.mark.parametrize("dotted", sorted(_RETIRED))
def test_a_retired_setting_is_told_it_is_gone_not_offered_a_look_alike(
    tmp_path: Path, dotted: str
) -> None:
    """Older default files name keys that nothing ever read. The error says so; it must
    not suggest `generation_max_iters` for `ranking_max_iters`. And a key that is live
    again has to leave the list, which fails here until it does."""
    overlay = _overlay(tmp_path, _toml_naming(dotted))

    with pytest.raises(ConfigError) as caught:
        load_config(overlay)

    message = str(caught.value)
    assert f"{dotted}: no longer exists" in message
    assert "did you mean" not in message


def test_a_copied_old_default_file_lists_every_retired_setting_in_one_error(tmp_path: Path) -> None:
    overlay = _overlay(
        tmp_path,
        "[lease]\nheartbeat_seconds = 60\n\n[code_exec]\nprovider = 'local'\n\n"
        "[ranking]\np_random = 0.2\nk_factor_new = 32\n",
    )

    with pytest.raises(ConfigError) as caught:
        load_config(overlay)

    lines = str(caught.value).splitlines()
    assert len(lines) == 3                      # the live key, k_factor_new, is not a problem
    assert all("no longer exists" in line for line in lines)
