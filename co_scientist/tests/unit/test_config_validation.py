"""A config file that cannot mean what it says is an error, not a silent default.

A misspelled `budjet_usd` used to be dropped, so the run went ahead with the
default budget; a wrong type surfaced as a pydantic traceback; and a misspelled
provider quietly became a different vendor's bill.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import BaseModel, ValidationError
from typer.testing import CliRunner

from co_scientist.cli import app
from co_scientist.config import Config, ConfigError, load_config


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
