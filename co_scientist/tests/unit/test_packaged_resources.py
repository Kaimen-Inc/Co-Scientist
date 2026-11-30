"""The default config and prompt templates must travel with the package.

They once lived beside it, in the repository root, so a built wheel carried
neither: `load_config()` quietly fell back to the class defaults and every
prompt render raised TemplateNotFound. A wheel-install smoke test in CI covers
the build itself; these tests cover what a source checkout can see.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from co_scientist import config as config_mod
from co_scientist.config import (
    DEFAULT_CONFIG,
    PACKAGE_DIR,
    RESOURCES_DIR,
    Config,
    StorageCfg,
    load_config,
)
from co_scientist.llm import prompts


def test_resources_live_inside_the_package() -> None:
    assert RESOURCES_DIR.is_relative_to(PACKAGE_DIR)
    assert DEFAULT_CONFIG.is_file()
    assert prompts.PROMPTS_DIR.is_dir()


def test_every_prompt_file_is_registered_and_every_registration_exists() -> None:
    shipped = {p.name for p in prompts.PROMPTS_DIR.glob("*.md")}
    assert shipped == set(prompts.TEMPLATES.values())


def test_a_missing_default_config_is_an_error_not_a_silent_fallback(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(config_mod, "DEFAULT_CONFIG", tmp_path / "gone.toml")
    with pytest.raises(FileNotFoundError, match="default config"):
        load_config()


def _cfg(data_dir: str) -> Config:
    return Config(storage=StorageCfg(data_dir=data_dir))


def test_relative_data_dir_stays_in_the_repository_for_a_source_checkout(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    (tmp_path / "pyproject.toml").write_text("")
    monkeypatch.setattr(config_mod, "PROJECT_ROOT", tmp_path)
    assert _cfg("./data").data_dir == tmp_path / "data"


def test_relative_data_dir_goes_to_the_user_dir_for_an_installed_package(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    site_packages, home = tmp_path / "site-packages", tmp_path / "home"
    site_packages.mkdir()
    home.mkdir()
    monkeypatch.setattr(config_mod, "PROJECT_ROOT", site_packages)
    monkeypatch.setenv("HOME", str(home))
    assert _cfg("./data").data_dir == home / ".co-scientist" / "data"


def test_absolute_and_home_relative_data_dirs_are_honoured(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """`~/x` used to be taken literally and became a directory named `~`."""
    monkeypatch.setenv("HOME", str(tmp_path))
    assert _cfg(str(tmp_path / "abs")).data_dir == tmp_path / "abs"
    assert _cfg("~/elsewhere").data_dir == tmp_path / "elsewhere"
