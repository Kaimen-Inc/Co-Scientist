"""The autouse fixture in conftest.py must keep the developer's credentials and config out of tests."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from co_scientist.config import Config, Secrets, load_config


def test_secrets_ignore_a_dotenv_file_in_the_working_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / ".env").write_text("OPENAI_API_KEY=sk-from-dotenv\n", encoding="utf-8")
    monkeypatch.chdir(tmp_path)

    assert Secrets().OPENAI_API_KEY == ""
    assert Config().secrets.OPENAI_API_KEY == ""


def test_no_secret_or_endpoint_variable_survives_into_a_test() -> None:
    leaked = [name for name in (*Secrets.model_fields, "OPENAI_BASE_URL") if os.environ.get(name)]
    assert leaked == []


def test_the_developers_local_config_files_do_not_leak_into_tests() -> None:
    """`./co-scientist.toml` in a checkout (gitignored, written by whoever works
    there) and `~/.co-scientist/config.toml` are layered over the defaults by
    `load_config()`. CI has neither, so a test that passes there must not start
    failing on a machine that does."""
    assert not (Path.cwd() / "co-scientist.toml").exists()
    assert not (Path.home() / ".co-scientist" / "config.toml").exists()

    cfg = load_config()

    assert cfg.run.budget_usd == 25.0
    assert cfg.run.concurrency == 4
