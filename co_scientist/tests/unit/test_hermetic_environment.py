"""The autouse fixture in conftest.py must keep real credentials out of tests."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from co_scientist.config import Config, Secrets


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
