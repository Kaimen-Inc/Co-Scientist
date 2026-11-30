"""The autouse fixture in conftest.py must keep the developer's credentials and config out of tests."""

from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path

import pytest

from co_scientist.config import (
    _PROVIDER_ENV_VARS,
    Config,
    Secrets,
    has_llm_key,
    load_config,
)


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


def test_the_agent_clis_are_not_found_even_where_they_are_installed() -> None:
    """A CI runner has neither `claude` nor `codex`; a laptop usually has both.
    A test that needs one supplies a fake by absolute path, so it cannot pass
    here and fail there."""
    assert shutil.which("claude") is None
    assert shutil.which("codex") is None


def test_a_fake_cli_given_by_absolute_path_still_resolves() -> None:
    """The guard hides two names, not the way a test supplies its own."""
    assert shutil.which(sys.executable) == sys.executable


def test_keyless_leaves_no_provider_a_key_whichever_one_was_set_first(
    tmp_cfg: Config, monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest
) -> None:
    """`keyless` promises "no LLM key resolvable"; a provider it forgot would still find one.

    It listed the keys by hand and left `ATLASCLOUD_API_KEY` out, so a key set on
    the config before the fixture ran survived it.
    """
    key_env_vars = {name for name in _PROVIDER_ENV_VARS.values() if name}
    for env_var in key_env_vars:
        monkeypatch.setenv(env_var, "set-before-keyless")
        setattr(tmp_cfg.secrets, env_var, "set-before-keyless")

    cfg = request.getfixturevalue("keyless")

    for env_var in key_env_vars:
        assert not os.environ.get(env_var), env_var
        assert not getattr(cfg.secrets, env_var), env_var
    for provider, env_var in _PROVIDER_ENV_VARS.items():
        cfg.llm.provider = provider
        # Only a provider that needs no key at all is ready. `openai_compatible` can run
        # without one but also needs an endpoint, which `keyless` does not set.
        assert has_llm_key(cfg) == (env_var == ""), provider
