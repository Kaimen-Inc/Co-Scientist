"""Shared pytest fixtures."""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

import pytest
import pytest_asyncio

from co_scientist.config import Config, RunCfg, Secrets, StorageCfg
from co_scientist.storage import db as db_mod

# Environment variables that change which key or endpoint the code picks, beyond
# the secrets themselves.
_ENDPOINT_ENV_VARS = ("OPENAI_BASE_URL",)

# The agent CLIs the subscription backends drive. Only some machines have them
# installed, so a test supplies its own fake (by absolute path) instead of finding
# the real one.
_AGENT_CLIS = ("claude", "codex")

# Secrets that no LLM backend reads: the embedding and data-source keys.
_NON_LLM_SECRETS = (
    "VOYAGE_API_KEY", "TAVILY_API_KEY", "BRAVE_API_KEY", "NCBI_API_KEY", "OPENALEX_API_KEY",
)

# The provider keys the `keyless` fixture clears: every other secret, so a provider
# added later is covered without touching this file (a hand-written list had
# already lost ATLASCLOUD_API_KEY).
_LLM_KEY_ENV_VARS = tuple(name for name in Secrets.model_fields if name not in _NON_LLM_SECRETS)


@pytest.fixture(autouse=True)
def _hermetic_environment(
    monkeypatch: pytest.MonkeyPatch, tmp_path_factory: pytest.TempPathFactory
) -> None:
    """Keep the developer's keys, `.env` and config files out of every test.

    The code resolves keys from `cfg.secrets` and then from `os.environ`, and
    `Secrets()` also reads `./.env`. Left alone, a contributor who has
    `OPENAI_API_KEY` or `VOYAGE_API_KEY` exported (or a real `.env`) sees tests
    fail that pass on CI, and a test that is meant to exercise "no key" would
    instead run with the real one. Tests that need a key set it explicitly.
    The names come from `Secrets` so a newly added secret is covered without
    touching this file.
    The real `claude` and `codex` are hidden for the same reason: a test that
    resolves one passes on a machine that has it and fails on CI, which does not.
    """
    for name in (*Secrets.model_fields, *_ENDPOINT_ENV_VARS):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setitem(Secrets.model_config, "env_file", None)
    # `load_config()` layers `~/.co-scientist/config.toml` and `./co-scientist.toml`
    # over the defaults. Run from a checkout whose root holds a local override,
    # any test that loads the config would see that developer's models and budget.
    monkeypatch.setenv("HOME", str(tmp_path_factory.mktemp("home")))
    monkeypatch.chdir(tmp_path_factory.mktemp("cwd"))

    real_which = shutil.which

    def which(cmd: str, *args: Any, **kwargs: Any) -> str | None:
        return None if cmd in _AGENT_CLIS else real_which(cmd, *args, **kwargs)

    monkeypatch.setattr(shutil, "which", which)


@pytest_asyncio.fixture
async def tmp_cfg(tmp_path: Path) -> Config:
    """A Config rooted at a fresh tmp dir, with init_db applied."""
    cfg = Config(
        run=RunCfg(),
        storage=StorageCfg(data_dir=str(tmp_path)),
    )
    (tmp_path / "artifacts").mkdir(parents=True, exist_ok=True)
    (tmp_path / "vectors").mkdir(parents=True, exist_ok=True)
    (tmp_path / "logs").mkdir(parents=True, exist_ok=True)
    await db_mod.init_db(cfg)
    return cfg


@pytest_asyncio.fixture
async def conn(tmp_cfg: Config):
    c = await db_mod.connect(tmp_cfg)
    try:
        yield c
    finally:
        await c.close()


@pytest.fixture
def keyless(monkeypatch: pytest.MonkeyPatch, tmp_cfg: Config) -> Config:
    """`tmp_cfg` with no LLM key resolvable from the config or the environment."""
    for name in _LLM_KEY_ENV_VARS:
        monkeypatch.delenv(name, raising=False)
        setattr(tmp_cfg.secrets, name, "")
    return tmp_cfg


@pytest.fixture
def cli(monkeypatch: pytest.MonkeyPatch, tmp_cfg: Config):
    """Invoke the real Typer app the way a user types it, against `tmp_cfg`.

    Config is injected so nothing reads the developer's own config files, and
    logging setup is stubbed so these tests leave the process's logging alone.
    Call as `cli("eval", "ranking")`; a sync test only, since the commands run
    their own event loop.
    """
    from typer.testing import CliRunner

    from co_scientist.cli import app

    monkeypatch.setenv("COLUMNS", "200")
    monkeypatch.setattr("co_scientist.cli.setup_logging", lambda level="INFO": None)
    monkeypatch.setattr("co_scientist.cli.load_config", lambda extra=None: tmp_cfg)
    runner = CliRunner()
    return lambda *args: runner.invoke(app, list(args))
