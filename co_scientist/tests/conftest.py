"""Shared pytest fixtures."""

from __future__ import annotations

from pathlib import Path

import pytest
import pytest_asyncio

from co_scientist.config import Config, RunCfg, Secrets, StorageCfg
from co_scientist.storage import db as db_mod

# Environment variables that change which key or endpoint the code picks, beyond
# the secrets themselves.
_ENDPOINT_ENV_VARS = ("OPENAI_BASE_URL",)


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
    """
    for name in (*Secrets.model_fields, *_ENDPOINT_ENV_VARS):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setitem(Secrets.model_config, "env_file", None)
    # `load_config()` layers `~/.co-scientist/config.toml` and `./co-scientist.toml`
    # over the defaults. Run from a checkout whose root holds a local override,
    # any test that loads the config would see that developer's models and budget.
    monkeypatch.setenv("HOME", str(tmp_path_factory.mktemp("home")))
    monkeypatch.chdir(tmp_path_factory.mktemp("cwd"))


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
