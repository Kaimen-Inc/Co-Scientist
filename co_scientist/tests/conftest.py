"""Shared pytest fixtures."""

from __future__ import annotations

from pathlib import Path

import pytest
import pytest_asyncio

from co_scientist.config import Config, RunCfg, StorageCfg
from co_scientist.storage import db as db_mod

_LLM_KEY_ENV_VARS = (
    "ANTHROPIC_API_KEY", "OPENAI_API_KEY", "OPENROUTER_API_KEY", "GEMINI_API_KEY",
    "GROQ_API_KEY", "TOGETHER_API_KEY", "MISTRAL_API_KEY", "OLLAMA_API_KEY",
)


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
    logging setup is stubbed because it would rebind structlog to the runner's
    soon-closed stdout. Call as `cli("eval", "ranking")`; a sync test only,
    since the commands run their own event loop.
    """
    from typer.testing import CliRunner

    from co_scientist.cli import app

    monkeypatch.setenv("COLUMNS", "200")
    monkeypatch.setattr("co_scientist.cli.setup_logging", lambda level="INFO": None)
    monkeypatch.setattr("co_scientist.cli.load_config", lambda extra=None: tmp_cfg)
    runner = CliRunner()
    return lambda *args: runner.invoke(app, list(args))
