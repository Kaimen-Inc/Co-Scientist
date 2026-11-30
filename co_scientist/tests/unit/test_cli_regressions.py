"""Regression tests for CLI defects, driven through the real Typer app.

Every test invokes `co_scientist.cli.app` the way a user does. State is isolated:
the data dir comes from a `--config` overlay, and HOME and the cwd point at empty
temp dirs so `~/.co-scientist/config.toml` and `./co-scientist.toml` cannot leak in.
The tests are synchronous because the commands call `asyncio.run` themselves.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import pytest
from typer.testing import CliRunner

from co_scientist import cli as cli_mod
from co_scientist.bench import BenchOutcome
from co_scientist.config import Config, StorageCfg
from co_scientist.llm.provider import BackendStatus
from co_scientist.models import ResearchPlan, Session
from co_scientist.storage import db as db_mod
from co_scientist.storage.repos import sessions as sess_repo


@dataclass
class Harness:
    cfg: Config
    overlay: Path
    runner: CliRunner

    def invoke(self, *args: str):
        return self.runner.invoke(cli_mod.app, ["--config", str(self.overlay), *args])

    def init_db(self) -> None:
        asyncio.run(db_mod.init_db(self.cfg))

    def add_session(
        self,
        session_id: str = "ses_seed",
        *,
        goal: str = "a goal",
        overview: str | None = None,
        status: str = "running",
    ) -> str:
        """Insert a session (and its overview file, if given) the way the Supervisor would."""
        self.init_db()
        rel = None
        if overview is not None:
            rel = f"artifacts/{session_id}/final/overview.md"
            path = self.cfg.data_dir / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(overview, encoding="utf-8")

        async def _insert() -> None:
            conn = await db_mod.connect(self.cfg)
            try:
                now = datetime.now(UTC)
                await sess_repo.insert(
                    conn,
                    Session(
                        id=session_id, created_at=now, updated_at=now, status=status,
                        research_goal=goal, research_plan=ResearchPlan(objective=goal),
                        config_snapshot={}, budget_tokens=1000, budget_usd=1.0,
                        final_overview=rel,
                    ),
                )
            finally:
                await conn.close()

        asyncio.run(_insert())
        return session_id


@pytest.fixture
def h(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Harness:
    home = tmp_path / "home"
    cwd = tmp_path / "cwd"
    home.mkdir()
    cwd.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.chdir(cwd)

    data_dir = tmp_path / "data"
    overlay = tmp_path / "overlay.toml"
    overlay.write_text(f'[storage]\ndata_dir = "{data_dir}"\n', encoding="utf-8")

    # `setup_logging` points structlog at the stream that is `sys.stdout` right now.
    # Under CliRunner that is a stream closed after the call, which would break the
    # logging of every later test in the process.
    monkeypatch.setattr(cli_mod, "setup_logging", lambda level="INFO": None)
    # Without a terminal Rich assumes 80 columns and folds table cells across lines.
    monkeypatch.setattr(cli_mod.console, "_width", 200)

    cfg = Config(storage=StorageCfg(data_dir=str(data_dir)))
    return Harness(cfg=cfg, overlay=overlay, runner=CliRunner())


def assert_exit(result, code: int) -> None:
    """The command ended with `code` through the CLI, not through an uncaught exception."""
    assert result.exit_code == code, result.output
    assert result.exception is None or isinstance(result.exception, SystemExit), (
        f"uncaught {result.exception!r}\n{result.output}"
    )


# --------------------------------------------------------------------------- #
# Model-generated text is shown verbatim, never parsed as Rich markup.

VERBATIM_SNIPPETS = [
    pytest.param("supported by [hyp_0123456789abcdef] and [H-0123]", id="hypothesis-id"),
    pytest.param("see [S1] and [n=5] subjects", id="source-and-count"),
    pytest.param("[pubmed record](https://pubmed.ncbi.nlm.nih.gov/123/)", id="markdown-link"),
    pytest.param("indexing array[/path] fails", id="closing-tag-lookalike"),
    pytest.param("literal [bold]tags[/bold] and [red] stay", id="style-tags"),
    pytest.param("a 1:100:1000 dilution series", id="emoji-code-lookalike"),
    pytest.param("tab\tseparated\tcolumns", id="tabs"),
    pytest.param(
        "a long line, longer than eighty columns, with a link "
        "[a long link text](https://example.org/a/very/long/path/that/goes/on/and/on/index.html)",
        id="long-line",
    ),
]


@pytest.mark.parametrize("snippet", VERBATIM_SNIPPETS)
def test_report_prints_the_overview_verbatim(h: Harness, snippet: str) -> None:
    overview = f"# Overview\n\n{snippet}\n"
    sid = h.add_session(overview=overview)

    result = h.invoke("report", sid)

    assert_exit(result, 0)
    assert result.output.rstrip("\n") == overview.rstrip("\n")


def test_list_shows_the_goal_verbatim(h: Harness) -> None:
    goal = "Effect of [gene] knockout on IL-6 [n=5] at 1:100:1000"
    h.add_session(goal=goal)

    result = h.invoke("list")

    assert_exit(result, 0)
    assert goal in result.output


def test_unknown_session_message_echoes_the_id_verbatim(h: Harness) -> None:
    h.init_db()

    result = h.invoke("status", "ses_[x]")

    assert_exit(result, 1)
    assert "No session ses_[x]" in result.output


def test_tools_list_shows_descriptions_verbatim(
    h: Harness, monkeypatch: pytest.MonkeyPatch
) -> None:
    from co_scientist.tools.registry import ToolRegistry

    description = "Query [gene] panels [n=5] and array[/path]"
    monkeypatch.setattr(
        ToolRegistry, "summary", lambda self: [{"name": "probe", "description": description}]
    )

    result = h.invoke("tools", "list")

    assert_exit(result, 0)
    assert description in result.output


@pytest.mark.parametrize("command", [["init"], ["doctor"], ["run", "a goal"]])
def test_backend_problem_text_is_shown_verbatim(
    h: Harness, monkeypatch: pytest.MonkeyPatch, command: list[str]
) -> None:
    detail = "login failed: [/usr/bin/tool] said [n=5]"
    monkeypatch.setattr(
        "co_scientist.llm.provider.check_backend",
        lambda cfg: BackendStatus(
            backend="openrouter", binary="", binary_path=None, version=None,
            authenticated=False, detail=detail,
        ),
    )

    result = h.invoke(*command)

    assert result.exit_code in (0, 1), result.output
    assert result.exception is None or isinstance(result.exception, SystemExit), result.output
    assert detail in result.output


def test_doctor_shows_cli_probe_output_verbatim(
    h: Harness, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        "co_scientist.llm.provider.check_backend",
        lambda cfg: BackendStatus(
            backend="claude_cli", binary="claude", binary_path="/opt/[x]/claude",
            version="1.0 [beta]", authenticated=True, detail="signed in",
        ),
    )
    stderr = "Traceback: could not start [/usr/bin/python] [Errno 2]"
    monkeypatch.setattr(cli_mod, "_check_mcp", lambda: (False, stderr))

    result = h.invoke("doctor")

    assert_exit(result, 1)
    for text in ("/opt/[x]/claude", "1.0 [beta]", stderr):
        assert text in result.output


def test_bench_shows_bracketed_labels_verbatim(
    h: Harness, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: dict = {}

    async def fake_run_bench(cfg, *, candidates, **kwargs) -> BenchOutcome:
        seen["candidates"] = candidates
        rows = [
            {
                "label": c.label, "model": c.model, "mode": c.mode, "n_hypotheses": 1,
                "wins": 1, "losses": 0, "mean_elo": 1200.0, "cost_usd": 0.0,
                "mean_latency_ms": 5, "gold_hits": 0, "gold_hit_names": [],
            }
            for c in candidates
        ]
        return BenchOutcome("bench_x", rows, 0, 0.0, "artifacts/bench_x.json")

    monkeypatch.setattr("co_scientist.bench.run_bench", fake_run_bench)

    result = h.invoke("bench", "--preset", "paper-aml-vs-raw")

    assert_exit(result, 0)
    direct = [c for c in seen["candidates"] if c.mode == "direct"]
    assert direct and direct != seen["candidates"]
    for c in seen["candidates"]:
        # Once in the preset listing and once in the result table.
        assert result.output.count(c.label) >= 2, c.label
    assert result.output.count("[direct]") == len(direct)
