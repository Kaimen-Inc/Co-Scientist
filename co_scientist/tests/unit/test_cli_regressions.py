"""Regression tests for CLI defects, driven through the real Typer app.

Every test invokes `co_scientist.cli.app` the way a user does. State is isolated:
the data dir comes from a `--config` overlay, and HOME and the cwd point at empty
temp dirs so `~/.co-scientist/config.toml` and `./co-scientist.toml` cannot leak in.
The tests are synchronous because the commands call `asyncio.run` themselves.
"""

from __future__ import annotations

import asyncio
import json
import re
import sys
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

import pytest
from fastapi.testclient import TestClient
from typer.main import get_command
from typer.testing import CliRunner

from co_scientist import cli as cli_mod
from co_scientist.bench import PRESETS, BenchOutcome
from co_scientist.config import (
    WALL_CLOCK_CEILING_SECONDS,
    Config,
    ConfigError,
    StorageCfg,
    load_config,
)
from co_scientist.llm.provider import BackendStatus
from co_scientist.models import (
    Hypothesis,
    ResearchPlan,
    Session,
    clean_target,
    human_feedback_problem,
)
from co_scientist.models.session import SessionStatus
from co_scientist.storage import db as db_mod
from co_scientist.storage.repos import events as events_repo
from co_scientist.storage.repos import feedback as fb_repo
from co_scientist.storage.repos import hypotheses as hyp_repo
from co_scientist.storage.repos import sessions as sess_repo
from co_scientist.storage.session_lock import SessionLock
from co_scientist.tests.fakes.net import LOCAL_UI
from co_scientist.web.app import create_app


def make_session(
    session_id: str,
    *,
    goal: str = "a goal",
    status: SessionStatus = "running",
    final_overview: str | None = None,
    bench_id: str | None = None,
) -> Session:
    now = datetime.now(UTC)
    return Session(
        id=session_id, created_at=now, updated_at=now, status=status,
        research_goal=goal, research_plan=ResearchPlan(objective=goal),
        config_snapshot={"bench_id": bench_id} if bench_id else {},
        budget_tokens=1000, budget_usd=1.0,
        final_overview=final_overview,
    )


@dataclass
class Harness:
    cfg: Config
    overlay: Path
    runner: CliRunner

    def invoke(self, *args: str):
        return self.runner.invoke(cli_mod.app, ["--config", str(self.overlay), *args])

    def invoke_raw(self, *argv: str):
        """Invoke with exactly these arguments, without the isolating --config overlay."""
        return self.runner.invoke(cli_mod.app, list(argv))

    def init_db(self) -> None:
        asyncio.run(db_mod.init_db(self.cfg))

    def query(self, fn):
        """Run `await fn(conn)` against the database and return its result."""

        async def _go():
            conn = await db_mod.connect(self.cfg)
            try:
                return await fn(conn)
            finally:
                await conn.close()

        return asyncio.run(_go())

    def add_session(
        self,
        session_id: str = "ses_seed",
        *,
        goal: str = "a goal",
        overview: str | None = None,
        status: SessionStatus = "running",
        bench_id: str | None = None,
    ) -> str:
        """Insert a session (and its overview file, if given) the way the Supervisor would."""
        self.init_db()
        rel = None
        if overview is not None:
            rel = f"artifacts/{session_id}/final/overview.md"
            path = self.cfg.data_dir / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(overview, encoding="utf-8")
        session = make_session(
            session_id, goal=goal, status=status, final_overview=rel, bench_id=bench_id
        )
        self.query(lambda conn: sess_repo.insert(conn, session))
        return session_id

    def session_status(self, session_id: str) -> str:
        session = self.query(lambda conn: sess_repo.fetch(conn, session_id))
        assert session is not None, f"no session {session_id}"
        return session.status

    def add_hypothesis(self, session_id: str, hypothesis_id: str) -> str:
        hyp = Hypothesis(
            id=hypothesis_id, session_id=session_id, created_at=datetime.now(UTC),
            created_by="generation", strategy="literature", title="t", summary="s",
            full_text="f", artifact_path=f"artifacts/{session_id}/hypotheses/{hypothesis_id}.json",
            state="draft",
        )
        self.query(lambda conn: hyp_repo.insert(conn, hyp))
        return hypothesis_id

    def hypothesis_state(self, hypothesis_id: str) -> str:
        hyp = self.query(lambda conn: hyp_repo.fetch(conn, hypothesis_id))
        assert hyp is not None, f"no hypothesis {hypothesis_id}"
        return hyp.state

    def feedback_for(self, session_id: str) -> list:
        # Targeted feedback is only returned when asked for by target, so list all of it.
        async def _all(conn):
            async with conn.execute(
                "SELECT kind, target_id FROM system_feedback WHERE session_id=?", (session_id,)
            ) as cur:
                return [tuple(r) for r in await cur.fetchall()]

        return self.query(_all)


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

    # `setup_logging` configures structlog for the whole process, which these
    # tests have no business changing.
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


_STYLE_CODES = re.compile(r"\x1b\[[0-9;]*m")


def flat(text: str) -> str:
    """Drop Rich styling, panel borders and line wrapping so a message can be matched as one line."""
    return " ".join(re.sub(r"[│╭╮╰╯─┃┏┓┗┛━]", " ", _STYLE_CODES.sub("", text)).split())


def test_flat_reads_through_the_styling_typer_forces_under_github_actions() -> None:
    """Typer forces styled output when GITHUB_ACTIONS is set, which a laptop does not, and
    styles `--host` as `-` and `-host` in turn, so the option's name was not in the text
    and every test that looks for it failed in CI and passed here."""
    styled = "Invalid value for '\x1b[1;36m-\x1b[0m\x1b[1;36m-host\x1b[0m': it must not be empty."

    assert flat(styled) == "Invalid value for '--host': it must not be empty."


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


@pytest.mark.parametrize(
    ("goal", "shown"),
    [("short", "short"), ("x" * 80, "x" * 80), ("x" * 81, "x" * 77 + "..."), ("", "")],
)
def test_the_goal_in_list_is_whole_to_eighty_characters_and_says_when_it_is_cut(
    goal: str, shown: str
) -> None:
    """A longer goal was cut at 80 characters, in the middle of a word, with nothing to say so."""
    assert cli_mod._goal_preview(goal) == shown


def test_list_marks_a_goal_it_has_cut(h: Harness, monkeypatch: pytest.MonkeyPatch) -> None:
    h.add_session("ses_long", goal="word " * 40)
    monkeypatch.setattr(cli_mod.console, "_width", 200)

    out = flat(h.invoke("list").output)

    assert "..." in out


@pytest.mark.parametrize("width", [40, 60, 80, 100, 120, 129, 130, 200])
def test_list_never_cuts_the_session_id(
    h: Harness, monkeypatch: pytest.MonkeyPatch, width: int
) -> None:
    """`status`, `report` and `resume` take the id from this table. It was cut with an ellipsis at
    every width up to 120 columns, where a real run's id (30 characters) sits beside a goal and a
    32-character timestamp."""
    ids = ["ses_01M8QM54X3R21C0VBK492MC2VA", "ses_01M8QM51T8N6NWSTF9RVMNSB0X"]
    for sid in ids:
        h.add_session(
            sid, goal="How could alpha-synuclein aggregation be slowed in early Parkinson's?",
            status="done",
        )
    monkeypatch.setattr(cli_mod.console, "_width", width)

    result = h.invoke("list")

    assert_exit(result, 0)
    for sid in ids:
        assert sid in result.output, result.output


@pytest.mark.parametrize("width", [80, 100, 110, 120, 129, 130, 140, 200])
def test_list_leaves_the_goal_room_to_be_read(
    h: Harness, monkeypatch: pytest.MonkeyPatch, width: int
) -> None:
    """With all seven columns at 110 the goal had 9 characters and wrapped over ten lines."""
    h.add_session(
        "ses_01M8QM54X3R21C0VBK492MC2VA",
        goal="How could alpha-synuclein aggregation be slowed in early Parkinson's?",
        status="done",
    )
    monkeypatch.setattr(cli_mod.console, "_width", width)

    out = flat(h.invoke("list").output)

    assert "alpha-synuclein" in out        # the longest word of the goal is not folded across lines


def test_list_keeps_what_finds_a_session_on_an_80_column_terminal(
    h: Harness, monkeypatch: pytest.MonkeyPatch
) -> None:
    """At the width a terminal opens with, the goal was squeezed out of the table altogether and
    the numbers left unreadable. The numbers and the time are in `status`."""
    h.add_session(
        "ses_01M8QM54X3R21C0VBK492MC2VA",
        goal="How could alpha-synuclein aggregation be slowed in early Parkinson's?",
        status="done",
    )
    monkeypatch.setattr(cli_mod.console, "_width", 80)

    narrow = flat(h.invoke("list").output)
    monkeypatch.setattr(cli_mod.console, "_width", 200)
    wide = flat(h.invoke("list").output)

    assert "ses_01M8QM54X3R21C0VBK492MC2VA" in narrow
    assert "alpha-synuclein" in narrow and "done" in narrow
    assert not any(name in narrow for name in ("hyps", "top Elo", "cost / budget", "updated"))
    assert all(name in wide for name in ("hyps", "top Elo", "cost / budget", "updated (UTC)"))


def test_list_shows_the_time_to_the_minute_and_a_dash_for_no_ranking(h: Harness) -> None:
    h.add_session("ses_none", status="failed")

    result = h.invoke("list")

    assert_exit(result, 0)
    assert re.search(r"\d{4}-\d{2}-\d{2} \d{2}:\d{2} ", result.output), result.output
    assert "+00:00" not in result.output and "T" not in re.sub(r"[A-Za-z]{2,}", "", result.output)
    assert "\u2014" not in result.output          # the em dash stopped `list` under an ASCII default


def test_report_of_a_failed_session_says_it_will_not_get_an_overview(h: Harness) -> None:
    sid = h.add_session("ses_failed", status="failed")

    result = h.invoke("report", sid)

    assert_exit(result, 1)
    assert flat(result.output) == "No final overview for ses_failed: the session is failed."


@pytest.mark.parametrize("status", ["running", "paused"])
def test_report_of_a_session_that_is_still_going_says_it_has_none_yet(
    h: Harness, status: SessionStatus
) -> None:
    sid = h.add_session("ses_live", status=status)

    result = h.invoke("report", sid)

    assert_exit(result, 1)
    assert flat(result.output) == f"No final overview yet for ses_live: the session is {status}."


def test_report_of_a_session_that_does_not_exist_says_so_verbatim(h: Harness) -> None:
    """It said "No final overview yet" for an id that was only mistyped."""
    h.init_db()

    result = h.invoke("report", "ses_[x]")

    assert_exit(result, 1)
    assert "No session ses_[x]" in result.output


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


def test_init_shows_its_paths_verbatim_and_whole(
    h: Harness, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The paths were interpolated as markup, and a long one was cut with an ellipsis."""
    data_dir = tmp_path / "data[gene]" / "array[/old]" / ("nested" * 6)
    h.overlay.write_text(f'[storage]\ndata_dir = "{data_dir}"\n', encoding="utf-8")
    monkeypatch.setattr(cli_mod.console, "_width", 60)

    result = h.invoke("init")

    assert_exit(result, 0)
    # Folded across lines, so compare with the whitespace taken out.
    squashed = "".join(result.output.split())
    assert str(data_dir) in squashed
    assert str(data_dir / "co_scientist.db") in squashed


def test_init_shows_the_cli_binary_and_skills_path_verbatim(
    h: Harness, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        "co_scientist.llm.provider.check_backend",
        lambda cfg: BackendStatus(
            backend="claude_cli", binary="/opt/[x]/claude", binary_path=None, version=None,
            authenticated=True, detail="ok",
        ),
    )
    skills = h.cfg.data_dir.parent / "skills[gene]"
    h.overlay.write_text(
        h.overlay.read_text(encoding="utf-8")
        + f'[science_skills]\npath = "{skills}"\n',
        encoding="utf-8",
    )

    result = h.invoke("init")

    assert_exit(result, 0)
    assert "claude_cli (/opt/[x]/claude)" in flat(result.output)
    assert f"{skills}" in "".join(result.output.split())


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


def test_doctor_reads_a_server_whose_output_is_not_utf8(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A traceback can quote a path or a message in the machine's own encoding. Decoded strictly
    that raised out of `doctor` instead of reporting the server."""
    server = tmp_path / "python"
    server.write_text(
        "#!/bin/sh\n"
        "cat > /dev/null\n"
        'printf \'{"jsonrpc":"2.0","id":2,"result":{"tools":[{"name":"record_hypothesis"}]}}\\n\'\n'
        "printf 'caf\\351 \\377\\n' >&2\n",
        encoding="utf-8",
    )
    server.chmod(0o755)
    monkeypatch.setattr(sys, "executable", str(server))

    assert cli_mod._check_mcp() == (True, "record_hypothesis")


def test_doctor_shows_the_end_of_the_output_of_a_server_that_would_not_start(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A traceback says what went wrong on its last lines, and `doctor` has room for 200 characters."""
    broken = tmp_path / "python"
    broken.write_text("#!/bin/sh\nprintf '%0400d\\nImportError: THE REASON\\n' 0 >&2\nexit 1\n")
    broken.chmod(0o755)
    monkeypatch.setattr(sys, "executable", str(broken))

    ok, detail = cli_mod._check_mcp()

    assert not ok
    assert "THE REASON" in detail


async def _session_count(conn: Any) -> int:
    async with conn.execute("SELECT COUNT(*) FROM sessions") as cur:
        row = await cur.fetchone()
    return int(row[0])


def test_run_stops_before_any_session_when_claude_finds_no_login(
    h: Harness, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`~/.claude.json` said "signed in" while `claude` said "Not logged in" (a keychain out of
    reach over ssh or in cron), so `run` started a session that failed on its first call and left
    it `failed`. The CLI is asked first, and nothing is written."""
    fake = tmp_path / "claude"
    fake.write_text(
        "#!/bin/sh\n"
        'if [ "$1" = "--version" ]; then echo "2.1.333 (Claude Code)"; exit 0; fi\n'
        "echo '{\"loggedIn\": false, \"authMethod\": \"none\"}'\n"
        "exit 1\n",
        encoding="utf-8",
    )
    fake.chmod(0o755)
    h.overlay.write_text(
        h.overlay.read_text(encoding="utf-8")
        + f'[llm]\nprovider = "claude_cli"\n[llm.claude_cli]\nbinary = "{fake}"\n',
        encoding="utf-8",
    )
    monkeypatch.setattr("co_scientist.llm.provider._claude_signed_in", lambda: True)
    h.init_db()

    result = h.invoke("run", "a goal")

    assert_exit(result, 1)
    assert "Backend claude_cli is not ready" in flat(result.output)
    assert "auth status" in flat(result.output)
    assert h.query(_session_count) == 0


def test_doctor_starts_the_server_from_a_directory_that_shadows_the_standard_library(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`doctor` starts the server in the directory it was run from, which is where codex starts
    one for a call. A `json.py` there used to stop it."""
    import co_scientist

    project = tmp_path / "project"
    project.mkdir()
    (project / "json.py").write_text("raise SystemExit('the project json.py was imported')\n")
    monkeypatch.chdir(project)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("PYTHONPATH", str(Path(co_scientist.__file__).resolve().parent.parent))

    ok, detail = cli_mod._check_mcp()

    assert ok, detail


@pytest.mark.parametrize("model", ["anthropic/opus[/x]", "anthropic/opus[gene]"])
def test_doctor_shows_the_model_name_verbatim(
    h: Harness, monkeypatch: pytest.MonkeyPatch, model: str
) -> None:
    """`[/x]` raised MarkupError out of the models row, and `[gene]` was dropped from it."""
    h.overlay.write_text(
        h.overlay.read_text(encoding="utf-8") + f'[models]\ngeneration = "{model}"\n',
        encoding="utf-8",
    )
    monkeypatch.setattr(
        "co_scientist.llm.provider.check_backend",
        lambda cfg: BackendStatus(
            backend="openrouter", binary="", binary_path=None, version=None,
            authenticated=True, detail="key found",
        ),
    )

    result = h.invoke("doctor")

    assert_exit(result, 0)
    assert f"{model} (+" in result.output


def test_doctor_shows_the_mcp_tool_names_verbatim(
    h: Harness, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        "co_scientist.llm.provider.check_backend",
        lambda cfg: BackendStatus(
            backend="claude_cli", binary="claude", binary_path="/usr/bin/claude",
            version="1.0", authenticated=True, detail="signed in",
        ),
    )
    tools = "record_hypothesis, record_[/x], [gene]_tool"
    monkeypatch.setattr(cli_mod, "_check_mcp", lambda: (True, tools))

    result = h.invoke("doctor")

    assert_exit(result, 0)
    assert tools in result.output


def bench_outcome(candidates, **row_overrides) -> BenchOutcome:
    """What `run_bench` returns, with one result row per candidate and no model calls."""
    rows = [
        {
            "label": c.label, "model": c.model, "mode": c.mode, "n_hypotheses": 1,
            "wins": 1, "losses": 0, "mean_elo": 1200.0, "cost_usd": 0.0,
            "mean_latency_ms": 5, "gold_hits": 0, "gold_hit_names": [],
            **row_overrides,
        }
        for c in candidates
    ]
    return BenchOutcome("bench_x", rows, 0, 0.0, "artifacts/bench_x.json")


@pytest.fixture
def backends_ready(monkeypatch: pytest.MonkeyPatch) -> None:
    """Every backend reports ready. `bench` refuses to start otherwise, and these
    tests are about what it prints, not about whether it may start."""
    monkeypatch.setattr(
        "co_scientist.llm.provider.check_backend",
        lambda cfg: BackendStatus(
            backend=cfg.llm.provider, binary="", binary_path=None, version=None,
            authenticated=True, detail="ok",
        ),
    )


@pytest.mark.usefixtures("backends_ready")
def test_bench_shows_bracketed_labels_verbatim(
    h: Harness, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: dict = {}

    async def fake_run_bench(cfg, *, candidates, **kwargs) -> BenchOutcome:
        seen["candidates"] = candidates
        return bench_outcome(candidates)

    monkeypatch.setattr("co_scientist.bench.run_bench", fake_run_bench)

    result = h.invoke("bench", "--preset", "paper-aml-vs-raw")

    assert_exit(result, 0)
    direct = [c for c in seen["candidates"] if c.mode == "direct"]
    assert direct and direct != seen["candidates"]
    for c in seen["candidates"]:
        # Once in the preset listing and once in the result table.
        assert result.output.count(c.label) >= 2, c.label
    assert result.output.count("[direct]") == len(direct)


# --------------------------------------------------------------------------- #
# An unknown session id is an error, not a silent success.


@pytest.mark.parametrize("command", ["pause", "abort"])
def test_pause_and_abort_reject_an_unknown_session(h: Harness, command: str) -> None:
    h.init_db()

    result = h.invoke(command, "ses_nope")

    assert_exit(result, 1)
    assert "No session ses_nope" in result.output
    assert "Paused" not in result.output
    assert "Aborted" not in result.output


@pytest.mark.parametrize(("command", "expected"), [("pause", "paused"), ("abort", "aborted")])
def test_pause_and_abort_update_a_known_session(h: Harness, command: str, expected: str) -> None:
    sid = h.add_session(status="running")

    result = h.invoke(command, sid)

    assert_exit(result, 0)
    assert h.session_status(sid) == expected


@pytest.mark.parametrize(
    ("command", "status"),
    [
        ("pause", "paused"),
        ("pause", "done"),
        ("pause", "failed"),
        ("pause", "aborted"),
        ("abort", "done"),
        ("abort", "failed"),
        ("abort", "aborted"),
    ],
)
def test_pause_and_abort_leave_a_session_they_do_not_apply_to_alone(
    h: Harness, command: str, status: SessionStatus
) -> None:
    """Only a running session is worked on, so a finished one must not be paused or have its
    outcome rewritten to `aborted`. The web buttons refuse the same, and say why."""
    sid = h.add_session(status=status)

    result = h.invoke(command, sid)

    assert_exit(result, 1)
    assert f"Cannot {command} session {sid}" in flat(result.output)
    assert status in flat(result.output)
    assert h.session_status(sid) == status


def test_abort_also_applies_to_a_paused_session(h: Harness) -> None:
    sid = h.add_session(status="paused")

    result = h.invoke("abort", sid)

    assert_exit(result, 0)
    assert h.session_status(sid) == "aborted"


def test_pause_refuses_a_benchs_private_session(h: Harness) -> None:
    """Nothing reads the status of a bench's private session, so a pause would be reported
    and change nothing. `resume` refuses these sessions too."""
    sid = h.add_session("ses_bench", status="running", bench_id="bench_x")

    result = h.invoke("pause", sid)

    assert_exit(result, 1)
    assert f"Cannot pause session {sid}" in flat(result.output)
    assert "bench" in flat(result.output)
    assert h.session_status(sid) == "running"


@pytest.mark.parametrize("status", ["running", "paused"])
def test_abort_clears_the_private_session_a_killed_bench_left_behind(
    h: Harness, status: SessionStatus
) -> None:
    """A bench that was killed (SIGKILL, a power cut) never retires its session, so it stays
    `running` in `co-scientist list` for good. `abort` is the way to clear it, and it must say
    that a bench which is still alive is not stopped by it."""
    sid = h.add_session("ses_bench", status=status, bench_id="bench_x")

    result = h.invoke("abort", sid)

    assert_exit(result, 0)
    assert h.session_status(sid) == "aborted"
    out = flat(result.output)
    assert f"Aborted session={sid}" in out
    assert "bench" in out
    assert "not stopped" in out
    assert "Ctrl-C" in out


def test_abort_of_a_research_session_does_not_talk_about_benches(h: Harness) -> None:
    sid = h.add_session(status="running")

    result = h.invoke("abort", sid)

    assert_exit(result, 0)
    assert "bench" not in flat(result.output)


def test_abort_still_refuses_a_finished_benchs_session(h: Harness) -> None:
    sid = h.add_session("ses_bench", status="done", bench_id="bench_x")

    result = h.invoke("abort", sid)

    assert_exit(result, 1)
    assert f"Cannot abort session {sid}: it is done" in flat(result.output)
    assert h.session_status(sid) == "done"


def test_feedback_rejects_an_unknown_session(h: Harness) -> None:
    h.init_db()

    result = h.invoke("feedback", "ses_nope", "focus on metabolic pathways")

    assert_exit(result, 1)
    assert "No session ses_nope" in result.output


def test_feedback_is_recorded_for_a_known_session(h: Harness) -> None:
    sid = h.add_session()

    result = h.invoke("feedback", sid, "focus on metabolic pathways")

    assert_exit(result, 0)
    recorded = h.query(lambda conn: fb_repo.active_for_session(conn, sid))
    assert [f.text for f in recorded] == ["focus on metabolic pathways"]


@pytest.mark.parametrize(
    ("kind", "expected"), [("pin", "pinned"), ("rejection", "rejected")]
)
def test_feedback_pin_and_rejection_change_the_target_in_that_session(
    h: Harness, kind: str, expected: str
) -> None:
    sid = h.add_session("ses_a")
    hid = h.add_hypothesis(sid, "hyp_a")

    result = h.invoke("feedback", sid, "this one", "--kind", kind, "--target", hid)

    assert_exit(result, 0)
    assert h.hypothesis_state(hid) == expected
    assert h.feedback_for(sid) == [(kind, hid)]


@pytest.mark.parametrize("kind", ["pin", "rejection"])
def test_feedback_refuses_to_change_a_hypothesis_of_another_session(
    h: Harness, kind: str
) -> None:
    """`set_state` is not scoped to a session, so this used to pin or reject someone else's."""
    mine = h.add_session("ses_mine")
    other = h.add_session("ses_other")
    theirs = h.add_hypothesis(other, "hyp_theirs")

    result = h.invoke("feedback", mine, "no", "--kind", kind, "--target", theirs)

    assert_exit(result, 2)
    assert "No hypothesis hyp_theirs in session ses_mine" in flat(result.output)
    assert h.hypothesis_state(theirs) == "draft"
    assert h.feedback_for(mine) == []


def test_feedback_refuses_a_target_that_does_not_exist(h: Harness) -> None:
    """Any kind: a dangling target would be stored and never found again."""
    sid = h.add_session()

    result = h.invoke("feedback", sid, "about hyp_[x]", "--target", "hyp_[x]")

    assert_exit(result, 2)
    assert "No hypothesis hyp_[x] in session ses_seed" in flat(result.output)
    assert h.feedback_for(sid) == []


@pytest.mark.parametrize("kind", ["pin", "rejection"])
def test_feedback_pin_and_rejection_need_a_target(h: Harness, kind: str) -> None:
    """Without one the feedback was recorded and nothing was pinned or rejected."""
    sid = h.add_session()

    result = h.invoke("feedback", sid, "this one", "--kind", kind)

    assert_exit(result, 2)
    assert f"a {kind} needs a target" in flat(result.output)
    assert h.feedback_for(sid) == []


def test_feedback_that_is_about_no_hypothesis_needs_no_target(h: Harness) -> None:
    sid = h.add_session()

    result = h.invoke("feedback", sid, "prefer oral drugs", "--kind", "preference")

    assert_exit(result, 0)
    assert h.feedback_for(sid) == [("preference", None)]


@pytest.mark.parametrize("text", ["", "   ", "\t\n"], ids=["empty", "spaces", "whitespace"])
def test_feedback_refuses_a_text_of_nothing_but_whitespace(h: Harness, text: str) -> None:
    """The dashboard answers such a form with a 422. The CLI stored it, and it reached the
    agents' prompts as a directive that says nothing."""
    sid = h.add_session()

    result = h.invoke("feedback", sid, text)

    assert_exit(result, 2)
    assert "the text is empty" in flat(result.output)
    assert h.feedback_for(sid) == []


def test_feedback_text_is_stored_without_the_whitespace_around_it(h: Harness) -> None:
    sid = h.add_session()

    result = h.invoke("feedback", sid, "  focus on metabolic pathways \n")

    assert_exit(result, 0)
    recorded = h.query(lambda conn: fb_repo.active_for_session(conn, sid))
    assert [f.text for f in recorded] == ["focus on metabolic pathways"]


# What the CLI and the dashboard take as feedback is one rule: this table is run through both.
# (kind, names a hypothesis, text, taken)
FEEDBACK_RULE = [
    pytest.param("directive", False, "focus on lipids", True, id="directive"),
    pytest.param("preference", False, "prefer oral drugs", True, id="preference"),
    pytest.param("pin", True, "this one", True, id="pin"),
    pytest.param("rejection", True, "not this one", True, id="rejection"),
    pytest.param("directive", True, "about this one", True, id="directive-with-target"),
    pytest.param("pin", False, "this one", False, id="pin-without-target"),
    pytest.param("rejection", False, "not this one", False, id="rejection-without-target"),
    pytest.param("directive", False, "", False, id="empty-text"),
    pytest.param("directive", False, "   ", False, id="blank-text"),
    pytest.param("pin", True, "  ", False, id="pin-with-blank-text"),
]


@pytest.mark.parametrize(("kind", "names_one", "text", "taken"), FEEDBACK_RULE)
def test_the_cli_and_the_dashboard_take_the_same_feedback(
    h: Harness, kind: str, names_one: bool, text: str, taken: bool
) -> None:
    """A pin with no target was stored by the dashboard and pinned nothing, and blank text
    was stored by the CLI. Each refused only what the other accepted."""
    cli_sid, web_sid = h.add_session("ses_cli"), h.add_session("ses_web")
    cli_hyp = h.add_hypothesis(cli_sid, "hyp_cli")
    web_hyp = h.add_hypothesis(web_sid, "hyp_web")

    cli_args = ["feedback", cli_sid, text, "--kind", kind]
    cli = h.invoke(*cli_args, *(["--target", cli_hyp] if names_one else []))
    with TestClient(create_app(h.cfg), base_url=LOCAL_UI) as client:
        web = client.post(
            f"/api/sessions/{web_sid}/feedback",
            data={"text": text, "kind": kind, "target_id": web_hyp if names_one else ""},
        )

    assert (cli.exit_code == 0) == taken, cli.output
    assert (web.status_code == 200) == taken, web.text
    assert h.feedback_for(cli_sid) == ([(kind, cli_hyp if names_one else None)] if taken else [])
    assert h.feedback_for(web_sid) == ([(kind, web_hyp if names_one else None)] if taken else [])
    if not taken:
        assert web.status_code == 422
        assert cli.exit_code == 2


# A target is typed in the CLI and sent by a form that always sends the field, so both read it
# the same way: padding is not part of an id, and a blank one is no target at all.
# ("{hyp}" stands for the id of a real hypothesis of the session)
# (kind, the target as typed, taken)
FEEDBACK_TARGET_RULE = [
    pytest.param("directive", "", True, id="directive-with-empty-target"),
    pytest.param("directive", "   ", True, id="directive-with-blank-target"),
    pytest.param("directive", "\t\n", True, id="directive-with-whitespace-target"),
    pytest.param("directive", "  {hyp}  ", True, id="directive-with-padded-target"),
    pytest.param("pin", "  {hyp}  ", True, id="pin-with-padded-target"),
    pytest.param("rejection", "\t{hyp}\n", True, id="rejection-with-padded-target"),
    pytest.param("pin", "   ", False, id="pin-with-blank-target"),
    pytest.param("rejection", "\t\n", False, id="rejection-with-whitespace-target"),
]


@pytest.mark.parametrize(("kind", "typed", "taken"), FEEDBACK_TARGET_RULE)
def test_the_cli_and_the_dashboard_read_a_typed_target_the_same_way(
    h: Harness, kind: str, typed: str, taken: bool
) -> None:
    """The CLI refused `--target ""` and a padded id as "No hypothesis", and the dashboard
    refused a padded one the same way but took `""`. Both refused a pin with a blank target
    as an unknown hypothesis, not as a pin that names none."""
    cli_sid, web_sid = h.add_session("ses_cli"), h.add_session("ses_web")
    cli_hyp = h.add_hypothesis(cli_sid, "hyp_cli")
    web_hyp = h.add_hypothesis(web_sid, "hyp_web")

    cli = h.invoke(
        "feedback", cli_sid, "a note", "--kind", kind, "--target", typed.format(hyp=cli_hyp)
    )
    with TestClient(create_app(h.cfg), base_url=LOCAL_UI) as client:
        web = client.post(
            f"/api/sessions/{web_sid}/feedback",
            data={"text": "a note", "kind": kind, "target_id": typed.format(hyp=web_hyp)},
        )

    names_one = "{hyp}" in typed
    state = {"pin": "pinned", "rejection": "rejected"}.get(kind, "draft") if taken else "draft"
    assert (cli.exit_code, web.status_code) == ((0, 200) if taken else (2, 422)), (
        cli.output, web.text
    )
    assert h.feedback_for(cli_sid) == ([(kind, cli_hyp if names_one else None)] if taken else [])
    assert h.feedback_for(web_sid) == ([(kind, web_hyp if names_one else None)] if taken else [])
    assert h.hypothesis_state(cli_hyp) == h.hypothesis_state(web_hyp) == state
    if not taken:
        assert "needs a target" in cli.output
        assert "needs a target" in web.text


@pytest.mark.parametrize("target", [None, "", "   ", "\t\n"])
@pytest.mark.parametrize("kind", ["pin", "rejection"])
def test_a_pin_or_a_rejection_with_no_target_is_refused_by_the_rule_itself(
    kind: str, target: str | None
) -> None:
    """The rule must not depend on the caller having trimmed the target first."""
    assert "needs a target" in (human_feedback_problem(kind, target, "a note") or "")


def test_a_typed_target_is_the_id_without_its_padding() -> None:
    assert clean_target("  hyp_1\n") == "hyp_1"
    assert clean_target("hyp_1") == "hyp_1"
    assert clean_target("   ") is None
    assert clean_target("") is None
    assert clean_target(None) is None
    assert human_feedback_problem("pin", "  hyp_1  ", "a note") is None


def test_feedback_reports_an_unknown_session_before_an_unknown_target(h: Harness) -> None:
    h.init_db()

    result = h.invoke("feedback", "ses_nope", "x", "--target", "hyp_nope")

    assert_exit(result, 1)
    assert "No session ses_nope" in result.output


@pytest.mark.asyncio
async def test_set_status_reports_whether_a_session_matched(conn) -> None:
    await sess_repo.insert(conn, make_session("ses_known"))

    assert await sess_repo.set_status(conn, "ses_known", "paused") is True
    assert await sess_repo.set_status(conn, "ses_missing", "paused") is False
    fetched = await sess_repo.fetch(conn, "ses_known")
    assert fetched is not None
    assert fetched.status == "paused"


@pytest.mark.parametrize("action", ["pause", "resume", "abort"])
def test_web_status_endpoints_return_404_for_an_unknown_session(h: Harness, action: str) -> None:
    h.init_db()

    with TestClient(create_app(h.cfg), base_url=LOCAL_UI) as client:
        response = client.post(f"/api/sessions/ses_nope/{action}")

    assert response.status_code == 404


@pytest.mark.parametrize(
    ("action", "before", "after"),
    [
        ("pause", "running", "paused"),
        ("resume", "paused", "running"),
        ("abort", "running", "aborted"),
    ],
)
def test_web_status_endpoints_update_a_known_session(
    h: Harness, action: str, before: SessionStatus, after: SessionStatus
) -> None:
    sid = h.add_session(status=before)

    with TestClient(create_app(h.cfg), base_url=LOCAL_UI) as client:
        response = client.post(f"/api/sessions/{sid}/{action}")

    assert response.status_code == 200
    assert h.session_status(sid) == after


@pytest.mark.parametrize("action, status", [("pause", "running"), ("resume", "paused")])
def test_web_pause_and_resume_refuse_a_benchs_private_session(
    h: Harness, action: str, status: SessionStatus
) -> None:
    """Nothing acts on the status of a bench's private session, so an answer of success
    would change a status for nothing."""
    sid = h.add_session("ses_bench", status=status, bench_id="bench_x")

    with TestClient(create_app(h.cfg), base_url=LOCAL_UI) as client:
        response = client.post(f"/api/sessions/{sid}/{action}")

    assert response.status_code == 409
    assert "bench" in response.json()["detail"]
    assert h.session_status(sid) == status


@pytest.mark.parametrize("status", ["running", "paused"])
def test_web_abort_clears_the_private_session_a_killed_bench_left_behind(
    h: Harness, status: SessionStatus
) -> None:
    """The same rule as `co-scientist abort`: it clears the row, and the answer says that a
    bench which is still alive keeps going."""
    sid = h.add_session("ses_bench", status=status, bench_id="bench_x")

    with TestClient(create_app(h.cfg), base_url=LOCAL_UI) as client:
        response = client.post(f"/api/sessions/{sid}/abort")

    assert response.status_code == 200
    body = response.json()
    assert body["ok"] is True
    assert "not stopped" in body["note"]
    assert "Ctrl-C" in body["note"]
    assert h.session_status(sid) == "aborted"


def test_web_abort_of_a_research_session_has_no_bench_note(h: Harness) -> None:
    sid = h.add_session(status="running")

    with TestClient(create_app(h.cfg), base_url=LOCAL_UI) as client:
        response = client.post(f"/api/sessions/{sid}/abort")

    assert response.status_code == 200
    assert response.json() == {"ok": True}


def test_web_abort_still_refuses_a_finished_benchs_session(h: Harness) -> None:
    sid = h.add_session("ses_bench", status="done", bench_id="bench_x")

    with TestClient(create_app(h.cfg), base_url=LOCAL_UI) as client:
        response = client.post(f"/api/sessions/{sid}/abort")

    assert response.status_code == 409
    assert "done" in response.json()["detail"]
    assert h.session_status(sid) == "done"


# --------------------------------------------------------------------------- #
# Config files: a named file must exist, and a broken one is reported cleanly.


@pytest.mark.parametrize("flag", ["--config", "-c"])
def test_explicit_config_that_does_not_exist_is_a_usage_error(h: Harness, flag: str) -> None:
    result = h.invoke_raw(flag, "does-not-exist.toml", "estimate")

    assert_exit(result, 2)
    assert "does-not-exist.toml" in flat(result.output)


def test_explicit_config_that_is_a_directory_is_a_usage_error(
    h: Harness, tmp_path: Path
) -> None:
    result = h.invoke_raw("--config", str(tmp_path), "estimate")

    assert_exit(result, 2)


def test_malformed_config_names_the_file_and_the_problem(h: Harness) -> None:
    Path("bad.toml").write_text("[storage\ndata_dir = 'x'\n", encoding="utf-8")

    result = h.invoke_raw("--config", "bad.toml", "estimate")

    assert_exit(result, 2)
    output = flat(result.output)
    assert "error: bad.toml:" in output
    assert "line 1" in output


def test_malformed_config_error_is_not_folded_mid_path(
    h: Harness, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(cli_mod.console, "_width", 30)
    name = "a-rather-long-config-file-name.toml"
    Path(name).write_text("[storage\n", encoding="utf-8")

    result = h.invoke_raw("--config", name, "estimate")

    assert_exit(result, 2)
    assert f"error: {name}: " in result.output


def test_malformed_config_is_reported_even_for_help(h: Harness) -> None:
    Path("bad.toml").write_text("[storage\n", encoding="utf-8")

    result = h.invoke_raw("--config", "bad.toml", "run", "--help")

    assert_exit(result, 2)
    assert "error: bad.toml:" in flat(result.output)


def test_malformed_implicit_config_names_that_file(h: Harness) -> None:
    Path("co-scientist.toml").write_text("not = [valid\n", encoding="utf-8")

    result = h.invoke("estimate")

    assert_exit(result, 2)
    output = flat(result.output)
    assert "error:" in output
    assert "co-scientist.toml:" in output


def test_load_config_names_the_malformed_file(h: Harness) -> None:
    # `h` points HOME and the cwd at empty dirs, so no real config layer is read first.
    bad = Path("bad.toml")
    bad.write_text("[storage\n", encoding="utf-8")

    with pytest.raises(ConfigError, match=r"bad\.toml: "):
        load_config(bad)


# --------------------------------------------------------------------------- #
# Commands that touch the database apply pending migrations first.


@pytest.mark.parametrize(
    ("argv", "code", "message"),
    [
        pytest.param(["list"], 0, "No sessions yet", id="list"),
        pytest.param(["status", "ses_x"], 1, "No session ses_x", id="status"),
        pytest.param(["report", "ses_x"], 1, "No session ses_x", id="report"),
        pytest.param(["pause", "ses_x"], 1, "No session ses_x", id="pause"),
        pytest.param(["abort", "ses_x"], 1, "No session ses_x", id="abort"),
        pytest.param(["resume", "ses_x"], 1, "No session ses_x", id="resume"),
        pytest.param(["feedback", "ses_x", "text"], 1, "No session ses_x", id="feedback"),
    ],
)
def test_db_commands_work_on_a_pristine_data_dir(
    h: Harness, argv: list[str], code: int, message: str
) -> None:
    assert not h.cfg.data_dir.exists()

    result = h.invoke(*argv)

    assert_exit(result, code)
    assert message in result.output
    assert "sessions" in h.query(db_mod.table_names)


@pytest.mark.parametrize("argv", [["list", "--help"], ["run", "--help"], ["version"], ["estimate"]])
def test_commands_that_do_not_touch_the_db_leave_the_data_dir_alone(
    h: Harness, argv: list[str]
) -> None:
    result = h.invoke(*argv)

    assert_exit(result, 0)
    assert not h.cfg.data_dir.exists()


class FakeSupervisor:
    """Touches the database the way the real Supervisor does first, and never calls a model."""

    def __init__(self, cfg: Config) -> None:
        self.cfg = cfg

    async def run_session(self, goal: str, *, resume_session_id: str | None = None, **kwargs):
        conn = await db_mod.connect(self.cfg)
        try:
            if resume_session_id is None:
                await sess_repo.insert(conn, make_session("ses_fake", goal=goal))
                return "ses_fake"
            await sess_repo.fetch(conn, resume_session_id)
            return resume_session_id
        finally:
            await conn.close()


# --------------------------------------------------------------------------- #
# Numeric options: a value that cannot mean anything is refused, and a zero that
# can is honoured instead of being read as "not given".


def _spy_on_the_supervisor(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    """Replace the Supervisor with one that records how `run` set it up."""
    calls: list[dict[str, Any]] = []

    class Spy:
        def __init__(self, cfg: Config) -> None:
            self.cfg = cfg

        async def run_session(self, goal: str, **kwargs: Any) -> str:
            calls.append({
                "concurrency": self.cfg.run.concurrency,
                "budget_usd": self.cfg.run.budget_usd,
                **kwargs,
            })
            return "ses_spy"

    monkeypatch.setattr(cli_mod, "_require_backend", lambda cfg: None)
    monkeypatch.setattr("co_scientist.agents.supervisor.Supervisor", Spy)
    return calls


@pytest.mark.parametrize(
    ("option", "value"),
    [
        ("--n", "0"), ("--n", "-1"),
        ("--concurrency", "0"), ("--concurrency", "-2"),
        ("--wall-clock", "0"), ("--wall-clock", "-5"),
        # Past the ceiling, `now + timedelta(seconds=...)` overflows: a traceback.
        ("--wall-clock", str(WALL_CLOCK_CEILING_SECONDS + 1)),
        ("--wall-clock", "99999999999999"),
        ("--budget-usd", "0"), ("--budget-usd", "-1"),
        # nan never compares greater than anything, so a nan cap would never trip.
        ("--budget-usd", "nan"), ("--budget-usd", "inf"),
    ],
)
def test_run_refuses_a_number_that_cannot_be_right(
    h: Harness, monkeypatch: pytest.MonkeyPatch, option: str, value: str
) -> None:
    calls = _spy_on_the_supervisor(monkeypatch)

    result = h.invoke("run", "a goal", option, value)

    assert_exit(result, 2)
    assert option in flat(result.output)
    assert calls == []


def test_run_accepts_the_longest_wall_clock_there_is(
    h: Harness, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = _spy_on_the_supervisor(monkeypatch)

    result = h.invoke("run", "a goal", "--wall-clock", str(WALL_CLOCK_CEILING_SECONDS))

    assert_exit(result, 0)
    assert calls[0]["wall_clock_seconds"] == WALL_CLOCK_CEILING_SECONDS


def test_run_passes_its_numeric_options_on(h: Harness, monkeypatch: pytest.MonkeyPatch) -> None:
    calls = _spy_on_the_supervisor(monkeypatch)

    result = h.invoke(
        "run", "a goal", "--n", "5", "--wall-clock", "60", "--budget-usd", "1.5",
        "--concurrency", "2",
    )

    assert_exit(result, 0)
    assert calls == [
        {"concurrency": 2, "budget_usd": 1.5, "preferences_text": None,
         "n_initial": 5, "wall_clock_seconds": 60}
    ]


@pytest.mark.parametrize(
    ("option", "value"),
    [
        ("--n", "0"), ("--n", "-1"),
        ("--matches", "-1"),
        ("--budget-per-candidate", "0"), ("--budget-per-candidate", "nan"),
        ("--judge-budget", "-1"), ("--judge-budget", "inf"),
    ],
)
@pytest.mark.usefixtures("backends_ready")
def test_bench_refuses_a_number_that_cannot_be_right(
    h: Harness, monkeypatch: pytest.MonkeyPatch, option: str, value: str
) -> None:
    ran: list[object] = []

    async def fake_run_bench(cfg, **kwargs):
        ran.append(kwargs)

    monkeypatch.setattr("co_scientist.bench.run_bench", fake_run_bench)

    result = h.invoke(
        "bench", "G", "-c", "a=claude_cli:x", "-c", "b=claude_cli:y", option, value
    )

    assert_exit(result, 2)
    assert option in flat(result.output)
    assert ran == []


def _spy_on_uvicorn(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    served: dict[str, Any] = {}
    monkeypatch.setattr("uvicorn.run", lambda app, **kwargs: served.update(app=app, **kwargs))
    return served


def test_serve_port_zero_is_a_port_not_a_missing_option(
    h: Harness, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`port or default` read 0 (the OS picks a free port) as unset and served on 7878."""
    served = _spy_on_uvicorn(monkeypatch)

    result = h.invoke("serve", "--port", "0")

    assert_exit(result, 0)
    assert served["port"] == 0
    assert served["host"] == h.cfg.web_ui.host


def test_serve_without_options_uses_the_configured_host_and_port(
    h: Harness, monkeypatch: pytest.MonkeyPatch
) -> None:
    served = _spy_on_uvicorn(monkeypatch)

    result = h.invoke("serve")

    assert_exit(result, 0)
    assert (served["host"], served["port"]) == (h.cfg.web_ui.host, h.cfg.web_ui.port)


@pytest.mark.parametrize(
    ("option", "value"),
    [("--port", "-1"), ("--port", "65536"), ("--host", ""), ("--host", "   ")],
)
def test_serve_refuses_a_port_or_host_that_cannot_be_bound(
    h: Harness, monkeypatch: pytest.MonkeyPatch, option: str, value: str
) -> None:
    """An empty host is not "unset": handed to the server it would bind every interface."""
    served = _spy_on_uvicorn(monkeypatch)

    result = h.invoke("serve", option, value)

    assert_exit(result, 2)
    assert option in flat(result.output)
    assert served == {}


@pytest.mark.parametrize("port", ["-1", "0", "1", "65535", "65536"])
def test_serve_takes_the_same_ports_from_the_config_file_and_from_the_option(
    h: Harness, monkeypatch: pytest.MonkeyPatch, port: str
) -> None:
    """One rule for both. Port 0 (the OS picks a free port) is accepted by `--port`, and the
    config file refused the same value."""
    served = _spy_on_uvicorn(monkeypatch)

    by_option = h.invoke("serve", "--port", port)
    served_by_option = dict(served)
    served.clear()
    h.overlay.write_text(
        h.overlay.read_text(encoding="utf-8") + f"\n[web_ui]\nport = {port}\n", encoding="utf-8"
    )
    by_config = h.invoke("serve")

    assert by_option.exit_code == by_config.exit_code, (by_option.output, by_config.output)
    assert_exit(by_config, 0 if port in ("0", "1", "65535") else 2)
    assert served.get("port") == served_by_option.get("port")


@pytest.mark.parametrize("host", ['""', '"   "'])
def test_serve_refuses_a_blank_host_from_the_config_file(
    h: Harness, monkeypatch: pytest.MonkeyPatch, host: str
) -> None:
    """The `--host` check sits on the option, so a blank `[web_ui] host` went round it
    and `serve` bound every interface of a dashboard that has no login."""
    served = _spy_on_uvicorn(monkeypatch)
    h.overlay.write_text(
        h.overlay.read_text(encoding="utf-8") + f"\n[web_ui]\nhost = {host}\n", encoding="utf-8"
    )

    result = h.invoke("serve")

    assert_exit(result, 2)
    assert "web_ui.host" in flat(result.output)
    assert served == {}


def test_run_applies_migrations_before_the_supervisor_starts(
    h: Harness, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(cli_mod, "_require_backend", lambda cfg: None)
    monkeypatch.setattr("co_scientist.agents.supervisor.Supervisor", FakeSupervisor)

    result = h.invoke("run", "a goal")

    assert_exit(result, 0)
    assert "Done." in result.output


def _stopped_by(reason: str | None) -> type[FakeSupervisor]:
    """A supervisor whose run ends the way the real one records it: a `session_done` event."""

    class Stopped(FakeSupervisor):
        async def run_session(
            self, goal: str, *, resume_session_id: str | None = None, **kwargs: Any
        ) -> str:
            session_id: str = await super().run_session(
                goal, resume_session_id=resume_session_id, **kwargs
            )
            conn = await db_mod.connect(self.cfg)
            try:
                await events_repo.emit(
                    conn, session_id=session_id, task_id=None, agent=None,
                    event="session_done", payload={"stop_reason": reason},
                )
            finally:
                await conn.close()
            return session_id

    return Stopped


def test_run_says_when_the_wall_clock_ended_it(
    h: Harness, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A run cut short at the wall clock printed the same `Done.` as one whose ranking had settled,
    and under a subscription the wall clock is the usual way a run ends. `resume` carries on."""
    monkeypatch.setattr(cli_mod, "_require_backend", lambda cfg: None)
    monkeypatch.setattr("co_scientist.agents.supervisor.Supervisor", _stopped_by("wall_clock"))

    result = h.invoke("run", "a goal")

    assert_exit(result, 0)
    out = flat(result.output)
    assert "Stopped at the wall-clock limit, before the ranking settled." in out
    assert "`co-scientist resume ses_fake` carries on." in out
    assert out.index("Done.") < out.index("Stopped at") < out.index("View report")


def test_run_does_not_promise_a_resume_that_a_spent_budget_would_stop_at_once(
    h: Harness, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`resume` gives a run a fresh wall clock but not a fresh budget, which is the whole
    session's, so a session that stopped at its budget stops again at once."""
    monkeypatch.setattr(cli_mod, "_require_backend", lambda cfg: None)
    monkeypatch.setattr("co_scientist.agents.supervisor.Supervisor", _stopped_by("budget"))

    result = h.invoke("run", "a goal")

    assert_exit(result, 0)
    out = flat(result.output)
    assert "Stopped at the budget, before the ranking settled." in out
    assert "whole session" in out and "stop again at once" in out
    assert "carries on" not in out
    assert out.index("Done.") < out.index("Stopped at") < out.index("View report")


@pytest.mark.parametrize("reason", ["elo_stable", "idle", "external", None])
def test_run_says_nothing_extra_when_the_ranking_settled_or_it_was_stopped_by_hand(
    h: Harness, monkeypatch: pytest.MonkeyPatch, reason: str | None
) -> None:
    monkeypatch.setattr(cli_mod, "_require_backend", lambda cfg: None)
    monkeypatch.setattr("co_scientist.agents.supervisor.Supervisor", _stopped_by(reason))

    result = h.invoke("run", "a goal")

    assert_exit(result, 0)
    assert "Stopped at" not in result.output


def test_resume_says_when_a_limit_ended_it_too(
    h: Harness, monkeypatch: pytest.MonkeyPatch
) -> None:
    sid = h.add_session("ses_known", status="done")
    monkeypatch.setattr(cli_mod, "_require_backend", lambda cfg: None)
    monkeypatch.setattr("co_scientist.agents.supervisor.Supervisor", _stopped_by("wall_clock"))

    result = h.invoke("resume", sid)

    assert_exit(result, 0)
    assert "Stopped at the wall-clock limit" in flat(result.output)


def test_status_records_why_the_last_run_stopped(h: Harness) -> None:
    sid = h.add_session("ses_done", status="done")
    bare = json.loads(h.invoke("status", sid).output)
    h.query(
        lambda conn: events_repo.emit(
            conn, session_id=sid, task_id=None, agent=None,
            event="session_done", payload={"stop_reason": "budget"},
        )
    )

    stopped = json.loads(h.invoke("status", sid).output)
    # A session that was resumed has one `session_done` per run: the last run's is the one.
    h.query(
        lambda conn: events_repo.emit(
            conn, session_id=sid, task_id=None, agent=None,
            event="session_done", payload={"stop_reason": "elo_stable"},
        )
    )
    resumed = json.loads(h.invoke("status", sid).output)

    assert bare["stop_reason"] is None
    assert stopped["stop_reason"] == "budget"
    assert resumed["stop_reason"] == "elo_stable"


@pytest.mark.parametrize("state", ["running", "failed", "paused"])
def test_status_gives_no_stop_reason_for_a_session_that_is_not_done(
    h: Harness, state: SessionStatus
) -> None:
    """A session resumed after a run that hit its wall clock is `running` and still has that run's
    `session_done`; one whose next run failed is `failed` with it too. A reader of `--json` could
    not tell that reason from the current one."""
    sid = h.add_session("ses_again", status=state)
    h.query(
        lambda conn: events_repo.emit(
            conn, session_id=sid, task_id=None, agent=None,
            event="session_done", payload={"stop_reason": "wall_clock"},
        )
    )

    assert json.loads(h.invoke("status", sid).output)["stop_reason"] is None


class FoundNothingSupervisor(FakeSupervisor):
    """A run whose every generation call failed: its session ends `failed` and is returned."""

    async def run_session(self, goal: str, *, resume_session_id: str | None = None, **kwargs):
        session_id = await super().run_session(
            goal, resume_session_id=resume_session_id, **kwargs
        )
        conn = await db_mod.connect(self.cfg)
        try:
            await sess_repo.mark_failed(conn, session_id)
        finally:
            await conn.close()
        return session_id


class RaisingSupervisor:
    """A backend error that outlived its retries, a wrong model name, an expired login."""

    def __init__(self, cfg: Config) -> None:
        self.cfg = cfg

    async def run_session(self, goal: str, **kwargs: Any) -> str:
        raise RuntimeError("claude error [error_during_execution]: invalid model name")


def test_run_exits_1_when_the_run_produced_no_hypothesis(
    h: Harness, monkeypatch: pytest.MonkeyPatch
) -> None:
    """It printed "Done." and exited 0 for a run whose every generation call had failed."""
    monkeypatch.setattr(cli_mod, "_require_backend", lambda cfg: None)
    monkeypatch.setattr("co_scientist.agents.supervisor.Supervisor", FoundNothingSupervisor)

    result = h.invoke("run", "a goal")

    assert_exit(result, 1)
    output = flat(result.output)
    assert "No hypotheses were produced" in output
    assert "ses_fake" in output
    assert "start a new run" in output, "a failed session has nothing to resume"
    assert "Done." not in output
    assert "View report" not in output
    assert h.session_status("ses_fake") == "failed"


def test_resume_exits_1_when_the_run_still_has_no_hypothesis(
    h: Harness, monkeypatch: pytest.MonkeyPatch
) -> None:
    sid = h.add_session("ses_known", status="done")
    monkeypatch.setattr(cli_mod, "_require_backend", lambda cfg: None)
    monkeypatch.setattr("co_scientist.agents.supervisor.Supervisor", FoundNothingSupervisor)

    result = h.invoke("resume", sid)

    assert_exit(result, 1)
    output = flat(result.output)
    assert "No hypotheses were produced" in output
    assert "Done." not in output


class _SpyLog:
    """`cli.log` is cached on first use, before a test's output is captured: spy on the call."""

    def __init__(self) -> None:
        self.errors: list[tuple[str, dict[str, Any]]] = []

    def error(self, event: str, **fields: Any) -> None:
        self.errors.append((event, fields))


@pytest.mark.parametrize("command", [["run", "a goal"], ["resume", "ses_known"]])
def test_a_run_that_raises_says_what_stopped_it_in_two_lines(
    h: Harness, monkeypatch: pytest.MonkeyPatch, command: list[str]
) -> None:
    """A backend error printed a screen of traceback, with the reason on its last line."""
    h.add_session("ses_known", status="done")
    spy = _SpyLog()
    monkeypatch.setattr(cli_mod, "log", spy)
    monkeypatch.setattr(cli_mod, "_require_backend", lambda cfg: None)
    monkeypatch.setattr("co_scientist.agents.supervisor.Supervisor", RaisingSupervisor)

    result = h.invoke(*command)

    assert_exit(result, 1)
    output = flat(result.output)
    assert (
        "The run stopped: RuntimeError: claude error [error_during_execution]: invalid model name"
        in output
    )
    assert "doctor" in output
    assert "Traceback" not in output
    (event, fields), = spy.errors
    assert event == "run_failed", "the traceback goes to the log"
    assert isinstance(fields["exc_info"], RuntimeError)


def test_verbose_leaves_the_traceback_of_a_run_that_raises(
    h: Harness, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(cli_mod, "_require_backend", lambda cfg: None)
    monkeypatch.setattr("co_scientist.agents.supervisor.Supervisor", RaisingSupervisor)

    result = h.invoke("-v", "run", "a goal")

    assert isinstance(result.exception, RuntimeError)
    assert "The run stopped" not in result.output


def test_resume_hands_a_known_session_to_the_supervisor(
    h: Harness, monkeypatch: pytest.MonkeyPatch
) -> None:
    sid = h.add_session("ses_known", status="aborted")
    monkeypatch.setattr(cli_mod, "_require_backend", lambda cfg: None)
    monkeypatch.setattr("co_scientist.agents.supervisor.Supervisor", FakeSupervisor)

    result = h.invoke("resume", sid)

    assert_exit(result, 0)
    assert "Done." in result.output


def test_resume_refuses_a_benchs_private_session(h: Harness, monkeypatch: pytest.MonkeyPatch) -> None:
    """`co-scientist list` shows it, and resuming it would requeue the bench's cancelled
    generation calls and run them as a research session."""
    sid = h.add_session("ses_bench", status="done", bench_id="bench_x")
    monkeypatch.setattr(cli_mod, "_require_backend", lambda cfg: None)

    result = h.invoke("resume", sid)

    assert_exit(result, 1)
    assert "bench" in flat(result.output)
    assert "Traceback" not in result.output
    assert h.session_status(sid) == "done"


def test_resume_reports_an_unknown_session_before_it_checks_the_backend(
    h: Harness, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With no key set the backend check came first, so a mistyped id was answered
    with a complaint about credentials, and with one set it died in a traceback."""
    h.init_db()

    def backend_check(cfg) -> None:
        raise AssertionError("the backend was checked for a session that does not exist")

    monkeypatch.setattr(cli_mod, "_require_backend", backend_check)

    result = h.invoke("resume", "ses_typo")

    assert_exit(result, 1)
    assert "No session ses_typo" in result.output
    assert "Traceback" not in result.output


@pytest.fixture
def live_run(h: Harness, monkeypatch: pytest.MonkeyPatch):
    """Another `co-scientist` process that is running the session: it holds the lock."""
    monkeypatch.setattr(cli_mod, "_require_backend", lambda cfg: None)
    held: list[SessionLock] = []

    def running(sid: str) -> None:
        lock = SessionLock(h.cfg, sid)
        assert lock.acquire()
        held.append(lock)

    yield running
    for lock in held:
        lock.release()


def test_resume_unpauses_a_session_that_another_process_is_running(
    h: Harness, live_run
) -> None:
    """`pause` leaves the run alive and asleep until the status changes. Starting a
    second loop beside it doubled its work and its spend."""
    sid = h.add_session(status="paused")
    live_run(sid)

    result = h.invoke("resume", sid)

    assert_exit(result, 0)
    assert "another process" in flat(result.output)
    assert h.session_status(sid) == "running"


def test_resume_does_not_overwrite_an_abort_that_lands_before_it_unpauses(
    h: Harness, live_run, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`resume` saw `paused`, an `abort` came in, and the unpause then wrote `running` over
    `aborted` and said the run carries on. The write must itself check the status."""
    sid = h.add_session(status="paused")
    live_run(sid)
    real_set_status = sess_repo.set_status

    async def abort_lands_first(conn, session_id: str, status: str, **kwargs):
        if status == "running":              # the unpause
            await real_set_status(conn, session_id, "aborted")
        return await real_set_status(conn, session_id, status, **kwargs)

    monkeypatch.setattr(sess_repo, "set_status", abort_lands_first)

    result = h.invoke("resume", sid)

    assert h.session_status(sid) == "aborted"
    assert_exit(result, 1)
    assert "aborted" in flat(result.output)
    assert "Resumed" not in result.output


def test_resume_reports_a_session_that_is_gone_when_it_unpauses(
    h: Harness, live_run, monkeypatch: pytest.MonkeyPatch
) -> None:
    sid = h.add_session(status="paused")
    live_run(sid)
    real_set_status = sess_repo.set_status

    async def deleted_first(conn, session_id: str, status: str, **kwargs):
        await conn.execute("DELETE FROM sessions WHERE id = ?", (session_id,))
        await conn.commit()
        return await real_set_status(conn, session_id, status, **kwargs)

    monkeypatch.setattr(sess_repo, "set_status", deleted_first)

    result = h.invoke("resume", sid)

    assert_exit(result, 1)
    assert f"No session {sid}" in result.output
    assert "Resumed" not in result.output


@pytest.mark.parametrize("status", ["running", "aborted"])
def test_resume_refuses_a_session_another_process_is_still_running(
    h: Harness, live_run, status: SessionStatus
) -> None:
    sid = h.add_session(status=status)
    live_run(sid)

    result = h.invoke("resume", sid)

    assert_exit(result, 1)
    output = flat(result.output)
    assert "already running in another process" in output
    assert status in output
    assert h.session_status(sid) == status
    assert "Done." not in output


@pytest.mark.usefixtures("backends_ready")
def test_bench_applies_pending_migrations_before_running(
    h: Harness, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An upgrade that adds migrations must not need a manual `init` before `bench`."""
    h.init_db()

    async def downgrade(conn) -> None:
        await conn.executescript(
            "DROP TABLE bench_matches; DROP TABLE bench_candidates; DROP TABLE bench_runs;"
            "DELETE FROM schema_migrations WHERE version >= 3;"
        )

    h.query(downgrade)

    async def fake_run_bench(cfg, *, candidates, **kwargs) -> BenchOutcome:
        conn = await db_mod.connect(cfg)
        try:
            # Columns added by migrations 0004 and 0005 respectively.
            await conn.execute("SELECT goldset_label FROM bench_runs")
            await conn.execute("SELECT mode FROM bench_candidates")
        finally:
            await conn.close()
        return bench_outcome(candidates)

    monkeypatch.setattr("co_scientist.bench.run_bench", fake_run_bench)

    result = h.invoke("bench", "a goal", "-c", "a=openrouter:m1", "-c", "b=openrouter:m2")

    assert_exit(result, 0)


def test_web_app_creates_the_database_on_startup(h: Harness) -> None:
    assert not h.cfg.data_dir.exists()

    with TestClient(create_app(h.cfg), base_url=LOCAL_UI) as client:
        assert client.get("/").status_code == 200
        assert client.get("/api/sessions/ses_nope").status_code == 404


# --------------------------------------------------------------------------- #
# Bad option values are rejected at parse time, before any work starts.


@pytest.mark.parametrize("target", ["nope.txt", "."], ids=["missing", "directory"])
def test_run_rejects_an_unusable_preferences_file_before_the_estimate(
    h: Harness, monkeypatch: pytest.MonkeyPatch, target: str
) -> None:
    monkeypatch.setattr(cli_mod, "_require_backend", lambda cfg: None)

    result = h.invoke("run", "a goal", "--preferences-file", target)

    assert_exit(result, 2)
    assert "Pre-flight estimate" not in result.output


def test_run_passes_the_preferences_file_text_to_the_supervisor(
    h: Harness, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: dict = {}

    class RecordingSupervisor(FakeSupervisor):
        async def run_session(self, goal: str, **kwargs):
            seen.update(kwargs)
            return await super().run_session(goal, **kwargs)

    monkeypatch.setattr(cli_mod, "_require_backend", lambda cfg: None)
    monkeypatch.setattr("co_scientist.agents.supervisor.Supervisor", RecordingSupervisor)
    Path("prefs.txt").write_text("prefer oral drugs\n", encoding="utf-8")

    result = h.invoke("run", "a goal", "--preferences-file", "prefs.txt")

    assert_exit(result, 0)
    assert seen["preferences_text"] == "prefer oral drugs\n"


def test_report_rejects_an_unknown_format(h: Harness) -> None:
    sid = h.add_session(overview="# Overview\n")

    result = h.invoke("report", sid, "--format", "xml")

    assert_exit(result, 2)
    output = flat(result.output)
    assert "xml" in output
    assert "md" in output
    assert "json" in output
    assert "# Overview" not in result.output


def test_report_json_format_carries_the_overview_verbatim(h: Harness) -> None:
    overview = "# Overview\n\nsupported by [hyp_0123456789abcdef], array[/path]\n"
    sid = h.add_session(overview=overview)

    result = h.invoke("report", sid, "--format", "json")

    assert_exit(result, 0)
    payload = json.loads(result.output)
    assert payload["session_id"] == sid
    assert payload["content"] == overview


# --------------------------------------------------------------------------- #
# Help text and table headers say what is true.


def _bench_option_help(name: str) -> str:
    # Duck-typed: recent typer builds its own command classes, not click's.
    bench = cast(Any, get_command(cli_mod.app)).commands["bench"]
    option = next(p for p in bench.params if p.name == name)
    return str(option.help or "")


def test_bench_preset_help_names_every_registered_preset() -> None:
    """The help text hard-codes the names (importing the registry would load the whole
    agent stack on every CLI start), so this fails when the two drift apart."""
    help_text = _bench_option_help("preset")

    for name in PRESETS:
        assert re.search(rf"(?<![\w-]){re.escape(name)}(?![\w-])", help_text), name


def test_bench_candidate_help_keeps_the_mode_suffix(
    h: Harness, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Typer renders help on its own console; keep it wide so no word is folded.
    monkeypatch.setattr("typer.rich_utils.MAX_WIDTH", 200)

    result = h.invoke("bench", "--help")

    assert_exit(result, 0)
    assert "label=backend:model[@mode]" in flat(result.output)


def test_bench_candidate_error_keeps_the_mode_suffix(h: Harness) -> None:
    result = h.invoke("bench", "a goal", "-c", "nonsense")

    assert_exit(result, 2)
    assert "label=backend:model[@mode], got 'nonsense'" in flat(result.output)


def test_tools_help_only_claims_what_exists(h: Harness) -> None:
    result = h.invoke("tools", "--help")

    assert_exit(result, 0)
    output = flat(result.output)
    assert "invocation" not in output
    assert "list" in output


@pytest.mark.usefixtures("backends_ready")
def test_bench_table_labels_latency_as_the_mean(
    h: Harness, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def fake_run_bench(cfg, *, candidates, **kwargs) -> BenchOutcome:
        return bench_outcome(candidates, mean_latency_ms=1234)

    monkeypatch.setattr("co_scientist.bench.run_bench", fake_run_bench)

    result = h.invoke("bench", "a goal", "-c", "a=openrouter:m1", "-c", "b=openrouter:m2")

    assert_exit(result, 0)
    assert "mean_ms" in result.output
    assert "p50" not in result.output
    assert "1234" in result.output
