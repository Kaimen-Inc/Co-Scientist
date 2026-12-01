"""Typer CLI entrypoint.

Commands: init, doctor, list, status, run, resume, pause, abort, feedback, report,
serve, estimate, eval, bench, tools list, version. All commands resolve config the
same way; secrets come from env.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import math
import os
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import NoReturn, cast, get_args

import typer
from rich.console import Console
from rich.markup import escape
from rich.table import Table

from .config import WALL_CLOCK_CEILING_SECONDS, ConfigError, load_config
from .evals.runner import agents_with_fixtures, run_agent, run_all, scored_fixtures
from .logging import get_logger, setup_logging
from .models import FeedbackKind
from .models.session import BENCH_ABORT_NOTE
from .storage import db as db_mod

VERSION = "0.1.0"

# Resolved once so the `eval` help and its check cannot disagree about what exists.
_EVAL_AGENTS = agents_with_fixtures()

# The values an option accepts, shared by its check and its help text.
_FEEDBACK_KINDS = get_args(FeedbackKind)
_REPORT_FORMATS = ("md", "json")

app = typer.Typer(
    help="AI Co-Scientist — multi-agent hypothesis generation, ranking, and synthesis.",
    no_args_is_help=True,
    add_completion=False,
)
tools_app = typer.Typer(
    help="List the registered tools and which agents can call them.", no_args_is_help=True
)
app.add_typer(tools_app, name="tools")

# Everything printed through `console` is Rich markup. Text that did not come from
# this file (goals, tool descriptions, subprocess output, user input) goes through
# `escape()` first, or `[gene]` is read as a style tag and silently dropped, and
# `array[/x]` raises MarkupError. Emoji codes are off for the same reason: a goal
# such as "dilute 1:100:1000" must not turn into an emoji.
console = Console(emoji=False)
# For a message that must not land in the data a command prints (`eval` prints JSON).
err_console = Console(stderr=True, emoji=False)
log = get_logger("cli")


def _common_setup(config_file: Path | None = None, verbose: bool = False) -> tuple:
    setup_logging("DEBUG" if verbose else "INFO")
    try:
        cfg = load_config(config_file)
    except ConfigError as e:
        # soft_wrap: a long path must not be folded mid-name by Rich.
        console.print(f"[red]error:[/red] {escape(str(e))}", soft_wrap=True)
        raise typer.Exit(2) from e
    return cfg, log


@app.callback()
def _main(
    ctx: typer.Context,
    config_file: Path | None = typer.Option(
        None, "--config", "-c", exists=True, dir_okay=False,
        help="Path to an extra TOML config to overlay.",
    ),
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Verbose (DEBUG) logging."),
) -> None:
    ctx.obj = _common_setup(config_file, verbose)


def _require_backend(cfg) -> None:
    """Abort early if the configured backend has no usable credentials."""
    from .llm.provider import check_models

    # A warning, not a refusal: the check is a naming heuristic, and an exotic
    # but valid endpoint should not be blocked by it. Printed here because this
    # runs before every session, and the alternative is finding out at the first
    # model call — a 404 once the session is already going.
    for problem in check_models(cfg):
        console.print(f"[yellow]warning:[/yellow] {escape(problem)}")

    _require_ready(cfg)


def _require_ready(cfg, *, used_by: str | None = None) -> None:
    """Exit 1 with the reason unless the backend `cfg` selects can be used.

    `used_by` says who asked for the backend when it is not the base config's
    (a bench candidate or judge), so the message points at the right argument.
    """
    from .llm.provider import check_backend

    status = check_backend(cfg)
    if status.ok:
        return
    who = f" (used by {escape(used_by)})" if used_by else ""
    console.print(
        f"[red]Backend {status.backend} is not ready{who}:[/red] {escape(status.detail)}"
    )
    console.print("[dim]Run `co-scientist doctor` for details.[/dim]")
    raise typer.Exit(1)


def _ensure_db(cfg) -> None:
    """Create the database and apply pending migrations before a command uses it.

    `db_mod.connect` alone leaves an empty database file on a fresh data dir, and a
    release that adds a migration would break every command until `init` is rerun:
    the first query dies with "no such table". `init_db` is idempotent.
    """
    asyncio.run(db_mod.init_db(cfg))


def _known_provider(provider: str, role: str) -> str:
    """The canonical name of a backend typed on the bench command line.

    `get_provider` and `check_backend` read an unknown name as openrouter, so a typo
    would otherwise run, and be billed, on a backend nobody asked for. Both accept
    any case, so this does too.
    """
    from .llm.provider import KNOWN_PROVIDERS

    name = provider.strip().lower()
    if name not in KNOWN_PROVIDERS:
        console.print(f"[red]Unknown backend {escape(repr(provider))} for {escape(role)}.[/red]")
        console.print(f"[dim]Known backends: {', '.join(sorted(KNOWN_PROVIDERS))}[/dim]")
        raise typer.Exit(2)
    return name


def _no_such_session(session_id: str) -> typer.Exit:
    """Report an unknown session id; the caller raises the returned exit."""
    console.print(f"[red]No session {escape(session_id)}[/red]")
    return typer.Exit(1)


def _positive_finite(value: float | None) -> float | None:
    """An option callback for a spend cap: greater than zero, and neither inf nor nan.

    A cap is compared with `>`, which is never true against nan, so a nan cap
    would never trip. inf is no cap at all, and 0 would refuse every call.
    """
    if value is not None and not 0 < value < math.inf:
        raise typer.BadParameter(f"{value} is not a number greater than 0.")
    return value


def _not_blank(value: str | None) -> str | None:
    """An option callback for a name that cannot be empty.

    An empty `--host` is not "unset": handed to the server it binds every interface.
    """
    if value is not None and not value.strip():
        raise typer.BadParameter("it must not be empty.")
    return value


def _one_of(*allowed: str) -> Callable[[str], str]:
    """An option callback that accepts only `allowed`, the way `click.Choice` does.

    `typer.Option(click_type=click.Choice(...))` is the short way to say this, but
    newer typer releases dropped that argument and the CLI then fails at import.
    A callback behaves the same on every release.
    """

    def check(value: str) -> str:
        if value not in allowed:
            raise typer.BadParameter(
                f"{value!r} is not one of {', '.join(repr(a) for a in allowed)}."
            )
        return value

    return check


def _embeddings_row(cfg) -> str:
    from .vectors.embedder import describe_embedder

    # describe_embedder shares make_embedder's decision, so this names the
    # embedder that will actually run, not just the model the config mentions.
    text = describe_embedder(cfg)
    row = escape(text)
    return f"[yellow]{row}[/yellow]" if text.startswith(("hash fallback", "unknown")) else row


@app.command()
def doctor(ctx: typer.Context) -> None:
    """Check that the configured backend, its credentials, and tools all work.

    Costs nothing: it resolves keys, probes CLI versions, and runs the MCP
    handshake, but never makes a model call.
    """
    cfg, _ = ctx.obj
    from .llm.provider import CLI_BACKENDS, check_backend, check_models

    status = check_backend(cfg)
    is_cli = status.backend in CLI_BACKENDS
    model_problems = check_models(cfg)

    tbl = Table(title="co-scientist doctor", show_header=False, box=None)
    tbl.add_row("backend", status.backend)
    if is_cli:
        # Only meaningful for a backend that shells out to something.
        tbl.add_row(
            "binary",
            escape(status.binary_path)
            if status.binary_path
            else f"[red]{escape(status.binary)} not found[/red]",
        )
        tbl.add_row("version", escape(status.version) if status.version else "[red]—[/red]")
    if is_cli:
        tbl.add_row(
            "subscription",
            "[green]signed in[/green]" if status.authenticated else "[red]no[/red]",
        )
    else:
        tbl.add_row(
            "credentials",
            "[green]ok[/green]" if status.authenticated else "[red]missing[/red]",
        )
    tbl.add_row("detail", escape(status.detail))

    # The MCP server exists to give a CLI backend forced tool use and URL
    # provenance. An API provider gets both from the API itself and never
    # launches it, so a failure there must not fail its preflight.
    ok_mcp = True
    if is_cli:
        ok_mcp, mcp_detail = _check_mcp()
        tbl.add_row(
            "MCP server",
            "[green]ok[/green]" if ok_mcp else f"[red]{escape(mcp_detail)}[/red]",
        )
        if ok_mcp:
            tbl.add_row("MCP tools", escape(mcp_detail))

    tbl.add_row(
        "models",
        f"{escape(cfg.models.generation)} (+{len(vars(cfg.models)) - 1} more)"
        if not model_problems
        else f"[yellow]{len(model_problems)} look like another provider's ids[/yellow]",
    )
    tbl.add_row("embeddings", _embeddings_row(cfg))
    console.print(tbl)

    for problem in model_problems:
        console.print(f"[yellow]warning:[/yellow] {escape(problem)}")

    if not (status.ok and ok_mcp):
        raise typer.Exit(1)
    console.print("[green]All checks passed.[/green]")


def _check_mcp() -> tuple[bool, str]:
    """Run an initialize + tools/list handshake against our own MCP server."""
    import json
    import subprocess
    import sys
    import tempfile

    frames = [
        {"jsonrpc": "2.0", "id": 1, "method": "initialize",
         "params": {"protocolVersion": "2025-06-18", "capabilities": {}}},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
    ]
    payload = "\n".join(json.dumps(f) for f in frames) + "\n"
    with tempfile.TemporaryDirectory(prefix="cosci-doctor-") as tmp:
        env = dict(os.environ)
        env.update({
            "COSCI_CAPTURE_DIR": tmp,
            "COSCI_RECORD_TOOLS": "record_hypothesis",
            "COSCI_AGENT": "generation",
        })
        try:
            proc = subprocess.run(
                [sys.executable, "-P", "-m", "co_scientist.mcp.server"],
                input=payload, capture_output=True, text=True,
                timeout=60, env=env, check=False, encoding="utf-8", errors="replace",
            )
        except (OSError, subprocess.SubprocessError) as e:
            return False, f"failed to start: {e!r}"

    tools: list[str] = []
    for line in proc.stdout.splitlines():
        try:
            msg = json.loads(line)
        except json.JSONDecodeError:
            continue
        listed = (msg.get("result") or {}).get("tools")
        if isinstance(listed, list):
            tools = [t.get("name", "?") for t in listed]
    if not tools:
        # The end: a traceback says what went wrong on its last lines, after a long path.
        return False, (proc.stderr or "no tools/list response").strip()[-200:]
    return True, ", ".join(tools)


@app.command()
def version() -> None:
    """Print the co-scientist version."""
    console.print(f"co-scientist {VERSION}")


@app.command()
def init(ctx: typer.Context) -> None:
    """Create the data directory, apply migrations, sanity-check env."""
    cfg, _ = ctx.obj
    cfg.data_dir.mkdir(parents=True, exist_ok=True)
    (cfg.data_dir / "artifacts").mkdir(exist_ok=True)
    (cfg.data_dir / "vectors").mkdir(exist_ok=True)

    asyncio.run(db_mod.init_db(cfg))

    # Report
    from .llm.provider import CLI_BACKENDS, check_backend

    status = check_backend(cfg)
    is_cli = status.backend in CLI_BACKENDS
    tbl = Table(title="Init complete", show_header=False, box=None)
    tbl.add_column()
    # A path has no spaces to wrap at, so it must fold: left to the default it is
    # cut with an ellipsis, and init is where a user looks to find out where it is.
    tbl.add_column(no_wrap=False, overflow="fold")
    tbl.add_row("data dir", escape(str(cfg.data_dir)))
    tbl.add_row("database", escape(str(cfg.db_path)))
    tbl.add_row(
        "backend",
        escape(f"{status.backend} ({status.binary})" if is_cli else status.backend),
    )
    if is_cli:
        tbl.add_row("CLI", escape(status.version) if status.version else "[red]not found[/red]")
    tbl.add_row(
        "subscription" if is_cli else "credentials",
        ("yes" if is_cli else "ok") if status.authenticated
        else ("[red]no[/red]" if is_cli else "[red]missing[/red]"),
    )
    tbl.add_row("embeddings", _embeddings_row(cfg))
    tbl.add_row("science-skills", escape(cfg.science_skills.path))
    console.print(tbl)

    if not status.ok:
        console.print(f"[yellow]{escape(status.detail)}[/yellow]")
        console.print("[dim]Run `co-scientist doctor` for the full check.[/dim]")


_GOAL_PREVIEW = 80


def _goal_preview(goal: str) -> str:
    """The goal as `list` shows it: whole up to 80 characters, else cut with `...`, so that a word
    cut in half is not taken for the goal."""
    return goal if len(goal) <= _GOAL_PREVIEW else goal[: _GOAL_PREVIEW - 3] + "..."


@app.command(name="list")
def list_sessions(ctx: typer.Context) -> None:
    """List all sessions in the local database."""
    cfg, _ = ctx.obj
    _ensure_db(cfg)

    async def _run() -> list[dict]:
        conn = await db_mod.connect(cfg)
        try:
            async with conn.execute(
                """SELECT id, status, research_goal, created_at, updated_at,
                          budget_usd, budget_used_usd,
                          (SELECT COUNT(*) FROM hypotheses WHERE session_id = s.id) AS n_hyps,
                          (SELECT MAX(elo) FROM hypotheses WHERE session_id = s.id) AS top_elo
                     FROM sessions s
                     ORDER BY updated_at DESC"""
            ) as cur:
                rows = await cur.fetchall()
            return [dict(r) for r in rows]
        finally:
            await conn.close()

    rows = asyncio.run(_run())
    if not rows:
        console.print("[dim]No sessions yet. Try:  co-scientist run \"your research goal\"[/dim]")
        return

    # `status`, `report` and `resume` take the id from here, so it is never cut. Under 130 columns
    # the numbers and the time do not fit beside a 30-character id and a goal that can be read (at
    # 110 the goal had 9 characters), and `status` has them: the table keeps what finds the
    # session. With every column free to shrink, the id was cut with an ellipsis at every width up
    # to 120 columns.
    wide = console.width >= 130
    tbl = Table(title="Sessions")
    tbl.add_column("id", no_wrap=True, min_width=max(len(r["id"]) for r in rows))
    tbl.add_column("status", no_wrap=True)
    tbl.add_column("goal", overflow="fold", max_width=60)
    if wide:
        tbl.add_column("hyps", justify="right", no_wrap=True)
        tbl.add_column("top Elo", justify="right", no_wrap=True)
        tbl.add_column("cost / budget", justify="right", no_wrap=True)
        tbl.add_column("updated (UTC)", no_wrap=True)
    for r in rows:
        cells = [r["id"], r["status"], escape(_goal_preview(r["research_goal"] or ""))]
        if wide:
            cells += [
                str(r["n_hyps"]),
                f"{r['top_elo']:.0f}" if r["top_elo"] is not None else "-",
                f"${r['budget_used_usd']:.2f} / ${r['budget_usd']:.2f}",
                r["updated_at"][:16].replace("T", " "),
            ]
        tbl.add_row(*cells)
    console.print(tbl)


@app.command()
def status(ctx: typer.Context, session_id: str = typer.Argument(...)) -> None:
    """Show detailed status for one session."""
    cfg, _ = ctx.obj
    _ensure_db(cfg)

    async def _run() -> dict:
        conn = await db_mod.connect(cfg)
        try:
            async with conn.execute("SELECT * FROM sessions WHERE id = ?", (session_id,)) as cur:
                row = await cur.fetchone()
            if row is None:
                return {}
            out = dict(row)
            for col in ("research_plan", "config_snapshot"):
                with contextlib.suppress(Exception):
                    out[col] = json.loads(out[col])
            async with conn.execute(
                """SELECT status, COUNT(*) AS n FROM tasks
                       WHERE session_id = ? GROUP BY status""",
                (session_id,),
            ) as cur:
                out["task_counts"] = {r["status"]: r["n"] for r in await cur.fetchall()}
            async with conn.execute(
                """SELECT state, COUNT(*) AS n FROM hypotheses
                       WHERE session_id = ? GROUP BY state""",
                (session_id,),
            ) as cur:
                out["hypothesis_states"] = {r["state"]: r["n"] for r in await cur.fetchall()}
            # A finished run's. A resumed session keeps the last run's event while it goes on, and
            # one that failed may carry an earlier run's: neither is why it is in that state.
            done = out["status"] == "done"
            out["stop_reason"] = await _stop_reason(cfg, session_id) if done else None
            return out
        finally:
            await conn.close()

    out = asyncio.run(_run())
    if not out:
        raise _no_such_session(session_id)
    console.print_json(data=out)


@app.command()
def run(
    ctx: typer.Context,
    goal: str = typer.Argument(..., help="Research goal in natural language."),
    preferences_file: Path | None = typer.Option(
        None, "--preferences-file", exists=True, dir_okay=False,
        help="Path to a text file with extra preferences.",
    ),
    n_initial: int = typer.Option(
        3, "--n", min=1, help="Number of initial Generation calls (parallel)."
    ),
    wall_clock: int | None = typer.Option(
        None, "--wall-clock", min=1, max=WALL_CLOCK_CEILING_SECONDS,
        help="Override wall-clock cap in seconds.",
    ),
    budget_usd: float | None = typer.Option(
        None, "--budget-usd", callback=_positive_finite, help="Override session USD budget."
    ),
    concurrency: int | None = typer.Option(
        None, "--concurrency", min=1, help="Override worker concurrency."
    ),
) -> None:
    """Start a fresh research session. Generation → Reflection → Ranking tournament → Meta-review."""
    cfg, _ = ctx.obj
    _require_backend(cfg)

    if budget_usd is not None:
        cfg.run.budget_usd = budget_usd
    if concurrency is not None:
        cfg.run.concurrency = concurrency

    # Pre-flight cost estimate
    from .llm.estimator import estimate as _estimate

    est = _estimate(cfg)
    console.print(
        f"[dim]Pre-flight estimate: ${est.total_usd:.2f} for "
        f"{cfg.run.max_ideas} ideas and {cfg.run.max_matches_per_idea} matches each "
        f"(budget ${cfg.run.budget_usd:.2f})[/dim]"
    )
    if est.warning:
        console.print(f"[yellow]{est.warning}[/yellow]")

    prefs = preferences_file.read_text(encoding="utf-8") if preferences_file else None
    _ensure_db(cfg)
    from .agents.supervisor import Supervisor

    sup = Supervisor(cfg)
    try:
        session_id = asyncio.run(
            sup.run_session(goal, preferences_text=prefs, n_initial=n_initial,
                            wall_clock_seconds=wall_clock)
        )
    except Exception as e:
        _run_stopped(ctx, e)
    _exit_if_failed(cfg, session_id)
    _say_done(cfg, session_id)
    console.print(f"View report:  co-scientist report {session_id}")


async def _session_status(cfg, session_id: str) -> str | None:
    """The session's status, or None if there is no such session."""
    from .storage.repos import sessions as sess_repo

    conn = await db_mod.connect(cfg)
    try:
        session = await sess_repo.fetch(conn, session_id)
    finally:
        await conn.close()
    return session.status if session else None


async def _stop_reason(cfg, session_id: str) -> str | None:
    """Why the session's last run stopped, as its `session_done` event records it, or None."""
    conn = await db_mod.connect(cfg)
    try:
        async with conn.execute(
            "SELECT payload FROM events WHERE session_id = ? AND event = 'session_done' "
            "ORDER BY ts DESC, id DESC LIMIT 1",
            (session_id,),
        ) as cur:
            row = await cur.fetchone()
    finally:
        await conn.close()
    try:
        return json.loads(row["payload"])["stop_reason"] if row else None
    except (TypeError, ValueError, KeyError):
        return None


def _say_done(cfg, session_id: str) -> None:
    """`Done.`, and when a limit ended the run, which one: the output was the same for a ranking
    that had settled and for one cut short at the wall clock or the budget."""
    console.print(f"[green]Done.[/green] session={session_id}")
    reason = asyncio.run(_stop_reason(cfg, session_id))
    # The two stops that are a limit and not a conclusion: the ranking had not settled.
    if reason == "wall_clock":
        console.print(
            "Stopped at the wall-clock limit, before the ranking settled. "
            f"`co-scientist resume {session_id}` carries on."
        )
    elif reason == "budget":
        # `resume` gives a run a fresh wall clock, but the budget is the whole session's.
        console.print(
            "Stopped at the budget, before the ranking settled. "
            "The budget is for the whole session, so `resume` would stop again at once."
        )


def _exit_if_failed(cfg, session_id: str) -> None:
    """A run that found nothing ends its session `failed`: say so and exit 1, not `Done.`"""
    if asyncio.run(_session_status(cfg, session_id)) != "failed":
        return
    console.print(
        f"[red]No hypotheses were produced.[/red] session={escape(session_id)} is marked failed."
    )
    console.print(
        "[dim]Task errors, if any, are in the log lines above, and `co-scientist doctor` "
        "checks the backend. Then start a new run.[/dim]"
    )
    raise typer.Exit(1)


def _run_stopped(ctx: typer.Context, error: Exception) -> NoReturn:
    """A run that raised: one line and exit 1, not a screen of traceback.

    The traceback goes to the log, and `-v` prints it as well. The session, if one was
    started, is already marked `failed`.
    """
    if ctx.find_root().params.get("verbose"):
        raise error
    log.error("run_failed", exc_info=error)
    console.print(
        f"[red]The run stopped:[/red] {escape(type(error).__name__)}: {escape(str(error))}"
    )
    console.print(
        "[dim]The session, if one was started, is marked failed: `co-scientist list` shows it. "
        "`co-scientist doctor` checks the backend, and -v prints the traceback.[/dim]"
    )
    raise typer.Exit(1) from error


@app.command()
def resume(
    ctx: typer.Context,
    session_id: str = typer.Argument(...),
) -> None:
    """Resume a paused, interrupted or finished session.

    Takes the session back from a run that is gone and requeues what the last stop
    cancelled. While another process is still running it, a paused session is
    unpaused (that process carries on) and any other is refused.
    """
    cfg, _ = ctx.obj
    _ensure_db(cfg)
    if asyncio.run(_session_status(cfg, session_id)) is None:
        raise _no_such_session(session_id)
    _require_backend(cfg)
    from .agents.supervisor import NotResumable, Supervisor
    from .storage.repos import sessions as sess_repo
    from .storage.session_lock import SessionBusy

    sup = Supervisor(cfg)
    try:
        sid = asyncio.run(sup.run_session("", resume_session_id=session_id))
    except NotResumable as e:
        console.print(f"[red]{escape(str(e))}[/red]")
        raise typer.Exit(1) from e
    except SessionBusy as busy:
        # Paused, the live run only sleeps until the status changes. The UPDATE checks
        # that it still is: an `abort` that came in since must not be written over.
        async def _unpause() -> str | None:
            """None if the session was unpaused, else the status it has instead."""
            conn = await db_mod.connect(cfg)
            try:
                if await sess_repo.set_status(
                    conn, session_id, "running", allowed_from=("paused",)
                ):
                    return None
                current = await sess_repo.fetch(conn, session_id)
                return "missing" if current is None else current.status
            finally:
                await conn.close()

        current = asyncio.run(_unpause())
        if current == "missing":
            raise _no_such_session(session_id) from busy
        if current is not None:
            console.print(f"[red]{escape(str(busy))}[/red] (status: {escape(current)}).")
            console.print("[dim]Stop that process first, or wait for it to finish.[/dim]")
            raise typer.Exit(1) from busy
        console.print(
            f"[green]Resumed[/green] session={escape(session_id)}: "
            "the run in another process carries on."
        )
        return
    except Exception as e:
        _run_stopped(ctx, e)
    _exit_if_failed(cfg, sid)
    _say_done(cfg, sid)


def _move_session(
    cfg, session_id: str, *, verb: str, to: str, allowed_from: tuple[str, ...],
    bench_ok: bool = False,
) -> bool:
    """Set a session's status, only from a status the move makes sense in.

    A finished session must not be paused, or have its outcome rewritten to
    `aborted`. The check is part of the UPDATE, so a run that finishes while the
    command is in flight keeps its result. The dashboard's buttons follow the same rule.
    A bench's private session is refused unless `bench_ok`: nothing reads its status, so
    a pause would be reported and change nothing. `abort` allows it, because it is how a
    row a killed bench left `running` is cleared.
    Exits 1 with the reason when nothing was changed, and returns whether the session
    is a bench's private one.
    """
    from .storage.repos import sessions as sess_repo

    async def _do() -> tuple[str | None, bool]:
        """(None if the move was made, else why it was not; whether it is a bench's)."""
        conn = await db_mod.connect(cfg)
        try:
            session = await sess_repo.fetch(conn, session_id)
            if session is None:
                return "missing", False
            bench = session.is_bench_session
            if bench and not bench_ok:
                return "the private session of a bench, not a research run (stop the bench with Ctrl-C)", bench
            if await sess_repo.set_status(conn, session_id, to, allowed_from=allowed_from):
                return None, bench
            current = await sess_repo.fetch(conn, session_id)
            return ("missing" if current is None else current.status), bench
        finally:
            await conn.close()

    refused, is_bench = asyncio.run(_do())
    if refused == "missing":
        raise _no_such_session(session_id)
    if refused is not None:
        console.print(
            f"[red]Cannot {verb} session {escape(session_id)}: it is {escape(refused)}.[/red]"
        )
        raise typer.Exit(1)
    return is_bench


@app.command()
def pause(ctx: typer.Context, session_id: str = typer.Argument(...)) -> None:
    """Pause a running session. Workers drain; the loop sleeps until resume."""
    cfg, _ = ctx.obj
    _ensure_db(cfg)
    _move_session(cfg, session_id, verb="pause", to="paused", allowed_from=("running",))
    console.print(f"[yellow]Paused[/yellow] session={session_id}")


@app.command()
def abort(ctx: typer.Context, session_id: str = typer.Argument(...)) -> None:
    """Abort a running session: running tasks are cancelled and the session keeps
    the `aborted` status. `resume` picks it up again."""
    cfg, _ = ctx.obj
    _ensure_db(cfg)
    is_bench = _move_session(
        cfg, session_id, verb="abort", to="aborted", allowed_from=("running", "paused"),
        bench_ok=True,
    )
    console.print(f"[red]Aborted[/red] session={session_id}")
    if is_bench:
        console.print(f"[dim]{BENCH_ABORT_NOTE}[/dim]")


@app.command()
def feedback(
    ctx: typer.Context,
    session_id: str = typer.Argument(...),
    text: str = typer.Argument(..., help="Free-text feedback to inject."),
    kind: str = typer.Option(
        "directive", "--kind", callback=_one_of(*_FEEDBACK_KINDS),
        help=f"What the feedback is: {', '.join(_FEEDBACK_KINDS)}.",
    ),
    target: str | None = typer.Option(
        None, "--target", help="Hypothesis ID this feedback is about (optional)."
    ),
) -> None:
    """Inject researcher feedback into a running (or future) session."""
    cfg, _ = ctx.obj
    from .models import SystemFeedback, clean_target, human_feedback_problem

    target = clean_target(target)
    if problem := human_feedback_problem(kind, target, text):
        console.print(f"[red]Cannot record this feedback: {escape(problem)}.[/red]")
        raise typer.Exit(2)
    text = text.strip()      # as the dashboard does: the whitespace around it is not part of it
    _ensure_db(cfg)
    from . import ids as _ids
    from .storage.repos import feedback as fb_repo
    from .storage.repos import hypotheses as hyp_repo
    from .storage.repos import sessions as sess_repo

    async def _do() -> None:
        conn = await db_mod.connect(cfg)
        try:
            # The feedback row has a foreign key on the session, so an unknown id
            # would otherwise surface as a raw IntegrityError.
            if await sess_repo.fetch(conn, session_id) is None:
                raise _no_such_session(session_id)
            # `set_state` is not scoped to a session, so without this a pin or a
            # rejection reaches any hypothesis whose id is typed, in any session.
            if target is not None:
                hyp = await hyp_repo.fetch(conn, target)
                if hyp is None or hyp.session_id != session_id:
                    console.print(
                        f"[red]No hypothesis {escape(target)} in session {escape(session_id)}[/red]"
                    )
                    raise typer.Exit(2)
            fb = SystemFeedback(
                id=_ids.feedback_id(), session_id=session_id,
                created_at=datetime.now(UTC),
                source="human", kind=cast(FeedbackKind, kind),  # `_one_of` vetted it
                target_id=target, text=text, active=True,
            )
            await fb_repo.insert(conn, fb)
            # Pinning / rejection also flip the hypothesis state.
            if kind == "pin" and target:
                await hyp_repo.set_state(conn, target, "pinned")
            elif kind == "rejection" and target:
                await hyp_repo.set_state(conn, target, "rejected")
        finally:
            await conn.close()

    asyncio.run(_do())
    console.print(f"[green]Feedback recorded[/green] for session={session_id}")


@app.command()
def report(
    ctx: typer.Context,
    session_id: str = typer.Argument(...),
    format: str = typer.Option(
        "md", "--format", "-f", callback=_one_of(*_REPORT_FORMATS),
        help=f"Output format: {', '.join(_REPORT_FORMATS)}.",
    ),
) -> None:
    """Print the final research overview for a session (when available)."""
    cfg, _ = ctx.obj
    _ensure_db(cfg)

    async def _overview() -> tuple[str | None, Path | None]:
        """The session's status (None if there is no such session) and its overview, if written."""
        conn = await db_mod.connect(cfg)
        try:
            async with conn.execute(
                "SELECT status, final_overview FROM sessions WHERE id = ?", (session_id,)
            ) as cur:
                row = await cur.fetchone()
            if row is None:
                return None, None
            written = row["final_overview"]
            return row["status"], (cfg.data_dir / written if written else None)
        finally:
            await conn.close()

    status, p = asyncio.run(_overview())
    if status is None:
        raise _no_such_session(session_id)
    if p is None:
        # A session that is still going will have one. One that ended without never will.
        yet = " yet" if status in ("running", "paused") else ""
        console.print(
            f"[red]No final overview{yet} for {escape(session_id)}: "
            f"the session is {escape(status)}.[/red]"
        )
        raise typer.Exit(1)
    text = p.read_text(encoding="utf-8")
    if format == "json":
        console.print_json(data={"session_id": session_id, "path": str(p), "content": text})
    else:
        # The overview is model-written markdown, so it goes out untouched. Even
        # with markup off, `console.print` would still re-wrap lines at 80 columns
        # when piped (folding URLs and citations) and expand tabs.
        typer.echo(text)


@app.command()
def serve(
    ctx: typer.Context,
    host: str | None = typer.Option(None, "--host", callback=_not_blank),
    port: int | None = typer.Option(None, "--port", min=0, max=65535),
) -> None:
    """Launch the FastAPI + htmx + SSE web UI."""
    cfg, _ = ctx.obj
    # `is not None`, since port 0 (the OS picks one) is a value, not a missing option.
    host = host if host is not None else cfg.web_ui.host
    port = port if port is not None else cfg.web_ui.port
    # The app's request guard accepts the host the UI is served on, so `--host`
    # has to reach it too, not just the server.
    cfg.web_ui.host = host
    import uvicorn

    from .web.app import create_app

    uvicorn.run(create_app(cfg), host=host, port=port, log_level="info")


@app.command()
def estimate(ctx: typer.Context) -> None:
    """Print the pre-flight cost estimate without launching a session."""
    cfg, _ = ctx.obj
    from .llm.estimator import estimate as _estimate

    est = _estimate(cfg)
    console.print_json(data=est.to_dict())


@app.command("eval")
def eval_cmd(
    ctx: typer.Context,
    agent: str | None = typer.Argument(
        None,
        help=f"{'|'.join(_EVAL_AGENTS)}: the agents with bundled fixtures. Omit to run them all.",
    ),
    offline: bool = typer.Option(False, "--offline", help="Structural checks only; no judge."),
) -> None:
    """Run the eval rubric runner over the bundled fixtures."""
    cfg, _ = ctx.obj

    if agent is not None and agent not in _EVAL_AGENTS:
        console.print(
            f"[red]No eval fixtures for agent {agent!r}. "
            f"Agents with fixtures: {', '.join(_EVAL_AGENTS)}.[/red]"
        )
        raise typer.Exit(2)

    # The judge is a model call. Offline mode makes none, so it needs no backend.
    if not offline:
        _require_backend(cfg)

    if agent:
        result = asyncio.run(run_agent(cfg, agent, offline=offline))
    else:
        result = asyncio.run(run_all(cfg, offline=offline))
    console.print_json(data=result)

    # A judge that failed every call used to look like a run with a score of 0.0.
    if not offline and scored_fixtures(result) == 0:
        err_console.print(
            "[red]No fixture was scored, so this run measured nothing. "
            "The notes in the report say why.[/red]"
        )
        raise typer.Exit(1)


@app.command("bench")
def bench_cmd(
    ctx: typer.Context,
    goal: str | None = typer.Argument(
        None, help="Research goal. Optional when --preset bundles a default goal."
    ),
    preset: str | None = typer.Option(
        None, "--preset",
        # Names are spelled out because importing the preset registry here would
        # load the whole agent stack on every CLI start. A unit test checks this
        # list against PRESETS.
        help=(
            "Use a built-in candidate list: paper, paper-aml, paper-aml-vs-raw, "
            "frontier-aml-vs-raw (OpenRouter models), claude-aml, claude-aml-vs-raw, "
            "cross-backend-aml (subscription CLIs). The README says what each does. "
            "Mutually exclusive with --candidate."
        ),
    ),
    candidate: list[str] = typer.Option(
        None, "--candidate", "-c",
        # The backslash before [@mode] stops Rich from reading it as a style tag
        # and dropping it from the help.
        help=(
            "Repeat: label=backend:model\\[@mode]. Mode is `pipeline` "
            "(default) or `direct` (single raw LM call, no tools). e.g. "
            "'opus=claude_cli:opus', "
            "'opus-raw=claude_cli:opus@direct'."
        ),
    ),
    n: int = typer.Option(2, "--n", min=1, help="Hypotheses per candidate."),
    matches: int = typer.Option(
        2, "--matches", min=0, help="Tournament matches per pair. 0 skips the tournament."
    ),
    judge: str | None = typer.Option(
        None, "--judge",
        help="Judge as backend:model. Defaults to the preset's suggestion, else claude_cli:sonnet.",
    ),
    goldset_label: str | None = typer.Option(
        None, "--goldset",
        help=(
            "Override the preset's gold set, or attach one to a custom-"
            "candidate bench. Built-in labels: 'aml-repurposing-paper-5' "
            "(broader 5-drug list) and 'aml-repurposing-paper-top3' "
            "(strict no-prior-evidence ranked top-3). Pass 'none' to "
            "disable gold-set scoring entirely for a preset that defaults "
            "to one."
        ),
    ),
    budget_per_candidate: float = typer.Option(
        3.0, "--budget-per-candidate", callback=_positive_finite, help="USD cap per candidate."
    ),
    judge_budget: float = typer.Option(
        5.0, "--judge-budget", callback=_positive_finite,
        help="USD cap for all judge calls combined.",
    ),
) -> None:
    """Compare N models on the same goal via a cross-Elo tournament.

    Quick start (paper repro):
      co-scientist bench "Identify hypotheses about X" \\
        --preset paper \\
        --judge claude_cli:sonnet

    Custom candidates:
      co-scientist bench "Identify hypotheses about X" \\
        -c opus=claude_cli:opus \\
        -c sonnet=claude_cli:sonnet \\
        -c sol=openai:gpt-5.6-sol \\
        -c luna=openai:gpt-5.6-luna@direct \\
        --judge claude_cli:sonnet
    """
    cfg, _ = ctx.obj
    from .bench import BenchCandidate, get_preset, run_bench

    if preset and candidate:
        console.print("[red]--preset and --candidate are mutually exclusive[/red]")
        raise typer.Exit(2)

    candidates: list[BenchCandidate]
    goldset = None
    if preset:
        try:
            p = get_preset(preset)
        except KeyError as e:
            console.print(f"[red]{escape(e.args[0])}[/red]")
            raise typer.Exit(2) from e
        candidates = list(p.candidates)
        if judge is None:
            judge = p.suggested_judge
        if goal is None and p.default_goal is not None:
            goal = p.default_goal
        if p.goldset is not None:
            goldset = p.goldset
        console.print(f"[dim]Using preset '{p.name}': {p.description}[/dim]")
        for c in candidates:
            mode_suffix = escape(f" [{c.mode}]") if c.mode != "pipeline" else ""
            console.print(
                f"[dim]  • {escape(c.label)}{mode_suffix}: {c.provider}:{escape(c.model)}[/dim]"
            )
    else:
        if not candidate:
            console.print(
                "[red]Must provide either --preset or at least one --candidate[/red]"
            )
            raise typer.Exit(2)
        candidates = []
        for entry in candidate:
            if "=" not in entry or ":" not in entry.split("=", 1)[1]:
                console.print(
                    "[red]--candidate must look like label=backend:model\\[@mode], "
                    f"got {escape(repr(entry))}[/red]"
                )
                raise typer.Exit(2)
            label, rest = entry.split("=", 1)
            # Optional @mode suffix selects pipeline vs direct.
            mode = "pipeline"
            if "@" in rest:
                rest, mode = rest.rsplit("@", 1)
                mode = mode.strip().lower()
                if mode not in ("pipeline", "direct"):
                    console.print(
                        f"[red]unknown mode {escape(repr(mode))} in {escape(repr(entry))}; "
                        f"use `pipeline` or `direct`[/red]"
                    )
                    raise typer.Exit(2)
            provider, model = rest.split(":", 1)
            provider = _known_provider(provider, f"candidate {label}")
            candidates.append(BenchCandidate(
                label=label, provider=provider, model=model, mode=mode,
            ))

    # --goldset override: take effect after preset defaults so users can
    # swap the gold set without rewriting --candidate lists, or attach a
    # gold set to a custom-candidate bench.
    if goldset_label is not None:
        from .bench import GOLDSETS
        if goldset_label.lower() == "none":
            goldset = None
        elif goldset_label in GOLDSETS:
            goldset = GOLDSETS[goldset_label]
        else:
            names = ", ".join(sorted(GOLDSETS))
            console.print(
                f"[red]unknown gold set {escape(repr(goldset_label))}. "
                f"Available: {names}, or 'none'.[/red]"
            )
            raise typer.Exit(2)

    if goldset:
        ent_list = ", ".join(e.name for e in goldset.entities)
        console.print(f"[dim]  gold set: {goldset.label} ({ent_list})[/dim]")

    if goal is None:
        console.print(
            "[red]Must provide a research goal (positional argument) or a "
            "--preset that bundles one.[/red]"
        )
        raise typer.Exit(2)
    if judge is None:
        judge = "claude_cli:sonnet"
    if ":" not in judge:
        console.print(f"[red]--judge must look like backend:model, got {escape(repr(judge))}[/red]")
        raise typer.Exit(2)
    judge_provider, judge_model = judge.split(":", 1)
    judge_provider = _known_provider(judge_provider, "the judge")

    # run_bench refuses this too, but as a traceback and after the probes below.
    if len(candidates) < 2 and matches > 0:
        console.print(
            "[red]A tournament needs at least two candidates. "
            "Add another --candidate, or pass --matches 0 to only generate.[/red]"
        )
        raise typer.Exit(2)

    # Every backend the bench touches must be usable, not just the one
    # `[llm] provider` names. Fail now, before a generation call is paid for.
    # The judge only counts when matches are played.
    used_by: dict[str, list[str]] = {}
    for c in candidates:
        used_by.setdefault(c.provider, []).append(f"candidate {c.label}")
    if matches > 0:
        used_by.setdefault(judge_provider, []).append("the judge")
    for provider in sorted(used_by):
        probe = cfg.model_copy(deep=True)
        probe.llm.provider = provider
        _require_ready(probe, used_by=", ".join(used_by[provider]))

    _ensure_db(cfg)
    outcome = asyncio.run(
        run_bench(
            cfg, goal=goal, candidates=candidates,
            n_hyps_per_candidate=n,
            matches_per_pair=matches,
            judge_provider=judge_provider, judge_model=judge_model,
            per_candidate_budget_usd=budget_per_candidate,
            judge_budget_usd=judge_budget,
            goldset=goldset,
        )
    )

    title = f"Bench {outcome.bench_id} — {outcome.matches_played} matches"
    # `matches_played` counts every match the judge answered, so say how many of
    # those named no winner, and how many calls never got an answer at all.
    problems = []
    if outcome.invalid_verdicts:
        n = outcome.invalid_verdicts
        problems.append(f"{n} invalid verdict{'s' if n != 1 else ''}")
    if outcome.match_failures:
        n = outcome.match_failures
        problems.append(f"{n} judge call{'s' if n != 1 else ''} failed")
    if problems:
        title += f" ({', '.join(problems)})"
    if goldset is not None:
        title += f" • gold-set {goldset.label} (recall / {len(goldset.entities)})"
    tbl = Table(title=title)
    tbl.add_column("rank", justify="right")
    tbl.add_column("label", style="bold")
    tbl.add_column("mode")
    tbl.add_column("model")
    tbl.add_column("n_hyps", justify="right")
    tbl.add_column("W-L", justify="right")
    tbl.add_column("mean_elo", justify="right")
    if goldset is not None:
        tbl.add_column("gold hits", justify="right")
    tbl.add_column("$ spent", justify="right")
    tbl.add_column("mean_ms", justify="right")
    for i, row in enumerate(outcome.candidates, 1):
        row_cells = [
            str(i), escape(row["label"]),
            row.get("mode") or "pipeline",
            escape(row["model"]),
            str(row["n_hypotheses"]),
            f"{row['wins']}-{row['losses']}",
            f"{row['mean_elo']:.0f}" if row["mean_elo"] is not None else "—",
        ]
        if goldset is not None:
            n_hit = row.get("gold_hits") or 0
            row_cells.append(f"{n_hit}/{len(goldset.entities)}")
        row_cells.extend([
            f"{row['cost_usd']:.4f}",
            str(row["mean_latency_ms"] or "—"),
        ])
        tbl.add_row(*row_cells)
    console.print(tbl)
    console.print(f"[dim]Total cost: ${outcome.total_cost_usd:.4f}[/dim]")
    console.print(f"[dim]Artifact: {escape(outcome.artifact_path)}[/dim]")

    # Generation carries on after a failed call, so a candidate can have both
    # hypotheses and errors: say how many calls failed, and the last reason.
    for row in outcome.candidates:
        if row.get("error"):
            console.print(
                f"[red]  {escape(row['label'])}: {row.get('n_errors') or 0} failed, "
                f"last error: {escape(row['error'])}[/red]"
            )
    # The same for the judge: it carries on after a failed call too.
    if outcome.match_failures:
        console.print(
            f"[red]  judge: {outcome.match_failures} failed, "
            f"last error: {escape(outcome.last_match_error or '')}[/red]"
        )

    if goldset is not None:
        # Per-candidate hit detail so you can see which specific entities surfaced.
        for row in outcome.candidates:
            hits = row.get("gold_hit_names") or []
            if hits:
                console.print(
                    f"[dim]  {escape(row['label'])} surfaced: {escape(', '.join(hits))}[/dim]"
                )

    if not any(row["n_hypotheses"] for row in outcome.candidates):
        console.print(
            "[red]No candidate produced a hypothesis, so there is nothing to compare.[/red]"
        )
        raise typer.Exit(1)
    if outcome.compared_nothing:
        if outcome.matches_played + outcome.match_failures == 0:
            # No pair had two hypotheses to judge, so the judge was never asked and is
            # not to blame: say which candidates left nothing to compare.
            silent = [escape(row["label"]) for row in outcome.candidates if not row["n_hypotheses"]]
            console.print(
                f"[red]Nothing to compare: {', '.join(silent)} produced no hypothesis, "
                "and a match needs two candidates that did.[/red]"
                if silent
                else "[red]No match was played, so the candidates were not compared.[/red]"
            )
        else:
            console.print(
                "[red]The judge gave no valid verdict on any match "
                f"({outcome.match_failures} failed, {outcome.invalid_verdicts} invalid), "
                "so the candidates were not compared.[/red]"
            )
        raise typer.Exit(1)


@tools_app.command("list")
def tools_list(ctx: typer.Context) -> None:
    """List registered tools (builtins + any discovered science-skills)."""
    cfg, _ = ctx.obj
    from .tools.registry import AGENT_TOOLS, ToolRegistry

    reg = ToolRegistry(cfg).discover()
    tbl = Table(title=f"Tools ({len(reg.all())})")
    tbl.add_column("name", style="bold")
    tbl.add_column("description", overflow="fold")
    for item in reg.summary():
        tbl.add_row(escape(item["name"]), escape(item["description"]))
    console.print(tbl)

    # Show per-agent allowlist resolution counts
    tbl2 = Table(title="Per-agent tool availability")
    tbl2.add_column("agent")
    tbl2.add_column("# tools", justify="right")
    tbl2.add_column("allowlist (patterns)")
    for agent, patterns in AGENT_TOOLS.items():
        ts = reg.tools_for(agent)
        tbl2.add_row(agent, str(len(ts)), ", ".join(sorted(patterns)) or "—")
    console.print(tbl2)


def main() -> None:  # pragma: no cover
    app()


if __name__ == "__main__":  # pragma: no cover
    main()
