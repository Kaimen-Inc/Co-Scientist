"""FastAPI web UI for the co-scientist.

One process per host: launching `co-scientist serve` runs both the API + UI
and the worker pool — the queue is DB-backed so CLI `co-scientist run` in a
separate terminal feeds tasks to whatever Supervisor is currently active.

The UI is server-side Jinja2 + htmx for partial updates + SSE for live events.
No JS build step. Pico.css for default styling.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging as stdlib_logging
from collections.abc import AsyncIterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Any

from fastapi import FastAPI, Form, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import StringConstraints
from sse_starlette.sse import EventSourceResponse
from structlog.contextvars import get_contextvars

from .. import ids
from ..config import Config, load_config
from ..logging import get_logger
from ..models import FeedbackKind, SystemFeedback, clean_target, human_feedback_problem
from ..models.session import BENCH_ABORT_NOTE
from ..orchestrator.events import GLOBAL_BUS
from ..storage import db as db_mod
from ..storage.repos import events as events_repo
from ..storage.repos import feedback as fb_repo
from ..storage.repos import hypotheses as hyp_repo
from ..storage.repos import reviews as rev_repo
from ..storage.repos import sessions as sess_repo
from ..storage.repos import transcripts as tx_repo
from .guard import HostAndOriginGuard
from .sanitize import render_markdown

log = get_logger("web")
HERE = Path(__file__).parent
TEMPLATES = Jinja2Templates(directory=HERE / "templates")

# Bounds on what the (unauthenticated) UI accepts. The budget ceiling scales with
# the configured default, so raising `[run] budget_usd` raises what the form allows.
MAX_TEXT_CHARS = 10_000
MAX_ID_CHARS = 200
MAX_N_INITIAL = 50
MAX_WALL_CLOCK_SECONDS = 7 * 24 * 3600
MAX_BUDGET_FACTOR = 10

# A required text field of a form. The whitespace around it is not part of it,
# and a field of nothing but whitespace is as empty as one left blank: the form
# refuses it with a 422 instead of starting a run or storing feedback on it.
# `Form()` sits inside the Annotated on purpose: given as a default value
# (`= Form(...)`) FastAPI drops the constraints that come with the annotation,
# the length bound included.
RequiredFormText = Annotated[
    str,
    StringConstraints(strip_whitespace=True, min_length=1, max_length=MAX_TEXT_CHARS),
    Form(),
]


def create_app(cfg: Config | None = None) -> FastAPI:
    cfg = cfg or load_config()

    @contextlib.asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        # Every handler opens the database directly, so create or upgrade it
        # before serving, however the app was launched.
        await db_mod.init_db(cfg)
        yield

    app = FastAPI(title="AI Co-Scientist", lifespan=lifespan)
    app.state.cfg = cfg
    # The event loop keeps only a weak reference to a task, so a run started
    # from a request handler must be held here until it finishes.
    background_runs: set[asyncio.Task[None]] = set()
    app.state.background_runs = background_runs
    app.add_middleware(HostAndOriginGuard, allowed_hosts=[cfg.web_ui.host])
    max_budget_usd = MAX_BUDGET_FACTOR * cfg.run.budget_usd

    # Static
    app.mount("/static", StaticFiles(directory=HERE / "static"), name="static")

    # ----------------------------- pages ----------------------------- #

    @app.get("/", response_class=HTMLResponse)
    async def index(request: Request) -> HTMLResponse:
        rows = await _list_sessions(cfg)
        return TEMPLATES.TemplateResponse(
            request, "index.html", {"sessions": rows}
        )

    @app.get("/sessions/new", response_class=HTMLResponse)
    async def new_session_form(request: Request) -> HTMLResponse:
        return TEMPLATES.TemplateResponse(
            request, "new_session.html",
            {"default_budget": cfg.run.budget_usd, "max_budget": max_budget_usd},
        )

    @app.post("/sessions/new")
    async def create_session(
        request: Request,
        goal: RequiredFormText,
        preferences: str = Form("", max_length=MAX_TEXT_CHARS),
        budget_usd: float = Form(
            cfg.run.budget_usd, gt=0, le=max_budget_usd, allow_inf_nan=False
        ),
        n_initial: int = Form(3, ge=1, le=MAX_N_INITIAL),
        wall_clock_seconds: int = Form(
            cfg.run.wall_clock_seconds, gt=0, le=MAX_WALL_CLOCK_SECONDS
        ),
    ) -> RedirectResponse:
        from ..agents.supervisor import Supervisor
        from ..llm.provider import check_backend

        # The run starts in the background, so a backend that cannot serve it
        # would only show up later as a `running` session that never gets anywhere.
        # A CLI backend is probed with a subprocess, so keep it off the event loop.
        status = await asyncio.to_thread(check_backend, cfg)
        if not status.ok:
            raise HTTPException(
                status_code=400,
                detail=f"Backend {status.backend} is not ready: {status.detail}",
            )

        # Hand the Supervisor a fresh Config copy so per-session knobs don't leak.
        sup_cfg = cfg.model_copy(deep=True)
        sup_cfg.run.budget_usd = budget_usd
        sup_cfg.run.wall_clock_seconds = wall_clock_seconds
        sup = Supervisor(sup_cfg)

        async def _run() -> None:
            try:
                await sup.run_session(
                    goal=goal, preferences_text=preferences or None,
                    n_initial=n_initial, wall_clock_seconds=wall_clock_seconds,
                )
            except Exception as e:
                # The Supervisor binds the session id into the log context as soon
                # as the row exists, so the failure can be announced on that
                # session's live feed. A run that dies earlier has no id yet.
                log.exception("background_run_failed", goal=goal[:120])
                if session_id := get_contextvars().get("session_id"):
                    await GLOBAL_BUS.publish(
                        session_id, "session_failed",
                        {"error": f"{type(e).__name__}: {e}"[:200]},
                    )

        # No durable session id exists yet; the run inserts the row, and the
        # user finds it in the listing the redirect lands on.
        task = asyncio.create_task(_run())
        background_runs.add(task)
        task.add_done_callback(background_runs.discard)
        return RedirectResponse(url="/", status_code=303)

    @app.get("/sessions/{session_id}", response_class=HTMLResponse)
    async def session_detail(request: Request, session_id: str) -> HTMLResponse:
        conn = await db_mod.connect(cfg)
        try:
            session = await sess_repo.fetch(conn, session_id)
            if session is None:
                raise HTTPException(status_code=404, detail="session not found")
            hyps = await hyp_repo.list_for_session(conn, session_id)
            recent_matches = await _recent_matches(conn, session_id, limit=20)
            usage = await tx_repo.usage_summary(conn, session_id)
            return TEMPLATES.TemplateResponse(
                request,
                "session_detail.html",
                {
                    "session": session,
                    "hypotheses": sorted(hyps, key=lambda h: -(h.elo or 0)),
                    "recent_matches": recent_matches,
                    "usage": usage,
                },
            )
        finally:
            await conn.close()

    @app.get("/sessions/{session_id}/hypotheses/{hid}", response_class=HTMLResponse)
    async def hypothesis_detail(request: Request, session_id: str, hid: str) -> HTMLResponse:
        conn = await db_mod.connect(cfg)
        try:
            h = await hyp_repo.fetch(conn, hid)
            session = await sess_repo.fetch(conn, session_id)
            if h is None or session is None or h.session_id != session_id:
                raise HTTPException(status_code=404, detail="not found")
            reviews = await rev_repo.list_for_hypothesis(conn, hid)
            return TEMPLATES.TemplateResponse(
                request,
                "hypothesis_detail.html",
                {
                    "session": session,
                    "h": h,
                    "reviews": reviews,
                    "full_text_html": await asyncio.to_thread(
                        render_markdown, h.full_text or ""
                    ),
                },
            )
        finally:
            await conn.close()

    @app.get("/sessions/{session_id}/overview", response_class=HTMLResponse)
    async def session_overview(request: Request, session_id: str) -> HTMLResponse:
        conn = await db_mod.connect(cfg)
        try:
            session = await sess_repo.fetch(conn, session_id)
            if session is None or not session.final_overview:
                raise HTTPException(
                    status_code=404, detail="no final overview yet for this session"
                )
            # `final_overview` is written by the supervisor under
            # `data_dir/artifacts/...` but is stored as a string in the DB.
            # Resolve and confirm the path is still inside `data_dir` so a
            # tampered row can't read arbitrary files.
            base = cfg.data_dir.resolve()
            try:
                path = (cfg.data_dir / session.final_overview).resolve()
                path.relative_to(base)
            except (ValueError, OSError) as e:
                log.error("overview_path_escape", session=session_id, err=str(e))
                raise HTTPException(status_code=404, detail="overview unavailable") from e
            if not path.is_file():
                raise HTTPException(status_code=404, detail="overview missing on disk")
            overview_md = path.read_text(encoding="utf-8")
            return TEMPLATES.TemplateResponse(
                request,
                "overview.html",
                {
                    "session": session,
                    "overview_html": await asyncio.to_thread(render_markdown, overview_md),
                    "overview_md": overview_md,
                },
            )
        finally:
            await conn.close()

    # ----------------------------- API + SSE ----------------------------- #

    @app.get("/api/sessions/{session_id}/metrics")
    async def api_metrics(session_id: str) -> JSONResponse:
        from ..obs.metrics import session_metrics_cached, to_dict

        conn = await db_mod.connect(cfg)
        try:
            m = await session_metrics_cached(conn, session_id)
            return JSONResponse(to_dict(m))
        finally:
            await conn.close()

    @app.get("/api/sessions/{session_id}")
    async def api_session(session_id: str) -> JSONResponse:
        conn = await db_mod.connect(cfg)
        try:
            s = await sess_repo.fetch(conn, session_id)
            if s is None:
                raise HTTPException(status_code=404)
            return JSONResponse(s.model_dump(mode="json"))
        finally:
            await conn.close()

    @app.get("/api/sessions/{session_id}/events")
    async def api_events(session_id: str) -> EventSourceResponse:
        async def _stream() -> AsyncIterator[dict[str, Any]]:
            # Replay last 25 events from DB so refreshes don't go blank.
            conn = await db_mod.connect(cfg)
            try:
                history = await events_repo.recent(conn, session_id, limit=25)
            finally:
                await conn.close()
            for ev in reversed(history):
                yield {
                    "event": ev["event"],
                    "data": json.dumps({"payload": ev["payload"], "ts": ev["ts"]}),
                }
            async with contextlib.aclosing(GLOBAL_BUS.subscribe(session_id)) as gen:
                async for live in gen:
                    yield {
                        "event": live.name,
                        "data": live.to_json(),
                    }

        return EventSourceResponse(_stream())

    async def _control(
        session_id: str, *, verb: str, to: str, allowed_from: tuple[str, ...], event: str,
        bench_ok: bool = False,
    ) -> JSONResponse:
        """Move a session along its lifecycle, only from a status the move makes sense in.

        Only a running session is worked on, so a finished one must not be paused,
        "resumed" (no worker would pick it up, it would sit in `running`) or
        aborted (that would rewrite its outcome). The status check is part of the
        UPDATE, so a run that finishes while the click is in flight keeps its result.
        A bench's private session is refused unless `bench_ok`: nothing reads its status,
        so a pause would be answered with success and change nothing. An abort is allowed,
        because it is how a row a killed bench left `running` is cleared; the answer then
        says that a bench still running is not stopped.
        """
        conn = await db_mod.connect(cfg)
        try:
            session = await sess_repo.fetch(conn, session_id)
            if session is None:
                raise HTTPException(status_code=404, detail="session not found")
            if session.is_bench_session and not bench_ok:
                raise HTTPException(
                    status_code=409,
                    detail=f"cannot {verb} the private session of a bench, not a research run",
                )
            if not await sess_repo.set_status(conn, session_id, to, allowed_from=allowed_from):
                current = await sess_repo.fetch(conn, session_id)
                if current is None:
                    raise HTTPException(status_code=404, detail="session not found")
                raise HTTPException(
                    status_code=409,
                    detail=f"cannot {verb} a session that is {current.status}",
                )
            await GLOBAL_BUS.publish(session_id, event, {})
            if session.is_bench_session:
                return JSONResponse({"ok": True, "note": BENCH_ABORT_NOTE})
            return JSONResponse({"ok": True})
        finally:
            await conn.close()

    @app.post("/api/sessions/{session_id}/pause")
    async def api_pause(session_id: str) -> JSONResponse:
        return await _control(
            session_id, verb="pause", to="paused", allowed_from=("running",),
            event="session_paused",
        )

    @app.post("/api/sessions/{session_id}/resume")
    async def api_resume(session_id: str) -> JSONResponse:
        return await _control(
            session_id, verb="resume", to="running", allowed_from=("paused",),
            event="session_resumed",
        )

    @app.post("/api/sessions/{session_id}/abort")
    async def api_abort(session_id: str) -> JSONResponse:
        return await _control(
            session_id, verb="abort", to="aborted", allowed_from=("running", "paused"),
            event="session_aborted", bench_ok=True,
        )

    @app.post("/api/sessions/{session_id}/feedback")
    async def api_feedback(
        session_id: str,
        text: RequiredFormText,
        kind: FeedbackKind = Form("directive"),
        target_id: str = Form("", max_length=MAX_ID_CHARS),
    ) -> JSONResponse:
        target = clean_target(target_id)
        if problem := human_feedback_problem(kind, target, text):
            raise HTTPException(
                status_code=422, detail=f"cannot record this feedback: {problem}"
            )
        conn = await db_mod.connect(cfg)
        try:
            if await sess_repo.fetch(conn, session_id) is None:
                raise HTTPException(status_code=404, detail="session not found")
            # Hypothesis ids are global, so a pin or rejection sent to this URL
            # could otherwise change another session's idea. A target that does
            # not exist and one that belongs elsewhere get the same answer.
            if target:
                hyp = await hyp_repo.fetch(conn, target)
                if hyp is None or hyp.session_id != session_id:
                    raise HTTPException(
                        status_code=422, detail="target_id is not a hypothesis of this session"
                    )
            fb = SystemFeedback(
                id=ids.feedback_id(), session_id=session_id,
                created_at=datetime.now(UTC),
                source="human", kind=kind,
                target_id=target, text=text, active=True,
            )
            await fb_repo.insert(conn, fb)
            if kind == "pin" and target:
                await hyp_repo.set_state(conn, target, "pinned")
            elif kind == "rejection" and target:
                await hyp_repo.set_state(conn, target, "rejected")
            await GLOBAL_BUS.publish(session_id, "human_feedback", {
                "kind": kind, "target_id": target, "text": text[:200],
            })
            return JSONResponse({"ok": True, "feedback_id": fb.id})
        finally:
            await conn.close()

    @app.get("/healthz")
    async def health() -> JSONResponse:
        return JSONResponse({"ok": True})

    # quiet uvicorn access spam during streaming
    stdlib_logging.getLogger("uvicorn.access").setLevel(stdlib_logging.WARNING)
    return app


# ----------------------------- helpers ----------------------------- #


async def _list_sessions(cfg: Config) -> list[dict[str, Any]]:
    conn = await db_mod.connect(cfg)
    try:
        async with conn.execute(
            """SELECT id, status, research_goal, created_at, updated_at,
                      budget_usd, budget_used_usd,
                      (SELECT COUNT(*) FROM hypotheses WHERE session_id = s.id) AS n_hyps,
                      (SELECT MAX(elo) FROM hypotheses WHERE session_id = s.id) AS top_elo
                 FROM sessions s
                 ORDER BY updated_at DESC LIMIT 50""",
        ) as cur:
            rows = await cur.fetchall()
    finally:
        await conn.close()
    return [dict(r) for r in rows]


async def _recent_matches(conn, session_id: str, *, limit: int) -> list[dict[str, Any]]:
    async with conn.execute(
        """SELECT id, hyp_a, hyp_b, mode, winner, elo_a_after, elo_b_after, created_at
              FROM tournament_matches
             WHERE session_id=?
             ORDER BY created_at DESC LIMIT ?""",
        (session_id, limit),
    ) as cur:
        rows = await cur.fetchall()
    return [dict(r) for r in rows]
