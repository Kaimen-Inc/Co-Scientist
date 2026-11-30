"""The FastAPI app: feedback validation and background-run bookkeeping."""

from __future__ import annotations

import asyncio
import re
import threading
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import get_args

import pytest
from fastapi.testclient import TestClient

from co_scientist import ids, web
from co_scientist.models import FeedbackKind, Hypothesis, ResearchPlan, Session, SessionStatus
from co_scientist.storage.repos import hypotheses as hyp_repo
from co_scientist.storage.repos import sessions as sess_repo
from co_scientist.tests.fakes.net import LOCAL_UI
from co_scientist.web.app import create_app


async def _seed(conn) -> tuple[str, str]:
    """One session with one hypothesis; returns their ids."""
    now = datetime.now(UTC)
    await sess_repo.insert(conn, Session(
        id="ses_web", created_at=now, updated_at=now, status="running",
        research_goal="goal", research_plan=ResearchPlan(objective="x"),
        config_snapshot={}, budget_tokens=1000, budget_usd=1.0,
    ))
    hid = ids.hypothesis_id("ses_web", "generation/literature", "H.")
    await hyp_repo.insert(conn, Hypothesis(
        id=hid, session_id="ses_web", created_at=now, created_by="generation",
        strategy="literature", title="t", summary="H.", full_text="H.",
        artifact_path="a", elo=1200.0, matches_played=0, state="in_tournament",
    ))
    return "ses_web", hid


async def _session(
    conn, sid: str, status: SessionStatus = "running", *, bench: bool = False
) -> None:
    now = datetime.now(UTC)
    await sess_repo.insert(conn, Session(
        id=sid, created_at=now, updated_at=now, status=status,
        research_goal="goal", research_plan=ResearchPlan(objective="x"),
        config_snapshot={"bench_id": "bench_x"} if bench else {},
        budget_tokens=1000, budget_usd=1.0,
    ))


async def _hypothesis(conn, sid: str, text: str) -> str:
    hid = ids.hypothesis_id(sid, "generation/literature", text)
    await hyp_repo.insert(conn, Hypothesis(
        id=hid, session_id=sid, created_at=datetime.now(UTC), created_by="generation",
        strategy="literature", title="t", summary=text, full_text=text,
        artifact_path="a", elo=1200.0, matches_played=0, state="in_tournament",
    ))
    return hid


async def test_feedback_pin_marks_the_hypothesis_pinned(tmp_cfg, conn) -> None:
    sid, hid = await _seed(conn)

    with TestClient(create_app(tmp_cfg), base_url=LOCAL_UI) as client:
        r = client.post(
            f"/api/sessions/{sid}/feedback",
            data={"text": "promising", "kind": "pin", "target_id": hid},
        )

    assert r.status_code == 200
    pinned = await hyp_repo.fetch(conn, hid)
    assert pinned is not None
    assert pinned.state == "pinned"


async def test_feedback_with_an_unknown_kind_is_a_client_error(tmp_cfg, conn) -> None:
    """It used to reach the model constructor and surface as a 500."""
    sid, _ = await _seed(conn)

    with TestClient(create_app(tmp_cfg), base_url=LOCAL_UI) as client:
        r = client.post(
            f"/api/sessions/{sid}/feedback", data={"text": "x", "kind": "bogus"},
        )

    assert r.status_code == 422
    async with conn.execute("SELECT COUNT(*) FROM system_feedback") as cur:
        assert (await cur.fetchone())[0] == 0


# --------------------------------------------------------------------------- #
# feedback and the hypothesis page belong to the session named in the URL


async def _feedback_rows(conn) -> int:
    async with conn.execute("SELECT COUNT(*) FROM system_feedback") as cur:
        return (await cur.fetchone())[0]


async def test_feedback_to_an_unknown_session_is_404_not_a_server_error(tmp_cfg, conn) -> None:
    """The session's foreign key turned this into an unhandled IntegrityError."""
    app = create_app(tmp_cfg)
    with TestClient(app, base_url=LOCAL_UI, raise_server_exceptions=False) as client:
        r = client.post("/api/sessions/ses_gone/feedback", data={"text": "hello"})

    assert r.status_code == 404
    assert await _feedback_rows(conn) == 0


@pytest.mark.parametrize("kind", ["pin", "rejection", "directive"])
async def test_feedback_cannot_reach_another_sessions_hypothesis(tmp_cfg, conn, kind) -> None:
    sid, _ = await _seed(conn)
    await _session(conn, "ses_other")
    other = await _hypothesis(conn, "ses_other", "another session's idea")

    with TestClient(create_app(tmp_cfg), base_url=LOCAL_UI) as client:
        r = client.post(
            f"/api/sessions/{sid}/feedback",
            data={"text": "x", "kind": kind, "target_id": other},
        )

    assert r.status_code == 422
    untouched = await hyp_repo.fetch(conn, other)
    assert untouched is not None
    assert untouched.state == "in_tournament"
    assert await _feedback_rows(conn) == 0


async def test_feedback_cannot_target_a_hypothesis_that_does_not_exist(tmp_cfg, conn) -> None:
    sid, _ = await _seed(conn)

    with TestClient(create_app(tmp_cfg), base_url=LOCAL_UI) as client:
        r = client.post(
            f"/api/sessions/{sid}/feedback",
            data={"text": "x", "kind": "rejection", "target_id": "hyp_typo"},
        )

    assert r.status_code == 422
    assert await _feedback_rows(conn) == 0


async def test_hypothesis_page_requires_the_session_in_the_url(tmp_cfg, conn) -> None:
    sid, hid = await _seed(conn)
    await _session(conn, "ses_other")

    with TestClient(create_app(tmp_cfg), base_url=LOCAL_UI) as client:
        assert client.get(f"/sessions/{sid}/hypotheses/{hid}").status_code == 200
        assert client.get(f"/sessions/ses_other/hypotheses/{hid}").status_code == 404


# --------------------------------------------------------------------------- #
# pause, resume and abort only move a session along the lifecycle


class _Bus:
    def __init__(self) -> None:
        self.events: list[str] = []

    async def publish(self, session_id: str, name: str, payload: dict | None = None) -> None:
        self.events.append(name)


@pytest.mark.parametrize(
    ("action", "before", "code", "after"),
    [
        ("pause", "running", 200, "paused"),
        ("pause", "paused", 409, "paused"),
        ("pause", "done", 409, "done"),
        ("pause", "aborted", 409, "aborted"),
        ("resume", "paused", 200, "running"),
        ("resume", "running", 409, "running"),
        ("resume", "done", 409, "done"),        # no worker would pick it up: it would stay `running`
        ("resume", "failed", 409, "failed"),
        ("resume", "aborted", 409, "aborted"),
        ("abort", "running", 200, "aborted"),
        ("abort", "paused", 200, "aborted"),
        ("abort", "done", 409, "done"),         # a finished session is not rewritten
        ("abort", "failed", 409, "failed"),
        ("abort", "aborted", 409, "aborted"),
    ],
)
async def test_session_controls_only_move_a_session_along_the_lifecycle(
    tmp_cfg, conn, monkeypatch, action, before, code, after
) -> None:
    await _session(conn, "ses_ctl", before)
    bus = _Bus()
    monkeypatch.setattr("co_scientist.web.app.GLOBAL_BUS", bus)

    with TestClient(create_app(tmp_cfg), base_url=LOCAL_UI) as client:
        r = client.post(f"/api/sessions/ses_ctl/{action}")

    assert r.status_code == code, r.text
    row = await sess_repo.fetch(conn, "ses_ctl")
    assert row is not None
    assert row.status == after
    assert len(bus.events) == (1 if code == 200 else 0)      # nobody is told about a refusal
    if code == 409:
        assert before in r.json()["detail"]                   # says what the session is


@pytest.mark.parametrize("action", ["pause", "resume", "abort"])
def test_session_controls_on_an_unknown_session_are_404(tmp_cfg, action) -> None:
    with TestClient(create_app(tmp_cfg), base_url=LOCAL_UI) as client:
        assert client.post(f"/api/sessions/ses_gone/{action}").status_code == 404


_CONTROLS = ("pause", "resume", "abort")


def _controls_on_the_page(html: str, sid: str) -> set[str]:
    return {a for a in _CONTROLS if f'hx-post="/api/sessions/{sid}/{a}"' in html}


@pytest.mark.parametrize(
    ("status", "shown"),
    [
        ("running", {"pause", "abort"}),
        ("paused", {"resume", "abort"}),
        ("done", set()),
        ("failed", set()),
        ("aborted", set()),
    ],
)
async def test_the_session_page_shows_the_controls_that_apply(
    tmp_cfg, conn, status: SessionStatus, shown: set[str]
) -> None:
    """The buttons swap nothing when the answer is a 409, so a click on one that does not
    apply did nothing and said nothing."""
    await _session(conn, "ses_page", status)

    with TestClient(create_app(tmp_cfg), base_url=LOCAL_UI) as client:
        page = client.get("/sessions/ses_page")

    assert page.status_code == 200
    assert _controls_on_the_page(page.text, "ses_page") == shown


@pytest.mark.parametrize("status", get_args(SessionStatus))
async def test_the_session_page_shows_exactly_the_controls_the_api_accepts(
    tmp_cfg, conn, status: SessionStatus
) -> None:
    """One rule, written once in the routes: a page that offered more or less would drift."""
    shown: set[str] = set()
    accepted: set[str] = set()
    with TestClient(create_app(tmp_cfg), base_url=LOCAL_UI) as client:
        for action in _CONTROLS:
            sid = f"ses_{action}"
            await _session(conn, sid, status)
            if action in _controls_on_the_page(client.get(f"/sessions/{sid}").text, sid):
                shown.add(action)
            if client.post(f"/api/sessions/{sid}/{action}").status_code == 200:
                accepted.add(action)

    assert shown == accepted


@pytest.mark.parametrize("status", ["running", "paused"])
async def test_the_session_page_of_a_bench_shows_no_controls(
    tmp_cfg, conn, status: SessionStatus
) -> None:
    """The routes refuse a bench's private session, whatever its status."""
    await _session(conn, "ses_bench", status, bench=True)

    with TestClient(create_app(tmp_cfg), base_url=LOCAL_UI) as client:
        page = client.get("/sessions/ses_bench")

    assert page.status_code == 200
    assert _controls_on_the_page(page.text, "ses_bench") == set()


async def test_set_status_can_be_conditional_on_the_current_status(conn) -> None:
    await _session(conn, "ses_cond", "done")

    assert await sess_repo.set_status(conn, "ses_cond", "running", allowed_from=("paused",)) is False
    row = await sess_repo.fetch(conn, "ses_cond")
    assert row is not None and row.status == "done"
    assert await sess_repo.set_status(conn, "ses_cond", "paused", allowed_from=("done", "failed")) is True
    assert await sess_repo.set_status(conn, "ses_cond", "aborted") is True      # unconditional by default


def test_a_started_run_is_held_until_it_finishes(tmp_cfg, monkeypatch) -> None:
    """The loop keeps only a weak reference to a task, so the app must hold it."""
    from co_scientist.agents.supervisor import Supervisor

    release = threading.Event()

    async def slow_run(self, **_kwargs) -> str:
        while not release.is_set():
            await asyncio.sleep(0.01)
        return "ses_done"

    monkeypatch.setattr(Supervisor, "run_session", slow_run)
    tmp_cfg.secrets.OPENROUTER_API_KEY = "sk-or-fake"      # the new-session form checks the backend

    app = create_app(tmp_cfg)
    with TestClient(app, base_url=LOCAL_UI) as client:
        r = client.post("/sessions/new", data={"goal": "g"}, follow_redirects=False)
        assert r.status_code == 303
        runs = app.state.background_runs
        assert len(runs) == 1

        release.set()
        deadline = time.monotonic() + 5
        while runs and time.monotonic() < deadline:
            time.sleep(0.01)
        assert not runs, "a finished run must be released"


def test_the_forms_offer_only_kinds_the_api_accepts() -> None:
    """Every option in a feedback form must be a valid `FeedbackKind`."""
    templates = Path(web.__file__).parent / "templates"
    offered: set[str] = set()
    for page in templates.glob("*.html"):
        for select in re.findall(
            r'<select name="kind">(.*?)</select>', page.read_text(encoding="utf-8"), re.DOTALL
        ):
            offered |= set(re.findall(r'value="([^"]+)"', select))

    assert offered, "expected at least one feedback form"
    assert offered <= set(get_args(FeedbackKind))
