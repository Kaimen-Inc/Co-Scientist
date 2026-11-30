"""The FastAPI app: feedback validation and background-run bookkeeping."""

from __future__ import annotations

import asyncio
import re
import threading
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import get_args

from fastapi.testclient import TestClient

from co_scientist import ids, web
from co_scientist.models import FeedbackKind, Hypothesis, ResearchPlan, Session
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
            r'<select name="kind">(.*?)</select>', page.read_text(), re.DOTALL
        ):
            offered |= set(re.findall(r'value="([^"]+)"', select))

    assert offered, "expected at least one feedback form"
    assert offered <= set(get_args(FeedbackKind))
