"""Tests for the obs/metrics aggregations."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from co_scientist.models import Hypothesis, ResearchPlan, Session, Transcript
from co_scientist.obs.metrics import session_metrics, to_dict
from co_scientist.storage.repos import events as events_repo
from co_scientist.storage.repos import hypotheses as hyp_repo
from co_scientist.storage.repos import sessions as sess_repo
from co_scientist.storage.repos import transcripts as tx_repo


async def _seed(conn, session_id: str = "ses_m") -> None:
    now = datetime.now(UTC)
    await sess_repo.insert(conn, Session(
        id=session_id, created_at=now, updated_at=now, status="running",
        research_goal="g", research_plan=ResearchPlan(objective="o"),
        config_snapshot={}, budget_tokens=1_000_000, budget_usd=10.0,
    ))
    await hyp_repo.insert(conn, Hypothesis(
        id="hyp_x", session_id=session_id, created_at=now,
        created_by="generation", strategy="literature",
        title="t", summary="s", full_text="f",
        artifact_path=f"artifacts/{session_id}/hypotheses/hyp_x.json",
        state="in_tournament", elo=1234.0, matches_played=3,
    ))
    await tx_repo.insert(conn, Transcript(
        id="trn_1", session_id=session_id, task_id=None,
        agent="generation", action="x", model="claude-opus-4-7",
        input_tokens=1000, output_tokens=200, cache_read=500, cache_write=0,
        cost_usd=0.12, started_at=now, finished_at=now,
        artifact_path=f"artifacts/{session_id}/transcripts/generation/trn_1.json",
    ))


@pytest.mark.asyncio
async def test_session_metrics_aggregates(conn) -> None:
    await _seed(conn)
    m = await session_metrics(conn, "ses_m")
    assert m.n_calls == 1
    assert m.input_tokens == 1000
    assert m.n_hypotheses == 1
    assert m.n_in_tournament == 1
    assert m.cost_usd == pytest.approx(0.12)
    # cache_hit_ratio = 500 / (500 + 0 + 1000) = 1/3
    assert m.cache_hit_ratio == pytest.approx(1 / 3)


@pytest.mark.asyncio
async def test_session_metrics_to_dict_roundtrips(conn) -> None:
    await _seed(conn, session_id="ses_m2")
    m = await session_metrics(conn, "ses_m2")
    d = to_dict(m)
    for key in (
        "n_calls", "input_tokens", "n_hypotheses",
        "n_in_tournament", "cost_usd", "cache_hit_ratio",
    ):
        assert key in d


# ----------------------------- latency ----------------------------- #

_T0 = datetime(2026, 1, 1, 12, 0, 0, tzinfo=UTC)


async def _seed_calls(
    conn, session_id: str, spans: list[tuple[datetime, datetime]]
) -> None:
    """A session with one transcript per (started_at, finished_at) pair."""
    now = datetime.now(UTC)
    await sess_repo.insert(conn, Session(
        id=session_id, created_at=now, updated_at=now, status="running",
        research_goal="g", research_plan=ResearchPlan(objective="o"),
        config_snapshot={}, budget_tokens=1_000_000, budget_usd=10.0,
    ))
    for i, (start, end) in enumerate(spans):
        await tx_repo.insert(conn, Transcript(
            id=f"trn_lat_{i}", session_id=session_id, task_id=None,
            agent="generation", action="x", model="claude-opus-4-7",
            started_at=start, finished_at=end,
            artifact_path=f"artifacts/{session_id}/transcripts/generation/trn_lat_{i}.json",
        ))


@pytest.mark.parametrize(
    ("start_offset_ms", "duration_ms"),
    [
        (900, 278),      # straddles a second boundary: whole-second maths said 1000
        (100, 278),      # inside one second: whole-second maths said 0
        (250, 3456),     # a few seconds apart: whole-second maths said 3000
        (0, 12_345),     # whole-second maths said 12000
    ],
)
async def test_latency_is_reported_in_milliseconds_not_whole_seconds(
    conn, start_offset_ms: int, duration_ms: int
) -> None:
    """strftime('%s') has one-second resolution, so a 278 ms call read as 0 or 1000 ms.

    With a single call p50 and p95 are both that call's latency.
    """
    start = _T0 + timedelta(milliseconds=start_offset_ms)
    await _seed_calls(conn, "ses_lat", [(start, start + timedelta(milliseconds=duration_ms))])

    m = await session_metrics(conn, "ses_lat")

    assert m.p50_latency_ms == pytest.approx(duration_ms, abs=1.0)
    assert m.p95_latency_ms == pytest.approx(duration_ms, abs=1.0)


async def test_latency_percentiles_across_several_calls(conn) -> None:
    durations_ms = [278, 1500, 3456]
    spans = [
        (_T0 + timedelta(seconds=10 * i), _T0 + timedelta(seconds=10 * i, milliseconds=d))
        for i, d in enumerate(durations_ms)
    ]
    await _seed_calls(conn, "ses_lat_many", spans)

    m = await session_metrics(conn, "ses_lat_many")

    assert m.p50_latency_ms == pytest.approx(1500, abs=1.0)
    assert m.p95_latency_ms == pytest.approx(3456, abs=1.0)


# ----------------------------- tool counters ----------------------------- #


async def test_tool_counters_count_tool_call_events_only(conn) -> None:
    """`tools_called` / `tool_errors` read events named 'tool_call', nothing else.

    No code emits that event today, so the counters are 0 in a real session.
    This pins what the query measures so wiring an emitter later is a one-line
    change with a test already waiting.
    """
    await _seed_calls(conn, "ses_tools", [])
    await events_repo.emit(
        conn, session_id="ses_tools", task_id=None, agent="reflection",
        event="tool_call", payload={"tool": "pubmed_search", "is_error": False},
    )
    await events_repo.emit(
        conn, session_id="ses_tools", task_id=None, agent="reflection",
        event="tool_call", payload={"tool": "web_fetch", "is_error": True},
    )
    # Events the Supervisor does emit must not be counted as tool calls.
    await events_repo.emit(
        conn, session_id="ses_tools", task_id=None, agent=None,
        event="task_completed", payload={"is_error": True},
    )

    m = await session_metrics(conn, "ses_tools")

    assert m.tools_called == 2
    assert m.tool_errors == 1
