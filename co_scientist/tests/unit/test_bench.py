"""Tests for the bench runner.

We mock the LLM and the GenerationAgent so the test stays offline. The
runner's job is to (a) construct per-candidate Configs with the right
provider/model, (b) shepherd generation results into the candidate buckets,
(c) run round-robin pairings, and (d) aggregate Elo + win-rate correctly.
That's all unit-testable.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from co_scientist.bench import PRESETS, get_preset
from co_scientist.bench.runner import (
    BenchCandidate,
    _build_summary,
    _candidate_cfg,
    _CandidateState,
    _run_cross_tournament,
)
from co_scientist.config import Config
from co_scientist.models import Hypothesis, ResearchPlan, Session
from co_scientist.models.session import SessionStatus


def _make_hyp(hid: str, text: str = "h") -> Hypothesis:
    return Hypothesis(
        id=hid, session_id="ses", created_at=datetime.now(UTC),
        created_by="generation", strategy="literature",
        title="t", summary=text, full_text=text,
        artifact_path=f"artifacts/ses/hypotheses/{hid}.json",
        state="draft",
    )


# ----------------------------- presets ----------------------------- #


def test_every_preset_names_a_real_backend() -> None:
    """Candidates and judges must name a backend `get_provider` can construct."""
    from co_scientist.llm.provider import KNOWN_PROVIDERS

    for preset in PRESETS.values():
        for c in preset.candidates:
            assert c.provider in KNOWN_PROVIDERS, (
                f"{preset.name}/{c.label} names unknown provider {c.provider!r}"
            )
        backend, _, _model = preset.suggested_judge.partition(":")
        assert backend in KNOWN_PROVIDERS, (
            f"{preset.name} judge names unknown provider {backend!r}"
        )


def test_no_preset_mixes_backend_families() -> None:
    """A preset is one Elo tournament, so its candidates must be comparable.

    Under a CLI backend the harness delegates the tool loop to the CLI instead
    of driving it, so an API candidate and a CLI candidate in the same
    tournament would be scored against different harnesses, not different
    models. The judge has to sit in the same family for the same reason.
    """
    from co_scientist.llm.provider import CLI_BACKENDS

    for preset in PRESETS.values():
        families = {c.provider in CLI_BACKENDS for c in preset.candidates}
        assert len(families) == 1, (
            f"{preset.name} mixes API and CLI candidates: "
            f"{sorted({c.provider for c in preset.candidates})}"
        )
        judge_backend, _, _model = preset.suggested_judge.partition(":")
        assert (judge_backend in CLI_BACKENDS) == families.pop(), (
            f"{preset.name} judge {judge_backend!r} is not in the candidates' family"
        )


def test_claude_preset_spans_the_capability_tiers() -> None:
    p = get_preset("claude-aml")
    assert [c.label for c in p.candidates] == ["opus", "sonnet", "haiku"]
    assert all(c.provider == "claude_cli" for c in p.candidates)


def test_cross_backend_preset_pits_the_two_clis_against_each_other() -> None:
    p = get_preset("cross-backend-aml")
    assert {c.provider for c in p.candidates} == {"claude_cli", "codex_cli"}


def test_paper_aml_preset_bundles_goal_and_goldset() -> None:
    p = get_preset("claude-aml")
    assert p.default_goal is not None
    assert "AML" in p.default_goal or "acute myeloid leukemia" in p.default_goal.lower()
    # The strict methodology constraints should be in the prompt.
    g = p.default_goal.lower()
    assert "prior" in g and "preclinical" in g  # no prior evidence in AML
    assert "depmap" in g                         # no external inputs
    assert "ranked" in g                          # produces a ranked list
    assert p.goldset is not None
    entity_names = {e.name for e in p.goldset.entities}
    # The top-3 the paper ranked under no-prior-evidence methodology.
    assert entity_names == {"Nanvuranlat", "KIRA6", "Leflunomide"}


def test_vs_raw_preset_doubles_every_candidate() -> None:
    p = get_preset("claude-aml-vs-raw")
    # 3 base candidates x 2 modes = 6 entries.
    assert len(p.candidates) == 6
    modes = {c.mode for c in p.candidates}
    assert modes == {"pipeline", "direct"}
    # Labels are suffixed so the result table is unambiguous.
    pipe_labels = [c.label for c in p.candidates if c.mode == "pipeline"]
    raw_labels = [c.label for c in p.candidates if c.mode == "direct"]
    assert all(lbl.endswith("[pipe]") for lbl in pipe_labels)
    assert all(lbl.endswith("[raw]") for lbl in raw_labels)
    # Each base model appears in both modes (same model id, different mode).
    base_models = {c.model for c in p.candidates}
    for m in base_models:
        modes_for_m = {c.mode for c in p.candidates if c.model == m}
        assert modes_for_m == {"pipeline", "direct"}


def test_get_preset_raises_on_unknown_name() -> None:
    import pytest as _pytest

    with _pytest.raises(KeyError):
        get_preset("totally-made-up")


def test_presets_dict_listed() -> None:
    assert "claude-aml" in PRESETS


# ----------------------------- _candidate_cfg ----------------------------- #


def test_candidate_cfg_sets_backend_and_propagates_model_to_all_roles() -> None:
    base = Config()
    base.llm.provider = "claude_cli"
    cfg = _candidate_cfg(base, "codex_cli", "gpt-5.6-codex")
    assert cfg.llm.provider == "codex_cli"
    assert cfg.models.generation == "gpt-5.6-codex"
    assert cfg.models.reflection == "gpt-5.6-codex"
    assert cfg.models.ranking_pairwise == "gpt-5.6-codex"


def test_candidate_cfg_preserves_thinking_budgets() -> None:
    """Both backends map thinking budgets onto an effort tier, so unlike the
    old API path there is nothing to zero out per-vendor."""
    base = Config()
    base.thinking.generation_literature = 4000
    assert _candidate_cfg(base, "claude_cli", "opus").thinking.generation_literature == 4000
    assert _candidate_cfg(base, "codex_cli", "gpt-5.6-codex").thinking.generation_literature == 4000


def test_candidate_cfg_is_deep_copy() -> None:
    """Mutations to the per-candidate cfg must not leak back to the base."""
    base = Config()
    base.run.budget_usd = 25.0
    cfg = _candidate_cfg(base, "claude_cli", "sonnet")
    cfg.run.budget_usd = 999.0
    assert base.run.budget_usd == 25.0


def test_candidate_cfg_flattens_budget_shares_onto_generation() -> None:
    """Without this, a high-reasoning candidate fails admission on its very
    first call because the per-agent generation share (~20%) + half-reserve
    isn't enough headroom for one max-output reservation."""
    base = Config()
    cfg = _candidate_cfg(base, "claude_cli", "opus")
    assert cfg.budget_shares.generation == 1.0
    assert cfg.budget_shares.ranking == 0.0
    assert cfg.budget_shares.reflection == 0.0
    assert cfg.budget_shares.evolution == 0.0
    assert cfg.budget_shares.metareview == 0.0
    assert cfg.budget_shares.proximity == 0.0
    assert cfg.budget_shares.reserve == 0.0
    # Base must remain untouched.
    assert base.budget_shares.generation == 0.20


# ----------------------------- summary aggregation ----------------------------- #


def test_build_summary_orders_by_mean_elo_descending() -> None:
    a = _CandidateState(candidate_id="bcd_a", spec=BenchCandidate("low", "openrouter", "x"))
    a.elos = {"h1": 1000.0, "h2": 1100.0}
    a.wins, a.losses = 1, 5

    b = _CandidateState(candidate_id="bcd_b", spec=BenchCandidate("high", "openrouter", "y"))
    b.elos = {"h3": 1300.0, "h4": 1200.0}
    b.wins, b.losses = 5, 1

    s = _build_summary("bnc_x", "goal", [a, b], "anthropic", "claude-sonnet-4-6", n_matches=6)
    labels = [row["label"] for row in s["candidates"]]
    assert labels == ["high", "low"]


def test_build_summary_handles_no_matches() -> None:
    """A candidate that produced 0 hypotheses gets mean_elo=None and sorts last."""
    a = _CandidateState(candidate_id="a", spec=BenchCandidate("with_hyps", "p", "m"))
    a.elos = {"h": 1234.0}
    b = _CandidateState(candidate_id="b", spec=BenchCandidate("no_hyps", "p", "m"))
    # b has no elos
    s = _build_summary("bnc", "g", [a, b], "anthropic", "x", n_matches=1)
    assert s["candidates"][0]["label"] == "with_hyps"
    assert s["candidates"][1]["label"] == "no_hyps"
    assert s["candidates"][1]["mean_elo"] is None


# ----------------------------- cross-tournament ----------------------------- #


@pytest.mark.asyncio
async def test_cross_tournament_runs_n_matches_per_pair(conn) -> None:
    """With 3 candidates the round-robin is C(3,2)=3 pairs.
    matches_per_pair=2 → 6 total matches; each candidate appears in
    exactly 2*2=4 of them."""
    cfg = Config()
    plan = ResearchPlan(objective="g", preferences=[])
    ses = Session(
        id="ses_b", created_at=datetime.now(UTC), updated_at=datetime.now(UTC),
        status="running", research_goal="g", research_plan=plan,
        config_snapshot={}, budget_tokens=10_000, budget_usd=1.0,
    )

    # Make 3 candidates, each with 1 hypothesis
    states = []
    for lbl in ["A", "B", "C"]:
        st = _CandidateState(candidate_id=f"bcd_{lbl}",
                             spec=BenchCandidate(lbl, "openrouter", f"model-{lbl}"))
        h = _make_hyp(f"hyp_{lbl}")
        st.hypotheses = [h]
        st.elos = {h.id: 1200.0}
        st.matches_played = {h.id: 0}
        states.append(st)

    # We still need a bench row so insert_match's FK is satisfied.
    await conn.execute(
        """INSERT INTO bench_runs(id, created_at, updated_at, status, research_goal,
                                  judge_provider, judge_model, config_snapshot)
           VALUES ('bnc_t', ?, ?, 'running', 'g', 'mock', 'mock', '{}')""",
        (datetime.now(UTC).isoformat(), datetime.now(UTC).isoformat()),
    )
    for st in states:
        await conn.execute(
            """INSERT INTO bench_candidates(id, bench_id, label, provider, model)
               VALUES (?, 'bnc_t', ?, ?, ?)""",
            (st.candidate_id, st.spec.label, st.spec.provider, st.spec.model),
        )
    await conn.commit()

    # Mock the judge: A always wins, B always loses to A, C loses to both.
    async def fake_judge(judge_llm, judge_cfg, ses, a, b):
        winner = "a" if a.id < b.id else "b"
        return winner, "mock rationale", 0.0001, 50

    with patch("co_scientist.bench.runner._judge_match", side_effect=fake_judge):
        result = await _run_cross_tournament(
            conn, "bnc_t", ses, states,
            judge_llm=MagicMock(), judge_cfg=cfg, matches_per_pair=2,
        )

    assert result.n_matches == 6
    assert result.n_failures == 0
    # Each candidate played 2 (vs each other candidate) * 2 = 4 matches
    for st in states:
        assert st.wins + st.losses == 4
    # The candidate with the lexicographically smallest hyp_id ("hyp_A") wins
    # every match it plays (4 wins, 0 losses).
    assert states[0].wins == 4
    assert states[0].losses == 0


@pytest.mark.asyncio
async def test_cross_tournament_handles_empty_candidate(conn) -> None:
    """A candidate whose generation failed (no hyps) is skipped, not crashed."""
    cfg = Config()
    plan = ResearchPlan(objective="g", preferences=[])
    ses = Session(
        id="ses_b2", created_at=datetime.now(UTC), updated_at=datetime.now(UTC),
        status="running", research_goal="g", research_plan=plan,
        config_snapshot={}, budget_tokens=10_000, budget_usd=1.0,
    )

    good = _CandidateState(candidate_id="bcd_good",
                           spec=BenchCandidate("good", "openrouter", "m"))
    h = _make_hyp("hyp_g")
    good.hypotheses = [h]
    good.elos = {h.id: 1200.0}
    good.matches_played = {h.id: 0}

    bad = _CandidateState(candidate_id="bcd_bad",
                          spec=BenchCandidate("bad", "openrouter", "m"))
    bad.error = "API unavailable"
    # bad.hypotheses stays empty

    await conn.execute(
        """INSERT INTO bench_runs(id, created_at, updated_at, status, research_goal,
                                  judge_provider, judge_model, config_snapshot)
           VALUES ('bnc_t2', ?, ?, 'running', 'g', 'mock', 'mock', '{}')""",
        (datetime.now(UTC).isoformat(), datetime.now(UTC).isoformat()),
    )
    await conn.execute(
        "INSERT INTO bench_candidates(id, bench_id, label, provider, model) VALUES ('bcd_good', 'bnc_t2', 'g', 'p', 'm')"
    )
    await conn.execute(
        "INSERT INTO bench_candidates(id, bench_id, label, provider, model) VALUES ('bcd_bad', 'bnc_t2', 'b', 'p', 'm')"
    )
    await conn.commit()

    with patch("co_scientist.bench.runner._judge_match", new=AsyncMock(return_value=("a", "ok", 0.0, 10))):
        result = await _run_cross_tournament(
            conn, "bnc_t2", ses, [good, bad],
            judge_llm=MagicMock(), judge_cfg=cfg, matches_per_pair=2,
        )
    # No matches possible because `bad` has no hypotheses.
    assert result.n_matches == 0
    assert result.n_failures == 0


# ----------------------------- run_bench: end-to-end ----------------------------- #


@pytest.mark.asyncio
async def test_run_bench_writes_summary_and_status(tmp_cfg) -> None:
    """End-to-end with a mocked generation step + judge — confirms persistence."""
    from co_scientist.bench import run_bench

    # Drive Generation to produce 1 hypothesis per call, deterministically.
    async def fake_execute(self, task):
        from co_scientist.models import TaskResult
        hid = f"hyp_{task.payload.get('strategy', 'x')}_{task.id[-6:]}"
        async with self.deps.db.execute(
            """INSERT INTO hypotheses(id, session_id, created_at, created_by,
                                       strategy, title, summary, full_text,
                                       artifact_path, state)
               VALUES (?, ?, ?, 'generation', 'literature',
                       't', 'a summary', 'a body',
                       ?, 'draft')""",
            (hid, task.session_id, datetime.now(UTC).isoformat(),
             f"artifacts/{task.session_id}/hypotheses/{hid}.json"),
        ):
            pass
        await self.deps.db.commit()
        return TaskResult(kind="hypothesis_created", hypothesis_ids=[hid])

    # Mock the judge with a stable side: a always wins.
    async def fake_judge(judge_llm, judge_cfg, ses, a, b):
        return "a", "fake", 0.0, 5

    with (
        patch("co_scientist.bench.runner.GenerationAgent.execute", new=fake_execute),
        patch("co_scientist.bench.runner._judge_match", side_effect=fake_judge),
        patch("co_scientist.bench.runner.get_provider", return_value=MagicMock()),
    ):
        outcome = await run_bench(
            tmp_cfg,
            goal="test goal",
            candidates=[
                BenchCandidate("a", "claude_cli", "opus"),
                BenchCandidate("b", "claude_cli", "sonnet"),
            ],
            n_hyps_per_candidate=1,
            matches_per_pair=2,
            judge_provider="claude_cli",
            judge_model="sonnet",
        )

    assert outcome.bench_id.startswith("bnc_")
    assert outcome.matches_played == 2
    # Both candidates produced 1 hyp; both played 2 matches; one is fully
    # dominated by the fake judge.
    labels = {row["label"]: row for row in outcome.candidates}
    assert set(labels) == {"a", "b"}
    # Each candidate has its mean_elo populated.
    assert all(row["mean_elo"] is not None for row in outcome.candidates)


# ----------------------------- run_bench: failures ----------------------------- #


async def _insert_hypothesis(self, task):
    """Stand-in for GenerationAgent.execute: one hypothesis row per call."""
    from co_scientist.models import TaskResult

    hid = f"hyp_{task.id[-8:]}"
    await self.deps.db.execute(
        """INSERT INTO hypotheses(id, session_id, created_at, created_by, strategy,
                                  title, summary, full_text, artifact_path, state)
           VALUES (?, ?, ?, 'generation', 'literature', 't', 'a summary', 'a body', ?, 'draft')""",
        (hid, task.session_id, datetime.now(UTC).isoformat(),
         f"artifacts/{task.session_id}/hypotheses/{hid}.json"),
    )
    await self.deps.db.commit()
    return TaskResult(kind="hypothesis_created", hypothesis_ids=[hid])


def _iteration(task) -> int:
    return int(task.idempotency_key.rsplit("::", 1)[1])


async def _run_bench(cfg, execute, *, n_hyps: int = 2, matches: int = 2, llm=None, judge=None):
    """run_bench over two candidates, with only generation and the judge stubbed."""
    from co_scientist.bench import run_bench

    async def fake_judge(judge_llm, judge_cfg, ses, a, b):
        return "a", "fake", 0.0, 5

    with (
        patch("co_scientist.bench.runner.GenerationAgent.execute", new=execute),
        patch("co_scientist.bench.runner._judge_match", side_effect=judge or fake_judge),
        patch("co_scientist.bench.runner.get_provider", return_value=llm or MagicMock()),
    ):
        return await run_bench(
            cfg, goal="g",
            candidates=[
                BenchCandidate("a", "claude_cli", "opus"),
                BenchCandidate("b", "claude_cli", "sonnet"),
            ],
            n_hyps_per_candidate=n_hyps, matches_per_pair=matches,
            judge_provider="claude_cli", judge_model="sonnet",
        )


async def _scalars(conn, sql: str) -> list:
    async with conn.execute(sql) as cur:
        return [row[0] for row in await cur.fetchall()]


@pytest.mark.asyncio
async def test_bench_where_every_generation_fails_is_recorded_as_failed(tmp_cfg, conn) -> None:
    """With every call raising 401 the bench used to be written as `done`, with
    no error on any candidate: indistinguishable from a model that was never asked."""

    async def always_401(self, task):
        raise RuntimeError("401 Unauthorized: invalid API key")

    outcome = await _run_bench(tmp_cfg, always_401)

    assert [row["n_hypotheses"] for row in outcome.candidates] == [0, 0]
    for row in outcome.candidates:
        assert "401 Unauthorized" in row["error"]
        assert row["n_errors"] == 2          # both iterations, not just the last
    assert await _scalars(conn, "SELECT status FROM bench_runs") == ["failed"]
    stored = await _scalars(conn, "SELECT error FROM bench_candidates")
    assert len(stored) == 2 and all("401 Unauthorized" in e for e in stored)
    assert outcome.artifact_path             # the evidence is still written


@pytest.mark.asyncio
async def test_bench_with_some_failed_generations_records_them_but_is_done(
    tmp_cfg, conn
) -> None:
    async def first_call_fails(self, task):
        if _iteration(task) == 0:
            raise RuntimeError("429 rate limited")
        return await _insert_hypothesis(self, task)

    outcome = await _run_bench(tmp_cfg, first_call_fails)

    for row in outcome.candidates:
        assert row["n_hypotheses"] == 1
        assert row["n_errors"] == 1
        assert "429 rate limited" in row["error"]
    assert await _scalars(conn, "SELECT status FROM bench_runs") == ["done"]


@pytest.mark.asyncio
async def test_bench_keeps_the_last_error_and_bounds_its_length(tmp_cfg) -> None:
    from co_scientist.bench.runner import _ERROR_MAX_CHARS

    async def failing(self, task):
        raise RuntimeError(f"failure {_iteration(task)} " + "x" * 10_000)

    outcome = await _run_bench(tmp_cfg, failing)

    for row in outcome.candidates:
        assert row["error"].startswith("failure 1 ")     # the last one, not the first
        assert len(row["error"]) == _ERROR_MAX_CHARS


@pytest.mark.asyncio
async def test_direct_mode_failures_are_recorded_too(tmp_cfg, conn) -> None:
    from co_scientist.bench import run_bench

    llm = MagicMock()
    llm.call = AsyncMock(side_effect=RuntimeError("401 Unauthorized: invalid API key"))
    with patch("co_scientist.bench.runner.get_provider", return_value=llm):
        outcome = await run_bench(
            tmp_cfg, goal="g",
            candidates=[
                BenchCandidate("a", "claude_cli", "opus", mode="direct"),
                BenchCandidate("b", "claude_cli", "sonnet", mode="direct"),
            ],
            n_hyps_per_candidate=2, matches_per_pair=0,
            judge_provider="claude_cli", judge_model="sonnet",
        )

    for row in outcome.candidates:
        assert row["n_hypotheses"] == 0
        assert row["n_errors"] == 2
        assert "401 Unauthorized" in row["error"]
    assert await _scalars(conn, "SELECT status FROM bench_runs") == ["failed"]


# ----------------------------- run_bench: judge failures ----------------------------- #
#
# `_run_cross_tournament` has to survive one bad judge call, but a failure that is
# only logged leaves a judge that failed every call looking like a tournament that
# was never played: a table of untouched Elo ratings, a bench marked `done`, exit 0.


@pytest.mark.asyncio
async def test_bench_where_the_judge_fails_every_match_is_recorded_as_failed(
    tmp_cfg, conn
) -> None:
    async def always_401(judge_llm, judge_cfg, ses, a, b):
        raise RuntimeError("401 Unauthorized: invalid judge key")

    outcome = await _run_bench(tmp_cfg, _insert_hypothesis, judge=always_401)

    assert outcome.matches_played == 0
    assert outcome.match_failures == 2                      # one pair, two matches
    assert outcome.last_match_error is not None
    assert "401 Unauthorized" in outcome.last_match_error
    assert await _scalars(conn, "SELECT status FROM bench_runs") == ["failed"]
    [(_, status)] = await _bench_session(conn, outcome.bench_id)
    assert status == "failed"
    # The evidence is in the artifact too, next to the candidates' own errors.
    from co_scientist.storage.artifacts import read_json

    summary = await read_json(tmp_cfg, outcome.artifact_path)
    assert summary["n_match_failures"] == 2
    assert "401 Unauthorized" in summary["match_error"]


@pytest.mark.asyncio
async def test_bench_where_the_judge_fails_some_matches_records_them_but_is_done(
    tmp_cfg, conn
) -> None:
    calls = 0

    async def first_call_fails(judge_llm, judge_cfg, ses, a, b):
        nonlocal calls
        calls += 1
        if calls == 1:
            raise RuntimeError("429 rate limited")
        return "a", "fake", 0.0, 5

    outcome = await _run_bench(tmp_cfg, _insert_hypothesis, judge=first_call_fails)

    assert outcome.matches_played == 1
    assert outcome.match_failures == 1
    assert outcome.last_match_error is not None
    assert "429 rate limited" in outcome.last_match_error
    assert await _scalars(conn, "SELECT status FROM bench_runs") == ["done"]


@pytest.mark.asyncio
async def test_judge_error_text_is_bounded(tmp_cfg) -> None:
    from co_scientist.bench.runner import _ERROR_MAX_CHARS

    async def failing(judge_llm, judge_cfg, ses, a, b):
        raise RuntimeError("x" * 10_000)

    outcome = await _run_bench(tmp_cfg, _insert_hypothesis, judge=failing)

    assert outcome.last_match_error is not None
    assert len(outcome.last_match_error) == _ERROR_MAX_CHARS


@pytest.mark.asyncio
async def test_a_bench_where_only_one_candidate_produced_anything_compared_nothing_and_failed(
    tmp_cfg, conn
) -> None:
    """One productive candidate means no pair to judge, so the judge is never asked.
    The tournament was asked for and no match was played, so nothing was compared:
    `done` and exit 0 would read as a result."""

    async def only_opus_answers(self, task):
        if self.deps.cfg.models.generation == "sonnet":
            raise RuntimeError("sonnet is down")
        return await _insert_hypothesis(self, task)

    outcome = await _run_bench(tmp_cfg, only_opus_answers)

    assert outcome.matches_played == 0
    assert outcome.match_failures == 0                      # the judge was not blamed
    assert outcome.compared_nothing
    assert await _scalars(conn, "SELECT status FROM bench_runs") == ["failed"]
    [(_, status)] = await _bench_session(conn, outcome.bench_id)
    assert status == "failed"
    # The evidence is in the artifact: which candidate produced nothing, and why.
    from co_scientist.storage.artifacts import read_json

    summary = await read_json(tmp_cfg, outcome.artifact_path)
    by_label = {row["label"]: row for row in summary["candidates"]}
    assert by_label["b"]["n_hypotheses"] == 0
    assert "sonnet is down" in by_label["b"]["error"]


@pytest.mark.asyncio
async def test_a_bench_that_only_generates_is_done_without_a_match(tmp_cfg, conn) -> None:
    """`--matches 0` asks for no comparison, so having made none is not a failure."""
    outcome = await _run_bench(tmp_cfg, _insert_hypothesis, matches=0)

    assert outcome.matches_played == 0
    assert not outcome.compared_nothing
    assert await _scalars(conn, "SELECT status FROM bench_runs") == ["done"]
    [(_, status)] = await _bench_session(conn, outcome.bench_id)
    assert status == "done"


# ----------------------------- run_bench: invalid verdicts ----------------------------- #
#
# A judge that answers without naming a winner (no `record_verdict` call, or a
# `winner` that is neither "1" nor "2") gives a match that is stored but moves no
# Elo. A judge that did only that compared nothing, exactly as one that raised on
# every call did: a table of untouched ratings must not be a `done` bench.


async def _no_winner(judge_llm, judge_cfg, ses, a, b):
    return None, "I cannot decide between these.", 0.0, 5


@pytest.mark.asyncio
async def test_bench_where_the_judge_names_no_winner_on_any_match_is_recorded_as_failed(
    tmp_cfg, conn
) -> None:
    outcome = await _run_bench(tmp_cfg, _insert_hypothesis, judge=_no_winner)

    assert outcome.invalid_verdicts == 2                    # one pair, two matches
    assert outcome.match_failures == 0
    assert outcome.compared_nothing
    assert [row["mean_elo"] for row in outcome.candidates] == [1200.0, 1200.0]
    assert await _scalars(conn, "SELECT status FROM bench_runs") == ["failed"]
    [(_, status)] = await _bench_session(conn, outcome.bench_id)
    assert status == "failed"
    # The evidence is in the artifact too, next to the judge's failed calls.
    from co_scientist.storage.artifacts import read_json

    summary = await read_json(tmp_cfg, outcome.artifact_path)
    assert summary["n_invalid_verdicts"] == 2
    assert summary["n_match_failures"] == 0


@pytest.mark.asyncio
async def test_bench_with_some_invalid_verdicts_records_them_but_is_done(tmp_cfg, conn) -> None:
    calls = 0

    async def first_names_no_winner(judge_llm, judge_cfg, ses, a, b):
        nonlocal calls
        calls += 1
        if calls == 1:
            return await _no_winner(judge_llm, judge_cfg, ses, a, b)
        return "a", "fake", 0.0, 5

    outcome = await _run_bench(tmp_cfg, _insert_hypothesis, judge=first_names_no_winner)

    assert outcome.invalid_verdicts == 1
    assert not outcome.compared_nothing                     # one valid verdict is a comparison
    assert await _scalars(conn, "SELECT status FROM bench_runs") == ["done"]
    [(_, status)] = await _bench_session(conn, outcome.bench_id)
    assert status == "done"


@pytest.mark.asyncio
async def test_matches_played_still_counts_every_match_the_judge_answered(
    tmp_cfg, conn
) -> None:
    """Valid or not, it is the number of rows in `bench_matches`, which the report script
    and the stored artifacts have always counted, so invalid verdicts are a subset of it."""
    calls = 0

    async def first_names_no_winner(judge_llm, judge_cfg, ses, a, b):
        nonlocal calls
        calls += 1
        if calls == 1:
            return await _no_winner(judge_llm, judge_cfg, ses, a, b)
        return "a", "fake", 0.0, 5

    outcome = await _run_bench(tmp_cfg, _insert_hypothesis, judge=first_names_no_winner)

    assert outcome.matches_played == 2
    assert await _scalars(conn, "SELECT COUNT(*) FROM bench_matches") == [2]
    assert await _scalars(conn, "SELECT COUNT(*) FROM bench_matches WHERE winner IS NULL") == [1]
    from co_scientist.storage.artifacts import read_json

    assert (await read_json(tmp_cfg, outcome.artifact_path))["n_matches"] == 2


@pytest.mark.asyncio
async def test_bench_where_every_call_raised_or_named_no_winner_is_recorded_as_failed(
    tmp_cfg, conn
) -> None:
    calls = 0

    async def raises_then_names_no_winner(judge_llm, judge_cfg, ses, a, b):
        nonlocal calls
        calls += 1
        if calls == 1:
            raise RuntimeError("503 overloaded")
        return await _no_winner(judge_llm, judge_cfg, ses, a, b)

    outcome = await _run_bench(tmp_cfg, _insert_hypothesis, judge=raises_then_names_no_winner)

    assert (outcome.match_failures, outcome.invalid_verdicts) == (1, 1)
    assert outcome.compared_nothing
    assert await _scalars(conn, "SELECT status FROM bench_runs") == ["failed"]


@pytest.mark.parametrize(
    ("requested", "played", "invalid", "failed", "compared_nothing"),
    [
        (True, 0, 0, 0, True),     # never asked: fewer than two candidates had anything
        (False, 0, 0, 0, False),   # `--matches 0`: no comparison was wanted
        (False, 0, 0, 2, False),
        (True, 4, 0, 0, False),
        (True, 0, 0, 2, True),     # every call raised
        (True, 2, 2, 0, True),     # every answer named no winner
        (True, 2, 2, 1, True),     # a mix of the two, and nothing valid
        (True, 3, 2, 0, False),    # one valid verdict is a comparison
        (True, 3, 2, 5, False),
    ],
)
def test_a_bench_compared_nothing_when_a_tournament_was_wanted_and_no_verdict_was_valid(
    requested: bool, played: int, invalid: int, failed: int, compared_nothing: bool
) -> None:
    from co_scientist.bench import BenchOutcome

    outcome = BenchOutcome(
        bench_id="bnc", candidates=[], matches_played=played, total_cost_usd=0.0,
        artifact_path="x", match_failures=failed, invalid_verdicts=invalid,
        matches_requested=requested,
    )

    assert outcome.compared_nothing is compared_nothing


@pytest.mark.asyncio
async def test_cross_tournament_counts_an_invalid_verdict_and_moves_no_elo(conn) -> None:
    cfg = Config()
    plan = ResearchPlan(objective="g", preferences=[])
    ses = Session(
        id="ses_inv", created_at=datetime.now(UTC), updated_at=datetime.now(UTC),
        status="running", research_goal="g", research_plan=plan,
        config_snapshot={}, budget_tokens=10_000, budget_usd=1.0,
    )
    states = []
    await conn.execute(
        """INSERT INTO bench_runs(id, created_at, updated_at, status, research_goal,
                                  judge_provider, judge_model, config_snapshot)
           VALUES ('bnc_inv', ?, ?, 'running', 'g', 'mock', 'mock', '{}')""",
        (datetime.now(UTC).isoformat(), datetime.now(UTC).isoformat()),
    )
    for lbl in ["A", "B"]:
        st = _CandidateState(candidate_id=f"bcd_inv_{lbl}",
                             spec=BenchCandidate(lbl, "openrouter", f"model-{lbl}"))
        h = _make_hyp(f"hyp_inv_{lbl}")
        st.hypotheses = [h]
        st.elos = {h.id: 1200.0}
        st.matches_played = {h.id: 0}
        states.append(st)
        await conn.execute(
            "INSERT INTO bench_candidates(id, bench_id, label, provider, model) VALUES (?, 'bnc_inv', ?, 'p', 'm')",
            (st.candidate_id, lbl),
        )
    await conn.commit()

    with patch("co_scientist.bench.runner._judge_match", side_effect=_no_winner):
        result = await _run_cross_tournament(
            conn, "bnc_inv", ses, states,
            judge_llm=MagicMock(), judge_cfg=cfg, matches_per_pair=3,
        )

    assert (result.n_matches, result.n_invalid, result.n_failures) == (3, 3, 0)
    for st in states:
        assert st.elos == {f"hyp_inv_{st.spec.label}": 1200.0}
        assert st.wins + st.losses == 0


# ----------------------------- run_bench: the private session ----------------------------- #
#
# The Generation agent needs a real session row and task rows (transcripts have
# foreign keys into both), so a bench creates them. They must not outlive it as
# something that looks like live work: `co-scientist list` would show the session
# as running forever, and `resume` would run it as a real session.


async def _bench_session(conn, bench_id: str) -> list:
    # The same lookup scripts/build_bench_report.py uses to find a bench's session.
    async with conn.execute(
        "SELECT id, status FROM sessions WHERE json_extract(config_snapshot, '$.bench_id') = ?",
        (bench_id,),
    ) as cur:
        return [tuple(row) for row in await cur.fetchall()]


@pytest.mark.asyncio
async def test_finished_bench_leaves_its_session_done_and_no_runnable_tasks(
    tmp_cfg, conn
) -> None:
    outcome = await _run_bench(tmp_cfg, _insert_hypothesis)

    # The row stays, since the report script finds a bench's hypotheses through it.
    [(_, status)] = await _bench_session(conn, outcome.bench_id)
    assert status == "done"
    runnable = "SELECT COUNT(*) FROM tasks WHERE status IN ('pending', 'leased', 'in_progress')"
    assert await _scalars(conn, runnable) == [0]


@pytest.mark.asyncio
async def test_a_bench_session_says_so_and_a_research_session_does_not(tmp_cfg, conn) -> None:
    """The CLI and the dashboard refuse to pause or resume the private session of a bench
    (and tell an abort that it does not stop one), and know it by the snapshot the runner
    writes, so this runs the real runner."""
    from co_scientist.storage.repos import sessions as sess_repo

    outcome = await _run_bench(tmp_cfg, _insert_hypothesis)

    [(session_id, _)] = await _bench_session(conn, outcome.bench_id)
    bench_session = await sess_repo.fetch(conn, session_id)
    assert bench_session is not None
    assert bench_session.is_bench_session
    assert not bench_session.model_copy(update={"config_snapshot": {"k": 1}}).is_bench_session


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("before", "after"),
    [("running", "done"), ("paused", "done"), ("aborted", "aborted")],
)
async def test_a_bench_that_ends_does_not_overwrite_a_status_someone_else_set(
    conn, before: SessionStatus, after: SessionStatus
) -> None:
    """The bench put its session in `running`, and retires one that is still live (`running`
    or `paused`, a status an older release let a command set) and no other."""
    from co_scientist.bench.runner import _retire_bench_session
    from co_scientist.storage.repos import sessions as sess_repo

    now = datetime.now(UTC)
    await sess_repo.insert(conn, Session(
        id="ses_bench", created_at=now, updated_at=now, status=before,
        research_goal="g", research_plan=ResearchPlan(objective="g"),
        config_snapshot={"bench_id": "bench_x"}, budget_tokens=10_000, budget_usd=1.0,
    ))

    await _retire_bench_session(conn, "ses_bench", "done")

    retired = await sess_repo.fetch(conn, "ses_bench")
    assert retired is not None
    assert retired.status == after


@pytest.mark.asyncio
async def test_an_abort_while_the_bench_runs_stands_when_the_bench_ends(tmp_cfg, conn) -> None:
    """`co-scientist abort` on a bench's session does not stop the bench (nothing reads it),
    so the bench runs on and ends: the status the user set stays, the bench is `done`."""
    from co_scientist.storage.repos import sessions as sess_repo

    started: list[str] = []
    moves: list[bool] = []

    async def execute_after_an_abort(self, task):
        if not started:
            started.append(task.id)     # before the first await: the bench runs its calls concurrently
            moves.append(
                await sess_repo.set_status(
                    self.deps.db, task.session_id, "aborted", allowed_from=("running", "paused")
                )
            )
        return await _insert_hypothesis(self, task)

    outcome = await _run_bench(tmp_cfg, execute_after_an_abort)

    assert moves == [True]
    [(_, status)] = await _bench_session(conn, outcome.bench_id)
    assert status == "aborted"
    assert await _scalars(conn, f"SELECT status FROM bench_runs WHERE id = '{outcome.bench_id}'") == ["done"]


@pytest.mark.asyncio
async def test_failed_bench_leaves_its_session_failed_and_cancels_what_was_requeued(
    tmp_cfg, conn
) -> None:
    """A failed call is requeued as `pending`, which a resumed session would run."""

    async def always_401(self, task):
        raise RuntimeError("401 Unauthorized: invalid API key")

    outcome = await _run_bench(tmp_cfg, always_401)

    [(_, status)] = await _bench_session(conn, outcome.bench_id)
    assert status == "failed"
    assert set(await _scalars(conn, "SELECT status FROM tasks")) == {"cancelled"}


@pytest.mark.asyncio
async def test_crashed_bench_leaves_its_session_failed(tmp_cfg, conn) -> None:
    with (
        patch(
            "co_scientist.bench.runner._run_cross_tournament",
            side_effect=RuntimeError("tournament exploded"),
        ),
        pytest.raises(RuntimeError, match="tournament exploded"),
    ):
        await _run_bench(tmp_cfg, _insert_hypothesis)

    assert await _scalars(conn, "SELECT status FROM bench_runs") == ["failed"]
    assert await _scalars(conn, "SELECT status FROM sessions") == ["failed"]
    runnable = "SELECT COUNT(*) FROM tasks WHERE status IN ('pending', 'leased', 'in_progress')"
    assert await _scalars(conn, runnable) == [0]


@pytest.mark.asyncio
async def test_cancelled_bench_leaves_nothing_that_looks_live(tmp_cfg, conn) -> None:
    """Ctrl-C reaches run_bench as CancelledError, which is not an Exception.

    The handler for failures never ran, so the bench row and its private session
    stayed `running` with their tasks unfinished: `co-scientist list` showed a
    live run forever and `resume` would have picked it up.
    """
    import asyncio

    async def interrupted(self, task):
        raise asyncio.CancelledError

    with pytest.raises(asyncio.CancelledError):
        await _run_bench(tmp_cfg, interrupted)

    assert await _scalars(conn, "SELECT status FROM bench_runs") == ["aborted"]
    assert await _scalars(conn, "SELECT status FROM sessions") == ["aborted"]
    runnable = "SELECT COUNT(*) FROM tasks WHERE status IN ('pending', 'leased', 'in_progress')"
    assert await _scalars(conn, runnable) == [0]


@pytest.mark.asyncio
async def test_bench_cancelled_during_the_tournament_is_aborted_too(tmp_cfg, conn) -> None:
    import asyncio

    with (
        patch(
            "co_scientist.bench.runner._run_cross_tournament",
            side_effect=asyncio.CancelledError,
        ),
        pytest.raises(asyncio.CancelledError),
    ):
        await _run_bench(tmp_cfg, _insert_hypothesis)

    assert await _scalars(conn, "SELECT status FROM bench_runs") == ["aborted"]
    assert await _scalars(conn, "SELECT status FROM sessions") == ["aborted"]


@pytest.mark.asyncio
async def test_crash_before_the_session_exists_surfaces_as_itself(tmp_cfg, conn) -> None:
    with (
        patch(
            "co_scientist.bench.runner._insert_bench_row",
            side_effect=RuntimeError("disk full"),
        ),
        pytest.raises(RuntimeError, match="disk full"),
    ):
        await _run_bench(tmp_cfg, _insert_hypothesis)

    assert await _scalars(conn, "SELECT COUNT(*) FROM sessions") == [0]


@pytest.mark.asyncio
async def test_list_shows_no_running_session_after_a_bench(tmp_cfg, cli) -> None:
    import asyncio

    await _run_bench(tmp_cfg, _insert_hypothesis)

    # The CLI runs its own event loop, so it needs a thread of its own here.
    result = await asyncio.to_thread(cli, "list")

    assert result.exit_code == 0
    assert "done" in result.output
    assert "running" not in result.output


@pytest.mark.asyncio
async def test_web_index_lists_a_finished_bench_session(tmp_cfg, conn) -> None:
    """The README says so: a bench is not hidden from the session list."""
    import asyncio

    from fastapi.testclient import TestClient

    from co_scientist.tests.fakes.net import LOCAL_UI
    from co_scientist.web.app import create_app

    outcome = await _run_bench(tmp_cfg, _insert_hypothesis)
    [(session_id, _)] = await _bench_session(conn, outcome.bench_id)

    def fetch_index() -> str:
        # The app runs its own event loop, so it needs a thread of its own here.
        with TestClient(create_app(tmp_cfg), base_url=LOCAL_UI) as client:
            response = client.get("/")
        assert response.status_code == 200
        return response.text

    page = await asyncio.to_thread(fetch_index)

    assert session_id[-12:] in page
    assert "status-done" in page


@pytest.mark.asyncio
async def test_a_healthy_bench_reports_no_errors(tmp_cfg, conn) -> None:
    outcome = await _run_bench(tmp_cfg, _insert_hypothesis)

    for row in outcome.candidates:
        assert row["error"] is None
        assert row["n_errors"] == 0
    assert outcome.match_failures == 0
    assert outcome.invalid_verdicts == 0
    assert outcome.last_match_error is None
    assert await _scalars(conn, "SELECT status FROM bench_runs") == ["done"]
    assert await _scalars(conn, "SELECT error FROM bench_candidates") == [None, None]


# ----------------------- a lone surrogate in a model's answer ----------------------- #
#
# A model's JSON escape for half of a UTF-16 pair ("\ud835") decodes to a lone surrogate,
# which neither the id hash nor SQLite takes. The agents scrub it where they read a
# tool call; the bench reads its own.


def _bench_ses() -> Session:
    now = datetime.now(UTC)
    return Session(
        id="ses_surrogate", created_at=now, updated_at=now, status="running",
        research_goal="g", research_plan=ResearchPlan(objective="o"), config_snapshot={},
        budget_tokens=1_000_000, budget_usd=10.0, wall_deadline=now + timedelta(hours=1),
    )


def _tool_answer(name: str, payload: dict):
    """What an API backend returns for a forced tool call."""
    block = SimpleNamespace(type="tool_use", name=name, input=payload)
    return SimpleNamespace(
        raw=SimpleNamespace(content=[block], stop_reason="tool_use"), cost_usd=0.0
    )


class _Answers:
    """An LLM that answers each call with the next prepared response."""

    def __init__(self, *responses) -> None:
        self._responses = list(responses)

    async def call(self, spec, ctx):
        return self._responses.pop(0)


@pytest.mark.asyncio
async def test_a_direct_record_with_a_lone_surrogate_does_not_end_the_candidate(
    tmp_cfg, conn
) -> None:
    """The id hash raised on it, outside the loop's own handling, so the candidate's other
    hypotheses were never asked for and it was judged on fewer than the others."""
    from co_scientist.bench.runner import _generate_direct_for_candidate
    from co_scientist.llm.budgets import TokenBudget
    from co_scientist.storage.repos import sessions as sess_repo

    ses = _bench_ses()
    await sess_repo.insert(conn, ses)
    st = _CandidateState(
        candidate_id="cand_direct",
        spec=BenchCandidate(label="raw", provider="claude_cli", model="opus", mode="direct"),
    )
    llm = _Answers(
        _tool_answer("record_hypothesis", {"title": "half", "statement": "a \ud835 b"}),
        _tool_answer("record_hypothesis", {"title": "whole", "statement": "a second one"}),
    )
    budget = TokenBudget(cfg=tmp_cfg, budget_tokens=tmp_cfg.run.budget_tokens, budget_usd=5.0)

    await _generate_direct_for_candidate(tmp_cfg, tmp_cfg, conn, ses, st, 2, llm, budget)

    assert len(st.hypotheses) == 2
    assert st.n_errors == 0
    for h in st.hypotheses:
        h.full_text.encode("utf-8")
        h.summary.encode("utf-8")


@pytest.mark.asyncio
@pytest.mark.parametrize("answer", ["the tool call", "free text"])
async def test_a_judge_rationale_with_a_lone_surrogate_is_text_the_database_takes(
    tmp_cfg, answer: str
) -> None:
    """`_insert_match` stores the rationale after the judgement is paid for, outside the
    handling a failed judgement gets, so one lone surrogate ended the whole bench."""
    from co_scientist.bench.runner import _judge_match

    if answer == "the tool call":
        reply = _tool_answer("record_verdict", {"winner": "1", "rationale": "half \ud835 pair"})
    else:
        text = SimpleNamespace(type="text", text="half \ud835 pair\nbetter idea: 1")
        reply = SimpleNamespace(
            raw=SimpleNamespace(content=[text], stop_reason="end_turn"), cost_usd=0.0
        )

    winner, rationale, _cost, _ms = await _judge_match(
        _Answers(reply), tmp_cfg, _bench_ses(), _make_hyp("hyp_a"), _make_hyp("hyp_b")
    )

    assert winner in ("a", "b")
    rationale.encode("utf-8")
