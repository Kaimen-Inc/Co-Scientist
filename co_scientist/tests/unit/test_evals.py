"""Eval tests: structural checks, and the judge's reading of a backend's answer."""

from __future__ import annotations

import pytest

from co_scientist.config import Config
from co_scientist.evals.rubrics import (
    GENERATION_RUBRIC,
    RANKING_RUBRIC,
    judge,
    weighted_total,
)
from co_scientist.evals.runner import _check_structure, run_agent, scored_fixtures
from co_scientist.tests.fakes.stub_provider import STYLES, FailsOnFirstCall, StubProvider


def test_ranking_structural_check_requires_better_idea() -> None:
    bad = _check_structure("ranking", "no verdict here", {})
    assert any("better idea" in e for e in bad)
    good = _check_structure("ranking", "...\nbetter idea: 1", {})
    assert good == []


def test_generation_structural_check_finds_missing_sections() -> None:
    errs = _check_structure(
        "generation",
        "just a paragraph with no required sections",
        {},
    )
    assert any("mechanism" in e or "entit" in e for e in errs)


def test_reflection_structural_check_requires_citations() -> None:
    errs = _check_structure(
        "reflection",
        "review text without URLs",
        {"must_cite_at_least": 2},
    )
    assert any("URL" in e for e in errs)


def test_weighted_total_simple() -> None:
    scores = [
        {"name": "novelty", "score": 5, "rationale": ""},
        {"name": "specificity", "score": 3, "rationale": ""},
        {"name": "citation_grounding", "score": 4, "rationale": ""},
        {"name": "testability", "score": 4, "rationale": ""},
    ]
    w = weighted_total(GENERATION_RUBRIC, scores)
    # (5+3+4+4) / (5*4) = 0.8
    assert w == pytest.approx(0.8)


@pytest.mark.parametrize(
    "scores",
    [
        "not a list",
        [],
        [None],
        [{"score": 4}],                                    # no name
        [{"name": "novelty"}],                             # no score
        [{"name": "novelty", "score": "high"}],
        [{"name": "novelty", "score": 6}],                 # outside 1-5
        [{"name": "novelty", "score": 4.5}],               # not a whole number
        [{"name": "novelty", "score": True}],
        [{"name": "novelty", "score": 10**400}],           # too big for a float
        [{"name": "unrelated", "score": 4}],               # none of the rubric's criteria
    ],
)
def test_weighted_total_rejects_scores_it_cannot_read(scores) -> None:
    """These used to raise KeyError or TypeError, or return 0.0 for a judgement with no score in it."""
    with pytest.raises(ValueError):
        weighted_total(GENERATION_RUBRIC, scores)


def test_weighted_total_ignores_other_criteria_and_reads_whole_numbers_in_any_form() -> None:
    scores = [
        {"name": "novelty", "score": "4"},
        {"name": "testability", "score": 2.0},
        {"name": "not_in_the_rubric", "score": 1},
    ]
    # (4 + 2) / (5 * 2)
    assert weighted_total(GENERATION_RUBRIC, scores) == pytest.approx(0.6)


@pytest.mark.asyncio
async def test_offline_run_uses_no_judge_call() -> None:
    cfg = Config()
    # ranking.jsonl is bundled; offline=True must not call the API.
    result = await run_agent(cfg, "ranking", offline=True)
    assert result["n_fixtures"] >= 1
    # offline → no `mean_weighted`
    assert result["mean_weighted"] is None


_SCORES = [
    {"name": "novelty", "score": 5, "rationale": "r"},
    {"name": "specificity", "score": 3, "rationale": "r"},
    {"name": "citation_grounding", "score": 4, "rationale": "r"},
    {"name": "testability", "score": 4, "rationale": "r"},
]


@pytest.mark.asyncio
async def test_judge_scores_every_backend_shape_identically(monkeypatch) -> None:
    """The judge must read the forced tool call from an API response (no CLI
    capture, the call is a `tool_use` block) as well as from a CLI response."""
    payload = {"scores": _SCORES, "overall_notes": "solid"}
    results = {}
    for style in STYLES:
        monkeypatch.setattr(
            "co_scientist.llm.provider.get_provider",
            lambda cfg, *, db, budget, retry_policy=None, _s=style: StubProvider(
                _s, "record_rubric_score", payload
            ),
        )
        results[style] = await judge(
            Config(), rubric=GENERATION_RUBRIC, candidate="a hypothesis", label="t"
        )

    expected = {"scores": _SCORES, "weighted": pytest.approx(0.8), "notes": "solid"}
    assert results == {style: expected for style in STYLES}


@pytest.mark.asyncio
async def test_judge_reports_a_response_that_never_called_the_tool(monkeypatch) -> None:
    monkeypatch.setattr(
        "co_scientist.llm.provider.get_provider",
        lambda cfg, *, db, budget, retry_policy=None: StubProvider(
            "api", "some_other_tool", {"x": 1}
        ),
    )
    result = await judge(Config(), rubric=GENERATION_RUBRIC, candidate="c", label="t")
    assert result == {"scores": [], "weighted": None, "notes": "no rubric score recorded"}


_RANKING_SCORES = {
    "scores": [{"name": c.name, "score": 4, "rationale": "r"} for c in RANKING_RUBRIC],
    "overall_notes": "fine",
}


@pytest.mark.asyncio
@pytest.mark.parametrize("style", STYLES)
async def test_judge_scores_nothing_when_the_response_has_malformed_scores(
    monkeypatch, style
) -> None:
    """A model that ignores the tool schema used to crash the whole eval with a KeyError."""
    payload = {"scores": [{"score": 4, "rationale": "no name"}], "overall_notes": "x"}
    monkeypatch.setattr(
        "co_scientist.llm.provider.get_provider",
        lambda cfg, *, db, budget, retry_policy=None: StubProvider(
            style, "record_rubric_score", payload
        ),
    )

    result = await judge(Config(), rubric=GENERATION_RUBRIC, candidate="c", label="t")

    assert result["weighted"] is None
    assert result["scores"] == []
    assert result["notes"].startswith("judge returned malformed scores")


@pytest.mark.asyncio
@pytest.mark.parametrize("style", STYLES)
async def test_judge_scores_nothing_when_a_score_is_too_big_for_a_float(
    monkeypatch, style
) -> None:
    """A JSON integer of 309 digits or more is a valid score as far as the parser goes.
    Reading it as a float raised OverflowError, which is not a ValueError, so one bad
    answer from the judge ended the whole `co-scientist eval`."""
    payload = {"scores": [{"name": "novelty", "score": 10**400}], "overall_notes": "x"}
    monkeypatch.setattr(
        "co_scientist.llm.provider.get_provider",
        lambda cfg, *, db, budget, retry_policy=None: StubProvider(
            style, "record_rubric_score", payload
        ),
    )

    result = await judge(Config(), rubric=GENERATION_RUBRIC, candidate="c", label="t")

    assert result["weighted"] is None
    assert result["notes"].startswith("judge returned malformed scores")


@pytest.mark.asyncio
async def test_a_failed_judge_call_is_not_scored_as_zero(monkeypatch) -> None:
    monkeypatch.setattr(
        "co_scientist.llm.provider.get_provider",
        lambda cfg, *, db, budget, retry_policy=None: FailsOnFirstCall(
            "api", "record_rubric_score", {}
        ),
    )

    result = await judge(Config(), rubric=GENERATION_RUBRIC, candidate="c", label="t")

    assert result["weighted"] is None
    assert result["notes"] == "judge call failed: 503 overloaded"


@pytest.mark.asyncio
async def test_an_unavailable_judge_backend_is_not_scored_as_zero(monkeypatch) -> None:
    def no_backend(cfg, *, db, budget, retry_policy=None):
        raise RuntimeError("no key")

    monkeypatch.setattr("co_scientist.llm.provider.get_provider", no_backend)

    result = await judge(Config(), rubric=GENERATION_RUBRIC, candidate="c", label="t")

    assert result["weighted"] is None
    assert result["notes"] == "judge unavailable: no key"


@pytest.mark.asyncio
async def test_failed_judgements_are_left_out_of_the_mean_and_counted(monkeypatch) -> None:
    """A 503 on one fixture used to be scored 0.0 and averaged in: 0.4 instead of 0.8."""
    backend = FailsOnFirstCall("api", "record_rubric_score", _RANKING_SCORES)
    monkeypatch.setattr(
        "co_scientist.llm.provider.get_provider",
        lambda cfg, *, db, budget, retry_policy=None: backend,
    )

    result = await run_agent(Config(), "ranking")

    assert result["n_fixtures"] == 2
    assert result["n_scored"] == 1
    assert result["mean_weighted"] == pytest.approx(0.8)
    failed, scored = result["results"]
    assert failed["weighted"] is None
    assert "503 overloaded" in failed["notes"]
    assert scored["weighted"] == pytest.approx(0.8)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "payload",
    [
        {"scores": "five out of five"},
        {"scores": [{"name": "verdict_clarity", "score": 10**400}]},
    ],
    ids=["scores that are not a list", "a score too big for a float"],
)
async def test_run_agent_survives_a_malformed_judgement_and_scores_nothing(
    monkeypatch, payload
) -> None:
    monkeypatch.setattr(
        "co_scientist.llm.provider.get_provider",
        lambda cfg, *, db, budget, retry_policy=None: StubProvider(
            "api", "record_rubric_score", payload
        ),
    )

    result = await run_agent(Config(), "ranking")

    assert result["n_fixtures"] == 2                 # both were read, neither aborted the run
    assert result["n_scored"] == 0
    assert result["mean_weighted"] is None
    assert all("malformed" in r["notes"] for r in result["results"])


@pytest.mark.asyncio
async def test_offline_run_scores_nothing_and_says_so() -> None:
    result = await run_agent(Config(), "ranking", offline=True)

    assert result["n_scored"] == 0
    assert scored_fixtures(result) == 0


def test_scored_fixtures_sums_over_a_whole_run() -> None:
    run = {"agents": {
        "generation": {"n_fixtures": 3, "n_scored": 2},
        "ranking": {"n_fixtures": 2, "n_scored": 0},
        "reflection": {"n_fixtures": 0, "note": "no fixtures"},
    }}
    assert scored_fixtures(run) == 2
    assert scored_fixtures({"agent": "ranking", "n_fixtures": 2, "n_scored": 1}) == 1
    assert scored_fixtures({"agent": "x", "error": "no rubric"}) == 0
