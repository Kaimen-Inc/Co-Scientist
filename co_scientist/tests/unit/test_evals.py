"""Eval tests: structural checks, and the judge's reading of a backend's answer."""

from __future__ import annotations

import pytest

from co_scientist.config import Config
from co_scientist.evals.rubrics import GENERATION_RUBRIC, judge, weighted_total
from co_scientist.evals.runner import _check_structure, run_agent
from co_scientist.tests.fakes.stub_provider import STYLES, StubProvider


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
    assert result == {"scores": [], "weighted": 0.0, "notes": "no rubric score recorded"}
