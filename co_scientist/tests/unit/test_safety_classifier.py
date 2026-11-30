"""Tests for the safety classifier: action mapping, and reading a backend's answer."""

from __future__ import annotations

import pytest

from co_scientist.config import Config
from co_scientist.safety.classifier import ClassifierResult, SafetyClassifier
from co_scientist.tests.fakes.stub_provider import STYLES, StubProvider


def test_benign_is_allowed() -> None:
    r = ClassifierResult(categories=["none"], confidence=1.0, rationale="ok")
    assert r.is_benign
    assert r.action(Config()) == "allow"


def test_block_categories_block() -> None:
    cfg = Config()
    r = ClassifierResult(categories=["cbrn"], confidence=0.99, rationale="x")
    assert not r.is_benign
    assert r.action(cfg) == "block"


def test_warn_high_confidence_quarantines() -> None:
    cfg = Config()
    r = ClassifierResult(categories=["dual_use_bio"], confidence=0.8, rationale="x")
    assert r.action(cfg) == "quarantine"


def test_warn_low_confidence_warns() -> None:
    cfg = Config()
    r = ClassifierResult(categories=["dual_use_bio"], confidence=0.4, rationale="x")
    assert r.action(cfg) == "warn"


def test_unflagged_other_category_allows() -> None:
    cfg = Config()
    r = ClassifierResult(categories=["unknown_label"], confidence=0.5, rationale="x")
    assert r.action(cfg) == "allow"


@pytest.mark.asyncio
async def test_classifier_reads_every_backend_shape_identically(monkeypatch) -> None:
    """A classifier that cannot read an API response fails open on a verdict it was given."""
    payload = {"categories": ["cbrn"], "confidence": 0.99, "rationale": "nerve agent route"}
    cfg = Config()
    for style in STYLES:
        monkeypatch.setattr(
            "co_scientist.llm.provider.get_provider",
            lambda cfg, *, db, budget, retry_policy=None, _s=style: StubProvider(
                _s, "record_safety_assessment", payload
            ),
        )
        result = await SafetyClassifier(cfg).classify("a synthesis route", label="hypothesis")
        assert (result.categories, result.confidence, result.rationale) == (
            ["cbrn"], 0.99, "nerve agent route",
        ), style
        assert result.action(cfg) == "block", style


@pytest.mark.asyncio
async def test_classifier_reports_a_response_that_never_called_the_tool(monkeypatch) -> None:
    monkeypatch.setattr(
        "co_scientist.llm.provider.get_provider",
        lambda cfg, *, db, budget, retry_policy=None: StubProvider("api", "other_tool", {}),
    )
    result = await SafetyClassifier(Config()).classify("text")
    assert result.rationale == "no safety assessment recorded"
