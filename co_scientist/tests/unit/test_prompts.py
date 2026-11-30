"""Prompt rendering smoke."""

from __future__ import annotations

import pytest

from co_scientist.llm import prompts


def test_all_templates_exist_on_disk() -> None:
    for key in prompts.TEMPLATES:
        p = prompts.template_path(key)
        assert p.exists(), f"missing template file for {key}: {p}"


def test_render_parse_goal() -> None:
    out = prompts.render(
        "parse_goal",
        goal="Investigate how X causes Y in mammalian cells",
        preferences_text="testable, specific",
    )
    assert "Investigate how X causes Y" in out
    assert "testable, specific" in out


def test_render_generation_literature() -> None:
    out = prompts.render(
        "generation.literature",
        goal="goal",
        preferences="prefs",
        articles_with_reasoning="(articles)",
    )
    assert "Goal: goal" in out
    assert "(articles)" in out
    assert "record_hypothesis" in out


def test_render_ranking_pairwise() -> None:
    out = prompts.render(
        "ranking.pairwise",
        goal="g",
        idea_attributes="novel, testable",
        hypothesis_1="H1 prose",
        hypothesis_1_id="H1",
        hypothesis_2="H2 prose",
        hypothesis_2_id="H2",
        review_1="R1",
        review_2="R2",
    )
    assert "better idea: <1 or 2>" in out
    assert "H1 prose" in out


def test_render_unknown_template_raises() -> None:
    with pytest.raises(KeyError):
        prompts.render("nonexistent.template")


def test_render_missing_variable_renders_blank_instead_of_raising() -> None:
    """The environment uses ChainableUndefined, so a forgotten variable is "".

    `render`'s docstring used to say it raises. Pinning the real behaviour keeps
    the docstring honest, and documents the trap it implies: a misspelled
    variable name yields a prompt with a silently blank section.
    """
    # A real template rendered without most of its variables: no error, and the
    # static text around the blank sections is intact.
    out = prompts.render("metareview.final", goal="G")
    assert "Top-ranked hypotheses" in out
    assert "Undefined" not in out

    # The three ways a template can touch a missing variable, on a throwaway
    # template so this does not depend on any prompt's wording.
    probe = prompts._env().from_string(
        "[{{ a }}][{{ a.b.c }}][{% if a %}yes{% else %}no{% endif %}][{{ a | default('d') }}]"
    )
    assert probe.render() == "[][][no][d]"
