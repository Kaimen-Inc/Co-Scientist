"""Jinja2-based prompt loader.

Templates live in `resources/prompts/*.md`, inside the package. Each agent.mode maps to one template.
The loader pre-renders the variables the caller provides. A variable the caller
does not provide takes the value of a `default(...)` filter where the template
has one, and otherwise renders as an empty string rather than raising.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

from jinja2 import ChainableUndefined, Environment, FileSystemLoader, select_autoescape

from ..config import RESOURCES_DIR

PROMPTS_DIR = RESOURCES_DIR / "prompts"


# Mapping is the source of truth for "what does each agent.mode call?"
#
# Designed, not yet wired: no agent renders generation.debate,
# reflection.verification or reflection.observation today. GenerationAgent
# raises NotImplementedError for any strategy but "literature", and
# ReflectionAgent for any kind but "full". The templates are kept as the design.
TEMPLATES = {
    "parse_goal": "parse_goal.md",
    "generation.literature": "generation_literature.md",
    "generation.debate": "generation_debate.md",
    "reflection.full": "reflection_review.md",
    "reflection.verification": "reflection_verification.md",
    "reflection.observation": "reflection_observation.md",
    "ranking.pairwise": "ranking_pairwise.md",
    "ranking.debate": "ranking_debate.md",
    "evolution.feasibility": "evolution_feasibility.md",
    "evolution.combine": "evolution_combine.md",
    "evolution.simplify": "evolution_simplify.md",
    "evolution.out_of_box": "evolution_out_of_box.md",
    "metareview.system": "metareview_system.md",
    "metareview.final": "metareview_final.md",
}


@lru_cache(maxsize=1)
def _env() -> Environment:
    return Environment(
        loader=FileSystemLoader(str(PROMPTS_DIR)),
        autoescape=select_autoescape(disabled_extensions=("md",), default=False),
        undefined=ChainableUndefined,    # missing vars → falsy in {% if %}, "" elsewhere
        keep_trailing_newline=True,
        trim_blocks=False,
        lstrip_blocks=False,
    )


def render(template_key: str, **variables: Any) -> str:
    """Render a template by its agent.mode key, e.g. 'reflection.verification'.

    Variables not used by the template are silently ignored. Variables the
    template references but the caller does not supply do NOT raise: the
    environment uses `ChainableUndefined`, so they render as empty strings
    (an attribute chain such as `a.b.c` is empty too, and `{% if %}` treats it
    as false). A misspelled variable name therefore produces a prompt with a
    silently blank section. Use the `default(...)` filter in the template for
    genuinely optional fields, and check the rendered text when adding one.
    """
    if template_key not in TEMPLATES:
        raise KeyError(f"unknown prompt template: {template_key!r}")
    template = _env().get_template(TEMPLATES[template_key])
    return template.render(**variables)


def list_templates() -> list[str]:
    """For `co-scientist tools list`-style introspection."""
    return sorted(TEMPLATES.keys())


def template_path(key: str) -> Path:
    return PROMPTS_DIR / TEMPLATES[key]
