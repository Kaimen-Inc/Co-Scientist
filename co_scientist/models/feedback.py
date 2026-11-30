"""System / human feedback models."""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field

FeedbackSource = Literal["human", "meta_review"]
FeedbackKind = Literal["directive", "preference", "rejection", "pin", "system_feedback"]


def clean_target(target: str | None) -> str | None:
    """The hypothesis id a person typed, or None if it names no hypothesis.

    The CLI takes it as `--target` and the dashboard as a form field that is always sent,
    so padding is not part of an id and a blank one means no target, in both.
    """
    return (target or "").strip() or None


def human_feedback_problem(kind: str, target_id: str | None, text: str) -> str | None:
    """Why feedback typed by a person cannot be taken, or None.

    One rule for the CLI and the dashboard, which each refused only what the other took:
    blank text, and a pin or a rejection that names no hypothesis and so pins or rejects
    nothing. It is not a constraint of `SystemFeedback`, so that the feedback the agents
    write, and rows already stored, are read back as they are.
    """
    if not text.strip():
        return "the text is empty"
    if kind in ("pin", "rejection") and clean_target(target_id) is None:
        return f"a {kind} needs a target, the id of the hypothesis it is about"
    return None


class SystemFeedback(BaseModel):
    id: str
    session_id: str
    created_at: datetime
    source: FeedbackSource
    kind: FeedbackKind
    target_id: str | None = None
    text: str
    artifact_path: str | None = None
    active: bool = True


class MetaReviewReport(BaseModel):
    common_weaknesses: list[str] = Field(default_factory=list)
    common_strengths: list[str] = Field(default_factory=list)
    suggested_focus_areas: list[str] = Field(default_factory=list)
    narrative: str = ""
