"""`doctor` and `init` report the embedder that will actually run.

The old row named `[embeddings] model` whenever any key looked usable, so a
configured `hash` provider, or Voyage with only an OpenAI key, was reported as
a model that never ran.
"""

from __future__ import annotations

import io

import pytest
from rich.console import Console

from co_scientist.cli import _embeddings_row
from co_scientist.config import Config
from co_scientist.vectors.embedder import describe_embedder


def _cfg(provider: str, *, voyage: str = "", openai: str = "") -> Config:
    cfg = Config()
    # Assigning skips validation, so the tests can name a provider that does not exist.
    cfg.embeddings.provider = provider  # type: ignore[assignment]
    cfg.secrets.VOYAGE_API_KEY = voyage
    cfg.secrets.OPENAI_API_KEY = openai
    return cfg


def _rendered(row: str) -> str:
    out = io.StringIO()
    Console(file=out, width=200, emoji=False, color_system=None).print(row)
    return out.getvalue().strip()


@pytest.mark.parametrize(
    ("cfg", "expected"),
    [
        (_cfg("voyage", voyage="v"), "voyage-3-large (Voyage)"),
        (_cfg("voyage", openai="o"), "OpenAI, fallback: VOYAGE_API_KEY not set"),
        (_cfg("voyage"), "hash fallback: set VOYAGE_API_KEY or OPENAI_API_KEY"),
        (_cfg("hash", voyage="v"), "hash (local, token overlap only)"),
        (_cfg("openai", voyage="v"), "hash fallback: embeddings provider is openai"),
    ],
)
def test_the_row_names_the_embedder_that_runs(cfg: Config, expected: str) -> None:
    assert expected in _rendered(_embeddings_row(cfg))


def test_the_row_is_the_description_the_embedder_module_gives() -> None:
    for cfg in (_cfg("voyage", voyage="v"), _cfg("hash"), _cfg("voyage")):
        assert _rendered(_embeddings_row(cfg)) == describe_embedder(cfg)


def test_a_fallback_is_highlighted_and_a_deliberate_choice_is_not() -> None:
    assert _embeddings_row(_cfg("voyage")).startswith("[yellow]")
    assert not _embeddings_row(_cfg("hash")).startswith("[yellow]")


def test_a_provider_name_with_brackets_cannot_break_the_table() -> None:
    row = _embeddings_row(_cfg("odd[/x]"))

    assert "unknown embeddings provider 'odd[/x]'" in _rendered(row)
