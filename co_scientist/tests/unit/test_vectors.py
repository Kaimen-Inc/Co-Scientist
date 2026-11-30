"""Tests for the FAISS store. Embedder is network-bound; we feed fake vectors."""

from __future__ import annotations

import json

import numpy as np
import pytest

from co_scientist.vectors.store import FaissStore


def _vec(seed: int, dim: int = 8) -> np.ndarray:
    rng = np.random.default_rng(seed)
    v = rng.normal(size=dim).astype("float32")
    return v / np.linalg.norm(v)


@pytest.mark.asyncio
async def test_faiss_store_add_search_persist(tmp_cfg) -> None:
    store = FaissStore(tmp_cfg, "ses_v", dim=8)
    await store.load_or_create()
    assert store.n == 0

    o1 = await store.add("hyp_1", _vec(1))
    o2 = await store.add("hyp_2", _vec(2))
    assert (o1, o2) == (0, 1)
    assert store.n == 2

    # k-NN should find itself first
    results = await store.search(_vec(1), k=2)
    assert results[0][0] == "hyp_1"
    assert results[0][1] == pytest.approx(1.0, abs=1e-3)

    # cosine matrix is 2x2 with 1s on diagonal
    m = await store.cosine_matrix()
    assert m.shape == (2, 2)
    assert m[0, 0] == pytest.approx(1.0, abs=1e-3)

    # `add` persists: a new store on the same session sees both vectors.
    store2 = FaissStore(tmp_cfg, "ses_v", dim=8)
    await store2.load_or_create()
    assert store2.n == 2
    assert store2.hypothesis_at(0) == "hyp_1"
    assert store2.hypothesis_at(1) == "hyp_2"


@pytest.mark.asyncio
async def test_faiss_offset_lookup(tmp_cfg) -> None:
    store = FaissStore(tmp_cfg, "ses_v2", dim=4)
    await store.load_or_create()
    await store.add("a", _vec(1, 4))
    await store.add("b", _vec(2, 4))
    assert store.offset_of("a") == 0
    assert store.offset_of("b") == 1
    assert store.offset_of("missing") is None


@pytest.mark.asyncio
async def test_index_of_a_different_dim_is_rebuilt_not_reused(tmp_cfg) -> None:
    """Changing the embedding model invalidates the vectors already stored.

    Without the width check FAISS accepts the stale index and then fails deep
    inside `add` with an assertion that names nothing useful.
    """
    store = FaissStore(tmp_cfg, "ses_dim", dim=8)
    await store.load_or_create()
    await store.add("hyp_1", _vec(1, 8))

    # Same session, wider embeddings — as after switching embedding model.
    reopened = FaissStore(tmp_cfg, "ses_dim", dim=16)
    await reopened.load_or_create()

    assert reopened.n == 0, "stale 8-d vectors must not survive into a 16-d index"
    assert reopened.index.d == 16
    assert reopened.offset_of("hyp_1") is None
    # And the fresh index is usable at the new width.
    await reopened.add("hyp_1", _vec(1, 16))
    assert reopened.n == 1


async def _store_after_a_crash(cfg, crash: str) -> FaissStore:
    """h1 and h2 are indexed, then a crash between the two file replaces of `h3`'s
    add leaves the index and the ids out of step."""
    store = FaissStore(cfg, "ses_crash", dim=8)
    await store.add("h1", _vec(1))
    await store.add("h2", _vec(2))
    two_ids = store._meta_path.read_text()
    if crash == "index_ahead":
        await store.add("h3", _vec(3))
        store._meta_path.write_text(two_ids)     # the index was replaced, the ids were not
    else:
        store._meta_path.write_text(json.dumps({"dim": 8, "ordered_ids": ["h1", "h2", "h3"]}))
    reopened = FaissStore(cfg, "ses_crash", dim=8)
    await reopened.load_or_create()
    return reopened


@pytest.mark.asyncio
@pytest.mark.parametrize("crash", ["index_ahead", "ids_ahead"])
async def test_an_index_and_ids_a_crash_left_out_of_step_are_repaired_on_load(
    tmp_cfg, crash: str
) -> None:
    store = await _store_after_a_crash(tmp_cfg, crash)

    assert store.n == 2, "a vector with no id, or an id with no vector, is dropped"
    assert [store.hypothesis_at(i) for i in range(2)] == ["h1", "h2"]
    assert store.offset_of("h3") is None, "so the proximity agent embeds it again"


@pytest.mark.asyncio
@pytest.mark.parametrize("crash", ["index_ahead", "ids_ahead"])
async def test_ids_added_after_a_crash_point_at_their_own_vectors(tmp_cfg, crash: str) -> None:
    """`add` appended its id to a list one entry out of step with the index, so
    every id from then on named its neighbour's vector, and a hypothesis could not
    be found by its own embedding."""
    store = await _store_after_a_crash(tmp_cfg, crash)

    assert await store.add("h4", _vec(4)) == 2
    assert await store.add("h3", _vec(3)) == 3

    reopened = FaissStore(tmp_cfg, "ses_crash", dim=8)
    await reopened.load_or_create()
    assert reopened.n == 4
    for name, seed in [("h1", 1), ("h2", 2), ("h4", 4), ("h3", 3)]:
        assert (await reopened.search(_vec(seed), k=1))[0][0] == name


@pytest.mark.asyncio
async def test_searching_the_store_before_loading_it_fails_with_a_clear_error(tmp_cfg) -> None:
    store = FaissStore(tmp_cfg, "ses_unloaded", dim=4)

    assert store.n == 0
    with pytest.raises(RuntimeError, match="load_or_create"):
        await store.search(_vec(1, 4))
    with pytest.raises(RuntimeError, match="load_or_create"):
        await store.cosine_matrix()


@pytest.mark.asyncio
async def test_adding_to_a_store_that_was_never_loaded_loads_it(tmp_cfg) -> None:
    """`add` re-reads the files itself, so it needs no `load_or_create` first."""
    store = FaissStore(tmp_cfg, "ses_unloaded_add", dim=4)

    assert await store.add("a", _vec(1, 4)) == 0

    assert store.n == 1
    assert (await store.search(_vec(1, 4), k=1))[0][0] == "a"


# ----------------------------- embedder fallback ----------------------------- #


@pytest.mark.asyncio
async def test_make_embedder_falls_back_to_hash_when_no_keys() -> None:
    """Without OPENAI_API_KEY, make_embedder should return HashEmbedder so
    dedup / proximity degrade rather than crash."""
    import os

    from co_scientist.config import Config
    from co_scientist.vectors.embedder import HashEmbedder, make_embedder

    cfg = Config()
    cfg.embeddings.provider = "openai"
    cfg.secrets.OPENAI_API_KEY = ""
    saved = os.environ.pop("OPENAI_API_KEY", None)
    try:
        emb = make_embedder(cfg)
    finally:
        if saved is not None:
            os.environ["OPENAI_API_KEY"] = saved
    assert isinstance(emb, HashEmbedder)


@pytest.mark.asyncio
async def test_hash_embedder_produces_normalized_unit_vectors() -> None:
    from co_scientist.config import Config
    from co_scientist.vectors.embedder import HashEmbedder

    cfg = Config()
    cfg.embeddings.dim = 128
    emb = HashEmbedder(cfg)
    vecs = await emb.embed(["microbiome inflammation hypothesis",
                            "tournament ranking hypothesis"])
    assert vecs.shape == (2, 128)
    # L2-normalized → ||v|| ≈ 1
    norms = np.linalg.norm(vecs, axis=1)
    assert all(abs(n - 1.0) < 1e-5 for n in norms)


@pytest.mark.asyncio
async def test_hash_embedder_similar_texts_have_higher_cosine() -> None:
    """The hash embedder is a bag-of-features stub, but near-duplicates of
    a text should still produce a higher cosine than unrelated text."""
    from co_scientist.config import Config
    from co_scientist.vectors.embedder import HashEmbedder

    cfg = Config()
    cfg.embeddings.dim = 1024
    emb = HashEmbedder(cfg)
    vecs = await emb.embed([
        "the gut microbiome drives chronic systemic inflammation",
        "the gut microbiome drives chronic systemic inflammation in humans",
        "quantum computing for solving prime factorization problems",
    ])
    sim_near = float(vecs[0] @ vecs[1])
    sim_far  = float(vecs[0] @ vecs[2])
    assert sim_near > sim_far


@pytest.mark.asyncio
async def test_openai_fallback_uses_large_at_the_configured_dim() -> None:
    """Falling back from another provider must not also downgrade the model.

    `embeddings.model` names a Voyage model here, so it cannot be forwarded to
    OpenAI. The fallback picks `-large` shortened to the configured dim, rather
    than `-small` at that dim — same vector width, better vectors, and existing
    FAISS indices stay valid because the dim is unchanged.
    """
    from co_scientist.config import Config
    from co_scientist.vectors.embedder import OpenAIEmbedder, make_embedder

    cfg = Config()                       # provider="voyage", dim=1024
    cfg.secrets.OPENAI_API_KEY = "sk-fake"
    emb = make_embedder(cfg)
    assert isinstance(emb, OpenAIEmbedder)
    assert emb.model == "text-embedding-3-large"
    assert emb.dim == cfg.embeddings.dim == 1024


@pytest.mark.asyncio
async def test_openai_as_the_configured_provider_honors_model_and_dim() -> None:
    """Choosing OpenAI outright forwards `embeddings.model` verbatim."""
    from co_scientist.config import Config
    from co_scientist.vectors.embedder import OpenAIEmbedder, make_embedder

    cfg = Config()
    cfg.embeddings.provider = "openai"
    cfg.embeddings.model = "text-embedding-3-large"
    cfg.embeddings.dim = 3072
    cfg.secrets.OPENAI_API_KEY = "sk-fake"
    emb = make_embedder(cfg)
    assert isinstance(emb, OpenAIEmbedder)
    assert emb.model == "text-embedding-3-large"
    assert emb.dim == 3072


def test_fallback_warning_emits_once_per_process() -> None:
    """Regression: ranking calls make_embedder() inside the pair-selection
    loop (potentially hundreds of times per session). The fallback warning
    must emit exactly once per process, not once per call.

    We probe the internal `_FALLBACK_WARNED` set rather than caplog because
    the project uses structlog, which doesn't always route through pytest's
    logging capture. The set is the source of truth for the once-per-process
    contract.
    """
    import os

    from co_scientist.config import Config
    from co_scientist.vectors import embedder as emb_mod

    emb_mod._reset_fallback_warned_for_tests()
    cfg = Config()
    cfg.embeddings.provider = "openai"
    cfg.secrets.OPENAI_API_KEY = ""
    saved = os.environ.pop("OPENAI_API_KEY", None)
    try:
        for _ in range(50):
            emb_mod.make_embedder(cfg)
    finally:
        if saved is not None:
            os.environ["OPENAI_API_KEY"] = saved

    # Exactly one warning marker recorded; subsequent calls hit the cache.
    assert {"openai_key_missing_using_hash_fallback"} == emb_mod._FALLBACK_WARNED


# ----------------------------- describe_embedder ----------------------------- #


def _embeddings_cfg(monkeypatch, provider: str, *, voyage: bool, openai: bool):
    """A Config whose embedding keys are exactly the ones asked for.

    Both the process environment and any local .env would otherwise decide the
    outcome, and these tests are about the decision table, not the machine.
    """
    from co_scientist.config import Config

    monkeypatch.delenv("VOYAGE_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    cfg = Config()
    # Assigning skips validation, so the tests can name a provider that does not exist.
    cfg.embeddings.provider = provider  # type: ignore[assignment]
    cfg.secrets.VOYAGE_API_KEY = "voyage-fake" if voyage else ""
    cfg.secrets.OPENAI_API_KEY = "openai-fake" if openai else ""
    return cfg


# (provider, voyage key set, openai key set) -> the class make_embedder builds.
# Pinning the table here means a change to make_embedder's fallback chain fails
# this test and forces a look at what `doctor` says about it.
_EMBEDDER_DECISIONS = [
    ("voyage", False, False, "HashEmbedder"),
    ("voyage", False, True, "OpenAIEmbedder"),
    ("voyage", True, False, "VoyageEmbedder"),
    ("voyage", True, True, "VoyageEmbedder"),
    ("openai", False, False, "HashEmbedder"),
    ("openai", False, True, "OpenAIEmbedder"),
    ("openai", True, False, "HashEmbedder"),      # openai never falls back to Voyage
    ("openai", True, True, "OpenAIEmbedder"),
    ("hash", False, False, "HashEmbedder"),
    ("hash", False, True, "HashEmbedder"),
    ("hash", True, False, "HashEmbedder"),
    ("hash", True, True, "HashEmbedder"),
]


@pytest.mark.parametrize(("provider", "voyage", "openai", "expected"), _EMBEDDER_DECISIONS)
def test_describe_embedder_agrees_with_make_embedder(
    monkeypatch, provider: str, voyage: bool, openai: bool, expected: str
) -> None:
    from co_scientist.vectors.embedder import describe_embedder, make_embedder

    cfg = _embeddings_cfg(monkeypatch, provider, voyage=voyage, openai=openai)
    built = make_embedder(cfg)
    described = describe_embedder(cfg)

    assert type(built).__name__ == expected
    if expected == "HashEmbedder":
        assert described.startswith("hash"), described
        # The row used to name the configured Voyage model here, though no
        # Voyage call is ever made.
        assert "voyage-3-large" not in described
    else:
        assert built.model in described
        assert expected.removesuffix("Embedder") in described


def test_describe_embedder_says_hash_when_hash_is_configured_even_with_a_voyage_key(
    monkeypatch,
) -> None:
    from co_scientist.vectors.embedder import describe_embedder

    cfg = _embeddings_cfg(monkeypatch, "hash", voyage=True, openai=False)
    described = describe_embedder(cfg)
    assert described.startswith("hash")
    assert "voyage" not in described.lower()


def test_describe_embedder_names_the_openai_fallback_model_not_the_voyage_one(
    monkeypatch,
) -> None:
    from co_scientist.vectors.embedder import FALLBACK_OPENAI_MODEL, describe_embedder

    cfg = _embeddings_cfg(monkeypatch, "voyage", voyage=False, openai=True)
    described = describe_embedder(cfg)
    assert FALLBACK_OPENAI_MODEL in described
    assert cfg.embeddings.model not in described        # "voyage-3-large"
    assert "fallback" in described


def test_describe_embedder_hint_for_openai_without_its_key_names_the_right_key(
    monkeypatch,
) -> None:
    """provider=openai does not fall back to Voyage, so a Voyage key is no help."""
    from co_scientist.vectors.embedder import describe_embedder

    cfg = _embeddings_cfg(monkeypatch, "openai", voyage=True, openai=False)
    described = describe_embedder(cfg)
    assert described.startswith("hash")
    assert "OPENAI_API_KEY" in described


def test_describe_embedder_describes_an_unknown_provider_instead_of_raising(
    monkeypatch,
) -> None:
    from co_scientist.vectors.embedder import describe_embedder

    cfg = _embeddings_cfg(monkeypatch, "typo", voyage=True, openai=True)
    described = describe_embedder(cfg)
    assert "unknown embeddings provider" in described
    assert "typo" in described


def test_describe_embedder_is_a_pure_status_read(monkeypatch) -> None:
    """A status command must not log the fallback warning or touch its once-flags."""
    from co_scientist.vectors import embedder as emb_mod

    emb_mod._reset_fallback_warned_for_tests()
    cfg = _embeddings_cfg(monkeypatch, "voyage", voyage=False, openai=False)
    emb_mod.describe_embedder(cfg)
    assert not emb_mod._FALLBACK_WARNED
