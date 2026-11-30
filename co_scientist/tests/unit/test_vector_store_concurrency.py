"""Agents write to one session's FAISS index at the same time.

Every agent builds its own FaissStore for the session, so nothing but the index
files ties them together. Each used to load the index, append to its copy and
save it: one writer's vector overwrote another's, and two saves racing for the
same `.tmp` file made one of them fail outright.
"""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime
from unittest.mock import MagicMock

import numpy as np

from co_scientist import ids
from co_scientist.agents.base import AgentDeps
from co_scientist.agents.evolution import EvolutionAgent
from co_scientist.agents.generation import GenerationAgent
from co_scientist.agents.proximity import ProximityAgent
from co_scientist.models import Hypothesis, ResearchPlan, Session, Task
from co_scientist.storage.repos import embeddings as emb_repo
from co_scientist.storage.repos import hypotheses as hyp_repo
from co_scientist.storage.repos import sessions as sess_repo
from co_scientist.vectors.embedder import make_embedder
from co_scientist.vectors.store import FaissStore

SID = "ses_vec"
DIM = 8


def _now() -> datetime:
    return datetime.now(UTC)


def _vec(seed: int, dim: int = DIM) -> np.ndarray:
    v = np.random.default_rng(seed).normal(size=dim).astype("float32")
    return v / np.linalg.norm(v)


async def _session(conn) -> None:
    await sess_repo.insert(conn, Session(
        id=SID, created_at=_now(), updated_at=_now(), status="running",
        research_goal="goal", research_plan=ResearchPlan(objective="x"),
        config_snapshot={}, budget_tokens=1000, budget_usd=1.0,
    ))


async def _hypothesis(conn, n: int) -> Hypothesis:
    hid = ids.hypothesis_id(SID, "generation/literature", f"h{n}")
    h = Hypothesis(
        id=hid, session_id=SID, created_at=_now(), created_by="generation",
        strategy="literature", title=f"title {n}", summary=f"summary {n}",
        full_text="f", artifact_path=f"a/{hid}.json", state="reviewed",
    )
    await hyp_repo.insert(conn, h)
    return h


async def test_stores_adding_at_the_same_time_lose_no_vectors(tmp_cfg) -> None:
    stores = [FaissStore(tmp_cfg, SID, dim=DIM) for _ in range(8)]

    offsets = await asyncio.gather(*(s.add(f"h{i}", _vec(i)) for i, s in enumerate(stores)))

    assert sorted(offsets) == list(range(8))
    reopened = FaissStore(tmp_cfg, SID, dim=DIM)
    await reopened.load_or_create()
    assert reopened.n == 8
    for i in range(8):
        # Each id still points at its own vector, not a neighbour's.
        assert (await reopened.search(_vec(i), k=1))[0][0] == f"h{i}"
        assert reopened.offset_of(f"h{i}") == offsets[i]


async def test_a_store_loaded_earlier_does_not_overwrite_later_additions(tmp_cfg) -> None:
    stale = FaissStore(tmp_cfg, SID, dim=DIM)
    await stale.load_or_create()
    await FaissStore(tmp_cfg, SID, dim=DIM).add("first", _vec(1))

    await stale.add("second", _vec(2))

    reopened = FaissStore(tmp_cfg, SID, dim=DIM)
    await reopened.load_or_create()
    assert (reopened.offset_of("first"), reopened.offset_of("second")) == (0, 1)
    # The instance that wrote last also sees what it did not write.
    assert stale.n == 2
    assert stale.offset_of("first") == 0


async def test_adding_an_id_twice_indexes_it_once(tmp_cfg) -> None:
    """A retried task commits its hypothesis again."""
    first = await FaissStore(tmp_cfg, SID, dim=DIM).add("h", _vec(1))
    again = FaissStore(tmp_cfg, SID, dim=DIM)

    assert await again.add("h", _vec(1)) == first
    assert again.n == 1


async def test_generation_and_evolution_committing_together_both_land(tmp_cfg, conn) -> None:
    tmp_cfg.embeddings.provider = "hash"
    await _session(conn)
    h1, h2 = await _hypothesis(conn, 1), await _hypothesis(conn, 2)
    embedder = make_embedder(tmp_cfg)
    vecs = await embedder.embed(["alpha kinase inhibitor", "beta lipid nanoparticle"])

    def payload(i: int) -> dict:
        return {"vector": np.asarray(vecs[i]), "model": embedder.model,
                "dim": embedder.dim, "text_hash": f"t{i}"}

    deps = AgentDeps(cfg=tmp_cfg, db=conn, llm=MagicMock(), tools=MagicMock())
    await asyncio.gather(
        GenerationAgent(deps)._dedup_commit(SID, h1.id, payload(0)),
        EvolutionAgent(deps)._dedup_commit(SID, h2.id, payload(1)),
    )

    store = FaissStore(tmp_cfg, SID, dim=embedder.dim)
    await store.load_or_create()
    assert store.n == 2
    assert store.offset_of(h1.id) is not None
    assert store.offset_of(h2.id) is not None


async def test_proximity_reembeds_a_hypothesis_whose_vector_is_missing(tmp_cfg, conn) -> None:
    """embeddings_meta said "embedded" while the index had lost the vector, so
    the hypothesis was never embedded again and dedup could not see it."""
    tmp_cfg.embeddings.provider = "hash"
    await _session(conn)
    h = await _hypothesis(conn, 1)
    embedder = make_embedder(tmp_cfg)
    await emb_repo.upsert(
        conn, id_=ids.embedding_id(h.id, embedder.model), session_id=SID,
        hypothesis_id=h.id, model=embedder.model, dim=embedder.dim,
        faiss_offset=0, text_hash="stale",
    )
    task = Task(
        id=ids.task_id(), session_id=SID, created_at=_now(), agent="proximity",
        action="UpdateProximityGraph", payload={}, priority=100, status="pending",
        idempotency_key="prox",
    )
    deps = AgentDeps(cfg=tmp_cfg, db=conn, llm=MagicMock(), tools=MagicMock())

    result = await ProximityAgent(deps).execute(task)

    assert result.extra["n_new"] == 1
    store = FaissStore(tmp_cfg, SID, dim=embedder.dim)
    await store.load_or_create()
    assert store.offset_of(h.id) == 0
