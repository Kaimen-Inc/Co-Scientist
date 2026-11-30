"""A model's record can carry half of a UTF-16 pair, and the run must keep what it paid for.

A JSON escape such as "\\ud835" decodes to a lone surrogate, which UTF-8 and SQLite cannot
hold. The MCP server refuses it for the tools it serves, so a CLI backend gets a chance to
resend. The API clients (anthropic, openai and the compatible presets) and codex's native
schema have no such door: the record arrives in `response.raw.content` as it was decoded.
The artifact write scrubs it, but the hypothesis id (a UTF-8 hash) and the SQLite row did
not, so the task failed after the call was paid for, with an artifact already on disk, and
was retried and paid for again. The record is cleaned where it is read from the response.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import pytest

from co_scientist import ids
from co_scientist.agents import generation as generation_mod
from co_scientist.agents.base import AgentDeps, BaseAgent
from co_scientist.agents.generation import GenerationAgent
from co_scientist.agents.ranking import RankingAgent
from co_scientist.agents.supervisor import Supervisor
from co_scientist.llm.types import LLMResponse, SynthMessage, TextBlock
from co_scientist.models import Hypothesis, ResearchPlan, Session, Task
from co_scientist.storage.artifacts import read_json
from co_scientist.storage.repos import hypotheses as hyp_repo
from co_scientist.storage.repos import sessions as sess_repo
from co_scientist.tests.fakes.stub_provider import StubProvider
from co_scientist.vectors.embedder import make_embedder
from co_scientist.vectors.store import FaissStore

SID = "ses_lone"
FFFD = "\ufffd"


def _decoded(text: str) -> Any:
    """What the SDK's `json.loads` makes of a model's JSON: an escape that is half a pair
    comes back as a lone surrogate, one that is a whole pair as the character."""
    return json.loads(text)


def _has_surrogate(value: Any) -> bool:
    return any(0xD800 <= ord(ch) <= 0xDFFF for ch in json.dumps(value, ensure_ascii=False))


def _hypothesis_record(**overrides: Any) -> dict[str, Any]:
    return {
        "title": "PGK1 activation",
        "statement": "Terazosin activates PGK1",
        "mechanism": "It binds the ATP site",
        "entities": ["PGK1", "terazosin"],
        "anticipated_outcomes": "More ATP",
        "novelty_argument": "Not yet tested",
        "citations": [],
        **overrides,
    }


# --------------------------------------------------------------------------- #
# The choke point every agent reads its record through


def _response(*blocks: SimpleNamespace) -> Any:
    return SimpleNamespace(raw=SimpleNamespace(content=list(blocks)))


def _tool_use(name: str, payload: Any) -> SimpleNamespace:
    return SimpleNamespace(type="tool_use", name=name, input=payload)


def test_a_record_read_from_a_response_has_no_lone_surrogate_at_any_depth() -> None:
    payload = _decoded(
        '{"title": "cut \\ud835 off",'
        ' "entities": ["a", "b\\udc00"],'
        ' "nested": {"deeper": [{"text": "\\ud800 end", "n": 3, "ok": true, "none": null}]},'
        ' "field\\ud835name": "x"}'
    )
    assert _has_surrogate(payload)

    record = BaseAgent._final_tool_use(_response(_tool_use("record_hypothesis", payload)),
                                       "record_hypothesis")

    assert record == {
        "title": f"cut {FFFD} off",
        "entities": ["a", f"b{FFFD}"],
        "nested": {"deeper": [{"text": f"{FFFD} end", "n": 3, "ok": True, "none": None}]},
        f"field{FFFD}name": "x",
    }
    assert not _has_surrogate(record)
    record["title"].encode("utf-8")        # what the id hash and the database do


def test_a_whole_pair_in_a_record_is_the_character_and_stays() -> None:
    payload = _decoded('{"title": "smile \\ud83d\\ude00 and \\ud83d"}')

    record = BaseAgent._final_tool_use(_response(_tool_use("t", payload)), "t")

    assert record == {"title": f"smile \U0001f600 and {FFFD}"}


def test_reading_a_record_leaves_the_response_as_the_model_sent_it() -> None:
    """The transcript and anything else holding the response still sees what arrived."""
    payload = _decoded('{"title": "cut \\ud835 off", "entities": ["b\\udc00"]}')

    BaseAgent._final_tool_use(_response(_tool_use("t", payload)), "t")

    assert payload == {"title": "cut \ud835 off", "entities": ["b\udc00"]}


def test_a_record_without_a_lone_surrogate_is_returned_as_it_was() -> None:
    payload = {"title": "\u03b1-synuclein \U0001f600", "n": 1, "xs": [1, 2.5, None], "d": {"k": "v"}}

    assert BaseAgent._final_tool_use(_response(_tool_use("t", payload)), "t") == payload


def test_a_response_with_no_such_tool_use_gives_none() -> None:
    assert BaseAgent._final_tool_use(_response(_tool_use("other", {"a": 1})), "t") is None
    assert BaseAgent._final_tool_use(_response(_tool_use("t", "not a dict")), "t") is None


def test_text_read_from_a_response_has_no_lone_surrogate() -> None:
    blocks = [
        SimpleNamespace(type="text", text="first \ud835 half"),
        SimpleNamespace(type="text", text="a whole \ud83d\ude00 pair"),
    ]

    assert BaseAgent._final_text(_response(*blocks)) == f"first {FFFD} half\na whole \U0001f600 pair"


# --------------------------------------------------------------------------- #
# A real agent: generation, from the model's answer to the row


async def _session(conn) -> Session:
    now = datetime.now(UTC)
    session = Session(
        id=SID, created_at=now, updated_at=now, status="running",
        research_goal="goal", research_plan=ResearchPlan(objective="x"),
        config_snapshot={}, budget_tokens=1_000_000, budget_usd=100.0,
        wall_deadline=now + timedelta(hours=1),
    )
    await sess_repo.insert(conn, session)
    return session


def _generation_task() -> Task:
    return Task(
        id=ids.task_id(), session_id=SID, created_at=datetime.now(UTC),
        agent="generation", action="CreateInitialHypotheses",
        payload={"strategy": "literature", "n": 1}, idempotency_key="gen-1",
    )


@pytest.mark.parametrize("field", ["statement", "title", "mechanism", "anticipated_outcomes"])
async def test_a_hypothesis_with_a_lone_surrogate_is_stored_with_the_character_replaced(
    tmp_cfg, conn, field: str
) -> None:
    """`statement` fails the id hash; the other fields reach the artifact write, which
    holds, and then the database, which did not: the file stayed, the row never came."""
    tmp_cfg.embeddings.provider = "hash"
    await _session(conn)
    record = _hypothesis_record(**{field: f"half a pair \ud835 here, in {field}"})
    assert _has_surrogate(record)
    agent = GenerationAgent(AgentDeps(
        cfg=tmp_cfg, db=conn, tools=MagicMock(),
        llm=StubProvider("api", "record_hypothesis", record),
    ))

    result = await agent.execute(_generation_task())

    (hid,) = result.hypothesis_ids
    row = await hyp_repo.fetch(conn, hid)
    assert row is not None
    stored = f"half a pair {FFFD} here, in {field}"
    assert stored in row.full_text
    assert not _has_surrogate([row.title, row.summary, row.full_text])
    # The artifact the row points at is the record that was stored.
    artifact = await read_json(tmp_cfg, row.artifact_path)
    assert artifact["record"][field] == stored
    # And the dedup index took it, so a later duplicate is still caught.
    embedder = make_embedder(tmp_cfg)
    index = FaissStore(tmp_cfg, SID, dim=embedder.dim)
    await index.load_or_create()
    assert index.offset_of(hid) is not None


async def test_a_lone_surrogate_in_a_citation_is_cleaned_with_the_rest(
    tmp_cfg, conn, monkeypatch
) -> None:
    tmp_cfg.embeddings.provider = "hash"
    await _session(conn)
    record = _hypothesis_record(citations=[
        {"url": "https://example.org/paper", "title": "A \ud835 title", "year": 2024},
    ])
    # The tool loop keeps only citations to URLs a tool returned, and the stub ran no tool.
    monkeypatch.setattr(generation_mod, "_filter_to_seen_urls", lambda citations, seen: citations)
    agent = GenerationAgent(AgentDeps(
        cfg=tmp_cfg, db=conn, tools=MagicMock(),
        llm=StubProvider("api", "record_hypothesis", record),
    ))

    result = await agent.execute(_generation_task())

    (hid,) = result.hypothesis_ids
    row = await hyp_repo.fetch(conn, hid)
    assert row is not None
    assert f"A {FFFD} title" in row.full_text
    artifact = await read_json(tmp_cfg, row.artifact_path)
    assert [c["title"] for c in artifact["record"]["citations"]] == [f"A {FFFD} title"]


# --------------------------------------------------------------------------- #
# A real agent that answers in text: ranking keeps the whole debate as the match rationale


class _AnswersInText:
    """An LLM whose answer is plain text, which is how the ranking agent asks."""

    def __init__(self, text: str) -> None:
        self._text = text

    async def call(self, spec: Any, ctx: Any, **kwargs: Any) -> LLMResponse:
        return LLMResponse(
            raw=SynthMessage(content=[TextBlock(text=self._text)]), transcript_id="",
            cost_usd=0.0, input_tokens=1, output_tokens=1, cache_read=0, cache_write=0,
        )


async def _in_tournament(conn, n: int) -> str:
    hid = ids.hypothesis_id(SID, "generation/literature", f"h{n}")
    await hyp_repo.insert(conn, Hypothesis(
        id=hid, session_id=SID, created_at=datetime.now(UTC), created_by="generation",
        strategy="literature", title=f"t{n}", summary=f"s{n}", full_text=f"f{n}",
        artifact_path=f"a/{hid}.json", state="reviewed",
    ))
    await hyp_repo.init_tournament(conn, hid, initial_elo=1200)
    return hid


async def test_a_debate_with_a_lone_surrogate_is_recorded_with_the_character_replaced(
    tmp_cfg, conn
) -> None:
    tmp_cfg.embeddings.provider = "hash"
    await _session(conn)
    first = await _in_tournament(conn, 1)
    await _in_tournament(conn, 2)
    agent = RankingAgent(AgentDeps(
        cfg=tmp_cfg, db=conn, tools=MagicMock(),
        llm=_AnswersInText("Idea 1 wins on the \ud835 mechanism.\nbetter idea: 1"),
    ))
    task = Task(
        id=ids.task_id(), session_id=SID, created_at=datetime.now(UTC), agent="ranking",
        action="RunTournamentBatch", payload={"focus": first}, idempotency_key="rank-1",
    )

    result = await agent.execute(task)

    assert result.kind == "tournament_match_complete"
    (match_id,) = result.match_ids
    async with conn.execute(
        "SELECT rationale FROM tournament_matches WHERE id=?", (match_id,)
    ) as cur:
        row = await cur.fetchone()
    assert row["rationale"] == f"Idea 1 wins on the {FFFD} mechanism.\nbetter idea: 1"


# --------------------------------------------------------------------------- #
# The research plan, read from the model's answer to the goal


async def test_a_research_plan_with_a_lone_surrogate_is_stored_with_the_character_replaced(
    tmp_cfg, conn
) -> None:
    session = await _session(conn)
    plan_record = _decoded(
        '{"objective": "Find drivers of \\ud835 resistance",'
        ' "preferences": ["novel \\udc00", "safe"], "constraints": [],'
        ' "idea_attributes": ["testable"], "domain_hint": "oncology", "notes": "a note \\ud800"}'
    )
    assert _has_surrogate(plan_record)
    deps = AgentDeps(
        cfg=tmp_cfg, db=conn, tools=MagicMock(),
        llm=StubProvider("api", "record_research_plan", plan_record),
    )
    supervisor = Supervisor(tmp_cfg)

    plan = await supervisor._parse_goal(deps, session, "a goal", None)
    await supervisor._apply_plan(conn, session, plan)

    assert plan.objective == f"Find drivers of {FFFD} resistance"
    assert plan.preferences == [f"novel {FFFD}", "safe"]
    assert plan.notes == f"a note {FFFD}"
    stored = await sess_repo.fetch(conn, SID)
    assert stored is not None
    assert stored.research_plan == plan
