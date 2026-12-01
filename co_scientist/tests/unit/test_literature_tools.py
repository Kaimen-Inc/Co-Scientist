"""PubMed, arXiv and Europe PMC tools: no secret in error text, records parsed as published,
and a rate limit waited out instead of reported."""

from __future__ import annotations

from collections.abc import Callable

import httpx
import pytest

from co_scientist.config import Config
from co_scientist.tests.fakes.net import mock_http
from co_scientist.tools.base import ToolCtx
from co_scientist.tools.builtins import _http, arxiv
from co_scientist.tools.builtins.arxiv import ArxivSearchTool
from co_scientist.tools.builtins.europe_pmc import EuropePMCSearchTool
from co_scientist.tools.builtins.pubmed import PubmedSearchTool, _parse_pubmed_xml

KEY = "FAKE-NCBI-KEY-0123456789abcdef"


@pytest.fixture
def cfg(monkeypatch: pytest.MonkeyPatch) -> Config:
    monkeypatch.delenv("NCBI_API_KEY", raising=False)
    c = Config()
    c.secrets.NCBI_API_KEY = KEY
    return c


@pytest.fixture(autouse=True)
def pauses(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    """Nothing in this file waits: the pauses a retry would take are recorded, without jitter."""
    taken: list[float] = []

    async def pause(seconds: float) -> None:
        taken.append(seconds)

    monkeypatch.setattr(_http, "_pause", pause)
    monkeypatch.setattr(_http, "_jitter", lambda: 0.0)
    return taken


def _pubmed_xml(*articles: str) -> str:
    return f'<?xml version="1.0"?><PubmedArticleSet>{"".join(articles)}</PubmedArticleSet>'


def _article(pmid: str, title: str, *, own_ids: str = "", refs: str = "") -> str:
    return f"""<PubmedArticle>
  <MedlineCitation><PMID Version="1">{pmid}</PMID>
    <Article>
      <Journal><JournalIssue><PubDate><Year>2020</Year></PubDate></JournalIssue><Title>Gut Microbes</Title></Journal>
      <ArticleTitle>{title}</ArticleTitle>
      <Abstract><AbstractText Label="BACKGROUND">Ok <i>in vitro</i> text.</AbstractText></Abstract>
    </Article>
  </MedlineCitation>
  <PubmedData>
    <ArticleIdList><ArticleId IdType="pubmed">{pmid}</ArticleId>{own_ids}</ArticleIdList>
    {refs}
  </PubmedData>
</PubmedArticle>"""


CITED = (
    '<ReferenceList><Reference><Citation>Other paper.</Citation><ArticleIdList>'
    '<ArticleId IdType="doi">10.9999/some.OTHER.paper</ArticleId></ArticleIdList>'
    "</Reference></ReferenceList>"
)


# --------------------------------------------------------------------------- #
# the NCBI key is a query parameter: it must never reach the LLM through error text


@pytest.mark.asyncio
@pytest.mark.parametrize("status", [400, 429, 500, 503])
async def test_http_error_reports_the_status_but_never_the_url_or_key(
    cfg: Config, monkeypatch: pytest.MonkeyPatch, status: int
) -> None:
    mock_http(monkeypatch, lambda req: httpx.Response(status, text="nope"))
    res = await PubmedSearchTool(cfg).call({"query": "butyrate"}, ToolCtx(cfg=cfg))

    assert res.is_error
    msg = res.error_message or ""
    assert str(status) in msg
    assert KEY not in msg
    assert "api_key" not in msg
    assert "eutils.ncbi" not in msg


@pytest.mark.asyncio
async def test_429_error_names_the_reason(cfg: Config, monkeypatch: pytest.MonkeyPatch) -> None:
    mock_http(monkeypatch, lambda req: httpx.Response(429, text="slow down"))
    res = await PubmedSearchTool(cfg).call({"query": "butyrate"}, ToolCtx(cfg=cfg))
    assert "429 Too Many Requests" in (res.error_message or "")


@pytest.mark.asyncio
async def test_transport_errors_are_redacted_too(
    cfg: Config, monkeypatch: pytest.MonkeyPatch
) -> None:
    def handler(req: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError(f"cannot reach {req.url}")      # the URL carries api_key=...

    mock_http(monkeypatch, handler)
    res = await PubmedSearchTool(cfg).call({"query": "butyrate"}, ToolCtx(cfg=cfg))

    assert res.is_error
    assert KEY not in (res.error_message or "")
    assert "cannot reach" in (res.error_message or "")


@pytest.mark.asyncio
async def test_the_key_is_still_sent_to_ncbi(cfg: Config, monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[str] = []

    def handler(req: httpx.Request) -> httpx.Response:
        seen.append(req.url.params.get("api_key", ""))
        if "esearch" in req.url.path:
            return httpx.Response(200, json={"esearchresult": {"idlist": ["111"]}})
        return httpx.Response(200, text=_pubmed_xml(_article("111", "A title")))

    mock_http(monkeypatch, handler)
    res = await PubmedSearchTool(cfg).call({"query": "butyrate"}, ToolCtx(cfg=cfg))

    assert not res.is_error
    assert seen == [KEY, KEY]                                  # esearch and efetch
    assert res.content["results"][0]["title"] == "A title"


# --------------------------------------------------------------------------- #
# record parsing


def test_title_keeps_text_after_inline_markup() -> None:
    title = (
        "Effects of <i>Lactobacillus rhamnosus</i> GG on tight junction proteins in "
        "H<sub>2</sub>O<sub>2</sub>-stressed Caco-2 cells."
    )
    rec = _parse_pubmed_xml(_pubmed_xml(_article("111", title)))[0]
    assert rec["title"] == (
        "Effects of Lactobacillus rhamnosus GG on tight junction proteins in "
        "H2O2-stressed Caco-2 cells."
    )


def test_doi_comes_from_the_record_not_from_its_reference_list() -> None:
    own = '<ArticleId IdType="doi">10.1000/own.paper</ArticleId>'
    recs = _parse_pubmed_xml(_pubmed_xml(
        _article("111", "Has a DOI", own_ids=own, refs=CITED),
        _article("222", "Has no DOI", refs=CITED),
    ))
    assert recs[0]["doi"] == "10.1000/own.paper"
    assert recs[1]["doi"] is None            # was the first cited reference's DOI


# --------------------------------------------------------------------------- #
# arXiv


ATOM = """<?xml version="1.0"?>
<feed xmlns="http://www.w3.org/2005/Atom">
  <entry>
    <id>https://arxiv.org/abs/2401.00001v1</id>
    <title>A paper</title><summary>About the gut.</summary>
    <published>2024-01-01T00:00:00Z</published>
    <author><name>A. Author</name></author>
    <link title="pdf" href="https://arxiv.org/pdf/2401.00001v1"/>
    <category term="q-bio.GN"/>
  </entry>
</feed>"""


@pytest.mark.asyncio
async def test_arxiv_is_queried_over_https(monkeypatch: pytest.MonkeyPatch) -> None:
    schemes: list[str] = []

    def handler(req: httpx.Request) -> httpx.Response:
        schemes.append(req.url.scheme)
        return httpx.Response(200, text=ATOM)

    mock_http(monkeypatch, handler)
    res = await ArxivSearchTool().call({"query": "gut microbiome"}, ToolCtx(cfg=Config()))

    assert not res.is_error
    assert schemes == ["https"]
    assert res.content["results"][0]["arxiv_id"] == "2401.00001v1"
    assert arxiv.ARXIV_URL.startswith("https://")


# --------------------------------------------------------------------------- #
# a busy server is waited for, not reported to the model


def _scripted(
    *responses: httpx.Response,
) -> tuple[Callable[[httpx.Request], httpx.Response], list[httpx.Request]]:
    """A handler that answers its requests with `responses`, in order, and the requests it got.

    One more request than scripted raises IndexError, so a retry that is not meant to happen fails
    the test instead of passing quietly."""
    seen: list[httpx.Request] = []
    queue = list(responses)

    def handler(req: httpx.Request) -> httpx.Response:
        seen.append(req)
        return queue.pop(0)

    return handler, seen


def _busy(retry_after: str | None = "2", status: int = 429) -> httpx.Response:
    return httpx.Response(status, headers={"Retry-After": retry_after} if retry_after else {})


def _esearch_hit() -> httpx.Response:
    return httpx.Response(200, json={"esearchresult": {"idlist": ["111"]}})


def _efetch_hit() -> httpx.Response:
    return httpx.Response(200, text=_pubmed_xml(_article("111", "A title")))


@pytest.mark.asyncio
async def test_a_rate_limited_search_waits_as_the_server_asks_and_then_succeeds(
    cfg: Config, monkeypatch: pytest.MonkeyPatch, pauses: list[float]
) -> None:
    """NCBI refuses the fourth request of a second with 429 and `Retry-After: 2`, and the parallel
    calls of a run share one address: replayed against the live API, 15 of 18 simultaneous requests
    were refused and none of 6 spaced ones. The refusal reached the model as a failed search."""
    handler, seen = _scripted(_busy(), _busy(), _esearch_hit(), _efetch_hit())
    mock_http(monkeypatch, handler)

    res = await PubmedSearchTool(cfg).call({"query": "butyrate"}, ToolCtx(cfg=cfg))

    assert not res.is_error
    assert res.content["results"][0]["title"] == "A title"
    assert pauses == [2.0, 2.0]
    assert [r.url.params.get("api_key") for r in seen] == [KEY] * 4     # the key goes with every try


@pytest.mark.asyncio
async def test_only_the_request_that_was_refused_is_repeated(
    cfg: Config, monkeypatch: pytest.MonkeyPatch, pauses: list[float]
) -> None:
    handler, seen = _scripted(_esearch_hit(), _busy("1"), _efetch_hit())
    mock_http(monkeypatch, handler)

    res = await PubmedSearchTool(cfg).call({"query": "butyrate"}, ToolCtx(cfg=cfg))

    assert not res.is_error
    assert pauses == [1.0]
    assert [r.url.path.rsplit("/", 1)[-1] for r in seen] == [
        "esearch.fcgi", "efetch.fcgi", "efetch.fcgi",
    ]


@pytest.mark.asyncio
async def test_a_server_that_names_no_pause_gets_a_short_one_and_then_longer_ones(
    cfg: Config, monkeypatch: pytest.MonkeyPatch, pauses: list[float]
) -> None:
    handler, _ = _scripted(
        _busy(None, 503), _busy(None, 502), _busy(None, 504), _busy(None, 429),
        _esearch_hit(), _efetch_hit(),
    )
    mock_http(monkeypatch, handler)

    res = await PubmedSearchTool(cfg).call({"query": "butyrate"}, ToolCtx(cfg=cfg))

    assert not res.is_error
    assert pauses == [1.0, 2.0, 4.0, 5.0]       # doubling, and the last one cut to the cap


@pytest.mark.asyncio
async def test_a_pause_given_as_a_date_is_not_read_as_seconds(
    cfg: Config, monkeypatch: pytest.MonkeyPatch, pauses: list[float]
) -> None:
    """`Retry-After` may be an HTTP date. It is not parsed; the plain backoff stands in."""
    date = "Wed, 21 Oct 2026 07:28:00 GMT"
    handler, _ = _scripted(_busy(date), _busy(date), _esearch_hit(), _efetch_hit())
    mock_http(monkeypatch, handler)

    res = await PubmedSearchTool(cfg).call({"query": "butyrate"}, ToolCtx(cfg=cfg))

    assert not res.is_error
    assert pauses == [1.0, 2.0]


@pytest.mark.asyncio
async def test_a_long_pause_is_cut_to_five_seconds(
    cfg: Config, monkeypatch: pytest.MonkeyPatch, pauses: list[float]
) -> None:
    """A tool call has 30 seconds in all (`COSCI_TOOL_TIMEOUT`), so one pause lasts five at most."""
    handler, _ = _scripted(_busy("120"), _busy("120"), _esearch_hit(), _efetch_hit())
    mock_http(monkeypatch, handler)

    res = await PubmedSearchTool(cfg).call({"query": "butyrate"}, ToolCtx(cfg=cfg))

    assert not res.is_error
    assert pauses == [5.0, 5.0]


@pytest.mark.asyncio
@pytest.mark.parametrize(("asked", "pause"), [("nan", 1.0), ("-3", 1.0), ("inf", 5.0)])
async def test_a_pause_that_is_not_a_usable_number_of_seconds_is_not_obeyed(
    cfg: Config, monkeypatch: pytest.MonkeyPatch, pauses: list[float], asked: str, pause: float
) -> None:
    """`float()` takes `nan` and `-3`. `asyncio.sleep(nan)` never returns on Python 3.11 and 3.12
    (3.13 raises) and a negative pause returns at once, so each is read as no pause named. `inf`
    is a pause, and is cut to the cap."""
    handler, _ = _scripted(_busy(asked), _esearch_hit(), _efetch_hit())
    mock_http(monkeypatch, handler)

    res = await PubmedSearchTool(cfg).call({"query": "butyrate"}, ToolCtx(cfg=cfg))

    assert not res.is_error
    assert pauses == [pause]


@pytest.mark.asyncio
async def test_the_pause_carries_jitter_so_refused_calls_do_not_return_together(
    cfg: Config, monkeypatch: pytest.MonkeyPatch, pauses: list[float]
) -> None:
    monkeypatch.setattr(_http, "_jitter", lambda: 0.25)
    handler, _ = _scripted(_busy(), _busy(), _esearch_hit(), _efetch_hit())
    mock_http(monkeypatch, handler)

    await PubmedSearchTool(cfg).call({"query": "butyrate"}, ToolCtx(cfg=cfg))

    assert pauses == [2.25, 2.25]


@pytest.mark.asyncio
async def test_a_search_that_stays_rate_limited_gives_up_after_five_requests_and_says_so(
    cfg: Config, monkeypatch: pytest.MonkeyPatch, pauses: list[float]
) -> None:
    handler, seen = _scripted(*[_busy("1") for _ in range(5)])
    mock_http(monkeypatch, handler)

    res = await PubmedSearchTool(cfg).call({"query": "butyrate"}, ToolCtx(cfg=cfg))

    assert res.is_error
    assert "429 Too Many Requests" in (res.error_message or "")
    assert KEY not in (res.error_message or "")
    assert len(seen) == 5
    assert pauses == [1.0] * 4                  # none after the last refusal: nothing is left to wait for


@pytest.mark.asyncio
@pytest.mark.parametrize("status", [400, 404, 500])
async def test_an_error_that_is_not_about_load_is_not_retried(
    cfg: Config, monkeypatch: pytest.MonkeyPatch, pauses: list[float], status: int
) -> None:
    handler, seen = _scripted(httpx.Response(status, text="nope"))
    mock_http(monkeypatch, handler)

    res = await PubmedSearchTool(cfg).call({"query": "butyrate"}, ToolCtx(cfg=cfg))

    assert res.is_error
    assert len(seen) == 1
    assert pauses == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("tool", "answer"),
    [
        (ArxivSearchTool(), lambda: httpx.Response(200, text=ATOM)),
        (EuropePMCSearchTool(), lambda: httpx.Response(200, json={"resultList": {"result": []}})),
    ],
    ids=["arxiv", "europe_pmc"],
)
async def test_the_other_literature_tools_wait_out_a_rate_limit_too(
    monkeypatch: pytest.MonkeyPatch,
    pauses: list[float],
    tool: ArxivSearchTool | EuropePMCSearchTool,
    answer: Callable[[], httpx.Response],
) -> None:
    handler, seen = _scripted(_busy("3"), answer())
    mock_http(monkeypatch, handler)

    res = await tool.call({"query": "gut microbiome"}, ToolCtx(cfg=Config()))

    assert not res.is_error
    assert len(seen) == 2
    assert pauses == [3.0]
