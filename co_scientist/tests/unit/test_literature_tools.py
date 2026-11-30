"""PubMed and arXiv tools: no secret in error text, and records parsed as published."""

from __future__ import annotations

import httpx
import pytest

from co_scientist.config import Config
from co_scientist.tests.fakes.net import mock_http
from co_scientist.tools.base import ToolCtx
from co_scientist.tools.builtins import arxiv
from co_scientist.tools.builtins.arxiv import ArxivSearchTool
from co_scientist.tools.builtins.pubmed import PubmedSearchTool, _parse_pubmed_xml

KEY = "FAKE-NCBI-KEY-0123456789abcdef"


@pytest.fixture
def cfg(monkeypatch: pytest.MonkeyPatch) -> Config:
    monkeypatch.delenv("NCBI_API_KEY", raising=False)
    c = Config()
    c.secrets.NCBI_API_KEY = KEY
    return c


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
