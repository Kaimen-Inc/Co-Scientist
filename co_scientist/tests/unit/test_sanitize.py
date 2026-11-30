"""Tests for the web markdown sanitizer."""

from __future__ import annotations

import random
import re
import sys
from html import unescape
from types import FrameType
from typing import Any

import pytest

from co_scientist.web import sanitize
from co_scientist.web.sanitize import render_markdown, sanitize_html


def test_script_tag_is_stripped() -> None:
    out = sanitize_html("<p>hi</p><script>alert(1)</script>")
    assert "<script" not in out.lower()
    assert "alert" not in out
    assert "<p>hi</p>" in out


def test_event_handler_attribute_is_stripped() -> None:
    out = sanitize_html('<a href="https://x.com" onclick="alert(1)">x</a>')
    assert "onclick" not in out.lower()
    assert "alert" not in out


def test_javascript_url_is_dropped() -> None:
    out = sanitize_html('<a href="javascript:alert(1)">click</a>')
    assert "javascript" not in out.lower()


def test_data_url_is_dropped() -> None:
    out = sanitize_html('<a href="data:text/html,<script>alert(1)</script>">x</a>')
    assert "data:" not in out.lower()


def test_iframe_is_stripped_with_contents() -> None:
    out = sanitize_html("<iframe src='x'><p>inside</p></iframe>after")
    assert "iframe" not in out.lower()
    assert "inside" not in out
    assert "after" in out


def test_relative_href_is_kept() -> None:
    out = sanitize_html('<a href="/foo">bar</a>')
    assert 'href="/foo"' in out
    assert "rel=" in out  # noopener auto-added


def test_render_markdown_renders_basic_md() -> None:
    out = render_markdown("# title\n\n*hi*")
    assert "<h1>" in out
    assert "<em>" in out


def test_render_markdown_strips_raw_script_in_md() -> None:
    out = render_markdown("# title\n\n<script>alert(1)</script>\n\nbody")
    # Tags must be gone (so the browser cannot execute), but the inner text
    # becoming visible plaintext is acceptable and reveals injection attempts.
    assert "<script" not in out.lower()
    assert "</script" not in out.lower()
    assert "body" in out


def test_render_markdown_does_not_execute_link_xss() -> None:
    out = render_markdown('[click](javascript:alert(1))')
    assert "javascript" not in out.lower()


# --------------------------------------------------------------------------- #
# href normalisation: judge the URL the way a browser will read it


def _effective_scheme(href: str) -> str:
    """The scheme a browser sees: tab/CR/LF dropped anywhere, C0 controls and
    spaces trimmed at both ends, scheme compared case-insensitively."""
    h = re.sub(r"[\t\r\n]", "", href).strip("".join(chr(i) for i in range(0x21)))
    m = re.match(r"([a-zA-Z][a-zA-Z0-9+.\-]*):", h)
    return m.group(1).lower() if m else ""


SAFE_SCHEMES = ("", "http", "https", "mailto")      # "" means no scheme: relative or fragment


def _hrefs(html: str) -> list[str]:
    return [unescape(h) for h in re.findall(r'href="([^"]*)"', html)]


BYPASSES = [
    "JavaScript:alert(1)",
    "JAVASCRIPT:alert(1)",
    "jAvAsCrIpT:alert(1)",
    "java\tscript:alert(1)",
    "java\nscript:alert(1)",
    "java\rscript:alert(1)",
    "\x01javascript:alert(1)",
    "\x0bjavascript:alert(1)",
    "\x1bjavascript:alert(1)",
    "\x00javascript:alert(1)",
    "\x1f\x20javascript:alert(1)",
    "  javascript:alert(1)",
    "\tjavascript:alert(1)",
    "javascript:alert(1)\x01",
    "Data:text/html;base64,PHNjcmlwdD5hbGVydCgxKTwvc2NyaXB0Pg==",
    "VBScript:msgbox(1)",
    "file:///etc/passwd",
    "blob:https://example.org/uuid",
    "about:blank",
    "view-source:https://example.org",
    "tel:+15551234567",
    "foo:bar",
]


@pytest.mark.parametrize("href", BYPASSES)
def test_raw_unsafe_href_is_dropped(href: str) -> None:
    out = sanitize_html(f'<a href="{href}">x</a>')
    assert "href" not in out, out
    assert "<a " in out      # the link text survives, only the target is gone


@pytest.mark.parametrize(
    "encoded",
    [
        "java&#9;script:alert(1)",
        "java&#10;script:alert(1)",
        "java&#13;script:alert(1)",
        "&#1;javascript:alert(1)",
        "&#x1b;javascript:alert(1)",
        "javascript&colon;alert(1)",
        "javascript&#58;alert(1)",
        "javascript&#x3a;alert(1)",
        "&#x6A;avascript:alert(1)",
        "&Tab;javascript:alert(1)",
        "java&NewLine;script:alert(1)",
    ],
)
def test_entity_encoded_unsafe_href_is_dropped(encoded: str) -> None:
    out = sanitize_html(f'<a href="{encoded}">x</a>')
    assert "href" not in out, out


def test_unquoted_and_uppercase_attribute_forms_are_dropped() -> None:
    assert "href" not in sanitize_html("<a href=javascript:alert(1)>x</a>")
    assert "href" not in sanitize_html('<A HREF="Javascript:alert(1)">x</A>')
    assert "href" not in sanitize_html("<a href='JAVASCRIPT:alert(1)'>x</a>")


@pytest.mark.parametrize(
    "markdown_link",
    [
        "[x](JavaScript:alert(1))",
        "[x](JAVASCRIPT:alert(document.domain))",
        "[x]( JavaScript:alert(1))",
        "[x](\x01javascript:alert(1))",
        "[x](java\tscript:alert(1))",
        "[x](data:text/html;base64,PHNjcmlwdD5hbGVydCgxKTwvc2NyaXB0Pg==)",
        '<a href="java&#9;script:alert(1)">x</a>',
        '[x]: JavaScript:alert(1)\n\n[x]',
    ],
)
def test_markdown_cannot_smuggle_a_script_link(markdown_link: str) -> None:
    out = render_markdown(markdown_link)
    assert all(_effective_scheme(h) in SAFE_SCHEMES for h in _hrefs(out)), out


@pytest.mark.parametrize(
    ("href", "kept"),
    [
        ("https://example.org/a?b=c&d=e", "https://example.org/a?b=c&d=e"),
        ("HTTP://EXAMPLE.ORG/x", "HTTP://EXAMPLE.ORG/x"),
        ("mailto:a@example.org", "mailto:a@example.org"),
        ("MAILTO:a@example.org", "MAILTO:a@example.org"),
        ("/relative/path", "/relative/path"),
        ("relative/path:with-colon", "relative/path:with-colon"),
        ("./a:b", "./a:b"),
        ("#section-2", "#section-2"),
        ("?page=2", "?page=2"),
        ("//example.org/x", "//example.org/x"),
        ("  https://example.org/trimmed \n", "https://example.org/trimmed"),
        ("https://exam\tple.org/x", "https://example.org/x"),
    ],
)
def test_ordinary_links_survive(href: str, kept: str) -> None:
    out = sanitize_html(f'<a href="{href}">x</a>')
    assert _hrefs(out) == [kept]
    assert 'rel="noopener noreferrer nofollow"' in out


def test_href_fuzz_nothing_unsafe_is_ever_emitted() -> None:
    """Every output href, read like a browser, is http(s), mailto, or scheme-less."""
    pieces = ["javascript", "JaVaScRiPt", "data", "vbscript", ":", "\t", "\n", "\r", "\x01", "\x1b",
              " ", "alert(1)", "//", "/", "&#9;", "&#1;", "&colon;", "&#58;", "https", "mailto", "x"]
    rng = random.Random(7)
    for _ in range(3000):
        href = "".join(rng.choice(pieces) for _ in range(rng.randint(1, 7)))
        for form in ('<a href="{}">x</a>', "<a href='{}'>x</a>", "<a href={}>x</a>"):
            for h in _hrefs(sanitize_html(form.format(href))):
                assert _effective_scheme(h) in SAFE_SCHEMES, (href, h)


# --------------------------------------------------------------------------- #
# cost bounds: python-markdown has none, so hostile input must never reach it


@pytest.fixture
def parsed(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Every text that actually reaches python-markdown."""
    seen: list[str] = []
    real = sanitize._md.markdown

    def spy(text: str, **kw):
        seen.append(text)
        return real(text, **kw)

    monkeypatch.setattr(sanitize._md, "markdown", spy)
    return seen


@pytest.fixture
def reached_parser(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Like `parsed`, but the parser is stubbed out: a test that expects input to be
    refused must not itself spend seconds parsing it when the guard is missing."""
    seen: list[str] = []

    def spy(text: str, **kwargs: Any) -> str:
        seen.append(text)
        return ""

    monkeypatch.setattr(sanitize._md, "markdown", spy)
    return seen


def _plain(out: str) -> str:
    """The text a reader sees in a degraded rendering."""
    return unescape(re.sub(r"</?pre[^>]*>", "", out))


COSTLY = {
    "backtick run": "`" * 2_000,
    "bracket run": "[" * 20_000,
    "unmatched openers": "[a" * 3_000,
    "reference definitions": "[a]: http://x\n" * 2_000,
    "dense single block": "***\n" * 5_000,
    "list marker chain": "- " * 40 + "a",
    "list and quote chain": "+ >" * 12 + "a",
    "unclosed code fences in tiny blocks": "```py\n\n" * 3_000,
    # escaped underscores leave single "_" between placeholders, which the emphasis
    # patterns try to pair: 1.5 s for one 1200-character paragraph, 9 s for 1600
    "escaped underscore chain": "__\\" * 400,
    "escaped underscore chain in many blocks": ("__\\" * 333 + "\n\n") * 38,
    "oversized": "word " * (sanitize.MAX_RENDER_CHARS // 5 + 1),
}


@pytest.mark.parametrize("name", COSTLY)
def test_costly_input_is_shown_as_escaped_text_and_never_parsed(
    name: str, reached_parser: list[str]
) -> None:
    src = COSTLY[name] + "\n<script>alert(1)</script>"
    out = render_markdown(src)
    assert reached_parser == []
    assert "<script" not in out.lower()
    assert _plain(out) == src                  # nothing lost, nothing executable


def test_recursion_error_degrades_to_escaped_text(monkeypatch: pytest.MonkeyPatch) -> None:
    def deep(*args, **kw):
        raise RecursionError

    monkeypatch.setattr(sanitize._md, "markdown", deep)
    out = render_markdown("# title <b>x</b>")
    assert "<b>" not in out
    assert _plain(out) == "# title <b>x</b>"


def test_nested_list_that_overflows_the_stack_degrades_instead_of_raising() -> None:
    """python-markdown recurses once per nesting level; a tight limit makes that cheap to hit."""

    def depth() -> int:
        n = 0
        frame: FrameType | None = sys._getframe()
        while frame is not None:
            n += 1
            frame = frame.f_back
        return n

    nested = "".join("    " * i + "- item\n" for i in range(40))
    old = sys.getrecursionlimit()
    sys.setrecursionlimit(depth() + 150)
    try:
        out = render_markdown(nested)
    finally:
        sys.setrecursionlimit(old)
    assert "item" in out


def test_ordinary_documents_still_render(parsed: list[str]) -> None:
    doc = (
        "# Title\n\n**Hypothesis.** Butyrate restores the barrier (p < 0.05).\n\n"
        "## Mechanism\nSee [the paper](https://example.org/paper) and `occludin`.\n\n"
        "- one\n- two\n\n```\ncode fence\n```\n\n| a | b |\n|---|---|\n| 1 | 2 |\n"
    )
    out = render_markdown(doc)
    assert len(parsed) == 1
    for tag in ("<h1>", "<h2>", "<strong>", "<code>", "<li>", "<table>"):
        assert tag in out, tag
    assert 'href="https://example.org/paper"' in out


def test_dense_but_ordinary_emphasis_still_renders(parsed: list[str]) -> None:
    """A tight list of bold-labelled bullets and a bold-keyed table are single blocks
    with hundreds of "*": the guard must not mistake them for the escaped chain."""
    bullets = "".join(
        f"* **Finding {i}:** butyrate raised ZO-1 expression (p < 0.05, n = {i + 10}).\n" for i in range(40)
    )
    table = "| **gene** | **fold** |\n|---|---|\n" + "".join(f"| **G{i}** | {i / 10:.1f} |\n" for i in range(30))
    out = render_markdown(bullets + "\n" + table)
    assert len(parsed) == 1
    assert out.count("<li>") == 40
    assert out.count("<tr>") == 31


def test_a_maximum_length_model_answer_still_renders(parsed: list[str]) -> None:
    """~34k characters in 1000-character paragraphs with a link every 100: the most a model emits."""
    para = "Butyrate restores tight junction integrity in Caco-2 ([study](https://example.org/s)). " * 11
    doc = "\n\n".join([para] * 34)
    assert len(doc) < sanitize.MAX_RENDER_CHARS
    out = render_markdown(doc)
    assert len(parsed) == 1
    assert out.count("<p>") == 34
