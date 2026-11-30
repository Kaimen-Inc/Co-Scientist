"""Tests for the web markdown sanitizer."""

from __future__ import annotations

import asyncio
import importlib.metadata
import random
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from html import unescape
from html.parser import HTMLParser
from pathlib import Path
from types import FrameType

import pytest
from structlog.testing import capture_logs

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


def test_iframe_is_removed_and_what_was_inside_is_kept() -> None:
    """Older releases of html.parser read an iframe's content as markup, newer ones as
    raw text, so the words may keep their <p> or show it as text. Either way no iframe
    is left and nothing inside it is lost or live."""
    out = sanitize_html("<iframe src='x'><p>inside</p></iframe>after")
    assert "iframe" not in out.lower()
    assert "inside" in out
    assert out.endswith("after")


def test_style_and_script_are_removed_with_their_contents() -> None:
    """The one place content is dropped: it is code, not prose."""
    assert sanitize_html("a<style>p{display:none}</style>b") == "ab"
    assert sanitize_html("a<script>alert(1)</script>b") == "ab"
    assert sanitize_html("a<SCRIPT type=x>alert(1)</SCRIPT >b") == "ab"


@pytest.mark.parametrize("tag", ["script", "style"])
def test_script_and_style_end_at_their_first_end_tag_as_a_browser_reads_them(tag: str) -> None:
    """The content of both is raw text: a comment inside it does not swallow the end tag.
    Read as markup it would, and the rest of the text would go with the script."""
    assert sanitize_html(f"before<{tag}>x<!-- </{tag}>after -->") == "beforeafter --&gt;"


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
    # markdown-it makes no link here and leaves the source as visible text
    assert all(_effective_scheme(h) in SAFE_SCHEMES for h in _hrefs(out)), out
    assert "<a" not in out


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
        "<javascript:alert(1)>",
        "[x](<javascript:alert(1)>)",
        "[x](&#106;avascript:alert(1))",
        "[x](java&#x09;script:alert(1))",
        "[x](&Tab;javascript:alert(1))",
        "[x][r]\n\n[r]: <JaVaScRiPt:alert(1)>",
        "![x](javascript:alert(1))",
        "[x](vbscript:msgbox(1))",
        "[x](file:///etc/passwd)",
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
# what markdown-it renders, and how the allowlist treats it


def test_table_alignment_survives_as_the_align_attribute() -> None:
    """markdown-it writes a column's alignment as a style, which the allowlist drops."""
    out = render_markdown("| a | b | c |\n|:--|--:|:-:|\n| 1 | 2 | 3 |\n")
    assert out.count('align="left"') == 2
    assert out.count('align="right"') == 2
    assert out.count('align="center"') == 2
    assert "style" not in out


def test_the_stylesheet_honours_the_alignment_the_sanitizer_keeps() -> None:
    """Pico sets `text-align: left` on every cell, which beats the `align` attribute,
    so without these rules a right-aligned numeric column renders left-aligned."""
    css = (Path(sanitize.__file__).parent / "static" / "app.css").read_text(encoding="utf-8")
    for side in ("center", "right"):
        assert f'th[align="{side}"]' in css
        assert f'td[align="{side}"]' in css
        assert f"text-align: {side}" in css


@pytest.mark.parametrize(
    "html",
    [
        '<td style="background:url(javascript:alert(1))">x</td>',
        '<th style="text-align:left; position:fixed; inset:0">x</th>',
        '<td style="text-align:justify">x</td>',
        '<p style="text-align:left">x</p>',
        '<td style="text-align:left;background:red">x</td>',
    ],
)
def test_no_other_style_is_let_through(html: str) -> None:
    out = sanitize_html(f"<table><tr>{html}</tr></table>" if html.startswith("<t") else html)
    assert "style" not in out
    assert "javascript" not in out.lower()


def test_a_list_that_resumes_keeps_its_number() -> None:
    """markdown-it writes the number a list continues from as `start`. Without it a
    protocol numbered 2, 3 after a paragraph reads as 1, 2."""
    out = render_markdown("1. Prepare\n\nNote: keep cold.\n\n2. Run\n3. Record")
    assert '<ol start="2">' in out
    assert out.count("<ol>") == 1                # the first list starts at 1 and needs nothing
    assert render_markdown("0. zero\n1. one").startswith('<ol start="0">')


@pytest.mark.parametrize("value", ["7", "0", "123456789"])
def test_a_numeric_list_start_in_raw_html_is_kept(value: str) -> None:
    html = f'<ol start="{value}"><li>x</li></ol>'
    assert sanitize_html(html) == html
    assert sanitize_html(f"<ol START={value}><li>x</li></ol>") == html


@pytest.mark.parametrize(
    "value",
    [
        "", "-1", "+2", "1.5", "1e3", "0x10", " 2", "2 ", "2\n", "2x", "x2", "2;3",
        "1234567890",                       # ten digits: more than any list has items
        "\uff12", "\u0663",                  # full-width and Arabic-Indic digits, which are not ASCII
        'x" onclick="alert(1)', "javascript:alert(1)",
    ],
)
def test_any_other_list_start_is_dropped_and_the_list_kept(value: str) -> None:
    assert sanitize_html(f'<ol start="{value}"><li>x</li></ol>') == "<ol><li>x</li></ol>"


def test_a_list_start_with_no_value_is_dropped() -> None:
    assert sanitize_html("<ol start><li>x</li></ol>") == "<ol><li>x</li></ol>"


@pytest.mark.parametrize("tag", ["ul", "li", "p", "table", "td"])
def test_start_is_only_for_ordered_lists(tag: str) -> None:
    assert "start" not in sanitize_html(f'<{tag} start="2">x</{tag}>')


def test_raw_inline_html_a_model_writes_still_works() -> None:
    out = render_markdown("CO<sub>2</sub> and x<sup>2</sup><br>next line")
    assert "<sub>2</sub>" in out
    assert "<sup>2</sup>" in out
    assert "<br" in out


def test_html_inside_a_code_fence_is_shown_not_deleted_and_not_live() -> None:
    out = render_markdown("```html\n<script>alert(1)</script>\n```")
    assert "<script" not in out.lower()
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in out      # a hypothesis may discuss markup


@pytest.mark.parametrize(
    "src",
    [
        "<img src=x onerror=alert(1)>",
        "<svg onload=alert(1)><script>alert(2)</script></svg>",
        "<details open ontoggle=alert(1)>x</details>",
        "<math><mi xlink:href=javascript:alert(1)>x</mi></math>",
        "<form action=javascript:alert(1)><input name=a></form>",
        "<!-- <script>alert(1)</script> -->",
        "<a href=\"x\" onmouseover=alert(1)>x</a>",
    ],
)
def test_raw_html_is_reduced_to_the_allowlist(src: str) -> None:
    out = render_markdown(f"before\n\n{src}\n\nafter")
    assert "alert" not in out
    assert not re.search(r"<(script|img|svg|form|input|math|details|iframe)\b", out, re.IGNORECASE)
    assert "before" in out
    assert "after" in out


# --------------------------------------------------------------------------- #
# a stray tag must not cost the reader the rest of the text, and the output must
# always be balanced: it is injected into a page, so an unclosed <table> or <a>
# would swallow whatever follows it (the reviews and the feedback form).


# The last nine are the tags that newer patch releases of CPython's html.parser read
# as raw text (iframe, xmp, noembed, noframes, plaintext) or as RCDATA (textarea,
# title) until their end tag, which a stray one never has. The older releases do not,
# so this fails on only some interpreters unless the sanitizer overrides it.
@pytest.mark.parametrize(
    "tag",
    [
        "object", "embed", "form", "link", "meta", "svg", "math", "details",
        "iframe", "xmp", "noembed", "noframes", "plaintext", "textarea", "title",
        "noscript", "template",
    ],
)
def test_a_stray_tag_does_not_hide_the_text_after_it(tag: str) -> None:
    out = render_markdown(
        f"Intro <{tag} src=x> the rest of the hypothesis stays.\n\n## Caveats\n\n- one\n- two\n"
    )
    assert "the rest of the hypothesis stays." in out
    assert f"<{tag}" not in out.lower()
    # what comes after the tag is still markup, not text shown with its angle brackets
    assert "<h2>Caveats</h2>" in out
    assert "<li>one</li>" in out
    assert "&lt;" not in out


@pytest.mark.parametrize("opener", ["<!-- TODO", "<?php", "<![CDATA[ x", "<!DOCTYPE"])
def test_an_unclosed_comment_or_declaration_does_not_swallow_the_rest(opener: str) -> None:
    """CommonMark starts an HTML block at these and runs it to the end of the document."""
    out = render_markdown(f"Mechanism.\n\n{opener}\n\n## Caveats\n\nThis did not replicate.")
    assert "Mechanism." in out
    assert "<h2>Caveats</h2>" in out
    assert "This did not replicate." in out


# What `_as_plain_text` starts with: the page shows the text as it was written.
_PLAIN_TEXT_PREFIX = '<pre style="white-space:pre-wrap">'


# Older patch releases of CPython (3.12.8 and 3.13.3 among those tested) raise
# AssertionError from `_markupbase` for `<![` followed by a keyword they do not know, or
# by nothing; the newer ones read it as a bogus comment. markdown-it hands a `<?` on whole
# to its `?>`, but html.parser ends it at the first `>`, so what follows can open one in
# text a model was steered into writing, and the page that rendered it answered 500.
# These call `sanitize_html` itself: `render_markdown` has a guard that would hide it.
@pytest.mark.parametrize(
    "src",
    [
        "a <? > <![x ?> b",
        "a <?><![ ?> b",
        "a <?x><![endif?><!--",
        "a<![x ?>b",
        "a<![ ?>b",
        "a<![ b",
    ],
)
def test_a_marked_section_the_parser_cannot_read_does_not_raise(src: str) -> None:
    _check_balanced(sanitize_html(src))
    out = render_markdown(src)
    assert not out.startswith(_PLAIN_TEXT_PREFIX), "rendered, not given up on"
    _check_balanced(out)


@pytest.mark.parametrize(
    ("src", "text"),
    [
        ("a<![CDATA[ x ]]>b", "ab"),
        ("a<![CDATA[ x > y ]]>b", "ab"),  # the section ends at ]]>, not at the first >
        ("a<![if y]>b<![endif]>c", "abc"),
        ("a<![x ?>b", "ab"),  # one the parser cannot read is a comment, as on newer releases
        ("a<![ ?>b", "ab"),
    ],
)
def test_marked_sections_are_dropped_whole(src: str, text: str) -> None:
    assert sanitize_html(src) == text


def test_a_parser_failure_shows_the_text_instead_of_raising(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Whatever a parser release raises on some input must not turn the page into a 500."""

    def refuse(self: object, data: str) -> None:
        raise AssertionError("unknown status keyword 'x ' in marked section")

    monkeypatch.setattr(sanitize._Sanitizer, "feed", refuse)
    with capture_logs() as logs:
        out = render_markdown("**bold** <b>x</b> & more")
    assert out == f"{_PLAIN_TEXT_PREFIX}**bold** &lt;b&gt;x&lt;/b&gt; &amp; more</pre>"
    assert [entry["event"] for entry in logs] == ["markdown_render_failed"]
    assert "bold" not in str(logs)  # what is logged is the kind of failure, never the text


def test_a_comment_with_a_blank_line_in_it_is_shown_as_text_not_hidden_and_not_live() -> None:
    """With html_block off a comment is recognised only inside a paragraph, so one that
    runs across a blank line is not dropped: what it says is shown, escaped, and a
    script inside it is still removed. (A comment on one line becomes an empty
    paragraph.) Showing what a model wrote is the safe side of this, so a change here
    should be a decision."""
    out = render_markdown(
        "Intro\n\n<!--\nreviewer note <script>alert(1)</script>\n\ninternal: do not show\n-->\n\nBody"
    )
    assert "reviewer note" in out
    assert "internal: do not show" in out
    assert "&lt;!--" in out
    assert "<!--" not in out
    assert "<script" not in out.lower()
    assert "alert" not in out
    assert "Body" in out


class _Balance(HTMLParser):
    """Checks that tags nest: every end tag closes the innermost open one."""

    def __init__(self) -> None:
        super().__init__()
        self.stack: list[str] = []
        self.ok = True
        self.tags: set[str] = set()

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        self.tags.add(tag)
        self.stack.append(tag)

    def handle_startendtag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        self.tags.add(tag)

    def handle_endtag(self, tag: str) -> None:
        if not self.stack or self.stack.pop() != tag:
            self.ok = False


def _check_balanced(html: str) -> set[str]:
    """Raise AssertionError unless `html` nests properly; return the tags it uses."""
    parser = _Balance()
    parser.feed(html)
    parser.close()
    assert parser.ok and not parser.stack, f"unbalanced: {html!r}"
    return parser.tags


UNBALANCED = [
    "<a href='https://e.org'>link that never closes",
    "<table><tr><td>cell that never closes",
    "<b><i>crossed</b> tags</i>",
    "text</div> and a stray end tag</p></li>",
    "<ul><li>one<li>two",
    "<p>one<p>two",
    "<span><span><span>deep",
    "| a | b |\n|---|---|\n| 1 | <script> |\n\n## After",
    "| a | b |\n|---|---|\n| 1 | <iframe> |\n\n## After",
    "<table><tr><td><style>td{}",
    "<div><p>never closed\n\nnext paragraph",
]


@pytest.mark.parametrize("src", UNBALANCED)
def test_the_output_is_always_balanced(src: str) -> None:
    _check_balanced(sanitize_html(src))
    _check_balanced(render_markdown(src))


def test_a_stray_end_tag_is_ignored() -> None:
    assert sanitize_html("a</div>b</p>c</br>d") == "abcd"


def test_crossed_tags_are_closed_in_order() -> None:
    assert sanitize_html("<b><i>x</b>y</i>") == "<b><i>x</i></b>y"


_FUZZ_PIECES = [
    "<b>", "</b>", "<i>", "</i>", "<a href='https://e.org'>", "</a>", "<table>", "</table>", "<tr>", "</tr>",
    "<td>", "</td>", "<th align=left>", "<script>", "</script>", "<style>", "</style>", "<iframe>", "</iframe>",
    "<form>", "<p>", "</p>", "<div>", "</div>", "<ul>", "<li>", "</li>", "</ul>", "<br>", "<hr/>", "<span/>",
    "<!--", "-->", "<?", "<![CDATA[", "&amp;", "&#60;", "<", ">", "word ", "\n\n", "| a | b |\n|---|---|\n",
]


def test_fuzz_the_output_is_balanced_and_uses_only_allowed_tags() -> None:
    rng = random.Random(20240601)
    for _ in range(600):
        src = "".join(rng.choice(_FUZZ_PIECES) for _ in range(rng.randint(1, 30)))
        for out in (sanitize_html(src), render_markdown(src)):
            tags = _check_balanced(out)
            assert tags <= set(sanitize._ALLOWED_TAGS), (src, out)


# The tokens that start, end or confuse a declaration, a comment, a processing instruction,
# a marked section, a raw-text element or a markdown construct, which markdown-it and
# html.parser end in different places.
_MARKER_PIECES = [
    "<?", "?>", "<!", "<![", "]]>", "]>", "<![CDATA[", "<![x ", "<![if ", "<![endif]",
    "<!--", "-->", "--!>", "<script>", "</script>", "<script/>", "<style>", "</style>",
    "<", ">", "&", "&amp;", "`", "```", "*", "_", "[", "](", ")", "|",
    "\n", "\n\n", "a", "b", "word ", " ",
]


def test_fuzz_markers_never_make_the_parser_raise() -> None:
    """The parser is called unguarded, so a release that raises on some input fails here
    rather than being hidden by `render_markdown`'s fallback, and every output is balanced."""
    rng = random.Random(20240607)
    for _ in range(2_000):
        src = "".join(rng.choice(_MARKER_PIECES) for _ in range(rng.randint(1, 14)))
        rendered = sanitize._renderer().render(src)
        for out in (sanitize_html(src), sanitize_html(rendered)):
            _check_balanced(out)
        out = render_markdown(src)
        assert not out.startswith(_PLAIN_TEXT_PREFIX), src
        _check_balanced(out)


@pytest.mark.parametrize(
    "src",
    [
        "<b>" * 40_000 + "</i>" * 40_000,                       # end tags with nothing open
        "<b>" * 40_000 + "</b>" * 40_000,
        "<b><i>" * 20_000 + "</b>" * 20_000 + "</i>" * 20_000,   # every end tag crosses
    ],
    ids=["stray end tags", "deep nesting", "crossed tags"],
)
def test_a_long_chain_of_tags_is_handled_in_linear_time(src: str) -> None:
    """Finding the tag an end tag closes must not scan the open ones: that is
    quadratic, tens of seconds here."""
    start = time.perf_counter()
    out = sanitize_html(src)
    assert time.perf_counter() - start < 10
    _check_balanced(out)


# A <script> or <style> nothing closes would make a browser read the rest of the page as
# its code. Here it would hide the rest from the reader, and a prompt-injected text could
# use that to hide its own remainder. So the text is read again with both as ordinary
# unknown tags (dropped, the text around them kept): nothing runs, and nothing is hidden.
@pytest.mark.parametrize(
    "opener", ["<script>", "<style>", "<script/>", "<SCRIPT src=x>", "<style type=text/css>"]
)
def test_a_script_or_style_that_is_never_closed_does_not_hide_the_rest(opener: str) -> None:
    out = render_markdown(
        f"Do not paste a {opener} into the field.\n\n"
        "## Results\n\nThe assay replicated.\n\n- one\n- two\n"
    )
    assert "Do not paste a" in out
    assert "into the field." in out
    assert "<h2>Results</h2>" in out
    assert "The assay replicated." in out
    assert "<li>one</li>" in out
    assert not re.search(r"<(script|style)", out, re.IGNORECASE)
    _check_balanced(out)


def test_an_unclosed_script_runs_nothing_and_its_text_is_shown_inert() -> None:
    out = render_markdown("Intro <script> alert(1)\n\n## More\n\nTail.")
    assert "<script" not in out.lower()
    assert "alert(1)" in out and "<h2>More</h2>" in out and "Tail." in out
    _check_balanced(out)


def test_a_closed_script_still_takes_its_content_with_it() -> None:
    """The first end tag closes it, as a browser reads it, even after a stray opener."""
    assert sanitize_html("x<script>a<script>b</script>c") == "xc"
    assert sanitize_html("x<style>a{}</style>y<script>b</script>z") == "xyz"


def test_many_unclosed_scripts_are_read_once_more_and_no_further() -> None:
    out = sanitize_html("<script>" * 2_000 + "rest <b>kept</b>")
    assert out == "rest <b>kept</b>"


def test_ordinary_documents_still_render() -> None:
    doc = (
        "# Title\n\n**Hypothesis.** Butyrate restores the barrier (p < 0.05).\n\n"
        "## Mechanism\nSee [the paper](https://example.org/paper) and `occludin`.\n\n"
        "- one\n- two\n  - nested by two spaces\n\n```\ncode fence\n```\n\n"
        "| a | b |\n|---|---|\n| 1 | 2 |\n"
    )
    out = render_markdown(doc)
    for tag in ("<h1>", "<h2>", "<strong>", "<code>", "<li>", "<table>"):
        assert tag in out, tag
    assert 'href="https://example.org/paper"' in out
    assert out.count("<ul>") == 2          # models indent by two spaces; the list nests


def test_dense_but_ordinary_emphasis_still_renders() -> None:
    """A tight list of bold-labelled bullets and a bold-keyed table are single blocks
    with hundreds of "*"."""
    bullets = "".join(
        f"* **Finding {i}:** butyrate raised ZO-1 expression (p < 0.05, n = {i + 10}).\n" for i in range(40)
    )
    table = "| **gene** | **fold** |\n|---|---|\n" + "".join(f"| **G{i}** | {i / 10:.1f} |\n" for i in range(30))
    out = render_markdown(bullets + "\n" + table)
    assert out.count("<li>") == 40
    assert out.count("<tr>") == 31


def test_a_maximum_length_model_answer_still_renders() -> None:
    """~34k characters in 1000-character paragraphs with a link every 100: the most a model emits."""
    para = "Butyrate restores tight junction integrity in Caco-2 ([study](https://example.org/s)). " * 11
    doc = "\n\n".join([para] * 34)
    assert len(doc) < sanitize.MAX_RENDER_CHARS
    out = render_markdown(doc)
    assert out.count("<p>") == 34


def test_text_over_the_size_limit_is_shown_as_escaped_text() -> None:
    src = "word " * (sanitize.MAX_RENDER_CHARS // 5 + 1) + "\n<script>alert(1)</script>"
    out = render_markdown(src)
    assert "<script" not in out.lower()
    assert _plain(out) == src                  # nothing lost, nothing executable


def _plain(out: str) -> str:
    """The text a reader sees in a degraded rendering."""
    return unescape(re.sub(r"</?pre[^>]*>", "", out))


def test_a_realistically_deep_nested_list_keeps_the_text_after_it() -> None:
    """markdown-it drops what follows once it hits its nesting cap, so the cap must be
    well beyond anything a model writes (a list level costs two)."""
    doc = "".join("  " * i + "- item\n" for i in range(12)) + "\nTail paragraph.\n"
    out = render_markdown(doc)
    assert out.count("<ul>") == 12
    assert "Tail paragraph." in out


def test_a_long_reference_list_and_a_wide_table_render_as_markdown() -> None:
    refs = "".join(
        f"{i}. Author{i} A, Other B. Butyrate and tight junctions. J Gut {2000 + i % 25};{i}:{i * 3}-{i * 3 + 9}."
        f" [doi](https://doi.org/10.1000/{i})\n"
        for i in range(1, 101)
    )
    table = "| gene | fold | p |\n|---|---|---|\n" + "".join(f"| G{i} | {i / 10:.1f} | 0.0{i % 10} |\n" for i in range(60))
    assert len(refs) > 10_000
    out = render_markdown(refs + "\n" + table)
    assert out.count("<li>") == 100
    assert out.count("<tr>") == 61


def _stack_depth() -> int:
    n = 0
    frame: FrameType | None = sys._getframe()
    while frame is not None:
        n += 1
        frame = frame.f_back
    return n


def test_hostile_nesting_cannot_overflow_a_tight_stack() -> None:
    """Parsing recurses once per nesting level and the library stops at its cap, so the
    stack a render needs does not grow with the input: about 160 frames at the worst
    construct (nested links), however deep the text goes."""
    deep = {
        "list": "".join("    " * i + "- item\n" for i in range(400)),
        "quote": ">" * 400 + " item",
        "list in quote": "- > " * 400 + "item",
        "links": "[" * 400 + "item" + "](u)" * 400,
    }
    old = sys.getrecursionlimit()
    try:
        for name, src in deep.items():
            sys.setrecursionlimit(_stack_depth() + 300)
            out = render_markdown(src)
            assert isinstance(out, str), name
    finally:
        sys.setrecursionlimit(old)
    assert "item" in render_markdown(deep["list"])


def test_each_render_gets_its_own_renderer(monkeypatch: pytest.MonkeyPatch) -> None:
    """markdown-it builds its rule tables on a renderer's first use and that is not
    thread-safe: two threads making the first renders on a shared one can misrender
    or raise (seen: wrong text, IndexError in the emphasis rule). A renderer per call
    shares nothing."""
    built: list[object] = []
    real = sanitize.MarkdownIt

    def build(*args: object, **kwargs: object) -> object:
        renderer = real(*args, **kwargs)  # type: ignore[arg-type]
        built.append(renderer)
        return renderer

    monkeypatch.setattr(sanitize, "MarkdownIt", build)
    render_markdown("one")
    render_markdown("two")
    assert len(built) == 2
    assert built[0] is not built[1]


def test_concurrent_renders_do_not_interfere() -> None:
    """The UI renders from several threads. A tiny switch interval makes a thread switch
    land inside a render, which is how a shared renderer's first use went wrong."""
    docs = [
        f"# Doc {i}\n\n" + "".join(f"- item {i}.{j} **bold** [l](https://e.org/{j})\n" for j in range(30))
        + f"\n| a | b |\n|---|---|\n| {i} | {i * 2} |\n"
        for i in range(24)
    ]
    expected = [render_markdown(d) for d in docs]
    interval = sys.getswitchinterval()
    sys.setswitchinterval(1e-6)
    try:
        for _ in range(3):
            with ThreadPoolExecutor(max_workers=8) as pool:
                got = list(pool.map(render_markdown, docs * 4))
            assert got == expected * 4
    finally:
        sys.setswitchinterval(interval)


# --------------------------------------------------------------------------- #
# hostile text must not freeze the UI: the inputs that took python-markdown seconds

HALF = sanitize.MAX_RENDER_CHARS // 2

HOSTILE = {
    "backtick run": "`" * HALF,
    "bracket run": "[" * HALF,
    "unmatched openers": "[a" * (HALF // 2),
    "image openers": "![" * (HALF // 2),
    "reference definitions": "[a]: http://x\n" * (HALF // 14),
    "dense rules": "***\n" * (HALF // 4),
    "list marker chain": "- " * (HALF // 2) + "a",
    "list and quote chain": "+ >" * (HALF // 3) + "a",
    "quote chain": ">" * HALF + " a",
    "unclosed code fences in tiny blocks": "```py\n\n" * (HALF // 7),
    "escaped underscore chain": "__\\" * (HALF // 3),
    "unpairable emphasis": "*a_" * (HALF // 3),
    "emphasis run": "*" * HALF,
    "nested links": "[" * (HALF // 2) + "x" + "](u)" * (HALF // 8),
    "angle brackets": "<" * HALF,
    "open html tags": "<a " * (HALF // 3),
    "open comments": "<!--" * (HALF // 4),
    "open processing instructions": "<?" * (HALF // 2),
    "open cdata sections": "<![CDATA[" * (HALF // 9),
    "wide table": "|" + "a|" * (HALF // 2) + "\n|" + "-|" * (HALF // 2) + "\n",
    "deeply indented list": "".join("  " * i + "- x\n" for i in range(150)),
}


@pytest.mark.parametrize("name", HOSTILE)
def test_hostile_text_renders_in_bounded_time(name: str) -> None:
    src = HOSTILE[name] + "\n<script>alert(1)</script>"
    start = time.perf_counter()
    out = render_markdown(src)
    elapsed = time.perf_counter() - start
    assert elapsed < 5, f"{name}: {elapsed:.1f}s"
    assert "<script" not in out.lower()


# Unterminated openers of an inline HTML construct. Before markdown-it-py 4.3 each one
# scanned the rest of the text for its closer, so N openers in L characters cost N * L:
# seconds on 4.0 to 4.2 for these texts, tenths of a second on 4.3. They are larger than
# the corpus above, which cannot tell the two apart, so the size limit is lifted for them:
# what is timed is the parser.
UNTERMINATED_OPENERS = {
    "processing instructions": "<?" * 30_000,
    "comments": "<!--" * 15_000,
    "cdata sections": "<![CDATA[" * 3_000 + "a" * 60_000,
}


@pytest.mark.parametrize("name", UNTERMINATED_OPENERS)
def test_unterminated_html_openers_render_in_linear_time(
    name: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    src = UNTERMINATED_OPENERS[name]
    monkeypatch.setattr(sanitize, "MAX_RENDER_CHARS", 1_000_000)
    start = time.perf_counter()
    out = render_markdown(src)
    elapsed = time.perf_counter() - start
    installed = importlib.metadata.version("markdown-it-py")
    assert elapsed < 2, (
        f"{name}: {elapsed:.1f}s with markdown-it-py {installed}; pyproject.toml needs 4.3 or later"
    )
    assert "<?" not in out and "<!--" not in out


async def test_a_hostile_render_in_a_worker_thread_does_not_stall_the_event_loop() -> None:
    """The UI shares one event loop with the Supervisor and renders in a worker thread.
    A parser that holds the GIL for long stretches freezes both: python-markdown did,
    for 13 s, on 2,000 backticks. This one is plain Python and yields it."""
    src = HOSTILE["image openers"] + HOSTILE["unmatched openers"] + HOSTILE["nested links"]
    src = src[: sanitize.MAX_RENDER_CHARS]
    worst_lag = 0.0
    done = False

    async def ticker() -> None:
        nonlocal worst_lag
        while not done:
            before = time.perf_counter()
            await asyncio.sleep(0.01)
            worst_lag = max(worst_lag, time.perf_counter() - before - 0.01)

    watcher = asyncio.create_task(ticker())
    try:
        await asyncio.to_thread(render_markdown, src)
    finally:
        done = True
        await watcher

    assert worst_lag < 0.5, f"the event loop stalled for {worst_lag:.2f}s"
