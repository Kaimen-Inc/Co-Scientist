"""HTML sanitizer for rendered markdown.

The UI accepts model-authored prose (hypotheses, reviews, final overview),
renders it via markdown-it-py, and injects the result with `| safe`. Without
sanitization a hostile excerpt (for example a prompt-injection payload pulled
from a PubMed abstract) could ship `<script>` or `<iframe>` straight to the
browser.

This module renders markdown then runs the HTML through a strict tag-allowlist
parser built on stdlib `html.parser`. It is intentionally narrow: no <img>
(would let a hostile excerpt phone home), no <a target=_blank> (tabnabbing
unless we also add rel=noopener), no <style>/<script>/<iframe>/<object>.

The output is always balanced: a start tag the text never closes is closed at the
end, and an end tag with nothing to close is dropped. The result is injected into
a page, and an unclosed <table> or <a> would swallow what comes after it.
"""

from __future__ import annotations

import re
from html import escape as html_escape
from html.parser import HTMLParser
from typing import Any

from markdown_it import MarkdownIt

from ..logging import get_logger

log = get_logger("web.sanitize")

# Conservative allowlist. Markdown-rendered output rarely needs more than this.
_ALLOWED_TAGS: dict[str, frozenset[str]] = {
    "p": frozenset(),
    "br": frozenset(),
    "hr": frozenset(),
    "h1": frozenset(),
    "h2": frozenset(),
    "h3": frozenset(),
    "h4": frozenset(),
    "h5": frozenset(),
    "h6": frozenset(),
    "strong": frozenset(),
    "em": frozenset(),
    "b": frozenset(),
    "i": frozenset(),
    "u": frozenset(),
    "code": frozenset(),
    "pre": frozenset(),
    "blockquote": frozenset(),
    "ul": frozenset(),
    "ol": frozenset({"start"}),
    "li": frozenset(),
    "table": frozenset(),
    "thead": frozenset(),
    "tbody": frozenset(),
    "tr": frozenset(),
    "th": frozenset({"align"}),
    "td": frozenset({"align"}),
    "a": frozenset({"href", "title"}),
    "span": frozenset(),
    "div": frozenset(),
    "sup": frozenset(),
    "sub": frozenset(),
}

_VOID_TAGS = {"br", "hr"}

_SAFE_URL_SCHEMES = {"http", "https", "mailto"}

# What a browser discards before it looks for a scheme (WHATWG URL parsing): tab
# and newlines anywhere, C0 controls and spaces at both ends.
_URL_NOISE = str.maketrans("", "", "\t\r\n")
_C0_AND_SPACE = "".join(map(chr, range(0x21)))
_SCHEME_RE = re.compile(r"([a-z][a-z0-9+.\-]*):", re.IGNORECASE)

# The only style we let through, and only as the `align` attribute it stands for.
_TEXT_ALIGN = re.compile(r"text-align:\s*(left|right|center);?")

# The number a list continues from, which markdown-it writes as `<ol start="2">` for a
# list that resumes after a paragraph. ASCII digits only: that is all a browser reads.
_LIST_START = re.compile(r"[0-9]{1,9}")


def _safe_href(value: str) -> str | None:
    """Return the URL as a browser will read it if it is http(s), mailto, or has
    no scheme (relative path, query, fragment); otherwise None.

    The URL is judged after the browser's own normalisation, so "JavaScript:",
    "java<TAB>script:" and "<0x01>javascript:" are not mistaken for relative
    links. Every other scheme (javascript, data, vbscript, file, blob, ...) is
    refused: an allowlist, not a blacklist.
    """
    url = value.translate(_URL_NOISE).strip(_C0_AND_SPACE)
    if not url:
        return None
    m = _SCHEME_RE.match(url)
    if m is None or m[1].lower() in _SAFE_URL_SCHEMES:
        return url
    return None


# Elements whose content is code, not prose: it goes with the tag. Any other tag the
# allowlist does not name loses only the tag and keeps its text, so a stray <iframe> or
# <meta> costs the reader nothing.
_RAW_TEXT_TAGS = frozenset({"script", "style"})


class _Sanitizer(HTMLParser):
    def __init__(self, *, raw_text: bool = True) -> None:
        super().__init__(convert_charrefs=False)
        # Whether <script> and <style> hold code, which goes with the tag (True), or are
        # ordinary unknown tags that lose only the tag (False). See `sanitize_html`.
        self._raw_text = raw_text
        # Set by `close()`: a <script> or <style> was opened and never closed.
        self.unterminated = False
        self._out: list[str] = []
        # Allowed tags written and not yet closed, innermost last, and how many of each
        # (so an end tag with nothing to close is found in constant time).
        self._open: list[str] = []
        self._open_count: dict[str, int] = {}
        # Inside <script> or <style>: everything is dropped up to its end tag.
        self._skipping: str | None = None

    def set_cdata_mode(self, elem: str, *args: Any, **kwargs: Any) -> None:
        # The parser calls this after a start tag to read the element's content as raw
        # text up to its end tag. Newer patch releases of Python do so for iframe, xmp,
        # noembed, noframes, plaintext, textarea and title as well as script and style,
        # and a stray one has no end tag: everything after it was read as text and
        # shown, escaped, with its markup. Only script and style are raw text here, as
        # on the older releases. The signature differs between releases, so pass on
        # whatever came.
        if self._raw_text and elem.lower() in _RAW_TEXT_TAGS:
            super().set_cdata_mode(elem, *args, **kwargs)

    def parse_marked_section(self, i: int, report: bool = True) -> int:
        # `<![` followed by a keyword the parser does not know, or by nothing. Older patch
        # releases of Python raise AssertionError for it, which made the page that rendered
        # the text answer 500; newer ones read it as a bogus comment, up to the next `>`,
        # and so does this. The sections they do know (CDATA, `<![if ...]>`) are left to them.
        try:
            return super().parse_marked_section(i, report)
        except AssertionError:
            return self.parse_bogus_comment(i, report)

    def _write_start(self, tag: str, attrs: list[tuple[str, str | None]]) -> bool:
        """Write `tag` if the allowlist permits it. True if an element was opened that
        needs closing."""
        if tag not in _ALLOWED_TAGS:
            return False  # dropped; what is inside it is kept
        out_attrs: list[str] = []
        allowed_attrs = _ALLOWED_TAGS[tag]
        for k, v in attrs:
            kl = k.lower()
            if kl.startswith("on"):  # event handlers
                continue
            if kl == "style" and tag in ("th", "td") and (m := _TEXT_ALIGN.fullmatch(v or "")):
                kl, v = "align", m[1]  # markdown-it writes a column's alignment as a style
            if kl not in allowed_attrs:
                continue
            if kl == "start" and (v is None or not _LIST_START.fullmatch(v)):
                continue
            if kl == "href":
                if v is None:
                    continue
                safe = _safe_href(v)
                if safe is None:
                    continue
                v = safe
            if v is None:
                out_attrs.append(f'{kl}=""')
            else:
                out_attrs.append(f'{kl}="{html_escape(v, quote=True)}"')
        if tag == "a" and not any(a.startswith("rel=") for a in out_attrs):
            out_attrs.append('rel="noopener noreferrer nofollow"')
        attr_str = (" " + " ".join(out_attrs)) if out_attrs else ""
        if tag in _VOID_TAGS:
            self._out.append(f"<{tag}{attr_str} />")
            return False
        self._out.append(f"<{tag}{attr_str}>")
        return True

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if self._skipping:
            return
        if self._raw_text and tag in _RAW_TEXT_TAGS:
            self._skipping = tag
        elif self._write_start(tag, attrs):
            self._open.append(tag)
            self._open_count[tag] = self._open_count.get(tag, 0) + 1

    def handle_startendtag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        # <br /> or <hr />; on any other tag the slash makes an empty element
        if self._skipping:
            return
        if self._raw_text and tag in _RAW_TEXT_TAGS:
            self._skipping = tag
        elif self._write_start(tag, attrs):
            self._out.append(f"</{tag}>")

    def handle_endtag(self, tag: str) -> None:
        if self._skipping:
            if tag == self._skipping:
                self._skipping = None
            return
        if not self._open_count.get(tag):
            return  # nothing open to close (also every end tag of a void or dropped tag)
        # Close what was left open inside it first, so the output nests.
        while (top := self._open.pop()) != tag:
            self._open_count[top] -= 1
            self._out.append(f"</{top}>")
        self._open_count[tag] -= 1
        self._out.append(f"</{tag}>")

    def handle_data(self, data: str) -> None:
        if self._skipping:
            return
        self._out.append(html_escape(data, quote=False))

    def handle_entityref(self, name: str) -> None:
        if self._skipping:
            return
        self._out.append(f"&{name};")

    def handle_charref(self, name: str) -> None:
        if self._skipping:
            return
        self._out.append(f"&#{name};")

    def close(self) -> None:
        super().close()
        self.unterminated = self._skipping is not None
        while self._open:  # whatever the text left open
            self._out.append(f"</{self._open.pop()}>")
        self._open_count.clear()

    def get_html(self) -> str:
        return "".join(self._out)


def sanitize_html(html: str) -> str:
    """Run a tag/attribute/scheme allowlist over `html`. Safe to inject as
    `| safe` in a Jinja2 template.

    A <script> or <style> that nothing closes would, as in a browser, take the rest of
    the text with it, and the reader would see none of it (a prompt-injected text could
    use that to hide its own remainder). So the text is read once more with both as
    ordinary unknown tags, dropped and the text around them kept. The second reading has
    no raw-text element, so it cannot end unterminated, and no tag of either kind is
    written by either."""
    s = _Sanitizer()
    s.feed(html)
    s.close()
    if s.unterminated:
        s = _Sanitizer(raw_text=False)
        s.feed(html)
        s.close()
    return s.get_html()


# Rendering time is linear in the text: the cost of a character is about the same from
# 25,000 to 200,000 characters. The worst construct measured, a chain of "![" openers, costs
# 10 to 25 microseconds a character depending on the machine and its load (2.4 s for 100,000
# characters on a busy laptop), with the event loop stalled for about 20 ms at a time.
# python-markdown, which this replaced, held the interpreter for 13 s on 2,000 backticks (the
# loop the UI shares with the Supervisor stood still) and spent 35 s of CPU on 20,000 "[".
# The one bound kept is on size: a longer text is shown as escaped plain text, readable but
# not rendered, and the page does not say why.
# 40,000 is far above anything seen: the longest of 570 outputs from local runs is 7,507
# characters. It is not a limit the models are held to, though. The final overview is asked
# for at 8,192 output tokens (about 35,000 characters), but an adaptive-thinking Anthropic
# model is given more room (`_enable_thinking` raises max_tokens to as much as 21,000 to
# pay for the thinking), and the CLI backends use the figure only to estimate cost. So a
# longer overview is possible, and would show as source text. Raising the limit is this one
# constant, at the per-character cost above.
MAX_RENDER_CHARS = 40_000

# Parsing recurses once per nesting level and the library stops at this depth, so the
# stack a render needs is bounded: about 160 frames at the worst construct (nested
# links). The preset's 20 is too low, it stops at nine list levels and drops the text
# after them (a list level costs two). 50 allows 24 and costs little more stack.
MAX_NESTING = 50


def _renderer() -> MarkdownIt:
    """CommonMark plus tables, which the evidence tables need.

    Raw HTML stays on so a model's <br> or <sup> works; the allowlist above is what
    makes the output safe. `html_block` is off: CommonMark starts an HTML block at a
    line that opens a comment, `<?`, `<![CDATA[`, a declaration, `<script` or `<style`
    and ends it only at the matching closer, so one unclosed opener swallowed the rest
    of the document. A tag on its own line is now just an inline tag in a paragraph.

    A new renderer for every call: markdown-it builds its rule tables on a renderer's
    first use, and that is not thread-safe. A shared one could misrender or raise
    (seen: wrong text, an IndexError in the emphasis rule) when two threads made its
    first renders. A renderer costs about 0.25 ms to build.
    """
    md = MarkdownIt("commonmark", {"html": True, "maxNesting": MAX_NESTING}).enable("table")
    return md.disable("html_block")


def _as_plain_text(text: str) -> str:
    return f'<pre style="white-space:pre-wrap">{html_escape(text, quote=False)}</pre>'


def render_markdown(text: str) -> str:
    """Render `text` as markdown, then sanitize the HTML output.

    Always returns a string safe to render via `| safe` in templates. Text longer
    than `MAX_RENDER_CHARS` is shown as escaped plain text instead. This is
    CPU-bound: async callers should run it in a worker thread.
    """
    if not text:
        return ""
    if len(text) > MAX_RENDER_CHARS:
        return _as_plain_text(text)
    try:
        return sanitize_html(_renderer().render(text))
    except Exception as e:
        # A release of Python's parser that raises on some input (3.12.8 and 3.13.3 did, on
        # a `<![` it could not read) must not turn the page into a 500: show the text as it
        # was written. The kind of failure is logged, never the text.
        log.warning("markdown_render_failed", error=type(e).__name__)
        return _as_plain_text(text)
