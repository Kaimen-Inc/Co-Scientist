"""The package reads its own text files as UTF-8, whatever the machine's default encoding is.

`Path.read_text()` with no encoding decodes with the locale's: ASCII under `LC_ALL=C`, cp1252 on
Windows. The database schema holds an em dash, a packaged eval fixture holds an em dash and an
arrow, and a skill's front matter can hold anything, so `init` stopped on the schema, a fixture
could come out as mojibake, and a skill's description lost its non-ASCII characters
(`errors="ignore"`), and `doctor` took the status text of a CLI it could not decode for a CLI
that would not run.
The default encoding is fixed when the interpreter starts, so the code runs in a child process.
A scan of the source keeps a new read from coming back.
"""

from __future__ import annotations

import ast
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

import co_scientist
from co_scientist.config import ConfigError, load_config
from co_scientist.tools.science_skills import parse_skill_md

CHILD = r"""
import asyncio
import locale
import subprocess
import sys
from pathlib import Path

if locale.getpreferredencoding(False).lower().replace("-", "") == "utf8":
    sys.exit(3)                                  # the premise does not hold on this machine

from co_scientist.config import Config
from co_scientist.evals import runner
from co_scientist.llm.provider import _probe
from co_scientist.storage import db
from co_scientist.tools.science_skills import parse_skill_md

data, skill, own_fixtures = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
cfg = Config()
cfg.storage.data_dir = str(data)
data.mkdir(parents=True, exist_ok=True)
asyncio.run(db.init_db(cfg))                     # the schema and the migrations

assert runner._iter_fixtures("generation"), "no packaged eval fixture was read"
runner.FIXTURES_DIR = own_fixtures               # one that holds a character the test chose
(read,) = runner._iter_fixtures("generation")
assert read["note"] == "\u03b1-synuclein", read

meta = parse_skill_md(skill)
assert meta is not None and "\u03b1-synuclein" in meta.description, meta

# a CLI's status text: a program that prints an em dash as the UTF-8 bytes a real one writes
em_dash = "import sys; sys.stdout.buffer.write(bytes([0xE2, 0x80, 0x94]))"
code, text = _probe(subprocess, [sys.executable, "-c", em_dash])
assert (code, text) == (0, chr(0x2014)), ascii((code, text))
print("read as UTF-8")
"""


def test_packaged_and_skill_text_is_read_as_utf8_under_an_ascii_default_encoding(
    tmp_path: Path,
) -> None:
    skill = tmp_path / "skill"
    skill.mkdir()
    (skill / "SKILL.md").write_text(
        "---\nname: probe\ndescription: \u03b1-synuclein screen\n---\nBody\n", encoding="utf-8"
    )
    fixtures = tmp_path / "fixtures"
    fixtures.mkdir()
    (fixtures / "generation.jsonl").write_text(
        json.dumps({"note": "\u03b1-synuclein"}, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    env = {
        "HOME": str(tmp_path / "home"),
        "PATH": os.environ.get("PATH", ""),
        "PYTHONPATH": str(Path(co_scientist.__file__).resolve().parent.parent),
        "LC_ALL": "C",
        "PYTHONUTF8": "0",
    }
    if "SYSTEMROOT" in os.environ:                  # Windows cannot start Python without it
        env["SYSTEMROOT"] = os.environ["SYSTEMROOT"]

    done = subprocess.run(
        [sys.executable, "-c", CHILD, str(tmp_path / "data"), str(skill), str(fixtures)],
        env=env, capture_output=True, text=True, timeout=120,
    )

    if done.returncode == 3:
        pytest.skip("this platform reads text as UTF-8 even under LC_ALL=C")
    assert done.returncode == 0, done.stderr[-800:]
    assert "read as UTF-8" in done.stdout


def test_a_skill_saved_with_a_byte_order_mark_keeps_its_front_matter(tmp_path: Path) -> None:
    """Editors on Windows save UTF-8 with a BOM. It is a character, not whitespace, so the front
    matter pattern, which starts at the first character, did not match and the skill came out
    with no name of its own and a description of `---`."""
    (tmp_path / "SKILL.md").write_bytes(
        b"\xef\xbb\xbf---\nname: probe\ndescription: a screen\ntimeout_seconds: 7\n---\nBody\n"
    )

    meta = parse_skill_md(tmp_path)

    assert meta is not None
    assert (meta.name, meta.description, meta.timeout_seconds) == ("probe", "a screen", 7)


def test_a_config_file_saved_with_a_byte_order_mark_loads(tmp_path: Path) -> None:
    """tomllib does not skip a byte order mark: the same file with one stopped with `Invalid
    statement (at line 1, column 1)`, which says nothing about the mark."""
    mine = tmp_path / "mine.toml"
    mine.write_bytes(b"\xef\xbb\xbf[run]\nmax_ideas = 7\n")

    assert load_config(mine).run.max_ideas == 7


def test_a_config_byte_that_is_not_utf8_is_reported_where_it_is_in_the_file(
    tmp_path: Path,
) -> None:
    """The mark is three bytes of the file, so the offset of a bad byte after it counts them:
    `utf-8-sig` would skip the mark first and name the byte three places early."""
    mine = tmp_path / "mine.toml"
    mine.write_bytes(b"\xef\xbb\xbf[run]\nmax_ideas = \xff\n")

    with pytest.raises(ConfigError, match=r"mine\.toml: not valid UTF-8 \(.* at byte 21\)"):
        load_config(mine)


# --------------------------------------------------------------------------- #
# The next one: a scan of the source for text opened with the machine's default encoding.


def _arg(call: ast.Call, index: int, keyword: str) -> ast.expr | None:
    """The argument at `index`, or the keyword of that name."""
    for kw in call.keywords:
        if kw.arg == keyword:
            return kw.value
    return call.args[index] if len(call.args) > index else None


def _binary(mode: ast.expr | None) -> bool:
    return isinstance(mode, ast.Constant) and isinstance(mode.value, str) and "b" in mode.value


def _is_mode(node: ast.expr | None) -> bool:
    """A string literal that can only be a file mode, so `open("https://...")` is not one."""
    return (
        isinstance(node, ast.Constant)
        and isinstance(node.value, str)
        and set(node.value) <= set("rwxabt+")
    )


def _true(node: ast.expr | None) -> bool:
    return isinstance(node, ast.Constant) and node.value is True


def _default_encoding_lines(source: str) -> list[int]:
    """Lines that open a text file or a text pipe and name no encoding: `open`, `Path.open`,
    `read_text`, `write_text`, and `subprocess` with `text=True`."""
    lines = []
    for node in ast.walk(ast.parse(source)):
        if not isinstance(node, ast.Call) or any(kw.arg == "encoding" for kw in node.keywords):
            continue
        func = node.func
        name = func.id if isinstance(func, ast.Name) else getattr(func, "attr", "")
        if name == "open" and isinstance(func, ast.Name):          # open(file, mode)
            hit = not _binary(_arg(node, 1, "mode"))
        elif name == "open":                                        # path.open(mode)
            mode = _arg(node, 0, "mode")
            hit = (not node.args and mode is None) or (_is_mode(mode) and not _binary(mode))
        elif name == "read_text":                                   # Path's takes no data
            hit = not node.args
        elif name == "write_text":                                  # Path's takes just the data
            hit = len(node.args) == 1
        elif name in ("run", "Popen", "check_output", "check_call", "call"):
            hit = _true(_arg(node, 99, "text")) or _true(_arg(node, 99, "universal_newlines"))
        else:
            hit = False
        if hit:
            lines.append(node.lineno)
    return lines


@pytest.mark.parametrize(
    ("source", "flagged"),
    [
        ("open(p)", True),
        ('open(p, "w")', True),
        ("p.read_text()", True),
        ("p.write_text(x)", True),
        ("p.open()", True),
        ('p.open("a")', True),
        ("subprocess.run(a, text=True)", True),
        ("subprocess.Popen(a, universal_newlines=True)", True),
        ('subprocess.run(a, text=True, errors="replace")', True),
        ('open(p, encoding="utf-8")', False),
        ('open(p, "rb")', False),
        ('open(p, mode="wb")', False),
        ('p.read_text(encoding="utf-8")', False),
        ('p.write_text(x, encoding="utf-8")', False),
        ('p.open("rb")', False),
        ('p.open("a", encoding="utf-8")', False),
        ("webbrowser.open(url)", False),
        ('write_text(cfg, session_id, "final", "overview", ".md", text)', False),   # our own helper
        ('tarfile.open("x.tar")', False),
        ("subprocess.run(a, capture_output=True)", False),
        ('subprocess.run(a, text=True, encoding="utf-8")', False),
    ],
)
def test_the_scan_flags_a_text_open_with_no_encoding_and_nothing_else(
    source: str, flagged: bool
) -> None:
    assert bool(_default_encoding_lines(source)) is flagged


def _sources(root: Path) -> list[Path]:
    """The package's own files and the maintainer scripts under `root`, not its tests."""
    return [
        *(
            p
            for p in sorted((root / "co_scientist").rglob("*.py"))
            if "tests" not in p.relative_to(root).parts
        ),
        *sorted((root / "scripts").glob("*.py")),
    ]


def test_the_scan_reaches_the_package_whatever_the_checkout_is_called(tmp_path: Path) -> None:
    """The filter that leaves the tests out read the whole path, so a clone under a directory
    named `tests` (or a CI workspace of that name) dropped every package file, scanned only
    `scripts/`, and passed."""
    root = tmp_path / "tests" / "work"
    for rel in (
        "co_scientist/cli.py",
        "co_scientist/pkg/mod.py",
        "co_scientist/tests/unit/test_x.py",
        "scripts/tool.py",
    ):
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("", encoding="utf-8")

    assert [str(p.relative_to(root)) for p in _sources(root)] == [
        "co_scientist/cli.py",
        "co_scientist/pkg/mod.py",
        "scripts/tool.py",
    ]


def test_no_text_file_or_pipe_in_the_package_or_its_scripts_uses_the_default_encoding() -> None:
    """That default is ASCII under `LC_ALL=C PYTHONUTF8=0` and cp1252 on Windows, and an em dash
    or a Greek letter is not in either. Three reads of the package's own files and a maintainer's
    script had missed it; this keeps the next from coming back. Name `encoding="utf-8"`.

    It reads `open`, `Path.open`, `read_text`, `write_text` and a `subprocess` call in text mode.
    It does not see `io.open`, `os.fdopen`, `tempfile.NamedTemporaryFile("w")`,
    `io.TextIOWrapper`, a `subprocess` call that is in text mode through `errors=` alone or a
    `text=` held in a variable, or a `Path.open` mode held in a variable (a builtin `open` with
    one is flagged, whatever the mode proves to be). The package leaves the default encoding in
    none of them today, and `python -X warn_default_encoding -m pytest` names any that appears,
    at run time."""
    root = Path(co_scientist.__file__).resolve().parent.parent
    sources = _sources(root)
    assert root / "co_scientist" / "cli.py" in sources, "the scan did not reach the package"

    found = [
        f"{path.relative_to(root)}:{line}"
        for path in sources
        for line in _default_encoding_lines(path.read_text(encoding="utf-8"))
    ]

    assert not found, f'these name no encoding (add encoding="utf-8"): {", ".join(found)}'
