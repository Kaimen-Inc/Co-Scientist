"""The package reads its own text files as UTF-8, whatever the machine's default encoding is.

`Path.read_text()` with no encoding decodes with the locale's: ASCII under `LC_ALL=C`, cp1252 on
Windows. The database schema holds an em dash, a packaged eval fixture holds an em dash and an
arrow, and a skill's front matter can hold anything, so `init` stopped on the schema, a fixture
could come out as mojibake, and a skill's description lost its non-ASCII characters
(`errors="ignore"`).
The default encoding is fixed when the interpreter starts, so the code runs in a child process.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

import co_scientist
from co_scientist.tools.science_skills import parse_skill_md

CHILD = r"""
import asyncio
import locale
import sys
from pathlib import Path

if locale.getpreferredencoding(False).lower().replace("-", "") == "utf8":
    sys.exit(3)                                  # the premise does not hold on this machine

from co_scientist.config import Config
from co_scientist.evals import runner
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
