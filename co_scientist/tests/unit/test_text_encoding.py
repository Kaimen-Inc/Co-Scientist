"""The package reads its own text files as UTF-8, whatever the machine's default encoding is.

`Path.read_text()` with no encoding decodes with the locale's: ASCII under `LC_ALL=C`, cp1252 on
Windows. The database schema holds an em dash, an eval fixture holds a Greek letter and a skill's
front matter can hold anything, so `init` stopped on the schema, a fixture could come out as
mojibake, and a skill's description lost its non-ASCII characters (`errors="ignore"`).
The default encoding is fixed when the interpreter starts, so the code runs in a child process.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

import co_scientist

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

data, skill = Path(sys.argv[1]), Path(sys.argv[2])
cfg = Config()
cfg.storage.data_dir = str(data)
data.mkdir(parents=True, exist_ok=True)
asyncio.run(db.init_db(cfg))                     # the schema and the migrations

fixtures = runner._iter_fixtures("generation")   # a packaged fixture with a non-ASCII character
assert fixtures, "no eval fixture was read"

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
    env = {
        "HOME": str(tmp_path / "home"),
        "PATH": os.environ.get("PATH", ""),
        "PYTHONPATH": str(Path(co_scientist.__file__).resolve().parent.parent),
        "LC_ALL": "C",
        "PYTHONUTF8": "0",
    }

    done = subprocess.run(
        [sys.executable, "-c", CHILD, str(tmp_path / "data"), str(skill)],
        env=env, capture_output=True, text=True, timeout=120,
    )

    if done.returncode == 3:
        pytest.skip("this platform reads text as UTF-8 even under LC_ALL=C")
    assert done.returncode == 0, done.stderr[-800:]
    assert "read as UTF-8" in done.stdout
