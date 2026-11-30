"""Smoke-test an installed copy of co-scientist.

CI builds the wheel, installs it into a clean virtualenv, and runs this file
with that virtualenv's Python from outside the checkout. It catches what the
unit tests cannot: files that exist in the repository but never reach the wheel
(the default config and the prompt templates once did not), and data written
into site-packages.
"""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
from pathlib import Path


def main() -> None:
    import co_scientist
    from co_scientist.config import DEFAULT_CONFIG, load_config
    from co_scientist.llm import prompts

    package = Path(co_scientist.__file__).resolve().parent
    assert {"site-packages", "dist-packages"} & set(package.parts), (
        f"this is not an installed copy: {package}"
    )

    assert DEFAULT_CONFIG.is_file(), f"default config missing from the install: {DEFAULT_CONFIG}"
    load_config()
    for key in prompts.TEMPLATES:
        assert prompts.render(key).strip(), f"prompt template renders empty: {key}"

    with tempfile.TemporaryDirectory() as home:
        env = {**os.environ, "HOME": home}
        cli = str(Path(sys.executable).parent / "co-scientist")
        for args in (["--help"], ["init"]):
            subprocess.run([cli, *args], check=True, env=env, cwd=home)
        db = Path(home) / ".co-scientist" / "data" / "co_scientist.db"
        assert db.is_file(), f"`init` did not create its database under the user directory: {db}"
        assert not (package.parent / "data").exists(), "data was written into site-packages"

    print(f"installed copy at {package} is complete")


if __name__ == "__main__":
    main()
