"""Smoke-test an installed copy of co-scientist.

CI builds the wheel, installs it into a clean virtualenv, and runs this file
with that virtualenv's Python from outside the checkout. It catches what the
unit tests cannot: files that exist in the repository but never reach the wheel
(the default config and the prompt templates once did not), and data written
into site-packages.

Besides the Python modules it needs, an install has to carry data files: the
default config, the prompt templates, the database migrations, the dashboard's
templates and stylesheet, and the eval fixtures. Each is read here by the code
that needs it, so a file left out of the wheel fails this script.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path


def run_cli(cli: str, args: list[str], *, home: str) -> str:
    """Run `co-scientist <args>` as a user would; return its stdout, or fail showing both streams."""
    proc = subprocess.run(
        [cli, *args], env={**os.environ, "HOME": home}, cwd=home,
        capture_output=True, text=True, encoding="utf-8", errors="replace", check=False,
    )
    assert proc.returncode == 0, (
        f"`co-scientist {' '.join(args)}` exited {proc.returncode}\n"
        f"--- stdout\n{proc.stdout}\n--- stderr\n{proc.stderr}"
    )
    return proc.stdout


def check_dashboard(data_dir: Path) -> None:
    """Serve the dashboard's pages from the install: its templates and stylesheet are not Python."""
    from fastapi.testclient import TestClient

    from co_scientist.config import load_config
    from co_scientist.web import app as web_app

    cfg = load_config()
    cfg.storage.data_dir = str(data_dir)
    # Creating the app mounts the static directory, which raises when it is missing.
    # The request guard answers only to the host the UI is served on, not to
    # TestClient's default "testserver".
    with TestClient(web_app.create_app(cfg), base_url="http://127.0.0.1:7878") as client:
        index = client.get("/")
        assert index.status_code == 200 and "Sessions" in index.text, (
            f"the index page did not render: {index.status_code}"
        )
        assets = re.findall(r'(?:href|src)="(/static/[^"]+)"', index.text)
        assert assets, "the index page links no static asset, so none was checked"
        for asset in assets:
            response = client.get(asset)
            assert response.status_code == 200 and response.content, (
                f"static asset missing from the install: {asset} ({response.status_code})"
            )

    # Every page the app can render, not just the index: they need no data to be found.
    source = Path(web_app.__file__).read_text(encoding="utf-8")
    for name in sorted(set(re.findall(r'"([\w./-]+\.html)"', source))):
        web_app.TEMPLATES.env.get_template(name)  # TemplateNotFound if it is not installed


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
        cli = str(Path(sys.executable).parent / "co-scientist")
        for args in (["--help"], ["init"]):
            run_cli(cli, args, home=home)
        db = Path(home) / ".co-scientist" / "data" / "co_scientist.db"
        assert db.is_file(), f"`init` did not create its database under the user directory: {db}"

        listing = run_cli(cli, ["tools", "list"], home=home)
        assert re.search(r"Tools \([1-9]\d*\)", listing), f"`tools list` found no tools:\n{listing}"

        # The cheapest eval: structural checks over the bundled fixtures, no model call.
        report = json.loads(run_cli(cli, ["eval", "ranking", "--offline"], home=home))
        assert report["agent"] == "ranking" and report["n_fixtures"] >= 1, (
            f"`eval` found no fixtures in the install: {report}"
        )

        check_dashboard(Path(home) / "dashboard-data")
        assert not (package.parent / "data").exists(), "data was written into site-packages"

    print(f"installed copy at {package} is complete")


if __name__ == "__main__":
    main()
