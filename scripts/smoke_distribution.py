"""Verify an installed RudriQ distribution from outside the source tree."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

import rudriq


def main() -> None:
    if rudriq.__version__ != version("rudriq"):
        raise SystemExit("Package metadata and runtime versions disagree")
    if not Path(rudriq.__file__).resolve().is_relative_to(Path(sys.prefix).resolve()):
        raise SystemExit("Run this script in a fresh virtual environment with RudriQ installed")

    cli = Path(sys.executable).with_name("rudriq.exe" if os.name == "nt" else "rudriq")

    with TemporaryDirectory(prefix="rudriq-wheel-") as directory:
        env = {**os.environ, "PYTHONUTF8": "1", "RUDRIQ_HOME": str(Path(directory) / "store")}

        def run(*args: str, expected: int = 0) -> str:
            result = subprocess.run(
                [str(cli), *args],
                cwd=directory,
                env=env,
                capture_output=True,
                text=True,
                encoding="utf-8",
                timeout=60,
            )
            if result.returncode != expected:
                raise SystemExit(
                    f"{args}: expected exit {expected}, got {result.returncode}\n"
                    f"{result.stdout}{result.stderr}"
                )
            return result.stdout

        run("demo", "vector-rag", "--fixed", "--output", "good.rq")
        run("demo", "vector-rag", "--output", "bad.rq")
        diff = run("diff", "good.rq", "bad.rq")
        for source in ("wetland-guide:excerpt-1", "bus-schedule:excerpt-1"):
            if source not in diff:
                raise SystemExit(f"Distribution demo did not report {source}")
        run("replay", "bad.rq", "--target", "recommendation")
        catalog = Path(directory) / "sources.json"
        catalog.write_text(json.dumps([
            "wetland-guide:excerpt-1", "bus-schedule:excerpt-1", "restoration-notes:excerpt-2",
        ]), encoding="utf-8")
        rule = (
            "--require-source", "wetland-guide:excerpt-1",
            "--forbid-source", "bus-schedule:excerpt-1",
            "--source-catalog", "sources.json",
        )
        run("check", "good.rq", *rule)
        run("check", "bad.rq", *rule, expected=1)
        run("check", "good.rq", "--forbid-source", "bus-schedue:excerpt-1", expected=2)

    print(f"RudriQ {rudriq.__version__}: installed CLI, replay, diff, and CI checks passed")


if __name__ == "__main__":
    main()
