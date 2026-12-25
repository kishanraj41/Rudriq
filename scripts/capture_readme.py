"""Render README terminal captures from real offline CLI runs (requires Pillow)."""

from __future__ import annotations

import os
import subprocess
import sys
import textwrap
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
WIDTH = 1100
LINE_HEIGHT = 27
BACKGROUND = "#111926"
FOREGROUND = "#e6edf7"
PROMPT = "#8ee5ba"


def font(size: int) -> ImageFont.FreeTypeFont:
    for candidate in ("DejaVuSansMono.ttf", "consola.ttf", "Menlo.ttc"):
        try:
            return ImageFont.truetype(candidate, size)
        except OSError:
            continue
    raise SystemExit("Install DejaVu Sans Mono, Consolas, or Menlo to render the captures")


def terminal(
    title: str, blocks: list[tuple[str, str, int]], *, rows: int = 0
) -> Image.Image:
    face = font(17)
    columns = int((WIDTH - 72) / face.getlength("M"))
    lines: list[tuple[str, str]] = []
    for command, output, status in blocks:
        if lines:
            lines.append(("", FOREGROUND))
        lines += [
            (line, PROMPT)
            for line in textwrap.wrap(
                f"$ {command}", columns, subsequent_indent="  ", break_on_hyphens=False
            )
        ]
        for line in output.splitlines():
            lines.extend(
                (part, FOREGROUND)
                for part in (
                    textwrap.wrap(
                        line,
                        columns,
                        replace_whitespace=False,
                        subsequent_indent="    ",
                        break_on_hyphens=False,
                    )
                    or [""]
                )
            )
        if status:
            lines.append((f"  Exit status: {status}", "#ffac98"))

    image = Image.new("RGB", (WIDTH, 78 + max(rows, len(lines)) * LINE_HEIGHT), BACKGROUND)
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, 0, WIDTH, 43), fill="#1e2c40")
    for index, color in enumerate(("#ff847c", "#e7bb67", "#7ed3a4")):
        x = 25 + 18 * index
        draw.ellipse((x, 17, x + 9, 26), fill=color)
    draw.text((95, 13), title, font=font(15), fill="#c6d6ee")
    for i, (line, color) in enumerate(lines):
        draw.text((36, 58 + i * LINE_HEIGHT), line, font=face, fill=color)
    return image


def main() -> None:
    cli = Path(sys.executable).with_name("rudriq.exe" if os.name == "nt" else "rudriq")
    with TemporaryDirectory(prefix="rudriq-capture-") as directory:
        env = {**os.environ, "PYTHONUTF8": "1", "RUDRIQ_HOME": str(Path(directory) / "store")}

        def capture(*args: str, expected: int = 0) -> tuple[str, str, int]:
            result = subprocess.run(
                [str(cli), *args],
                cwd=directory,
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                encoding="utf-8",
                timeout=60,
            )
            if result.returncode != expected:
                raise SystemExit(result.stdout)
            return f"rudriq {' '.join(args)}", result.stdout.strip("\n"), result.returncode

        good = capture("demo", "vector-rag", "--fixed", "--output", "good.rq")
        bad = capture("demo", "vector-rag", "--output", "bad.rq")
        diff = capture("diff", "good.rq", "bad.rq")
        checks = [
            capture("check", "good.rq", "--require-source", "wetland-guide:excerpt-1"),
            capture("check", "bad.rq", "--forbid-source", "bus-schedule:excerpt-1", expected=1),
        ]
        replay = capture("replay", "bad.rq", "--target", "recommendation")

    output = ROOT / "docs" / "images"
    frames = [
        terminal("RudriQ   /   01   /   Record the baseline", [good], rows=11),
        terminal("RudriQ   /   02   /   Record the regression", [bad], rows=11),
        terminal("RudriQ   /   03   /   Compare prompt sources", [diff], rows=11),
        terminal("RudriQ   /   04   /   Check the source policy", checks, rows=11),
    ]
    frames[0].save(
        output / "retrieval-demo.gif",
        save_all=True,
        append_images=frames[1:],
        duration=[3500, 4000, 5000, 6000],
        loop=0,
    )
    terminal("RudriQ   /   Retrieval diff and CI checks", [diff, *checks]).save(
        output / "retrieval-checks.png", optimize=True
    )
    terminal("RudriQ   /   Offline trace replay", [replay]).save(
        output / "offline-replay.png", optimize=True
    )


if __name__ == "__main__":
    main()
