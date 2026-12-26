"""Regenerate command outputs in the project and prompt-set READMEs, or check them.

Blocks between ``<!-- out:NAME -->`` and ``<!-- /out:NAME -->`` hold the real output of:
  claim  -> toolcall-fidelity report data/2026-12-pilot --claim (quoted, not fenced)
  demo   -> toolcall-fidelity demo
  pilot  -> toolcall-fidelity report data/2026-12-pilot
  prompts-> toolcall-fidelity prompts

Usage: uv run python scripts/update_readme.py [--check]
"""

from __future__ import annotations

import contextlib
import io
import os
import re
import sys
from pathlib import Path

from toolcall_fidelity.cli import main as cli

ROOT = Path(__file__).resolve().parent.parent
COMMANDS = {
    "claim": ["report", "data/2026-12-pilot", "--claim"],
    "demo": ["demo"],
    "pilot": ["report", "data/2026-12-pilot"],
    "prompts": ["prompts"],
}

READMES = {
    Path("README.md"): tuple(COMMANDS),
    Path("src/toolcall_fidelity/data/prompts/v1/README.md"): ("prompts",),
}
BLOCKS = {
    name: re.compile(rf"(<!-- out:{name} -->\n)(.*?)(<!-- /out:{name} -->)", re.S)
    for name in COMMANDS
}
# These digits identify commands, links, ordered steps, prompts, versions and dates.
# Measured quantities belong in the generated blocks, never a second copy in prose.
METADATA = re.compile(
    r"^```bash\n.*?^```$|https?://\S+|^\d+\. |`[a-z_]+-\d{3}`"
    r"|\b(?:Apache-|Python |V|arXiv:)\d+\.\d+\b|\b\d{4}-\d{2}-(?:\d{2}|pilot)\b",
    re.M | re.S,
)


def output(argv: list[str]) -> str:
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        cli(argv)
    return buf.getvalue()


def render(readme: str, names: tuple[str, ...] = tuple(COMMANDS)) -> str:
    prose = readme
    for name in names:
        prose, count = BLOCKS[name].subn("", prose)
        if count != 1:
            raise SystemExit(f"README.md needs exactly one out:{name} block")
    for line in METADATA.sub("", prose).splitlines():
        if re.search(r"(?<![A-Za-z0-9])\d", line):
            raise SystemExit(f"README.md: number outside generated output: {line.strip()}")

    for name in names:
        pattern = BLOCKS[name]
        text = output(COMMANDS[name])
        block = f"> {text}" if name == "claim" else "```text\n" + text + "```\n"
        readme = pattern.sub(lambda m, b=block: m.group(1) + b + m.group(3), readme)
    return readme


def main() -> int:
    os.chdir(ROOT)
    for path, names in READMES.items():
        current = path.read_bytes().decode("utf-8")
        fresh = render(current.replace("\r\n", "\n"), names)
        if "--check" in sys.argv:
            if fresh != current:
                print(f"{path} is stale: run scripts/update_readme.py", file=sys.stderr)
                return 1
            print(f"{path} command outputs are current")
        else:
            path.write_bytes(fresh.encode("utf-8"))
            print(f"{path} updated")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
