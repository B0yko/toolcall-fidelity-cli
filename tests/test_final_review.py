"""Regression tests for the final review of 2026-12-06 (F3-F6: README, CLI text, metadata)."""

from __future__ import annotations

import re
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

from toolcall_fidelity import __version__, render
from toolcall_fidelity.cli import main


def test_f3_readme_names_the_command_its_prompts_block_shows() -> None:
    readme = Path("README.md").read_text()
    before = readme[: readme.index("<!-- out:prompts -->")]
    label = before.rstrip().splitlines()[-2:]
    assert "`prompts` summarises" in " ".join(label)
    assert "`prompts --list` shows" not in readme
    script = Path("scripts/update_readme.py").read_text()
    assert '"prompts": ["prompts"]' in script


def test_f4_demo_footer_uses_the_from_source_command(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["demo"]) == 0
    out = capsys.readouterr().out
    assert "Full pilot: uv run toolcall-fidelity report data/2026-12-pilot" in out
    assert re.search(r"(?<!uv run )toolcall-fidelity report data/2026-12-pilot", out) is None


def test_f5_plurals_agree_with_the_number() -> None:
    assert render.plural(1, "prompt") == "1 prompt"
    assert render.plural(4, "prompt") == "4 prompts"
    assert render.plural(1, "prompt has", "prompts have") == "1 prompt has"
    assert render.plural(0, "identifying string") == "0 identifying strings"


def test_f5_demo_text_has_no_bad_plural_or_mid_word_cut(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["demo"]) == 0
    out = capsys.readouterr().out
    assert "1 prompts" not in out
    text_line = next(line for line in out.splitlines() if "(text)" in line)
    assert text_line.endswith("...") and not text_line.endswith(" ...")


def test_f5_preview_cuts_at_a_word() -> None:
    assert render.preview("short answer") == "short answer"
    long = "Three standard rooms can't accommodate eleven guests, that would be nearly four " * 3
    p = render.preview(long)
    assert p.endswith("...") and len(p) <= render.TEXT_PREVIEW + 3
    assert long.startswith(p[:-3])
    assert long[len(p) - 3] in " ,"  # the cut falls at a word boundary


def test_f5_anonymize_message_pluralises(tmp_path: Path) -> None:
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "toolcall_fidelity.cli",
            "anonymize",
            "data/2026-12-pilot",
            str(tmp_path / "anon"),
        ],
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr
    assert "516 records;" in proc.stdout
    assert re.search(r"\b1 identifying strings\b", proc.stdout) is None


def test_f6_release_date_matches_the_current_changelog_entry() -> None:
    cff = Path("CITATION.cff").read_text()
    dates = re.findall(r"^date-released: (\d{4}-\d{2}-\d{2})$", cff, re.MULTILINE)
    assert len(dates) == 1
    version = tomllib.loads(Path("pyproject.toml").read_text())["project"]["version"]
    assert f"version: {version}\n" in cff and version == __version__
    changelog = Path("CHANGELOG.md").read_text()
    assert changelog.split("## ", 1)[1].splitlines()[0] == f"{version} · {dates[0]}"
    assert "Changed before release" not in changelog
