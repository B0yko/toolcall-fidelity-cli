"""CLI commands, the committed results and the README outputs."""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

import pytest

from toolcall_fidelity import runner
from toolcall_fidelity.cli import main

PILOT = Path("data/2026-12-pilot")


def test_demo_runs_offline_and_fast(capsys: pytest.CaptureFixture[str]) -> None:
    start = time.perf_counter()
    assert main(["demo"]) == 0
    assert time.perf_counter() - start < 10
    text = capsys.readouterr().out
    assert "recorded fixture, 20 prompts" in text
    assert "noise floor" in text
    assert "Diverging pair:" in text or "No diverging pair" in text


def test_demo_json(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["demo", "--json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["metrics"]["prompts"] == 20


def test_committed_pilot_report_reproduces_byte_for_byte() -> None:
    assert main(["report", str(PILOT), "--check"]) == 0


def test_report_check_flags_stale_files(tmp_path: Path) -> None:
    run = tmp_path / "run"
    run.mkdir()
    for f in ("manifest.json", "responses.jsonl"):
        (run / f).write_bytes((PILOT / f).read_bytes())
    assert main(["report", str(run), "--check"]) == 1
    assert main(["report", str(run), "--write"]) == 0
    assert main(["report", str(run), "--check"]) == 0


def test_claim_flag_does_not_skip_check(tmp_path: Path) -> None:
    for f in ("manifest.json", "responses.jsonl"):
        (tmp_path / f).write_bytes((PILOT / f).read_bytes())
    assert main(["report", str(tmp_path), "--check", "--claim"]) == 1


@pytest.mark.parametrize("filename", ["report.txt", "summary.json"])
def test_check_compares_bytes_not_normalized_newlines(tmp_path: Path, filename: str) -> None:
    for f in ("manifest.json", "responses.jsonl", "report.txt", "summary.json", "runlog.jsonl"):
        (tmp_path / f).write_bytes((PILOT / f).read_bytes())
    path = tmp_path / filename
    path.write_bytes(path.read_bytes().replace(b"\n", b"\r\n"))
    assert main(["report", str(tmp_path), "--check"]) == 1


def test_report_on_a_non_run_fails(tmp_path: Path) -> None:
    with pytest.raises(SystemExit, match="no manifest.json"):
        main(["report", str(tmp_path)])


def test_readme_outputs_are_current() -> None:
    proc = subprocess.run(
        [sys.executable, "scripts/update_readme.py", "--check"], capture_output=True, text=True
    )
    assert proc.returncode == 0, proc.stderr


@pytest.mark.parametrize("copy", ["74 of 97 prompts", "589 outputs", "90.0%", "Gap -1.2 pp"])
def test_readme_generator_rejects_handwritten_results(copy: str) -> None:
    from scripts.update_readme import render

    with pytest.raises(SystemExit, match="outside"):
        render(Path("README.md").read_text() + f"\nStale result: {copy}.\n")


def test_fixture_is_the_documented_slice_of_the_pilot(tmp_path: Path) -> None:
    proc = subprocess.run(
        [sys.executable, "scripts/make_fixture.py", str(PILOT), str(tmp_path / "fx")],
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr
    shipped = Path("src/toolcall_fidelity/data/fixture")
    for f in ("manifest.json", "responses.jsonl"):
        assert (tmp_path / "fx" / f).read_text() == (shipped / f).read_text()


def test_prompt_set_readme_quotes_the_generated_summary(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["prompts"]) == 0
    summary = capsys.readouterr().out
    doc = Path("src/toolcall_fidelity/data/prompts/v1/README.md").read_text()
    assert f"<!-- out:prompts -->\n```text\n{summary}```\n<!-- /out:prompts -->" in doc


def test_prompts_command(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["prompts", "--list"]) == 0
    out = capsys.readouterr().out
    assert "toolcall-fidelity-v1" in out and "enum-001" in out


@pytest.mark.parametrize(
    ("flag", "value"),
    [
        ("--only", ""),
        ("--only", " , ,"),
        ("--extra-body", "{"),
        ("--extra-body", '{"stop": NaN}'),
        ("--extra-body", '{"n": 1, "n": 2}'),
    ],
)
def test_invalid_run_arguments_stop_before_dispatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, flag: str, value: str
) -> None:
    def no_dispatch(*args: object, **kwargs: object) -> None:
        pytest.fail(f"unexpected run: prompt_ids={kwargs['prompt_ids']}")

    monkeypatch.setattr(runner, "run", no_dispatch)
    with pytest.raises(SystemExit, match=flag):
        main(
            [
                "run",
                "--a",
                "https://example.invalid",
                "--b",
                "https://example.invalid",
                "--model-a",
                "alpha",
                "--model-b",
                "beta",
                "--out",
                str(tmp_path),
                flag,
                value,
            ]
        )


def test_run_rejects_bad_extra_body(tmp_path: Path) -> None:
    with pytest.raises(SystemExit):
        main(
            [
                "run",
                "--a",
                "http://127.0.0.1:9",
                "--b",
                "http://127.0.0.1:9",
                "--model-a",
                "a",
                "--model-b",
                "b",
                "--out",
                str(tmp_path),
                "--extra-body",
                "[1]",
            ]
        )
