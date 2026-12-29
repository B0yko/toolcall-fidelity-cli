"""Production checks for custom prompt sets and resumable request accounting."""

from __future__ import annotations

import json
import shutil
import signal
from pathlib import Path
from typing import Any

import pytest

from toolcall_fidelity import analysis, cli, prompts, runner

from .test_measurement import _capture


@pytest.fixture
def custom(tmp_path: Path) -> Path:
    return shutil.copytree(prompts.builtin_dir(), tmp_path / "custom")


@pytest.mark.parametrize(
    ("file", "text"),
    [
        ("meta.json", "null"),
        ("meta.json", '{"name":"v","name":"wrong","version":"1","system_prompt":"x"}'),
        ("toolbox.json", '{"tools":[{"function":null}]}'),
        ("prompts.jsonl", " \n"),
        ("prompts.jsonl", '{"id":"one","id":"two"}'),
        ("prompts.jsonl", '{"weight":NaN}'),
        ("prompts.jsonl", '{"weight":1.0000000000000001}'),
    ],
)
def test_invalid_files_name_the_source(custom: Path, file: str, text: str) -> None:
    (custom / file).write_text(text)
    with pytest.raises(prompts.PromptSetError, match=file):
        prompts.load(custom)


@pytest.mark.parametrize(
    "value", [{"messages": [1]}, {"expect": {"calls": [None]}}, {"tools": ["a", "a"]}]
)
def test_bad_row_has_line_number(custom: Path, value: dict[str, Any]) -> None:
    path = custom / "prompts.jsonl"
    row = json.loads(path.read_text().splitlines()[0])
    path.write_text("\n" + json.dumps({**row, **value}))
    with pytest.raises(SystemExit, match="prompts.jsonl:2"):
        cli.main(["prompts", "--prompts", str(custom)])


@pytest.mark.parametrize("params", [{"$ref": "https://example.invalid/x"}, {"type": 42}])
def test_unusable_schemas_rejected_before_requests(custom: Path, params: dict[str, Any]) -> None:
    path = custom / "toolbox.json"
    data = json.loads(path.read_text())
    data["tools"][0]["function"]["parameters"] = params
    path.write_text(json.dumps(data))
    with pytest.raises(prompts.PromptSetError, match="toolbox.json"):
        prompts.load(custom)


def test_machine_outputs(pset: prompts.PromptSet, capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["prompts", "--json", "--list"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["prompts"] == len(data["items"]) == sum(data["categories"].values())
    assert data["sha256"] == pset.sha256
    assert cli.main(["report", "data/2026-12-pilot", "--check", "--json"]) == 0
    assert json.loads(capsys.readouterr().out) == {"current": True, "stale": []}


@pytest.mark.parametrize(
    "args",
    [
        ["--timeout", "nan"],
        ["--timeout", "inf"],
        ["--timeout", "0"],
        ["--max-tokens", "0"],
        ["--card-a", "weights=a", "weights=b"],
        ["--a", "file:///tmp/no"],
        ["--a", "https://user:dummy@example.invalid"],
        ["--a", "http://host:99999"],
    ],
)
def test_bad_run_cannot_create_files_or_dispatch(tmp_path: Path, args: list[str]) -> None:
    target = tmp_path / "run"
    previous = signal.getsignal(signal.SIGTERM)
    with pytest.raises(SystemExit):
        cli.main(
            [
                "run",
                "--a",
                "https://example.invalid",
                "--model-a",
                "a",
                "--b",
                "https://example.invalid",
                "--model-b",
                "b",
                "--out",
                str(target),
                *args,
            ]
        )
    assert not target.exists()
    assert signal.getsignal(signal.SIGTERM) == previous


@pytest.mark.parametrize("corrupt", ["drop", "duplicate", "mismatch", "bool", "missing"])
def test_corrupt_accounting_blocks_resume_and_report(
    tmp_path: Path, pset: prompts.PromptSet, corrupt: str
) -> None:
    _capture(tmp_path, pset)
    log = tmp_path / "attempts.jsonl"
    attempts = runner.read_jsonl(log)
    if corrupt == "drop":
        attempts.pop()
    elif corrupt == "missing":
        attempts.clear()
    elif corrupt == "duplicate":
        attempts.append(attempts[0])
    elif corrupt == "mismatch":
        attempts[0]["build"] = "B"
    else:
        attempts[0]["attempt"] = True
    log.write_text("".join(json.dumps(a) + "\n" for a in attempts))
    with pytest.raises(analysis.AnalysisError, match="jsonl"):
        analysis.load_run(tmp_path, pset)
    with pytest.raises(runner.RunError, match="jsonl"):
        _capture(tmp_path, pset)


@pytest.mark.parametrize("filename", ["attempts.jsonl", "responses.jsonl", "runlog.jsonl"])
def test_resume_cannot_join_a_new_record_to_an_unterminated_line(
    tmp_path: Path, pset: prompts.PromptSet, filename: str
) -> None:
    _capture(tmp_path, pset)
    file = tmp_path / filename
    data = file.read_bytes().rstrip(b"\n")
    file.write_bytes(data)
    with pytest.raises(runner.RunError, match="missing final newline"):
        _capture(tmp_path, pset)
    assert file.read_bytes() == data


def test_run_json_and_signal_restoration(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    previous = signal.getsignal(signal.SIGTERM)
    monkeypatch.setattr(runner, "run", lambda *a, **k: runner.RunResult(1, 3, 5, "cap"))
    assert (
        cli.main(
            [
                "run",
                "--a",
                "https://example.invalid",
                "--model-a",
                "a",
                "--b",
                "https://example.invalid",
                "--model-b",
                "b",
                "--out",
                str(tmp_path),
                "--json",
            ]
        )
        == 2
    )
    assert json.loads(capsys.readouterr().out) == {
        "sent": 1,
        "total_requests": 3,
        "remaining": 5,
        "stop_reason": "cap",
    }
    assert signal.getsignal(signal.SIGTERM) == previous


def test_reverse_response_order_is_valid(tmp_path: Path, pset: prompts.PromptSet) -> None:
    _capture(tmp_path, pset)
    path = tmp_path / "responses.jsonl"
    path.write_text("\n".join(reversed(path.read_text().splitlines())) + "\n")
    assert analysis.load_run(tmp_path, pset).requests["uncertain"] == 0


def test_report_cannot_overwrite_source_through_link(
    tmp_path: Path, pset: prompts.PromptSet
) -> None:
    _capture(tmp_path, pset)
    path = tmp_path / "responses.jsonl"
    before = path.read_bytes()
    (tmp_path / "summary.json").symlink_to(path)
    with pytest.raises(SystemExit, match="symlink"):
        cli.main(["report", str(tmp_path), "--write"])
    assert path.read_bytes() == before and not (tmp_path / "report.txt").exists()
