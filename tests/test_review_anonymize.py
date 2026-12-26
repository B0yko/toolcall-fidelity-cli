"""Regression tests for the anonymizer findings of the 2026-12-06 code review (#03, #04, #15).

The sanitizer tests below necessarily name the fields they remove (``system_fingerprint``,
``timings``): synthetic keys with fake values, which is what makes the sanitizer testable
(finding #15, accepted).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from toolcall_fidelity import analysis, render
from toolcall_fidelity import anonymize as anon_mod
from toolcall_fidelity.anonymize import AnonymizeError, anonymize
from toolcall_fidelity.cli import main

PILOT = Path("data/2026-12-pilot")
COMPARED = ("metrics", "diverging", "coverage")


def _named_copy(tmp_path: Path, model_a: str = "secret-model-a") -> Path:
    """The committed pilot with a private-looking model id and endpoint for build A."""
    src = tmp_path / "named"
    src.mkdir()
    manifest = json.loads((PILOT / "manifest.json").read_text())
    manifest["builds"]["A"]["model"] = model_a
    manifest["builds"]["A"]["base_url"] = "http://10.1.2.3:8000"
    (src / "manifest.json").write_text(json.dumps(manifest))
    records = [json.loads(x) for x in (PILOT / "responses.jsonl").read_text().splitlines()]
    for r in records:
        if r["build"] == "A":
            r["request"]["model"] = model_a
            r["response"]["model"] = model_a
    (src / "responses.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records))
    (src / "runlog.jsonl").write_bytes((PILOT / "runlog.jsonl").read_bytes())
    return src


def _numbers(run: Path) -> dict[str, Any]:
    js = json.loads(render.summary_json(analysis.load_run(run)))
    return {k: js[k] for k in COMPARED}


def _blob(d: Path) -> str:
    return "".join(p.read_text() for p in d.iterdir())


def test_anonymize_keeps_every_number_and_drops_the_ids(tmp_path: Path) -> None:
    src = _named_copy(tmp_path)
    stats = anonymize(src, tmp_path / "anon")
    assert stats["records"] == 516
    blob = _blob(tmp_path / "anon")
    assert "secret-model-a" not in blob and "10.1.2.3" not in blob
    assert _numbers(tmp_path / "anon") == _numbers(PILOT)


def test_r03_destination_must_be_new_or_empty_and_separate(tmp_path: Path) -> None:
    src = _named_copy(tmp_path)
    used = tmp_path / "used"
    used.mkdir()
    (used / "old-report.txt").write_text("from an earlier export")
    for dst in (used, src, src / "inner"):
        with pytest.raises(AnonymizeError):
            anonymize(src, dst)
    assert (used / "old-report.txt").read_text() == "from an earlier export"
    assert not (src / "inner").exists()
    empty = tmp_path / "empty"
    empty.mkdir()
    anonymize(src, empty)
    assert sorted(p.name for p in empty.iterdir()) == [
        "manifest.json",
        "responses.jsonl",
        "runlog.jsonl",
    ]
    assert not [p for p in tmp_path.iterdir() if p.name.startswith(".")]  # no staging left


def test_r03_artifacts_hold_allowlisted_fields_and_coarse_errors(tmp_path: Path) -> None:
    src = tmp_path / "raw"
    src.mkdir()
    manifest = json.loads((PILOT / "manifest.json").read_text())
    manifest.pop("comparison")
    manifest["builds"]["A"]["card"] = {"runtime": "Engine X 9.9", "quantization": "Q8_0"}
    manifest["builds"]["B"]["card"] = {"runtime": "Engine Y 1.2", "quantization": "Q8_0"}
    (src / "manifest.json").write_text(json.dumps(manifest))
    records = [json.loads(x) for x in (PILOT / "responses.jsonl").read_text().splitlines()]
    for r in records:
        r["elapsed_s"] = 1.25
        r["headers"] = {"x-backend": "rack-7"}
        r["response"]["timings"] = {"predicted_per_second": 61.4}
        r["response"]["metadata"] = {"weight_version": "default"}
        r["response"]["system_fingerprint"] = "fp-123"
        r["response"]["choices"][0]["message"]["reasoning_content"] = "private chain"
    first = records[0]
    failed = [
        first
        | {
            "status": 503,
            "error": "HTTP 503",
            "response": None,
            "error_body": "upstream rack-9 overloaded at 10.9.9.9",
        },
        first
        | {
            "status": 200,
            "error": None,
            "response": "a bare string",
            "error_body": ["list", "body"],
        },
        first
        | {
            "status": None,
            "error": "URLError: <urlopen error [Errno 61] host-x>",
            "response": None,
            "error_body": None,
        },
    ]
    (src / "responses.jsonl").write_text("".join(json.dumps(r) + "\n" for r in failed + records))
    (src / "runlog.jsonl").write_text(
        json.dumps(
            {
                "event": "start",
                "models": {"A": "secret-a"},
                "concurrency": 2,
                "max_requests": 1000,
                "session": 1,
            }
        )
        + "\n"
    )
    anonymize(src, tmp_path / "anon", notes={"runtime": "two engines"})
    blob = _blob(tmp_path / "anon")
    for s in (
        "Engine X",
        "Engine Y",
        "rack-7",
        "rack-9",
        "10.9.9.9",
        "host-x",
        "secret-a",
        "predicted_per_second",
        "weight_version",
        "fp-123",
        "elapsed_s",
        "private chain",
        "a bare string",
        "error_body",
        "headers",
    ):
        assert s not in blob, s
    out = [json.loads(x) for x in (tmp_path / "anon" / "responses.jsonl").read_text().splitlines()]
    assert [r["error"] for r in out[:3]] == ["http_503", "unusable_body", "connection"]
    assert all(r["response"] is None for r in out[:3])
    assert {k for r in out for k in r} <= {
        "prompt_id",
        "build",
        "rep",
        "status",
        "error",
        "request",
        "response",
        "attempt",
        "session",
    }
    manifest_out = json.loads((tmp_path / "anon" / "manifest.json").read_text())
    setup = manifest_out["setup"]
    assert setup["builds"] == {"A": {"label": "build A"}, "B": {"label": "build B"}}
    assert setup["comparison"]["runtime"] == {"status": "differs", "note": "two engines"}
    assert setup["comparison"]["quantization"] == {"status": "same"}
    assert _numbers(tmp_path / "anon") == _numbers(PILOT)


def test_r04_identifier_inside_the_payload_is_refused_not_rewritten(tmp_path: Path) -> None:
    """The reviewer's case: model alias ``standard`` is also a room type in the prompts."""
    src = _named_copy(tmp_path, model_a="standard")
    with pytest.raises(AnonymizeError, match="measured payload"):
        anonymize(src, tmp_path / "anon")
    assert not (tmp_path / "anon").exists()


def test_r04_card_value_inside_the_payload_is_refused(tmp_path: Path) -> None:
    src = _named_copy(tmp_path)
    manifest = json.loads((src / "manifest.json").read_text())
    manifest["builds"]["A"]["card"] = {"runtime": "Engine X 9.9"}
    (src / "manifest.json").write_text(json.dumps(manifest))
    text = (src / "responses.jsonl").read_text().replace("Calder Point", "Engine X 9.9")
    (src / "responses.jsonl").write_text(text)
    with pytest.raises(AnonymizeError, match="measured payload"):
        anonymize(src, tmp_path / "anon")


def test_r04_a_copy_that_changes_any_number_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    src = _named_copy(tmp_path)
    real = anon_mod._strip_response

    def lossy(resp: Any, label: str) -> Any:
        out = real(resp, label)
        if out is not None:
            out["choices"][0]["message"].pop("tool_calls", None)
        return out

    monkeypatch.setattr(anon_mod, "_strip_response", lossy)
    with pytest.raises(AnonymizeError, match="change the results"):
        anonymize(src, tmp_path / "anon")
    assert not (tmp_path / "anon").exists()
    assert not [p for p in tmp_path.iterdir() if p.name.startswith(".")]


def test_anonymize_cli_reports_refusals(tmp_path: Path) -> None:
    src = _named_copy(tmp_path, model_a="standard")
    with pytest.raises(SystemExit, match="measured payload"):
        main(["anonymize", str(src), str(tmp_path / "anon")])
