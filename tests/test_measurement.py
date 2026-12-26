"""Counterexamples at the request, replay and headline boundaries. No network transport."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from toolcall_fidelity import analysis, anonymize, card, prompts, render, runner

from .conftest import completion


def _capture(
    directory: Path,
    pset: prompts.PromptSet,
    *,
    repeats: int = 2,
    prompts_count: int = 1,
    extra_body: dict[str, Any] | None = None,
    rotate_model: bool = False,
    content: str | None = None,
) -> None:
    builds = {k: runner.Build(f"side {k}", "https://example.invalid", f"alias-{k}") for k in "AB"}
    settings = runner.Settings(repeats=repeats, extra_body=extra_body or {})
    seen: list[str] = []

    def reply(
        _url: str, _headers: dict[str, str], body: bytes, _timeout: float
    ) -> tuple[int, dict[str, str], bytes]:
        model = json.loads(body)["model"]
        served = "replacement" if rotate_model and model in seen else model
        seen.append(model)
        calls = [] if model == "alias-A" else list(pset.prompts[0].expected_calls)
        return 200, {}, json.dumps(completion(served, calls, content=content)).encode()

    runner.run(
        pset,
        builds,
        directory,
        settings,
        prompt_ids=[p.id for p in pset.prompts[:prompts_count]],
        compare=dict.fromkeys(card.CARD_FIELDS, "same") | {"quantization": "differs"},
        transport=reply,
    )


@pytest.mark.parametrize(
    "field",
    ["model", "messages", "tools", "tool_choice", "stream", "seed", "temperature", "max_tokens"],
)
def test_extra_body_cannot_replace_the_experiment(
    tmp_path: Path, pset: prompts.PromptSet, field: str
) -> None:
    with pytest.raises(runner.RunError, match=field):
        _capture(tmp_path, pset, extra_body={field: "replacement"})
    assert not (tmp_path / "attempts.jsonl").exists()


@pytest.mark.parametrize("resume", [False, True])
def test_manifest_edit_is_not_accepted_by_report_or_resume(
    tmp_path: Path, pset: prompts.PromptSet, resume: bool
) -> None:
    _capture(tmp_path, pset)
    path = tmp_path / "manifest.json"
    manifest = json.loads(path.read_text())
    manifest["setup"]["comparison"]["runtime"]["status"] = "differs"
    path.write_text(json.dumps(manifest))
    if resume:
        with pytest.raises(runner.RunError, match="fingerprint"):
            _capture(tmp_path, pset)
    else:
        with pytest.raises(analysis.AnalysisError, match="fingerprint"):
            analysis.load_run(tmp_path, pset)


@pytest.mark.parametrize("field", ["model", "messages", "tools", "temperature"])
def test_report_checks_recorded_requests_not_only_the_prompt_set_hash(
    tmp_path: Path, pset: prompts.PromptSet, field: str
) -> None:
    _capture(tmp_path, pset)
    path = tmp_path / "responses.jsonl"
    records = runner.read_jsonl(path)
    records[1]["request"][field] = "different"
    path.write_text("".join(json.dumps(r) + "\n" for r in records))
    with pytest.raises(analysis.AnalysisError, match="request"):
        analysis.load_run(tmp_path, pset)


@pytest.mark.parametrize("rotate", [False, True])
def test_explicit_served_model_header_survives_as_a_guard_not_an_identifier(
    tmp_path: Path, pset: prompts.PromptSet, rotate: bool
) -> None:
    src, dst = tmp_path / "run", tmp_path / "copy"
    _capture(src, pset, prompts_count=2)
    path = src / "responses.jsonl"
    rows = runner.read_jsonl(path)
    for i, row in enumerate(rows):
        suffix = "-new" if rotate and row["build"] == "B" and row["rep"] == 2 else ""
        row["headers"] = {
            "x-served-model": "internal-deployment-" + row["build"] + suffix,
            "x-request-id": f"individual-request-{i}",
        }
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    anonymize.anonymize(src, dst, pset=pset)
    for directory in (src, dst):
        assert analysis.load_run(directory, pset).confound["headline_allowed"] is not rotate
    assert all("internal-deployment" not in file.read_text() for file in dst.iterdir())


@pytest.mark.parametrize("export", [False, True])
def test_switching_model_mid_run_withholds_headline_even_after_export(
    tmp_path: Path, pset: prompts.PromptSet, export: bool
) -> None:
    src, dst = tmp_path / "run", tmp_path / "copy"
    _capture(src, pset, rotate_model=True, prompts_count=2)
    if export:
        anonymize.anonymize(src, dst, pset=pset)
        assert all("replacement" not in f.read_text() for f in dst.iterdir())
    s = analysis.load_run(dst if export else src, pset)
    assert not s.confound["headline_allowed"]
    assert "served model" in s.confound["verdict"]
    assert "no headline" in render.claim(s)


def test_journal_only_attempt_is_incomplete_not_unattempted(
    tmp_path: Path, pset: prompts.PromptSet
) -> None:
    _capture(tmp_path, pset, prompts_count=2)
    # Model a crash after the first reservation, before the first response was logged.
    log = tmp_path / "attempts.jsonl"
    log.write_text(log.read_text().splitlines()[0] + "\n")
    (tmp_path / "responses.jsonl").write_text("")
    s = analysis.load_run(tmp_path, pset)
    assert s.requests["attempts"] == s.requests["uncertain"] == 1
    assert s.coverage["incomplete_ids"] == [pset.prompts[0].id]
    assert s.coverage["not_attempted_ids"] == [pset.prompts[1].id]
    assert s.metrics["complete"] == 0 and not s.confound["headline_allowed"]


def test_standalone_claim_discloses_incomplete_coverage(
    tmp_path: Path, pset: prompts.PromptSet
) -> None:
    _capture(tmp_path, pset, prompts_count=3)
    records = runner.read_jsonl(tmp_path / "responses.jsonl")
    # Keep only the first two prompts' replies.
    (tmp_path / "responses.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records[:8]))
    s = analysis.load_run(tmp_path, pset)
    assert not s.confound["headline_allowed"]
    assert "2 of 3 planned prompts complete" in render.claim(s)


def test_one_prompt_cannot_support_a_prompt_bootstrap(
    tmp_path: Path, pset: prompts.PromptSet
) -> None:
    _capture(tmp_path, pset)
    s = analysis.load_run(tmp_path, pset)
    assert s.metrics["pairwise"]["gap"] == -1
    assert s.metrics["pairwise"]["beyond_noise"] is None
    assert s.metrics["pairwise"]["gap_ci"] is None
    assert s.metrics["agreement"]["ci"] is None
    assert s.metrics["matches_expected"]["b_minus_a_ci"] is None
    assert "no noise test" in render.claim(s)
    assert "divergence detected" not in render.report(s)


def test_exact_zero_gap_does_not_trigger_a_negative_ci(
    tmp_path: Path, pset: prompts.PromptSet
) -> None:
    _capture(tmp_path, pset, repeats=6, prompts_count=2)
    path = tmp_path / "responses.jsonl"
    records = runner.read_jsonl(path)
    for rec in records:
        # Per prompt, across = 12/36, within A = 7/15 and B = 3/15. Gap exactly zero.
        values = {"A": "bbcccc", "B": "aabbcc"}
        arg = values[rec["build"]][rec["rep"] - 1]
        call = {"name": "f", "arguments": {"option": arg}}
        rec["response"] = completion(rec["request"]["model"], [call])
    path.write_text("".join(json.dumps(r) + "\n" for r in records))
    s = analysis.load_run(tmp_path, pset)
    row = s.complete[0]
    assert row.cross_pairwise == 12 / 36
    assert row.within_pairwise(row.raw_a) == 7 / 15
    assert row.within_pairwise(row.raw_b) == 3 / 15
    pw = s.metrics["pairwise"]
    assert pw["beyond_noise"] is False, (pw, render.claim(s))
    assert pw["gap"] == 0 and pw["gap_ci"] == [0, 0]


def test_small_exact_p_is_not_reported_as_zero(tmp_path: Path, pset: prompts.PromptSet) -> None:
    _capture(tmp_path, pset, repeats=1, prompts_count=30)
    s = analysis.load_run(tmp_path, pset)
    # The mock always calls the first prompt's tool on B, even when it isn't offered.
    mc = s.metrics["schema_valid"]["mcnemar"]
    assert mc["p"] == 2 ** (1 - mc["a_only"]) < 0.0000005
    assert "p=0.000" not in render.report(s)
    published = json.loads(render.summary_json(s))
    assert published["metrics"]["schema_valid"]["mcnemar"]["p"] == mc["p"]


def test_unicode_line_separators_round_trip_in_response_jsonl(
    tmp_path: Path, pset: prompts.PromptSet
) -> None:
    text = "a\u2028b\u2029c\u0085d"
    _capture(tmp_path, pset, content=text)
    s = analysis.load_run(tmp_path, pset)
    assert s.complete[0].modal_a.detail == text


@pytest.mark.parametrize("as_key", [False, True])
@pytest.mark.parametrize("alternate_escapes", [False, True])
def test_export_checks_decoded_nested_call_arguments(
    tmp_path: Path, pset: prompts.PromptSet, as_key: bool, alternate_escapes: bool
) -> None:
    src, dst = tmp_path / "run", tmp_path / "copy"
    _capture(src, pset)
    path = src / "responses.jsonl"
    rows = runner.read_jsonl(path)
    message = next(r["response"]["choices"][0]["message"] for r in rows if r["build"] == "B")
    marker = 'word "quoted"'
    pair = {marker: "other"} if as_key else {"body": marker}
    args = json.dumps({"ticket": [pair]})
    if alternate_escapes:
        args = args.replace("word", r"\u0077ord")
    message["tool_calls"][0]["function"]["arguments"] = args
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    original = path.read_bytes()
    with pytest.raises(anonymize.AnonymizeError, match="identifying"):
        anonymize.anonymize(src, dst, pset=pset, scrub=(marker,))
    assert not dst.exists()
    assert path.read_bytes() == original
    anonymize.anonymize(src, dst, pset=pset, scrub=(marker + " suffix",))
    assert (dst / "responses.jsonl").exists()


@pytest.mark.parametrize("identifier", ['word "quoted"', "build A"])
def test_explicit_scrub_cannot_be_hidden_by_json_escaping_or_labels(
    tmp_path: Path, pset: prompts.PromptSet, identifier: str
) -> None:
    src, dst = tmp_path / "run", tmp_path / "copy"
    _capture(src, pset, content=identifier)
    with pytest.raises(anonymize.AnonymizeError, match="identifying"):
        anonymize.anonymize(src, dst, pset=pset, scrub=(identifier,))
    assert not dst.exists()
