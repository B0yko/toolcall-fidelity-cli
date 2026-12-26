"""Statistics, the frozen prompt set and the confound gate."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from toolcall_fidelity import analysis, card, prompts, stats


def test_mcnemar_exact_known_values() -> None:
    assert stats.mcnemar_exact([True] * 5, [False] * 5).p_value == pytest.approx(0.0625)
    r = stats.mcnemar_exact([True, False, True, True], [False, True, True, False])
    assert (r.a_only, r.b_only) == (2, 1)
    assert r.p_value == pytest.approx(1.0)
    assert stats.mcnemar_exact([True, True], [True, True]).p_value == 1.0
    # 10 discordant, 9 to 1: two-sided exact p = 2 * (1 + 10) / 1024
    a = [True] * 9 + [False]
    b = [False] * 9 + [True]
    assert stats.mcnemar_exact(a, b).p_value == pytest.approx(22 / 1024)
    with pytest.raises(ValueError):
        stats.mcnemar_exact([True], [])


def test_bootstrap_is_seeded_and_brackets_the_mean() -> None:
    rows = [1.0] * 70 + [0.0] * 30
    mean = lambda xs: sum(xs) / len(xs)  # noqa: E731
    lo, hi = stats.bootstrap_ci(rows, mean)
    assert lo < 0.7 < hi
    assert (lo, hi) == stats.bootstrap_ci(rows, mean)
    assert stats.bootstrap_ci([1.0] * 10, mean) == (1.0, 1.0)


def test_builtin_prompt_set(pset: prompts.PromptSet) -> None:
    assert pset.name == "toolcall-fidelity-v1"
    assert 60 <= len(pset.prompts) <= 120
    cats = {p.category for p in pset.prompts}
    for needed in (
        "enum",
        "int_vs_string",
        "nested_object",
        "optional_fields",
        "parallel_calls",
        "no_call",
    ):
        assert needed in cats
    assert all(len(p.expected_calls) == 2 for p in pset.prompts if p.category == "parallel_calls")
    assert all(not p.expected_calls for p in pset.prompts if p.category == "no_call")
    assert prompts.validate(pset) == []


def test_prompt_set_hash_is_pinned(pset: prompts.PromptSet) -> None:
    """The committed pilot ran on this exact set; editing the set must make a new version."""
    manifest = json.loads(Path("data/2026-12-pilot/manifest.json").read_text())
    assert manifest["prompt_set"]["sha256"] == pset.sha256


def _copy_set(tmp_path: Path) -> Path:
    dst = tmp_path / "set"
    shutil.copytree(prompts.builtin_dir(), dst)
    return dst


def test_broken_sets_are_rejected(tmp_path: Path) -> None:
    d = _copy_set(tmp_path)
    lines = (d / "prompts.jsonl").read_text().splitlines()
    first = json.loads(lines[0])
    first["expect"]["calls"][0]["arguments"]["bogus_key"] = 1
    (d / "prompts.jsonl").write_text("\n".join([json.dumps(first), *lines[1:]]) + "\n")
    with pytest.raises(prompts.PromptSetError, match="arguments invalid"):
        prompts.load(d)
    (d / "prompts.jsonl").write_text("\n".join([lines[0], lines[0]]) + "\n")
    with pytest.raises(prompts.PromptSetError, match="duplicate id"):
        prompts.load(d)
    (d / "meta.json").unlink()
    with pytest.raises(prompts.PromptSetError, match="missing meta.json"):
        prompts.load(d)


FULL = {
    "weights": "w",
    "runtime": "llama.cpp b9000",
    "quantization": "Q8_0",
    "chat_template": "jinja",
    "tool_parser": "llama.cpp",
}


def _check(a: dict[str, str], b: dict[str, str]) -> dict[str, object]:
    return card.confound_check(card.compare_cards(a, b))


def test_headline_needs_exactly_one_known_difference() -> None:
    one = _check(FULL, FULL | {"quantization": "Q4_K_M"})
    assert one["headline_allowed"] and one["differing"] == ["quantization"]
    two = _check(FULL, FULL | {"quantization": "Q4_K_M", "runtime": "vllm"})
    assert not two["headline_allowed"] and "pilot only" in str(two["verdict"])
    unknown = _check(FULL, FULL | {"quantization": "Q4_K_M", "tool_parser": "unknown"})
    assert not unknown["headline_allowed"] and unknown["unknown"] == ["tool_parser"]
    missing = _check({"quantization": "a"}, {"quantization": "b"})
    assert not missing["headline_allowed"]
    same = _check(FULL, FULL)
    assert not same["headline_allowed"] and "no recorded difference" in str(same["verdict"])


def test_coarse_comparison_needs_no_values() -> None:
    """The check works on same/differs/unknown alone; declarations win over the cards."""
    declared = card.apply_overrides(
        {}, {f: "same" for f in card.CARD_FIELDS} | {"quantization": "differs"}
    )
    assert card.confound_check(declared)["headline_allowed"]
    over = card.apply_overrides(
        card.compare_cards(FULL, FULL | {"quantization": "Q4_K_M"}),
        {"tool_parser": "differs"},
        {"tool_parser": "two parser implementations"},
    )
    assert over["tool_parser"] == {"status": "differs", "note": "two parser implementations"}
    assert not card.confound_check(over)["headline_allowed"]
    with pytest.raises(card.CardError, match="status"):
        card.apply_overrides({}, {"weights": "maybe"})
    with pytest.raises(card.CardError, match="dimension"):
        card.apply_overrides({}, {"speed": "same"})


def test_manifest_comparison_wins_over_cards() -> None:
    manifest = {
        "builds": {"A": {"card": FULL}, "B": {"card": FULL}},
        "comparison": {"runtime": {"status": "differs"}},
    }
    comparison = card.comparison_of(manifest)
    assert comparison["runtime"]["status"] == "differs"
    assert comparison["weights"]["status"] == "unknown"  # not declared, not derived


def test_pilot_is_labelled_confounded() -> None:
    summary = analysis.load_run(Path("data/2026-12-pilot"))
    assert not summary.confound["headline_allowed"]
    assert set(summary.confound["differing"]) == set(card.CARD_FIELDS)
    assert summary.confound["unknown"] == []
    assert "edited variant" in summary.comparison["weights"]["note"]
    text = Path("data/2026-12-pilot/report.txt").read_text()
    assert "Agreement (pilot)" in text and "Tool-call fidelity" not in text


def test_pilot_sessions_respect_concurrency_and_cap() -> None:
    """Acceptance check 4 (limits part): every session ran at concurrency <= 2 under a cap of at
    most 1,000, and the run made at most that many attempts."""
    summary = analysis.load_run(Path("data/2026-12-pilot"))
    req = summary.requests
    assert len(req["sessions"]) == 2
    assert all(s["concurrency"] <= 2 and s["max_requests"] <= 1000 for s in req["sessions"])
    assert req["attempts"] == 516 <= min(s["max_requests"] for s in req["sessions"])


def test_shared_pilot_has_one_model_label_per_side() -> None:
    """The anonymized copy names each side by one label. That the underlying runs used exactly one
    served model id per side was checked on the private raw run before anonymization (build
    report); it cannot be re-derived from the shared copy."""
    summary = analysis.load_run(Path("data/2026-12-pilot"))
    assert summary.requests["served_models"] == {"A": ["build A"], "B": ["build B"]}
    runlog = [
        json.loads(x) for x in Path("data/2026-12-pilot/runlog.jsonl").read_text().splitlines()
    ]
    assert all(e["concurrency"] <= 2 for e in runlog if e["event"] == "start")
