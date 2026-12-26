"""Every statement in the README's reading of the pilot, checked against the committed data."""

from __future__ import annotations

from pathlib import Path

import pytest

from toolcall_fidelity import analysis, diff


@pytest.fixture(scope="module")
def pilot() -> analysis.Summary:
    return analysis.load_run(Path("data/2026-12-pilot"))


def test_85_of_86_masked_84_exact_and_no_excess_divergence_detected(
    pilot: analysis.Summary,
) -> None:
    m = pilot.metrics
    assert (m["complete"], sum(r.agree for r in pilot.complete)) == (86, 85)
    assert sum(r.agree_exact for r in pilot.complete) == 84
    exact_only_misses = [r.prompt.id for r in pilot.complete if r.agree and not r.agree_exact]
    assert exact_only_misses == ["int_vs_string-003"]  # a reworded ticket body
    assert m["agreement"]["free_text_prompts"] == 4
    assert m["pairwise"]["beyond_noise"] is False
    lo, hi = m["pairwise"]["gap_ci"]
    assert lo < 0 < hi  # the CI includes zero: no excess divergence detected, not equivalence


def test_every_raw_output_is_valid_and_usable(pilot: analysis.Summary) -> None:
    """All 516 outputs, not only the modal ones: schema-valid, and only calls or plain text."""
    outs = [(r, o) for r in pilot.complete for o in r.raw_a + r.raw_b]
    assert len(outs) == 516
    assert all(r.valid(o) for r, o in outs)
    assert {o.kind for _, o in outs} == {"calls", "no_call"}


def test_no_cross_build_pair_of_repeats_differs_by_type_drift(pilot: analysis.Summary) -> None:
    """Every A repeat against every B repeat (774 pairs), not only the modal pair."""
    classes = {
        d.failure_class
        for r in pilot.complete
        for x in r.raw_a
        for y in r.raw_b
        if (d := diff.classify(x, y, r.prompt.loose_keys)) is not None
    }
    assert "type_drift" not in classes and "invalid_output" not in classes


def test_the_one_divergence(pilot: analysis.Summary) -> None:
    diverging = [r for r in pilot.complete if not r.agree]
    assert [r.prompt.id for r in diverging] == ["int_vs_string-006"]
    r = diverging[0]
    assert r.divergence is not None and r.divergence.failure_class == "call_vs_no_call"
    assert all(o.kind == "calls" and o.calls[0].name == "book_hotel" for o in r.raw_a)
    assert r.correct(r.modal_a)
    assert all(o.kind == "no_call" and "eleven guests" in o.detail for o in r.raw_b)


def test_repeat_noise_on_one_prompt_in_both_builds(pilot: analysis.Summary) -> None:
    noisy = {
        (r.prompt.id, side)
        for r in pilot.complete
        for side, outs in (("A", r.raw_a), ("B", r.raw_b))
        if not r.all_agree(outs)
    }
    assert noisy == {("multi_turn-001", "A"), ("multi_turn-001", "B")}
    r = next(r for r in pilot.complete if r.prompt.id == "multi_turn-001")
    assert not r.eq(r.raw_a[0], r.raw_b[0])  # the first repeat alone would disagree
    for outs in (r.raw_a, r.raw_b):
        with_refund = [o for o in outs if "refund_method" in o.calls[0].arguments]
        assert len(with_refund) == 1  # the optional field on 1 of 3 repeats


def test_both_builds_add_the_same_optional_default(pilot: analysis.Summary) -> None:
    r = next(r for r in pilot.complete if r.prompt.id == "tool_selection-003")
    assert r.agree and not r.correct(r.modal_a) and not r.correct(r.modal_b)
    assert r.modal_a.calls[0].arguments["include_hourly"] is False
