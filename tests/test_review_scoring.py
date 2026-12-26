"""Regression tests for the scoring findings of the 2026-12-06 code review (#05-#08, #12)."""

from __future__ import annotations

import json
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest

from toolcall_fidelity import analysis, diff, normalize, prompts, render, runner

from .conftest import MockState, completion


def out(
    *calls: tuple[str, Any],
    content: str | None = None,
    finish: str | None = None,
    raw: dict[str, Any] | None = None,
) -> normalize.Outcome:
    if raw is not None:
        return normalize.from_response(raw)
    cs = [{"name": n, "arguments": a} for n, a in calls]
    return normalize.from_response(completion("m", cs, content=content, finish=finish))


# ------------------------------------------------------------------------------ #06 invalid output


def test_r06_different_leaked_calls_do_not_agree() -> None:
    a = out(content='<tool_call>{"name": "book", "arguments": {"room": "Elbe"}}</tool_call>')
    b = out(content='<tool_call>{"name": "cancel", "arguments": {"order_id": "7"}}</tool_call>')
    assert a.kind == b.kind == "leaked_call"
    assert [c.name for c in a.calls] == ["book"] and a.calls[0].arguments == {"room": "Elbe"}
    assert a.signature != b.signature
    d = diff.classify(a, b)
    assert d is not None and d.failure_class == "invalid_output"


def test_r06_identical_unusable_outputs_are_not_agreement() -> None:
    a = out(content='<tool_call>{"name": "book", "arguments": {}}</tool_call>')
    assert a.signature == a.signature and not normalize.same_call(a, a)
    d = diff.classify(a, a)
    assert d is not None and d.failure_class == "invalid_output"


def test_r06_empty_arguments_are_not_an_empty_object() -> None:
    empty, obj = out(("f", "")), out(("f", "{}"))
    assert (empty.kind, obj.kind) == ("malformed", "calls")
    assert not normalize.same_call(empty, obj)
    missing = out(raw={"choices": [{"message": {"tool_calls": [{"function": {"name": "f"}}]}}]})
    assert missing.kind == "malformed" and missing.signature != empty.signature


def test_r06_truncated_and_empty_messages_are_not_answers() -> None:
    truncated = out(content="", finish="length")
    cut_call = out(("f", '{"a": 1}'), finish="length")
    empty = out(content="   ", finish="stop")
    answer = out(content="Paris.", finish="stop")
    assert (truncated.kind, cut_call.kind, empty.kind) == ("truncated", "truncated", "empty")
    for bad in (truncated, cut_call, empty):
        assert not normalize.same_call(bad, answer)
        assert not normalize.schema_valid(bad, {"f": {"type": "object"}})


@pytest.mark.parametrize(
    "raw",
    [
        {"choices": [None]},
        {"choices": "x"},
        {"choices": [{"message": None}]},
        {"choices": [{"message": {"tool_calls": [None]}}]},
        {"choices": [{"message": {"tool_calls": [{"function": None}]}}]},
        {"choices": [{"message": {"tool_calls": {"function": {}}}}]},
        {"choices": [{"message": {"tool_calls": [{"function": {"name": 5, "arguments": "{}"}}]}}]},
        [],
        "text",
    ],
)
def test_r06_bad_shapes_are_scored_not_crashes(raw: Any) -> None:
    o = normalize.from_response(raw)
    assert o.kind in ("error", "malformed")
    assert not o.usable


# ------------------------------------------------------------------------------ #07 mask once


TICKET = {"name": "t", "arguments": {"ticket": {"body": "words", "priority": "normal"}}}


def test_r07_free_text_keeps_its_json_type() -> None:
    numeric = out(("t", {"ticket": {"body": 42, "priority": "normal"}}))
    text = out(("t", {"ticket": {"body": "other words", "priority": "normal"}}))
    loose = ("ticket.body",)
    assert normalize.matches_expected(text, (TICKET,), loose)
    assert not normalize.matches_expected(numeric, (TICKET,), loose)
    d = diff.classify(numeric, text, loose)
    assert d is not None and (d.failure_class, d.paths) == ("type_drift", ("t.ticket.body",))


def test_r07_wrong_type_free_text_fails_at_report_level(
    tmp_path: Path, pset: prompts.PromptSet, mock_server: tuple[str, MockState]
) -> None:
    url, state = mock_server
    target = next(p for p in pset.prompts if "ticket.body" in p.loose_keys)

    def numeric_body(body: dict[str, Any], h: dict[str, str]) -> tuple[int, dict[str, str], bytes]:
        calls = [json.loads(json.dumps(c)) for c in state.prompt_of(body).expected_calls]
        calls[0]["arguments"]["ticket"]["body"] = 12345
        return 200, {}, json.dumps(completion(body["model"], calls)).encode()

    state.script["numeric"] = numeric_body
    builds = {
        "A": runner.Build("build A", url, "clean"),
        "B": runner.Build("build B", url, "numeric"),
    }
    runner.run(pset, builds, tmp_path / "run", runner.Settings(repeats=1), prompt_ids=[target.id])
    s = analysis.load_run(tmp_path / "run", pset)
    m = s.metrics
    assert m["matches_expected"]["A"] == 1.0 and m["matches_expected"]["B"] == 0.0
    assert m["schema_valid"]["B"] == 0.0  # the schema wants a string body
    assert s.complete[0].divergence == diff.Divergence(
        "type_drift", ("create_support_ticket.ticket.body",)
    )


# ------------------------------------------------------------------------------ #08 alignment


def test_r08_parallel_calls_align_by_cancellation_first() -> None:
    a = out(("f", {"x": 1}), ("f", {"x": 2}))
    b = out(("f", {"x": 1}), ("f", {"x": "2"}))
    assert diff.classify(a, b) == diff.Divergence("type_drift", ("f.x",))


def test_r08_minimum_difference_pairs_the_rest() -> None:
    a = out(("f", {"x": 1, "y": "a"}), ("f", {"x": 2, "y": "b"}))
    b = out(("f", {"x": 2, "y": "b", "z": 1}), ("f", {"x": 1, "y": "a", "z": 1}))
    d = diff.classify(a, b)
    assert d == diff.Divergence("key_set", ("f.z", "f.z"))


def test_r08_ties_are_reported_as_ambiguous() -> None:
    a = out(("f", {"x": 1, "y": 1}), ("f", {"x": 2, "y": 2}))
    b = out(("f", {"x": 1, "y": 2}), ("f", {"x": 2, "y": 1}))
    d = diff.classify(a, b)
    assert d == diff.Divergence("ambiguous_alignment", (), ambiguous=True)


def test_r08_pure_reordering_agrees() -> None:
    a = out(("f", {"x": 1}), ("g", {}), ("f", {"x": 2}))
    b = out(("f", {"x": 2}), ("f", {"x": 1}), ("g", {}))
    assert diff.classify(a, b) is None


# ------------------------------------------------------------------------------ #12 numbers


@pytest.mark.parametrize(
    ("x", "y", "equal"),
    [
        ("9007199254740992", "9007199254740992.0", True),
        ("1.0000000000000001", "1", False),
        ("1", "1.0", True),
        ("1e2", "100", True),
        ("0.1", "0.10", True),
        ("123456789012345678901234567890", "123456789012345678901234567891", False),
    ],
)
def test_r12_numbers_compare_exactly(x: str, y: str, equal: bool) -> None:
    a, b = out(("f", f'{{"n": {x}}}')), out(("f", f'{{"n": {y}}}'))
    assert a.kind == b.kind == "calls"
    assert normalize.same_call(a, b) is equal


def test_r12_numeric_strings_drift_by_value() -> None:
    d = diff.classify(out(("f", {"n": "1e0"})), out(("f", {"n": 1})))
    assert d == diff.Divergence("type_drift", ("f.n",))
    d = diff.classify(out(("f", {"n": "0x1"})), out(("f", {"n": 1})))
    assert d == diff.Divergence("value", ("f.n",))


@pytest.mark.parametrize(
    "args", ['{"n": NaN}', '{"n": Infinity}', '{"n": -Infinity}', '{"n": 1, "n": 2}']
)
def test_r12_non_json_numbers_and_duplicate_keys_are_malformed(args: str) -> None:
    assert out(("f", args)).kind == "malformed"


def test_r12_exact_numbers_reach_schema_validation_and_display() -> None:
    o = out(("f", '{"price": 19.99, "n": 3.0}'))
    assert o.calls[0].arguments["price"] == Decimal("19.99")
    assert normalize.schema_valid(
        o,
        {
            "f": {
                "type": "object",
                "properties": {"price": {"type": "number"}, "n": {"type": "integer"}},
            }
        },
    )
    assert normalize.matches_expected(
        o, ({"name": "f", "arguments": {"price": 19.99, "n": 3}},), ()
    )


# ------------------------------------------------------------------------------ #05 wording


def test_r05_claim_is_generated_from_the_data() -> None:
    s = analysis.load_run(Path("data/2026-12-pilot"))
    assert render.claim(s) == (
        "Pilot (confounded, no headline): same modal outcome on 85/86 prompts with designated "
        "free-text fields masked (84/86 on exact arguments); paired gap CI -3.5 to +0.8 pp: "
        "no excess divergence detected, not equivalence."
    )
    readme = Path("README.md").read_text()
    assert render.claim(s) in readme
    assert "makes exactly build A's tool call" not in readme
    assert "within noise" not in readme.replace("within-build", "")
