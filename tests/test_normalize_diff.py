"""Outcome parsing, canonical comparison and failure classes."""

from __future__ import annotations

import json
from typing import Any

import pytest

from toolcall_fidelity import diff, normalize
from toolcall_fidelity.normalize import Outcome


def resp(*calls: tuple[str, Any], content: str | None = None) -> dict[str, Any]:
    message: dict[str, Any] = {"role": "assistant", "content": content}
    if calls:
        message["tool_calls"] = [
            {
                "id": f"c{i}",
                "type": "function",
                "function": {"name": n, "arguments": a if isinstance(a, str) else json.dumps(a)},
            }
            for i, (n, a) in enumerate(calls)
        ]
    return {"choices": [{"message": message, "finish_reason": "tool_calls" if calls else "stop"}]}


def out(*calls: tuple[str, Any], content: str | None = None) -> Outcome:
    return normalize.from_response(resp(*calls, content=content))


def test_whitespace_and_key_order_do_not_matter() -> None:
    a = out(("book", '{"room": "Spree", "n": 7}'))
    b = out(("book", '{"n":7,"room":"Spree"}'))
    assert a.signature == b.signature
    assert diff.classify(a, b) is None


def test_exact_fractional_digits_survive_canonicalization() -> None:
    a = out(("f", '{"n": 1.00000000000000000000000000001}'))
    b = out(("f", '{"n": 1}'))
    assert not normalize.same_call(a, b)
    assert diff.classify(a, b) == diff.Divergence("value", ("f.n",))
    assert not normalize.matches_expected(a, ({"name": "f", "arguments": {"n": 1}},), ())


@pytest.mark.parametrize(
    ("constraint", "number"),
    [
        ({"type": "integer"}, "1.0000000000000001"),
        ({"type": "number", "maximum": 1}, "1.0000000000000001"),
        ({"type": "number", "multipleOf": 0.5}, "72.000000000000001"),
    ],
)
def test_schema_checks_the_recorded_decimal_not_a_rounded_float(
    constraint: dict[str, Any], number: str
) -> None:
    value = out(("f", '{"n": ' + number + "}"))
    offered = {"f": {"type": "object", "properties": {"n": constraint}}}
    assert not normalize.schema_valid(value, offered)


@pytest.mark.parametrize("number", ["1e5000", "1e-5000", "1e99999999999999999999999"])
def test_extreme_exponents_do_not_break_scoring(number: str) -> None:
    assert not out(("f", '{"n": ' + number + "}")).usable
    assert normalize.numeric_string(number) is None


@pytest.mark.parametrize(
    "bad",
    [
        resp(content='{"arguments": {}, "name": "cancel"}'),
        resp(content='{"parameters":{"order":1},"name":"cancel"}'),
        resp(("   ", "{}")),
        {"choices": [{"message": {"content": []}, "finish_reason": "stop"}]},
        {"choices": [{"message": {"content": {"foo": 1}}, "finish_reason": "stop"}]},
        {"choices": [{"message": {"content": "partial"}, "finish_reason": "content_filter"}]},
        {"choices": [{"message": {"content": "calling"}, "finish_reason": "tool_calls"}]},
    ],
)
def test_unusable_message_cannot_earn_agreement(bad: dict[str, Any]) -> None:
    o = normalize.from_response(bad)
    assert not o.usable
    assert not normalize.same_call(o, o)
    assert not normalize.matches_expected(o, (), ())


def test_float_overflow_in_response_envelope_is_not_infinity() -> None:
    with pytest.raises(normalize.StrictJSONError):
        normalize.strict_loads('{"n": 1e500}')


def test_integral_float_equals_integer() -> None:
    assert out(("f", {"n": 7})).signature == out(("f", {"n": 7.0})).signature


def test_parallel_call_order_does_not_matter() -> None:
    a = out(("w", {"zip": "02115"}), ("w", {"zip": "94110"}))
    b = out(("w", {"zip": "94110"}), ("w", {"zip": "02115"}))
    assert a.signature == b.signature


def test_arguments_given_as_object() -> None:
    o = normalize.from_response(
        {
            "choices": [
                {"message": {"tool_calls": [{"function": {"name": "f", "arguments": {"a": 1}}}]}}
            ]
        }
    )
    assert o.kind == "calls" and o.calls[0].arguments == {"a": 1}


@pytest.mark.parametrize(
    "text",
    [
        "<\uff5ctool\u2581calls\u2581begin\uff5c><\uff5ctool\u2581call\u2581begin\uff5c>f",
        '<tool_call>{"name": "f", "arguments": {}}</tool_call>',
        '[TOOL_CALLS] [{"name": "f"}]',
        'Sure: {"name": "book_room", "arguments": {"room": "Elbe"}}',
    ],
)
def test_leaked_calls_are_detected(text: str) -> None:
    assert out(content=text).kind == "leaked_call"


@pytest.mark.parametrize("preamble", ["", "I'll check.\n"])
def test_dsml_call_in_content_is_not_a_plain_answer(preamble: str) -> None:
    marker = "<\uff5cDSML\uff5c"
    block = f'{marker} calls>\n{marker} invoke name="lookup">\n</\uff5cDSML\uff5c invoke>\n'
    leaked = out(content=preamble + block + "</\uff5cDSML\uff5c calls>")
    answer = out(content="DSML calls are one way to encode a tool request.")
    assert answer.kind == "no_call"
    assert leaked.kind == "leaked_call"
    assert not normalize.matches_expected(leaked, (), ())
    assert not normalize.same_call(answer, leaked)


def test_kinds() -> None:
    assert out(content="Paris is the capital.").kind == "no_call"
    assert out(("f", "{not json")).kind == "malformed"
    assert out(("f", "[1, 2]")).kind == "malformed"
    assert normalize.from_response(None, "timeout").kind == "error"
    assert normalize.from_response({"choices": []}).kind == "error"
    assert out(("f", "")).kind == "malformed"  # empty arguments are not {}
    assert out(("f", "{}")).kind == "calls"


SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["zip", "n"],
    "properties": {
        "zip": {"type": "string", "pattern": "^[0-9]{5}$"},
        "n": {"type": "integer"},
        "note": {"type": "string"},
    },
}


def test_schema_valid() -> None:
    offered = {"f": SCHEMA}
    assert normalize.schema_valid(out(("f", {"zip": "02115", "n": 2})), offered)
    assert not normalize.schema_valid(out(("f", {"zip": 2115, "n": 2})), offered)
    assert not normalize.schema_valid(out(("f", {"zip": "02115", "n": "2"})), offered)
    assert not normalize.schema_valid(out(("g", {"zip": "02115", "n": 2})), offered)
    assert normalize.schema_valid(out(content="text"), offered)
    assert not normalize.schema_valid(out(content="<tool_call>"), offered)


def test_matches_expected_with_loose_keys() -> None:
    exp = ({"name": "f", "arguments": {"zip": "02115", "n": 2, "note": "anything"}},)
    good = out(("f", {"zip": "02115", "n": 2, "note": "other words"}))
    assert normalize.matches_expected(good, exp, ("note",))
    assert not normalize.matches_expected(good, exp, ())
    assert not normalize.matches_expected(
        out(("f", {"zip": "02115", "n": 2, "note": 5})), exp, ("note",)
    )
    assert normalize.matches_expected(out(content="hi"), (), ())
    assert not normalize.matches_expected(out(("f", {})), (), ())


@pytest.mark.parametrize(
    ("a", "b", "cls", "paths"),
    [
        (out(("f", {"n": 7})), out(("f", {"n": "7"})), "type_drift", ("f.n",)),
        (out(("f", {"z": "02115"})), out(("f", {"z": 2115})), "type_drift", ("f.z",)),
        (out(("f", {"z": "2115x"})), out(("f", {"z": 2115})), "value", ("f.z",)),
        (out(("f", {"ok": True})), out(("f", {"ok": "true"})), "type_drift", ("f.ok",)),
        (out(("f", {"x": 2.5})), out(("f", {"x": "2.50"})), "type_drift", ("f.x",)),
        (
            out(("f", {"o": {"p": [1, 2]}})),
            out(("f", {"o": {"p": [1, "2"]}})),
            "type_drift",
            ("f.o.p[1]",),
        ),
        (out(("f", {"a": 1})), out(("f", {"a": 1, "b": 2})), "key_set", ("f.b",)),
        (out(("f", {"a": 1})), out(("f", {"a": 2})), "value", ("f.a",)),
        (out(("f", {"a": [1]})), out(("f", {"a": [1, 1]})), "value", ("f.a",)),
        (out(("f", {})), out(("g", {})), "different_tool", ()),
        (out(("f", {})), out(("f", {}), ("f", {"a": 1})), "call_count", ()),
        (out(("f", {})), out(content="text"), "call_vs_no_call", ()),
        (out(("f", {})), out(content="<tool_call>"), "invalid_output", ()),
        (out(("f", {})), out(("f", "{oops")), "invalid_output", ()),
    ],
)
def test_failure_classes(a: Outcome, b: Outcome, cls: str, paths: tuple[str, ...]) -> None:
    d = diff.classify(a, b)
    assert d is not None
    assert d.failure_class == cls
    assert d.paths == paths
    rev = diff.classify(b, a)
    assert rev is not None and rev.failure_class == cls


def test_type_drift_outranks_value_and_key_set() -> None:
    a = out(("f", {"n": 7, "k": "x", "extra": 1}))
    b = out(("f", {"n": "7", "k": "y"}))
    d = diff.classify(a, b)
    assert d is not None and d.failure_class == "type_drift"


def test_errors_are_not_compared() -> None:
    with pytest.raises(ValueError):
        diff.classify(out(("f", {})), normalize.from_response(None, "boom"))


def test_free_text_keys_compare_by_presence_and_type() -> None:
    a = out(("t", {"ticket": {"body": "Router restarts often.", "priority": "normal"}}))
    b = out(("t", {"ticket": {"body": "Her router keeps rebooting.", "priority": "normal"}}))
    loose = ("ticket.body",)
    assert a.signature != b.signature
    assert normalize.mask_loose(a, loose).signature == normalize.mask_loose(b, loose).signature
    c = out(("t", {"ticket": {"priority": "normal"}}))
    d = diff.classify(normalize.mask_loose(a, loose), normalize.mask_loose(c, loose))
    assert d is not None and d.failure_class == "key_set"
    assert normalize.mask_loose(out(content="x"), loose).kind == "no_call"
