"""Regression tests at the persisted JSON and completion boundaries."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from toolcall_fidelity import normalize, runner


@pytest.mark.parametrize("reason", ["error", "abort", "cancelled", "timeout", "future_reason", 7])
@pytest.mark.parametrize("call", [True, False])
def test_interrupted_or_unknown_completion_is_not_an_outcome(reason: object, call: bool) -> None:
    message: dict[str, object] = {"content": "partial"}
    if call:
        message["tool_calls"] = [{"function": {"name": "lookup", "arguments": "{}"}}]
    choice = {"message": message, "finish_reason": reason}
    assert not normalize.from_response({"choices": [choice]}).usable


@pytest.mark.parametrize("arguments", ["null", "[]", '"broken"', '{"x":1,"x":2}'])
@pytest.mark.parametrize("key", ["arguments", "parameters"])
def test_malformed_call_shape_is_not_an_answer_in_either_order(arguments: str, key: str) -> None:
    fields = ['"name":"x"', f'"{key}":{arguments}']
    for order in (fields, fields[::-1]):
        content = "Result: {" + ",".join(order) + "}"
        response = {"choices": [{"message": {"content": content}, "finish_reason": "stop"}]}
        assert normalize.from_response(response).kind == "leaked_call"


@pytest.mark.parametrize(
    "invalid",
    [
        '"temperature":1.0,"temperature":0.0',
        '"temperature":1e-500',
        '"multipleOf":0.50000000000000001',
        '"x":Infinity',
        '"x":NaN',
    ],
)
def test_replay_does_not_round_a_different_request_into_the_record(
    tmp_path: Path, invalid: str
) -> None:
    path = tmp_path / "responses.jsonl"
    path.write_text('{"request":{' + invalid + "}}\n")
    with pytest.raises(ValueError):
        runner.read_jsonl(path)


@pytest.mark.parametrize("finish", ["stop", "tool_calls"])
def test_distinct_invalid_messages_do_not_form_a_spurious_majority(finish: str) -> None:
    def bad(content: object) -> str:
        choice = {"message": {"content": content}, "finish_reason": finish}
        outcome = normalize.from_response({"choices": [choice]})
        assert not outcome.usable
        return outcome.signature

    assert bad({"a": 1}) != bad({"a": 2})
    assert bad({"a": 1, "b": 2}) == bad({"b": 2, "a": 1})


def test_italic_numbers_are_still_handwritten() -> None:
    from scripts.update_readme import render

    with pytest.raises(SystemExit, match="outside"):
        render(Path("README.md").read_text() + "\nAgreement: _96%_.\n")


def test_native_floats_and_ordinary_json_reordering_still_round_trip(tmp_path: Path) -> None:
    path = tmp_path / "responses.jsonl"
    original = {"request": {"when": 1.234567890123456, "temperature": 0.1, "other": 5e-324}}
    path.write_text(json.dumps(original, sort_keys=True) + "\n")
    assert runner.read_jsonl(path) == [original]
    assert not normalize.looks_like_leaked_call('{"name": "Mel", "city": "London"}')
