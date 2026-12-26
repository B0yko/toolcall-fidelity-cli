"""Turn one raw chat-completions response into a comparable outcome.

Kinds of outcome; only the first two are **usable**:

- ``calls``: one or more structured tool calls, each with a non-empty name and arguments that
  parse (strictly, see below) as a JSON object;
- ``no_call``: a non-empty plain-text answer that ended normally;
- ``leaked_call``: no structured tool call, but the text carries one (a tool-parser miss); the
  leaked name and arguments are kept when they can be read, so two different leaks differ;
- ``malformed``: a structured tool call that is unusable: arguments missing, empty, not JSON, not
  an object, with duplicate keys or NaN/Infinity, a missing name, or a badly shaped call item;
- ``truncated``: generation stopped on the token limit or a content filter;
- ``empty``: no tool call and no text;
- ``error``: no usable response envelope (transport or HTTP error, non-JSON body, no choice).

An unusable outcome never counts as agreeing with anything, not even with an identical one
(``same_call``). Agreement compares signatures: the kind plus the calls as canonical JSON, with keys
sorted, no whitespace, numbers in one exact decimal form (``1``, ``1.0`` and ``1e0`` are the same
number, ``1.0000000000000001`` is not ``1``), parallel calls sorted, and free-text fields
(a prompt's ``loose_keys``) replaced by their JSON type.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation
from fractions import Fraction
from typing import Any

from jsonschema import Draft202012Validator, FormatChecker

KINDS = ("calls", "no_call", "leaked_call", "malformed", "truncated", "empty", "error")
USABLE = ("calls", "no_call")
INVALID = ("leaked_call", "malformed", "truncated", "empty")

# Markers that show a tool call was emitted as text instead of being parsed out:
# DeepSeek, Hermes/Qwen, Llama 3.x, Mistral and generic JSON styles.
_LEAK_PATTERNS = (
    re.compile(r"<\uff5cDSML\uff5c\s*(?:(?:function_)?calls\s*>|invoke\b)"),
    re.compile(r"<\uff5ctool[\u2581_ ]?calls?[\u2581_ ]?begin\uff5c>"),
    re.compile(r"<\|?tool_calls?(_begin|_section_begin)?\|?>"),
    re.compile(r"<tool_call>"),
    re.compile(r"\[TOOL_CALLS\]"),
    re.compile(r"<\|python_tag\|>"),
    re.compile(r"\{\s*\"name\"\s*:\s*\"[A-Za-z0-9_.-]+\"\s*,\s*\"(arguments|parameters)\"\s*:"),
)
_JSON_NUMBER = re.compile(r"-?\d+(\.\d+)?([eE][+-]?\d+)?")


class StrictJSONError(ValueError):
    """Not strict JSON: a duplicate key, NaN or Infinity, or a syntax error."""


# --------------------------------------------------------------------------- strict JSON numbers


def _reject_constant(name: str) -> Any:
    raise StrictJSONError(f"non-finite number {name}")


def _no_duplicates(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in pairs:
        if k in out:
            raise StrictJSONError(f"duplicate key {k!r}")
        out[k] = v
    return out


# Bound decimal expansion before any fixed-point formatting or rational arithmetic.
# A short exponent such as 1e50000000 must not allocate a huge integer or string.
MAX_DECIMAL_PLACES = 4096


def _decimal(text: str) -> Decimal:
    try:
        d = Decimal(text)
    except InvalidOperation as err:
        raise StrictJSONError("invalid decimal") from err
    if not d.is_finite():
        raise StrictJSONError("non-finite number")
    if d.is_zero():
        return Decimal(0)
    exponent = d.as_tuple().exponent
    if d.adjusted() >= MAX_DECIMAL_PLACES or (
        isinstance(exponent, int) and exponent < -MAX_DECIMAL_PLACES
    ):
        raise StrictJSONError("decimal expansion out of range")
    return d


def _finite_float(text: str) -> float:
    x = float(text)
    if not math.isfinite(x):
        raise StrictJSONError("number out of range")
    return x


def _record_float(text: str) -> float:
    # The writer emits round-trippable JSON floats. A more precise input is
    # not the same request, even if float() would give it the same value.
    value = _finite_float(text)
    if _decimal(text) != Decimal(str(value)):
        raise StrictJSONError("recorded number would lose precision")
    return value


def strict_loads(text: str, *, exact: bool = False, replay: bool = False) -> Any:
    """Parse JSON, refusing duplicate keys and NaN/Infinity. ``exact`` reads every non-integer
    number as a ``Decimal``, so no digit is lost to binary floating point."""
    try:
        return json.loads(
            text,
            parse_constant=_reject_constant,
            object_pairs_hook=_no_duplicates,
            parse_float=_decimal if exact else (_record_float if replay else _finite_float),
        )
    except (ValueError, RecursionError) as err:
        raise StrictJSONError(str(err)) from err


def number_text(v: int | float | Decimal) -> str:
    """One exact decimal spelling per number: ``7``, ``7.0`` and ``7E0`` read ``7``."""
    d = v if isinstance(v, Decimal) else Decimal(repr(v)) if isinstance(v, float) else Decimal(v)
    if not d.is_finite():
        raise StrictJSONError("non-finite number")
    if d.is_zero():
        return "0"
    # Decimal.normalize() rounds to the active context (28 digits by default).
    text = format(d, "f")
    return text.rstrip("0").rstrip(".") if "." in text else text


def canonical_json(value: Any) -> str:
    """Canonical text of a JSON value: sorted keys, no whitespace, exact numbers."""
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int | float | Decimal):
        return number_text(value)
    if isinstance(value, str):
        return json.dumps(value, ensure_ascii=False)
    if isinstance(value, list | tuple):
        return "[" + ",".join(canonical_json(v) for v in value) + "]"
    if isinstance(value, dict):
        items = sorted(value.items())
        return "{" + ",".join(f"{canonical_json(k)}:{canonical_json(v)}" for k, v in items) + "}"
    raise TypeError(f"not a JSON value: {type(value).__name__}")


def _schema_numbers(value: Any) -> Any:
    """Exact arithmetic on both sides of integer, bound and multipleOf constraints."""
    if isinstance(value, Decimal | float):
        number = Fraction(value) if isinstance(value, Decimal) else Fraction(str(value))
        return number.numerator if number.denominator == 1 else number
    if isinstance(value, dict):
        return {k: _schema_numbers(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_schema_numbers(v) for v in value]
    return value


def json_type(v: Any) -> str:
    if isinstance(v, bool):
        return "boolean"
    if isinstance(v, int | float | Decimal):
        return "number"
    if isinstance(v, str):
        return "string"
    if v is None:
        return "null"
    if isinstance(v, list):
        return "array"
    return "object"


def numeric_string(s: str) -> str | None:
    """Exact number text of a string that spells a JSON number (``"02115"``, ``"1e0"``)."""
    t = s.strip()
    if not _JSON_NUMBER.fullmatch(t):
        return None
    try:
        return number_text(_decimal(t))
    except StrictJSONError:
        return None


# --------------------------------------------------------------------------- outcomes


@dataclass(frozen=True)
class Call:
    name: str
    arguments: Any  # parsed JSON object; non-integral numbers are Decimals

    def canonical(self) -> str:
        return canonical_json({"name": self.name, "arguments": self.arguments})


@dataclass(frozen=True)
class Outcome:
    kind: str
    calls: tuple[Call, ...] = ()
    detail: str = ""
    finish_reason: str | None = None
    raw_arguments: tuple[str, ...] = field(default=(), compare=False)

    @property
    def usable(self) -> bool:
        return self.kind in USABLE

    @property
    def signature(self) -> str:
        """Identity: kind plus sorted canonical calls (or a digest of what was unusable)."""
        if self.kind == "calls":
            return "calls:" + "|".join(sorted(c.canonical() for c in self.calls))
        if self.kind == "leaked_call" and self.calls:
            return "leaked_call:" + "|".join(sorted(c.canonical() for c in self.calls))
        if self.kind == "malformed":
            return "malformed:" + "|".join(sorted(self.raw_arguments))
        if self.kind in ("leaked_call", "truncated"):
            digest = hashlib.sha256(" ".join(self.detail.split()).encode()).hexdigest()[:16]
            return f"{self.kind}:{digest}"
        return self.kind

    @property
    def tool_names(self) -> tuple[str, ...]:
        return tuple(sorted(c.name for c in self.calls))


def same_call(a: Outcome, b: Outcome) -> bool:
    """Agreement: both usable and identical. Two identical failures are not agreement."""
    return a.usable and b.usable and a.signature == b.signature


def usable_envelope(response: Any) -> bool:
    """A response the runner counts as a success: a JSON object with a first choice whose
    message is an object. Shared by capture, the stop rule, resume and analysis."""
    if not isinstance(response, dict):
        return False
    choices = response.get("choices")
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
        return False
    return isinstance(choices[0].get("message"), dict)


def looks_like_leaked_call(text: str) -> bool:
    # JSON object order is immaterial: "arguments" can precede "name".
    if any(p.search(text) for p in _LEAK_PATTERNS):
        return True
    if '"name"' not in text:
        return False
    # Shape detection must not grant credit when strict argument parsing
    # fails. Only _leaked_calls may recover usable arguments from the text.
    decoder = json.JSONDecoder(parse_float=str, parse_int=str)
    for match in re.finditer(r"\{", text):
        try:
            obj, _ = decoder.raw_decode(text, match.start())
        except (ValueError, RecursionError):
            continue
        if (
            isinstance(obj, dict)
            and isinstance(obj.get("name"), str)
            and ("arguments" in obj or "parameters" in obj)
        ):
            return True
    return False


def _leaked_calls(text: str) -> tuple[Call, ...]:
    """Calls readable from leaked text: objects with ``name`` and ``arguments``/``parameters``."""
    calls = []
    decoder = json.JSONDecoder(
        object_pairs_hook=_no_duplicates, parse_float=_decimal, parse_constant=_reject_constant
    )
    for m in re.finditer(r"\{", text):
        try:
            obj, _end = decoder.raw_decode(text, m.start())
        except (ValueError, RecursionError):
            continue
        if isinstance(obj, dict) and isinstance(obj.get("name"), str):
            args = obj.get("arguments", obj.get("parameters"))
            if isinstance(args, str):
                try:
                    args = strict_loads(args, exact=True)
                except StrictJSONError:
                    continue
            if isinstance(args, dict):
                calls.append(Call(obj["name"], args))
    return tuple(calls)


def _parse_arguments(raw: Any) -> tuple[Any, str]:
    """(arguments or None if unusable, raw text used in the malformed signature)."""
    if isinstance(raw, dict):
        return raw, canonical_json(raw)
    if not isinstance(raw, str) or not raw.strip():
        return None, "<missing>" if raw is None else repr(raw)[:200]
    try:
        args = strict_loads(raw, exact=True)
    except StrictJSONError:
        return None, raw[:500]
    return (args if isinstance(args, dict) else None), raw[:500]


def _invalid_choice(choice: dict[str, Any], reason: str) -> Outcome:
    # Preserve the identity of unusable messages for modal voting without
    # exposing message contents in the report. Dict insertion order is irrelevant.
    data = canonical_json([choice.get("finish_reason"), choice["message"]])
    digest = hashlib.sha256(data.encode("utf-8", "surrogatepass")).hexdigest()
    return Outcome(kind="malformed", detail=reason, raw_arguments=(digest,))


def from_response(response: Any, error: str | None = None) -> Outcome:
    """Classify one parsed response body (or a failed request)."""
    if error or not usable_envelope(response):
        return Outcome(kind="error", detail=(error or "no usable response envelope")[:200])
    choice = response["choices"][0]
    message = choice["message"]
    finish = choice.get("finish_reason")
    if finish is not None and finish not in (
        "stop",
        "end_turn",
        "tool_calls",
        "function_call",
        "length",
        "content_filter",
    ):
        return _invalid_choice(choice, "interrupted or unrecognized finish reason")
    content = message.get("content")
    text = content if isinstance(content, str) else ""
    if finish in ("length", "content_filter"):
        return Outcome(kind="truncated", detail=text[:200], finish_reason=finish)
    tool_calls = message.get("tool_calls")
    if tool_calls is not None and not isinstance(tool_calls, list):
        return _invalid_choice(choice, "tool_calls is not a list")
    if tool_calls:
        calls: list[Call] = []
        raws: list[str] = []
        malformed = False
        for tc in tool_calls:
            fn = tc.get("function") if isinstance(tc, dict) else None
            if not isinstance(fn, dict):
                raws.append("<bad call item>")
                malformed = True
                continue
            raw_name = fn.get("name")
            name = raw_name if isinstance(raw_name, str) else ""
            args, raw_text = _parse_arguments(fn.get("arguments"))
            raws.append(f"{name}:{raw_text}")
            if args is None or not name.strip():
                malformed = True
                continue
            calls.append(Call(name=name, arguments=args))
        if malformed:
            return Outcome(
                kind="malformed",
                calls=tuple(calls),
                detail="a tool call has no name or its arguments are not a strict JSON object",
                finish_reason=finish,
                raw_arguments=tuple(raws),
            )
        return Outcome(kind="calls", calls=tuple(calls), finish_reason=finish)
    if looks_like_leaked_call(text):
        return Outcome(
            kind="leaked_call", calls=_leaked_calls(text), detail=text[:200], finish_reason=finish
        )
    if finish in ("tool_calls", "function_call") or (
        content is not None and not isinstance(content, str)
    ):
        return _invalid_choice(choice, "no structured calls or usable plain-text answer")
    if not text.strip():
        return Outcome(kind="empty", finish_reason=finish)
    return Outcome(kind="no_call", detail=text[:200], finish_reason=finish)


# --------------------------------------------------------------------------- free text, validity


def _mask_value(value: Any, loose: frozenset[str], prefix: str = "") -> Any:
    if isinstance(value, dict):
        out: dict[str, Any] = {}
        for k, v in value.items():
            path = f"{prefix}.{k}" if prefix else k
            out[k] = f"<{json_type(v)}>" if path in loose else _mask_value(v, loose, path)
        return out
    if isinstance(value, list):
        return [_mask_value(v, loose, prefix) for v in value]
    return value


def mask_loose(outcome: Outcome, loose_keys: tuple[str, ...]) -> Outcome:
    """The outcome with free-text values replaced by their JSON type (``<string>``).

    Applied exactly once, to raw outcomes, for comparison only. Free text (a ticket body) is
    worded differently on every run; agreement sees its presence and JSON type.
    """
    if outcome.kind not in ("calls", "leaked_call") or not loose_keys or not outcome.calls:
        return outcome
    loose = frozenset(loose_keys)
    calls = tuple(Call(c.name, _mask_value(c.arguments, loose)) for c in outcome.calls)
    return Outcome(
        kind=outcome.kind,
        calls=calls,
        detail=outcome.detail,
        finish_reason=outcome.finish_reason,
        raw_arguments=outcome.raw_arguments,
    )


def schema_valid(outcome: Outcome, offered: dict[str, dict[str, Any] | None]) -> bool:
    """True when every call names an offered tool and its raw arguments satisfy its schema.

    A plain answer (``no_call``) is valid by definition; every unusable outcome is not.
    """
    if outcome.kind == "no_call":
        return True
    if outcome.kind != "calls":
        return False
    for call in outcome.calls:
        schema = offered.get(call.name)
        if schema is None:
            return False
        validator = Draft202012Validator(_schema_numbers(schema), format_checker=FormatChecker())
        if not validator.is_valid(_schema_numbers(call.arguments)):
            return False
    return True


def matches_expected(
    outcome: Outcome, expected: tuple[dict[str, Any], ...], loose_keys: tuple[str, ...]
) -> bool:
    """True when a raw outcome makes exactly the expected calls; free-text keys must be present
    with the expected JSON type (one typed mask on both sides)."""
    if not expected:
        return outcome.kind == "no_call"
    if outcome.kind != "calls" or len(outcome.calls) != len(expected):
        return False
    loose = frozenset(loose_keys)
    got = sorted(
        canonical_json({"name": c.name, "arguments": _mask_value(c.arguments, loose)})
        for c in outcome.calls
    )
    want = sorted(
        canonical_json({"name": e["name"], "arguments": _mask_value(e["arguments"], loose)})
        for e in expected
    )
    return got == want
