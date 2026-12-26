"""Classify how two outcomes for the same prompt differ.

Each diverging pair gets one primary failure class, taken in this order of precedence:

1. ``invalid_output``: either side is unusable (leaked call, malformed call, truncated, empty);
   two identical unusable outputs are still not agreement;
2. ``call_vs_no_call``: one side called a tool, the other answered in text;
3. ``call_count``: both called, but a different number of calls;
4. ``different_tool``: same number of calls, different tool names;
5. ``type_drift``: the same value with a different JSON type (``7`` vs ``"7"``,
   ``true`` vs ``"true"``, ``"1e0"`` vs ``1``), or a free-text field with another JSON type;
6. ``key_set``: an argument key present on one side only (often an optional field);
7. ``value``: same keys and types, different values;
8. ``ambiguous_alignment``: parallel calls to one tool can be paired in more than one equally good
   way and the pairings disagree on the class or the paths (no path is then reported).

Parallel calls are aligned by first cancelling identical calls (as multisets), then pairing the
rest of each tool's calls to minimise the number of differing argument paths. When several
pairings tie with different results, the divergence is flagged ``ambiguous``.

``error`` outcomes are infrastructure failures, not fidelity results; such prompts are
reported as incomplete and left out of the paired metrics.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from itertools import permutations
from typing import Any

from .normalize import (
    Call,
    Outcome,
    canonical_json,
    json_type,
    mask_loose,
    number_text,
    numeric_string,
    same_call,
)

FAILURE_CLASSES = (
    "invalid_output",
    "call_vs_no_call",
    "call_count",
    "different_tool",
    "type_drift",
    "key_set",
    "value",
    "ambiguous_alignment",
)
LEAF_CLASSES = ("type_drift", "key_set", "value")
MAX_EXHAUSTIVE = 6  # calls to one tool aligned by trying every pairing


@dataclass(frozen=True)
class Divergence:
    failure_class: str
    paths: tuple[str, ...]  # argument paths involved (``tool.key.sub``), empty when not applicable
    ambiguous: bool = False


def _scalar_text(v: Any) -> str | None:
    """Text form used to detect type drift: ``7``, ``"7"``, ``7.0`` and ``"7e0"`` all read ``7``."""
    if isinstance(v, bool):
        return "true" if v else "false"
    if json_type(v) == "number":
        return number_text(v)
    if isinstance(v, str):
        low = v.strip().lower()
        if low in ("true", "false"):
            return low
        return numeric_string(v) or v.strip()
    return None


def compare_values(
    a: Any,
    b: Any,
    path: str,
    out: dict[str, list[str]],
    loose: frozenset[str] = frozenset(),
    rel: str = "",
) -> None:
    """Walk two argument trees and record differing paths under type_drift, key_set or value.

    ``path`` is the reported path (``tool.key``); ``rel`` the path inside the arguments, matched
    against the free-text keys in ``loose``, which compare by JSON type only.
    """
    ta, tb = json_type(a), json_type(b)
    if rel in loose:
        if ta != tb:
            out["type_drift"].append(path)
        return
    if ta == "object" and tb == "object":
        for key in sorted(set(a) | set(b)):
            sub = f"{path}.{key}" if path else key
            sub_rel = f"{rel}.{key}" if rel else key
            if key not in a or key not in b:
                out["key_set"].append(sub)
            else:
                compare_values(a[key], b[key], sub, out, loose, sub_rel)
        return
    if ta == "array" and tb == "array":
        if len(a) != len(b):
            out["value"].append(path)
            return
        for i, (x, y) in enumerate(zip(a, b, strict=True)):
            compare_values(x, y, f"{path}[{i}]", out, loose, rel)
        return
    if ta != tb:
        sa, sb = _scalar_text(a), _scalar_text(b)
        out["type_drift" if sa is not None and sa == sb else "value"].append(path)
        return
    if canonical_json(a) != canonical_json(b):
        out["value"].append(path)


def _leaf_diff(ca: Call, cb: Call, loose: frozenset[str]) -> dict[str, list[str]]:
    found: dict[str, list[str]] = {c: [] for c in LEAF_CLASSES}
    compare_values(ca.arguments, cb.arguments, ca.name, found, loose)
    return found


def _result(found: dict[str, list[str]]) -> tuple[str, tuple[str, ...]]:
    for cls in LEAF_CLASSES:
        if found[cls]:
            return cls, tuple(found[cls])
    return "value", ()


def align(
    a: tuple[Call, ...], b: tuple[Call, ...], loose: frozenset[str]
) -> tuple[list[tuple[Call, Call]], bool]:
    """Pair two equal-size call lists with the same tool-name multiset.

    Identical calls cancel first (multiset intersection, compared with free text masked); the
    rest of each tool's calls are paired to minimise the differing paths. Returns the pairs of
    remaining calls and whether equally good pairings disagree on the outcome.
    """
    masked_a = [
        (c, mask_loose(Outcome("calls", (c,)), tuple(loose)).calls[0].canonical()) for c in a
    ]
    masked_b = [
        (c, mask_loose(Outcome("calls", (c,)), tuple(loose)).calls[0].canonical()) for c in b
    ]
    common = Counter(k for _, k in masked_a) & Counter(k for _, k in masked_b)
    rest_a: list[Call] = []
    rest_b: list[Call] = []
    for calls, rest in ((masked_a, rest_a), (masked_b, rest_b)):
        left = Counter(common)
        for c, k in sorted(calls, key=lambda ck: ck[1]):
            if left[k]:
                left[k] -= 1
            else:
                rest.append(c)
    pairs: list[tuple[Call, Call]] = []
    ambiguous = False
    for name in sorted({c.name for c in rest_a}):
        xs = [c for c in rest_a if c.name == name]
        ys = [c for c in rest_b if c.name == name]
        if len(xs) > MAX_EXHAUSTIVE:
            pairs.extend(zip(xs, ys, strict=True))
            ambiguous = True
            continue
        best: list[tuple[tuple[Call, ...], tuple[str, tuple[str, ...]]]] = []
        best_cost: int | None = None
        for perm in permutations(ys):
            diffs = [_leaf_diff(x, y, loose) for x, y in zip(xs, perm, strict=True)]
            cost = sum(len(d[c]) for d in diffs for c in LEAF_CLASSES)
            merged = {c: [p for d in diffs for p in d[c]] for c in LEAF_CLASSES}
            outcome = _result(merged)
            if best_cost is None or cost < best_cost:
                best_cost, best = cost, [(perm, outcome)]
            elif cost == best_cost:
                best.append((perm, outcome))
        if len({o for _, o in best}) > 1:
            ambiguous = True
        pairs.extend(zip(xs, best[0][0], strict=True))
    return pairs, ambiguous


def classify(a: Outcome, b: Outcome, loose_keys: tuple[str, ...] = ()) -> Divergence | None:
    """Primary failure class for two raw outcomes, or None when they agree (``same_call`` after
    masking the free-text keys)."""
    kinds = {a.kind, b.kind}
    if "error" in kinds:
        raise ValueError("error outcomes are not compared; filter incomplete prompts first")
    ma, mb = mask_loose(a, loose_keys), mask_loose(b, loose_keys)
    if same_call(ma, mb):
        return None
    if not (a.usable and b.usable):
        return Divergence("invalid_output", ())
    if a.kind != b.kind:  # one of them is calls, the other no_call
        return Divergence("call_vs_no_call", ())
    if len(a.calls) != len(b.calls):
        return Divergence("call_count", ())
    if a.tool_names != b.tool_names:
        return Divergence("different_tool", ())
    loose = frozenset(loose_keys)
    pairs, ambiguous = align(a.calls, b.calls, loose)
    found: dict[str, list[str]] = {c: [] for c in LEAF_CLASSES}
    for ca, cb in pairs:
        for cls, paths in _leaf_diff(ca, cb, loose).items():
            found[cls].extend(paths)
    if ambiguous:
        return Divergence("ambiguous_alignment", (), ambiguous=True)
    cls, leaf_paths = _result(found)
    return Divergence(cls, leaf_paths)
