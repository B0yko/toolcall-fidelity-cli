"""Build comparison and the confound check.

A run records, per dimension of a build, only whether A and B are the same:

    {"weights": {"status": "differs", "note": "..."}, "runtime": {"status": "same"}, ...}

with ``status`` one of ``same``, ``differs``, ``unknown`` and an optional free-text ``note``.
The comparison is what the confound check needs, and it can be shared without describing the
builds themselves. It is derived from the per-build cards given to ``run`` (``--card-a``,
``--card-b``), or declared directly (``--compare``), or both, declarations winning.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

CARD_FIELDS = ("weights", "runtime", "quantization", "chat_template", "tool_parser")
STATUSES = ("same", "differs", "unknown")


class CardError(ValueError):
    """A comparison names an unknown dimension or status."""


def card_value(card: Mapping[str, str], f: str) -> str:
    """A card value; missing, blank or ``unknown`` (any case) all read ``unknown``."""
    v = str(card.get(f, "") or "").strip()
    return "unknown" if not v or v.lower() == "unknown" else v


def normalize_card(card: Mapping[str, str]) -> dict[str, str]:
    """The five dimensions with blanks as ``unknown``, plus any extra keys as given."""
    out = {f: card_value(card, f) for f in CARD_FIELDS}
    out.update({k: str(v) for k, v in card.items() if k not in CARD_FIELDS})
    return out


def compare_cards(a: Mapping[str, str], b: Mapping[str, str]) -> dict[str, dict[str, str]]:
    """Per dimension: ``unknown`` if either side is missing, blank or ``unknown``, else same or
    differs."""
    out: dict[str, dict[str, str]] = {}
    for f in CARD_FIELDS:
        va, vb = card_value(a, f), card_value(b, f)
        if "unknown" in (va, vb):
            out[f] = {"status": "unknown"}
        else:
            out[f] = {"status": "same" if va == vb else "differs"}
    return out


def apply_overrides(
    comparison: Mapping[str, Mapping[str, str]],
    statuses: Mapping[str, str] | None = None,
    notes: Mapping[str, str] | None = None,
) -> dict[str, dict[str, str]]:
    """The comparison with declared statuses and notes applied.

    A declaration fills in what the cards leave unknown, or marks as ``differs`` what the cards
    call the same (a difference the cards do not capture). Declaring ``same`` where the cards
    show a known difference contradicts them and is refused.
    """
    out = {f: dict(comparison.get(f, {"status": "unknown"})) for f in CARD_FIELDS}
    for f, status in (statuses or {}).items():
        _check_field(f)
        if status not in STATUSES:
            raise CardError(f"{f}: status must be one of {', '.join(STATUSES)}")
        if status in ("same", "unknown") and out[f]["status"] == "differs":
            raise CardError(
                f"{f}: declared {status!r}, but the build cards record different values"
            )
        out[f]["status"] = status
    for f, note in (notes or {}).items():
        _check_field(f)
        out[f]["note"] = note
    validate(out)
    return out


def _check_field(f: str) -> None:
    if f not in CARD_FIELDS:
        raise CardError(f"unknown dimension {f!r}; use one of {', '.join(CARD_FIELDS)}")


def validate(comparison: Mapping[str, Any]) -> None:
    for f, entry in comparison.items():
        _check_field(f)
        if not isinstance(entry, Mapping) or entry.get("status") not in STATUSES:
            raise CardError(f"{f}: status must be one of {', '.join(STATUSES)}")


def comparison_of(manifest: Mapping[str, Any]) -> dict[str, dict[str, str]]:
    """The run's comparison: recorded in the manifest, or derived from per-build cards."""
    recorded = manifest.get("comparison")
    if recorded is not None:
        validate(recorded)
        return {f: dict(recorded.get(f, {"status": "unknown"})) for f in CARD_FIELDS}
    builds = manifest["builds"]
    return compare_cards(builds["A"].get("card", {}), builds["B"].get("card", {}))


def confound_check(comparison: Mapping[str, Mapping[str, str]]) -> dict[str, Any]:
    """A headline needs exactly one dimension that differs and none unknown."""
    validate(comparison)
    status = {f: comparison.get(f, {}).get("status", "unknown") for f in CARD_FIELDS}
    unknown = [f for f in CARD_FIELDS if status[f] == "unknown"]
    differing = [f for f in CARD_FIELDS if status[f] == "differs"]
    headline = len(differing) == 1 and not unknown
    if headline:
        verdict = f"one variable ({differing[0]}): headline allowed"
    else:
        parts = []
        if differing:
            parts.append("differs in " + ", ".join(differing))
        if unknown:
            parts.append("not recorded: " + ", ".join(unknown))
        if not differing and not unknown:
            parts.append("no recorded difference")
        verdict = "confounded (" + "; ".join(parts) + "): pilot only, no headline"
    return {
        "differing": differing,
        "unknown": unknown,
        "headline_allowed": headline,
        "verdict": verdict,
    }
