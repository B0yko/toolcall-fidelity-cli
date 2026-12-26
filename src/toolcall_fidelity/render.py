"""Plain-text report of a run. The output is deterministic: same run directory, same bytes."""

from __future__ import annotations

import json
import math
from typing import Any

from .analysis import PromptResult, Summary
from .card import CARD_FIELDS
from .diff import FAILURE_CLASSES
from .normalize import Call, Outcome, canonical_json

# Which diverging pair the demo shows first: type drift is the class this tool exists for.
SHOWCASE_ORDER = (
    "type_drift",
    "key_set",
    "value",
    "different_tool",
    "call_count",
    "call_vs_no_call",
    "invalid_output",
    "ambiguous_alignment",
)


TEXT_PREVIEW = 90  # characters of a plain-text answer shown in a side-by-side pair


def plural(n: int, word: str, many: str | None = None) -> str:
    """``1 prompt``, ``2 prompts``."""
    return f"{n} {word if n == 1 else (many or word + 's')}"


def preview(text: str, limit: int = TEXT_PREVIEW) -> str:
    """One-line preview: whitespace collapsed, cut at a word with ``...`` when longer."""
    flat = " ".join(text.split())
    if len(flat) <= limit:
        return flat
    cut = flat[:limit].rstrip()
    if " " in cut:
        cut = cut[: cut.rindex(" ")].rstrip(" ,;:")
    return cut + "..."


def pct(x: float | None) -> str:
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "  n/a"
    return f"{100 * x:5.1f}%"


def ci(pair: list[float] | None) -> str:
    if pair is None:
        return "n/a"
    lo, hi = pair
    return f"[{100 * lo:.1f}, {100 * hi:.1f}]"


def signed_ci(pair: list[float] | None) -> str:
    if pair is None:
        return "n/a"
    lo, hi = pair
    return f"[{100 * lo:+.1f}, {100 * hi:+.1f}]"


def pvalue(p: float) -> str:
    return f"{p:.2e}" if 0 < p < 0.001 else f"{p:.3f}"


def _count(k: int, n: int) -> str:
    return f"{k}/{n}"


def claim(summary: Summary) -> str:
    """The one-sentence result, worded exactly as far as the data supports it."""
    m = summary.metrics
    if not m.get("complete"):
        return "No complete prompts: nothing to compare."
    ag = m["agreement"]
    n = m["complete"]
    if n < m["prompts"]:
        head = f"Pilot ({n} of {m['prompts']} planned prompts complete, no headline)"
    elif summary.confound.get("mixed_served_models"):
        head = "Pilot (multiple served model IDs on a build, no headline)"
    elif summary.confound["headline_allowed"]:
        head = "Tool-call fidelity"
    else:
        head = "Pilot (confounded, no headline)"
    text = f"{head}: same modal outcome on {_count(ag['count'], n)} prompts"
    if ag["free_text_prompts"]:
        text += (
            f" with designated free-text fields masked ({_count(ag['exact_count'], n)} on "
            "exact arguments)"
        )
    pw = m.get("pairwise")
    if pw and pw["gap_ci"] is not None:
        lo, hi = pw["gap_ci"]
        verdict = (
            "excess divergence detected"
            if pw["beyond_noise"]
            else "no excess divergence detected, not equivalence"
        )
        text += f"; paired gap CI {100 * lo:+.1f} to {100 * hi:+.1f} pp: {verdict}."
    elif pw:
        text += "; only one complete prompt, so no noise test."
    else:
        text += "; one repeat per build, so no noise test."
    return text


def report(summary: Summary, title: str | None = None) -> str:
    m = summary.metrics
    ps = summary.manifest_prompt_set()
    builds = summary.builds()
    cov = summary.coverage
    req = summary.requests
    lines: list[str] = []
    head = title or "toolcall-fidelity report"
    lines.append(head)
    lines.append("=" * len(head))
    lines.append(
        f"prompt set  {ps['name']} {ps['version']} (sha256 {ps['sha256'][:12]}), "
        f"{m['prompts']} prompts x {m['repeats']} repeats per build"
    )
    lines.append(
        f"coverage    {cov['planned']} planned: {cov['complete']} complete, "
        f"{cov['incomplete']} incomplete, {cov['not_attempted']} not attempted"
    )
    lines.append(
        f"requests    {req['attempts']} attempted ({req['ok']} ok, {req['uncertain']} uncertain)"
    )
    sessions = "; ".join(
        f"cap {s['max_requests']}, concurrency {s['concurrency']}" for s in req["sessions"]
    )
    lines.append(f"sessions    {len(req['sessions'])}" + (f": {sessions}" if sessions else ""))
    lines.append("")
    lines.append(f"Builds: A = {builds['A']['label']}, B = {builds['B']['label']}")
    for f in CARD_FIELDS:
        entry = summary.comparison[f]
        note = f"  {entry['note']}" if entry.get("note") else ""
        lines.append(f"  {f:<15}{entry['status']:<8}{note}".rstrip())
    lines.append(f"Confound check: {summary.confound['verdict']}")
    lines.append("")
    lines.append(claim(summary))
    lines.append("")
    if m["complete"] == 0:
        return "\n".join(lines) + "\n"
    left_out = m["prompts"] - m["complete"]
    lines.append(
        f"Compared {plural(m['complete'], 'prompt')}"
        + (f" ({left_out} incomplete or not attempted, left out)" if left_out else "")
    )
    nf = m["noise_floor"]
    ag = m["agreement"]
    n = m["complete"]
    label = "Tool-call fidelity" if summary.confound["headline_allowed"] else "Agreement (pilot)"
    lines.append(
        f"  {label:<26}{pct(ag['share'])}  {_count(ag['count'], n):>7}  95% CI {ci(ag['ci'])}   "
        f"noise floor A {pct(nf['A']).strip()}, B {pct(nf['B']).strip()}"
    )
    lines.append(
        f"  {'Exact-argument agreement':<26}{pct(ag['exact_share'])}  "
        f"{_count(ag['exact_count'], n):>7}  free-text fields not masked "
        f"({plural(ag['free_text_prompts'], 'prompt has', 'prompts have')} them)"
    )
    lines.append(
        f"  {'Same unusable output':<26}{ag['same_invalid']:>6}  "
        f"{'prompt' if ag['same_invalid'] == 1 else 'prompts'}, never counted as agreement"
    )
    pw = m.get("pairwise")
    if pw:
        if pw["beyond_noise"] is None:
            verdict = "no noise test (only one complete prompt)"
        elif pw["beyond_noise"]:
            verdict = "excess divergence detected"
        else:
            verdict = "no excess divergence detected (not equivalence)"
        lines.append(
            f"  {'Pairwise agreement':<26}cross {pct(pw['cross']).strip()}, within A "
            f"{pct(pw['within_A']).strip()}, within B {pct(pw['within_B']).strip()}"
        )
        lines.append(
            f"  {'Gap (cross - within)':<26}{100 * pw['gap']:+5.1f} pts  95% CI "
            f"{signed_ci(pw['gap_ci'])}  -> {verdict}"
        )
    else:
        lines.append(f"  {'Pairwise agreement':<26}n/a (one repeat per build)")
    sv, me = m["schema_valid"], m["matches_expected"]
    lines.append(
        f"  {'Schema-valid':<26}A {pct(sv['A']).strip()}, B {pct(sv['B']).strip()}   McNemar "
        f"p={pvalue(sv['mcnemar']['p'])} (A only {sv['mcnemar']['a_only']}, "
        f"B only {sv['mcnemar']['b_only']})"
    )
    lines.append(
        f"  {'Matches expected call':<26}A {pct(me['A']).strip()}, B {pct(me['B']).strip()}   "
        f"B-A {100 * me['b_minus_a']:+.1f} pts {signed_ci(me['b_minus_a_ci'])}, McNemar "
        f"p={pvalue(me['mcnemar']['p'])}"
    )
    lines.append("")
    lines.append("Outcome kinds (modal per prompt)")
    kinds = m["outcome_kinds"]
    lines.append("  " + " ".join(f"{k:>11}" for k in kinds["A"]))
    for side in ("A", "B"):
        lines.append(f"{side} " + " ".join(f"{kinds[side][k]:>11}" for k in kinds[side]))
    lines.append("")
    total_div = sum(m["failure_classes"].values())
    lines.append(f"Diverging prompts by failure class ({total_div} of {m['complete']})")
    for cls in FAILURE_CLASSES:
        count = m["failure_classes"][cls]
        if count:
            lines.append(f"  {cls:<20}{count:>4}")
    if total_div == 0:
        lines.append("  none")
    lines.append("")
    lines.append("Agreement by category")
    width = max(len(c) for c in m["by_category"])
    for cat, entry in m["by_category"].items():
        share = pct(entry["agree"] / entry["n"])
        lines.append(f"  {cat:<{width}}  {entry['agree']:>3}/{entry['n']:<3} {share}")
    return "\n".join(lines) + "\n"


def _call_lines(o: Outcome) -> list[str]:
    if o.kind == "calls":
        return [f"{c.name}({_args_text(c.arguments)})" for c in sorted(o.calls, key=_canon)]
    if o.kind == "no_call":
        return [f"(text) {preview(o.detail)}"]
    return [f"({o.kind}) {preview(o.detail)}"]


def _canon(c: Call) -> str:
    return c.canonical()


def _args_text(args: Any) -> str:
    """Arguments as readable JSON with exact numbers (``"price": 19.99``)."""
    if isinstance(args, dict):
        inner = ", ".join(
            f"{json.dumps(k, ensure_ascii=False)}: {_args_text(v)}" for k, v in sorted(args.items())
        )
        return "{" + inner + "}"
    if isinstance(args, list):
        return "[" + ", ".join(_args_text(v) for v in args) + "]"
    return canonical_json(args)


def showcase(summary: Summary) -> PromptResult | None:
    diverging = [(r, d) for r in summary.complete if (d := r.divergence) is not None]
    for cls in SHOWCASE_ORDER:
        for r, d in diverging:
            if d.failure_class == cls:
                return r
    return None


def side_by_side(r: PromptResult, labels: tuple[str, str] = ("A", "B")) -> str:
    d = r.divergence
    user = next((m.get("content") for m in r.prompt.messages if m.get("role") == "user"), "") or ""
    lines = [
        f"Diverging pair: {r.prompt.id} ({r.prompt.category})"
        + (f", class {d.failure_class}" if d else ""),
        f"  prompt: {user}",
    ]
    if d and d.paths:
        lines.append(f"  differs at: {', '.join(d.paths)}")
    for label, outcome in ((labels[0], r.display("A")), (labels[1], r.display("B"))):
        for i, text in enumerate(_call_lines(outcome)):
            lines.append(f"  {label if i == 0 else ' ' * len(label)}: {text}")
    return "\n".join(lines) + "\n"


def summary_json(summary: Summary) -> str:
    def clean(x: Any) -> Any:
        if isinstance(x, float):
            return None if math.isnan(x) else round(x, 6)
        if isinstance(x, dict):
            # Keep exact McNemar tails: rounding a small positive p to zero changes its meaning.
            return {k: v if k == "p" else clean(v) for k, v in x.items()}
        if isinstance(x, list):
            return [clean(v) for v in x]
        return x

    return json.dumps(clean(summary.to_json()), indent=2, sort_keys=True) + "\n"
