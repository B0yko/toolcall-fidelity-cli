"""Recompute every number of a run from its raw responses, offline.

Definitions (see docs/method.md):

- an outcome's signature is computed once from the raw response, with the prompt's free-text
  fields replaced by their JSON type; two outcomes **agree** only when both are usable and their
  signatures are equal (``normalize.same_call``);
- modal outcome: the most frequent signature among a build's repeats of one prompt (ties go to
  the one seen at the lowest repeat number); its first raw occurrence is the representative that
  is scored, shown and classified;
- **agreement** (called tool-call fidelity when the confound check allows a headline): share of
  complete prompts where the modal outcomes of A and B agree; the same with exact arguments (no
  free-text masking) is reported next to it;
- noise floor: share of complete prompts where all repeats of one build agree with each other
  (needs at least two repeats);
- pairwise agreement: per prompt, the share of agreeing pairs across builds and within each build.
  For independent draws from the same distribution per prompt, both have the same expectation.
  The gap is ``cross - mean(within A, within B)``, with a paired prompt bootstrap CI.
  A CI that includes zero means none was detected; it does not show equivalence.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path
from typing import Any

from . import diff, normalize, stats
from .card import comparison_of, confound_check, validate
from .normalize import Outcome, same_call
from .prompts import Prompt, PromptSet
from .prompts import load as load_prompts
from .runner import (
    LEGACY_SCHEMAS,
    RUN_SCHEMA,
    SETUP_SETTINGS,
    Build,
    RunError,
    Settings,
    build_request,
    fingerprint,
    read_jsonl,
    read_record,
    record_ok,
    validate_journal,
)


class AnalysisError(ValueError):
    """The run directory cannot be analysed."""


@dataclass
class PromptResult:
    prompt: Prompt
    raw_a: list[Outcome]
    raw_b: list[Outcome]
    offered: dict[str, dict[str, Any] | None]
    attempted: bool = True

    def sig(self, o: Outcome) -> str:
        return normalize.mask_loose(o, self.prompt.loose_keys).signature

    def eq(self, x: Outcome, y: Outcome) -> bool:
        return x.usable and y.usable and self.sig(x) == self.sig(y)

    @property
    def complete(self) -> bool:
        outs = self.raw_a + self.raw_b
        return bool(self.raw_a and self.raw_b) and all(o.kind != "error" for o in outs)

    def _modal(self, outcomes: list[Outcome], sig: Any) -> Outcome:
        if not outcomes:
            raise AnalysisError("no outcomes")
        counts = Counter(sig(o) for o in outcomes)
        best = max(counts.values())
        return next(o for o in outcomes if counts[sig(o)] == best)  # first seen wins a tie

    @cached_property
    def modal_a(self) -> Outcome:
        """Representative raw outcome of build A's modal (masked) signature."""
        return self._modal(self.raw_a, self.sig)

    @cached_property
    def modal_b(self) -> Outcome:
        return self._modal(self.raw_b, self.sig)

    def display(self, side: str) -> Outcome:
        return self.modal_a if side == "A" else self.modal_b

    @property
    def agree(self) -> bool:
        return self.eq(self.modal_a, self.modal_b)

    @property
    def agree_exact(self) -> bool:
        """Agreement on exact arguments: modal outcomes and comparison without masking."""
        a = self._modal(self.raw_a, lambda o: o.signature)
        b = self._modal(self.raw_b, lambda o: o.signature)
        return same_call(a, b)

    @property
    def same_invalid(self) -> bool:
        """Both modal outcomes unusable and identical: not agreement, reported apart."""
        a, b = self.modal_a, self.modal_b
        return not a.usable and not b.usable and self.sig(a) == self.sig(b)

    def all_agree(self, outcomes: list[Outcome]) -> bool | None:
        if len(outcomes) < 2:
            return None
        return all(self.eq(outcomes[0], o) for o in outcomes[1:])

    def _counts(self, outcomes: list[Outcome]) -> Counter[str]:
        return Counter(self.sig(o) for o in outcomes if o.usable)

    @staticmethod
    def _within(counts: Counter[str]) -> int:
        return sum(k * (k - 1) // 2 for k in counts.values())

    def pair_counts(self) -> tuple[int, int, int]:
        """Agreeing pairs across builds, within A and within B (unordered within each build).

        Only usable outcomes contribute matches, but every repeat stays in the denominator.
        """
        a, b = self._counts(self.raw_a), self._counts(self.raw_b)
        return sum(k * b[sig] for sig, k in a.items()), self._within(a), self._within(b)

    def within_pairwise(self, outcomes: list[Outcome]) -> float | None:
        n = len(outcomes)
        return self._within(self._counts(outcomes)) / (n * (n - 1) // 2) if n >= 2 else None

    @property
    def cross_pairwise(self) -> float:
        return self.pair_counts()[0] / (len(self.raw_a) * len(self.raw_b))

    def valid(self, o: Outcome) -> bool:
        return normalize.schema_valid(o, self.offered)

    def correct(self, o: Outcome) -> bool:
        return normalize.matches_expected(o, self.prompt.expected_calls, self.prompt.loose_keys)

    @cached_property
    def divergence(self) -> diff.Divergence | None:
        return diff.classify(self.modal_a, self.modal_b, self.prompt.loose_keys)


@dataclass
class Summary:
    manifest: dict[str, Any]
    results: list[PromptResult]
    requests: dict[str, Any]
    comparison: dict[str, dict[str, str]]
    confound: dict[str, Any]
    labels: dict[str, str]
    coverage: dict[str, Any]
    metrics: dict[str, Any] = field(default_factory=dict)

    @property
    def complete(self) -> list[PromptResult]:
        return [r for r in self.results if r.complete]

    def builds(self) -> dict[str, dict[str, Any]]:
        return {k: {"label": v} for k, v in self.labels.items()}

    def to_json(self) -> dict[str, Any]:
        return {
            "prompt_set": self.manifest_prompt_set(),
            "builds": self.builds(),
            "comparison": self.comparison,
            "confound": self.confound,
            "coverage": self.coverage,
            "requests": self.requests,
            "metrics": self.metrics,
            "diverging": [
                {
                    "prompt_id": r.prompt.id,
                    "category": r.prompt.category,
                    "class": d.failure_class,
                    "paths": list(d.paths),
                    "ambiguous": d.ambiguous,
                    "same_invalid": r.same_invalid,
                    "a": r.sig(r.modal_a),
                    "b": r.sig(r.modal_b),
                }
                for r in self.complete
                if (d := r.divergence) is not None
            ],
        }

    def manifest_prompt_set(self) -> dict[str, Any]:
        setup = self.manifest.get("setup", self.manifest)
        ps: dict[str, Any] = setup["prompt_set"]
        return ps


def _outcome(record: dict[str, Any] | None) -> Outcome:
    if record is None:
        return Outcome(kind="error", detail="not run")
    if not record_ok(record):
        return normalize.from_response(None, record.get("error") or "no usable response")
    return normalize.from_response(record["response"])


def _pick_records(records: list[dict[str, Any]]) -> dict[tuple[str, str, int], dict[str, Any]]:
    """First successful record per (prompt, build, repeat); otherwise the last failed one."""
    picked: dict[tuple[str, str, int], dict[str, Any]] = {}
    for r in records:
        key = (r["prompt_id"], r["build"], int(r["rep"]))
        prev = picked.get(key)
        if prev is None or not record_ok(prev):
            picked[key] = r
    return picked


def _setup(manifest: dict[str, Any], run_dir: Path) -> dict[str, Any]:
    schema = manifest.get("schema")
    if schema == RUN_SCHEMA:
        if not isinstance(manifest.get("setup"), dict):
            raise AnalysisError(f"{run_dir}: invalid manifest setup")
        setup: dict[str, Any] = manifest["setup"]
        # Early schema-2 exports omitted a fingerprint. Raw runs have always required it.
        legacy_export = manifest.get("anonymized") and "fingerprint" not in manifest
        if not legacy_export and manifest.get("fingerprint") != fingerprint(setup):
            raise AnalysisError(f"{run_dir}: stored setup does not match its fingerprint")
        return setup
    if schema in LEGACY_SCHEMAS:  # read-only: the 2026-12 pilot was recorded with schema 1
        return manifest
    raise AnalysisError(f"{run_dir}: unsupported run schema {schema!r}")


def _planned(setup: dict[str, Any], pset: PromptSet, records: list[dict[str, Any]]) -> list[str]:
    ids = [p.id for p in pset.prompts]
    if "planned" in setup:
        selected = setup["planned"]
        if (
            not isinstance(selected, list)
            or not selected
            or not all(isinstance(p, str) for p in selected)
            or len(set(selected)) != len(selected)
        ):
            raise AnalysisError("expected a non-empty, unique list of planned prompt IDs")
        unknown = set(selected) - set(ids)
        if unknown:
            raise AnalysisError(f"planned prompts not in the prompt set: {sorted(unknown)[:5]}")
        chosen = set(selected)
        return [i for i in ids if i in chosen]
    if setup["prompt_set"].get("prompts") == len(ids):
        return ids
    seen = {r["prompt_id"] for r in records if isinstance(r.get("prompt_id"), str)}
    return [i for i in ids if i in seen]


def _check_requests(
    records: list[dict[str, Any]], setup: dict[str, Any], pset: PromptSet, planned: list[str]
) -> None:
    """The prompt-set hash doesn't say what was actually sent. Replay the request builder."""
    fields = setup["settings"]
    settings = Settings(**{k: fields[k] for k in SETUP_SETTINGS if k in fields})
    builds = {
        key: Build(b["label"], b.get("base_url", ""), b.get("model", b["label"]))
        for key, b in setup["builds"].items()
    }
    selected = set(planned)
    prompts = {p.id: p for p in pset.prompts if p.id in selected}
    expected: dict[tuple[str, str], str] = {}
    for i, record in enumerate(records, 1):
        pid, key = record.get("prompt_id"), record.get("build")
        rep = record.get("rep")
        if (
            not isinstance(pid, str)
            or pid not in prompts
            or not isinstance(key, str)
            or key not in builds
            or type(rep) is not int
            or not 1 <= rep <= settings.repeats
        ):
            raise AnalysisError(f"response record {i}: request outside the run plan")
        if (
            not isinstance(record.get("headers", {}), dict)
            or not isinstance(record.get("attempt"), (int, type(None)))
            or (record.get("error") is not None and not isinstance(record["error"], str))
        ):
            raise AnalysisError(f"response record {i}: invalid metadata")
        if not record_ok(record):  # a failed attempt can be a redacted stub
            continue
        if (pid, key) not in expected:
            try:
                body = build_request(pset, prompts[pid], builds[key], settings)
            except RunError as err:
                raise AnalysisError(f"cannot reproduce request: {err}") from err
            expected[pid, key] = fingerprint(body)
        actual = record.get("request")
        if not isinstance(actual, dict) or fingerprint(actual) != expected[pid, key]:
            raise AnalysisError(f"response record {i}: request differs from the frozen setup")


def _sessions(run_dir: Path, setup: dict[str, Any]) -> list[dict[str, Any]]:
    starts = [e for e in read_jsonl(run_dir / "runlog.jsonl") if e.get("event") == "start"]
    if starts:
        return [
            {
                "session": i,
                "max_requests": e.get("max_requests"),
                "concurrency": e.get("concurrency"),
            }
            for i, e in enumerate(starts, 1)
        ]
    s = setup.get("settings", {})
    if "max_requests" in s:
        return [
            {"session": 1, "max_requests": s["max_requests"], "concurrency": s.get("concurrency")}
        ]
    return []


def load_run(run_dir: Path, pset: PromptSet | None = None) -> Summary:
    manifest_path = run_dir / "manifest.json"
    if not manifest_path.is_file():
        raise AnalysisError(f"{run_dir}: no manifest.json (not a run directory)")
    manifest = read_record(manifest_path.read_text(encoding="utf-8"))
    setup = _setup(manifest, run_dir)
    settings = setup.get("settings")
    builds = setup.get("builds")
    info = setup.get("prompt_set")
    if (
        not isinstance(settings, dict)
        or type(settings.get("repeats")) is not int
        or settings["repeats"] < 1
        or not isinstance(settings.get("extra_body", {}), dict)
        or not isinstance(info, dict)
        or not isinstance(info.get("sha256"), str)
        or not isinstance(builds, dict)
        or builds.keys() != {"A", "B"}
        or not all(isinstance(b, dict) and isinstance(b.get("label"), str) for b in builds.values())
    ):
        raise AnalysisError(f"{run_dir}: invalid run settings, prompt set or builds")
    pset = pset or load_prompts()
    if pset.sha256 != setup["prompt_set"]["sha256"]:
        raise AnalysisError(
            f"{run_dir}: run used prompt set {setup['prompt_set']['sha256'][:16]}, "
            f"loaded set is {pset.sha256[:16]}; pass --prompts with the matching set"
        )
    records = read_jsonl(run_dir / "responses.jsonl")
    attempts = read_jsonl(run_dir / "attempts.jsonl")
    if not records and not attempts:
        raise AnalysisError(f"{run_dir}: responses.jsonl is empty or missing")
    repeats = int(setup["settings"]["repeats"])
    planned = _planned(setup, pset, records)
    _check_requests(records, setup, pset, planned)
    if attempts or (manifest["schema"] == RUN_SCHEMA and not manifest.get("anonymized")):
        try:
            validate_journal(attempts, records, set(planned), repeats)
        except RunError as err:
            raise AnalysisError(str(err)) from err
    picked = _pick_records(records)
    attempted_ids = {r["prompt_id"] for r in records} | {a["prompt_id"] for a in attempts}
    by_id = pset.by_id()
    results = []
    for pid in planned:
        prompt = by_id[pid]
        offered = {name: pset.tool_schema(name) for name in prompt.tools}
        a = [_outcome(picked.get((pid, "A", rep))) for rep in range(1, repeats + 1)]
        b = [_outcome(picked.get((pid, "B", rep))) for rep in range(1, repeats + 1)]
        results.append(PromptResult(prompt, a, b, offered, attempted=pid in attempted_ids))

    answered = {r.get("attempt") for r in records}
    served = {
        key: sorted(
            {str(r["response"].get("model")) for r in records if r["build"] == key and record_ok(r)}
        )
        for key in ("A", "B")
    }
    requests = {
        "attempts": len(attempts) if attempts else len(records),
        "ok": sum(1 for r in records if record_ok(r)),
        "uncertain": sum(1 for a in attempts if a["attempt"] not in answered),
        "sessions": _sessions(run_dir, setup),
        "served_models": served,
    }
    complete = sum(r.complete for r in results)
    not_attempted = sum(not r.attempted for r in results)
    coverage = {
        "planned": len(results),
        "complete": complete,
        "incomplete": len(results) - complete - not_attempted,
        "not_attempted": not_attempted,
        "incomplete_ids": [r.prompt.id for r in results if r.attempted and not r.complete],
        "not_attempted_ids": [r.prompt.id for r in results if not r.attempted],
    }
    try:
        comparison = comparison_of(setup)
        validate(comparison)
    except (AttributeError, KeyError, TypeError, ValueError) as err:
        raise AnalysisError(f"{run_dir}: build comparison: {err}") from err
    confound = confound_check(comparison)
    confound["coverage_complete"] = complete == len(results) and len(results) > 0
    if confound["headline_allowed"] and not confound["coverage_complete"]:
        confound["headline_allowed"] = False
        confound["verdict"] = (
            f"one variable, but only {complete} of {len(results)} planned prompts complete: "
            "no headline"
        )
    # Some gateways keep the request alias in response.model but expose
    # the deployment separately. Never compare across sides or mix the two
    # namespaces, and do not treat changing request IDs as model rotation.
    deployments: dict[str, set[str]] = {"A": set(), "B": set()}
    for record in records:
        if record_ok(record):
            for name, value in (record.get("headers") or {}).items():
                if name.lower() == "x-served-model" and isinstance(value, str) and value.strip():
                    deployments[record["build"]].add(value.strip())
    if (
        setup.get("mixed_served_models")
        or any(len(ids) > 1 for ids in served.values())
        or any(len(ids) > 1 for ids in deployments.values())
    ):
        confound["mixed_served_models"] = True
        confound["headline_allowed"] = False
        confound["verdict"] = "multiple served model IDs on a build: pilot only, no headline"
    labels = {k: str(setup["builds"][k]["label"]) for k in ("A", "B")}
    summary = Summary(manifest, results, requests, comparison, confound, labels, coverage)
    summary.metrics = compute_metrics(summary, repeats)
    return summary


def _rate(xs: Sequence[bool]) -> float:
    return sum(xs) / len(xs) if xs else float("nan")


def _mean(xs: Sequence[float]) -> float:
    return sum(xs) / len(xs) if xs else float("nan")


def compute_metrics(summary: Summary, repeats: int) -> dict[str, Any]:
    rows = summary.complete
    n = len(rows)
    m: dict[str, Any] = {"prompts": len(summary.results), "complete": n, "repeats": repeats}
    if n == 0:
        return m

    # Per-prompt numbers, computed once; the bootstrap resamples these rows (paired by prompt).
    agree = [float(r.agree) for r in rows]
    exact = [r.agree_exact for r in rows]
    m["agreement"] = {
        "share": _mean(agree),
        "count": int(sum(agree)),
        "ci": list(stats.bootstrap_ci(agree, _mean)) if n > 1 else None,
        "exact_share": _rate(exact),
        "exact_count": sum(exact),
        "free_text_prompts": sum(1 for r in rows if r.prompt.loose_keys),
        "same_invalid": sum(r.same_invalid for r in rows),
    }
    if repeats >= 2:
        floor_a = [bool(r.all_agree(r.raw_a)) for r in rows]
        floor_b = [bool(r.all_agree(r.raw_b)) for r in rows]
        m["noise_floor"] = {"A": _rate(floor_a), "B": _rate(floor_b)}
        counts = [r.pair_counts() for r in rows]
        # All rows have the same repeat count. Keep the bootstrap sums in integer units
        # of 1 / (R² (R-1)); subtracting rounded rates can make a zero gap negative.
        scale = repeats**2 * (repeats - 1)
        gaps = [c * (repeats - 1) - (a + b) * repeats for c, a, b in counts]
        interval = [x / scale for x in stats.bootstrap_ci(gaps, _mean)] if n > 1 else None
        within_pairs = n * repeats * (repeats - 1) // 2
        m["pairwise"] = {
            "cross": sum(c for c, _, _ in counts) / (n * repeats**2),
            "within_A": sum(a for _, a, _ in counts) / within_pairs,
            "within_B": sum(b for _, _, b in counts) / within_pairs,
            "gap": sum(gaps) / (n * scale),
            "gap_ci": interval,
            "beyond_noise": interval[1] < 0 if interval is not None else None,
        }
    else:  # one repeat: repeat agreement is not observable
        m["noise_floor"] = {"A": None, "B": None}
        m["pairwise"] = None

    valid_a = [r.valid(r.modal_a) for r in rows]
    valid_b = [r.valid(r.modal_b) for r in rows]
    corr_a = [r.correct(r.modal_a) for r in rows]
    corr_b = [r.correct(r.modal_b) for r in rows]
    mv = stats.mcnemar_exact(valid_a, valid_b)
    mc = stats.mcnemar_exact(corr_a, corr_b)
    corr_delta = [float(y) - float(x) for x, y in zip(corr_a, corr_b, strict=True)]
    m["schema_valid"] = {
        "A": _rate(valid_a),
        "B": _rate(valid_b),
        "all_repeats": {
            "A": _rate([r.valid(o) for r in rows for o in r.raw_a]),
            "B": _rate([r.valid(o) for r in rows for o in r.raw_b]),
        },
        "mcnemar": {"a_only": mv.a_only, "b_only": mv.b_only, "p": mv.p_value},
    }
    m["matches_expected"] = {
        "A": _rate(corr_a),
        "B": _rate(corr_b),
        "b_minus_a": _mean(corr_delta),
        "b_minus_a_ci": list(stats.bootstrap_ci(corr_delta, _mean)) if n > 1 else None,
        "mcnemar": {"a_only": mc.a_only, "b_only": mc.b_only, "p": mc.p_value},
    }
    kinds: dict[str, dict[str, int]] = {}
    for side in ("A", "B"):
        c = Counter(r.display(side).kind for r in rows)
        kinds[side] = {k: c.get(k, 0) for k in normalize.KINDS if k != "error"}
    m["outcome_kinds"] = kinds
    divs = [d for r in rows if (d := r.divergence) is not None]
    classes = Counter(d.failure_class for d in divs)
    m["failure_classes"] = {c: classes.get(c, 0) for c in diff.FAILURE_CLASSES}
    by_cat: dict[str, dict[str, Any]] = {}
    for r in rows:
        entry = by_cat.setdefault(r.prompt.category, {"n": 0, "agree": 0})
        entry["n"] += 1
        entry["agree"] += int(r.agree)
    m["by_category"] = {k: by_cat[k] for k in sorted(by_cat)}
    return m
