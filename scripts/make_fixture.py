"""Cut the recorded demo fixture out of a committed (anonymized) run.

Selection rule, fixed so anyone can recreate the fixture byte for byte:
  1. diverging prompts, in the run's prompt order, at most 10, taking one per failure class first
     (class order: render.SHOWCASE_ORDER), then the rest;
  2. then prompts where a build disagrees with itself across repeats (the noise floor), at most 5;
  3. then agreeing prompts in prompt order until there are 20.
The fixture is therefore enriched for divergence and noise: its numbers describe the slice, not
the run.

Usage: uv run python scripts/make_fixture.py data/2026-12-pilot src/toolcall_fidelity/data/fixture
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from toolcall_fidelity import analysis, render
from toolcall_fidelity.runner import fingerprint, read_jsonl

SIZE = 20
MAX_DIVERGING = 10
MAX_NOISY = 5


def select(summary: analysis.Summary) -> list[str]:
    diverging = [
        (r.prompt.id, d.failure_class) for r in summary.complete if (d := r.divergence) is not None
    ]
    picked: list[str] = []
    for cls in render.SHOWCASE_ORDER:
        for pid, c in diverging:
            if c == cls and pid not in picked:
                picked.append(pid)
                break
    for pid, _ in diverging:
        if len(picked) >= MAX_DIVERGING:
            break
        if pid not in picked:
            picked.append(pid)
    picked = picked[:MAX_DIVERGING]
    noisy = [
        r.prompt.id for r in summary.complete if not (r.all_agree(r.raw_a) and r.all_agree(r.raw_b))
    ]
    picked += [pid for pid in noisy if pid not in picked][:MAX_NOISY]
    for r in summary.complete:
        if len(picked) >= SIZE:
            break
        if r.prompt.id not in picked and r.agree:
            picked.append(r.prompt.id)
    order = [r.prompt.id for r in summary.results]
    return sorted(picked, key=order.index)


def main(src: Path, dst: Path) -> None:
    summary = analysis.load_run(src)
    keep = set(select(summary))
    dst.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((src / "manifest.json").read_text(encoding="utf-8"))
    planned = [r.prompt.id for r in summary.results if r.prompt.id in keep]
    if "setup" in manifest:
        manifest["setup"]["planned"] = planned
        manifest["fingerprint"] = fingerprint(manifest["setup"])
    else:  # the pilot's schema-1 manifest
        manifest["planned"] = planned
    manifest["fixture"] = {
        "source": str(src),
        "prompts": len(keep),
        "rule": "diverging prompts first (max 10, one per class first), then prompts with "
        "within-build noise (max 5), then agreeing ones, in prompt order; scripts/make_fixture.py",
    }
    (dst / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    lines = [
        json.dumps(r, ensure_ascii=False, sort_keys=True)
        for r in read_jsonl(src / "responses.jsonl")
        if r["prompt_id"] in keep
    ]
    (dst / "responses.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"{dst}: {len(keep)} prompts, {len(lines)} responses")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
