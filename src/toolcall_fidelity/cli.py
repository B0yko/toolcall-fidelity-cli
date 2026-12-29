"""Command line: demo, run, report, prompts, anonymize."""

from __future__ import annotations

import argparse
import json
import signal
import sys
import tempfile
from collections import Counter
from collections.abc import Sequence
from dataclasses import asdict
from importlib import resources
from pathlib import Path

from . import __version__, analysis, anonymize, card, prompts, render, runner
from .normalize import StrictJSONError, strict_loads

FIXTURE = "fixture"


def fixture_dir() -> Path:
    return Path(str(resources.files("toolcall_fidelity").joinpath("data", FIXTURE)))


def _kv(items: Sequence[str] | None) -> dict[str, str]:
    out: dict[str, str] = {}
    for item in items or []:
        if "=" not in item:
            raise SystemExit(f"expected key=value, got {item!r}")
        k, v = item.split("=", 1)
        k = k.strip()
        if not k or k in out:
            raise SystemExit("expected non-empty, unique keys")
        out[k] = v.strip()
    return out


def _load_set(path: str | None) -> prompts.PromptSet:
    try:
        return prompts.load(Path(path) if path else None)
    except prompts.PromptSetError as err:
        raise SystemExit(f"prompt set: {err}") from err


def cmd_demo(args: argparse.Namespace) -> int:
    run_dir = fixture_dir()
    summary = analysis.load_run(run_dir)
    if args.json:
        sys.stdout.write(render.summary_json(summary))
        return 0
    n = summary.metrics["prompts"]
    title = f"toolcall-fidelity demo: recorded fixture, {n} prompts (replayed offline)"
    sys.stdout.write(render.report(summary, title=title))
    pair = render.showcase(summary)
    sys.stdout.write("\n")
    if pair is not None:
        sys.stdout.write(render.side_by_side(pair))
    else:
        sys.stdout.write("No diverging pair in the fixture.\n")
    sys.stdout.write(
        "\nThe fixture is a slice of the pilot picked to include divergence and noise "
        "(scripts/make_fixture.py),\nso its numbers describe the slice. "
        "Full pilot: uv run toolcall-fidelity report data/2026-12-pilot\n"
    )
    return 0


def _replace(path: Path, text: str) -> None:
    with tempfile.TemporaryDirectory(dir=path.parent) as stage:
        tmp = Path(stage) / path.name
        tmp.write_bytes(text.encode("utf-8"))
        tmp.replace(path)


def cmd_report(args: argparse.Namespace) -> int:
    run_dir = Path(args.run_dir)
    pset = _load_set(args.prompts)
    try:
        summary = analysis.load_run(run_dir, pset)
    except (analysis.AnalysisError, StrictJSONError) as err:
        raise SystemExit(str(err)) from err
    text = render.report(summary, title=args.title)
    js = render.summary_json(summary)
    if args.check:
        stale = [
            name
            for name, content in (("report.txt", text), ("summary.json", js))
            if not (run_dir / name).is_file()
            or (run_dir / name).read_bytes() != content.encode("utf-8")
        ]
        if args.json:
            print(json.dumps({"current": not stale, "stale": stale}))
            return int(bool(stale))
        if stale:
            print(f"out of date in {run_dir}: {', '.join(stale)}", file=sys.stderr)
            return 1
        print(f"{run_dir}: report.txt and summary.json reproduce byte for byte")
        return 0
    if args.write:
        files = {run_dir / "report.txt": text, run_dir / "summary.json": js}
        if any(path.is_symlink() or (path.exists() and not path.is_file()) for path in files):
            raise SystemExit("report output must be a regular file, not a symlink or directory")
        for path, content in files.items():
            _replace(path, content)
    if args.claim:
        print(render.claim(summary))
    else:
        sys.stdout.write(js if args.json else text)
    return 0


def cmd_run(args: argparse.Namespace) -> int:
    pset = _load_set(args.prompts)
    builds = {
        "A": runner.Build(
            label=args.label_a,
            base_url=args.a,
            model=args.model_a,
            key_env=args.key_env_a,
            card=_kv(args.card_a),
        ),
        "B": runner.Build(
            label=args.label_b,
            base_url=args.b,
            model=args.model_b,
            key_env=args.key_env_b,
            card=_kv(args.card_b),
        ),
    }
    try:
        extra = strict_loads(args.extra_body) if args.extra_body is not None else {}
    except StrictJSONError as err:
        raise SystemExit("--extra-body must be strict JSON without duplicate keys") from err
    if not isinstance(extra, dict):
        raise SystemExit("--extra-body must be a JSON object")
    settings = runner.Settings(
        repeats=args.repeats,
        max_requests=args.max_requests,
        concurrency=args.concurrency,
        seed=None if args.no_seed else args.seed,
        max_tokens=args.max_tokens,
        timeout_s=args.timeout,
        extra_body=extra,
    )
    only = None
    if args.only is not None:
        only = [s.strip() for s in args.only.split(",")]
        if not all(only):
            raise SystemExit("--only requires a comma-separated list of non-empty prompt ids")
    # SIGTERM (a watchdog, a scheduler) stops the run like Ctrl-C: in-flight requests finish and
    # the run log records the stop, so the run resumes cleanly.
    previous = signal.signal(signal.SIGTERM, _raise_interrupt)
    try:
        result = runner.run(
            pset,
            builds,
            Path(args.out),
            settings,
            log=(lambda m: print(m, file=sys.stderr)) if not args.quiet else (lambda m: None),
            prompt_ids=only,
            compare=_kv(args.compare),
            notes=_kv(args.note),
        )
    except (runner.RunError, card.CardError, StrictJSONError) as err:
        raise SystemExit(str(err)) from err
    finally:
        signal.signal(signal.SIGTERM, previous)
    if args.json:
        print(json.dumps(asdict(result), sort_keys=True))
        return 0 if result.remaining == 0 else 2
    print(
        f"sent {result.sent} requests this session, {result.total_requests} attempted in the run "
        f"(cap {settings.max_requests}); {result.remaining} jobs remaining; "
        f"stop: {result.stop_reason}"
    )
    print(f"next: toolcall-fidelity report {args.out}")
    return 0 if result.remaining == 0 else 2


def _raise_interrupt(_signum: int, _frame: object) -> None:
    raise KeyboardInterrupt


def cmd_prompts(args: argparse.Namespace) -> int:
    pset = _load_set(args.prompts)
    if args.json:
        print(
            json.dumps(
                {
                    "name": pset.name,
                    "version": pset.version,
                    "sha256": pset.sha256,
                    "prompts": len(pset.prompts),
                    "tools": len(pset.tools),
                    "categories": Counter(p.category for p in pset.prompts),
                    **(
                        {"items": [{"id": p.id, "probe": p.probe} for p in pset.prompts]}
                        if args.list
                        else {}
                    ),
                },
                sort_keys=True,
            )
        )
        return 0
    for line in prompts.summary_lines(pset):
        print(line)
    if args.list:
        for p in pset.prompts:
            print(f"{p.id:<22} {p.probe}")
    return 0


def cmd_anonymize(args: argparse.Namespace) -> int:
    try:
        stats = anonymize.anonymize(
            Path(args.run_dir),
            Path(args.out_dir),
            labels=(args.label_a, args.label_b),
            scrub=tuple(args.scrub or ()),
            compare=_kv(args.compare),
            notes=_kv(args.note),
            pset=_load_set(args.prompts),
        )
    except (
        anonymize.AnonymizeError,
        card.CardError,
        analysis.AnalysisError,
        StrictJSONError,
    ) as err:
        raise SystemExit(str(err)) from err
    if args.json:
        print(json.dumps(stats, sort_keys=True))
        return 0
    print(
        f"wrote {args.out_dir}: {render.plural(stats['records'], 'record')}; "
        f"{render.plural(stats['identifying_strings_checked'], 'identifying string')} absent; "
        "numbers unchanged.\n"
        "Prompt and model text is kept: read it before sharing."
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="toolcall-fidelity",
        description="Paired, reproducible diffs of the tool calls two builds of one model make.",
    )
    p.add_argument("--version", action="version", version=f"toolcall-fidelity {__version__}")
    sub = p.add_subparsers(dest="command", required=True)

    d = sub.add_parser("demo", help="replay the recorded fixture offline")
    d.add_argument("--json", action="store_true", help="print the summary as JSON")
    d.set_defaults(func=cmd_demo)

    r = sub.add_parser("report", help="recompute every number of a run directory offline")
    r.add_argument("run_dir")
    r.add_argument("--prompts", help="prompt set directory (default: built-in v1)")
    r.add_argument("--title", default=None)
    output = r.add_mutually_exclusive_group()
    output.add_argument("--json", action="store_true", help="print summary or check result as JSON")
    output.add_argument("--claim", action="store_true", help="print only the one-sentence result")
    mode = r.add_mutually_exclusive_group()
    mode.add_argument("--write", action="store_true", help="write report.txt and summary.json")
    mode.add_argument(
        "--check",
        action="store_true",
        help="exit 1 unless report.txt and summary.json reproduce byte for byte",
    )
    r.set_defaults(func=cmd_report)

    u = sub.add_parser("run", help="send the prompt set to two OpenAI-compatible endpoints")
    u.add_argument("--a", required=True, help="base URL of build A (…/v1 or server root)")
    u.add_argument("--b", required=True, help="base URL of build B")
    u.add_argument("--model-a", required=True)
    u.add_argument("--model-b", required=True)
    u.add_argument("--key-env-a", help="name of the environment variable holding A's API key")
    u.add_argument("--key-env-b", help="name of the environment variable holding B's API key")
    u.add_argument("--label-a", default="build A")
    u.add_argument("--label-b", default="build B")
    u.add_argument(
        "--card-a",
        nargs="*",
        metavar="KEY=VALUE",
        help="build card: weights, runtime, quantization, chat_template, tool_parser",
    )
    u.add_argument("--card-b", nargs="*", metavar="KEY=VALUE")
    u.add_argument(
        "--compare",
        nargs="*",
        metavar="DIM=STATUS",
        help="declare same, differs or unknown per dimension (weights, runtime, quantization, "
        "chat_template, tool_parser); wins over what the cards imply",
    )
    u.add_argument("--note", nargs="*", metavar="DIM=TEXT", help="a note per dimension")
    u.add_argument("--out", required=True, help="run directory (resumes if it exists)")
    u.add_argument("--prompts", help="prompt set directory (default: built-in v1)")
    u.add_argument("--only", help="comma-separated prompt ids (default: all)")
    u.add_argument("--repeats", type=int, default=3)
    u.add_argument("--concurrency", type=int, default=1, choices=[1, 2])
    u.add_argument("--max-requests", type=int, default=runner.DEFAULT_MAX_REQUESTS)
    u.add_argument("--seed", type=int, default=1234)
    u.add_argument("--no-seed", action="store_true", help="omit the seed field")
    u.add_argument("--max-tokens", type=int, default=1024)
    u.add_argument("--timeout", type=float, default=180.0)
    u.add_argument("--extra-body", help="extra JSON fields for both builds, no core overrides")
    u.add_argument("--quiet", action="store_true")
    u.add_argument("--json", action="store_true", help="print session counters as JSON")
    u.set_defaults(func=cmd_run)

    s = sub.add_parser("prompts", help="show the frozen prompt set")
    s.add_argument("--prompts", help="prompt set directory (default: built-in v1)")
    s.add_argument("--list", action="store_true")
    s.add_argument("--json", action="store_true", help="print counts and set digest as JSON")
    s.set_defaults(func=cmd_prompts)

    a = sub.add_parser(
        "anonymize",
        help="shareable copy of a run (allowlisted fields only) into a new or empty directory",
    )
    a.add_argument("run_dir")
    a.add_argument("out_dir")
    a.add_argument("--label-a", default="build A")
    a.add_argument("--label-b", default="build B")
    a.add_argument("--scrub", nargs="*", help="more strings that must not appear in the copy")
    a.add_argument("--prompts", help="prompt set directory (default: built-in v1)")
    a.add_argument(
        "--compare",
        nargs="*",
        metavar="DIM=STATUS",
        help="declare same, differs or unknown per dimension (weights, runtime, quantization, "
        "chat_template, tool_parser); wins over what the cards imply",
    )
    a.add_argument("--note", nargs="*", metavar="DIM=TEXT", help="a note per dimension")
    a.add_argument("--json", action="store_true", help="print export counts as JSON")
    a.set_defaults(func=cmd_anonymize)
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        code: int = args.func(args)
        return code
    except (OSError, UnicodeError) as err:
        raise SystemExit(f"{args.command}: {err}") from err


if __name__ == "__main__":
    raise SystemExit(main())
