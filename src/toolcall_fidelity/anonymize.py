"""Make a shareable copy of a run: nothing in it describes the builds or where they ran.

The copy is built from allowlisted fields only, never by editing text:

- ``manifest.json``: prompt set, planned prompt ids, the request settings, the build labels and
  the build comparison (per dimension: same, differs or unknown, with optional notes);
- ``responses.jsonl``: per record the prompt id, build, repeat, attempt, status, a coarse error code
  (``http_503``, ``timeout``, ...), the request with its ``model`` field set to the label, and of a
  successful response only the assistant message (role, content, tool-call names and arguments)
  and the finish reason, with ``model`` set to the label;
- ``runlog.jsonl``: per session its limits and stop reason; ``attempts.jsonl``: the accounting.

Dropped: endpoint URLs, model ids, response and tool-call ids, headers, timings, usage,
runtime-specific fields, raw error bodies and messages, and the per-build cards.

The measured payload (prompts, tool schemas, assistant messages) is never rewritten. If a string
that identifies a build (a model id, an endpoint or its host, a card value, a ``--scrub`` string)
still occurs in the copy, it occurs inside that payload, and the export is refused rather than
changing the data. The copy is then re-scored and must reproduce every number of the source;
only then is it moved into place (a new or empty directory). Prompt and assistant text stays in
the copy: read it before sharing.
"""

from __future__ import annotations

import json
import shutil
import tempfile
import urllib.parse
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from . import analysis, render
from .card import STATUSES, apply_overrides, comparison_of
from .normalize import usable_envelope
from .prompts import PromptSet
from .runner import (
    LEGACY_SCHEMAS,
    RUN_SCHEMA,
    SecretGuard,
    fingerprint,
    read_jsonl,
    read_record,
    record_ok,
)

MIN_SECRET_LEN = 4
REDACTED_URL = "https://redacted.invalid"
RECORD_FIELDS = ("attempt", "session", "prompt_id", "build", "rep", "status")
RUNLOG_FIELDS = ("event", "session", "max_requests", "concurrency", "reason", "remaining")
ATTEMPT_FIELDS = ("attempt", "session", "prompt_id", "build", "rep")
# Numbers that must survive anonymization unchanged.
COMPARED = ("metrics", "diverging", "coverage")


class AnonymizeError(RuntimeError):
    """The copy cannot be made without leaking or without changing the data."""


def _check_destination(src: Path, dst: Path) -> None:
    s, d = src.resolve(), dst.resolve()
    if s == d or s in d.parents or d in s.parents:
        raise AnonymizeError("the destination must be a separate directory, not the source")
    if dst.exists() and (not dst.is_dir() or any(dst.iterdir())):
        raise AnonymizeError(f"{dst} exists and is not empty; give a new or empty directory")


def error_code(record: Mapping[str, Any]) -> str | None:
    """Coarse error code of a record, also for records written before codes existed."""
    if record_ok(record):
        return None
    code = record.get("error")
    status = record.get("status")
    if isinstance(code, str) and code.replace("_", "").isalnum() and code.islower():
        return code
    if status is None:
        return "connection"
    if status != 200:
        return f"http_{status}"
    return "unusable_body"


def _strip_response(resp: Any, label: str) -> dict[str, Any] | None:
    """The fields the analysis reads, in the OpenAI chat-completions shape."""
    if not usable_envelope(resp):
        return None
    choice = resp["choices"][0]
    message = choice["message"]
    kept: dict[str, Any] = {}
    for k in ("role", "content"):
        if k in message:
            kept[k] = message[k]
    calls = message.get("tool_calls")
    if isinstance(calls, list):
        out_calls: list[Any] = []
        for j, tc in enumerate(calls):
            fn = tc.get("function") if isinstance(tc, dict) else None
            if not isinstance(fn, dict):
                out_calls.append(None)  # keeps the malformed shape malformed
                continue
            item: dict[str, Any] = {"id": f"call_{j}", "type": "function", "function": {}}
            for k in ("name", "arguments"):
                if k in fn:
                    item["function"][k] = fn[k]
            out_calls.append(item)
        kept["tool_calls"] = out_calls
    elif calls is not None:
        kept["tool_calls"] = "<redacted>"  # not a list: scored malformed either way
    finish = choice.get("finish_reason")
    return {
        "object": "chat.completion",
        "model": label,
        "choices": [{"index": 0, "message": kept, "finish_reason": finish}],
    }


def _identifying(manifest: Mapping[str, Any], records: list[dict[str, Any]]) -> set[str]:
    setup = manifest.get("setup", manifest)
    out: set[str] = set()
    for key in ("A", "B"):
        build = setup["builds"][key]
        for v in (build.get("model"), build.get("base_url")):
            if isinstance(v, str) and v:
                out.add(v.rstrip("/"))
                host = urllib.parse.urlparse(v).hostname
                if host:
                    out.add(host)
        for v in (build.get("card") or {}).values():
            if isinstance(v, str) and len(v) >= MIN_SECRET_LEN and v.lower() not in STATUSES:
                out.add(v)
        for r in records:
            if r["build"] == key and isinstance(r.get("response"), dict):
                served = r["response"].get("model")
                if isinstance(served, str) and served:
                    out.add(served)
            for v in (r.get("headers") or {}).values():
                if r["build"] == key and isinstance(v, str) and len(v) >= MIN_SECRET_LEN:
                    out.add(v)
    return {s for s in out if s and s != REDACTED_URL}


def anonymize(
    src: Path,
    dst: Path,
    *,
    labels: tuple[str, str] = ("build A", "build B"),
    scrub: tuple[str, ...] = (),
    compare: Mapping[str, str] | None = None,
    notes: Mapping[str, str] | None = None,
    pset: PromptSet | None = None,
) -> dict[str, int]:
    _check_destination(src, dst)
    manifest = read_record((src / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("schema") not in (RUN_SCHEMA, *LEGACY_SCHEMAS):
        raise AnonymizeError(f"unsupported run schema {manifest.get('schema')!r}")
    setup = manifest.get("setup", manifest)
    records = read_jsonl(src / "responses.jsonl")
    comparison = apply_overrides(comparison_of(setup), compare, notes)
    secrets = (_identifying(manifest, records) - set(labels)) | {s for s in scrub if s}
    guard = SecretGuard(secrets)
    label_of = dict(zip(("A", "B"), labels, strict=True))
    try:
        before = analysis.load_run(src, pset)
    except analysis.AnalysisError as err:
        raise AnonymizeError(f"cannot verify measured payload: {err}") from err

    settings = {
        k: setup["settings"][k]
        for k in ("repeats", "temperature", "seed", "max_tokens", "extra_body")
        if k in setup["settings"]
    }
    out_manifest: dict[str, Any] = {
        "schema": RUN_SCHEMA,
        "tool": manifest.get("tool"),
        "anonymized": True,
        "setup": {
            "prompt_set": setup["prompt_set"],
            "planned": [r.prompt.id for r in before.results],
            "settings": settings,
            "builds": {k: {"label": label_of[k]} for k in ("A", "B")},
            "comparison": comparison,
        },
    }
    # The replacement model labels would otherwise erase evidence of a mixed run.
    if before.confound.get("mixed_served_models"):
        out_manifest["setup"]["mixed_served_models"] = True
    out_manifest["fingerprint"] = fingerprint(out_manifest["setup"])
    out_records = []
    for r in records:
        rec: dict[str, Any] = {k: r[k] for k in RECORD_FIELDS if k in r}
        rec["error"] = error_code(r)
        request = r.get("request")
        if isinstance(request, dict):
            request = dict(request)
            request["model"] = label_of[r["build"]]
        rec["request"] = request
        rec["response"] = (
            _strip_response(r.get("response"), label_of[r["build"]]) if record_ok(r) else None
        )
        out_records.append(rec)
    runlog = [{k: e[k] for k in RUNLOG_FIELDS if k in e} for e in read_jsonl(src / "runlog.jsonl")]
    attempts = [
        {k: a[k] for k in ATTEMPT_FIELDS if k in a} for a in read_jsonl(src / "attempts.jsonl")
    ]

    files = {
        "manifest.json": json.dumps(out_manifest, indent=2) + "\n",
        "responses.jsonl": "".join(
            json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in out_records
        ),
    }
    if runlog:
        files["runlog.jsonl"] = "".join(json.dumps(e, sort_keys=True) + "\n" for e in runlog)
    if attempts:
        files["attempts.jsonl"] = "".join(json.dumps(a, sort_keys=True) + "\n" for a in attempts)
    for name, text in files.items():
        if guard.contains(text):
            raise AnonymizeError(
                f"an identifying string occurs in the measured payload of {name} "
                "(prompts or model output); refusing to change the data or to export it"
            )

    dst.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=f".{dst.name}.", dir=dst.parent))
    try:
        for name, text in files.items():
            (stage / name).write_text(text, encoding="utf-8")
        after = analysis.load_run(stage, pset)
        old = json.loads(render.summary_json(before))
        new = json.loads(render.summary_json(after))
        changed = [k for k in COMPARED if old.get(k) != new.get(k)]
        if changed:
            raise AnonymizeError(f"the copy would change the results ({', '.join(changed)})")
        if dst.exists():
            dst.rmdir()
        stage.rename(dst)
    except BaseException:
        shutil.rmtree(stage, ignore_errors=True)
        raise
    return {"records": len(out_records), "identifying_strings_checked": len(secrets)}
