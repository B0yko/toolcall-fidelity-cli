"""Send the frozen prompt set to two OpenAI-compatible endpoints and record every exchange.

A run directory holds:

- ``manifest.json``: written once. The **setup** (prompt set hash, the planned prompt ids, the
  request settings that shape a request, each build's label, URL, model id and card, and the
  build comparison) and its SHA-256 fingerprint. A resume with any different setup is refused.
- ``attempts.jsonl``: one line per request, written and flushed to disk *before* the request is
  sent. The request cap counts these lines, so a crash or an overlapping invocation can never
  spend the budget twice; an attempt with no response record is "uncertain" and still counts.
- ``responses.jsonl``: one line per finished attempt: the request body (without credentials), the
  response body or a coarse error code, status, selected headers, timing.
- ``runlog.jsonl``: per session, its start (limits: cap, concurrency, timeout) and its stop reason.
- ``.lock``: held for the whole session; a second invocation on the same directory is refused.

Credentials: a key is read from the environment variable named for each build, sent only in the
``Authorization`` header of a POST to the configured URL, never followed through an HTTP redirect
(a 3xx is recorded as an error), never sent through an environment proxy, and every line written
to disk or to the console is checked for it first: a line that contains a configured key is not
written; the run stops instead.

A request succeeds when the status is 200 and the body is strict JSON with a first choice whose
message is an object (``normalize.usable_envelope``); anything else counts as an error for the stop
rule and is retried on resume.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import math
import os
import re
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import IO, Any

from . import __version__
from .card import apply_overrides, compare_cards, normalize_card
from .normalize import StrictJSONError, strict_loads, usable_envelope
from .prompts import Prompt, PromptSet

MAX_CONCURRENCY = 2
DEFAULT_MAX_REQUESTS = 1000
MIN_KEY_LEN = 8  # a shorter key would match ordinary text in every record
RUN_SCHEMA = "toolcall-fidelity-run/2"
LEGACY_SCHEMAS = ("toolcall-fidelity-run/1",)
STOP_STATUSES = (429, 503)
# Response headers worth keeping: which model and backend actually served the request.
KEEP_HEADER_HINTS = ("model", "backend", "served", "request-id")
# Request settings that shape what is sent; they are part of the setup fingerprint.
SETUP_SETTINGS = ("repeats", "temperature", "seed", "max_tokens", "extra_body")


class RunError(RuntimeError):
    """The run cannot start (bad settings, a locked directory, or a different setup)."""


class SecretLeak(RuntimeError):
    """A configured key appeared in something about to be written."""


# --------------------------------------------------------------------------- settings


@dataclass
class Build:
    """One side of the comparison: where to send requests and what the build is."""

    label: str
    base_url: str
    model: str
    key_env: str | None = None
    card: dict[str, str] = field(default_factory=dict)

    def endpoint(self) -> str:
        base = self.base_url.rstrip("/")
        if base.endswith("/chat/completions"):
            return base
        if base.endswith("/v1"):
            return base + "/chat/completions"
        return base + "/v1/chat/completions"

    def public(self) -> dict[str, Any]:
        return {
            "label": self.label,
            "base_url": self.base_url,
            "model": self.model,
            "card": normalize_card(self.card),
        }


@dataclass
class Settings:
    repeats: int = 3
    max_requests: int = DEFAULT_MAX_REQUESTS
    concurrency: int = 1
    temperature: float = 0.0
    seed: int | None = 1234
    max_tokens: int = 1024
    timeout_s: float = 180.0
    max_consecutive_errors: int = 5
    extra_body: dict[str, Any] = field(default_factory=dict)

    def session(self) -> dict[str, Any]:
        """Limits of one invocation; they may change between sessions of a run."""
        return {
            "max_requests": self.max_requests,
            "concurrency": self.concurrency,
            "timeout_s": self.timeout_s,
            "max_consecutive_errors": self.max_consecutive_errors,
        }


@dataclass(frozen=True)
class Job:
    prompt: Prompt
    build_key: str  # "A" or "B"
    rep: int


# --------------------------------------------------------------------------- transport


Transport = Callable[[str, dict[str, str], bytes, float], tuple[int, dict[str, str], bytes]]


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """Never follow a redirect: the credential stays with the configured URL."""

    def redirect_request(self, *args: Any, **kwargs: Any) -> None:
        return None


# No environment proxies (a plain-HTTP proxy would see the Authorization header), no redirects.
_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirect())


def http_transport(
    url: str, headers: dict[str, str], body: bytes, timeout: float
) -> tuple[int, dict[str, str], bytes]:
    req = urllib.request.Request(url, data=body, method="POST", headers=headers)
    try:
        with _OPENER.open(req, timeout=timeout) as resp:
            return resp.status, dict(resp.headers.items()), resp.read()
    except urllib.error.HTTPError as err:
        return err.code, dict(err.headers.items()) if err.headers else {}, err.read()


# --------------------------------------------------------------------------- secrets


class SecretGuard:
    """Refuses any text that contains a configured key (also in its JSON-escaped form)."""

    def __init__(self, secrets: Iterable[str]) -> None:
        forms: set[str] = set()
        for s in secrets:
            if s:
                forms.add(s)
                forms.add(json.dumps(s)[1:-1])
                forms.add(json.dumps(s, ensure_ascii=False)[1:-1])
        self._forms = tuple(sorted(forms, key=len, reverse=True))

    # Inspect string tokens, not parsed objects: keep keys and values even
    # when the model emits duplicate keys or malformed arguments.
    _quoted = re.compile(r'"[^"\\]*(?:\\.[^"\\]*)*"')

    def contains(self, text: str) -> bool:
        pending = [text] if self._forms else []
        while pending:
            value = pending.pop()
            if any(f in value for f in self._forms):
                return True
            if "\\" not in value:
                continue
            # A JSONL field may itself contain a JSON-encoded tool call.
            # Only escaped tokens can reveal text not already checked above.
            for token in self._quoted.finditer(value):
                if "\\" in token[0]:
                    try:
                        pending.append(json.loads(token[0]))
                    except json.JSONDecodeError:
                        continue  # ordinary quoted prose, checked literally
        return False

    def check(self, text: str) -> str:
        if self.contains(text):
            raise SecretLeak("a configured API key appeared in output; it was not written")
        return text


# --------------------------------------------------------------------------- files


def read_record(text: str) -> dict[str, Any]:
    try:
        record = strict_loads(text, replay=True)
    except StrictJSONError as exc:
        raise StrictJSONError("invalid or lossy JSON in a run file") from exc
    if not isinstance(record, dict):
        raise StrictJSONError("expected an object in a run file")
    return record


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    # str.splitlines() also splits U+0085, U+2028 and U+2029 inside valid JSON strings.
    with path.open(encoding="utf-8") as lines:
        rows = []
        for number, line in enumerate(lines, 1):
            if line.strip():
                try:
                    rows.append(read_record(line))
                except StrictJSONError as err:
                    raise StrictJSONError(f"{path.name}:{number}: {err}") from err
        return rows


def validate_journal(
    attempts: list[dict[str, Any]],
    records: list[dict[str, Any]],
    planned: set[str],
    repeats: int,
) -> None:
    """Reservations are sequential. Replies can arrive out of order or not at all."""
    for number, attempt in enumerate(attempts, 1):
        pid, rep = attempt.get("prompt_id"), attempt.get("rep")
        if (
            type(attempt.get("attempt")) is not int
            or attempt["attempt"] != number
            or not isinstance(pid, str)
            or pid not in planned
            or attempt.get("build") not in ("A", "B")
            or type(rep) is not int
            or not 1 <= rep <= repeats
        ):
            raise RunError(f"attempts.jsonl:{number}: invalid or out-of-plan reservation")
    seen: set[int] = set()
    for number, record in enumerate(records, 1):
        index = record.get("attempt")
        if (
            type(index) is not int
            or not 1 <= index <= len(attempts)
            or index in seen
            or type(record.get("rep")) is not int
            or any(
                record.get(k) != attempts[index - 1].get(k)
                for k in ("prompt_id", "build", "rep", "session")
            )
        ):
            raise RunError(f"responses.jsonl:{number}: duplicate or unmatched attempt")
        seen.add(index)


def _append(fh: IO[str], line: str, guard: SecretGuard, durable: bool = False) -> None:
    fh.write(guard.check(line) + "\n")
    fh.flush()
    if durable:
        os.fsync(fh.fileno())


@contextlib.contextmanager
def directory_lock(out_dir: Path) -> Iterator[None]:
    """Exclusive lock on a run directory for one session (released when the process ends)."""
    path = out_dir / ".lock"
    fh = path.open("a+")
    try:
        try:
            import fcntl

            fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except ImportError:  # Windows
            import msvcrt

            msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)  # type: ignore[attr-defined]
    except OSError as err:
        fh.close()
        raise RunError(f"{out_dir} is in use by another run (lock held)") from err
    try:
        yield
    finally:
        fh.close()


# --------------------------------------------------------------------------- setup


def _check_extra_body(extra: Mapping[str, Any]) -> None:
    owned = {
        "model",
        "messages",
        "tools",
        "tool_choice",
        "temperature",
        "max_tokens",
        "stream",
        "seed",
    }
    if conflicts := owned.intersection(extra):
        raise RunError(
            "--extra-body cannot override request fields: " + ", ".join(sorted(conflicts))
        )


def build_request(pset: PromptSet, prompt: Prompt, build: Build, s: Settings) -> dict[str, Any]:
    _check_extra_body(s.extra_body)
    body: dict[str, Any] = {
        "model": build.model,
        "messages": pset.request_messages(prompt),
        "tools": pset.request_tools(prompt),
        "tool_choice": "auto",
        "temperature": s.temperature,
        "max_tokens": s.max_tokens,
        "stream": False,
    }
    if s.seed is not None:
        body["seed"] = s.seed
    body.update(s.extra_body)
    return body


def setup_for(
    pset: PromptSet,
    planned: list[str],
    builds: dict[str, Build],
    s: Settings,
    compare: Mapping[str, str] | None = None,
    notes: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    comparison = apply_overrides(compare_cards(builds["A"].card, builds["B"].card), compare, notes)
    settings = asdict(s)
    return {
        "prompt_set": {
            "name": pset.name,
            "version": pset.version,
            "sha256": pset.sha256,
            "prompts": len(pset.prompts),
        },
        "planned": planned,
        "settings": {k: settings[k] for k in SETUP_SETTINGS},
        "builds": {key: b.public() for key, b in sorted(builds.items())},
        "comparison": comparison,
    }


def fingerprint(setup: Mapping[str, Any]) -> str:
    return hashlib.sha256(json.dumps(setup, sort_keys=True).encode()).hexdigest()


def _setup_diffs(old: Mapping[str, Any], new: Mapping[str, Any]) -> list[str]:
    """Names (never values) of the setup fields that differ."""
    diffs = []
    for key in sorted(set(old) | set(new)):
        a, b = old.get(key), new.get(key)
        if isinstance(a, dict) and isinstance(b, dict):
            diffs += [f"{key}.{d}" for d in _setup_diffs(a, b)]
        elif a != b:
            diffs.append(key)
    return diffs


def plan(pset: PromptSet, repeats: int, done: set[tuple[str, str, int]]) -> Iterator[Job]:
    """Jobs still to run, generated lazily, interleaved A/B per prompt and repeat."""
    for prompt in pset.prompts:
        for rep in range(1, repeats + 1):
            for key in ("A", "B"):
                if (prompt.id, key, rep) not in done:
                    yield Job(prompt, key, rep)


def record_ok(record: Mapping[str, Any]) -> bool:
    return record.get("status") == 200 and usable_envelope(record.get("response"))


def _error_code(status: int | None, exc: BaseException | None, envelope_ok: bool) -> str | None:
    """Coarse, server-independent error code; safe to publish."""
    if exc is not None:
        if isinstance(exc, TimeoutError) or "timed out" in str(exc).lower():
            return "timeout"
        return "connection"
    if status is None:
        return "connection"
    if 300 <= status < 400:
        return "redirect_not_followed"
    if status != 200:
        return f"http_{status}"
    if not envelope_ok:
        return "unusable_body"
    return None


@dataclass
class RunResult:
    sent: int
    total_requests: int
    remaining: int
    stop_reason: str


@dataclass
class _State:
    attempts: int
    sent: int = 0
    consecutive_errors: int = 0
    stop: str = ""
    active: int = 0


def _subset(pset: PromptSet, prompt_ids: Iterable[str] | None) -> PromptSet:
    if prompt_ids is None:
        return pset
    wanted = set(prompt_ids)
    unknown = wanted - {p.id for p in pset.prompts}
    if unknown:
        raise RunError(f"unknown prompt ids: {sorted(unknown)}")
    return PromptSet(
        name=pset.name,
        version=pset.version,
        sha256=pset.sha256,
        system_prompt=pset.system_prompt,
        tools=pset.tools,
        prompts=tuple(p for p in pset.prompts if p.id in wanted),
        categories=pset.categories,
    )


# --------------------------------------------------------------------------- run


def run(
    pset: PromptSet,
    builds: dict[str, Build],
    out_dir: Path,
    settings: Settings,
    *,
    transport: Transport = http_transport,
    environ: Mapping[str, str] | None = None,
    clock: Callable[[], float] = time.time,
    log: Callable[[str], None] = lambda _m: None,
    prompt_ids: Iterable[str] | None = None,
    compare: Mapping[str, str] | None = None,
    notes: Mapping[str, str] | None = None,
) -> RunResult:
    """Run (or resume) a paired run into ``out_dir``. Returns what was sent and why it stopped."""
    if not 1 <= settings.concurrency <= MAX_CONCURRENCY:
        raise RunError(f"concurrency must be 1..{MAX_CONCURRENCY}")
    if settings.repeats < 1:
        raise RunError("repeats must be at least 1")
    if settings.max_requests < 1:
        raise RunError("max_requests must be at least 1")
    if settings.max_tokens < 1 or settings.max_consecutive_errors < 1:
        raise RunError("max_tokens and max_consecutive_errors must be at least 1")
    if not math.isfinite(settings.timeout_s) or settings.timeout_s <= 0:
        raise RunError("timeout must be positive and finite")
    if not math.isfinite(settings.temperature):
        raise RunError("temperature must be finite")
    if set(builds) != {"A", "B"}:
        raise RunError("need exactly builds A and B")
    _check_extra_body(settings.extra_body)  # before creating files, reserving or dispatching a job
    environ = os.environ if environ is None else environ
    keys: dict[str, str | None] = {}
    for bkey, build in builds.items():
        if build.key_env:
            if not environ.get(build.key_env):
                raise RunError(f"build {bkey}: environment variable {build.key_env} is not set")
            keys[bkey] = environ[build.key_env]
            if len(keys[bkey] or "") < MIN_KEY_LEN:
                raise RunError(
                    f"build {bkey}: the key in {build.key_env} is shorter than {MIN_KEY_LEN} "
                    "characters, too short to be kept out of the run files reliably"
                )
        else:
            keys[bkey] = None
    guard = SecretGuard(k for k in keys.values() if k)
    pset = _subset(pset, prompt_ids)
    if not pset.prompts:
        raise RunError("no prompts selected")
    planned = [p.id for p in pset.prompts]
    setup = setup_for(pset, planned, builds, settings, compare, notes)
    try:
        guard.check(json.dumps(setup))
    except SecretLeak as err:
        raise RunError(
            "a configured API key appears in the run setup (URL, card, extra body)"
        ) from err

    for key, build in builds.items():
        try:
            url = urllib.parse.urlsplit(build.base_url)
            valid = (
                url.scheme in ("http", "https")
                and url.hostname
                and url.port != 0
                and url.username is None
                and not url.query
                and not url.fragment
                and not any(c.isspace() for c in build.base_url)
            )
        except ValueError:
            valid = False
        if not valid:
            raise RunError(
                f"build {key}: expected HTTP(S) URL without credentials, query or fragment"
            )
        if not build.model.strip():
            raise RunError(f"build {key}: empty model name")

    out_dir.mkdir(parents=True, exist_ok=True)
    for name in (".lock", "manifest.json", "responses.jsonl", "attempts.jsonl", "runlog.jsonl"):
        path = out_dir / name
        if path.is_symlink() or (path.exists() and not path.is_file()):
            raise RunError(f"{name}: expected a regular run file, not a link or directory")
    with directory_lock(out_dir):
        return _run_locked(
            pset, builds, out_dir, settings, setup, keys, guard, transport, clock, log
        )


def _run_locked(
    pset: PromptSet,
    builds: dict[str, Build],
    out_dir: Path,
    settings: Settings,
    setup: dict[str, Any],
    keys: dict[str, str | None],
    guard: SecretGuard,
    transport: Transport,
    clock: Callable[[], float],
    log: Callable[[str], None],
) -> RunResult:
    manifest_path = out_dir / "manifest.json"
    attempts_path = out_dir / "attempts.jsonl"
    responses_path = out_dir / "responses.jsonl"
    runlog_path = out_dir / "runlog.jsonl"

    def stamp() -> str:
        return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(clock()))

    if manifest_path.exists():
        old = read_record(manifest_path.read_text(encoding="utf-8"))
        if old.get("schema") != RUN_SCHEMA:
            raise RunError(
                f"{out_dir} holds a run of schema {old.get('schema')!r}; start a new one"
            )
        if not isinstance(old.get("setup"), dict):
            raise RunError("invalid manifest setup")
        if old.get("fingerprint") != fingerprint(old.get("setup", {})):
            raise RunError(f"{out_dir}: stored setup does not match its fingerprint")
        if old["fingerprint"] != fingerprint(setup):
            diffs = _setup_diffs(old.get("setup", {}), setup) or ["fingerprint"]
            raise RunError(
                f"{out_dir} holds a run with a different setup ({', '.join(diffs)}); "
                "resume with the same arguments or start a new run directory"
            )
    elif any(p.exists() for p in (attempts_path, responses_path)):
        raise RunError(f"{out_dir} has run files but no manifest; start a new run directory")
    else:
        manifest = {
            "schema": RUN_SCHEMA,
            "tool": f"toolcall-fidelity {__version__}",
            "created": stamp(),
            "fingerprint": fingerprint(setup),
            "setup": setup,
        }
        manifest_path.write_text(guard.check(json.dumps(manifest, indent=2)) + "\n", "utf-8")

    attempts = read_jsonl(attempts_path)
    records = read_jsonl(responses_path)
    validate_journal(attempts, records, set(setup["planned"]), settings.repeats)
    # A missing trailing newline is valid JSONL to read, but appending would
    # concatenate the next reservation/response with the final object.
    for path in (attempts_path, responses_path, runlog_path):
        if path.exists() and path.stat().st_size:
            with path.open("rb") as stream:
                stream.seek(-1, os.SEEK_END)
                if stream.read(1) != b"\n":
                    raise RunError(
                        f"{path.name}: missing final newline; check for a truncated write"
                    )
    done = {(r["prompt_id"], r["build"], r["rep"]) for r in records if record_ok(r)}
    answered = {r.get("attempt") for r in records}
    uncertain = sum(1 for a in attempts if a["attempt"] not in answered)
    session = 1 + sum(1 for e in read_jsonl(runlog_path) if e.get("event") == "start")
    jobs = plan(pset, settings.repeats, done)
    lock = threading.Lock()
    state = _State(attempts=len(attempts))

    with (
        attempts_path.open("a", encoding="utf-8") as attempts_fh,
        responses_path.open("a", encoding="utf-8") as responses_fh,
        runlog_path.open("a", encoding="utf-8") as runlog_fh,
    ):

        def runlog(event: str, **detail: Any) -> None:
            line = json.dumps({"t": stamp(), "event": event, **detail}, sort_keys=True)
            with lock:
                _append(runlog_fh, line, guard)

        def say(message: str) -> None:
            log(message if not guard.contains(message) else "[line withheld: contained a key]")

        remaining_now = sum(1 for _ in plan(pset, settings.repeats, done))
        runlog(
            "start",
            session=session,
            tool=f"toolcall-fidelity {__version__}",
            pending=remaining_now,
            attempts_before=len(attempts),
            uncertain_before=uncertain,
            **settings.session(),
        )

        def take() -> tuple[Job, int] | None:
            with lock:
                if state.stop:
                    return None
                job = next(jobs, None)
                if job is None:
                    return None
                if state.attempts >= settings.max_requests:
                    state.stop = "request cap reached"
                    return None
                state.attempts += 1
                attempt = state.attempts
                line = json.dumps(
                    {
                        "attempt": attempt,
                        "session": session,
                        "prompt_id": job.prompt.id,
                        "build": job.build_key,
                        "rep": job.rep,
                        "t": stamp(),
                    },
                    sort_keys=True,
                )
                _append(attempts_fh, line, guard, durable=True)  # journal before dispatch
                return job, attempt

        def send(job: Job, attempt: int) -> tuple[dict[str, Any], str | None]:
            build = builds[job.build_key]
            body = build_request(pset, job.prompt, build, settings)
            headers = {"content-type": "application/json"}
            key = keys[job.build_key]
            if key:
                headers["authorization"] = f"Bearer {key}"
            started = clock()
            status: int | None = None
            resp_headers: dict[str, str] = {}
            response: Any = None
            error_body: str | None = None
            exc: BaseException | None = None
            try:
                status, resp_headers, raw = transport(
                    build.endpoint(), headers, json.dumps(body).encode(), settings.timeout_s
                )
                text = raw.decode("utf-8", errors="replace")
                try:
                    response = strict_loads(text)
                except StrictJSONError:
                    response = None
                if status != 200 or not usable_envelope(response):
                    error_body = text[:2000]
            except Exception as err:  # transport failures are data, the run goes on
                exc = err
            ok = status == 200 and usable_envelope(response)
            code = _error_code(status, exc, ok)
            detail = f"{type(exc).__name__}: {exc}"[:300] if exc is not None else None
            record = {
                "attempt": attempt,
                "session": session,
                "prompt_id": job.prompt.id,
                "build": job.build_key,
                "rep": job.rep,
                "started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(started)),
                "elapsed_s": round(clock() - started, 3),
                "status": status,
                "error": code,
                "error_detail": detail,
                "request": body,
                "response": response if ok else None,
                "error_body": None if ok else error_body,
                "headers": {
                    k.lower(): v
                    for k, v in resp_headers.items()
                    if any(h in k.lower() for h in KEEP_HEADER_HINTS) and "key" not in k.lower()
                },
            }
            return record, code

        def work_loop() -> None:
            while True:
                taken = take()
                if taken is None:
                    return
                job, attempt = taken
                record, code = send(job, attempt)
                line = json.dumps(record, ensure_ascii=False, sort_keys=True)
                with lock:
                    if guard.contains(line):
                        # Server-controlled text (body, header, error) reflected a key: keep only
                        # the accounting, drop everything the server sent, and stop.
                        code = "secret_in_response"
                        stub = {
                            k: record[k]
                            for k in (
                                "attempt",
                                "session",
                                "prompt_id",
                                "build",
                                "rep",
                                "started",
                                "status",
                            )
                        }
                        stub |= {"error": code, "response": None, "request": None}
                        _append(responses_fh, json.dumps(stub, sort_keys=True), guard)
                        state.stop = state.stop or (
                            "a response contained a configured API key (not written)"
                        )
                    else:
                        _append(responses_fh, line, guard)
                    state.sent += 1
                    if code:
                        state.consecutive_errors += 1
                        if record["status"] in STOP_STATUSES and not state.stop:
                            state.stop = f"server answered {record['status']}"
                        elif (
                            state.consecutive_errors >= settings.max_consecutive_errors
                            and not state.stop
                        ):
                            state.stop = f"{state.consecutive_errors} consecutive errors"
                    else:
                        state.consecutive_errors = 0
                    sent_now = state.sent
                say(
                    f"{sent_now:>4}  {job.prompt.id:<22} {job.build_key} rep {job.rep}  "
                    f"{code or 'ok'}  {record['elapsed_s']:.1f}s"
                )

        def worker() -> None:
            try:
                work_loop()
            finally:
                with lock:
                    state.active -= 1

        threads = [threading.Thread(target=worker) for _ in range(settings.concurrency)]
        state.active = len(threads)
        for t in threads:
            t.start()
        # Wait on the worker counter, not Thread.join: an interrupted join can report a live
        # thread as finished on some Python versions, and a short sleep is safe to interrupt.
        while True:
            try:
                with lock:
                    if state.active == 0:
                        break
                time.sleep(0.05)
            except KeyboardInterrupt:  # Ctrl-C or SIGTERM (the CLI maps it): finish in-flight
                state.stop = state.stop or "interrupted"
        for t in threads:
            t.join()

        finished = {
            (r["prompt_id"], r["build"], r["rep"])
            for r in read_jsonl(responses_path)
            if record_ok(r)
        }
        remaining = sum(1 for _ in plan(pset, settings.repeats, finished))
        reason = state.stop or ("done" if remaining == 0 else "incomplete: rerun to retry failures")
        runlog(
            "stop",
            session=session,
            reason=reason,
            sent=state.sent,
            attempts=state.attempts,
            remaining=remaining,
        )
    return RunResult(
        sent=state.sent, total_requests=state.attempts, remaining=remaining, stop_reason=reason
    )
