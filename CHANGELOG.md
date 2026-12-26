# Changelog

All notable changes to this project are documented in this file.

## 0.1.2 · 2026-12-26

- Check recorded requests against the frozen setup, reject core overrides and empty selections,
  and preserve mixed-model warnings across anonymization.
- Use integer pair counts for the gap, suppress prompt-bootstrap inference on a single prompt,
  and keep small McNemar p-values visible. Standalone claims flag incomplete coverage.
- Preserve decimal precision in comparisons and schema checks. Reject unusable message shapes
  and recognize bare JSON calls regardless of key order.
- Check report bytes and reject handwritten benchmark quantities in README prose.

## 0.1.1 (tagged 2026-12-06, not yet released)

- The README labels the prompt-set block with the command that prints it (`prompts`; `--list` adds all 86 prompts).
- The `demo` footer gives the from-source command (`uv run toolcall-fidelity report data/2026-12-pilot`).
- Report and CLI text: singular and plural counts agree with the number; a long plain-text answer is cut at a word and
  ends with `...`.

## 0.1.0 (tagged 2026-12-06, not yet released)

- Frozen prompt set v1: 86 tool-call prompts over 26 strict-schema tools in 11 categories, each with one expected set
  of calls.
- `run`: the same request to two OpenAI-compatible endpoints, 3 repeats per build, concurrency at most 2.
  - One setup per run directory with a fingerprint (build cards, comparison, planned prompts, request settings); a
    resume with any change is refused. A directory lock and an attempts journal written before each request keep the
    request cap (default 1,000) across crashes and overlapping invocations; each session's limits are logged.
  - A request succeeds only with a usable envelope (strict JSON, a choice with a message); the same rule drives the
    consecutive-error stop, resume and analysis. Stops on HTTP 429/503, Ctrl-C or SIGTERM.
  - Keys come from a named environment variable and go only to the configured URL: no redirects followed, no
    environment proxy. Every line written is checked for the keys; a reflected key is never written and stops the run.
- `report`: everything recomputed offline from the raw responses: coverage (planned, complete, incomplete, not
  attempted), agreement with a paired bootstrap CI and on exact arguments, the within-build noise floor (`n/a` with
  one repeat), the cross-vs-within gap ("excess divergence detected" or "no excess divergence detected", never
  equivalence), schema validity and expected-call match with exact McNemar tests, failure classes, per-category
  agreement. `--check` verifies byte-for-byte reproduction; `--claim` prints the one-sentence result.
- Scoring: unusable outputs (leaked, malformed, truncated, empty) never count as agreement; leaked calls keep their
  name and arguments; strict, lossless JSON numbers; free-text fields compared by JSON type; parallel calls aligned by
  multiset cancellation, then minimum difference, ties reported as `ambiguous_alignment`.
- Build comparison (same, differs or unknown per dimension) and a confound check: a headline only when exactly one of
  weights, runtime, quantization, chat template and tool parser differs, none is unknown and every planned prompt is
  complete.
- `anonymize`: a shareable copy built from allowlisted fields into a new or empty directory; it refuses when an
  identifier occurs in prompts or model output and unless the copy reproduces every number.
- `demo`: replays a recorded 20-prompt fixture offline.
- A confounded pilot on two builds of DeepSeek-V4.1-Flash (`data/2026-12-pilot`).
