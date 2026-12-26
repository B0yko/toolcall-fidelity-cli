# Method

## What tool-call fidelity means

Two **builds** of one model are the same open weights served differently: another quantization,
another runtime (llama.cpp, vLLM, SGLang, MLX), another chat template, another tool-call parser.
**Tool-call fidelity** is the share of paired prompts on which the most frequent (modal) outcome
of build B agrees with that of build A: the same tools, the same number of calls, arguments equal
after canonical JSON (designated free-text fields by JSON type), or both answering in plain text.
Unusable outputs never agree.

Fidelity is a property of a *pair of builds*. It says nothing about which build is better in
general, and nothing about model quality outside tool calls. A high fidelity with two equally wrong
builds is possible; the "matches expected call" line exists to show that case.

## One variable at a time

To isolate a change in one dimension, hold the others fixed. Every run records a
**build comparison** over five dimensions, `weights`, `runtime`, `quantization`, `chat_template`
and `tool_parser`: for each, whether A and B are `same`, `differs` or `unknown`, with an optional
note. It comes from the per-build cards given to `run` (`--card-a`, `--card-b`: equal values are
`same`, different ones `differs`, a missing value `unknown`) and from declarations
(`--compare quantization=differs runtime=same`, `--note ...`). A declaration can supply a missing
comparison or mark another difference, but cannot undo a known difference between cards.

A headline needs exactly one differing dimension, none unknown and all planned prompts complete.
If a build reports different model IDs across successful requests, the run also stays a pilot.
`anonymize` drops the cards and model IDs but keeps the comparison and a flag for mixed IDs.
An unchanged label cannot establish which weights actually ran. The gate checks the consistency
of the records. It cannot verify the operator's declarations or detect unreported server changes.

## The prompt set

`src/toolcall_fidelity/data/prompts/v1/` is frozen: 86 prompts over 26 tools with strict JSON
Schemas (`additionalProperties: false`, enums, integers vs digit strings, booleans, nested objects,
arrays, optional fields), 11 categories, two parallel calls in one category, plain-text answers in
another. Every prompt states every required value, so each has exactly one expected set of calls
(`expect.calls`); free-text fields are listed in `expect.loose_keys` and checked by type only. The
set's SHA-256 (over `meta.json`, `toolbox.json`, `prompts.jsonl`) is written into every run and
checked by `report`. Any change makes a new version folder.

## The request

For each prompt, both builds receive the same body: one shared system message, the prompt's
messages and tools, `tool_choice: "auto"`, `temperature: 0`, `seed: 1234` (omit with `--no-seed`),
`max_tokens: 1024`, `stream: false`, plus any `--extra-body` (applied to both sides identically;
the pilot used it to turn thinking off). Only the `model` field may differ. The extra body must
be a strict JSON object with unique keys. It can add fields, not replace these request fields.

Each prompt is sent **3 times per build** by default (`--repeats`). Concurrency is 1 or 2.
Omitting `--only` selects all prompts. Supplying it requires non-empty comma-separated IDs.

## The run directory and its guarantees

- **One setup per directory.** `manifest.json` is written once with the setup: prompt set hash,
  the planned prompt ids, the request settings, each build's label, URL, model id and card, and
  the build comparison, plus the setup's SHA-256 fingerprint. A resume with any difference (a
  card, a declared status, the prompt selection, a request setting) is refused, naming the fields
  that differ, never their values. Session limits (cap, concurrency, timeout) may change between
  sessions; each session's limits are logged in `runlog.jsonl`. The report shows cap and concurrency.
- **Offline consistency checks.** Resume and report verify the stored setup fingerprint. The
  legacy pilot and older anonymized exports lack one. For every successful record, including
  legacy data, the report rebuilds the request for its prompt and side and checks the recorded
  body, ignoring JSON key order. This can catch accidental edits, not prove provenance.
- **The cap holds across crashes and overlapping invocations.** A session holds an exclusive lock
  on the directory (`.lock`); a second invocation is refused. Every attempt is appended to
  `attempts.jsonl` and flushed to disk before the request is sent, and the cap (default 1,000)
  counts those lines. An attempt with no response record (the process died in flight) is reported
  as *uncertain* and still counts. Jobs are generated lazily, one at a time, under the cap.
- **Success means a usable envelope.** A request succeeds when the status is 200 and the body is
  strict JSON with a first choice whose message is an object (`normalize.usable_envelope`). Capture,
  the consecutive-error stop, resume and analysis share that one predicate: a non-JSON 200 or an
  empty `choices` list is an error, counts toward the stop after 5 in a row, and is retried on
  resume. A session also stops on an HTTP 429 or 503, on Ctrl-C or SIGTERM (in-flight requests
  finish first).
- **Coverage.** `report` lists planned, complete, incomplete (attempted, not complete) and
  not-attempted prompts. A journal entry counts as an attempt even before a response arrives.
  A partial run's `--claim` also shows how many planned prompts were complete.
- **Credentials.** A key is read from the environment variable named for each build and sent only
  in the `Authorization` header of a POST to the configured URL. Redirects are not followed (a
  3xx is recorded as `redirect_not_followed`; set the final URL yourself) and environment proxies
  are not used, so the key never leaves the named origin. Keys shorter than 8 characters are
  refused. Every line written to the run files or the console is checked for the key (also in its
  JSON-escaped form, including strings inside encoded tool arguments) first. A response,
  header, error body or exception text that reflects it is
  not written: the record keeps only the accounting (`secret_in_response`) and the run stops.

A change in `response.model` or in a reported `X-Served-Model` header within a build blocks a headline.
These sources are checked separately: a request alias and a deployment ID can differ consistently. Request IDs
are not model identities. The export keeps the mixed-run flag and drops the private header values. This cannot
detect an unreported change.

## From a response to an outcome

Each response becomes one outcome (`normalize.py`). Only the first two are **usable**:

| Kind | Meaning |
|---|---|
| `calls` | structured tool calls, each with a name and arguments that parse strictly as a JSON object |
| `no_call` | a non-empty plain-text answer that ended normally |
| `leaked_call` | no structured call, but the text carries one (DeepSeek, Hermes/Qwen, Llama, Mistral markers or a bare `{"name": ..., "arguments": ...}`): the parser missed it. The leaked name and arguments are kept when readable, so two different leaks differ |
| `malformed` | blank name, malformed call item, missing or invalid arguments (including duplicate keys and nonfinite numbers), a non-text answer, a call finish without a structured call, or an interrupted or unknown finish reason |
| `truncated` | `finish_reason` is `length` or `content_filter`, whatever the message holds |
| `empty` | no call and no text |
| `error` | no usable envelope, transport or HTTP error, non-JSON body or no choice |

For compatibility with older endpoints, a missing or null finish reason leaves the message to be scored by its
shape. The recognized reasons are `stop`, `end_turn`, `tool_calls`, `function_call` and the truncation cases above.
An explicit abort or error cannot earn credit, even when the response contains plausible text or a complete call.
A call-shaped object in plain text is still a leak if its arguments cannot be parsed; key order does not matter.
Malformed message envelopes use a digest of the message and finish reason for modal voting. Two distinct
invalid shapes cannot outvote a usable answer just because they share an error category.

Run files come from the JSON writer. On replay, duplicate keys, nonfinite numbers and decimals that would
change value when read and written as floats invalidate the record. This check is separate from exact decimal
comparison of the JSON arguments embedded as strings in tool calls.

**An unusable outcome never agrees with anything, not even with an identical one.** Two builds
that leak the same call as text share a failure, not a call; the report counts such prompts as
"same unusable output" and classifies them `invalid_output`.

An outcome's **signature** is its kind plus its calls as canonical JSON: keys sorted, no
whitespace, parallel calls sorted (their order carries no meaning for independent calls), and
numbers in one exact decimal spelling. In JSON-string arguments, `1`, `1.0` and `1e0` agree,
but `1.0000000000000001` is not `1` and fails an integer schema. Numeric constraints use rational
arithmetic rather than rounding the argument to a float. To bound expansion, decimal literals
with a point or exponent may use at most 4,096 places on either side of the decimal point after
expansion. Out-of-range values are malformed; integer literals also obey Python's digit limit.
Nonstandard object-valued arguments undergo the response's ordinary double-precision parse.

Free-text fields listed in a prompt's `expect.loose_keys` (a ticket body, a special request;
4 of 86 prompts) are replaced by their JSON type (`<string>`) once, on the raw outcome. Wording
can vary but a number where text belongs is still a difference. Agreement on exact
arguments, without this masking, is reported next to it. Schema validity and the expected-call
check run on the raw values. Prompts with an `error` outcome on either side are incomplete and left
out of the paired numbers.

## Numbers

- **Modal outcome**: the most frequent signature among a build's repeats of one prompt; ties go to
  the one seen at the lowest repeat number. Its first raw occurrence is the representative that is
  scored, shown and classified.
- **Agreement** (called tool-call fidelity when the confound check allows a headline): share of
  complete prompts where the modal outcomes of A and B agree. 95% CI by paired bootstrap over
  prompts (10,000 resamples, seed 20261206). The same share on exact arguments is printed with it.
  With only one complete prompt, every resample would be identical. In that case the report
  gives descriptive rates but no bootstrap intervals or noise verdict (`null` in JSON).
- **Noise floor**: share of complete prompts where all repeats of one build agree with each other,
  per build. This measures repeat unanimity, not the expected rate of agreement between modal
  outcomes. With one repeat it is not observable and reads `n/a`.
- **Pairwise agreement**: per prompt, the share of agreeing pairs, across builds (each A repeat
  with each B repeat) and within each build (each unordered pair of its repeats). Under independent
  draws from the same distribution per prompt, both rates have the same expectation. For R repeats,
  let C count agreeing cross pairs and A, B count agreeing within-build pairs. The **gap**
  `cross - (within A + within B) / 2` equals `[C(R-1) - (A+B)R] / [R²(R-1)]`. The bootstrap sums
  integer numerators so a zero gap cannot turn negative through floating-point cancellation.
  An interval entirely below zero reports **excess divergence detected**; otherwise **no excess
  divergence detected**. This rule does not test equivalence or generalize to a workload.
- **Schema-valid** and **matches expected call**: per build on the modal representative, compared
  with an exact McNemar test (two-sided binomial on the discordant prompts) and, for the second, a
  bootstrap CI on B minus A. Validity over all repeats is in `summary.json`.
- **Claim.** `report --claim` prints the one-sentence result, generated from these numbers; the
  README quotes it through `scripts/update_readme.py`, which CI checks.

## Failure classes

Each diverging prompt gets one primary class (`diff.py`), in this order of precedence:

| Class | Example |
|---|---|
| `invalid_output` | either side is unusable (leaked, malformed, truncated, empty), identical or not |
| `call_vs_no_call` | one side called a tool, the other answered in text |
| `call_count` | two parallel calls against one |
| `different_tool` | `search_flights` against `book_flight` |
| `type_drift` | `7` against `"7"`, `true` against `"true"`, `"02115"` against `2115` (leading zero lost), `"1e0"` against `1`; a free-text field with another JSON type |
| `key_set` | an optional field sent by one side only |
| `value` | same keys and types, different values |
| `ambiguous_alignment` | parallel calls to one tool that can be paired in several equally good ways with different results |

`type_drift` compares the exact text form of scalars: two values of different JSON types whose
forms read the same (a string that spells a JSON number is compared as that number) drift; anything
else is a `value` difference. Paths name the argument (`tool.key.sub[0]`).

**Parallel calls** to the same tool are aligned before they are compared: identical calls cancel
first (as multisets), then the remaining calls of each tool are paired to minimise the number of
differing argument paths (every pairing is tried, up to 6 calls per tool). If several pairings tie
with different results, the class is `ambiguous_alignment` and no path is invented.

## Re-running the analysis

Generation cannot always be repeated (the builds may be gone), so the run directory keeps every
raw request and response. `toolcall-fidelity report RUN_DIR` recomputes every number from them in
a few seconds, offline; `report --check` verifies that the committed `report.txt` and
`summary.json` reproduce byte for byte, and CI runs it.
