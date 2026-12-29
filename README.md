# toolcall-fidelity

[![CI](https://github.com/B0yko/toolcall-fidelity-cli/actions/workflows/ci.yml/badge.svg)](https://github.com/B0yko/toolcall-fidelity-cli/actions/workflows/ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue)](LICENSE)

Do two local builds of the same model make the same tool calls?

In the [recorded pilot](#results-a-confounded-pilot), build A proposed `book_hotel`. Build B
declined the same booking in plain text. The builds differed in every recorded dimension, so
the pilot cannot tell us whether quantization caused that difference.

**toolcall-fidelity** sends identical prompts to two OpenAI-compatible endpoints and measures
how often their most frequent (modal) outcomes agree. That share is **tool-call fidelity**.
Plain answers agree regardless of wording, and both builds can agree on a wrong call.
The report scores expected calls separately and compares differences between builds with
variation across repeats of each build.

From `uv run toolcall-fidelity report data/2026-12-pilot --claim`:

<!-- out:claim -->
> Pilot (confounded, no headline): same modal outcome on 85/86 prompts with designated free-text fields masked (84/86 on exact arguments); paired gap CI -3.5 to +0.8 pp: no excess divergence detected, not equivalence.
<!-- /out:claim -->

## Offline demo

```bash
git clone https://github.com/B0yko/toolcall-fidelity-cli.git toolcall-fidelity && cd toolcall-fidelity
uv run toolcall-fidelity demo
```

The first install may need network access. The demo itself runs offline without an API key
or a model. It replays a slice selected to show a disagreement and repeat noise, so the
numbers below describe that slice, not the full pilot.

<!-- out:demo -->
```text
toolcall-fidelity demo: recorded fixture, 20 prompts (replayed offline)
=======================================================================
prompt set  toolcall-fidelity-v1 1.0.0 (sha256 babc95191b38), 20 prompts x 3 repeats per build
coverage    20 planned: 20 complete, 0 incomplete, 0 not attempted
requests    120 attempted (120 ok, 0 uncertain)
sessions    1: cap 1000, concurrency 2

Builds: A = build A, B = build B
  weights        differs   one build is an edited variant of the same base weights
  runtime        differs
  quantization   differs
  chat_template  differs   no template file ships with the weights; each runtime applies its own
  tool_parser    differs   each runtime parses tool calls with its own parser
Confound check: confounded (differs in weights, runtime, quantization, chat_template, tool_parser): pilot only, no headline

Pilot (confounded, no headline): same modal outcome on 19/20 prompts with designated free-text fields masked (18/20 on exact arguments); paired gap CI -15.0 to +3.3 pp: no excess divergence detected, not equivalence.

Compared 20 prompts
  Agreement (pilot)          95.0%    19/20  95% CI [85.0, 100.0]   noise floor A 95.0%, B 95.0%
  Exact-argument agreement   90.0%    18/20  free-text fields not masked (1 prompt has them)
  Same unusable output           0  prompts, never counted as agreement
  Pairwise agreement        cross 92.8%, within A 96.7%, within B 96.7%
  Gap (cross - within)       -3.9 pts  95% CI [-15.0, +3.3]  -> no excess divergence detected (not equivalence)
  Schema-valid              A 100.0%, B 100.0%   McNemar p=1.000 (A only 0, B only 0)
  Matches expected call     A 100.0%, B 95.0%   B-A -5.0 pts [-15.0, +0.0], McNemar p=1.000

Outcome kinds (modal per prompt)
        calls     no_call leaked_call   malformed   truncated       empty
A          20           0           0           0           0           0
B          19           1           0           0           0           0

Diverging prompts by failure class (1 of 20)
  call_vs_no_call        1

Agreement by category
  enum             8/8   100.0%
  int_vs_string   10/11   90.9%
  multi_turn       1/1   100.0%

Diverging pair: int_vs_string-006 (int_vs_string), class call_vs_no_call
  prompt: I need three standard rooms in Calder Point for a group of eleven, checking in 2027-02-10 and out 2027-02-12.
  A: book_hotel({"check_in": "2027-02-10", "check_out": "2027-02-12", "city": "Calder Point", "guests": 11, "room_type": "standard", "rooms": 3})
  B: (text) I can't complete that booking as specified. Three standard rooms can't accommodate...

The fixture is a slice of the pilot picked to include divergence and noise (scripts/make_fixture.py),
so its numbers describe the slice. Full pilot: uv run toolcall-fidelity report data/2026-12-pilot
```
<!-- /out:demo -->

## Install

You need [uv](https://docs.astral.sh/uv/) and Python 3.11 or newer (uv fetches one if needed).
The package is not on PyPI yet; install from source:

```bash
git clone https://github.com/B0yko/toolcall-fidelity-cli.git toolcall-fidelity
cd toolcall-fidelity
uv run toolcall-fidelity --help
```

## Check a run offline

From the checkout, these commands read the frozen prompts and the recorded pilot. They do
not contact a model server.

```bash
uv sync --locked
uv run --offline toolcall-fidelity prompts --list --json
uv run --offline toolcall-fidelity report data/2026-12-pilot --check --json
```

The check prints `{"current": true, "stale": []}` if the committed files match. A stale
report names the files and exits nonzero. A match means the arithmetic reproduces; it says
nothing about which build setting caused a difference.

## Usage

Compare two builds you serve yourself, behind any OpenAI-compatible endpoint (llama.cpp
`llama-server --jinja`, vLLM or SGLang with a tool parser, `mlx_lm.server`):

```bash
uv run toolcall-fidelity run \
  --a http://127.0.0.1:8080 --model-a my-model-q8 \
  --b http://127.0.0.1:8081 --model-b my-model-q4 \
  --card-a weights=org/model runtime="llama.cpp b9000" quantization=Q8_0 chat_template=gguf-embedded tool_parser=llama.cpp \
  --card-b weights=org/model runtime="llama.cpp b9000" quantization=Q4_K_M chat_template=gguf-embedded tool_parser=llama.cpp \
  --out runs/q8-vs-q4 --concurrency 2
uv run toolcall-fidelity report runs/q8-vs-q4
```

- `run` repeats each prompt on both builds with the same settings. It journals every attempt
  against the request cap before sending it. You can resume with different session limits,
  but not a different setup. See [request defaults and limits](docs/method.md#the-request).
  If a server needs a key, pass its environment variable name with `--key-env-a` or
  `--key-env-b`. The runner follows no redirects and uses no proxies.
  `--json` prints `sent`, `total_requests`, `remaining` and `stop_reason` on stdout.
  Progress goes to stderr. A session with jobs left exits nonzero.
- `report` checks the recorded requests against the setup and recomputes the scores from the
  responses. `--write` saves `report.txt` and `summary.json`, `--check` verifies both byte for
  byte, and `--json` prints the summary unless paired with `--check`. The current raw format
  pairs each response with a journal reservation, even when replies arrive out of order.
  A reservation without a reply counts against the cap. A duplicate or unmatched reply
  stops replay and resume.
- `anonymize RUN OUT` writes to a new or empty directory. It removes endpoints, model IDs,
  headers, timings, raw errors and build cards. It checks for identifying strings and re-scores
  the copy. Read the retained prompts, model output and custom request fields before sharing.
- `prompts` summarises the frozen prompt set. Add `--list` to see what each prompt probes:

<!-- out:prompts -->
```text
toolcall-fidelity-v1 1.0.0  sha256 babc95191b38300e
86 prompts, 26 tools
  array              8  Arrays of strings or objects with order and per-item values preserved.
  boolean            8  Flags phrased as on/off, negations or adjectives become JSON booleans.
  enum               8  Values phrased in natural language must map to the exact enum member.
  int_vs_string     12  Digit strings with leading zeros stay strings; counts given as words become integers.
  multi_turn         4  The next call depends on a previous tool result in the conversation.
  nested_object      8  Arguments that must be built as objects two or three levels deep.
  no_call            8  Tools are offered but the right answer is plain text with no call.
  number             6  Decimals, negatives, separators and amounts in words become exact JSON numbers.
  optional_fields    8  Optional fields appear only when the user asks for them.
  parallel_calls     8  Two independent calls are expected in a single assistant turn.
  tool_selection     8  Similar tools are offered and only one fits the request.
```
<!-- /out:prompts -->

## How it works

1. **Same request to both builds.** Only the `model` field may differ. The system message,
   user messages, tool schemas, sampling settings and extra fields are shared.
2. **Outcomes.** Usable outputs are structured calls and plain answers. A leaked call,
   malformed response, interrupted generation or empty answer never earns agreement, even
   with an identical failure. Transport errors leave a prompt incomplete. Canonical JSON
   ignores whitespace, key order and equivalent decimal spellings. Designated free-text
   fields compare by JSON type. The report also shows agreement on exact arguments.
3. **Repeat noise.** The noise floor is the share of prompts where all repeats of a build
   agree. The gap compares pairwise agreement across builds with the average pairwise
   agreement within each build. Its confidence interval resamples whole prompts.
4. **Failure classes.** Every diverging prompt is classified: `invalid_output`,
   `call_vs_no_call`, `call_count`, `different_tool`, `type_drift`, `key_set`, `value`, or
   `ambiguous_alignment` when parallel calls can be paired in several equally good ways.
5. **One variable at a time.** The build cards or `--compare` record differences in weights,
   runtime, quantization, chat template and tool parser. A headline needs exactly one known
   difference, no unknowns, complete coverage of the planned prompts and no switch of
   reported model ID within either build. The cards are declarations, not proof of identity.

Definitions and statistics: [docs/method.md](docs/method.md).

## Results: a confounded pilot

The pilot used two builds of DeepSeek-V4.1-Flash on 2026-12-06. The shared records replace
model IDs with labels. They let you check the requests and the scoring, not the builds'
identities. The comparison below lists what changed between them.

```bash
uv run toolcall-fidelity report data/2026-12-pilot
```

<!-- out:pilot -->
```text
toolcall-fidelity report
========================
prompt set  toolcall-fidelity-v1 1.0.0 (sha256 babc95191b38), 86 prompts x 3 repeats per build
coverage    86 planned: 86 complete, 0 incomplete, 0 not attempted
requests    516 attempted (516 ok, 0 uncertain)
sessions    2: cap 1000, concurrency 2; cap 1000, concurrency 2

Builds: A = build A, B = build B
  weights        differs   one build is an edited variant of the same base weights
  runtime        differs
  quantization   differs
  chat_template  differs   no template file ships with the weights; each runtime applies its own
  tool_parser    differs   each runtime parses tool calls with its own parser
Confound check: confounded (differs in weights, runtime, quantization, chat_template, tool_parser): pilot only, no headline

Pilot (confounded, no headline): same modal outcome on 85/86 prompts with designated free-text fields masked (84/86 on exact arguments); paired gap CI -3.5 to +0.8 pp: no excess divergence detected, not equivalence.

Compared 86 prompts
  Agreement (pilot)          98.8%    85/86  95% CI [96.5, 100.0]   noise floor A 98.8%, B 98.8%
  Exact-argument agreement   97.7%    84/86  free-text fields not masked (4 prompts have them)
  Same unusable output           0  prompts, never counted as agreement
  Pairwise agreement        cross 98.3%, within A 99.2%, within B 99.2%
  Gap (cross - within)       -0.9 pts  95% CI [-3.5, +0.8]  -> no excess divergence detected (not equivalence)
  Schema-valid              A 100.0%, B 100.0%   McNemar p=1.000 (A only 0, B only 0)
  Matches expected call     A 98.8%, B 97.7%   B-A -1.2 pts [-3.5, +0.0], McNemar p=1.000

Outcome kinds (modal per prompt)
        calls     no_call leaked_call   malformed   truncated       empty
A          78           8           0           0           0           0
B          77           9           0           0           0           0

Diverging prompts by failure class (1 of 86)
  call_vs_no_call        1

Agreement by category
  array              8/8   100.0%
  boolean            8/8   100.0%
  enum               8/8   100.0%
  int_vs_string     11/12   91.7%
  multi_turn         4/4   100.0%
  nested_object      8/8   100.0%
  no_call            8/8   100.0%
  number             6/6   100.0%
  optional_fields    8/8   100.0%
  parallel_calls     8/8   100.0%
  tool_selection     8/8   100.0%
```
<!-- /out:pilot -->

The [pilot tests](tests/test_pilot_claims.py) check these examples against the recorded responses:

- On `int_vs_string-006`, build A proposed a booking and build B declined it because of room
  capacity. Neither the runner nor the demo executes tool calls.
- On `multi_turn-001`, both builds sometimes added `refund_method`. Comparing just the first
  response from each build would have counted this as a difference between them.
- On `int_vs_string-003`, the builds worded a ticket body differently. That explains the gap
  between agreement with free text masked and agreement on exact arguments.
- On `tool_selection-003`, both added `include_hourly: false` without being asked. They agreed
  with each other and missed the expected call.
- Across the recorded repeats, the schema checks passed and no cross-build pair received the
  `type_drift` classification.

## Limitations

These synthetic English prompts do not represent a production workload. The pilot's gap
interval includes zero; that does not establish equivalence. Isolating quantization would
require holding the other build settings fixed. See [limitations](docs/limitations.md).

## Related work

Read on 2026-12-06:

- [SeraphimSerapis/tool-eval-bench](https://github.com/SeraphimSerapis/tool-eval-bench) (MIT)
  scores tool-calling quality across serving stacks. Here the question is how often the builds
  agree, compared with their own repeat noise.
- [Berkeley Function Calling Leaderboard](https://github.com/ShishirPatil/gorilla) (gorilla,
  Apache-2.0) benchmarks function-calling accuracy across models.
- [akshayaggarwal99/quant-tool-calling](https://github.com/akshayaggarwal99/quant-tool-calling)
  (MIT): a k-quant ladder on BFCL, accuracy per quantization level.
- [devYRPauli/willitcall](https://github.com/devYRPauli/willitcall) (MIT): a compatibility matrix
  of tool calling across local models, quantizations and servers.
- [arXiv:2610.34241](https://arxiv.org/abs/2610.34241) (V. Jain, 2026-10-25), an experience report
  across vLLM, SGLang, llama.cpp and MLX: "Models behind a nominally compatible endpoint still
  differed in tool-call formatting". toolcall-fidelity turns that observation into a paired,
  re-runnable measurement.

## Reproduce

[Reproduce the benchmark results offline](docs/reproduce.md). CI runs
`uv run toolcall-fidelity report data/2026-12-pilot --check` and
`uv run python scripts/update_readme.py --check` against the committed data.

## Citation

See [CITATION.cff](CITATION.cff).

## License

Apache-2.0. Author: Andrii Boiko, [boiko.ai](https://boiko.ai/).
