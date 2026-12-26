# How to reproduce

## Every benchmark number in the README, offline

```bash
git clone https://github.com/B0yko/toolcall-fidelity-cli.git toolcall-fidelity
cd toolcall-fidelity
uv run toolcall-fidelity demo                                   # the 20-prompt fixture
uv run toolcall-fidelity report data/2026-12-pilot              # the full pilot
uv run toolcall-fidelity report data/2026-12-pilot --check      # byte-for-byte against report.txt and summary.json
uv run python scripts/update_readme.py --check                  # README outputs equal the commands' real output
uv run python scripts/make_fixture.py data/2026-12-pilot /tmp/fx  # the fixture is the documented slice
```

CI runs these checks on pushes to main. Run `uv run python scripts/update_readme.py` without
`--check` to refresh both the project README and the prompt-set README. Keep measurements in
the generated blocks. The script rejects numerical copies in prose, excluding command examples,
links, ordered steps, dates, versions and identifiers. The [pilot tests](../tests/test_pilot_claims.py) check the examples.

## A new run on your own two builds

Any two OpenAI-compatible endpoints work: llama.cpp `llama-server --jinja`, vLLM or SGLang with a
tool parser, `mlx_lm.server`, a hosted gateway. Fill in the build cards (or declare the comparison
with `--compare`) so the confound check can decide whether the run may carry a headline:

```bash
export KEY_A=...   # only if the server wants a key; the variable name is passed, never the key
uv run toolcall-fidelity run \
  --a http://127.0.0.1:8080 --model-a my-model-q8 --key-env-a KEY_A \
  --b http://127.0.0.1:8081 --model-b my-model-q4 \
  --card-a weights=org/model runtime="llama.cpp b9000" quantization=Q8_0 chat_template=gguf-embedded tool_parser=llama.cpp \
  --card-b weights=org/model runtime="llama.cpp b9000" quantization=Q4_K_M chat_template=gguf-embedded tool_parser=llama.cpp \
  --out runs/my-q8-vs-q4 --concurrency 2
uv run toolcall-fidelity report runs/my-q8-vs-q4 --write
```

86 prompts x 3 repeats x 2 builds = 516 requests, under the default cap of 1,000. The run resumes
if interrupted (`run` again with the same arguments). For a reasoning model, turn thinking off the
same way on both sides, for example `--extra-body '{"chat_template_kwargs":{"enable_thinking":false}}'`.
The extra body cannot override core fields like model, messages, tools or seed.

To export a copy without endpoint addresses, model IDs, timings, raw errors or build cards,
specify a new or empty directory:

```bash
uv run toolcall-fidelity anonymize runs/my-q8-vs-q4 runs/my-q8-vs-q4-shareable
```

The copy keeps the build comparison and any warning about mixed model IDs, but not the IDs.
`anonymize` re-scores it and checks for identifying strings, including explicit `--scrub` values
in literal and JSON-escaped form. It also checks decoded strings inside JSON-encoded tool
arguments, including object keys. A match blocks export rather than altering the measurement.
This is a string check, not a guarantee of anonymity. Read the retained prompts, model output
and any custom request fields or notes before sharing.

## How the pilot was made

`data/2026-12-pilot` is the anonymized copy of one run made on 2026-12-06 between 15:22 and 16:08
UTC with the `run` command above, concurrency 2, cap 1,000, against two builds of
DeepSeek-V4.1-Flash. The raw copy stays private; `anonymize` produced the committed one (build
comparison only, no build details) with the schema-1 runner of that day, then `report --write`, `make_fixture.py` and
`update_readme.py`.
