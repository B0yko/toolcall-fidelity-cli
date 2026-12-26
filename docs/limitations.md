# Limitations

- **The pilot is confounded.** The two builds in `data/2026-12-pilot` differ in every recorded
  dimension: weights (one is an edited variant of the same base weights), runtime, quantization,
  prompt format and tool parser. Its agreement numbers test the instrument; they do not show what a
  quantization or a runtime does to tool calls. The builds are described only by which dimensions
  differ.
- **One model family.** v0.1 has one pilot on one model. Whether tool-call fidelity behaves the same
  for other families is open.
- **Temperature 0 is not determinism.** Batched inference, speculative decoding and prefix caches
  can change outputs between identical requests. The repeats measure that noise instead of
  assuming it away.
- **The prompt set is small and synthetic.** 86 prompts written for this purpose, everyday-domain
  tools, English only. The bootstrap varies prompt composition, not the recorded repeats. A
  few influential prompts or identical rows can yield unstable or even zero-width intervals.
  They do not measure uncertainty about a fresh inference run. Shared caches and batching can
  also correlate repeats and invalidate the independent-draw interpretation of the gap.
  The runner queues A before B in each repeat. A time-dependent change in load could affect
  the sides differently. Interpret the interval as descriptive, not a calibrated test on
  arbitrary subsets.
- **Canonical comparison is strict.** `"2027-03-14T09:00"` and `"2027-03-14T09:00:00"` count as a
  `value` difference; the parallel-call order is ignored. Both choices are documented in
  `docs/method.md`.
- **Leaked-call detection is pattern based.** A parser miss in a format the patterns do not know
  can read as `no_call`. The patterns include DeepSeek DSML, Hermes/Qwen, Llama 3.x, Mistral and
  bare JSON. A quoted example of a tool call in plain text can also trigger a match.
- **"No excess divergence detected" is not equivalence.** The gap test can only detect a
  divergence larger than the repeat noise on these prompts. No equivalence margin is pre-specified,
  and the fixed synthetic prompts are not a sample of any workload.
- **Free-text fields are masked.** On the 4 prompts with designated free-text fields, agreement
  compares their JSON type, not their wording; agreement on exact arguments is printed next to it.
- **Numeric limits.** The standard JSON-string arguments retain decimal precision within the
  [parser limits](method.md#from-a-response-to-an-outcome). Object-valued arguments instead
  go through the ordinary double-precision response parser.
- **Provenance.** The recorded setup, requests and model IDs can contradict each other, but
  consistent records do not authenticate a build. An anonymized run cannot recover private
  IDs. Only new exports preserve a warning when the source reports multiple IDs on a side.
- **No speed, cost or load numbers.** The runner records elapsed time per request for the log only;
  v0.1 makes no latency or cost claim.
- **Not a model-quality benchmark.** "Matches expected call" is a sanity line for the paired diff,
  not a leaderboard; use BFCL or tool-eval-bench for accuracy.
