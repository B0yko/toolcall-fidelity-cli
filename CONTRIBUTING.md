# Contributing to toolcall-fidelity

Use Python 3.11 or newer and uv. All checks below use the frozen examples or a local test server.
No provider credentials are needed.

```sh
uv sync --locked
uv run --offline ruff check .
uv run --offline ruff format --check .
uv run --offline mypy src
uv run --offline pytest -q
uv run --offline toolcall-fidelity report data/2026-12-pilot --check
uv run --offline python scripts/update_readme.py --check
```

For a scoring change, include a minimal pair of responses, the outcome you expect and a
control where the verdict should stay the same. For resume logic, test a crash between
reservation and response and check the total against the original request cap.

The shipped prompt set and pilot identify each other by digest. Put new prompts in a new
set rather than editing the pilot inputs. Explain changed results in [the method](docs/method.md)
and regenerate CLI excerpts with `uv run python scripts/update_readme.py`. Do not hand-edit
generated blocks. Use synthetic data for regressions; [SECURITY.md](SECURITY.md) explains why
an anonymized run can still contain private text.
