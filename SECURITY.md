# Security policy

## Reporting a vulnerability

Please report security issues privately through GitHub's
[Security Advisories](https://docs.github.com/en/code-security/security-advisories/guidance-on-reporting-and-writing/privately-reporting-a-security-vulnerability)
for this repository ("Security" tab, "Report a vulnerability") rather than in a public issue.
Include what you found, how to reproduce it and its impact.

## Supported versions

Only the latest version is supported with security fixes.

## Scope

- `demo`, `report`, `prompts` and `anonymize` read local files only and make no network calls.
- Custom prompt sets are trusted local inputs. They must use unique JSON keys and
  self-contained tool schemas. Review prompts, descriptions and expected calls before use.
  A matching digest does not authenticate the author.
- `run` sends the prompt set to the two endpoints you name and nowhere else. It follows no HTTP
  redirect (a 3xx is recorded as `redirect_not_followed`) and uses no proxy from the environment,
  so the `Authorization` header never leaves the configured origin.
- Use HTTPS outside loopback. URLs with credentials, query strings or fragments are rejected.
- API keys are read from the environment variable you name (`--key-env-a`, `--key-env-b`); keys
  shorter than 8 characters are refused. Before any line is written to the run directory or the
  console, it is checked for each key, raw and JSON-escaped. A response body, kept header, error
  body or exception text that reflects a key is not written: the record keeps only its accounting
  (`secret_in_response`) and the run stops. A key in the run setup (URL, card, extra body) stops
  the run before anything is written. What stays raw in a private run directory: request bodies,
  response bodies, error bodies (truncated to 2,000 characters), exception text and response
  headers whose names point to the served model or backend.
- `anonymize` builds a shareable copy from allowlisted fields only (prompt ids, status, a coarse
  error code, the request with its model set to the label, the assistant message and finish
  reason) into a new or empty directory, through a staging directory moved into place at the end.
  It never rewrites prompts or model output: if a model id, endpoint, host, card value or
  `--scrub` string occurs there, it refuses. It re-scores the copy and refuses unless every number
  is unchanged. Prompt and model text stays in the copy; read it before sharing.
- The tests and the anonymizer name the fields they remove (for example `system_fingerprint`), with
  synthetic values: field names, not identifying values.
