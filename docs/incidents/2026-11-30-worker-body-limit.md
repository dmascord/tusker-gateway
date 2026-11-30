# 2026-11-30 — CLI workers rejected large turns as `invalid json`

## Symptom

`req_24ee23104333413c` (code pool, `hermes-code`) failed after 14 candidate
attempts. The aggregate error was:

```text
All 14 eligible provider candidates failed: rate limited x2,
provider_error x7, worker_error x5
```

Five of the candidates — every `opencode-cli` and `claude-code-cli` option —
returned `400 {"error": "invalid json"}`. No CLI adapter ever saw the
request.

## Root cause

`tusker_gateway/worker.py` created its aiohttp application with the default
`client_max_size` of **1 MiB**. The gateway forwards the entire `messages`
and `tools` payload to the worker; this turn carried a long tool history and
the `workers-ai` candidate separately reported 291,483 input+output tokens
against a 131,000-token window.

The body exceeded 1 MiB, aiohttp refused to parse it, and the worker's
blanket `except Exception` around `request.json()` reported every such
rejection as `invalid json`. The caller could not distinguish an oversized
turn from genuinely malformed JSON, and each fallback candidate hit the same
worker limit.

Verified on the live `tusker-opencode-worker` pod before the fix:

```text
worker client_max_size: 1048576
```

## Fix

- `create_app()` now sets `client_max_size` from
  `TUSKER_WORKER_MAX_BODY_MIB` (default 16 MiB).
- The body-parse handler reports `413 {"error": "request body too large",
  "limit_bytes": N}` when `Content-Length` exceeds the configured limit,
  keeping `400 {"error": "invalid json"}` for actually malformed bodies.

The name uses `MIB` because the value is a multiplier in mebibytes, not a
byte count.

Regression tests in `tests/test_worker_body_limit.py` drive the real worker
app with a 1.5 MiB body (accepted) and a 2 MiB body against a 1 MiB limit
(413). The acceptance test fails against the old default with exactly the
production symptom.

## Classification

The underlying 1 MiB limit predates the 2026-11-30 gateway deploys; it is
aiohttp's default. Pre-rollout worker errors are recorded in the audit chain
from 2026-11-24 through 2026-11-27, confirming that CLI worker failures are
not new. The exact `invalid json` signature was not surfaced before the
audit-attribution fix because those events carried no `error_detail`.

The failed request was also legitimately too large for several providers:
`workers-ai/llama-4-scout` rejected it with a 413 for 291,483 tokens against
a 131,000 window, and `synthetic/GLM-5.3-Flash` reported malformed tool-call
arguments. The worker fix removes one *avoidable* failure class; it does not
make an oversized turn fit in a small-context model.

## Related, not fixed here

- Five `google/*` candidates returned `400 INVALID_ARGUMENT`.
- `synthetic/GLM-5.3-Flash` returned
  `Assistant tool call function.arguments must be valid JSON`.
- The gateway logged `window=undeclared` for `kilo/particle-1:free` even
  though the request was far beyond most candidate windows.

Each needs its own investigation.
