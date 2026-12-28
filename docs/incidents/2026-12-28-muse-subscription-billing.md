# Muse Code billing: the gateway was calling the pay-as-you-go Meta API

**Date:** 2026-12-28
**Status:** Direct pay-per-token route denied; subscription route requires a Muse
Code CLI worker (not built).

## Symptom

The operator subscribes to the Muse Code Everyday plan ($5/month, flat) and
still saw Meta token charges. The gateway's code pool carried a static route
`meta/muse-ember-1.1`, and `META_AI_API_KEY` is a Model API **pay-as-you-go**
key (`LLM_…`), so every Muse turn billed per token, outside the subscription.

## What the Meta docs and the live API actually say

- [Subscriptions](https://dev.meta.ai/docs/muse-code/subscriptions): "The
  subscription applies to the Muse Code API key that is automatically connected
  in the Muse Code CLI onboarding process. This credential is for use with Muse
  Code only. Any additional API keys you create under your Meta Model API
  account will be billed through pay-as-you-go."
- The subscription "works only through the Muse Code CLI while signed in with
  your Meta Model API account".
- The subscription key has the shape `LLM|…` (the CLI keychain entry
  `ai.meta.dev.credentials`), while the pay-as-you-go key is `LLM_…`.

Measured against `https://api.meta.ai/v1` with the subscription key:

| Request | Result |
|---|---|
| `POST /v1/chat/completions` | 403 `client_attestation_denied` |
| `POST /v1/messages` | 403 `client_attestation_denied` |
| `POST /v1/responses`, no tools | 200 `completed` |
| `POST /v1/responses`, one non-reserved tool | 200 `completed` |
| `POST /v1/responses`, tool named `bash` / `shell` / `search` / `web_search` / `read_file` | 403 `client_attestation_denied` |

The attestation is enforced on the **tool surface**, not on the headers. A
gateway request that mirrors the CLI's headers (`x-client-id: tbh:exec`,
`x-tbh-*`, `muse-build/…` UA) is still refused as soon as the declared tool
names match Muse Code's reserved agent-tool names. Text-only requests pass.
This is deliberate: the subscription credential is licensed for the Muse Code
client, so header imitation is both ineffective for agent workloads and not a
compliant way to consume the plan.

## Change shipped

- `BUILTIN_BLACKLISTED_MODELS = ("meta/*",)` — the direct pay-per-token
  provider is denied everywhere: pool construction, explicit
  `provider/model` routes, and stale config-DB rows.
- The static `meta/muse-ember-1.1` code-pool route is removed and `meta` is
  dropped from the code pool's `auto_catalog_providers`, so catalog discovery
  cannot re-add it.
- The `muse-subscription` provider is registered (`/responses`,
  `MUSE_SUBSCRIPTION_API_KEY`) but is **disabled** in the deployment
  (`TUSKER_DISABLED_PROVIDERS` and `TUSKER_PASSTHROUGH_DISABLED_PROVIDERS`)
  and carries no pool routes, because Meta refuses agent tool surfaces for
  non-CLI clients. Text-only requests do pass, but a route that silently
  works for prose and 403s for every agent turn is worse than a clear
  `provider_route_disabled`.
- `meta` and `muse-subscription` remain absent from the privacy pool
  (`zdr_ok=False`); Muse Ember is Standard-mode only and subscriptions default
  to Contributor mode.

## What still bills

`commandcode/meta/muse-ember-1.1:free`, `kilo/meta/muse-ember-1.1:free` and
`opencode-go/muse-ember-1.1-free` are subscription/free-tier routes reached
through those hosts' own accounts, and are unaffected by this change.

## Future path (not implemented)

To spend the Muse Code allowance from the gateway, the gateway must drive the
real `muse` binary as a process-backed CLI provider (like `claude-code-cli` and
`opencode-cli`), with the client's tools bridged through the existing
`muse` MCP mechanism (`muse mcp add` / stdio MCP) rather than by declaring
tool names on the API request. The `muse` binary is ~575 MB, so it needs its
own image or worker pod; the subscription key must be delivered as
`META_API_KEY` / `--api-key-stdin` to that worker.

## Verification

- `pytest tests/ --ignore=tests/test_passthrough_providers.py` — 2567 passed,
  8 skipped (2026-12-28).
- Live: `POST /v1/chat/completions` with `model=meta/muse-ember-1.1` →
  400 `model_blacklisted`; `model=muse-subscription/muse-ember-1.1` →
  400 `provider_route_disabled`.
- `k8s/smoke_production.sh` → `{"ok": true, "http_status": 200}`.
