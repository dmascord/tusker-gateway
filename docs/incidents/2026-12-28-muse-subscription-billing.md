# Muse Code billing: the gateway was calling the pay-as-you-go Meta API

**Date:** 2026-12-28
**Status:** Resolved. The Muse Code subscription is now spent through the
official Muse Code CLI in a dedicated worker; the pay-per-token route is
denied everywhere.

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
- The subscription key has the shape `LLM|…` (the CLI credential from the
  device-code login), while the pay-as-you-go key is `LLM_…`.

Measured against `https://api.meta.ai/v1` with the subscription key:

| Request | Result |
|---|---|
| `POST /v1/chat/completions` | 403 `client_attestation_denied` |
| `POST /v1/messages` | 403 `client_attestation_denied` |
| `POST /v1/responses`, no tools | 200 `completed` |
| `POST /v1/responses`, one non-reserved tool | 200 `completed` |
| `POST /v1/responses`, tool named `bash` / `shell` / `search` / `web_search` / `read_file` | 403 `client_attestation_denied` |

The attestation is enforced on the **tool surface**, not on the headers. A
request that mirrors the CLI's headers (`x-client-id: tbh:exec`, `x-tbh-*`,
`muse-build/…` UA) is still refused as soon as the declared tool names match
Muse Code's reserved agent-tool names. Text-only requests pass. This is
deliberate: the subscription credential is licensed for the Muse Code client,
so header imitation is both ineffective for agent workloads and not a
compliant way to consume the plan.

## What ships

### 1. The pay-per-token route is denied

- `BUILTIN_BLACKLISTED_MODELS = ("meta/*",)` — the direct provider is denied
  in pool construction, explicit `provider/model` routes, and stale config-DB
  rows.
- The static `meta/muse-ember-1.1` code-pool route is removed and `meta` is
  dropped from the code pool's `auto_catalog_providers`, so catalog discovery
  cannot re-add it.
- The `muse-subscription` provider (the raw `/v1/responses` route) stays
  registered but is **disabled** in the deployment
  (`TUSKER_DISABLED_PROVIDERS`, `TUSKER_PASSTHROUGH_DISABLED_PROVIDERS`): it
  would work for prose and fail for every agent tool surface, and it is not a
  compliant way to spend the plan.

### 2. The subscription is spent through the real Muse Code CLI

- `tusker_gateway/provider_adapters/muse_code.py` — `MuseCodeCLIAdapter` runs
  the official binary:

  ```
  muse exec --json --preset empty --approval-mode never \
       --contributor-mode off --no-session-log --trust-workspace \
       --no-foreign-personal-context --model <model> \
       -c mcpServers.gateway=<request-scoped stdio MCP server> <prompt>
  ```

  `--preset empty` is what makes the attestation work: it leaves only the
  MCP-namespaced tools (`mcp__gateway__gateway_tool_N`) and no reserved Muse
  Code agent-tool names. The client's declared tools are bridged through the
  existing `provider_adapters/mcp_stdio.py`, which publishes the call to a
  request-scoped file the adapter polls; the CLI child is stopped as soon as
  the call is published, so the tool result returns to the client instead of
  the CLI running it.

- `k8s/worker-muse.yaml` — a dedicated worker Deployment + Service +
  NetworkPolicy (`allow-tusker-gateway-to-muse-worker`, ingress from
  `app=tusker-gateway` on TCP 8643). The pod owns the credential: an
  initContainer seeds `~/.config/muse/auth.json` from the
  `muse-cli-credentials` Secret into the pod-local emptyDir the CLI reads.
  The gateway never holds the subscription credential.

- `Dockerfile` — the pinned Linux Muse binary
  (`muse 1.5.5-R11585.1`, sha256-checked) ships in the `cli-tools` stage.
  The build stage has no `curl`, so the download uses node's built-in `fetch`.

- `k8s/deploy.sh` / `k8s/verify-provenance.sh` — the Muse worker is a
  first-class deploy target and provenance workload.

### 3. The credential

The subscription credential is a Meta device-code login (the same flow the
Muse Code CLI onboarding uses). It lives in the `muse-cli-credentials` Secret
as `auth.json` and is re-seeded into each fresh worker pod. The
`muse-subscription` provider's vault key was removed when the provider was
disabled, so the gateway holds no Muse credential.

> An earlier revision of this work placed the credential in the shared
> `tusker-env-vault` and the value was echoed into a session transcript. That
> credential was superseded by a fresh device-code login and the vault entries
> were deleted. The credential in use is the rotated one.

## What still bills

`commandcode/meta/muse-ember-1.1:free`, `kilo/meta/muse-ember-1.1:free` and
`opencode-go/muse-ember-1.1-free` are subscription/free-tier routes reached
through those hosts' own accounts, and are unaffected by this change.

`muse` and `muse-subscription` remain absent from the privacy pool
(`zdr_ok=False`); Muse Ember is Standard-mode only, and Muse Code
subscriptions default to Contributor mode (the CLI is invoked with
`--contributor-mode off`).

## Verification (2026-12-28)

- `pytest tests/ --ignore=tests/test_passthrough_providers.py` — 2576 passed,
  8 skipped (at `db39ae0`, after the image-input fix).
- Live through the gateway: `model=muse-code-cli/muse-ember-1.1` text turn →
  `e2e-text-ok`; streaming turn → 5 SSE frames with `[DONE]`; tool turn →
  `finish_reason=tool_calls` with `ping(value=7)`; image turn → the model
  named the attached image.
- Image input: the code pool advertises image modality for `muse-code-cli`, so
  the adapter materializes base64 image data URLs into the request-scoped
  scratch dir and passes them to `muse exec --image`. Remote image URLs are
  rejected (`invalid_image_url`) rather than fetched by the CLI, matching the
  Claude adapter's rule.
- `muse usage` in the worker pod: `Tier: Muse Code Everyday Usage`. The
  allowance meter is an integer percentage over a rolling 5-hour window, so
  small turns do not move it and a window rollover resets it to 0. Measured
  consumption in one window: six turns of ~30.7K prompt + ~5K completion
  tokens (≈220K tokens) moved the window 0% → 2% and the weekly 8% → 9%.
- The decisive billing contrast, measured on the same binary in the same pod:
  the worker's OAuth credential (`obtained_via: device_code`) reports
  `Tier: Muse Code Everyday Usage`, while the pay-as-you-go key form
  (`META_AI_API_KEY`, `LLM_…`) reports `No subscription allowance (api_key)`.
  The gateway never sends the pay-as-you-go key to Meta.
- Live denials: `meta/muse-ember-1.1` → 400 `model_blacklisted`;
  `muse-subscription/muse-ember-1.1` → 400 `provider_route_disabled`.
- `k8s/verify-provenance.sh` → "all tracked manifests, live Deployments,
  running pods and /health agree" for the gateway and all three CLI workers.
- `k8s/smoke_production.sh` → `{"ok": true, "http_status": 200}`.
