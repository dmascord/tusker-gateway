# Enterprise controls

Tusker's enterprise controls layer over the existing `API_KEYS`
authentication without exposing raw credentials in policy, logs, traces, or
state databases. Identity policy, audit persistence, and idempotency remain
opt-in so an existing deployment can roll forward without a flag-day migration.
Request deadlines default to the gateway's existing 120-second upstream limit.

## 1. Tenant identities and least privilege

`TUSKER_IDENTITIES_JSON` maps a SHA-256 API-key fingerprint to a principal,
tenant, and optional allowlists. `allowed_memory_banks` is required for the
shared memory proxy and is intentionally separate from model routing policy:

```json
{
  "<64-character-sha256>": {
    "principal": "svc-build",
    "tenant": "engineering",
    "scopes": ["inference:chat", "memory:read"],
    "allowed_pools": ["code"],
    "allowed_memory_banks": ["engineering", "shared-code"]
  }
}
```

Generate a fingerprint without putting the key in shell history:

```bash
python -c 'import getpass,hashlib; print(hashlib.sha256(getpass.getpass("API key: ").encode()).hexdigest())'
```

## Shared memory proxy

The gateway exposes selected Hindsight operations under `/v1/memory/*`; callers never connect to Hindsight directly. Every request requires:

- an authenticated gateway API key;
- `memory:read` or `memory:write` scope matching the operation;
- `allowed_memory_banks` matching the `bank` query parameter.

Example identity profile:

```json
{
  "principal": "svc-build",
  "tenant": "engineering",
  "scopes": ["memory:read", "memory:write"],
  "allowed_memory_banks": ["engineering", "shared-code"]
}
```

The proxy forwards only the allowlisted operation and strips `bank` from the upstream query string before constructing Hindsight's bank URL. Hindsight remains cluster-internal; the gateway's `TUSKER_MEMORY_BASE_URL` selects its internal base URL and defaults to `http://hindsight.hindsight.svc.cluster.local:8888`.

Operation scopes follow the central policy table in `tusker_gateway/identity.py`
(`_ROUTE_SCOPES`): `recall` and `reflect` are POST endpoints but only require
`memory:read`; `retain`, `consolidate`, profile updates, and deletions require
`memory:write`. `GET /v1/memory/health` reports the Hindsight service health
(upstream `GET /health`); it still authenticates the caller and validates the
`bank` parameter, but the response is not bank-specific.

### Hindsight-compatible agent endpoint

OMP and OpenCode can use the gateway as their Hindsight endpoint without a
plugin change. Configure their Hindsight `apiUrl` to the gateway hostname and
use a gateway API key as `apiToken`. The gateway authenticates that key,
requires `memory:read` or `memory:write`, checks `allowed_memory_banks`, and
forwards the compatible `/v1/default/banks/{bank}/*` API to cluster-internal
Hindsight. The compatibility surface also proxies `/version`.

Use the shared hostname and bank below for Don's OpenCode project and the
Ready-to-Fly API OMP project:

```yaml
hindsight:
  apiUrl: https://memory.tusker.net.au
  bankId: shared-code
```

Each caller needs its own gateway API key. The key's identity profile MUST
include `memory:read` and `memory:write` plus `allowed_memory_banks: [shared-code]`.
Do not commit `apiToken` or place it in a repository config file; supply it
through the client's secret/environment mechanism. Separate keys preserve
revocation and audit attribution while the bank remains shared.

Example identity profile:

```json
{
  "principal": "don-opencode",
  "tenant": "shared-memory",
  "scopes": ["memory:read", "memory:write"],
  "allowed_memory_banks": ["shared-code"]
}
```

This is a Tusker extension, not an OpenAI-standard client feature. OpenAI's
official state mechanisms are manually supplied input, the Conversations API,
and `previous_response_id`; durable semantic memory, bank sharing, retention,
and authorization remain application responsibilities. Clients can call this
proxy with ordinary authenticated HTTP, but OpenAI SDKs do not discover these
routes automatically.

## Native streamed tool-call compatibility

The chat streaming normalizer gives OpenAI-compatible tool-call deltas stable
per-choice indexes and ensures every emitted delta has an id. This is required
for OpenCode's bundled OpenAI provider parser, which rejects deltas that contain
neither `id` nor `function.name` as `OpenAI Chat tool call delta is missing id
or name`. The parser treats later argument-only fragments as continuations of
the same call; the gateway therefore keeps the synthesized id stable for a call
and preserves a provider-supplied id when present.

The deployed compatibility surface is exercised with:

```bash
opencode run "Call hindsight_search_knowledge_pages with query shared-code bank, then reply exactly SMOKE_OK."
```

The request must return `SMOKE_OK` after the Hindsight tool call completes.
Client usage should treat `shared-code` as a durable namespace selected by the
application, not as an OpenAI `conversation` ID. Use `retain` for explicit
facts or conversation summaries, `recall` before generation, and pass only the
small relevant result into the model request. Keep raw conversation history
and long-term facts separate; do not persist every prompt by default. Define
retention, deletion, tenant ownership, consent, and prompt-injection handling
before enabling write access for general callers.

Available scopes are:

| Scope | Routes |
|---|---|
| `inference:chat` | Chat Completions, Responses, Anthropic Messages |
| `inference:images` | Image generations, edits, variations |
| `inference:audio` | Text-to-speech |
| `inference:video` | Video generation |
| `inference:embeddings` | Embeddings |
| `inference:rerank` | Reranking |
| `models:read` | Model catalog |
| `status:read` | Detailed runtime status |
| `admin:read` | Read-only admin API (`/admin/*`) |

Allowlist entries use shell-style patterns. Omitted lists default to `*`; an
explicit empty list denies that dimension. Media requests use the logical
`media` pool and reranking requests use `rerank` for pool allowlists. Set
`TUSKER_IDENTITY_REQUIRED=true` only after every accepted key has a profile.
Pool aliases and concrete routes are both enforced: every configured fallback
pool must be allowed, and the selected model must match its bare model ID,
`provider/model`, or `provider::model`. When restricting a virtual alias, list
both the permitted alias and the permitted concrete-model patterns.
Authentication is fail-closed when multiple credential headers are present: `Authorization`
must use the Bearer scheme, and `x-api-key` may accompany it only when both
values are identical. In strict mode, startup fails if the identity JSON is
absent or malformed, and a valid key without a profile is denied with HTTP 403.
Access logs include principal, tenant, and the key fingerprint. Anthropic
`x-api-key` requests use the same identity and quota path.

## 2. Integrity-chained audit log

Set `TUSKER_AUDIT_LOG_PATH=/home/tusker/.hermes/audit.jsonl` to write one
bounded metadata event per API request. Events include identity, route outcome,
request ID, selected provider/model/pool/cache state, status, and latency. They
never include headers, prompts, completions, tool arguments, or raw API keys.

Each record contains the previous record's digest and its own digest. Set
`TUSKER_AUDIT_HMAC_KEY` from a Kubernetes secret to make the chain
tamper-evident to parties that can edit the file but do not hold the integrity
key. Without the key, the chain uses plain SHA-256 and detects accidental
damage only. File appends use an exclusive lock, mode `0600`, flush, and fsync.
Caller-derived metadata is bounded before serialization so an oversized model
or routing label cannot make the next chain append unreadable.

High-impact tool approvals use the same chain. When native OMP approval is
enabled, the gateway records `tool.approval.proposed` and then
`tool.approval.decision` events for `accepted`, `denied`, or `expired`
decisions. These contain the request correlation ID, provider/model, action
category, tool names, and a hash of the exact normalized call. They do not
contain raw tool arguments, prompts, secrets, or file contents. The decision
event also records `execution_result=not_observed`: the gateway can observe
the approval, but the client executes the tool and must provide any later
result separately.

This provides an offline dataset for measuring approval rates, cancellations,
decision latency, and outcomes by risk category without turning acceptance
behavior into automatic authorization. Keep the audit file on immutable or
access-controlled storage and apply the same retention policy as other
security records.

Three high-impact modes are available:

- `approval` is the conservative mode: every classified high-impact action
  requires the native question approval.
- `adaptive` waits for the concrete proposed tool call instead of interrupting
  on user text alone, and records what it lets through as
  `high_impact.adaptive`. User wording is a signal, never a waiver: the only
  action that proceeds without a confirmation is a recursive delete whose every
  operand the gateway can independently resolve to a disposable path (a child
  of `/tmp` or `/var/tmp`, or a repository-local build/cache directory), and
  only when the latest user turn asked for it or opened with a build/deploy/test
  workflow. The whole command must be accounted for, so an approved disposable
  delete cannot carry a second unchecked operation. Everything else the
  high-impact classifier recognizes asks -- including actions the user worded
  explicitly, because the gateway cannot prove the proposed target is the one
  meant. Unresolved shell variables, temp roots themselves, path escapes,
  other absolute paths, redirection/substitution, and force-denied
  greylisted-model actions all keep the gate armed.
- `audit` keeps the classifier active but records `high_impact.audit` and
  allows the request to continue without an interactive question. Use this for
  temporary investigation rather than as the normal safety posture.

In `approval` and `adaptive` modes, a non-overridable deterministic deny layer
rejects obvious credential/private-key access, secret exfiltration,
security-control tampering, and catastrophic root-level destruction. These
calls never become an `ask/question`; the model-facing error is only
`operation_not_permitted`. Internally the denial records the matched rule and
a weighted suspicion score. A denied pool candidate is excluded immediately
so fallback can select another model; repeated/severe behavior can also place
the model on the runtime blacklist. `audit` mode is observation-only: it
records the classified call and allows the provider response to continue.
Policy telemetry includes a timestamp and deployed policy version on every
record. Each proposed tool call emits a bounded `tool.policy.evaluation` event;
audit mode additionally emits `tool.policy.shadow_match` when an enforcement
rule would have denied the call, without blocking it. These events contain tool
names, classifications, rule names, and call signatures, but never raw
arguments or secrets.

Operators can append authenticated review labels through `POST
/admin/audit/review` with `label` set to `legitimate`, `malicious`,
`false_positive`, `false_negative`, or `uncertain`. Verified client-side tool
execution outcomes can be correlated through `POST /admin/audit/execution`;
the gateway otherwise records execution as `not_observed`. Review and
execution events are append-only audit records and require admin access.

For operational validation, run `python -m tusker_gateway.tools.verify_audit
/home/tusker/.hermes/audit.jsonl`. The command verifies every hash link and
reports bounded event, policy-decision, request-correlation, and execution
outcome counts. Production SHOULD set `TUSKER_AUDIT_HMAC_KEY` from the vault;
without it, the chain detects accidental or partial tampering but does not
authenticate the log against an attacker who can rewrite the file.

HMAC migration is chain-compatible: existing `chain_mode=sha256` records remain
valid, and records written after `TUSKER_AUDIT_HMAC_KEY` is installed use
`chain_mode=hmac` while linking from the prior tail. Operators MUST verify the
full mixed chain before and after the rollout. The HMAC key MUST be generated
randomly and stored only in `tusker-env-vault`; it MUST NOT be committed or
printed in deployment logs.

Audit events contain bounded metadata and hashes, not raw prompts, tool
arguments, or secrets. Pending native approvals are scoped to the authenticated
caller and stable conversation when available. Their exact replay payload is
encrypted at rest in the shared PostgreSQL approval store using
`TUSKER_KEY_ENCRYPTION_KEY` (or `ENCRYPTION_KEY`), and approvals have both a
5-minute idle expiry and a 15-minute absolute lifetime. SQLite remains a
development/test-only fallback. Audit persistence continues to follow
`TUSKER_AUDIT_FAIL_CLOSED`.

Operational knobs:

- `TUSKER_AUDIT_FAIL_CLOSED=true` rejects unprepared responses if audit
  persistence fails. The default is fail-open with an error log.
- Both async and synchronous audit appends retry transient shared-volume
  I/O errors (4 attempts with exponential backoff) before failing closed;
  only exhausted retries reject the request.
- `TUSKER_AUDIT_FSYNC=false` trades durability for write latency.
- `TUSKER_AUDIT_EXCLUDE_PATHS` defaults to `/health,/ready,/metrics`.

Use external log rotation or shipping with copy-truncate disabled. Renaming the
active file is safe; the next file starts a new chain and should be retained
with the prior segment and its final hash.

## 3. Request deadlines

Every `/v1/*` request has a 120-second end-to-end deadline by default. Override
the deployment defaults with:

- `TUSKER_REQUEST_TIMEOUT_MS` — default request deadline; `0` disables it.
- `TUSKER_MAX_REQUEST_TIMEOUT_MS` — hard cap for client overrides.
- `TUSKER_ALLOW_CLIENT_TIMEOUT=false` — ignore client overrides.

Clients may request a shorter or longer bounded deadline with
`X-Tusker-Timeout-Ms`. Non-streaming expiry returns an OpenAI-compatible HTTP
504 with code `request_timeout`. If an SSE response is already prepared, the
gateway cancels provider work and closes the stream; it cannot safely send a
second HTTP status line.

Streaming `/v1/chat/completions`, `/v1/responses`, and `/v1/messages` requests
prepare SSE before provider dispatch. The gateway sends an immediate SSE
keepalive comment and repeats it every 15 seconds by default; operators can set
`TUSKER_SSE_HEARTBEAT_SECS` to change the interval or `0` to disable it. This
keeps an established connection active but cannot prevent Cloudflare 521/522
errors that occur before the origin connection is established.

## 4. Persistent idempotency

Enable duplicate suppression with `TUSKER_IDEMPOTENCY_ENABLED=true`. A caller
can then send `Idempotency-Key` on any non-streaming `/v1/*` POST. The key is
scoped by API-key fingerprint, method, and path. The database transaction reserves
the operation before provider dispatch, so concurrent duplicates return 409;
a completed 2xx response is replayed with `Idempotency-Replayed: true`. Reusing
the key for a different canonical request returns `idempotency_conflict`.

Streaming and non-JSON (including multipart image edit) requests are never
cached or replayed. Error responses and responses larger than the configured
cap release their reservation.

- `TUSKER_IDEMPOTENCY_PATH` defaults beside the gateway's persistent state.
- `TUSKER_IDEMPOTENCY_TTL_SECS` defaults to 24 hours.
- `TUSKER_IDEMPOTENCY_LOCK_SECS` defaults to 5 minutes.
- `TUSKER_IDEMPOTENCY_MAX_RESPONSE_BYTES` defaults to 2 MiB.

In production, this store resolves through `TUSKER_STATE_DATABASE_URL` to
PostgreSQL, where the reservation transaction is coordinated across gateway
pods. SQLite with `BEGIN IMMEDIATE`, WAL, and a busy timeout remains the local
development/test fallback only; it must not be used on NFS for sustained
multi-replica operation.
Canonical request identity includes normalized query keys and values, so query
ordering does not affect replay while a changed query conflicts. A cancelled or
timed-out operation releases its processing reservation before propagating the
cancellation.

## 4a. Read-only admin API

`tusker_gateway/admin.py` serves an authenticated, read-only JSON view of the
running gateway under `/admin/*`:

| Endpoint | Content |
|---|---|
| `GET /admin/diagnostics` | Aggregated subsystem snapshot (pools, catalog, quality, usage, cooldowns, breakers, state store) |
| `GET /admin/providers` | Provider registry: base URLs, auth kind, whether a key is configured + key fingerprint (never the key) |
| `GET /admin/pools` | Live pool model lists with validity and unkeyed/catalog-unavailable diagnostics |
| `GET /admin/catalog` | Per-provider catalog refresh state (status, entry count, staleness) |
| `GET /admin/cooldowns` | Active model/provider cooldowns |
| `GET /admin/breakers` | Circuit-breaker states |
| `GET /admin/keys` | API-key fingerprints + identity principals/allowlists (never raw keys) |
| `GET /admin/usage` | Provider usage counters, per-session hashed attribution, capacity state, rate-limiter buckets |

Authentication matches `/status`: a valid `Authorization: Bearer <key>`.
Identity-profiled callers additionally need the `admin:read` scope; legacy
keys (no profile) get access as with every other unscoped route. The routes
are read-only — there is deliberately no write path here yet; key rotation
still happens through the `tusker-env-vault` secret plus a rollout restart.

## 5. Automated quality and dependency gates

`.github/workflows/ci.yml` runs Python 3.11 and 3.12 compilation, undefined-name
checks, and the deterministic test suite on pushes and pull requests. A separate
least-privilege job audits installed runtime dependencies. Dependabot checks pip
and GitHub Actions dependencies weekly. Live provider tests remain outside CI
because they consume credentials and quota; run them as a controlled deployment
smoke test.

## 5a. Media-route qualification

Embedding and reranking backends can be verified by a bounded background probe
without making ordinary requests depend on a cold provider check. Set
`TUSKER_MEDIA_QUALIFICATION_ENABLED=true` to enable it. The first cycle waits
for `TUSKER_MEDIA_QUALIFICATION_INITIAL_DELAY_SECS` (default 600 seconds), then
tests at most `TUSKER_MEDIA_QUALIFICATION_LIMIT` routes per cycle (default 8)
with `TUSKER_MEDIA_QUALIFICATION_TIMEOUT_SECS` (default 45 seconds), repeating
at `TUSKER_MEDIA_QUALIFICATION_INTERVAL_SECS` (default 12 hours).

Only safe evidence is persisted in the model-capability database: provider,
model, capability, status, HTTP status, latency, failure class, and probe
version. Prompts, documents, embeddings, and upstream response bodies are not
stored. Transient failures remain `unavailable` and are retried on a later
cycle; successful and unsupported results are usable for diagnostics and
operator review.

## 6. Client-IP attribution and guardrails

### Client-IP trust gate

`CF-Connecting-IP` and `X-Forwarded-For` are honoured only when the direct
peer (the connection source) belongs to one of the CIDRs in
`TUSKER_TRUSTED_PROXY_RANGES`. The default list covers the Cloudflare IPv4
and IPv6 ranges; override with your own edge / proxy CIDRs when fronting the
gateway with a different network. Requests from untrusted peers are logged
and audited under the raw peer address, never under the spoofable header
value. This gate protects the access log, the audit chain, and rate-limit
identity from impersonation.

### Guardrails

Set `TUSKER_GUARDRAILS_ENABLED=true` to run a preflight pipeline before
provider dispatch:

- `OutputLengthGuard` clamps `max_tokens` to `TUSKER_MAX_OUTPUT_TOKENS`
  (default 4096) so a request cannot exceed the configured output ceiling.
- `PIIRedactionGuard` replaces Luhn-valid card numbers with
  `[REDACTED-CC]` (long digit runs that fail the Luhn checksum, e.g.
  order IDs, pass through). Email addresses pass through by default;
  set `TUSKER_GUARDRAILS_PII_EMAIL=true` to restore the historical
  `[REDACTED-EMAIL]` behaviour. Toggles:
  `TUSKER_GUARDRAILS_PII_EMAIL` (default `false`),
  `TUSKER_GUARDRAILS_PII_CREDIT_CARD` (default `true`),
  `TUSKER_GUARDRAILS_INJECTION` (default `true`) controls the guard
  below.

### Reversible secret redaction

`TUSKER_REDACTION_ENABLED=true` (default) seals detected secrets into
self-contained AES-SIV tokens before the request reaches upstream providers
and decrypts them back before the client receives the response. Upstream
models never see the plaintext; multi-turn consistency is preserved because
encryption is deterministic — the same value always maps to the same token.

- `TUSKER_REDACTION_EMAIL`, `TUSKER_REDACTION_CREDIT_CARD`,
  `TUSKER_REDACTION_API_KEYS` (all default `true`) select rules: emails,
  Luhn-valid card numbers, and provider API key shapes (`sk-…`, `ghp_…`,
  `AIza…`, `xox…`, `npm_…`, `github_pat_…`).
- `TUSKER_REDACTION_FORMAT_PRESERVING` (code default `false`; **enabled in
  production** since 2026-11-16) uses authenticated, deterministic aliases
  shaped like `u@<ciphertext>.redact.invalid` for emails and the original
  provider prefix plus `z<ciphertext>` for API keys. The gateway restores
  these aliases at the client/tool boundary and verifies the AES-SIV tag;
  tampered aliases pass through unchanged. The opaque
  `[TUSKER:<type>:…]` form asks models to retype ciphertext, and models mangle
  it: a mangled token fails authentication and then reaches the client
  verbatim. A syntax-shaped alias survives an ordinary copy.
- `TUSKER_REDACTION_FORMAT_PRESERVING_APPCHECK` (default `true`) gives
  `X-Firebase-AppCheck` JWT-shaped values a three-segment alias: a standard JWT
  header, authenticated opaque ciphertext in the payload segment, and a fixed
  non-signature marker. It is not a valid credential and exposes no claims. The
  gateway restores it at the client/tool boundary and verifies the AES-SIV tag;
  tampered aliases pass through unchanged. This makes the value copyable by a
  model without sending a usable alias to tool execution. Set it to `false` if
  an upstream model/provider rejects JWT-shaped placeholders.
- `TUSKER_REDACTION_KEY` (32-byte hex or raw) is the AES-SIV key. **A missing
  or invalid key disables redaction entirely (fail-open)** — the gateway never
  tokenizes data it cannot restore. Store it in `tusker-env-vault`; rotate by
  changing the secret and restarting (tokens in flight from the old key stop
  restoring, they pass through verbatim).
- Request sealing covers `messages[*].content` (string or array text blocks,
  including `tool_result`), `tools[*]` JSON-schema strings, **and replayed
  tool invocations**: `tool_calls[*].function.arguments` and the legacy
  `function_call.arguments`.
  - `/v1/messages` (Anthropic) runs the guard on the converted OpenAI-shaped
    body; its SSE adapter restores each chunk before translating to
    Anthropic events.
  - `/v1/images/*`, `/v1/videos`, `/v1/embeddings`, `/v1/rerank` seal every
    string leaf of the payload (prompt/input/documents/query) via
    `redact_body_strings` and restore the response.
  - `TUSKER_REDACTION_ENTROPY_FALLBACK` (default `false`): an opt-in rule
    that also seals a 32+ char unprefixed run within 80 chars after a
    credential context word (`key`, `token`, `secret`, `password`, `bearer`,
    …). Off by default: it can false-positive on long identifiers in code. This matters for the read-then-use flow — turn 1
  reads `.env`, turn 1 emits a bash call whose arguments hold the credential,
  turn 2 replays the transcript. Without this the replayed arguments reach the
  upstream model in plaintext (fixed 2026-10-16).
- Response restore walks every string in chat-completions and responses-API
  payloads, including tool-call arguments and reasoning text. Streaming is
  restored with a carry buffer so tokens split across SSE chunks reassemble:
  each streamed `arguments` fragment is replaced with restored text, and an
  unterminated `[TUSKER:` prefix is held back and released as a final
  fragment before `finish_reason` (clients concatenate fragments).
  Cache hits restore too: the exact and semantic caches store the *tokenized*
  form, so both hit paths run `restore_response` before replying.
- Cache writes (response and semantic) intentionally store the tokenized
  form: cached entries never carry plaintext secrets.
- `PromptInjectionGuard` blocks suspicious directives that appear at the
  start of a user message (`^ignore previous instructions`, `^you are now`,
  etc., with an optional `please`/`kindly` politeness prefix). Operator-
  supplied extra patterns from `TUSKER_GUARDRAILS_INJECTION_PATTERNS` match
  anywhere in the message as plain substrings. Assistant and tool messages
  are never scanned.
- `HarnessSystemPromptGuard` prepends an immutable system prompt to
  requests whose principal matches `TUSKER_GUARDRAILS_HARNESS_PRINCIPALS`
  (default `omp-harness`), establishing the untrusted-data delimiter
  contract.


## Recommended rollout

1. Deploy deadlines and observe timeout rates.
2. Add identity profiles while strict mode is off; verify principal/tenant in
   access logs and `/status`.
3. Enable strict identity mode.
4. Enable idempotency on the persistent volume for retrying clients.
5. Enable HMAC audit output, ship it to immutable storage, then decide whether
   fail-closed behavior matches the service's availability requirements.
