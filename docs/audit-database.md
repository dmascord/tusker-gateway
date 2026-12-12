# Database-backed audit chain

The gateway's append-only, integrity-chained audit events are written to the
shared state database (PostgreSQL in production) instead of a single JSONL file
on the `tusker-home-rwx` Longhorn/NFS volume. The change was driven by the
2026-11-24 incident: a stale NFS `flock` returned `EIO`, and because audit is
fail-closed, healthy requests were aborted and mislabelled as upstream errors.

## Design

### Tables

- `audit_chain_state` — singleton row (`id = 1`) holding `head_hash`,
  `head_sequence`, and the retention anchor `tail_hash` / `tail_sequence`.
- `audit_events` — one row per event with `sequence`, `event_id`,
  `event_type`, `request_id`, `timestamp`, `chain_version`, `chain_mode`,
  `previous_hash`, `hash`, JSON `payload`, and `created_at`.

`created_at` is `double precision` (epoch seconds). It was originally
declared `REAL`, which is **single precision** on PostgreSQL: at epoch
~1.7e9 one ulp is 128 s, so every stored event time was off by up to
±64 s, and the text-protocol read rounded the float4 a second time onto a
100 s grid (the binary protocol returns the exact float4). Operators saw
`created_at` disagreeing with the payload's own `timestamp` by a minute or
two. `_ensure_db()` now widens an existing `real` column at startup with
`ALTER ... TYPE double precision USING created_at::double precision`; the
cast is exact and the chain hash covers the payload only, so no chain value
changes. Rows written before the migration keep their single-precision
error — it cannot be recovered — while everything written after is exact.

### Append

`AuditLogger.write()` / `write_sync()` are unchanged; `_append()` dispatches to
the database backend. An append:

1. Opens a short transaction and `SELECT ... FOR UPDATE` the singleton chain
   row. That serializes concurrent writers across processes and pods; SQLite
   achieves the same with a `BEGIN IMMEDIATE`-style transaction.
2. Reads `head_hash`, computes the next sequence, and builds the same bounded
   payload the file backend used (timestamp, policy version, chain mode).
3. Computes `hash = digest(previous_hash, canonical_event)` — SHA-256 or HMAC
   over the canonical JSON, identical to the file format.
4. Inserts the event row and advances `head_hash` / `head_sequence` in the
   same transaction.

The hash-chain guarantees are preserved: `previous_hash` links each row to its
predecessor, and `verify_db()` walks the whole chain from the retention anchor.

### Retention

`TUSKER_AUDIT_RETENTION_DAYS` (default 90) bounds growth without breaking
verification. `prune()` deletes rows older than the window and updates
`tail_hash` / `tail_sequence` to the last pruned row, so verification resumes
at the first retained row using its true predecessor hash. Pruned history is
no longer verifiable — that is the explicit retention trade-off.

## Configuration

| Env | Default | Purpose |
|---|---|---|
| `TUSKER_AUDIT_BACKEND` | `database` | `database` or legacy `file` |
| `TUSKER_AUDIT_DATABASE_PATH` | `~/.hermes/audit.db` | Logical target; resolves to the shared DSN in postgres mode |
| `TUSKER_AUDIT_RETENTION_DAYS` | `90` | Row retention window |
| `TUSKER_AUDIT_FAIL_CLOSED` | `false` | Unchanged semantics: raise `AuditWriteError` when persistence fails |
| `TUSKER_AUDIT_HMAC_KEY` | — | Unchanged: switches chain to HMAC-SHA256 |
| `TUSKER_AUDIT_LOG_PATH` | — | File backend path; kept as the **migration source** only |

`storage.py` resolves the logical target to `TUSKER_STATE_DATABASE_URL` in
production; local dev and tests use SQLite. When `fail_closed` is on, the store
uses the `critical` fallback policy (an outage raises); when off, `advisory`
(an outage degrades to "no audit event" without failing the request).

## Migration

Historical JSONL records are imported with their original sequence numbers and
hashes, so the verified chain is continuous:

```bash
# From visor, with the usual state-DB env vars set:
python -m tusker_gateway.tools.migrate_audit_to_db \
    --file /home/tusker/.hermes/audit.jsonl --dry-run
python -m tusker_gateway.tools.migrate_audit_to_db \
    --file /home/tusker/.hermes/audit.jsonl
```

The tool verifies the source chain first and refuses to import into a
non-empty audit table (imported rows must be first to keep sequence order), so
it must be run **before** the first database-backed event is written. It
inserts in bounded batches.

For the 2026-11-24 rollout the historical file was left in place as an
independently verifiable record (`verify_audit <path>`) and the database chain
starts fresh from the deploy. That keeps the two chains simple to reason about
instead of risking a partial import while live traffic was still appending to
the file. Other environments that need one continuous chain can run the
migration from a maintenance window before enabling `database` backend.

## Verification and operations

```bash
python -m tusker_gateway.tools.verify_audit --database --json
```

`/health` reports `enterprise_controls.audit_backend` alongside the existing
`audit_integrity` and `audit_fail_closed` fields.

A database outage with `fail_closed=true` still fails requests closed — the
control's intent is unchanged — but the failure mode is now a transactional DB
error, not an NFS lock error, and the misleading "Upstream provider error"
wording was removed in the same release (see the 2026-11-24 incident doc).

## Reading the chain: `GET /admin/audit/events`

A read-only query surface over the same table, added so an unattended
diagnostic agent can see what the gateway recorded without Kubernetes pod-log
RBAC and without any write capability.

```bash
curl -s -H "Authorization: Bearer $TUSKER_GATEWAY_API_KEY" \
  "http://tusker-gateway.hermes.svc.cluster.local:8642/admin/audit/events?event_type=gateway.request&since_seconds=86400&status_min=400&limit=200"
```

Query parameters: `event_type` (default `gateway.request`), `since_seconds`
(default 86400), `status_min` (e.g. 400 for failures), `limit` (default
200, max 1000), `failed_only` (`1`/`true` for every recorded failure
regardless of status) and `failure_class` (one fault class, e.g.
`rate_limit_exceeded`). The response is
`{"events": [...], "count": n, "window": {...}, "scan": {...}}` and each
event carries its `sequence`, `request_id`, `created_at` and the bounded
payload the logger stored.
When provider usage attribution is needed, `GET /admin/usage` also returns
`provider_usage_sessions`. Each row contains a one-way
`session_fingerprint`, the caller fingerprint, provider/model, request counts,
and token counts. The raw client session ID is never stored. The fingerprint is
derived from the bounded session ID resolved from `x-opencode-session`,
`x-conversation-id`, `x-session-id`, `x-omp-session-id`, request fields, or the
stable message-opening fallback. Rows are daily aggregates and represent
provider attempts, not necessarily distinct user turns; failover attempts can
therefore produce multiple provider rows for one gateway request.

`scan` reports how far the query actually reached: `scanned`, `matched`,
`oldest_scanned_at`, `window_exhausted` and `truncated`. Always read
`truncated` before treating a result as a complete view of the window.

The route is gated on a dedicated **`diagnostics:read`** scope rather than
`admin:read`. A key holding only `diagnostics:read` reaches this route and is
refused on every other admin route — including `/admin/keys` and the config
snapshot — so an agent granted it cannot read credentials or change
configuration. `admin:read` continues to work on the route.

`status_min` is applied after JSON decoding, because `payload` is stored as
text on both SQLite and PostgreSQL. The query therefore pages backwards by
primary key until it has `limit` matching rows or exhausts the window.
Filtering a single bounded batch would let newer successes hide older
failures: on the live gateway the newest 1,000 request rows covered only
about 67 minutes, so a query that claimed a 24-hour window silently omitted
failures from earlier in that window. A burst that had definitely happened
appeared to have never occurred, and its visibility slid forward as more
traffic arrived. When the scan stops with rows still inside the window,
`truncated` is `true` so the caller can distinguish a partial view from a
complete one.

`status_min` still cannot see every failure. A provider failure that happens
after the HTTP 200 has been committed — a stream that dies mid-flight, an
upstream error frame after the headers — is stored with `status: 200` and a
populated `failure_class` / `stream_error`. On the live gateway that was 93
of 170 provider failures, so `status_min=400` hid roughly half of them from
the one query an operator (or an unattended diagnostic agent) is told to run.
`failed_only=1` matches every event that records a failure however the
status reads, and `failure_class=<class>` narrows to one fault class across
statuses. Both are read-side filters only: nothing about the stored payload,
the `outcome` column or the integrity chain changes.

## Attributing a rejection

Every `gateway.request` event carries the gateway's own routing context,
including `failure_class` and `error_detail`. These name why a request was
refused, so an operator can triage a burst of 429s from the chain alone
rather than by reading the deployment environment.

The pre-dispatch guards each record their own reason:

| `failure_class` | Set by | `error_detail` |
|---|---|---|
| `provider_cooldown` | the cooldown gate | `<provider>/<model> is in cooldown` |
| `ratelimit_blocked` | the per-key rate limiter | the limit policy (`rate limit exceeded (refill 10.0/s, burst 20.0)`) |
| `budget_blocked` | the budget tracker | the exceeded cap |

The media handlers (rerank, embeddings, images, TTS, transcription, video)
record the same two fields when a `GatewayError` escapes them, so a 503 from
an unavailable media provider names the error code and message instead of
appearing as a bare status. Before that, such an event carried no
`provider`, `failure_class` or `error_detail`, and an operator could not
tell "provider cooling down" from "no API key" from "no eligible route".

The rate-limit and budget guards previously discarded their reason, so their
events carried only a bare 429 status and were indistinguishable from each
other and from any other pre-dispatch guard. A burst of 429s in the chain was
therefore unattributable without inspecting the running configuration.

## Rationale and trade-offs

- **Removes the shared-file lock:** no `flock` over NFS, so stale share-manager
  lock state can no longer take down live traffic.
- **Cross-process correctness:** the database row lock is stronger than the
  advisory file lock, and works if the gateway is ever scaled past one replica.
- **Retention is explicit:** bounded rows with a verification anchor instead of
  an unbounded 740 MB file on a 5 GiB RWX volume.
- **Dependency shift:** audit now shares the state database's availability
  envelope. Operators must treat `tusker-gateway-postgres` as part of the
  audit control; the old "audit volume" operational surface disappears.
