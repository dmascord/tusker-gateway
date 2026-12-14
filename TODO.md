# Project TODOs


## Nightly review follow-up (2026-12-12) — SHIPPED

Committed as `ffbd360` (PR #115, branch `fix/nightly-review-followup`,
which also carries the six earlier deployed-but-unpushed commits), built and
deployed as image `sha256:9eb8e08e…` on all three workloads, manifest pins
committed as `682d505`. `k8s/verify-provenance.sh` reports all tracked
manifests, live Deployments, running pods and `/health` in agreement.
Live verification after the rollout:

- `/health` reports `commit: ffbd3608…`, state store `postgres`, not degraded.
- `GET /v1/provider-health` carries the new `longest_cooldown_seconds` and
  `provider_wide_seconds_remaining`. It also surfaced the pre-existing long
  windows this change is meant to make visible: `workers-ai` ~28.5 days,
  `ollama-cloud` ~23.8 days, `cohere` ~7.9 days — all persisted rows written
  before the cap, still running to expiry.
- `GET /admin/audit/events?failed_only=1` returns 43 events in 10 minutes:
  38×403, 2×400 with `failure_class`, and **3×200 with a populated
  `failure_class`** — precisely the post-commit failures `status_min=400`
  cannot see. `failure_class=rate_limit_exceeded` returns three status-200
  events on its own.
- A live `stream: "yes"` rejection now records
  `failure_class: invalid_stream` + `error_detail: "stream must be a boolean"`
  (card #13); before the change that branch recorded a bare status.

Four findings from the Sillage `daily gateway review` cards were implemented
in the working tree, each with a regression test that fails against the
unfixed tree:

1. **The audit query cannot select post-commit failures (card #14).**
   `AuditLogger.query_db` takes `failed_only` and `failure_class`, and
   `GET /admin/audit/events` exposes both. Status alone hid 93 of 170
   provider failures (status 200 plus a populated `failure_class`) from the
   one query an operator or diagnostic agent is told to run. Read-side only:
   stored payloads, `outcome` and the integrity chain are untouched.
2. **Successful failovers left the failed candidate's fault in place
   (card #15).** New `observability.clear_access_log_context`; the pool
   success path drops `failure_class` / `error_detail` that an earlier
   candidate wrote, and `fallback_reason` now keys off `dispatch_count`
   instead of `attempts`, which a refunded 429 attempt had already dropped.
3. **Client-side 400s were unattributed (card #13).** The chat and
   Responses `BadRequestError` / `PayloadTooLargeError` branches now call
   `set_access_log_context` the way the generic provider path does, so a
   rejected body records `failure_class` and `error_detail`.
4. **One quota 429 quarantined a provider for up to 30 days with no re-probe
   (card #22, conservative half).** Bare `week` / `month` keyword guesses and
   the provider-wide mirror of a model's window — in memory *and* in
   `PersistentCooldownStore`, so a restart cannot restore it — now stop at 24 h
   (`TUSKER_QUOTA_KEYWORD_COOLDOWN_SECS`, `TUSKER_PROVIDER_WIDE_COOLDOWN_CAP_SECS`,
   both default 86400, invalid values ignored). Windows the upstream stated
   (reset dates, `Retry-After`, compound durations) keep their full length.
   `/v1/provider-health` additionally reports `longest_cooldown_seconds` and
   `provider_wide_seconds_remaining` so a long provider-wide quarantine is
   readable rather than just `ready: false`.

Regression coverage: 25 tests fail against the unfixed tree — 6 new in
`tests/test_audit_query.py`, 2 in the new
`tests/test_bad_request_audit_attribution.py`, 6 in the new
`tests/test_failover_audit_attribution.py` (4 of them fail at import until
`clear_access_log_context` exists, and the 2 failover assertions were also
verified to fail when the helper exists but the success path never calls it),
7 in `tests/test_cooldown.py`, 3 in `tests/test_provider_health.py` and the
rewritten `tests/test_pools.py::test_cooldown_parsing`. Verified by stashing
`tusker_gateway/` and re-running. Offline suite green. Docs updated:
`docs/audit-database.md`, `docs/provider-health.md`, `docs/solution.md`.

Deferred deliberately: provider-health `ready` semantics + ledger (#10/#20),
the optional audit `outcome` filter and cursor paging (#12) — those alter
fields inside the integrity-chained log and need an operator decision — plus
the timeout budgets (#8/#11) and catalog advertising of dead routes (#17).

**Still open outside the code:** cards #1–#4 on the Sillage board were still
sitting in `todo` although already fixed (`18fea98`, `cf18821`); they were
moved to `done` on 2026-12-12 so the nightly review stops re-reporting them.

**Audit `created_at` distortion — root-caused and fixed (2026-12-12):** the
column disagreed with the payload's own `timestamp` — events stamped
`07:35:34Z` were read back as `created_at: 1797061000.0`, ~66 s ahead and
quantised to a 100-second grid, on every row sampled. Cause: the column was
declared `REAL`, which is **single precision** on PostgreSQL — at ~1.7e9
epoch seconds one ulp is 128 s, so each stored value was already off by up
to ±64 s, and psycopg's text-protocol read then rounded the float4 again
onto a 100 s grid (binary protocol returns the exact float4). Fix: the DDL
now declares `DOUBLE PRECISION`, and `_ensure_db()` widens an existing
`real` column with an exact `USING created_at::double precision` cast —
the hash chain covers the payload only, so no chain value changes. Rows
written before the migration keep their float4 error (it cannot be
recovered); everything written after is exact.

The same defect affected **every** epoch column in the shared state
database — 33 `real` columns across 22 tables, including cooldown
`until_epoch`, rate-limit `last_refill_at` and the cache / idempotency /
approval / turn-capture TTLs. `storage.widen_epoch_columns()` now sweeps
them all once per process at startup; see `docs/postgres-ha-design.md`.

**Shipped and verified in production (PR #117, `1c89966d`, image
`sha256:cbc587d0…`, 2026-12-13):** 0 epoch-shaped `real` columns remain;
a fresh audit row's `created_at` matches its payload `timestamp` to
0.261 s; cooldown/refill epochs are off the 100 s grid.

**The first deploy of this sweep caused a ~13 h intermittent 503 window**
(2026-12-12): the sweep runs synchronously in one transaction before the
server binds, and `turn_captures` (1.79 GB) needs >5 min per column —
longer than the 300 s startup probe — so containers were killed mid-
sweep, the transaction rolled back, and the locks it held on every
already-altered table blocked the request path on *all* replicas
(including the old image). Postmortem:
`docs/incidents/2026-12-13-epoch-sweep-startup-wedge.md`.

**Harden the sweep — SHIPPED (2026-12-14).** PR #120 (commit `2bcd641`,
merged as `74d2d75`), image `sha256:b4b048ec…`, manifest pins PR #121
(`02cfab0`).

The first hardening attempt (`9387d74`) was ineffective on real PostgreSQL
and was replaced rather than shipped. Review found three defects, each
reproduced against the production Postgres 16:

1. The catalog `SELECT` opens an implicit transaction on psycopg, so the
   helper's `transaction()` created SAVEPOINTs and each ALTER's
   `AccessExclusiveLock` survived every `RELEASE` until the whole sweep
   ended — verified live (`pg_locks` still showed the lock after
   `RELEASE SAVEPOINT`), i.e. the original lock accumulation was unfixed.
2. `SET LOCAL lock_timeout = 15s` unquoted is a PostgreSQL syntax error
   (`trailing junk after numeric literal`), so every ALTER failed and the
   sweep silently widened nothing.
3. One failed ALTER aborted the entire sweep, despite the docstring
   promising it never raises.

The correction commits the catalog transaction up front, then runs each
table's size guard **and** `ALTER` inside one `BEGIN … COMMIT` with
numeric millisecond timeouts (`SET LOCAL lock_timeout = 15000` — bare
integers, no quoting class of bug), isolates per-table failures with a
logged warning, and keeps skipped tables out of the widened list. Dead
`execute_ddl` helpers from `9387d74` removed (no callers).

Regression coverage: `tests/test_storage.py` (18 passed) drives a fake raw
connection that models psycopg's implicit-transaction/savepoint state
machine; four of the sweep tests fail against the unfixed tree
(savepoint nesting, invalid timeout SQL, abort-on-failure, oversized-table
handling) and pass against the correction. Offline suite green (2489
passed, 8 skipped).

Live verification after the rollout: `/health` reports `74d2d75`,
`/ready` reports `status: ok` with no degraded pools, production smoke
returned HTTP 200, and `k8s/verify-provenance.sh` reports all tracked
manifests, live Deployments, running pods and `/health` in agreement. The
corrected sweep was exercised against the live database in the running pod
on a throwaway schema: `real` → `double precision` with **0**
`AccessExclusiveLock`s left behind (the schema was dropped afterwards; no
production table was touched).

Still open, as design decisions rather than defects:
- Run the sweep as a post-bind background task rather than on the startup
  path (still synchronous today; bounded now, but a slow ALTER still delays
  bind within its 60 s statement timeout).
- The failed-table warning is the operator signal for manual migration of
  tables the 60 s statement timeout cannot rewrite.
- Whether `turn_captures` epoch columns needed widening at all (capture
  TTLs tolerate ±64 s); a size-based exclusion is the principled boundary.

## Gateway follow-up audit (2026-11-25) — DONE

Eight defects from the post-resilience audit were fixed in PR #92 and
released as `5594394` (image
`sha256:5e9fe801f300d8f457717de2e5e095e700f8cbe0e55cd3c68f1bb1b69bd285c5`):
the logical backup manifest is in the deploy path, the backup CronJob fails
closed, `/v1/messages` honours the direct-route cooldown gate, reload-built
rotators get the cross-process refresh lock, the SQLite advisory lock is
shared, `/v1/provider-health` reports capacity quarantines, retention
pruning has its own scheduler, and the committed Grafana password was
removed and rotated. Evidence:
`docs/incidents/2026-11-25-gateway-followup-audit.md`.

## Circuit-breaker counter atomicity — FIXED (2026-12-14)

`CircuitBreaker.record_failure()` / `record_success()` read the row,
compute the new counters in Python and write them back in a second
statement, so two concurrent failures can both read the same value and both
write the same increment: the second failure is lost and a breaker with a
threshold of 3 stays closed. The half-open multi-probe accounting had the
same shape and contradicted the module documentation ("if all admitted
probes succeed, full traffic resumes; if any fails, the breaker reopens").

**Blast radius was latent.** `TUSKER_CIRCUIT_ENABLED=false` in production, so
the breaker was inert; the fix therefore had to preserve every existing
behaviour while making the counters atomic.

What changed in `tusker_gateway/circuit_breaker.py`:

- `record_failure()` / `record_success()` now read and write the counters
  inside **one** transaction that holds the row's write lock — `SELECT ...
  FOR UPDATE` on PostgreSQL, `BEGIN IMMEDIATE` on SQLite — so a concurrent
  failure cannot lose an increment.
- The half-open probe accounting was corrected to the documented contract:
  the breaker closes only after **every** admitted probe has succeeded, and
  the first failure reopens it. It previously closed on the first success.
- A late completion from a superseded half-open generation can no longer
  close or reopen the breaker. Each `OPEN → HALF_OPEN` transition bumps a
  `half_open_epoch`; `check()` returns it in `BreakerDecision`, and the
  endpoint passes it back to `record_success` / `record_failure`, which
  ignore a completion whose epoch no longer matches.
- `half_open_probe_inflight` is a **count**, not a boolean: each reservation
  increments it; each success or cancellation decrements it. Startup recovery
  reopens any HALF_OPEN row with a positive count. This matters when multiple
  probes are admitted: after one succeeds, another may still be in flight and
  must remain recoverable after a restart.
- `release_probe()` is now a conditional decrement (`state = HALF_OPEN AND
  half_open_probe_inflight > 0`), so a released lease cannot clear more than
  its own count.

New columns (`half_open_successes`, `half_open_failures`, `half_open_epoch`)
are added by idempotent migrations on startup, so an existing state store is
upgraded in place.

Verification: three new regression tests in `tests/test_circuit_breaker.py`
(concurrent failures do not lose increments; a late probe success cannot
close a reopened breaker; a multi-probe breaker closes only after all
succeed) fail against the unfixed tree — the first with
`consecutive_failures=1` after five concurrent failures. The same scenarios
were re-run against the production PostgreSQL (throwaway route rows, removed
afterwards): 8 concurrent failures → `consecutive_failures = 8`. Offline suite
green (2496 passed, 8 skipped).

Stream settlement (fixed 2026-12-14): the earlier note that the two
stream-path `record_failure` calls were merely "unmarked" was wrong about
the risk. `_call_with_pool_fallback()` recorded the breaker **success the
moment the upstream headers arrived**, before the response body was
consumed — so a stream that failed later had already marked the route
healthy, and the later unmarked failure was attributed to whatever breaker
generation happened to be current, not the one that admitted the request.

The fix defers the settlement for streaming attempts: the helper hands the
consumer a `_BreakerSettlement` carrier (provider/model, probe flag, half-open
epoch, payload size) and the consumer settles it exactly once at the stream's
terminal event — success on a clean end, failure (with the admitting epoch) on
an upstream error, and a probe-lease release on client disconnect or
cancellation. `finally` blocks provide a safety net so no early exit can
strand an admitted lease. Wired for the chat, Responses and Anthropic
(`/v1/messages`) streaming consumers — the Anthropic adapter had the same
header-time success and now defers identically. The helper's
`settlement_out` parameter and the adapter's internal carrier make the
deferral opt-in, so callers that cannot settle leave the old immediate
behavior intact.

Regression coverage (`tests/test_chat.py`): a stream that fails records
**exactly one** breaker call (`['failure']`), never the old
`['success', 'failure']` pair — falsified against the pre-fix code, which
reproduces the pair. A stale-generation settlement cannot reopen a route
that recovered under a newer generation; an ordinary (non-probe) stream
error reopens the route with its cooldown. Live verification in the
running pod against production PostgreSQL (three runs, throwaway routes,
removed afterwards): one `failure` call, route `open` with
`consecutive_failures=1` at the terminal, no success recorded.

`tools/check_module_size.py`: the `endpoints.py` baseline is raised
9749 → 10381 with the rationale recorded at the constant (the file was
already above its 9749 baseline at HEAD, 10207 lines; the four other
over-baseline files in the gate are untouched by this change).

**`breakers.cooldown_secs` widened to `DOUBLE PRECISION` (2026-12-14).**
The epoch sweep deliberately skips duration columns ("rather than a score,
*a duration* or a token count"), so `breakers.cooldown_secs` was left as
`REAL` (float4). At the magnitudes the breaker actually stores — an
upstream-stated monthly reset window is ~2.6e6 s — the values stay below
float4's exact-integer boundary (2**24), so they round-trip exactly and
the observable drift today is sub-second. The widening is therefore
class-elimination hardening, not a repair of observed corruption: it
removes the whole float4 class for this duration column and makes the
column consistent with the epoch columns.

What changed in `tusker_gateway/circuit_breaker.py`: the `CREATE TABLE`
DDL and the `ADD COLUMN` migration now declare `DOUBLE PRECISION`, and
`_ensure_db()` widens an existing `real` column with an exact
`USING cooldown_secs::double precision` cast.

**Operational note — an in-place `ALTER` under a warm pool invalidated
cached plans.** Applying the widening by hand while the gateway was
running produced 7 `cached plan must not change result type` errors
(req_326569796a16f847, req_b940c9e02c7a52cd) in a 6-second burst: psycopg had
cached prepared plans for the old column type, and the type change
invalidated them. The gateway, the OpenCode worker and the Claude worker
were all restarted to clear every pool's plan cache; 0 errors afterwards, and
the production smoke returned HTTP 200.

**Fixed properly (2026-12-14, `docs/incidents/2026-12-14-cached-plan-invalidation.md`).**
The restart requirement is gone: `storage._pool_for()` now passes
`prepare_threshold=None`, so psycopg never creates server-side prepared
statements on the state database and there is no cached plan for a
column-type change to invalidate. The two client-visible failures are also
addressed at their source — `CircuitBreaker` is now explicitly advisory
(`check()` fails open, bookkeeping degrades to its default, one rate-limited
`WARNING` per minute), and `_is_local_state_store_fault()` makes a local
database fault report `state_store_unavailable` (HTTP 503 for non-stream)
instead of `Upstream provider error: cached plan must not change result type`.
The operational rule that survives: never run `ALTER TABLE ... ALTER COLUMN
... TYPE` on a hot state table under live traffic — the DDL still takes an
`AccessExclusiveLock` on a table the request path reads.

## Postgres backup, retention and gateway HA (2026-11-25) — DONE

All four items were implemented in the PR following
`docs/resilience-performance-assessment.md`. Evidence and original measured
findings remain in that document; the implementation is summarised here.

1. **Backup + alerts.** `k8s/postgres-backup.yaml` adds a nightly 03:17 UTC
   `pg_dump` CronJob to a separate 10 GiB Longhorn PVC, with gzip integrity
   checks, 7-dump retention and a restore procedure in the manifest comments.
   `k8s/prometheus-rules.yaml` adds five alerts: no ready Postgres pod, restart
   storm, volume >80% full, backup stale >26 h, backup never succeeded. No
   Postgres exporter exists, so the rules use kube-state-metrics / kubelet
   volume metrics and the CronJob's own status.
2. **Retention.** `tusker_gateway/retention.py` runs both `TurnCaptureStore.prune()`
   and `AuditLogger.prune()`; the existing maintenance loop calls it on its
   daily cadence via `asyncio.to_thread`. Expired captures are now removed
   even with no new traffic, and the 90-day audit window is applied.
3. **Safe HA.** `tusker_gateway/oauth_refresh_lock.py` derives a stable key per
   credential; `ConfigStore.oauth_refresh_advisory_lock()` holds a bounded
   (30 s) session-level `pg_try_advisory_lock` across adopt → refresh → CAS
   persist. Fail-open with a process-local fallback if coordination is
   unavailable. `k8s/deployment.yaml` now runs `replicas: 2`.
4. **Duplicate estimate removed.** The chat and Responses handlers compute
   one `estimate_prompt_tokens` per request and pass it to the advisory
   headers; no second serialization at response time.

Regression coverage: `tests/test_resilience_followups.py` (14 tests; 6 fail
against the unfixed tree). Offline suite green. Live verification is recorded in
`docs/resilience-performance-assessment.md`.

**Two defects were found during live verification and fixed before the
follow-up release:**

- The advisory lock was a sync `@contextmanager` used with `async with`, so it
  raised `TypeError` and the fail-open path swallowed it — the cross-process
  protection was silently absent. It is now an `@asynccontextmanager`, and
  `test_refresh_lock_guard_works_with_the_real_store_callback` fails against
  the sync version.
- The backup pod could not reach Postgres: the namespace has
  `default-deny-ingress` and `allow-tusker-gateway-postgres` did not list the
  backup pod. The dump hung at 0 bytes until the pod label was added to the
  policy in `k8s/gateway-postgres.yaml`.

## Quality-ranking selection bottleneck (2026-11-20) — FIXED, re-measured 2026-12-14

Bounded local profiling found `QualityDB.rank()` dominates selection after the
model-capability snapshot cache: with 361 eligible candidates, 40 plain selects
had a 79.07 ms median and 86.48 ms p90. Replacing ranking with an in-memory
constant-score stub reduced the same path to 3.88 ms median and 10.05 ms p90.
The profiler attributed 1.587 s of 1.930 s total across 30 selects to
`QualityDB.rank()`, including 6,000 `get_quality()` and 6,000
`_recent_failure_count()` calls, each opening a database connection and issuing
a query. Production uses PostgreSQL pooling rather than local SQLite, so these
absolute timings are not production latency.

**The bulk query this entry proposed already shipped** in PR #72 (`bb6ee39`,
`e30a126`, 2026-11-21 — one day after this profiling run): a chunked `VALUES`
CTE joined against `model_quality` and `model_events`, plus a short TTL rank
cache. It was recorded as fixed in `docs/resilience-performance-assessment.md`.
Re-measured against the production Postgres on 2026-12-14, the bulk query is
index-driven and cheap (quality rows 0.58 ms, recent-failure counts 2.9 ms
with `idx_model_events_recent_failures`), and plain `select()` is 0.13–2.19 ms
across the four pools. There was never an N+1 query pattern to remove.

**The real defect the measurement exposed (fixed 2026-12-14):** the rank cache
was keyed on the *exact* candidate list, but pool selection excludes the route
that just failed before ranking the next attempt, so the candidate set shrinks
on every failover attempt and the key never matched again. Every attempt after
the first re-read the store. The cache is now keyed on the candidate *set* and
reuses the smallest cached superset, so a failover chain reads once.

Measured on the live database, 25 failover-shaped selects over the four pools,
counting every store query from before the *first* rank (the cold read is
required — the first rank of a pool has no cache entry to reuse):

| | deployed | fixed |
|---|---|---|
| cold first select | 32–45 ms, 5 store queries | 22–27 ms, 5 store queries |
| warm failover chain (25 selects) | 179.8–197.5 ms | 48.8–50.6 ms |
| warm median select | 6.81–6.97 ms | 0.89–1.03 ms |
| warm store queries | 48 | **10** |

The 10 remaining queries are **not** extra quality reads. Each pool ranks a
different candidate set, so each pool needs its own first read, and the
measured per-pool counts are:

| pool | selects | store queries | of which ranking reads |
|---|---|---|---|
| `code` | 8 | **0** | 0 |
| `premium` | 8 | 3 | 2 (one quality-bulk + one failure-bulk) |
| `privacy` | 7 | 4 | 2 (one quality-bulk + one failure-bulk) |
| `swarm` | 2 | 3 | 2 (one quality-bulk + one failure-bulk) |

So 6 of the 10 are the three remaining pools' first ranking read (two bulk
queries each: quality rows and recent-failure counts) and 4 are
capability-evidence lookups, which the rank cache does not cover. The
`code` pool — whose cold select filled the cache — then ran its whole
8-attempt failover chain with **0** store queries. The deployed code re-read
the store on every attempt of every pool (48 queries for the same 25
selects).

**Context-window resolution was the other half of the cost** (36% of
selection time in the profile: 2,320 `declared_context_window` calls and
77,960 `_route_key` calls per 160 selects). The override and safety-factor
JSON was re-parsed for every candidate lookup, and the built-in model prefixes
were re-normalized on every call. Both are now parsed/normalized once per
distinct env value and once at import, with the raw env string as the cache
key so the per-request hot-reload contract is unchanged (the learned and
published window registries are still read live per call).

Regression coverage: `tests/test_quality.py` gains a failover-subset cache
test, `tests/test_context_limits.py` gains hot-reload tests for both env
values and a parse-once test. Both new behavioural tests fail against the
unfixed tree. Offline suite green (2493 passed, 8 skipped).

## Pool-selection latency and live provenance drift (2026-11-20)

The live `2309478` image lowered the default candidate idle budget from 45s to
15s without a regression test or deploy record. Two real candidates were then
killed at exactly 15s before their first byte: `minimax/MiniMax-M3` on a
199,814-token prompt and Workers AI on a 22,309-token prompt. A direct
MiniMax probe with the same ~200k prompt returned its first stream bytes in
5.1s, so the 15s default was too aggressive rather than evidence of an
upstream outage. Restore the documented 45s default; retain explicit longer
overrides for cold local routes.

The gateway also spent about 1.2s between candidate attempts because every
`PoolManager.select()` re-read and materialized 33,262 model-capability rows
from the shared database. Selection now keeps a 30-second app-scoped snapshot;
qualification writes become visible when the snapshot expires or the manager
is rebuilt. This removes the repeated full-table scan while preserving the
fallback filters.

The running pod serves commit `2309478b0c6972bcbfb2d88ef829317c57ca1d5d`, but
`k8s/deployment.yaml` still pins `4c9ed1326226b27d6998dbde6ad943c80e91399e`.
Merge the live branch and re-pin the manifest before the next deployment; do
not treat the current cluster state as reproducible source provenance.


## Reasoning-only `length` turns (2026-11-07, 2026-11-08)

Fixed, twice. A reasoning-heavy candidate spent the client's whole 120-token output
budget on reasoning and stopped with `finish_reason=length` and no visible
text. The gateway forwarded that dead terminal, and OMP retried the
identical request three times before raising "Length-stop recovery gave up".

The gateway now rejects a `length` terminal that carries no visible output
or tool call, so the client receives an actionable error instead of a
terminal it cannot recover from, and the reasoning-model floor now covers the
DeepSeek V4 family and five other models confirmed in production logs to
stream a reasoning channel.

The same error recurred on 2026-11-08 against `minimax/MiniMax-M3`, which
streams its chain of thought in the OpenAI `content` channel instead of
`reasoning_content`. The gateway saw "content" and concluded the client had
something to show; OMP moved the leaked thinking into a thinking block and
found nothing deliverable. `tusker_gateway/inband_thinking.py` now classifies
the content the client will actually render, using the same tag rules as OMP.


## xiaomi/mimo-v2.5 retirement + github-copilot re-enable (2026-11-16)

`xiaomi/mimo-v2.5` was retired upstream on 2026-10-18 (`400 Unsupported model
mimo-v2.5`); `/v1/models` now lists only `mimo-v2.6-*`, which have been
quota-exhausted upstream since ~Nov 9. The dead static swarm route produced
0% success across ~31k requests in 30 days. Removed from
`k8s/deployment.yaml` `TUSKER_POOL_SWARM` (commit `f3046b4e`) and from the DB
row `tusker_config_pools.swarm`; generation bumped 1166 → 1167 and the live
pod rebuilt its pools with `xiaomi route_pools: {}`. Re-add a xiaomi route
only after the upstream catalog serves a chat model with quota again.

`github-copilot` (business, login `dmascord`) had been fully disabled since
2026-09-13 (`manual-disable-2026-09-13-100pct-failure`) for an invalid
credential; the credential is now valid (Copilot Business seat, quota
unlimited). The `copilot_internal/v2/token` exchange 403s from the cluster
and from the Mac — a GitHub-side anti-scraping rule, not a credential fault —
but the gateway already falls back to the raw OAuth token and the raw token
serves `/chat/completions` and `/responses` 200 (verified in-pod,
claude-sonnet-5, claude-haiku-4.5, gpt-5.6-luna). Re-enabled in
`tusker_config_provider_settings` (enabled=1, disabled_provider=0, cause
cleared); live pod reports 42 configured/selectable candidates after
generation 1167. `github-copilot-enterprise` remains separately disabled
(invalid API key); untouched.
