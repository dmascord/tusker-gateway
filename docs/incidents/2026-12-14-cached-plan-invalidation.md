# 2026-12-14 — Cached plan invalidation broke requests as "Upstream provider error"

## Symptom

Two OMP sessions (`hermes-privacy`, privacy pool, streamed) ended with:

> Upstream provider error: cached plan must not change result type. Request ID: req_b940c9e02c7a52cd.

> Upstream provider error: cached plan must not change result type. Request ID: req_326569796a16f847.

The wording blamed an LLM provider. No provider was involved: `cached plan must
not change result type` is PostgreSQL SQLSTATE `0A000` (`FeatureNotSupported`),
raised by the gateway's **own** state store.

## Timeline (UTC, 2026-12-14)

| Time | Event |
|---|---|
| 01:09:49.915 | The `breakers` heap moves to a new relfilenode (`2192206`, plus a fresh TOAST relation), i.e. the table was rewritten by `ALTER TABLE ... ALTER COLUMN ... TYPE` |
| 01:09:50.156 | Postgres backend `178044`: `ERROR: cached plan must not change result type` on `SELECT provider, model, state, ... FROM breakers WHERE provider = $1 AND model = $2` |
| 01:09:50.458 | Same error, backend `177329` |
| 01:09:50.570 | Same error, backend `177442` |
| 01:09:50–51 | Both gateway replicas log `summary=cached plan must not change result type`, `failure_class=FeatureNotSupported`, `status=200` (stream already committed) |
| 01:15–01:16 | Gateway, OpenCode worker and Claude worker rolled/restarted, clearing every pool's plan cache (`TODO.md`, same day) |

Three pooled connections, two replicas, one 400 ms window — the signature of a
schema change applied to a live table while it was being read.

The trigger was the `breakers.cooldown_secs` widening
(`fix/breaker-cooldown-double-precision`, merged same day as `199b558`) being
applied **in place** against the production database rather than through a
drained rollout. The deployed image at that moment still declared
`cooldown_secs REAL` — checked inside the running pod — so the rewrite came
from the migration being applied by hand, not from a replica's startup
migration.

## Root cause

Two defects stacked on top of one ordinary migration:

1. **psycopg held server-side prepared statements on the state database.**
   After `prepare_threshold` executions on one connection (psycopg default: 5)
   psycopg creates a PostgreSQL prepared statement and reuses its cached plan.
   The breaker `SELECT` runs on every route selection, so every pooled
   connection crossed that threshold within minutes. An `ALTER TABLE ... TYPE`
   changes the result descriptor of that `SELECT`, and PostgreSQL then refuses
   to execute the cached plan. psycopg does not retry `0A000`; the error
   surfaces as if the query itself had failed. Because plans live on each
   *connection*, the DDL breaks replicas that did not run it — a restart is the
   only pre-existing cure.

2. **The breaker had no error handling.** `CircuitBreaker.check()` ran inside
   `_call_with_pool_fallback` (via `asyncio.to_thread`) and
   `payload_ceiling_bytes()` on the request path with no guard, so a
   state-store exception propagated straight into the request. The terminal SSE
   frame then went through `_public_stream_error`'s generic branch, whose
   template is `"Upstream provider error: {detail}"`, and psycopg's own text
   counted as client-safe, so the driver message was relayed verbatim.

The epoch sweep (`storage.widen_epoch_columns`) had already widened
`breakers.window_started_at` / `opened_at` at pod start, which is why earlier
starts logged nothing to widen and the only single-precision column left on the
table was `cooldown_secs`.

## Fix

1. **`tusker_gateway/storage.py`** — the shared state pool now passes
   `prepare_threshold=None`, so psycopg never creates server-side prepared
   statements on the state database. Without a cached plan there is nothing for
   a migration to invalidate, so this class of failure cannot recur for any
   future column-type change, on any replica, whether the DDL comes from a
   startup sweep or from an operator. State-DB statements are tiny next to
   upstream LLM latency, so the extra server-side parse per execution is not
   measurable. This also removes the need to restart every workload after a
   migration — the mitigation used on the day.

2. **`tusker_gateway/circuit_breaker.py`** — breaker state is now explicitly
   advisory. `check()` fails **open** (allowed, state `closed`, reason
   `breaker store unavailable`) when the store cannot be read, and the
   bookkeeping calls (`record_success`, `record_failure`,
   `record_accepted_payload`, `record_rejected_payload`, `release_probe`) and
   advisory reads (`is_active`, `consecutive_failures`,
   `payload_ceiling_bytes`, `snapshot`) return their safe default instead of
   raising. Faults log at `WARNING`, at most once per minute per process with a
   suppressed count. This also fixes a latent second bug: `record_failure` runs
   inside the failover handler's `except` block, so a store fault there
   replaced the real upstream error the caller was about to report.

3. **`tusker_gateway/endpoints.py`** — `_is_local_state_store_fault()`
   classifies by origin (`psycopg*`, `psycopg_pool`, `sqlite3`, or an exception
   whose own/cause/context chain carries `sqlstate`) rather than by message.
   Such failures now name themselves: stream frames carry
   `state_store_unavailable` ("The gateway's state store failed while handling
   this request"), and the non-stream envelope returns HTTP 503 with
   `Retry-After: 5` instead of a 502 `provider_error`, so a client does not
   quarantine a healthy provider route for a local database fault. This
   generalises the audit-failure precedent from `2026-11-24-audit-flock-eio.md`.

4. **Provider-health accounting** — both failover handlers in
   `_call_with_pool_fallback` now treat a local store fault the way they treat
   a request-level rejection: no breaker failure, no quarantine helper, no
   `_mark_permanently_failed`, and `failure_class=state_store_unavailable` in
   the access log instead of the driver's class name
   (`FeatureNotSupported`). The candidate-failure list used by the terminal
   aggregate uses the same label. Without this a database hiccup during an
   attempt would increment a healthy route's breaker counters and make later
   requests skip that route for the cooldown window.

## Verification

- New regression tests: `tests/test_circuit_breaker.py`
  (`test_store_fault_fails_open_rather_than_failing_the_request`,
  `test_store_fault_never_raises_from_bookkeeping`,
  `test_store_fault_warning_is_rate_limited`), `tests/test_chat.py`
  (`test_public_stream_error_names_state_store_fault_as_gateway_fault`,
  `test_public_provider_failure_response_uses_503_for_state_store_faults`,
  `test_local_state_store_fault_detects_driver_errors_by_origin`),
  and `tests/test_storage.py`
  (`test_state_pool_disables_server_side_prepared_statements`).
- Live evidence: `pg_class.relfilenode` for `breakers` (rewritten at
  01:09:49.9), the three Postgres `0A000` statements at 01:09:50, and the
  matching gateway access-log rows for `req_b940c9e02c7a52cd`,
  `req_1349406a091ce4ef` and `req_2be2926ec6d5311d`. `req_326569796a16f847`
  predates the surviving pods' log window; its client text is identical and it
  is recorded in `TODO.md` as part of the same burst.
- `pytest tests/ -p no:cacheprovider --ignore=tests/test_passthrough_providers.py`
  green (see the release record for the count at merge).

## Operating rules

- Do **not** run `ALTER TABLE ... ALTER COLUMN ... TYPE` against the shared
  state database while replicas are serving. Even with this fix the DDL takes
  an `AccessExclusiveLock` on a table the request path reads. Apply migrations
  through the startup path (bounded, per-table) or during a drain.
- With `prepare_threshold=None`, an in-place migration no longer requires
  restarting every workload that shares the pool; the old rule ("restart the
  gateway, the OpenCode worker and the Claude worker after any schema change")
  still applies to any deployment that overrides the pool kwargs.
- An access-log `failure_class=state_store_unavailable` (and, in older rows,
  `FeatureNotSupported` / SQLSTATE `0A000`) means "gateway state store", not
  "upstream provider".
