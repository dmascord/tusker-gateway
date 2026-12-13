# Epoch-column startup sweep wedged Postgres (503 outage, 2026-12-12)

**Status:** resolved · **Impact:** gateway 503s + pod crash-loop, ~13 h window
(2026-12-12 12:40Z → 22:16Z, intermittent; service served between lock
storms) · **Commit:** `1c89966d` (PR #117) · **Image:**
`sha256:cbc587d0d5739587e4adc98fc64515cf24096a0b16e9d9139ee811f43eafb45f`

## What happened

PR #117 shipped a startup migration (`widen_epoch_columns`) that rewrites
every single-precision (`real`) epoch column to `double precision`. The
sweep runs inside `on_startup`, **in one transaction, before the HTTP
server binds**.

`turn_captures` is **1.79 GB** (13 286 rows × ~140 KB payloads) with two
epoch columns (`created_at`, `expires_at`). Each `ALTER COLUMN … TYPE …
USING` is a full table rebuild taking **>5 minutes** on Longhorn. The
startup probe budget is 300 s (`periodSeconds: 5 × failureThreshold: 60`),
so:

1. The sweep altered the small tables first (audit, model_events,
   model_capability, model_quality …) but stayed **inside one open
   transaction**, holding `AccessExclusiveLock` on each of them while it
   ground away on `turn_captures`.
2. The request path blocked on plain `SELECT`s behind those locks —
   including on **pods still running the previous image**, because the
   locks are server-side.
3. `/health` never bound within 300 s → kubelet killed the container →
   the transaction rolled back (nothing widened) → the next container
   restarted the sweep from scratch. Crash-loop every ~5 min with a lock
   storm each cycle.
4. Smoke returned `503`; readiness/liveness failed on all replicas.

`pg_cancel_backend` / `pg_terminate_backend` on the sweep backends released
the locks and briefly restored service, but each pod restart re-armed the
sweep — cancelling was palliative, not curative.

## How it resolved

The sweep is idempotent (it only targets columns still reported as `real`).
On a warm-cache run a container eventually finished **all** remaining
rewrites inside the 300 s window and committed. From then on every restart
finds nothing to widen, so the same image became a no-op and the
crash-loop stopped. Verified 2026-12-13:

- 0 epoch-shaped `real` columns remain (was 33).
- `turn_captures.created_at/expires_at` = `double precision`.
- Fresh audit row: `created_at` vs payload `timestamp` Δ **0.261 s**
  (the ±64 s float4 error is gone).
- `provider_cooldowns.until_epoch` / `buckets.last_refill_at` off the
  100 s grid.
- 2/2 pods ready, no restarts, `/health` commit `1c89966d`, smoke `{"ok": true}`.

Operator intervention during the outage: repeated
`pg_cancel_backend(pid)` on `query LIKE 'ALTER TABLE%'` backends
(excluding the interactive `psql` session) to unblock the request path.

## Root cause

A schema migration with **unbounded runtime** was placed on the
**synchronous startup path** inside a **single transaction**, with no:

- size guard (a 1.8 GB table was eligible),
- per-`ALTER` commit (locks accumulated across the whole sweep),
- lock/statement timeout,
- separation from the probe-visible startup sequence.

The offline test suite could not catch this: SQLite no-ops the sweep, and
the Postgres fixtures have no large tables.

## Follow-ups

- [x] **Harden the sweep — SHIPPED 2026-12-14** (PR #120, commit `2bcd641`,
  merged as `74d2d75`, image `sha256:b4b048ec…`): per-table
  `BEGIN … COMMIT` with numeric `lock_timeout`/`statement_timeout`
  (`SET LOCAL lock_timeout = 15000`; the first attempt's unquoted
  `"15s"` string was a syntax error that made every ALTER fail and the
  sweep silently widen nothing), the catalog transaction committed up
  front so each table's block is a real transaction rather than a
  SAVEPOINT (a savepoint's `RELEASE` never drops the `AccessExclusiveLock`
  — verified live before the correction), a 100 MiB size guard inside the
  same per-table transaction, and per-table failure isolation with a
  logged warning. Regression tests in `tests/test_storage.py` run a fake
  psycopg connection that models implicit transactions and savepoints;
  they fail against the `9387d74` tree and pass against the correction.
  Live check in the running pod on a throwaway schema: `real` →
  `double precision` with 0 `AccessExclusiveLock`s left behind.
- [ ] Run it *after* the server binds (background task) — still on the
  startup path; each ALTER is now bounded by the 60 s statement timeout,
  but a slow table still delays bind within that budget.
- [ ] Consider whether `turn_captures` epoch columns needed widening at
  all (capture TTLs tolerate ±64 s); a size-based exclusion is the
  principled boundary.
- [ ] Any future startup migration must be budgeted against the 300 s
  startup probe: measure worst-case runtime on production-sized tables
  before merging.

## Timeline (2026-12-12 UTC)

| Time | Event |
|---|---|
| 12:39 | PR #117 merged; build `1c89966d` pushed, rollout starts |
| 12:41 | First sweep commits `audit_events.created_at`; continues into `turn_captures` |
| 12:45+ | Containers killed at 300 s; transaction rolls back; crash-loop begins. Old-image pods also fail (locks are server-side) |
| 12:40–13:11 | Alternating: sweep grabs locks → 503 → operator cancels backend → brief recovery → restart → repeat |
| ~13:11–22:16 | (Intermittent window; sweeps eventually committed on warm runs) |
| 22:16:47 | Final containers start: sweep finds nothing left, binds immediately; stable since |
| 12-13 | Verification: 0 `real` epoch columns, Δ 0.261 s audit timestamps, smoke OK |
