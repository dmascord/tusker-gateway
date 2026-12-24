# 2026-12-24 — Both gateway replicas ran maintenance probes

## Symptom

`tusker-gateway` runs two HA replicas behind one Service, so request traffic is
load-balanced once. Background maintenance was not coordinated: every replica
started its own qualification-maintenance and media-qualification loops.

## Evidence

- The production Deployment declares `replicas: 2`; both replicas set
  `TUSKER_QUALIFICATION_MAINTENANCE_ENABLED=true` and
  `TUSKER_MEDIA_QUALIFICATION_ENABLED=true`.
- `tusker_gateway/app.py` created `qualification_maintenance_loop` and
  `media_qualification_loop` unconditionally in each process, with no leader
  election or shared lease.
- Shared PostgreSQL capability evidence lets a later qualification probe skip
  fresh candidates in some runners, but overlapping startup/rollout batches
  still duplicated work. `media_qualification_loop` has no freshness guard at
  all, so both replicas always ran every media cycle.
- Live startup logs around 05:35–05:36 UTC showed both replicas independently
  running the same background maintenance tasks.

## Fix

`tusker_gateway/maintenance_primary.py` now supervises both probe loops under
one session-level PostgreSQL advisory lock (`MAINTENANCE_PRIMARY_LOCK_KEY`,
namespaced apart from the OAuth refresh locks). Only the lock-holding process
starts the qualification and media loops. The lock stays on a dedicated pooled
connection for the lifetime of leadership; a replica that exits or loses that
session releases it automatically, and standby replicas retry acquisition and
take over.

SQLite mode remains single-process and is always primary, keeping local
development and existing direct-loop tests unchanged. Per-replica tasks that
must stay current in every process — catalog/capability refresh, cooldown
rehydration, and config reload polling — are deliberately not gated.
Idempotent retention pruning also continues on every replica.

`GET /status` now includes `qualification_maintenance.primary` and `role`
(`primary`, `standby`, `unavailable`, `stopped`, or `disabled`) alongside the
existing enabled/running fields.

## Verification

- Added `tests/test_maintenance_primary.py` covering PostgreSQL lock
  acquire/verify/release, standby behavior while another holder owns the lock,
  lock handoff after primary release, degraded-connection rejection, SQLite
  always-primary mode, primary-only loop start, lease-loss stop, shutdown
  cleanup, and unavailable→standby status transitions.
- Offline suite (excluding live upstream passthrough tests) passes.
