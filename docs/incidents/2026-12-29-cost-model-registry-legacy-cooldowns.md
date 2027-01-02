# 2026-12-29 (follow-up) — Unwired cost model, legacy provider cooldowns, probe batches dispatching into fresh quarantines

Follow-up to `2026-12-29-attempt-budget-value-latency.md`. Chat latency
improved immediately after that deploy (all attempts=1 in the first
minutes), but both gateway pods still sustained ~1 CPU core. Profiled
with py-spy inside the pod: ~59% of samples in
`RouteCostModel._refresh`, called from selection threads via
`BudgetPacer._spend_by_provider`.

## Root causes

1. **The value cost model never received the catalog registry.**
   `PoolManager.__post_init__` built `RouteCostModel(getattr(self,
   "catalog_registry", None))`, but the dataclass field is `None` at
   construction and `app.py` assigns `catalog_registry` afterwards.
   In production `has_pricing` was therefore always False: every route
   scored value=0 (a constant after normalisation), list-price spend
   rows were all skipped (`cost_in is None` → `continue`), and
   subscription pacing never decayed anything. The empty rates dict
   also defeated the refresh cache guard (`if self._rates and ...`),
   so every `rates()` call re-ran `_refresh` under lock — hundreds of
   lock-taking no-ops per selection, amplified by every selection
   thread re-walking the full usage ledger on pacer TTL expiry.

2. **Legacy provider-wide cooldown rows outlived the cap that
   replaced them.** Before `ffbd360` (2026-12-12) capped inferred
   windows, provider mirrors were persisted verbatim. `ollama-cloud`
   (until 2027-01-05) and `workers-ai` (until 2027-01-09) sat at zero
   selectable routes while `PersistentCooldownStore.rehydrate`
   restored the full multi-week window every 90s on both replicas.
   Nothing re-probed them because the pool filters them out first.

3. **Qualification batches dispatched into quarantines created
   mid-batch.** All probe runners quarantine-checked candidates once
   at batch build. At 11:04Z the first structured/tool probes against
   `github-copilot-enterprise` returned quota 429s, cooling the
   provider — and the loops kept probing every sibling anyway
   (loopback probes bypass the gateway cooldown gate by design),
   writing a 3600s cooldown and a breaker failure per route
   (~28 routes in 38s; 216 breakers open cluster-wide at inspection).

4. **Per-chunk INFO diagnostics.** `tool diagnostics stream` and
   `assistant tool markup sanitized` logged at INFO per SSE chunk;
   a provider emitting markup in nearly every chunk produced
   thousands of lines for one tool turn.

5. **CLI pin drift.** The weekly drift CronJob was failing (by
   design) on Claude Code 2.1.332→2.1.358 and OpenCode 2.4.2→2.6.7;
   the cluster's copy of the checker still tracked the retired kilo
   CLI because the updated manifest had never been applied.

## Fixes

- `RouteCostModel.bind_registry()` wired from `app.py` at assignment
  time and lazily at selection; refresh is single-flight with a
  proper empty-snapshot cache; provider enumeration tolerates
  entries_for-only registries. `BudgetPacer` spend and `UsageMix`
  snapshots compute single-flight under their locks.
- `PersistentCooldownStore` caps restored provider windows anchored
  at `updated_at + provider_wide_cooldown_cap()` in `hydrate`,
  `rehydrate`, and `is_provider_active`, so legacy rows expire on
  schedule instead of sliding. Fresh windows are unaffected (they
  were already capped at persist time).
- Tool, structured, modality, composite, and privacy probe runners
  re-check `_route_is_quarantined` before every probe (unless the
  operator passed `ignore_cooldowns`), skipping siblings of a
  provider that cooled mid-batch.
- Per-chunk stream diagnostics demoted to DEBUG.
- CLI pins bumped (Dockerfile + CronJob env mirrors), CronJob
  manifest re-applied; adapter test suites pass on the new pins.

## Deliberately not changed

- Breaker semantics: probe/user timeouts still record failures.
  With the attempt budget fixed and batches no longer hammering
  cooled providers, trip churn should subside; revisit if half-open
  probe failures stay dominant.
- Value-routing weights (0.6/0.3/0.1): with pricing wired, the value
  term is now real for the first time (subscription multipliers and
  free routes genuinely rank up). Watch selection logs after deploy.
- Three terminal buildah pods (evicted/OOM-killed, November) were
  deleted by hand; the running buildah pod was untouched.
