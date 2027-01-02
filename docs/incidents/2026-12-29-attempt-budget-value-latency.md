# 2026-12-29 — Code-pool chats burning the 300s aggregate attempt budget

## Symptom

Most `hermes-code` chats took ~300s and ended either as a 502
(`pool aggregate attempt budget exhausted`) or as a 200 whose stream finally
succeeded on a late attempt. Access logs for the preceding 3h showed median
3–5 candidate attempts per chat; slow examples ran 300–354s. `/health` and
`/ready` were fast (sub-200ms), Postgres was idle, and neither gateway pod was
CPU-saturated at rest — this was upstream wait time, serialised across
candidates, not gateway compute.

## Root causes

1. **Per-attempt idle budget (45s) below the socket read window (90s).**
   `TUSKER_PROVIDER_ATTEMPT_TIMEOUT_SECS` was unset in production, so the
   code default of 45s applied. For attempts that produce no chunks —
   non-streaming completions and silent reasoning phases — the idle budget
   is effectively a *total* budget: a healthy upstream needing 45–90s to its
   first byte was cancelled at 45s, recorded as a breaker/quality failure,
   and the request walked to the next candidate, which often met the same
   fate. Six serial 45s timeouts consume the 300s aggregate attempt budget
   before a viable candidate can answer. Successful requests routinely take
   50–60s in total (streaming chunks keep those alive), so 45s-to-first-byte
   is inside the healthy envelope for large tool turns.

2. **Value routing scored speed as unknown for every candidate.**
   `PoolManager.select` passed `latency_ms={}` to `score_candidates`, so the
   speed term was the neutral 0.5 for all routes and never differentiated a
   200ms route from a 45s one — despite latency being a documented term of
   the ranking. Enabled in production (`actual`) on 2026-12-28, this
   systematically promoted free/slow routes over measured-fast priced ones.

3. **Budget pacer 5-hour window never engaged after 05:00 UTC.**
   `_spend_by_provider` counted today's usage row toward the 5h window only
   when `ts >= now - 5h`, where `ts` is today's *midnight*. After 05:00 UTC
   no row qualified, so `window_5h_usd` pacing (e.g. Command Code GOAT)
   silently never decayed. Three existing tests caught this but only failed
   outside the 00:00–05:00 UTC window in which they happened to be written.

## Fixes

- `k8s/deployment.yaml`: set `TUSKER_PROVIDER_ATTEMPT_TIMEOUT_SECS=90`,
  aligned with `TUSKER_UPSTREAM_SOCK_READ_SECS`. The 300s aggregate budget
  still bounds the chain; per-provider overrides still only extend it.
- `QualityDB.avg_latencies()` bulk-reads the same last-`QUALITY_WINDOW`
  latency evidence the score recompute uses, through the existing rank
  cache (no extra store round trip per attempt). `PoolManager.select`
  passes it to `score_candidates`; any failure degrades to unknown
  evidence (neutral speed), never to a failed selection.
- `BudgetPacer` counts today's row toward the 5h window in full, matching
  its documented intent at daily granularity.
- MiniMax value routing reads the provider's M Plan interval and weekly usage
  percentages every five minutes. A fresh remaining-quota fraction discounts
  its published model prices; the discount expires after ten minutes without
  a successful refresh. The provider's own meter replaces guessed MiniMax
  dollar windows, while per-model price, quality, and measured latency still
  rank the MiniMax models. Other providers retain only their verified plan
  settings until an authoritative quota source is available.

Regression coverage: `test_avg_latencies_uses_the_recent_quality_window`,
`test_avg_latencies_reuses_the_rank_cache`,
`test_actual_mode_passes_measured_latencies_to_value_scoring`, and
`test_production_attempt_idle_budget_matches_upstream_sock_read` (pins the
90s env against the socket-read window). The three pre-existing pacing
tests now pass deterministically at any hour.

## Not changed

- Breaker behaviour on timeouts: still counts as a failure. With a sane
  idle budget, spurious timeouts (and the resulting trip/probe churn —
  ~40 routes were open or half-open at inspection) should largely stop;
  revisit only if probe failures remain dominant after this deploy.
- Value-routing weights (0.6 quality / 0.3 value / 0.1 speed): with real
  latencies the speed term is live, but free routes can still outrank
  priced ones on value. That is the documented intent of value routing.
- Whole-provider cooldowns observed at inspection (minimax, ollama-cloud,
  zai, workers-ai at zero selectable) — those are upstream quota/auth
  states owned by the cooldown subsystem, not this incident.
