# 2026-12-10 — Untagged context overrides, one candidate eating the whole deadline, and a Codex pool that read as empty

## Symptom

Three live OMP sessions routed through the gateway stalled. The client
showed the progress counter red:

> `────────── ⚠ first token after 2m55s · stream silent 2m54s`

In a 60-minute window 29 requests exceeded 30s. Top access-log latencies:

| latency | request | pool |
|---:|---|---|
| 420.0 s | `req_e17f69b05160bc5b` | privacy |
| 420.0 s | `req_1ab0fb5061205062` | privacy |
| 342.5 s | `req_96bbe2c6b6c91f6a` | code |
| 299.9 s | `req_cedbd62082b588de` | code |
| 283.8 s | `req_f456758dfb0952a7` | code |
| 215.0 s | `req_ac4e4b7ef198087d` | privacy |

## Timeline — `req_e17f69b05160bc5b` (privacy, ~266K-token prompt)

| Attempt | Candidate | Outcome |
|---:|---|---|
| 1 | `apim/gpt-5.6-luna` | 429 `Token limit will exceed based on estimated request tokens` |
| 2 | `openai-codex/gpt-6-luna` | 503 `no usable OAuth credential` |
| 3 | `openai-codex/gpt-5.6-luna` | 503 `no usable OAuth credential` |
| 4 | `mlx-mac/shirdel-coder-9b-claude-fable-5:vision-20261102` | `window=undeclared` → 265K prompt admitted → prefill → attempt timeout at **420 s** |
| 5–9 | `synthetic/*`, `mlx-mac/*`, `ollama-cloud/*` | instant timeout, `idle_budget=0.0s` |
| — | — | **504 after 420,032 ms**, `failure_class=provider_timeout` |

Nine candidates were tried and eight of them got no real chance: the first
one to consume the deadline took the whole request with it.

## Root causes

### 1. Untagged context-window overrides silently stop applying

`TUSKER_CONTEXT_WINDOW_OVERRIDES_JSON` declared

```
"mlx-mac/shirdel-coder-9b-claude-fable-5": 262144
```

but the Mac re-published the same weights as
`shirdel-coder-9b-claude-fable-5:vision-20261102`, and `inkling-2-mini` was
listed in the privacy pool by its full tag `inkling-2-mini:26b-a5b-nvfp4`
with no declaration at all. `_route_key` (`context_limits.py`) stripped only
`:latest`, so both looked up as *undeclared*.

Undeclared is worse than a wrong number: a route with no window is neither
filtered in pool selection nor clamped in `fit_output_budget`, and
`TUSKER_CONTEXT_SAFETY_FACTOR_JSON={"mlx-mac": 1.35}` has nothing to widen.
A 265K-token prompt was therefore admitted onto a 9B local model.

11 attempts hit `:vision-20261102` with `window=undeclared`. The same gap
existed on `opencode-cli/*`, `workers-ai/@cf/meta/llama-4-scout-17b-16e-instruct`
and `claude-code-cli/sonnet`.

### 2. One candidate could consume the entire request deadline

`TUSKER_REQUEST_TIMEOUT_MS=420000` and
`TUSKER_PROVIDER_ATTEMPT_TIMEOUT_OVERRIDES_JSON` gave `mlx-mac` *also* 420 s.
`TUSKER_PROVIDER_TOTAL_ATTEMPT_BUDGET_SECS` was unset, so
`_provider_total_attempt_budget_secs()` returned `None` and
`attempts_started_at` stayed `None` — the aggregate cap and its
"budget exhausted" early-exit were dead code in production. After the Mac
attempt, `_provider_attempt_timeout_secs` clamped every remaining candidate
to `deadline - 0.25 s ≈ 0`, which is why eight candidates "timed out" in
microseconds and the client saw silence instead of a failover.

The doc's own comment justified 420 s with the queue-wait allowance, but
`TUSKER_MLX_MAC_QUEUE_WAIT_SECS` is **20 s**.

### 3. The Codex pool read as empty for ~1 h 20 m

Both replicas logged `503 no usable OAuth credential`
(`reason=pool_empty_or_all_cooling`) continuously — 278 log lines, and that
warning is rate-limited to one per `(provider, model)` per 60 s, so the
underlying attempt count is higher. Every 266K privacy prompt therefore fell
through to the Mac.

The first hypothesis — an empty pool at startup because
`ConfigRuntime.initialize()` commits `_generation` before `_apply()` runs and
swallows the exception — was **falsified**:

- `openai-codex/gpt-6-luna` served **1453 successful requests today**
  (`provider_usage_daily`), and `model_events` shows continuous successes up
  to **09:50:56Z**, then nothing.
- A rotator built in-pod from the stored credentials reports
  `has_available_credential('gpt-6-luna') == True` for all three seats.
- `initialize()` in a fresh in-pod process succeeds (`generation 1842
  applied`, codex pool size 3).
- No `openai-codex` rows in `cooldowns` or `provider_cooldowns`, no
  `credential_model_exclusions` for `gpt-6-luna`/`gpt-5.6-luna`, and zero
  `credential cooldown set provider=openai-codex` events.
- The stored seats were issued 2026-12-07T11:53–11:55Z (the same minute as
  config generation 1842) and expire 2026-12-17, i.e. they were never
  rotated again.

The pool did not become empty — it became **unusable at 09:50:56Z**. The
only state that produces that 503 with three valid-looking seats is every
credential skipped inside `get_token`: on an upstream 401 the rotator calls
`invalidate_access_token`, which sets `expires_at_ms = 1` ("a revoked Codex
access token can still carry a future local expiry"); store adoption then
finds the same refresh token and declines, and if the refresh round-trip
fails permanently each seat is parked for 24 h
(`_refresh_failed_until`, in memory only). Nothing in the visible log window
covers 09:51 — the container log buffer had already rotated past it.

The 09:51 evidence is therefore indirect but consistent:
`model_events` stops at 09:50:56, the database still holds the 2026-12-07
tokens (so no refresh succeeded after the collapse), and a first request
after the restart either refreshes and recovers or logs the exact refresh
error.

## Fixes shipped

| # | Change | Where |
|---|---|---|
| A | `TUSKER_PROVIDER_TOTAL_ATTEMPT_BUDGET_SECS=300` — failover regains wall clock, and the client gets a classified error before the 420 s deadline | `k8s/deployment.yaml` |
| B | `mlx-mac` attempt budget 420 s → 240 s (stream idle window follows it) | `k8s/deployment.yaml` |
| C | `mlx-mac/inkling-2-mini: 262144` declared | `k8s/deployment.yaml` |
| D | `_declared_route_key()`: exact route first, then the untagged `model` key, so a re-published Ollama tag inherits the declaration. Two *declared* tags never merge, and a colon holding `/` (`hf:org/model`) is treated as a namespace, not a tag. Applied to both `declared_context_window` and `context_safety_factor`. | `context_limits.py` |
| E | `CodexTokenRotator.hydrate_needed()` / `hydrate_from_store()`: an empty pool with a wired store re-reads the credentials before the availability scan, with a 60 s backoff so a genuinely empty store cannot turn every request into a database read | `passthrough.py` |
| F | `ConfigRuntime.initialize()` commits `_generation` only after a successful `_apply`, so a failed rebuild is retried by the poll loop instead of pinning the pod on the environment fallback forever | `config_runtime.py` |
| G | `CodexTokenRotator` pool probe: when every seat is quarantined, one seat is tried per `TUSKER_OAUTH_POOL_PROBE_INTERVAL_SECS` (default 120 s) instead of answering 503 until the longest cooldown expires | `passthrough.py` |
| H | `note_credential_success()`: a call the upstream accepted clears that seat's quota and refresh quarantines | `passthrough.py` |
| I | `unavailable_reason()`: the 503 log names the real state (`pool_empty`, `all_credentials_cooling`, `all_credentials_need_reenrollment`, …) plus the earliest retry, the per-seat detail and the number of calls the rate limiter folded into it; a 503 that is waiting on a window carries `Retry-After` | `passthrough.py` |
| J | An exhausted-attempt pool that answered 429 now re-raises that 429 instead of downgrading it to a 503 | `passthrough.py` |

D closes the class, not just today's tag: any future `model:tag`
re-publication inherits the operator's declaration. Verified in-pod that
the 265K privacy estimate (× 1.35 safety) is now rejected for every MLX Mac
route:

```
mlx-mac/shirdel-coder-9b-claude-fable-5:vision-20261102  window=262144 admitted=False
mlx-mac/inkling-2-mini:26b-a5b-nvfp4                     window=262144 admitted=False
mlx-mac/qwen3.8-27b:128k                                 window=131072 admitted=False
```

E and F are hardening: neither explains today's 503, but each is a real path
to a permanently dead Codex pool with no recovery (an empty pool is only
rebuilt on a config *generation* change, and a steady database never
produces one).

## Follow-up: why the pool stayed dead for 1 h 20 m

G–J exist because the earlier fix set could explain *how* the pool became
unusable but not *why nothing brought it back*. Both Codex quarantines are
in memory and nothing ever re-reads them:

| Quarantine | Set by | Duration | Read by | Recovery |
|---|---|---|---|---|
| `_credential_cooldowns` (fingerprint + account identity) | an account-scoped 429 | parsed from the reset hint; hours to days for a weekly window | `get_token`, `has_available_credential` | none |
| `_refresh_failed_until` (per index) | a failed refresh round trip | 60 s transient, **24 h** for `refresh_token_reused` / `invalid_grant` | `get_token` only while the bearer is near expiry | store adoption, but only while near expiry |

The only exits were `POST /admin/codex/credentials/{label}/reset-cooldown`
and a pod restart. That is why the 503s stopped the moment the pods rolled —
not because the seats were fixed. Had the pool been trusted, the outage would
have lasted as long as the longest quarantine, up to the multi-day quota
window that produced the 429s in the first place.

The evidence for "in-memory quarantine" over "server-side quota death" is
indirect but one-directional: the database held three seats issued
2026-12-07 that expire 2026-12-17, `model_events` shows successes right up to
09:50:56Z and none after, no `cooldowns`/`provider_cooldowns`/
`credential_model_exclusions` rows were written, and a fresh in-pod rotator
built from the store reported all three usable. A cooldown that exists only
in a process explains all of that at once.

The diagnostics were the second half of the problem. One rate-limited line —
`reason=pool_empty_or_all_cooling`, at most once per `(provider, model)` per
60 s, with no counts — is indistinguishable from a cold start. Reproducing
the incident needed a quiet-hour audit query and a log-buffer archaeology
exercise that still could not recover 09:51.

### Behaviour now

* A fully quarantined pool is **attemptable**: one request per probe interval
  goes to the seat that becomes available soonest, so a stale quarantine
  costs one upstream call instead of an outage. The probe never replays a
  rejected refresh token against a store-less pool, and never forwards an
  expired bearer.
* A successful call **clears** the quarantine it disproved, so a seat comes
  back the moment the window actually resets rather than when the parsed
  duration says it should.
* A genuine quota window is now visible: `reason=all_credentials_cooling
  retry_after_s=… detail=codex-01:credential_cooling(3120s) …`, and the 503
  carries `Retry-After`.
* Seats whose refresh tokens were rejected say
  `reason=all_credentials_need_reenrollment`, which is the one state the
  gateway cannot fix itself.
* A pool that just answered 429 keeps that verdict for the client instead of
  being relabelled 503, so clients back off for the real window.

The probe interval is `TUSKER_OAUTH_POOL_PROBE_INTERVAL_SECS` (default 120 s,
floor 5 s). It is the bound on how long a *false* quarantine can outlive the
condition that caused it; it is deliberately not zero, because a real weekly
quota would otherwise be re-probed on every request.

### Follow-up 2 — the probe's cost, and a ranking that could not see it

The probe shipped on 2026-12-10 `8b11f25` and met a *real* window the same
night. A direct read of all three seats from inside the pod (one minimal
`/responses` call each, no tokens printed) returned:

| Seat | Result |
|---|---|
| `codex-01` | `429 usage_limit_reached plan=team window_min=10080 resets_at=2026-12-14 21:56Z` |
| `codex-02` | `429 usage_limit_reached plan=team window_min=10080 resets_at=2026-12-14 21:43Z` |
| `codex-03` | `429 usage_limit_reached plan=team window_min=10080 resets_at=2026-12-14 21:55Z` |

Three accounts on one ChatGPT team plan, a 7-day window, all exhausted
together — so **no Codex session had quota left**; the seats come back on
12-14 around 21:43–21:56Z. The gateway's cooldowns matched those
`resets_at` values to the minute, which is the good news: the absolute-reset
parser was reading the body correctly, and the seat releases itself when the
cooldown expires.

Two things that follow from that measurement:

* **A correct multi-day cooldown does not need probing every two minutes.**
  The seat cannot recover before its own reset, so each probe was a wasted
  upstream 429 plus a log line — one per probe interval, ~700 a day per pod
  at the base cadence (measured: a probe every ~3 minutes on each replica).
  `_probe_backoff_seconds()` now schedules the next probe at
  `min(remaining / 8, 3600 s)` with the base interval as a floor: the weekly
  window above is re-checked hourly (24 wasted calls a day instead of ~700),
  while a 5-minute window keeps the 120 s cadence. The cap is
  `TUSKER_OAUTH_POOL_PROBE_MAX_INTERVAL_SECS`, and it is also what bounds a
  *wrongly parsed* multi-day cooldown — the 2026-12-10 failure class — to one
  hour of recovery instead of never.

* **Ranking could not see any of it.** `openai-codex/gpt-6-luna` kept
  topping the privacy pool at score 82.33 while every seat was quarantined,
  so each turn spent its first attempt on a route that could only answer
  503 before failing over. `PoolManager.credential_rotators` now lets
  `select()` ask the rotator: a candidate whose pool has no usable seat is
  demoted behind every candidate that can serve, but is **not dropped** —
  when it is the only route left the request still reaches the rotator and
  gets the precise `all_credentials_cooling` reason, per-seat detail and
  `Retry-After` rather than an empty-pool error. `has_available_credential`
  returns true while a probe is due, so a recoverable quarantine is demoted
  only between probes and never for the length of the window.

## Operational note

A pod restart clears `_refresh_failed_until` — it is in-memory only. If the
refresh tokens were genuinely consumed, the first Codex request after the
rollout logs `oauth refresh failed ...` and the seats need
re-enrollment (`docs/migrations/2026-08-21-codex-migration/`); if they are
still live, `POST /admin/codex/credentials/{label}/reset-cooldown` is the
targeted reset, and it clears the refresh-failure cooldown as well as the
quota cooldown. Since G–J the pool also re-probes itself, so neither a restart
nor the reset endpoint is required to clear a stale quarantine.

## Secondary: the code pool is thin

165 of 283 routes are filtered `heavyweight` and 117 were in cooldown,
leaving ~70 eligible ~15 for the heaviest request shapes. Failover chains
reached 10–12 attempts and landed on genuinely slow free/CLI routes —
`opencode-cli/seaglass-alpha-free` timed out 7×, `iceman-free` 6×,
`ollama-cloud/*` 3× in two hours. Successful turns took 342 s
(`opencode-cli/big-pickle`), 283 s and 215 s. That is the other half of
"first token after 2m55s" and is not addressed here.

Both gateway pods were also `OOMKilled` (exit 137) at 03:22–03:30 the same
night, with a 3 GiB limit and 29 configured providers.
