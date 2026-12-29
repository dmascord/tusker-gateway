# Gateway model routing

How the gateway picks a (provider, model) pair when a client sends a virtual
alias like `hermes-code`, `hermes-privacy`, `hermes-premium`, or `hermes-swarm`.


## Value-weighted routing (shadow-first)

Eligible routes can be ranked using reliability, model strength, latency, and
effective cost under the provider's subscription plan. Configure plan economics
under `provider_plans` in runtime config:

```json
{
  "provider_plans": {
    "commandcode": {
      "multiplier": 0.143,
      "window_5h_usd": 14,
      "window_week_usd": 35,
      "trains_on_data": false,
      "retention_days": 0
    }
  }
}
```

`TUSKER_VALUE_ROUTING` is read per request and defaults to `shadow`:

- `shadow`: compute value ranking and record actual→value divergences, while
  preserving existing quality-ranked selection.
- `actual`: use value-adjusted ranking after eligibility and privacy filters.
- `off`: skip value scoring.

Unknown catalog prices receive no value credit and cannot win solely because
their price is missing. Subscription-window spend comes from the provider
usage ledger at list price. Pacing decays only the value term and withholds a
route after a configured window is exhausted.

MiniMax quota is read from its M Plan usage endpoint every five minutes. A fresh
snapshot supplies one provider-level remaining-quota fraction; it temporarily
discounts MiniMax's published model prices, fading linearly as quota is used.
Published prices still order models within MiniMax alongside measured quality
and latency. The snapshot expires after ten minutes, and an unavailable read
removes the discount. Provider/model cooldowns remain the immediate gate for
upstream quota and availability errors. Other providers keep their existing
verified plan multipliers until an authoritative live quota signal is wired;
the usage-ledger windows are estimates, not live balances.

`trains_on_data: true` is a hard privacy exclusion for ZDR pools. It does not
affect non-private pools. Provider `zdr_ok` remains a separate required gate.

Production's explicit `TUSKER_PROVIDER_PLANS` entries are:

```json
{
  "commandcode": {
    "multiplier": 0.1,
    "window_5h_usd": 20,
    "window_week_usd": 50,
    "window_month_usd": 100
  },
  "ollama-cloud": {"multiplier": 0.3333333333333333, "window_month_usd": 60},
  "opencode-go": {
    "models": {
      "muse-ember-1.1": {"window_month_usd": 60},
      "deepseek-v4.1-flash": {"window_month_usd": 100},
      "deepseek-v4.1-flash-fast": {"window_month_usd": 20}
    }
  },
  "github-copilot-enterprise": {"models": {"*": {"window_month_usd": 39}}},
  "openai-codex": {},
  "synthetic": {}
}
```

Model-scoped allowances are estimated from gateway-recorded tokens and list
prices. They do not include cached-input pricing or a provider's current
balance. GitHub's $39 is the documented per-seat allowance, applied as a
route-level estimate because the config does not know the org's pooled seat
count. It is not a safe org-level hard cap. Codex Business and Synthetic Go
are explicit but unpaced because their published allowance units cannot be
mapped to this estimator without inventing dollar limits.

### Configured subscription plans

`TUSKER_PROVIDER_PLANS` is a JSON object keyed by gateway provider. `multiplier`
is the effective cost ratio against published list prices; `window_5h_usd` and
`window_week_usd` are list-price usage caps consumed by the pacer. The pacer
uses gateway usage and catalog pricing to estimate spend; it does not read
vendor balance or quota meters. Configure only verified account terms, and
leave unavailable or unknown values unset rather than substituting a guessed
plan. In particular, the code's 5-hour / weekly windows are estimates from
usage-ledger spend, not authoritative provider quota enforcement.

Verified terms from the operator or provider documentation:

- Command Code GOAT: $10 subscription buys up to $100 of included usage,
  with $20 / 5h and $50 / week caps. Effective multiplier 0.10.
- OpenCode Go: $10/month. Model-specific monthly allowances are configured
  for Muse Ember 1.1 ($60), DeepSeek V4.1 Flash ($100), and DeepSeek V4.1
  Flash Fast ($20). These are approximate route-level ceilings from the
  shared account allowance, not live remaining quotas.
- Ollama Cloud Pro: $20/month includes $60 usage credits. Effective multiplier
  1/3; its published allowance is monthly, not a separate 5-hour or weekly
  subscription cap.
- OpenAI Codex: Standard Business seats are $25/month. OpenAI describes usage
  as task-dependent and shared across ChatGPT/Codex; the explicit provider
  entry has no guessed multiplier or dollar window.
- GitHub Copilot Enterprise: 3,900 AI credits per licensed user/month
  (1 credit = $0.01). The configured wildcard monthly allowance is $39 per
  route, not the shared organization pool; this approximates a single seat
  and can under/overstate shared pool availability.
- Synthetic Go: $9/month with weekly-regenerating quota. No USD allowance is
  published, so its explicit provider entry has no spend window; the gateway
  cannot pace the quota in its native units.
- Muse Code Everyday: $5/month, with shared five-hour and weekly allowances
  expressed as usage, not a published token-dollar cap. Requests run through
  the dedicated CLI worker, not the gateway provider plan scorer.
- Other providers without verified subscription terms use list-price billing
  (`multiplier: 1.0`) and no pacing windows. A provider may still have credits,
  free-tier limits, or account budgets unknown to this configuration.
## Pool tiers

The gateway has four pools, each with a different tier of models:

| Pool | Tier | Heavyweight allowed? | ZDR enforced? |
|---|---|---|---|
| `code` | Cheap baseline with explicitly configured paid fallbacks | No (dropped) | No |
| `privacy` | ZDR-safe cheap tier | No (dropped) | Yes |
| `premium` | Paid tier | Yes (kept) | No |
| `swarm` | Local / self-hosted | Yes (kept) | No |

The privacy pool is intentionally not a manually curated fallback list. Its
deployment configuration starts with no static models and discovers only
approved ZDR providers. Every discovered privacy candidate must first pass the
current behavioral tool-call qualification before it is selectable, including
requests that do not contain tools. This keeps catalog metadata, stale manual
entries, and models that merely claim tool support from entering the privacy
pool.

### Provider deployment allowlists

Provider-native catalogs may expose more model names than the account actually
provisions. The registry supports `catalog_models` for provider metadata, but a
pool must opt into catalog discovery separately. APIM's `/models` endpoint is a
broad Azure Foundry catalog rather than an inventory of this gateway's deployed
routes, so APIM is not an automatic privacy-pool catalog provider. The privacy
pool keeps the explicitly configured `apim/gpt-5.6-luna` route; the provider's
`gpt-6-luna` route remains available through explicit passthrough.

The explicit privacy routes use relative weights to keep the local MLX route as
the normal first choice while retaining APIM as a ZDR-compliant fallback. A
weight changes selection probability only within the highest quality tier; it
does not bypass cooldowns, capability qualification, or fallback rotation.

The tier is the source of truth — `PoolManager.pool_keeps_heavyweight()` returns
`True` for `premium`/`swarm` and `False` for `code`/`privacy`. Callers can override
per-request by passing `heavyweight_ok=True/False` to `PoolManager.select()`.

### Operator latency deny-list

The deployment's `TUSKER_BLACKLISTED_MODELS` removes routes from every pool,
including auto-catalog candidates. On 2026-10-14, 14-day Prometheus latency
data and the retained gateway logs showed no repeatable hour-of-day relief for
the chronically timing-out candidates, so time-based demotion would not reduce
timeouts. These routes are therefore denied continuously until upstream health
is re-established:

- `alibaba/qwen3.8-flash`
- `alibaba/deepseek-v4-flash-0731`
- `ollama-cloud/glm-5.3-flash`
- `synthetic/hf:zai-org/GLM-5.3-Flash`
- `xiaomi/mimo-v2.5-pro`
`mlx-mac/inkling-2-mini*` was denied on 2026-11-27 while it was
unqualified, and the entry was lifted the same day once the route passed
all three privacy gates. The first measurement used the IQ4_NL GGUF build
under llama.cpp, which measured 3-5x slower than the curated
`mlx-mac/qwen3.8-27b` route (sequential text 35-59 s versus 10 s) and
failed the behavioral tool-contract probe (`stream-tool-contract-v1`)
after 175.9 s with zero tool calls. The native NVFP4 MLX build
(`inkling-2-mini:26b-a5b-nvfp4`) reverses that: measured warm on the MLX
Mac it answers a 300-token turn in 5.7 s and a tool turn in 5.6 s,
against 16.4 s and 18.0 s for `qwen3.8-27b` and 6.8 s and 5.1 s for
`shirdel-coder-9b-claude-fable-5`. It now serves the privacy pool as a
curated static route.

Two operational notes for the MLX Mac:

- the Ollama `/v1` endpoint ignores a per-request `num_ctx`, so a
  per-model context window requires a derived tag
  (`PARAMETER num_ctx 131072` for `qwen3.8-27b:128k`). The server-wide
  `OLLAMA_CONTEXT_LENGTH` stays at 262144;
- the route needs the full Ollama build (the Homebrew bottle has no MLX
  runtime and rejects the model with `this model requires MLX support`).

#### Self-closing tool-call markup

Inkling 2 Mini answers a tool request with the call in assistant content
as a self-closing tag whose name is the tool name and whose attributes
are the arguments:

```
<tusker_capability_probe path="/v1/canary/probe" />
```

`parse_text_tool_calls` in `tusker_gateway/tool_formats.py` parses that
form, but only for tools the request actually asked for
(`allowed_tool_names`). The scope is required: without it the shape is
indistinguishable from ordinary HTML such as `<body class="x">`, which
would otherwise be promoted to a spurious tool call.


### Ollama Cloud retirement policy

Ollama Cloud announced retirement of `minimax-m2.7`, `mistral-large-3:675b`,
and `nemotron-3-nano:30b` on 2026-11-09. Production blacklists those exact
`ollama-cloud/*` routes so stale DB pool rows and explicit provider routes fail
before dispatch. Current catalog replacements observed on 2026-10-30 are
`minimax-m3`, `mistral-large-4`, and `nemotron-3-super`; catalog discovery may
also add other supported models. Historical migration files and dated test
fixtures are intentionally left unchanged.

## Heavyweight classification

A model is **heavyweight** when *either*:

1. Its slug is in `tusker_gateway.heavyweight.HEAVYWEIGHT_SLUG_OVERRIDES`, or
2. Its pricing (per 1M tokens) exceeds `cost_input >= $1` OR `cost_output >= $3`
   AND pricing data is available from models.dev or the provider's pricing
   overlay.

**Tagged variants inherit their base slug's classification.** A slug such as
`deepseek-v4-pro:0813` is matched against the override set by its base
(`deepseek-v4-pro`) as well as the full string, so a dated or platform-tagged
build of a heavy model cannot slip past the gate. Cheap bases stay cheap:
`deepseek-v4-flash:0731`, `glm-5.3-flash` and `gemma4:31b` are not heavy.

| Family | Heavy slugs |
|---|---|
| OpenAI Codex | `gpt-5.6-sol`, `gpt-5.6-terra`, `gpt-5.5`, `gpt-5.4`, `gpt-6-astra` |
| Anthropic Claude | `claude-sonnet-4.6`, `claude-opus-4.6`, `claude-sonnet-4.5`, `claude-opus-4.5` |
| Google Gemini | `gemini-2.5-pro`, `gemini-3-pro` |
| Cohere | `command-a-plus-05-2026`, `command-a-03-2025` |
| Other | `mistral-large-3:675b`, `deepseek-v4-pro` |
| Synthetic.new (usage-heavy) | `Kimi-K3`, `syn:large:vision` |
| Ollama Cloud (usage-heavy) | `kimi-k2.6`, `kimi-k2.7-code`, `kimi-k3` |
| Qwen Max tier | `Qwen/Qwen4-Max`, `Qwen/Qwen3.8-Max`, `Qwen/Qwen3.8-Max-0902`, `Qwen/Qwen3.8-Max-Prime`, `Qwen/Qwen3.7-Max` |

**Ollama Cloud pricing overlay.** Neither ollama's `/v1/models` payload nor
models.dev carries cost data for ollama-cloud, so pricing-based detection
would classify every model as cheap. `OLLAMA_CLOUD_PRICING`
(`tusker_gateway/catalog.py`) overlays ollama.com's published per-1M-token
prices onto catalog entries.

The overlay stores **peak** rates, not off-peak rates. Ollama applies off-peak
pricing outside 12:00-18:00 UTC on weekdays and all day on weekends, so an
off-peak row understates what the same request costs at peak. The gate must
see the rate a request is actually charged at the worst time of day.

This matters because Ollama's "extra high usage" models are exactly the ones
priced above $1/M in or $3/M out at peak. The overlay previously stored
off-peak rates, which put `deepseek-v4-pro` at $0.66/$1.98 — under both
thresholds — so it was admitted to the cheap `code` pool at weight 1.0 and
drained the subscription's weekly allowance (reported 2026-11-07). At peak
($1.32/$3.96) it is correctly heavy, and the slug override catches the
`:0813` tag as well.

Under the $1/$3 thresholds the overlay marks `deepseek-v4-pro`,
`glm-5.1`, `glm-5.2`, `glm-5.3`, `kimi-k2.6`, `kimi-k2.7-code`, `kimi-k3`,
`kimi-k3.1-pro`, `muse-spark-open` and `nemotron-3-ultra` heavyweight by
pricing. Slug entries also cover `kimi-k2.6`, `kimi-k2.7-code`, `kimi-k3`
(synthetic), and `Kimi-K3` so static pool lists (no cost data) stay filtered.
`glm-5.3-flash`, `deepseek-v4-flash`, `gemma4`, `mimo-v2.6-flash`,
`minimax-m3`, `mistral-large-3` and the cheap minimax variants stay
cheap-tier. Slugs with no published price stay non-heavyweight (conservative
default).

**Not** in the override set (cheap-tier codex slugs):

- `gpt-5.6-luna` (cheapest codex slug, kept in privacy)
- `gpt-5.4-mini` (kept in privacy)
- All `:free` OpenRouter slugs (e.g. `openai/gpt-oss-20b:free`)

`gpt-6-astra` is deliberately in the heavyweight override set. The premium
pool opts into the authenticated `openai-codex` catalog, so Astra is adopted
there automatically when the live Codex catalog advertises it. It remains
excluded from the cheap `code` and privacy pools; its `privacy_zdr=passed`
record is gateway qualification evidence for the route, not a general claim
about the provider's policy.

### `gpt-6-luna` is a static route, not an auto-catalog entry

The Codex catalog does **not** publish `gpt-6-luna`. A live capture of
`chatgpt.com/backend-api/codex/models` (2026-12-02) lists six models —
`gpt-5.6-luna`, `gpt-5.6-sol`, `gpt-5.6-terra`, `gpt-6-astra`, `gpt-reserve`
and `codex-auto-review` — and `gpt-6-luna` is absent from all of them.

The backend nevertheless serves it. A direct Codex response request with the
`gpt-6-luna` slug returns HTTP 200 and the response reports
`model: gpt-6-luna`, while a deliberately bogus slug is rejected with
`model_not_found`. Auto-catalog can only adopt what the catalog publishes,
so the route is configured statically in `TUSKER_POOL_CODE` and
`TUSKER_POOL_PRIVACY`.

Pricing (models.dev) puts `gpt-6-luna` at $0.10/$0.50 per M against
`gpt-5.6-luna` at $0.20/$1.20 and `gpt-6-astra` at $10/$50, so it is
classified as a cheap-tier slug and stays out of the heavyweight override
set. In the privacy pool it carries weight `0.05`, which reduces its
selection probability when it ties with other candidates in the top quality
tier; quality ranking, cooldowns, capability gates and session stickiness
still decide whether it is selected.

**Measured context window.** A Codex response request with that slug
completes at 916,372 input tokens and fails with
`context_length_exceeded` at ~920k; `gpt-5.6-luna` has the same boundary.
Both are recorded in `learned_context_windows` as 922,000 (the published
input limit). The Codex catalog's `context_window` field (272,000) is a
session default, not the ceiling, and `max_context_window` (872,000) does
not describe either slug's observed limit — the route accepts more than
both.

To override per-entry (force a normally-light model to be heavy or vice versa),
add `"heavyweight": true|false` to the entry in `TUSKER_POOL_*`:

```json
{"provider": "openai-codex", "model": "gpt-5.6-luna", "heavyweight": true}
```

## Selection algorithm

For each request to `hermes-code`/`hermes-privacy`/etc:

1. **Session stickiness** (if a session_id is provided): reuse the
   previously-selected (provider, model) if it's still a candidate.
2. **Filter candidates** by:
   - Excluded set (per-request, e.g. previous failed fallback)
   - Provider not in registry (skip — avoids ProviderError cascade)
   - Context window too small for the request
   - **Heavyweight filter** (cheap-tier pools drop heavyweight entries)
   - **Privacy provider policy** (`zdr_ok`) for the privacy pool
   - Cooldown active for this (provider, model)
   - Required input modalities (for example, image requests skip known text-only models)
   - Behavioral tool qualification for the privacy pool (a passing current
     streaming tool contract is required even for ordinary chat)
   - Composite image-plus-tool qualification when an image-bearing request
     also supplies tools (see below)
   - ZDR + EXCLUDED_PROVIDERS env var (privacy pool only)
   - Operator model blacklist (`TUSKER_BLACKLISTED_MODELS`)

For an image-bearing request that also supplies tools, selection requires the
model's latest `input_image_tools` capability record to be `passed` with probe
version `image-tool-contract-v3` (v3 fixed the probe fixture: the previous
image held a 2x2 quadrant grid with no middle stripe, so the required colour
observation was impossible and honest vision models scored `unsupported`).
Image-only and text-tool qualification are
not combined implicitly: a route that passes only one half is excluded before
the upstream call. The same requirement is applied on ordinary selection,
fallback attempts, recovery probes, and session-sticky re-selection.
3. **Rank by quality score** (descending) from `model_quality.db`. New models
   use an adaptive floor (median - 20.0 clamped to 20.0). Models with an LLM
   Stats rank receive an additional score bonus (see
   [LLM Stats rank preference](#llm-stats-rank-preference)) so better-ranked
   models are preferred within their quality band.

   A provider rate limit (HTTP 429) is an availability signal about the
   upstream account, not evidence about the model, so it never lowers the
   learned quality score: the attempt is still counted in the provider usage
   ledger and still triggers the route cooldown, but no quality event is
   written. Without this, a provider whose subscription quota is exhausted
   sinks every one of its routes below healthy competitors and stays there
   long after the quota recovers, because the rolling window still holds the
   rate-limit failures. Every other upstream failure (5xx, timeouts, dropped
   streams) still counts against the score.
4. **Pick the top-ranked candidate** and remember it for the session.

### Selection diagnostics

Each selection emits two bounded INFO lines on the `tusker_gateway.pools`
logger, so an operator can see *why* a route was or was not chosen without
inferring it from aggregate usage:

- `pool '<pool>' selection diagnostics ... filters=<counts> excluded=<route>=<reason>`
  names every configured route that was filtered out and the first check it
  failed (for example `alibaba/deepseek-v4.1-flash=cooldown` or
  `synthetic/hf:deepseek-ai/DeepSeek-V4.1-Flash-1017=tool_qualification`).
- `pool '<pool>' selected=<provider>/<model> score=<n> tier_size=<n> tier=<routes> ranked=<...>`
  names the winner, its score, the tier it was chosen from, and the ranked
  candidates behind it.

Only provider/model names are logged — no request content. The excluded-route
list is truncated to 12 entries and the ranked list to 8, and the line reports
how many entries were omitted (`omitted=<n>`). Routes naming commonly-asked
model families (`deepseek`, `glm-5.3-flash`) are listed first, so a truncated
line still names the route an operator was asking about.

The `tool_qualification` exclusion reason carries the gate's verdict, so a
transient hold-back is distinguishable from a capability verdict:

| Reason | Meaning |
|---|---|
| `tool_qualification:missing` | No qualification record exists for the route. |
| `tool_qualification:transient_holdback:<failure_class>` | The last probe hit a provider 429/5xx/transport failure. Availability, not the tool contract — retryable once the route recovers. |
| `tool_qualification:auth_failed` | The probe was rejected with 401/403. The credential cannot access the model; only credential rotation recovers it. |
| `tool_qualification:failed:<failure_class>` | The probe answered and did not produce a usable tool call. A real capability verdict. |

The verdict segment comes from the gate outcome (the probe level), not from
the stored status string, and the optional suffix is the probe's
`failure_class`, omitted when the probe recorded none. Other exclusion
reasons are unchanged.

All three selection paths are covered: a normal ranked selection, a
session-sticky reuse (logged as `score=sticky`, because the sticky path
returns before the candidate filter loop), and the no-quality-evidence
fallback. Set `TUSKER_SELECTION_LOG=false` to silence the lines.
The diagnostics exist because a preferred model being absent from the
served set was otherwise indistinguishable from it simply ranking lower.

### LLM Stats rank preference

The gateway periodically syncs capability rankings from
`api.llm-stats.com` (`TUSKER_LLM_STATS_API_KEY` enables it; a daily
background task plus the one-shot
`python -m tusker_gateway.tools.sync_llm_stats` importer). The sync stores
per-model verdicts in `llm_stats.db`:

- **pass** — its best rank across the tracked category windows is within
  the cutoff (`TUSKER_LLM_STATS_MAX_RANK`, default 25). Selection prefers
  these.
- **excluded** — present in a tracked window but best rank beyond the
  cutoff (`TUSKER_LLM_STATS_MAX_RANK`, default 25). What that means is
  controlled by `TUSKER_LLM_STATS_ENFORCEMENT`:
  `drop` (default) removes the model from every pool like a blacklist
  entry; `prefer` keeps it selectable but orders it behind better-ranked
  models, so traffic uses the strongest model that still has quota and
  health and falls through to weaker ones only when the stronger ones
  are cooling down, capacity-gated, or breaker-tripped.
- **unknown** — absent from every top-50 window (private, local, or
  simply outside the rankings windows; fails open; selectable, no bonus).

Evidence comes from the aggregated rankings windows only. One
`GET /rankings?category=<cat>&limit=50` request per tracked category,
so a sync costs five requests. Upstream caps ``limit`` at 50
(returns 422 above it) and ignores ``offset`` / ``page`` parameters,
so the windows cannot be paginated to look further down the leaderboard.
The per-model detail endpoint is deliberately unused: its ranks are
per-benchmark leaderboard positions, not cross-model category positions,
so they are not comparable with the cutoff. Consequence: only models
inside a tracked top-50 window can be excluded; weaker-than-window
models stay `unknown` and selectable.

#### Website seed provenance

Models ranked below the top-50 windows (e.g. `gpt-oss-20b`) can be seeded
from the llm-stats.com homepage, which publishes the same category
leaderboards to depth ~375 as server-rendered data. The seed is an
explicit operator action, never automatic:

    # Compute without writing (safe to run anytime):
    python -m tusker_gateway.tools.import_llm_stats_seed --dry-run
    # Import (fetches 5 API windows for anchoring + the homepage):
    python -m tusker_gateway.tools.import_llm_stats_seed
    # Deterministic/offline: read a saved homepage snapshot instead of HTTP:
    python -m tusker_gateway.tools.import_llm_stats_seed --html page.html

Mechanics and guarantees:

- The homepage leaderboards are parsed from named `category_id` keys and
  accepted only when the site key matches a tracked category **and** the
  ordered top-50 agrees with the API window (>=90% positional overlap,
  `MATCH_MIN_OVERLAP`), or when an array matches the window exactly under
  a different key. If the site changes shape, the affected category is
  skipped — a wrong verdict is not producible from a mismatch.
- Seed rows carry `evidence=site_seed` and are written only for pool
  models **absent from every API window**; rows with API window evidence
  are never overwritten. API evidence always wins on the next sync.
- Seeds age out: the daily sync carries a `site_seed` row forward only
  while it is younger than `TUSKER_LLM_STATS_SEED_MAX_AGE_SECS`
  (default 7 days); after that the model degrades back to `unknown`
  unless the seed is re-imported. Set the variable to `0` to disable
  retention entirely.
- A seeded `excluded` verdict behaves exactly like a window-derived one:
  a deep rank beyond the cutoff drops the model from its pools (`drop`)
  or orders it last (`prefer`), per `TUSKER_LLM_STATS_ENFORCEMENT`.

Coverage source: `docs/llm-stats-coverage-2026-09-27.md`.

#### Strength probe for unknown models

Models absent from every llm-stats window (aggregator aliases like
`opencode-cli/big-pickle`, private models like `synthetic/syn:*`) are
`unknown` and select without a rank bonus — below every ranked model,
even weak ones. The strength probe measures them on the same yardstick:

    # Report without writing (safe to run anytime):
    python -m tusker_gateway.tools.probe_strength --dry-run
    # Probe every unknown pool model and write probe verdicts:
    python -m tusker_gateway.tools.probe_strength
    # Explicit targets/references:
    python -m tusker_gateway.tools.probe_strength \
        --models opencode-cli/big-pickle \
        --refs zai/glm-5.3-flash,groq/openai/gpt-oss-20b

It sends a deterministic, mechanically graded question bank (multi-step
arithmetic, multiple choice, code-output prediction, strict JSON
instructions; temperature 0) through the gateway's own
`provider/model` passthrough. Reference models with known ranks are
probed with the same questions, producing a (score, rank) calibration
curve; each probed model's ladder position is interpolated from its
score. Results are written with `evidence=probe`: window and site-seed
evidence always win, re-running the probe refreshes estimates, and
probe rows age out after 14 days (`--expire-age`) unless refreshed.
Never edit the question bank without re-probing every reference model —
scores are only comparable within one bank generation.

Ranked models additionally receive a quality-score bonus at selection
time: `max(0, cap - per_rank * (rank - 1))`, with `cap = 25.0` and
`per_rank = 1.0` by default (`TUSKER_LLM_STATS_RANK_BOOST_CAP`,
`TUSKER_LLM_STATS_RANK_BOOST_PER_RANK`; set per_rank to 0 to disable).
Under `TUSKER_LLM_STATS_ENFORCEMENT=prefer` an unset per_rank instead
defaults to `cap / (PREFER_LADDER_SPAN - 1)` (`PREFER_LADDER_SPAN=200`,
so ~0.126 with the default cap): the decay reaches zero only at rank
200, keeping the whole ranked range ordered so fall-through follows the
ranking. The drop-mode default (per_rank = 1.0, zero by rank ~26) is
unchanged.

Consequences of the bounded default:

- Among equally-scored (e.g. both primed) candidates the better rank wins
  deterministically instead of round-robin.
- The bonus can never lift a model above a far healthier one: a rank-1
  model with 0% learned success (`quality 2.0 + 25 = 27`) still loses to
  a healthy unranked model (`quality ~100`). Learned failure evidence
  always dominates.
- Auto-catalog candidates participate too: they share the same
  `llm_stats.db`, so discovered models with good ranks rise inside their
  pool without operator action.
- **Demoted entries never receive the bonus.** An auto-discovered
  heavyweight, router, or unpriced route carries a reduced weight (0.05)
  so it is only used after the weight-1.0 candidates are exhausted. The
  bonus is additive, so without this rule a rank-1 demoted entry could be
  lifted into the top tier and win outright, defeating the demotion
  (2026-11-20). Learned quality still orders demoted entries among
  themselves.

Set `TUSKER_LLM_STATS_RANK_BOOST_PER_RANK=0` to restore pure
quality-score ordering in either mode.

If a pool has `fallback_pools` configured, the same request requirements are
applied to each fallback pool after the current pool has no eligible
candidates. This is explicit in configuration so `hermes-code` can fall back
to paid or self-hosted capacity without changing the privacy pool's routing
policy. The gateway still returns a retryable 503 when every configured pool
is unavailable; no routing policy can bypass an upstream quota or outage.

When all candidates are temporarily excluded by individual model/provider
cooldowns, request fallback performs one bounded recovery probe. It keeps
provider registration, privacy policy, input modalities, known advertised tool
support, and shared/global capacity quarantines enforced, while allowing a
stale transient cooldown to be retried. Tool requests may also use a curated
model with a structured but non-strict qualification result during this probe;
the stream boundary still validates and sanitizes the complete tool response
before sending it to the client. If that probe still has no tool route, a second
bounded compatibility probe may try curated static models whose persisted
capability result is stale or says tools are unsupported; auto-discovered
models remain gated. This is a last-resort availability measure, not a
capability claim: the response validator remains the hard boundary and failed
calls are quarantined normally. `/status` exposes the active cooldown scopes
and pool state for diagnosing the remaining cases, including missing keys.

### Hindsight structured-output qualification

Hindsight is configured to call `hermes-privacy`, so its JSON retention and
consolidation requests stay inside the privacy policy. When a privacy-pool
request includes `response_format` of `json_object` or `json_schema`, the
gateway prefers candidates with a recent exact JSON-schema probe. A recent
explicit rejection is excluded; an unavailable or untested candidate remains
eligible so a provider can recover or be qualified on first use.

The background qualification task refreshes a small batch every six hours,
probing never-tested candidates first, then the oldest evidence. Each cycle
refreshes provider catalogs and uses the same expanded pool for probing and
coverage. Degradation means fewer than two currently selectable privacy routes
have fresh passing evidence; cooldowns, privacy policy, and heavyweight gates
still apply. Counting coverage does not advance traffic rotation.

Probe version `structured-output-v2` requires exactly `{"ok":true}` with an
actual JSON boolean: numeric `1` and extra properties fail. Earlier probe
versions are not reused as passing evidence. The standalone check is:

```bash
tusker-gateway-qualify-structured --pool privacy --limit 4
```

Only status, latency, HTTP status, failure class, probe version, and timestamp
are stored in the model-capability database; probe prompts and response bodies
are not retained.

## Dynamic catalog refresh

The gateway pulls live model catalogs from upstream providers at runtime to
surface eligible models without requiring a config edit:

| Provider | Endpoint | TTL |
|---|---|---|
| Codex | `https://chatgpt.com/backend-api/codex/models?client_version=0.0.0` | 60 min |
| GitHub Copilot | `https://api.githubcopilot.com/models` | 5 min |
| OpenRouter | `https://openrouter.ai/api/v1/models` | 60 min |
| OpenAI-compatible providers | Provider-configured `models_path` (for example `/v1/models`) | 60 min |
| models.dev | `https://models.dev/api.json` (pricing DB) | 60 min |
| Xiaomi MiMo | `https://token-plan-sgp.xiaomimimo.com/v1/models` | 60 min |
| OpenCode CLI | `opencode models` subprocess (pinned CLI; `opencode/` namespace is the free Zen set) | 60 min |

Static `TUSKER_POOL_*` entries remain operator-curated baselines. Pools with
`auto_catalog: true` also receive eligible catalog entries at startup and on each
refresh. Catalog-only entries are pruned when they disappear or become
ineligible; static entries are never pruned.

`TUSKER_AUTHORITATIVE_CATALOG_PROVIDERS` optionally lists providers whose
catalog is complete enough to exclude missing routes. It defaults to empty.
For opted-in providers, a successful, current, nonempty snapshot gates
selection (including sticky sessions), status, and readiness. Configured
`model_aliases` are resolved before lookup. Failed, stale, or empty snapshots
leave the configured baseline eligible; static configuration is not deleted.
Catalog presence does not prove account entitlement.

The first upstream 404/410 excludes that provider/model from pool rotation
indefinitely, for both streaming and non-streaming chat. Normal selection,
sticky sessions, recovery probes, status, and readiness respect the marker;
catalog refresh cannot re-add it. `TUSKER_RETRY_PERMANENT_COOLDOWN` no longer
sets an expiry for these markers. They remain process-local: restarting the
gateway clears them. Explicit `clear_permanently_failed(provider, model)` or
the existing successful explicit-request path can clear a marker; explicit
provider/model requests bypass pool selection and can still probe the route.
Google requests omit the unsupported OpenAI `store` field after request
fields are merged.

## Auto-free catalog merge

Pools can opt in to **automatic free-tier discovery** by setting
`auto_catalog: true` in their `TUSKER_POOL_<name>` JSON env var:

```json
TUSKER_POOL_CODE='{"models": [], "auto_catalog": true}'
```

Account-backed catalogs can be opted in explicitly with
`auto_catalog_providers`. This is intended for subscription or credited
providers whose catalog does not expose a meaningful zero-price signal:

```json
TUSKER_POOL_CODE='{"models": [], "auto_catalog": true, "auto_catalog_providers": ["openai-codex", "github-copilot", "github-copilot-enterprise", "opencode-go", "zai", "synthetic"]}'
```

These entries are still filtered by heavyweight and privacy policy. A
catalog entry is not eligible for a tool-bearing request until the bounded
qualification runner records a passing structured stream; an unqualified
entry may only be used by routes that do not request tools.

When enabled, every catalog refresh (initial + 5-minute background loop)
walks the registered catalogs and merges any model currently available for
free into the pool's allowlist. Discovery differs per upstream:

| Upstream | Free-tier signal |
|---|---|
| `openrouter` | `pricing.prompt == "0" AND pricing.completion == "0"` |
| `arcee` | Provider-native model catalog; static code route uses `trinity-mini` |
| `opencode-go` | All entries returned by `/inference/go/v1/models` (same key-filter) |
| `xiaomi` | Authenticated Token Plan catalog; proven chat models only, cheap non-ZDR pools only, heavyweight entries excluded |
| provider-native catalogs | Both catalog/model.dev prices must resolve to exactly zero; unpriced or paid models stay out of free pools |
| `opencode-cli` | Every model in the `opencode/` namespace of the pinned CLI's `opencode models` output — the CLI's own eligibility list. The key-filtered HTTP `/zen/v1/models` catalog omits CLI-exclusive free models, so it is not used as a filter |
| `meta` | Meta Model API catalog at `/v1/models`; no per-row pricing is published, so catalog discovery would exclude unpriced routes from cheap pools. `muse-ember-1.1` is carried as a static curated code-pool route with `input_modalities: ["text", "image"]` and a 1,048,576-token built-in window. `meta` is `zdr_ok=False` and is not in the privacy pool's `auto_catalog_providers` until ZDR is explicitly enabled. |

Meta accepts only `tool_choice: "auto"`; it rejects `none`, `required`, and named function choices. The gateway maps required/named choices to `auto` on direct Meta, Command Code Muse, Kilo Muse, and OpenCode Go Muse routes, then validates the client-requested constraint against the returned stream. For `none`, it removes the tool declarations so the upstream cannot call a tool.

Providers listed in `auto_catalog_providers` use their authenticated catalog
as the account's allowlist rather than the zero-price test. This is the
explicit path for Codex, Copilot, OpenCode Go, Z.AI, Synthetic, MiniMax,
Ollama Cloud, Groq, Google, Cerebras, or Meta when their credentials provide
model access.


**Bare-name price fallback.** A provider catalog that omits prices for a
route can still be classified: when neither price resolves from the provider
overlay or an exact models.dev `(provider, model)` match, the model is matched
by its **bare name** (the final path segment, lowercased) across every
models.dev provider and priced at the **median** of those listings. The
median is deliberate: a single reseller listing a model at 10x the going rate
must not classify a cheap model as heavyweight (the maximum over-classified
63 model names, including `gpt-5.6-luna` at $1/$6 against a $0.2/$1.2
median), while a model priced consistently at the top of the range still
resolves as heavyweight.

### Unpriced entries in cheap pools

An auto-discovered entry whose cost cannot be established is **excluded from
cheap-tier pools** (`code`, `privacy`). An unknown price is not proof of free:
Command Code publishes no price for `deepseek/deepseek-v4.1-flash-ultrafast`,
which bills $2.40/$9.60 per 1M upstream. A `0.05` weight is not a sufficient
guard — weights only break ties inside the top selection tier, so an
expensive-but-unpriced route could still win a request outright.

The gate applies when:

- the provider was opted in through `auto_catalog_providers` (an
  authenticated account catalog), **and**
- the pool is cheap-tier (premium/swarm keep heavyweight routes), **and**
- neither `cost_input` nor `cost_output` resolves, from the provider's own
  catalog, the provider pricing overlay, models.dev, or the bare-name
  models.dev median, **and**
- the model slug does not end in `:free` — an explicit free marker is a
  published price of zero, **and**
- the provider is not a local hardware route.

Local providers (`kind: "local"` — `mlx-mac`, `local-llm`) are exempt: their
cost is the operator's own hardware, not a per-token charge, so they have no
price by nature. Excluding them would delete the privacy pool's only
self-hosted candidates.

Curated static entries in `TUSKER_POOL_*` are unaffected — they are
operator-chosen and sit outside the discovery loop.

On 2026-11-20 the gate removed 26 entries from the `code` pool and 8 from
`privacy` against the live catalog, mostly retired OpenAI/Copilot preview
models and embedding-only rows that carried no price.

`opencode-cli` is registered only when `TUSKER_OPENCODE_CLI_ENABLED` is set;
the code pool opts in through `auto_catalog_providers`, so new free CLI
models enter rotation and get tool-qualified without a manifest change. The
static `opencode-cli` entries in `TUSKER_POOL_CODE` remain as the cold-start
floor (they survive a missing CLI binary; auto entries do not).

`TUSKER_AUTO_CATALOG_EXCLUDED_PROVIDERS` can block a provider from dynamic
catalog discovery while leaving explicitly configured models untouched. The
deployment sets it to `nvidia` while that provider's worker capacity is under
investigation; this prevents a direct NVIDIA `/models` refresh from adding new
routes automatically.

## Provider audit

Run the read-only audit on the cluster build host after a deployment:

```bash
# There is no bundled audit script. Use the bounded qualification runner
# (tusker_gateway/tool_qualification.py) against the gateway, then inspect
# catalog diagnostics from the authenticated /status endpoint:
kubectl -n hermes exec deploy/tusker-gateway -- \
  curl -s -H "Authorization: Bearer $TUSKER_API_KEY" http://localhost:8642/status \
  | jq '.catalog'
```
Qualification results land in the gateway's persistent tool-capability
database; response bodies and credentials are not retained.

### Media capability evidence and generation probes

Embedding and rerank qualification records only bounded route-level evidence. A
passing embedding result must contain non-empty finite vectors with consistent
dimensions; a passing rerank result must contain a non-empty result list with
finite numeric relevance scores. This proves the configured route's response
contract, not broad model quality or every supported input shape.

Image-input qualification similarly proves that one small decodable PNG is
accepted by the selected chat route. It does not prove OCR, multiple images,
large images, audio/video input, or generation behavior. Results are persisted
without response bodies or credentials and are versioned, so old evidence is
not treated as current proof.

The composite image-plus-tool probe is intentionally explicit and bounded:

```bash
tusker-gateway-qualify-image-tools --model PROVIDER/MODEL
```

It sends one tiny image and one harmless required tool call. The required tool
argument includes the observed middle-stripe color, and the gateway compares it
with the known probe image as well as validating the path, tool name, and stream
completion. This prevents a text-only route from passing merely because
`tool_choice=required` forced a syntactically valid call. It never changes pool
membership or enables a route automatically. Generation probes are likewise
opt-in: run them only for explicitly selected providers/models because

When `TUSKER_COMPOSITE_QUALIFICATION_ENABLED=true`, the background maintenance
loop refreshes a bounded batch of lightweight chat routes every
`TUSKER_COMPOSITE_QUALIFICATION_INTERVAL_SECS` (default 12 hours). It only
persists route-level evidence and never admits a route from image support or
ordinary tool support alone. The batch size, timeout, and evidence age are
controlled by `TUSKER_COMPOSITE_QUALIFICATION_LIMIT`,
`TUSKER_COMPOSITE_QUALIFICATION_TIMEOUT_SECS`, and
`TUSKER_COMPOSITE_QUALIFICATION_MAX_AGE_SECS`.


The privacy pool applies the provider policy before catalog pricing. The
default registry currently allows local `local-llm`, Ollama Cloud, OpenCode
Go, OpenAI Codex, GitHub Copilot Enterprise, Xiaomi MiMo, and the public
Copilot route (via the `TUSKER_COPILOT_BUSINESS` opt-in below). The strict
privacy pool discovers Ollama Cloud and OpenCode Go as ZDR-eligible providers;
their account-filtered catalogs are admitted only after the provider's
behavioral tool qualification passes. Models such as `glm-5.3-flash` still
require a passing behavioral qualification before use.
Deployment
overrides register the local hardware routes explicitly; runtime provider
configuration takes precedence over built-in endpoint defaults.
Public GitHub Copilot,
OpenRouter, NVIDIA trial endpoints, and other direct providers remain outside
the privacy pool unless an explicit deployment policy enables them.

### Local hardware routes

`k8s/deployment.yaml` sets these endpoints in `PROVIDER_REGISTRY_JSON`:

| Provider prefix | Backend | Catalog |
|---|---|---|
| `local-llm/` | Jetson Orin Nano Ollama, `http://10.0.0.39:11434` | `/api/tags` |
| `mlx-mac/` | Mac M4 Max (Ollama + MLX Metal backend), `http://10.0.0.141:11434` | `/api/tags` |

Both use `/v1/chat/completions` and never substitute a gateway pool. The MLX
host runs Ollama with Apple MLX (Metal GPU) as its inference backend; there
are no separate `mlx_lm`/`mlx_vlm` servers. Use these client-facing names:

```text
local-llm/qwopus-9b-coder-mtp:latest
mlx-mac/qwen3.8-27b
```

Both `local-llm` and `mlx-mac` advertise their catalog via the gateway's
`/v1/models`. Unmapped model IDs pass through unchanged. Jetson's chat models
are deliberately not in the normal chat pools; its role is local embeddings.
The MLX route remains governed by the configured chat pool and its quality
and rotation logic.

#### Jetson embedding service

`POST /v1/embeddings` tries `local-llm/nomic-embed-text` first (768 dimensions)
using Ollama's `/v1/embeddings` API. It is a small 137M-parameter model and
is kept separate from chat-pool routing. If the Jetson is unavailable, the
priority-ordered fallback is Synthetic, Voyage, Jina, then OpenRouter, subject
to each provider having an API key and being healthy. The fallback behavior
preserves availability but sends embedding input to the selected remote
provider; callers requiring local-only processing can pin
`model: "local-llm/nomic-embed-text"`, which does not fall through to remote
providers. `TUSKER_EMBED_STRATEGY=priority` makes configured order deterministic;
the default for other deployments remains round-robin.

#### Single-concurrency capacity gate

`local-llm` and `mlx-mac` are isolated into their own capacity groups and run
at `TUSKER_LOCAL_LLM_MAX_CONCURRENT=1` / `TUSKER_MLX_MAC_MAX_CONCURRENT=2`.
Both backends saturate RAM and CPU while loading or running a model, so
in-flight concurrency stays small; what happens to the *excess* load differs.

The Jetson keeps the original fail-fast behaviour: it is an 8 GiB device with
short requests, so a saturated `local-llm` route rejects immediately and the
gateway falls over to the next pool candidate (or returns `503
service_unavailable` with `Retry-After: 5` for explicit routes) instead of
holding the request open while the backend thrashes.

The MLX Mac queues. `TUSKER_MLX_MAC_QUEUE_DEPTH=3` holds up to three waiters
in arrival order, and each freed slot goes to the oldest one. The wait is
bounded by `TUSKER_MLX_MAC_QUEUE_WAIT_SECS` (120s); on expiry the request
rejects like any other capacity failure, so a wedged backend still yields to
the next candidate rather than pinning the caller's deadline.

Queueing is opt-in per group (`TUSKER_<GROUP>_QUEUE_DEPTH`, default `0` =
fail fast, and `TUSKER_<GROUP>_QUEUE_WAIT_SECS`). The rationale is measured:
on 2026-11-11 `mlx-mac/qwen3.8-27b` recorded 77 capacity rejections across 80
privacy-pool attempts while the model itself answered in 7.1s cold and 1.7s
warm. Those requests were discarded work the backend would have served
(`req_670cb08d95d0f14e` failed that way after 11 attempts). Fail-fast remains
the default because a *cold-loading* backend that queues every request does
stall all of them — the queue is sized for steady-state contention, not for
loads that cannot be served at all.

Per-attempt idle budget for these providers is `240s` for `local-llm` and
`420s` for `mlx-mac` (raised via
`TUSKER_PROVIDER_ATTEMPT_TIMEOUT_OVERRIDES_JSON`). The mlx-mac budget is
larger because a queued request spends its slot wait before the first upstream
byte, and the idle clock does not reset until then; the request deadline is
`TUSKER_REQUEST_TIMEOUT_MS=420000` so that budget is reachable. Alibaba
reasoning requests use a model-specific `120s` override for
`alibaba/qwen3.8-max`; the request deadline remains the hard cap. Cloud
candidates still return in well under the default deadline; the longer budget
only affects the explicitly slow routes. After a capacity failure the route is
in capacity cooldown (`TUSKER_PROVIDER_CAPACITY_COOLDOWN_SECS=300`) so a hot
backend can finish its current request and the gateway stops hammering it.

Queue state is visible in `/status` and `/admin/diagnostics` under
`provider_capacity.<group>`: `active`, `limit`, `rejections`, `queued`,
`queue_depth`, `queue_wait_timeouts`.

The attempt budget is not the only idle timer on a stream. An upstream read
has two more — aiohttp's `sock_read` and the SSE per-chunk budget — and a
shorter one pre-empts the attempt budget, so the operator-visible timeout
never applies. `passthrough._upstream_idle_secs()` derives both from
`TUSKER_UPSTREAM_SOCK_READ_SECS` (default `90`) raised to the route's attempt
override, then raised again by any
`TUSKER_PROVIDER_STREAM_TIMEOUT_OVERRIDES_JSON` entry. So `mlx-mac` reads at
`240s`, not `90s`, and the documented `xiaomi: 600` stream override is
actually reachable. Production evidence for the fix is
`req_e1d8a9fe5ade8736` (2026-10-21), where a cold 240K-token `mlx-mac` prompt
died at 90s under a 240s attempt budget.

Non-streaming requests wait for the whole completion, so they have no idle
timer to reset and aiohttp's `total` is the only upstream deadline. It must
derive from the same attempt budget: both non-stream call sites use
`passthrough._non_stream_total_secs()`, which returns
`TUSKER_UPSTREAM_SOCK_READ_SECS` raised to the route's attempt override.
A flat `120s` here is the same trap as a flat `sock_read` — before
2026-10-21 the non-stream path passed a literal `120`, so a configured-240s
`local-llm` request failed at 120.4s and again at 121.0s (reproducible)
while the identical request took ~1s warm and ~6s cold directly against
Ollama. Non-stream `local-llm`/`mlx-mac` now get the full `240s`.

#### Process-backed CLI capacity gate

`opencode-cli` and `claude-code-cli` each run a CLI child process inside the
gateway container for the whole request, so they share one `cli` capacity
group at `TUSKER_CLI_MAX_CONCURRENT=1`. An uncapped burst of concurrent
clients exhausted the 3 GiB pod limit and the kernel OOM-killed the gateway,
taking every other pool down with it — this happened 16 times on 2026-10-14.
The in-flight slot is held across the entire streamed response
(`_lease_released_stream`) and released on completion, failure, or consumer
close; when the group is saturated the gateway fails fast to another
candidate (or `503` for an explicit route) and quarantines the `cli` group
for `TUSKER_PROVIDER_CAPACITY_BUSY_COOLDOWN_SECS` (default 2s) instead of
spawning another child. One slot is intentional: an individual CLI child can
approach a GiB alongside the gateway process and its warm service.

Because these CLIs treat their working directory as the project and load its
file tree and instructions into the model context, every child process runs
in a request-scoped empty directory with project configuration disabled.
Inheriting the gateway's own source tree would leak it into third-party
prompts and make the model's file tools target gateway code, auto-reject, and
fail.


#### Declared context windows and max_tokens fitting

Ollama sizes `num_ctx` from host memory unless `OLLAMA_CONTEXT_LENGTH` or a
model's `PARAMETER num_ctx` says otherwise, and ignores `options.num_ctx` on
`/v1/chat/completions`. The pool-wide `context_window` (128k) is only a
guess, so `TUSKER_CONTEXT_WINDOW_OVERRIDES_JSON` declares real windows,
keyed by `provider` or `provider/model` (model keys win; `:latest` is
optional). Prefer model-specific values when only some models on a provider
have been verified.

The MLX Mac runs `OLLAMA_CONTEXT_LENGTH=262144` (set 2026-09-24 in
`/Library/LaunchDaemons/dev.tusker.ollama.plist`; its default was 32k).
The three configured MLX models report native 262144 context. At 128k,
ornith-1.5:35b used 22.2 GiB, qwen3.8-27b 20.6 GiB, and shirdel-coder-9b
9.5 GiB, all on the GPU; 256k is enabled on the 48-GiB M4 Max, but should be
watched for peak memory under concurrent load. Jetson Orin Nano has 8 GiB
total RAM, so the gateway deliberately makes no blanket 128k claim for it.
Only `qwopus-9b-coder-mtp` has a declared 8192 context, matching its
Modelfile; verify actual `ollama ps` allocation before raising other Jetson
models. The duplicate
`homebrew.mxcl.ollama` daemon is disabled; it was crash-looping on the
port held by `dev.tusker.ollama`.

For declared routes only:

- Selection skips the route when the prompt estimate plus
  `TUSKER_MIN_OUTPUT_TOKENS` (default 4096) plus a 256-token margin exceeds
  the window. `pool '<name>' context window filter ...` logs what was dropped.
- `max_tokens` / `max_completion_tokens` is clamped to
  `window - prompt_estimate - 256`. An unset value stays unset.

The prompt estimate (`context_limits.estimate_prompt_tokens`) counts message
text, tool-call arguments and tool schemas at 3.2 chars/token (measured on
the Qwen tokenizer: code ~3.3, schema JSON ~3.4, prose ~5.1), plus
`TUSKER_IMAGE_TOKEN_ESTIMATE` (default 1600) per image. Every attempt logs
`context budget rid=... window=... prompt_estimate=... requested_max_tokens=...
effective_max_tokens=... clamped=...`.

If every route that otherwise satisfies the request's pool, privacy,
capability, and availability requirements is filtered only because its
declared context window is too small, the gateway returns HTTP 400 with
`error.code=context_length_exceeded`. The message includes the gateway's
estimated required context (including its output reserve) and the largest
currently eligible route window. Agent clients can compact their durable
conversation and retry; ordinary provider outages and capability mismatches
continue to use their existing availability errors. The largest window is
request-specific and may change as provider health and route eligibility
change.


A tool turn whose provider output is unusable is rejected by stream validation. This
includes a complete turn with no answer and no tool call
(`reasoning_only_or_empty`), as well as other unusable tool responses. Such a
turn is eligible for failover in the pre-visible recovery gate: the gateway may
re-dispatch it to alternative candidates while only role/SSE metadata has
reached the client, bounded by `TUSKER_MAX_PREVISIBLE_FAILOVERS` (default 3).
Each retry also spends the shared per-request candidate budget
(`TUSKER_MAX_PROVIDER_ATTEMPTS`, default 12), so a pool full of unusable
routes cannot multiply its own retries. The default must exceed the number of
routes a single request shape can offer, otherwise a run of structurally dead
candidates (rate-limited free tiers, stale credentials) can exhaust the budget
while healthy candidates are still eligible: on 2026-11-01 the `code` pool had
19 eligible image-plus-tools routes but the cap was six, so
`req_661692d57974d957` failed after four exhausted `opencode-cli` free models
with ten untried routes remaining. Wall-clock cost stays bounded by the
request deadline and the optional
`TUSKER_PROVIDER_TOTAL_ATTEMPT_BUDGET_SECS`, not by this count. The gate
refuses to re-route once visible assistant output has reached the client. Each
failed route is quarantined for `TUSKER_TOOL_FAILURE_COOLDOWN_SECS`
(default 300s).

Only if every alternative also fails does the client receive the gateway error
message. Incident: `req_639b33b3904d2d0c` (2026-10-15) on
`alibaba/deepseek-v4.1-flash`; the same route served six requests with
190k-215k-token prompt estimates in the following five minutes, so the empty
turn was not a window or length effect. The rejection-to-failover regression is
covered by `tests/test_chat.py::test_chat_stream_empty_tool_response_falls_back_before_client_response`.

The single alternate this gate originally allowed was still too tight for a
pool served mostly by cheap routes. Incident: `req_15253924bceb5747`
(2026-10-15) on the same route, which streamed a truncated DSML opener
(`<tool`, `_c`, `alls`) as content and stopped with no structured call; the
stripper swallowed the markup, so the turn carried no client-visible bytes and
was rejected as `reasoning_only_or_empty`. Two such turns in a row exhausted the
budget and the client read "the route was temporarily quarantined" although
nothing had been streamed. Multi-candidate recovery is covered by
`tests/test_tool_stream_integrity.py::test_unusable_tool_turns_fail_over_before_client_output`,
which replays the captured upstream bytes for two unusable candidates before a
usable one.

A provider 429 raised mid-stream before any visible output takes the same gate.
`RateLimitError` is not a `ProviderError` (it subclasses `GatewayError` so the
pre-stream handlers can catch it ahead of the generic provider branch), which
meant it missed the committed-stream recovery clause entirely and
`rate_limit_exceeded` was absent from `_STREAM_RECOVERY_CODES`. Both omissions
are fixed: a throttled candidate now yields to the next one instead of handing
the client the terminal "Upstream provider rate limit exceeded; retry shortly."
frame while healthy candidates were still eligible. Covered by
`tests/test_fault_scenarios.py::test_midstream_rate_limit_fails_over_before_visible_output`.
The message still reaches the client when every eligible candidate is
throttled, and the visible-output guard still refuses to splice providers after
assistant bytes have been written.

Every client-visible terminal failure appends `Request ID: <rid>.` so a
truncated turn is traceable in the access log. Rate-limit and provider-capacity
failures were the last branches missing it: the 2026-10-31 privacy-pool report
was a bare "Upstream provider rate limit exceeded; retry shortly." with nothing
to quote. `_provider_rate_limit_response`, the capacity 503, the 502
`provider_error` branch, and the rate-limit SSE frame from
`_public_stream_error` now all carry the ID; the `provider_error` message told
callers to quote a request_id while omitting it. The capacity arm of
`_public_stream_error` had the same gap and was fixed with it: request
`req_ef7626de7c191781` (2026-10-31T22:59:12Z) reached the client as a bare
"Upstream provider capacity is unavailable; retry shortly." on a committed
HTTP 200 stream. Covered by
`tests/test_chat.py::test_chat_rate_limit_429_includes_request_id` (the envelope
carries exactly the rid the failure was logged under),
`tests/test_chat.py::test_public_provider_non_capacity_failure_does_not_leak_upstream_body`,
and `tests/test_chat.py::test_public_stream_error_correlates_capacity_failure`.

The backoff a client is told now matches the window the gateway enforces. A
provider 429 that carried no `Retry-After` header used to fall back to a fixed
5s (`TUSKER_PROVIDER_RETRY_AFTER_SECS`) while the cooldown tracker quarantined
the route for the body-derived window — 60s for a per-minute token limit, 3600s
for quota exhaustion. Retries therefore walked straight back into the same 429
for the whole quarantine, which read as "the privacy pool is timing out again".
On 2026-11-01 the upstream said "Try again in 23 seconds." and the client was
told 5. Both 429 surfaces — the JSON envelope from `_provider_rate_limit_response`
and the in-band SSE frame from `_public_stream_error` — now derive their value
from `_retry_after_seconds_for_exc`, which prefers a provider header and
otherwise calls the same `_cooldown_seconds_for_429` parser the cooldown uses,
so the two cannot drift. Covered by
`tests/test_chat.py::test_client_retry_after_matches_gateway_cooldown` (asserts
equality with the parser rather than a literal),
`tests/test_chat.py::test_client_retry_after_prefers_provider_header`, and
`tests/test_chat.py::test_stream_rate_limit_frame_names_the_real_backoff`.


Codex quota cooldowns are scoped to the individual pool entry, not the model
or provider. A 429 from one team seat skips only that seat; other seats can
serve the same model immediately. The cooldown is keyed by the stable seat
identity as well as the current access-token fingerprint, so an OAuth refresh
does not make the exhausted seat eligible early. The route is not written to
the shared cooldown store for this case. Covered by
`tests/test_passthrough_providers.py::test_chat_codex_uses_next_account_after_quota_rate_limit`
and
`tests/test_passthrough_providers.py::test_codex_cooldown_follows_account_identity_after_token_rotation`.
### Codex seat identity

A ChatGPT *team* workspace gives every member the same `account_id`; only
`account_user_id` (or `user_id`, `email`, `label`) identifies the individual
seat. Two credential-pool paths keyed on `account_id` and so treated the whole
team as one login:

- `_maybe_adopt_from_store` adopted the first *matching* stored credential into
  every in-memory seat. Because seat 1 held the only unexpired token, seats 2
  and 3 were overwritten with seat 1's rotated tokens and the pool held three
  copies of one access token. One quota 429 then cooled all three by token
  fingerprint and the pool reported `pool_empty_or_all_cooling`
  (2026-10-31, `openai-codex/gpt-5.6-luna`).
- `_credential_identity` recorded a per-seat model entitlement failure against
  the team, excluding the model for every member instead of the seat that
  failed.

Both paths now compare the most specific seat-level field both records carry
and fall back to `account_id` only when no seat-level field is comparable on
both sides - the shape of a pool enrolled before seat claims were recorded.
Covered by `tests/test_codex_oauth.py::test_rotator_keeps_team_seats_distinct_during_store_adoption`
and `tests/test_codex_oauth.py::test_rotator_model_exclusion_is_scoped_to_one_team_seat`.

Per-seat exclusions are persisted in `credential_model_exclusions`, keyed by
the hashed seat identity. The hash changed with the identity rule, so rows
written under the old team-wide key never match again. The table has no
pruning, so those rows stay: one inert row per (provider, model) previously
excluded, which no lookup reads.

### Copilot capability shape

GitHub Copilot and GHE publish input modalities and tool support as booleans
under `capabilities.supports` (`vision`, `tool_calls`) rather than the
`architecture.input_modalities` list the other catalogs use. Both
`_advertised_modalities` and `advertised_tool_support` stopped one level short
of that shape, so every GHE row parsed as image-unknown. Because `privacy`
lists `github-copilot-enterprise` in `auto_catalog_providers`, the input-modality
filter dropped all of its routes on image requests and the pool fell back to
`apim/gpt-5.6-luna` alone. Verified against the live
`copilot-api.sita.ghe.com/models` payload: 21 of 31 models resolve image+tool
support where none did before, and the privacy request that had been failing
served a real vision answer.

### Ollama capability shape

Ollama publishes a flat capability vocabulary instead of modality arrays:
`capabilities: ["completion", "thinking", "tools", "vision"]`. Neither
`_advertised_modalities` nor `advertised_tool_support` read that list, so
every Ollama row parsed as image-unknown and the privacy pool dropped all of
its routes on image requests. The visible symptom was the same as the
Copilot case above — the pool fell back to a single candidate, and a 429 on
that candidate emptied the pool and surfaced "Upstream provider rate limit
exceeded; retry shortly.".

Two payload shapes carry the list, and both are now read:

- `mlx-mac` and `local-llm` publish it in `/api/tags`.
- Ollama Cloud's `/v1/models` returns two model lists for the same slugs: a
  sparse OpenAI-style `data` list (`{"id": ...}` only) and a richer `models`
  list carrying `input_modalities`, `visibility` and `supported_in_api`. The
  catalog took the first key present, so the sparse list won and every
  capability claim was discarded. `ProviderModelsCatalog` now picks the first
  collection that actually advertises capabilities; a payload with no such
  collection still falls back to the first one.

Three rules follow from the shape:

- `vision` is the only non-text input modality Ollama publishes, so a chat
  row resolves to `text` or `text+image`. The output direction stays
  unknown rather than becoming an explicit text-only claim.
- A capability list outside the chat vocabulary (`["embedding"]`,
  `["decision"]`) says nothing about input acceptance, so it stays unknown
  instead of being read as text-only.
- An absent `tools` entry is not a denial. The local Ollama runtime omits
  `tools` for `mlx-mac/qwen3.8-27b`, which nevertheless returns a real
  function call, so the tool claim is positive-only: `tools` present means
  supported, absent means unknown.

Rows the provider itself marks unreachable (`visibility: "hide"`,
`supported_in_api: false`) are skipped — they are discovery metadata, not
routes. Verified against the live Ollama Cloud payload: 14 of the 24 served
models resolve image input where none did before, and the hidden
`clef:27b` row is excluded.

Covered by `tests/test_catalog.py::test_catalog_capability_helpers_read_ollama_capability_list`,
`tests/test_catalog.py::test_provider_models_catalog_prefers_collection_carrying_capabilities`
and `tests/test_pools.py::test_ollama_capability_shape_admits_image_tool_privacy_candidates`
(which fails without the parser change).

### Nested MIME modality shape (OpenCode Go)

OpenCode Go publishes modalities under a nested key with MIME types instead
of names:

```json
{"modalities": {"input": ["text", "image/jpeg", "image/png", "application/pdf"],
                "output": ["text"]}}
```

`_advertised_modalities` read only flat `input_modalities` /
`inputModalities` keys (and OpenRouter's `architecture` block), so this row
parsed as modality-unknown and every OpenCode Go route was held out of image
requests. `_modality_values` now collapses a MIME entry to its major type
(`image/jpeg` → `image`, `video/mp4` → `video`) and keeps named modalities
verbatim; non-media types such as `application/pdf` describe a document, not
an input modality this gateway requires, so they are dropped.

A second defect compounded it. `_model_capabilities` merged every
`input_*` capability record into the modality set, including the composite
`input_image_tools` contract, which produced a bogus `image_tools` modality.
That set is then treated as the provider's explicit claim, so the
`modality not in advertised_modalities` hard negative rejected a route whose
composite probe had just passed. The merge now keeps only
`INPUT_MODALITY_CAPABILITIES` (text/image/audio/video) and leaves the
composite contract to `_image_tools_evidence_allows`.

Covered by
`tests/test_catalog.py::test_catalog_capability_helpers_read_nested_mime_modalities`
and `tests/test_pools.py::test_composite_evidence_does_not_become_input_modality`;
both fail against the pre-fix source. Against the live catalog snapshot, the
image+tools privacy walk gained four OpenCode Go candidates
(`glm-5.3-flash`, `deepseek-v4.1-flash`, `gpt-5.6-luna`, `gpt-6-luna`).


### Composite probe scheduling and batch composition

Image-plus-tool evidence is refreshed by its own bounded cycle. Two defects
kept the privacy pool from ever growing past its curated routes:

1. **The first run was scheduled one full interval out.** `composite_next_due_at`
   was set to `interval_secs` (12h) instead of an initial delay, so a pod that
   lived less than 12 hours produced no composite evidence at all. Every
   image-plus-tools request was therefore filtered down to the two curated
   routes the static pool listed. The cycle now honours
   `TUSKER_COMPOSITE_QUALIFICATION_INITIAL_DELAY_SECS` (default 600s), the same
   shape the modality probe already used.
2. **A bounded batch spent all its slots on one blocked provider.** The batch
   was `sorted(pairs)[:limit]`, so the eight `github-copilot-enterprise`
   privacy routes — all carrying `unavailable` evidence from a 3600s account
   quota cooldown — took every slot on every cycle. Because `unavailable` is
   always retried, that set never drained, and the twelve `ollama-cloud`
   privacy routes (no composite evidence at all) were never probed. Routes
   with no evidence now sort first and the rest are interleaved provider by
   provider, so a bounded batch still spans the pool.

Verified against the live 2026-11-01 privacy pool (31 routes, 29 due): the old
ordering selected 8 `github-copilot-enterprise` routes and no `ollama-cloud`
route; the new ordering selects 4 providers including 3 `ollama-cloud` routes.

The deployed privacy seed explicitly qualifies every currently advertised
route. The scheduled batch is now `16` routes every `12h`: two cycles cover
the 31-route privacy pool within the 24-hour evidence window, while the
provider-interleaved ordering prevents a quota-cooled provider from consuming
the entire batch. A route can still remain `unavailable` or `unsupported`; the
record is current in those cases and selection continues to enforce the
capability verdict.

Covered by
`tests/test_maintenance.py::test_composite_probe_runs_on_initial_delay_not_full_interval`,
`tests/test_tool_capability.py::test_composite_probe_batch_does_not_starve_a_provider`
and
`tests/test_tool_capability.py::test_composite_probe_batch_spans_providers_when_all_are_unproven`.



A tool turn that ends `finish_reason=length` with no answer or tool call is
classified as `output_budget_exhausted`. That depends on the request, not the
model, so the route is never quarantined for this verdict. The client is told
the prompt nearly filled the window. Incident: `req_7b0d460047e30296`
(2026-09-23) sent a 32,669-token prompt to ornith's 32,768-token slot.

Because the output budget is the only request-dependent cause of an empty tool
turn, `output_budget_exhausted` leaves the route alone; other unusable tool
turns are treated as route failures and quarantined.

Operators should expect:

- First request after a cold start of a large model may take ~25s on
  `local-llm` and ~6s on `mlx-mac` once the model is warm.
- Concurrent requests on the same provider receive `503 service_unavailable`
  immediately with `Retry-After: 5`. Clients that ignore `Retry-After` will
  see hard failures where they previously saw slow responses.
- After a capacity failure the route is suppressed for ~5 minutes even
  through explicit `local-llm/...` requests; this is intentional to let
  the upstream worker drain.
- Privacy-pool callers fall back to the next ZDR-eligible provider in the
  privacy pool, never to a non-privacy candidate, so a saturated local
  route degrades to cloud privacy (synthetic, github-copilot-enterprise)
  rather than to a non-privacy provider.

On 2026-09-08, x20-gateway (`10.0.0.1`) received a persistent DHCP reservation
for `10.0.0.141`, name `mac-10-0-0-141`, en0 MAC `be:cf:90:06:f5:f6`.
The Mac retained it across a reboot. Keep this network's private MAC stable;
changing that identity requires updating the reservation. Router procedures
live in the adjacent `openwrt` repository; no static address was set on macOS.


The deployment sets `TUSKER_COPILOT_BUSINESS=true` because its public Copilot
credentials belong to a Copilot Business account. That opt-in marks the public
Copilot route privacy-eligible as well; individual-account deployments should
leave it unset. GitHub documents that Copilot Business and Enterprise customer
data is not used to train AI models, but this gateway policy does not remove
GitHub's service-side processing or content-filtering behavior.

GitHub Copilot Enterprise entries added from the live catalog are marked
`auto_discovered`; they must pass behavioral tool qualification before a
tool-bearing request can use them. A pass requires exactly one matching
function call, valid JSON arguments, and a `tool_calls` finish reason. Normal
assistant text alongside that structured call is permitted; it is recorded as
`structured_stream` rather than the stricter no-prose level. This keeps catalog
metadata from reintroducing malformed or empty tool calls without rejecting
otherwise valid models for harmless preambles.

Xiaomi's catalog does not publish modality metadata. The gateway enriches the
verified current models: `mimo-v2.5` accepts text and image input;
`mimo-v2.5-pro` is text-only. ASR and TTS product slugs are excluded from chat
pools. This metadata is enforced on every pool selection and fallback retry,
including Anthropic-format image requests after conversion.

**Idempotence across refreshes**: entries we auto-added are tracked
separately in `PoolManager.auto_added`. When an entry stops being free on
a subsequent refresh (e.g. `stealth/ox-alpha` flips from pricing 0/0 to
3e-6/1.5e-5) it's pruned without disturbing operator-curated entries.

**Pruning proof** (`tests/test_catalog.py::test_poolmanager_auto_catalog_drops_models_that_stop_being_free`):

```text
pass 1: stealth/ox-alpha is free
        pool.models = [{openrouter, stealth/ox-alpha}]
        auto_added[code] = {(openrouter, stealth/ox-alpha)}
pass 2: stealth/ox-alpha is now paid
        pool.models = []
        auto_added[code] = set()  # pruned
```

The original static config (from the operator's `TUSKER_POOL_*` JSON) is
frozen at `PoolManager.__post_init__` time so this pruning can never touch
operator-curated entries.

The deployment's static `hermes-code` baseline includes MiniMax M-series
aliases plus Synthetic `syn:large:text`, `syn:small:text`,
`syn:large:vision`, and the pinned full ID
`hf:thinkingmachines/Inkling-2-Mini` (formerly the `syn:small:vision` alias —
pinned because the provider can re-point an alias without a config change),
plus Groq's current GPT-OSS 20B,
GPT-OSS 120B, and Qwen 3.6 27B routes, plus Arcee `trinity-mini`.
MiniMax M2.x models are text-only;
the current MiniMax M3 API supports image input and tool use. The Synthetic
vision aliases, Xiaomi `mimo-v2.5`, and MiniMax M3 provide multimodal capacity.

## Modality evidence

Tool-call qualification and modality qualification are separate. The gateway
stores modality evidence in the persistent SQLite database configured by
`TUSKER_MODEL_CAPABILITY_DB_PATH` (default:
`model_capability.db` beside `model_quality.db`). Records are keyed by
`provider/model/capability`, for example `input_image`, `output_image`, and
`image_generations`, and contain only status, evidence source, HTTP status,
latency, failure class, probe version, and timestamp. Response bodies and
credentials are never stored.

Catalog metadata is recorded as `advertised`; the existing media capability
registry is recorded as `discovered`; an explicit live test is recorded as
`passed`, `unsupported`, or `unavailable`. A live `unsupported` result can
exclude that modality from pool selection, while `unavailable` remains
retryable and does not permanently remove a model after a quota, auth, or
transport incident.

For non-text requests, missing evidence is treated as ineligible rather than
silently sending an image/audio/video payload to an unknown model. A catalog
claim or a successful modality probe is required; text-only requests retain
the legacy metadata-free behavior. This keeps image recognition fail-closed
while providers refresh incomplete catalogs.

Run bounded input tests from the gateway build host or pod:

```bash
tusker-gateway-qualify-modalities --all-pools --input-modality image
tusker-gateway-qualify-modalities --provider synthetic --include-unadvertised
```

Image, audio, and video generation are not probed automatically by the
modality runner. Their endpoints may be billable or create asynchronous jobs,
so those tests require a provider-specific, explicitly approved probe before
they should be added. The pre-existing Z.AI media discovery is also disabled
unless `TUSKER_CAPABILITY_PROBE_GENERATION=true` is explicitly set. Use
`/status` to inspect the aggregate `model_capabilities` counts and each pool
candidate's stored records.


## Migration history

- **2026-08-21**: Codex OAuth credentials migrated from `hermes.tusker.net.au`
  to `ai.tusker.net.au`. See `docs/migrations/2026-08-21-codex-migration/`.
- **2026-08-21**: Codex request body shape fixed (assistant role format,
  reasoning parameter, codex 400 body logging).
- **2026-08-21**: Heavyweight slug override + per-pool tier gate added
  (`tusker_gateway/heavyweight.py`, mirror of hermes-agent's
  `_HERMES_HEAVY_MODEL_OVERRIDES`).
- **2026-09-10**: Ollama Cloud pricing overlay (`OLLAMA_CLOUD_PRICING`)
  added — models.dev has no ollama-cloud costs, so `glm-5.1`/`glm-5.2`/
  `glm-5.3`/`kimi-k3` previously passed the cheap-pool heavyweight gate
  and burned session quota (`kimi-k3` also added to
  `HEAVYWEIGHT_SLUG_OVERRIDES` for static pool lists).

- **2026-09-19**: Global pricing threshold lowered from `$8/M` to `$3/M`
  output (input remains `$1/M`). Added static slug overrides for
  `kimi-k2.6` and `kimi-k2.7-code`; code/privacy pools now classify all
  catalog models at or above either boundary as heavyweight.

- **2026-11-20**: Cheap-tier pools exclude auto-discovered entries whose
  cost cannot be established (see *Unpriced entries in cheap pools*).
  Local hardware providers are exempt. Added the Qwen Max tier
  (`Qwen/Qwen4-Max`, `Qwen/Qwen3.8-Max*`, `Qwen/Qwen3.7-Max`) to
  `HEAVYWEIGHT_SLUG_OVERRIDES` — Command Code publishes no price for those
  routes, so the slug set was the only gate keeping them out of the cheap
  rotation. Added the bare-name models.dev median price fallback so an
  unpriced catalog row can still be classified. The LLM Stats rank bonus
  is now skipped for entries carrying a reduced pool weight so the bonus
  cannot lift a demoted route into the top selection tier.
