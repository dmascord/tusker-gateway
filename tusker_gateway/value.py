"""Value-weighted route scoring: model capability per published token cost.

The quality score answers "how reliably does this route serve requests"; the
LLM-Stats rank boost answers "how strong is the model". Neither asks the
operator's real question: is the model strength worth what the route costs
under the subscription it bills against? This module adds that dimension as a
third score term, plus hard eligibility masks that must never be softened by
any score.

Formula (per candidate, computed at selection time):

    blended_cost = in_rate * in_frac + out_rate * out_frac
    value        = intel_prior / blended_cost            (intel per USD)
    value_norm   = 0-100 within the candidate set (log-scaled)
    final        = q_weight * quality
                 + v_weight * value_norm
                 + s_weight * speed_norm

* ``intel_prior`` comes from the LLM Stats rank snapshot inverted into a
  0-100 band: rank 1 → 100, rank ``max`` → 0, unranked → the pool default
  (50). Ranks move within a day and coverage is partial, so the prior is
  deliberately soft: a stronger prior cannot rescue a route with bad live
  quality because quality keeps the largest weight by default.
* ``in_frac`` / ``out_frac`` are the observed prompt/completion token mix
  from the provider usage DB for the pool; absent usage data falls back to
  the cost-estimate default (3:1 input:output), and unknown rates fall back
  to blended-cost 1.0 so an unpriced route scores value 0 rather than
  winning by accident (mirrors the unpriced-entry demotion rule).
* Quota windows and subscription discounts do not alter prices. Providers
  report exhausted quota through 429 responses, which are handled by the
  cooldown system.

Modes (``TUSKER_VALUE_ROUTING``, per-request env read like the
normalization shadow flag):

* ``shadow`` (default): compute and log/aggregate the score for every
  candidate but selection behaves exactly as before. The comparison
  counters record what *would* have won.
* ``actual``: the value-adjusted score replaces the plain quality ranking
  in ``PoolManager.select``.
* ``off``: skip the scorer entirely (no logging, no cost).

Privacy is never a score term. ``trains_on_data`` routes are masked from
ZDR pools at candidate-filter time (selection.eligibility), the same way
``zdr_ok`` gates the privacy pool; non-private pools keep them eligible so
the cheap tier can still use a Contributor-class route for non-sensitive
work.
"""
from __future__ import annotations

import logging

import math
import os
import threading
import time
from dataclasses import dataclass
from typing import Any

from tusker_gateway.model_rankings import normalize_slug

logger = logging.getLogger(__name__)

# Default token mix when the usage DB has no observations for a pool yet.
# 3:1 input:output mirrors the payload shape of agentic coding traffic.
DEFAULT_INPUT_FRACTION = 0.75

# Synthetic intel for an unraked slug: dead center. The prior must not make
# an unknown model look either excellent or worthless.
UNRANKED_INTEL = 50.0

# LLM Stats category rank mapped onto this band: rank 1 → 100, rank
# ``INTEL_RANK_SPAN`` and beyond → 0.
INTEL_RANK_SPAN = 40.0

# Fallback blended cost (USD per 1M tokens, blended at the default mix)
# for routes whose pricing is unknown. Value = intel / cost with this
# fallback yields a low-but-nonzero score so unpriced routes rank below
# every priced route instead of dividing by zero.
UNKNOWN_COST_FALLBACK = 1.0

# --- Configuration -------------------------------------------------------

VALUE_ROUTING_MODES = ("shadow", "actual", "off")
DEFAULT_VALUE_ROUTING_MODE = "shadow"

# Value is the main ranking signal: capability per published token cost.
# Reliability and measured latency remain meaningful secondary terms.
DEFAULT_QUALITY_WEIGHT = 0.25
DEFAULT_VALUE_WEIGHT = 0.65
DEFAULT_SPEED_WEIGHT = 0.1


def value_routing_mode() -> str:
    """Resolve the per-request value-routing mode.

    Read per call (no startup caching) so an operator can flip the mode in
    the deployment manifest without a restart, mirroring
    ``normalization.shadow_mode_enabled``. Unknown values fall back to
    ``shadow``: the scorer stays observable but never changes behavior.
    """
    raw = os.environ.get("TUSKER_VALUE_ROUTING", DEFAULT_VALUE_ROUTING_MODE)
    mode = str(raw).strip().lower()
    return mode if mode in VALUE_ROUTING_MODES else DEFAULT_VALUE_ROUTING_MODE


def load_provider_policies(config: dict[str, Any]) -> dict[str, "ProviderPolicy"]:
    """Parse provider privacy policies, independent of routing cost."""
    raw = config.get("provider_policies") or {}
    policies: dict[str, ProviderPolicy] = {}
    if not isinstance(raw, dict):
        logger.warning("provider_policies config must be an object; ignoring")
        return policies
    for provider, entry in raw.items():
        if not isinstance(entry, dict):
            logger.warning("provider_policies['%s'] must be an object; ignoring", provider)
            continue
        try:
            policies[str(provider).strip().lower().replace("_", "-")] = (
                ProviderPolicy.from_dict(provider, entry)
            )
        except (TypeError, ValueError) as exc:
            logger.warning("provider_policies['%s'] invalid (%s); ignoring", provider, exc)
    return policies


@dataclass(frozen=True)
class ProviderPolicy:
    """Provider data-retention policy used by privacy eligibility."""

    provider: str
    trains_on_data: bool = False
    retention_days: int | None = None

    @classmethod
    def from_dict(cls, provider: str, entry: dict[str, Any]) -> "ProviderPolicy":
        retention = entry.get("retention_days")
        if retention is not None and int(retention) < 0:
            raise ValueError("retention_days must be >= 0")
        return cls(
            provider=str(provider).strip().lower().replace("_", "-"),
            trains_on_data=bool(entry.get("trains_on_data", False)),
            retention_days=int(retention) if retention is not None else None,
        )


# --- Intel prior ---------------------------------------------------------

_RANK_CACHE_TTL_SECS = 5.0


class IntelPrior:
    """LLM-Stats category rank inverted into a soft 0-100 strength prior."""

    def __init__(self, span: float = INTEL_RANK_SPAN):
        self._span = span
        self._cache: dict[str, tuple[float, float]] = {}
        self._cached_at = 0.0
        self._lock = threading.Lock()

    def prior(self, rank: int | None) -> float:
        """Map one category rank onto the 0-100 intel band."""
        if rank is None or rank <= 0:
            return UNRANKED_INTEL
        return max(0.0, 100.0 - (rank - 1) * (100.0 / self._span))

    def prior_by_slug(self, slug: str, ranks: dict[str, int | None]) -> float:
        """Cached prior lookup for one normalized slug."""
        now = time.monotonic()
        with self._lock:
            cached = self._cache.get(slug)
            if cached is not None and now - cached[1] < _RANK_CACHE_TTL_SECS:
                return cached[0]
            prior = self.prior(ranks.get(slug))
            self._cache[slug] = (prior, now)
            return prior


# --- Cost model ----------------------------------------------------------

_COST_CACHE_TTL_SECS = 60.0


class RouteCostModel:
    """Blend list-price rates into one USD-per-1M cost per route.

    Rates come from the catalog registry (which merges models.dev and the
    provider-specific overrides). Unknown pricing yields the fallback cost,
    so an unpriced route can never win on value it cannot substantiate.
    """

    def __init__(self, catalog_registry: Any | None = None):
        self._registry = catalog_registry
        self._rates: dict[tuple[str, str], tuple[float | None, float | None]] = {}
        # None means "never built": an empty snapshot is a valid cache
        # entry and must also live for the TTL (the previous
        # `if self._rates` guard re-ran the refresh on every rates()
        # call whenever pricing was empty).
        self._cached_at: float | None = None
        self._lock = threading.Lock()

    def bind_registry(self, catalog_registry: Any | None) -> None:
        """Attach the catalog registry after construction.

        PoolManager is constructed before the app assigns its catalog
        registry, so the cost model built in __post_init__ starts with
        no registry; binding here (and invalidating the snapshot) makes
        list pricing reachable for value scoring.
        """
        with self._lock:
            self._registry = catalog_registry
            self._rates = {}
            self._cached_at = None

    def _fresh_locked(self) -> bool:
        return (
            self._cached_at is not None
            and time.monotonic() - self._cached_at < _COST_CACHE_TTL_SECS
        )

    def _refresh(self) -> None:
        if self._fresh_locked():
            return
        # Single-flight: selection threads all miss together on TTL
        # expiry; holding the lock across the build (with a recheck)
        # makes exactly one thread rebuild while the rest wait and
        # then reuse the fresh snapshot.
        with self._lock:
            if self._fresh_locked():
                return
            rates: dict[tuple[str, str], tuple[float | None, float | None]] = {}
            entries_for = getattr(self._registry, "entries_for", None) if self._registry else None
            if callable(entries_for):
                providers_attr = getattr(self._registry, "providers", None)
                if callable(providers_attr):
                    provider_names = list(providers_attr())
                elif isinstance(providers_attr, dict):
                    provider_names = list(providers_attr)
                elif isinstance(providers_attr, (list, tuple, set)):
                    provider_names = list(providers_attr)
                else:
                    # No usable provider enumeration (e.g. a minimal
                    # entries_for-only registry): fall back to the
                    # client's registry keys when present, else no
                    # pricing snapshot rather than raising.
                    provider_names = list(
                        getattr(self._registry, "_clients", {}) or []
                    )
                for provider in provider_names:
                    try:
                        entries = entries_for(provider) or []
                    except Exception:
                        continue
                    for entry in entries:
                        rates[(provider, entry.model)] = (
                            entry.cost_input,
                            entry.cost_output,
                        )
            self._rates = rates
            self._cached_at = time.monotonic()

    def rates(self, provider: str, model: str) -> tuple[float | None, float | None]:
        """Return (cost_input, cost_output) per 1M tokens, or (None, None)."""
        self._refresh()
        with self._lock:
            return self._rates.get((provider, model), (None, None))
    def has_pricing(self, provider: str, model: str) -> bool:
        """Whether the catalog publishes both rates for this route."""
        cost_in, cost_out = self.rates(provider, model)
        return cost_in is not None and cost_out is not None

    def blended_cost(
        self,
        provider: str,
        model: str,
        *,
        input_fraction: float,
    ) -> float:
        """Return blended published USD cost per 1M tokens."""
        cost_in, cost_out = self.rates(provider, model)
        if cost_in is None or cost_out is None:
            # Unknown pricing: the demotion default. Value computed against
            # this is worse than any fully-priced route.
            return UNKNOWN_COST_FALLBACK
        return cost_in * input_fraction + cost_out * (1.0 - input_fraction)


# --- Usage mix -----------------------------------------------------------

_MIX_CACHE_TTL_SECS = 60.0


class UsageMix:
    """Observed prompt/completion token split per pool, short-cached."""

    def __init__(self, usage_db: Any | None):
        self._db = usage_db
        self._cached: tuple[float, float] | None = None
        self._cached_at = 0.0
        self._lock = threading.Lock()

    def input_fraction(self, pool_name: str) -> float:
        """Return the pool's observed input-token fraction (0..1)."""
        if self._db is None:
            return DEFAULT_INPUT_FRACTION
        now = time.monotonic()
        # Single-flight under the lock, like other cached snapshots:
        # concurrent selection threads share one status query per TTL.
        with self._lock:
            if self._cached is not None and now - self._cached_at < _MIX_CACHE_TTL_SECS:
                if self._cached[1] > 0:
                    return self._cached[0] / self._cached[1]
                return DEFAULT_INPUT_FRACTION
            try:
                status = self._db.status()
            except Exception:
                return DEFAULT_INPUT_FRACTION
            prompt = 0
            completion = 0
            for group in (status or {}).get("groups", {}).values():
                prompt += int(group.get("prompt_tokens", 0))
                completion += int(group.get("completion_tokens", 0))
            self._cached = (float(prompt), float(completion))
            self._cached_at = time.monotonic()
        if completion + prompt == 0:
            return DEFAULT_INPUT_FRACTION
        return prompt / (prompt + completion)


class Counter:
    """Tiny multiset for shadow comparison counters (no collections dep)."""

    def __init__(self) -> None:
        self._counts: dict[tuple[str, str], int] = {}

    def __getitem__(self, key: tuple[str, str]) -> int:
        return self._counts.get(key, 0)

    def add(self, key: tuple[str, str], amount: int = 1) -> None:
        self._counts[key] = self._counts.get(key, 0) + amount

    def items(self) -> list[tuple[tuple[str, str], int]]:
        return sorted(self._counts.items())

_SHADOW_LOCK = threading.Lock()
_SHADOW = Counter()


def record_shadow_comparison(
    pool_name: str,
    actual: tuple[str, str],
    value_pick: tuple[str, str],
) -> None:
    """Aggregate shadow-mode agreement between the two rankings."""
    key = (
        f"{actual[0]}/{actual[1]}",
        f"{value_pick[0]}/{value_pick[1]}",
    )
    _SHADOW.add((pool_name, f"{key[0]}->{key[1]}"))


def shadow_comparison_snapshot() -> dict[str, list[tuple[str, int]]]:
    """Per-pool actual→value-pick transition counts for /status."""
    grouped: dict[str, list[tuple[str, int]]] = {}
    for (pool, pair), count in _SHADOW.items():
        grouped.setdefault(pool, []).append((pair, count))
    return grouped


def reset_shadow_state_for_tests() -> None:
    with _SHADOW_LOCK:
        _SHADOW._counts.clear()


# --- Scoring -------------------------------------------------------------

@dataclass(frozen=True)
class RouteScore:
    """The computed value-routing terms for one candidate."""

    provider: str
    model: str
    quality: float
    intel: float
    blended_cost: float
    value: float
    value_norm: float
    speed_norm: float
    final: float


def score_candidates(
    *,
    pool_name: str,
    candidates: list[tuple[str, str]],
    quality_scores: dict[tuple[str, str], float],
    latency_ms: dict[tuple[str, str], float | None],
    intel: IntelPrior,
    ranks_by_slug: dict[str, int | None],
    cost_model: RouteCostModel,
    input_fraction: float,
    quality_weight: float = DEFAULT_QUALITY_WEIGHT,
    value_weight: float = DEFAULT_VALUE_WEIGHT,
    speed_weight: float = DEFAULT_SPEED_WEIGHT,
) -> list[RouteScore]:
    """Score every candidate; order-independent, returns unsorted scores."""
    scores: list[RouteScore] = []
    raw: list[tuple[tuple[str, str], float, float, float, float, float]] = []
    for pair in candidates:
        provider, model = pair
        quality = float(quality_scores.get(pair, 40.0))
        intel_prior = intel.prior_by_slug(normalize_slug(model), ranks_by_slug)
        if cost_model.has_pricing(provider, model):
            cost = cost_model.blended_cost(
                provider,
                model,
                input_fraction=input_fraction,
            )
            value = intel_prior / max(cost, 1e-6)
        else:
            # Unknown pricing cannot substantiate value: the route gets no
            # value credit at all so it never wins on the value term over a
            # priced route (mirrors the unpriced-entry demotion rule).
            cost = float("inf")
            value = 0.0
        latency = latency_ms.get(pair)
        speed = (
            1.0 / (1.0 + (latency or 0.0) / 1500.0)
            if latency is not None
            else 0.5
        )
        raw.append((pair, quality, intel_prior, cost, value, speed))
    # Normalize value and speed into 0-100 bands across this candidate set.
    values = [entry[4] for entry in raw]
    speeds = [entry[5] for entry in raw]
    min_value = min(values) if values else 0.0
    max_value = max(values) if values else 0.0
    value_span = max(max_value - min_value, 1e-6)
    min_speed = min(speeds) if speeds else 0.0
    speed_span = max((max(speeds) - min_speed) if speeds else 0.0, 1e-6)
    for pair, quality, intel_val, cost, value, speed in raw:
        value_norm = (
            100.0 * math.log1p(max(value - min_value, 0.0)) / math.log1p(value_span)
            if value_span > 1.0
            else 50.0
        )
        speed_norm = 100.0 * (speed - min_speed) / speed_span
        final = (
            quality_weight * quality
            + value_weight * value_norm
            + speed_weight * speed_norm
        )
        scores.append(
            RouteScore(
                provider=pair[0],
                model=pair[1],
                quality=quality,
                intel=intel_val,
                blended_cost=cost,
                value=value,
                value_norm=value_norm,
                speed_norm=speed_norm,
                final=final,
            )
        )
    return scores


__all__ = [
    "Counter",
    "IntelPrior",
    "ProviderPolicy",
    "RouteCostModel",
    "RouteScore",
    "UsageMix",
    "load_provider_policies",
    "record_shadow_comparison",
    "reset_shadow_state_for_tests",
    "score_candidates",
    "shadow_comparison_snapshot",
    "value_routing_mode",
]
