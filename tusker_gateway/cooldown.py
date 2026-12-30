"""Provider cooldown tracking.

Tracks per-(provider, model) cooldown windows so requests are not
sent to a provider that is in a retry-throttling state.
"""
from __future__ import annotations

import os
import re
import time
from dataclasses import dataclass, field
from typing import Any

import logging

logger = logging.getLogger(__name__)


MAX_COOLDOWN_SECS = 30 * 86400.0 # 30 days
# A provider may report a quota reset through a very large numeric
# Retry-After value. Keep the explicit header useful for short outages, but
# do not let one upstream response quarantine a route for weeks. Longer quota
# windows are handled deliberately by the body heuristics below.
MAX_RETRY_AFTER_SECS = 3600.0

# Ceilings for windows the gateway *infers* rather than reads from the
# upstream. Both default to a day and are operator-tunable.
#
# A cooldown guessed from a bare keyword is the weakest signal in this
# module: before the cap, the word "month" anywhere in a 429 body returned
# 30 days, and -- because the provider-wide mirror copies a model's window
# verbatim for providers outside ``MODEL_SCOPED_COOLDOWN_PROVIDERS`` -- one
# such response removed every route on the provider for a month with nothing
# ever re-probed to discover the quota had reset.
DEFAULT_KEYWORD_GUESS_COOLDOWN_SECS = 86_400.0
DEFAULT_PROVIDER_WIDE_COOLDOWN_CAP_SECS = 86_400.0


def _bounded_env_secs(name: str, default: float) -> float:
    """Read a duration env var, falling back to *default* when unusable.

    A typo in an operator override must not disable the ceiling it was
    setting, so an unparsable or non-positive value is ignored rather than
    raised through the request path.
    """
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        value = float(raw)
    except (TypeError, ValueError):
        return default
    if value <= 0:
        return default
    return min(value, MAX_COOLDOWN_SECS)


def keyword_guess_cooldown_cap() -> float:
    """Ceiling for a window inferred from a bare word in the body."""
    return _bounded_env_secs(
        "TUSKER_QUOTA_KEYWORD_COOLDOWN_SECS",
        DEFAULT_KEYWORD_GUESS_COOLDOWN_SECS,
    )


def provider_wide_cooldown_cap() -> float:
    """Ceiling for the provider-wide mirror of a model-scoped window.

    The model-scoped entry keeps whatever the upstream stated; only the
    mirror that suppresses *sibling* routes is capped, so one exhausted model
    cannot hold the whole provider for weeks.
    """
    return _bounded_env_secs(
        "TUSKER_PROVIDER_WIDE_COOLDOWN_CAP_SECS",
        DEFAULT_PROVIDER_WIDE_COOLDOWN_CAP_SECS,
    )

# Escalation ladder for transient provider failures (5xx, and transport
# errors with no status). The first ``TRANSIENT_ESCALATE_AFTER`` consecutive
# failures keep the breaker policy cooldown so a genuinely brief blip
# recovers fast; beyond that the window grows so a route that has failed
# hundreds of times is not re-probed on the same 60s cadence forever.
# Override with TUSKER_RETRY_TRANSIENT_ESCALATION_SECS as a comma list.
DEFAULT_TRANSIENT_ESCALATION_SECS = (60.0, 300.0, 3600.0)
TRANSIENT_ESCALATE_AFTER = 3


# Providers whose published rate limits are separated by model (or model
# class). A 429 from one model on these providers must not evict the other
# models from the same provider. Providers not listed here retain the more
# conservative provider-wide behavior.
MODEL_SCOPED_COOLDOWN_PROVIDERS = frozenset({
    "openrouter",
    "google",       # Gemini API
    "groq",
    "anthropic",    # supported by custom provider registries
    "cohere",       # rerank quota is per-model; a rerank exhaustion must not
                    # also quarantine future cohere chat/embedding routes
    "opencode-go",  # free and paid models carry independent quotas; a 429 on
                    # one model (e.g. glm-5.3-flash) must not quarantine the
                    # whole provider and block healthy siblings such as the
                    # *-free models
    "commandcode",  # paid-credit exhaustion on one route must not hold down
                    # Command Code's free routes (Muse Ember 1.1, Beam,
                    # Flint, Glyph Cluster, Crux Alpha), which carry
                    # independent per-model quotas.
    "kilo",         # aggregator: model/upstream failures and quotas are
                    # route-specific; one broken or exhausted free route must
                    # not quarantine unrelated Kilo models.
})
# Bodies that indicate a long-lived quota / usage-limit window (hours or
# days), not a transient rate-limit blip. Backing off 60s for these would
# hammer the upstream with pointless probes until the window resets.
_QUOTA_HINTS = (
    "quota", "quota exceeded", "usage limit", "usage_limit",
    "capacity", "insufficient", "out of credits", "out of quota",
    "billing", "payment required", "payment_required", "subscription limit",
    "limit reached", "monthly limit", "session limit",
    "daily limit", "budget exhausted",
)

# Error codes whose presence signals a quota/session-limit even without body evidence.
# Matches as a substring so adding new quota-ish codes (e.g. X_quota) works automatically.
_QUOTA_CODE_MARKERS = ("quota", "rate_limited")
# Hint phrases that mark a 429 body as "short stated cooldown is wrong;
# the real window is much longer". A per-minute TPM/RPM ledger that
# replies "Try again in 8 seconds." looks like a transient blip but the
# actual reset happens at the next minute boundary (or further). When
# the body matches any of these, the per-second floor in
# ``_cooldown_seconds_for_429`` is raised to 60s so the breaker at
# least waits until the next whole-minute boundary.
_SHORT_COOLDOWN_FLOOR_HINTS = (
    "token limit",
    "tokens per minute",
    "tokens_per_minute",
    "tpm",
    "rpm",
    "requests per minute",
    "requests_per_minute",
    "rate limit",
    "too many requests",
)


def is_account_quota_exhausted(body: str | None) -> bool:
    """Identify an explicit account-wide zero-quota response.

    Providers also use quota errors for model-scoped limits. A response that
    names a free-tier metric and reports a zero limit is the stronger signal:
    the configured account has no usable quota at all, so probing every model
    only creates avoidable maintenance failures.
    """
    lowered = str(body or "").lower()
    return bool(
        re.search(r"limit\s*:\s*0(?:\.0+)?\s*(?:[,;\]}]|$)", lowered)
        and ("free_tier" in lowered or "free tier" in lowered)
    )

# Non-429 permanent provider failures (401 auth / 403 forbidden / 404
# not-found / 410 gone). These are not transient blips; a 60s cooldown makes
# the breaker re-probe a dead model every minute forever. Back off for a long
# window instead so the gateway leaves permanently-unavailable models alone.
#
# 404 / 410 are permanent for this key/account even when the upstream catalog
# still advertises the model (e.g. Google deprecated gemini-2.5-pro and
# gemini-2.0-flash but continues to list them in /v1beta/openai/models).
PERMANENT_ERROR_COOLDOWN_SECS = float(
    os.environ.get("TUSKER_RETRY_PERMANENT_COOLDOWN", "3600")
)

# (provider, model) pairs observed returning a permanent 401/403/404/410.
# The auto-free pool skips these so genuinely-dead models
# (agentic-harness-only, WAF-blocked, wrong-tier, upstream-deprecated) don't
# re-enter rotation. Values are expiry timestamps (monotonic) or None for
# indefinite.
PERMANENTLY_FAILED_MODELS: dict[tuple[str, str], float | None] = {}


def mark_permanently_failed(provider: str, model: str, *, seconds: float | None = None) -> None:
    """Mark an unavailable model, optionally allowing retry after a cooldown."""
    PERMANENTLY_FAILED_MODELS[(provider, model)] = (
        time.monotonic() + min(seconds, MAX_COOLDOWN_SECS) if seconds is not None else None
    )
    logger.info("permanently failed marked %s/%s", provider, model)


def clear_permanently_failed(provider: str, model: str) -> None:
    """Clear a permanent-failure marker once the model recovers."""
    PERMANENTLY_FAILED_MODELS.pop((provider, model), None)
    logger.debug("permanently failed cleared %s/%s", provider, model)


def is_permanently_failed(provider: str, model: str) -> bool:
    """Return whether an active permanent-failure marker exists for this model."""
    key = (provider, model)
    if key not in PERMANENTLY_FAILED_MODELS:
        return False
    expires = PERMANENTLY_FAILED_MODELS[key]
    if expires is not None and expires <= time.monotonic():
        PERMANENTLY_FAILED_MODELS.pop(key, None)
        return False
    return True


# The upstream serves a model listed in its catalog but rejects it at
# inference time because this credential tier/integration lost access
# (GitHub Copilot Enterprise: "The requested model is not available for
# integrator \"copilot-developer-cli\""). The 400 status alone is treated as
# request-level, but this body describes the MODEL, not the request: every
# caller sending that model hits it forever. Match conservatively — the
# phrase must indicate integration-wide unavailability, not a typo'd name.
_MODEL_UNAVAILABLE_PATTERNS = (
    "requested model is not available for integrator",
    "model is not available for your",
    # CommandCode (and similar providers) expose Anthropic-only models that
    # cannot be served via the chat-completions path. The model is not
    # unavailable in general, but it is permanently unusable on this endpoint
    # shape; mark it so probes don't loop.
    "must be called via /provider/v1/messages",
)


def is_model_unavailable_error(body: str | None) -> bool:
    """Return whether an error body marks the model permanently unavailable."""
    if not body:
        return False
    lowered = _strip_urls(body).lower()
    return any(pattern in lowered for pattern in _MODEL_UNAVAILABLE_PATTERNS)



@dataclass
class Cooldown:
    until: float  # monotonic time when cooldown expires

    def is_active(self) -> bool:
        return time.monotonic() < self.until

    def remaining(self) -> float:
        r = self.until - time.monotonic()
        return max(0.0, r)


@dataclass
class CooldownTracker:
    _cooldowns: dict[tuple[str, str], Cooldown] = field(default_factory=dict)
    _provider_default: dict[str, Cooldown] = field(default_factory=dict)
    _group_cooldowns: dict[str, Cooldown] = field(default_factory=dict)
    _global: Cooldown | None = None
    _recent_failures: dict[str, int] = field(default_factory=dict)

    def record_failure(self, provider: str) -> bool:
        """Record failure. Returns True if provider cooldown triggered."""
        count = self._recent_failures.get(provider, 0) + 1
        self._recent_failures[provider] = count
        if count >= 3:
            self._recent_failures[provider] = 0
            return True
        return False

    def clear_failures(self, provider: str) -> None:
        self._recent_failures.pop(provider, None)

    def cooldown(
        self,
        provider: str,
        model: str,
        seconds: float,
    ) -> None:
        """Mark (provider, model) as in cooldown for `seconds`."""
        if seconds <= 0:
            return
        seconds = min(seconds, MAX_COOLDOWN_SECS)
        now = time.monotonic()
        until = now + seconds
        self._cooldowns[(provider, model)] = Cooldown(until=until)
        # OpenRouter, Gemini, Groq, Anthropic, and Command Code publish
        # model/model-class limits. Keep those cooldowns model-scoped: a 429
        # from one model must not quarantine healthy siblings, so do not
        # write a provider-wide mirror window for them. A provider-wide
        # sentinel (``model=""``) is still honoured as an explicit statement
        # that the whole provider is down.
        if (
            not model
            or provider.lower() not in MODEL_SCOPED_COOLDOWN_PROVIDERS
        ):
            # Keep the longest active provider-wide window. Multiple models
            # can report different Retry-After values during one outage; a
            # later, shorter response must not make the provider eligible
            # again before the longer window expires.
            mirror_seconds = seconds
            if model:
                # This window is derived from one model's response, not
                # stated provider-wide by the upstream, so cap it: the
                # exhausted route keeps its full window above while a healthy
                # sibling is released at the ceiling instead of being held for
                # as long as the upstream's longest quota window.
                mirror_seconds = min(seconds, provider_wide_cooldown_cap())
                if mirror_seconds < seconds:
                    logger.info(
                        'cooldown provider-wide mirror %s capped to %.0fs '
                        '(model window %.0fs)',
                        provider, mirror_seconds, seconds,
                    )
            mirror_until = now + mirror_seconds
            current = self._provider_default.get(provider)
            if current is None or current.until < mirror_until:
                self._provider_default[provider] = Cooldown(until=mirror_until)
        logger.info('cooldown set %s/%s for %.0fs', provider, model, seconds)

    def cooldown_group(self, group: str, seconds: float) -> None:
        """Quarantine a shared upstream capacity group."""
        if not group or seconds <= 0:
            return
        seconds = min(seconds, MAX_COOLDOWN_SECS)
        until = time.monotonic() + seconds
        current = self._group_cooldowns.get(group)
        if current is None or current.until < until:
            self._group_cooldowns[group] = Cooldown(until=until)
        logger.info('capacity cooldown group=%s for %.0fs', group, seconds)

    def is_group_cooldown(self, group: str) -> bool:
        """Return True when a shared upstream capacity group is quarantined."""
        cooldown = self._group_cooldowns.get(group)
        return cooldown is not None and cooldown.is_active()

    def is_capacity_cooldown(self, provider: str, model: str) -> bool:
        """Return whether a shared capacity or global circuit is active.

        Pool recovery may probe a model whose individual transient cooldown is
        stale, but it must never bypass a process-wide or shared-provider
        capacity quarantine.
        """
        if self._global is not None and self._global.is_active():
            return True
        try:
            from tusker_gateway.provider_usage import capacity_group_for_route

            group = capacity_group_for_route(provider, model)
        except Exception:
            group = None
        return bool(group and self.is_group_cooldown(group))

    def is_cooldown(self, provider: str, model: str) -> bool:
        """Return True if (provider, model) is in cooldown."""
        if self.is_capacity_cooldown(provider, model):
            group = None
            try:
                from tusker_gateway.provider_usage import capacity_group_for_route

                group = capacity_group_for_route(provider, model)
            except Exception:
                pass
            logger.debug(
                'cooldown check %s/%s: active (capacity group=%s)',
                provider,
                model,
                group or "global",
            )
            return True
        key = (provider, model)
        if key in self._cooldowns and self._cooldowns[key].is_active():
            logger.debug('cooldown check %s/%s: active', provider, model)
            return True
        if provider in self._provider_default:
            co = self._provider_default[provider]
            if co.is_active():
                logger.debug('cooldown check %s/%s: active (provider default)', provider, model)
                return True
        logger.debug('cooldown check %s/%s: clear', provider, model)
        return False

    def remaining_cooldown_seconds(self, provider: str, model: str) -> float:
        """Return the seconds left on the active cooldown for a route.

        Zero means the route is eligible. The longest applicable window
        wins: a model-scoped cooldown, a provider-wide cooldown, a
        shared-capacity quarantine, and the global circuit can all cover
        the same route, and the caller needs the window it must wait out.
        """
        remaining = 0.0
        cooldown = self._cooldowns.get((provider, model))
        if cooldown is not None and cooldown.is_active():
            remaining = max(remaining, cooldown.remaining())
        provider_cooldown = self._provider_default.get(provider)
        if provider_cooldown is not None and provider_cooldown.is_active():
            remaining = max(remaining, provider_cooldown.remaining())
        if self._global is not None and self._global.is_active():
            remaining = max(remaining, self._global.remaining())
        try:
            from tusker_gateway.provider_usage import capacity_group_for_route

            group = capacity_group_for_route(provider, model)
        except Exception:
            group = None
        if group:
            group_cooldown = self._group_cooldowns.get(group)
            if group_cooldown is not None and group_cooldown.is_active():
                remaining = max(remaining, group_cooldown.remaining())
        return remaining

    def snapshot(self) -> dict[str, Any]:
        """Return active cooldowns with bounded, secret-free diagnostics."""
        model_entries = []
        for (provider, model), cooldown in self._cooldowns.items():
            remaining = cooldown.remaining()
            if remaining > 0:
                model_entries.append({
                    "provider": provider,
                    "model": model,
                    "seconds_remaining": round(remaining, 1),
                })
        provider_entries = []
        for provider, cooldown in self._provider_default.items():
            remaining = cooldown.remaining()
            if remaining > 0:
                provider_entries.append({
                    "provider": provider,
                    "seconds_remaining": round(remaining, 1),
                })
        group_entries = []
        for group, cooldown in self._group_cooldowns.items():
            remaining = cooldown.remaining()
            if remaining > 0:
                group_entries.append({
                    "group": group,
                    "seconds_remaining": round(remaining, 1),
                })
        global_remaining = (
            round(self._global.remaining(), 1)
            if self._global is not None and self._global.is_active()
            else 0.0
        )
        return {
            "active_model_count": len(model_entries),
            "active_provider_count": len(provider_entries),
            "active_group_count": len(group_entries),
            "global_seconds_remaining": global_remaining,
            "models": sorted(model_entries, key=lambda item: (
                item["provider"], item["model"],
            )),
            "providers": sorted(provider_entries, key=lambda item: item["provider"]),
            "groups": sorted(group_entries, key=lambda item: item["group"]),
        }

    def clear(self, provider: str, model: str) -> None:
        """Clear cooldown for (provider, model)."""
        self._cooldowns.pop((provider, model), None)
        logger.debug('cooldown cleared %s/%s', provider, model)
        # Don't clear provider-default; keep it for batch eviction


def cooldown_gate_error(provider: str, model: str) -> Any | None:
    """Return a 429 error when a route is still in cooldown, else None.

    Explicit provider/model routes bypass pool selection, so they need the
    same cooldown check the pool selector applies. Returning the error
    (rather than a bool) keeps the enforced window attached to it, so the
    caller can answer with the same ``Retry-After`` the gateway honours.
    """
    from tusker_gateway.errors import RateLimitError

    remaining = global_tracker().remaining_cooldown_seconds(provider, model)
    if remaining <= 0:
        return None
    error = RateLimitError(
        f"provider route {provider}/{model} is in cooldown",
        code="rate_limit_exceeded",
        headers={"Retry-After": str(max(1, int(round(remaining))))},
    )
    # Carry the provider so the shared 429 surfaces treat this like the
    # upstream rate limit it replaces.
    error.provider = provider
    return error


def _strip_urls(body: str) -> str:
    """Remove URLs from an error body so hint matching is not corrupted.

    A URL like ``https://example.com/billing`` contains words such as
    ``billing`` or ``usage`` that happen to match the quota hints but are not
    part of the semantic error message. The user's eye sees a billing link;
    the matcher would see a quota hint. Stripping URLs keeps the hint check
    honest without dropping the URL from the response shown to the operator.
    """
    if not body:
        return ""
    return re.sub(r"https?://\S+", " ", body, flags=re.IGNORECASE)


def _hint_in_body(hint: str, body_lower: str) -> bool:
    """Match a quota hint as a whole word (or short phrase) in ``body_lower``.

    Plain ``hint in body_lower`` matches substrings, which produces false
    positives when the hint word appears inside a URL (e.g. ``/billing``),
    inside a JSON key (``"billing":``), or inside a code identifier.
    Requiring word boundaries avoids those cases while still matching natural
    prose such as ``"your billing account has been suspended"``.
    """
    pattern = r"(?<![A-Za-z0-9_-])" + re.escape(hint) + r"(?![A-Za-z0-9_-])"
    return re.search(pattern, body_lower) is not None


def _header_to_seconds(value: str | None) -> float | None:
    """Parse a Retry-After-style header value into a seconds-until-reset float.

    Supports three forms:
      - Numeric seconds (``"120"``) → 120.0
      - HTTP-date (``"Wed, 21 Oct 2026 07:28:00 GMT"``) → seconds until that UTC time
      - ``x-ratelimit-reset``-style unix timestamp (``"1761035280"``) when the
        value is larger than 24h worth of seconds we treat it as epoch seconds.
    Returns ``None`` if the value is missing or unparseable.
    """
    if value is None:
        return None
    raw = str(value).strip()
    if not raw:
        return None
    # Numeric seconds
    try:
        secs = float(raw)
        # Disambiguate unix-epoch vs seconds. Retry-After RFC 7231 numeric form
        # is seconds; x-ratelimit-reset is unix epoch. > 1e9 covers any current
        # epoch second; > 1e12 would be milliseconds (rare in practice).
        if secs >= 1_000_000_000:
            return max(0.0, secs - time.time())
        return max(0.0, secs)
    except (TypeError, ValueError):
        pass
    # HTTP-date
    from email.utils import parsedate_to_datetime
    try:
        dt = parsedate_to_datetime(raw)
        if dt is None:
            return None
        delta = dt.timestamp() - time.time()
        return max(0.0, delta)
    except (TypeError, ValueError):
        return None


_RESET_SECONDS_FIELD_RE = re.compile(
    r"[\"'](?:resets_in_seconds|reset_after_seconds|retry_after_seconds)[\"']\s*:\s*"
    r"[\"']?([0-9]+(?:\.[0-9]+)?)[\"']?",
    re.IGNORECASE,
)

_COMPOUND_DURATION_RE = re.compile(
    r"\b("
    r"\d+(?:\.\d+)?d(?:\s*\d+(?:\.\d+)?h)?(?:\s*\d+(?:\.\d+)?m)?"
    r"(?:\s*\d+(?:\.\d+)?s(?:\s*\d+ms)?)?"
    r"|\d+(?:\.\d+)?ms"
    r"|\d+(?:\.\d+)?h(?:\s*\d+(?:\.\d+)?m)?(?:\s*\d+(?:\.\d+)?s(?:\s*\d+ms)?)?"
    r"|\d+(?:\.\d+)?m(?:\s*\d+(?:\.\d+)?s(?:\s*\d+ms)?)?"
    r"|\d+(?:\.\d+)?s(?:\s*\d+ms)?"
    r")\b",
    re.IGNORECASE,
)
_DURATION_PART_RE = re.compile(r"(\d+(?:\.\d+)?)(d|h|ms|m|s)", re.IGNORECASE)


def _compound_duration_seconds(text: str) -> float | None:
    """Convert a compound duration like ``15d8h45m48.7s`` to seconds.

    Providers emit Go/ISO-style durations in quota-exhaustion bodies:
    ``26s`` (per-minute quota), ``2m5s``, ``15h45m48.7s`` (per-day quota),
    ``15d8h`` (monthly quota), and ``250ms``. Returns ``None`` when no
    duration component parses.
    """
    total = 0.0
    matched = False
    for value, unit in _DURATION_PART_RE.findall(text):
        try:
            amount = float(value)
        except ValueError:
            return None
        matched = True
        if unit.lower() == "d":
            total += amount * 86400.0
        elif unit.lower() == "h":
            total += amount * 3600.0
        elif unit.lower() == "m":
            total += amount * 60.0
        elif unit.lower() == "ms":
            total += amount / 1000.0
        else:
            total += amount
    return total if matched else None


def _cooldown_seconds_for_429(exc: dict[str, Any]) -> float:
    """Parse a 429 response and return the cooldown seconds.

    Honours headers first, then falls back to body heuristics.

    Headers consulted:
      - ``Retry-After`` (numeric seconds or HTTP-date) — cap at MAX_RETRY_AFTER_SECS
      - ``x-ratelimit-reset`` — unix epoch seconds; honour when present
      - ``x-ratelimit-reset-after`` — numeric seconds (Synthetic/Some providers)

    Body heuristics:
      - JSON-style ``retry-after`` field
      - Compound Go/ISO durations ("Please retry in 15h45m48.7s", "26s") —
        uncapped, treated like the absolute-reset date
      - Explicit "try again in N seconds/minutes/hours/days" prose
      - Quota-hint word-boundary match (with URLs stripped) → quota cooldown
      - Generic ``week`` / ``month`` / ``hour`` / ``N/day`` keywords
      - Otherwise → 60s default
    """
    import aiohttp

    if isinstance(exc, aiohttp.ClientResponseError):
        body = exc.message or ""
        headers = exc.headers or {}
    elif isinstance(exc, dict):
        body = str(exc.get("body", ""))
        headers = exc.get("headers", {})
    else:
        body = str(exc)
        headers = {}

    # A stated absolute reset date in the body outranks headers: providers
    # cap Retry-After at ~1h even for multi-day quota windows (Alibaba sends
    # Retry-After: 3600 alongside "quota will reset at 10-10 16:00:00 UTC").
    # Without a body date, Retry-After wins (it's the authoritative hint
    # from the upstream); the x-ratelimit-* family is consulted when
    # Retry-After is absent because some providers (Synthetic and others)
    # document those instead.
    body_for_hints = _strip_urls(body).lower()
    reset_secs = _seconds_until_absolute_reset(body_for_hints)
    if reset_secs is not None:
        return max(60.0, reset_secs)

    reset_match = _RESET_SECONDS_FIELD_RE.search(body)
    if reset_match:
        try:
            return max(30.0, float(reset_match.group(1)))
        except (TypeError, ValueError):
            pass

    ra_seconds = _header_to_seconds(headers.get("Retry-After"))
    if ra_seconds is None:
        for hdr in ("x-ratelimit-reset", "x-ratelimit-reset-after"):
            ra_seconds = _header_to_seconds(headers.get(hdr))
            if ra_seconds is not None:
                break
    if ra_seconds is not None:
        return min(ra_seconds, MAX_RETRY_AFTER_SECS)

    # Google states exact Go/ISO-style compound durations ("Please retry in
    # 15h45m48.711411753s", "26s", "2m5s"). The prose regex below cannot read
    # those, so parse them first — the provider-stated reset outranks every
    # static default, whether the window is 26s (per-minute quota) or 15h
    # (per-day quota). Uncapped like the absolute-reset date above: a daily
    # quota must not be re-probed every hour until it actually resets.
    m = re.search(_COMPOUND_DURATION_RE, body_for_hints)
    if m:
        seconds = _compound_duration_seconds(m.group(1))
        if seconds is not None:
            return max(30.0, seconds)

    # Strip URLs so words like "billing" / "usage" inside a link don't trip
    # the quota-hint matcher. Keep the original body for the "try again in"
    # regex (URLs don't carry useful timing info there anyway).
    body_for_hints = _strip_urls(body).lower()


    # Explicit "try again in N seconds/minutes/hours/days"
    m = re.search(
        r"(?:try again in|wait|after|cooldown|retry)[^.]*?(\d+)\s*(seconds?|minutes?|hours?|days?|weeks?)",
        body_for_hints,
    )
    if m:
        n = float(m.group(1))
        unit = m.group(2)
        if unit.startswith("second"): n *= 1.0
        elif unit.startswith("minute"): n *= 60.0
        elif unit.startswith("hour"): n *= 3600.0
        elif unit.startswith("day"): n *= 86400.0
        elif unit.startswith("week"): n *= 7 * 86400.0
        else: n = 0.0
        # Quota / TPM-flavoured phrasing ("Token limit is exceeded. Try
        # again in 8 seconds.") is a near-term hint with a longer actual
        # reset window. Backing off for the stated N seconds hammers the
        # upstream on the next request inside the same minute. Floor at
        # 60s for in-minute windows so the breaker at least waits until
        # the next whole-minute boundary; the floor also applies to
        # token/RPM/requests-per phrasing for the same reason.
        if n < 60.0 and any(
            _hint_in_body(hint, body_for_hints) for hint in _SHORT_COOLDOWN_FLOOR_HINTS
        ):
            logger.info(
                "429 cooldown: floor 60.0s for hinted short cooldown body=%r",
                body_for_hints[:120],
            )
            return 60.0
        return max(0.0, n)
    # Quota / usage-limit exhaustion is a long-lived state (the window won't
    # reset for hours or days), not a transient rate-limit blip. Backing off
    # for only 60s would hammer the upstream with pointless probes until the
    # window resets. Word-boundary matching avoids false positives when the
    # trigger word sits inside a URL path (``/billing``) or JSON key.
    if any(_hint_in_body(hint, body_for_hints) for hint in _QUOTA_HINTS):
        quota_cooldown = float(os.environ.get("TUSKER_RETRY_QUOTA_COOLDOWN", "3600"))
        logger.info(
            "429 cooldown: %.0fs for quota-exhausted provider", quota_cooldown
        )
        return quota_cooldown

    # Generic heuristic fallbacks (URLs already stripped). These infer a
    # window from a bare word rather than reading a stated reset, so they are
    # capped by ``keyword_guess_cooldown_cap`` (24h by default): a guess must
    # not quarantine a provider for a month on the strength of the word
    # "month" appearing somewhere in the body.
    keyword_cap = keyword_guess_cooldown_cap()
    if "week" in body_for_hints: return min(7 * 86400.0, keyword_cap)
    if "month" in body_for_hints: return min(30 * 86400.0, keyword_cap)
    if "hour" in body_for_hints: return 3600.0
    m = re.search(r"(\d+)\s*/\s*day", body_for_hints)
    if m: return 86400.0 / float(m.group(1))
    if "429" in body_for_hints or "rate limit" in body_for_hints:
        logger.info('429 cooldown: 60.0s for %s', 'unknown')
        return 60.0

    logger.info('429 cooldown: 60.0s for %s', 'unknown')
    return 60.0


_RESET_AT_RE = re.compile(
    r"\b(?:resets?|reset)\s+(?:at\s+|on\s+)?"
    r"(\d{4})-(\d{2})-(\d{2})(?:[T ](\d{2}):(\d{2})(?::(\d{2}))?)?"
    r"(?:\s*(UTC|GMT|Z|[+-]\d{2}:?\d{2}))?"
)
# Compact fallback: "reset at 10-10 16:00:00" — ambiguous year-less date.
_RESET_AT_COMPACT_RE = re.compile(
    r"\b(?:resets?|reset)\s+(?:at\s+|on\s+)?"
    r"(\d{2})-(\d{2})\s+(\d{2}):(\d{2})(?::(\d{2}))?"
    r"(?:\s*(UTC|GMT|Z|[+-]\d{2}:?\d{2}))?"
)


def _seconds_until_absolute_reset(body: str, *, now: float | None = None) -> float | None:
    """Return seconds until an absolute reset timestamp found in a 429 body.

    Providers state quota windows as dates ("quota will reset at 10-10
    16:00:00 UTC"). Cooldown until that instant instead of a fixed default.
    Timezone defaults to UTC when the body omits one. Returns ``None`` when no
    parseable reset date is present; a stated date in the past returns a
    short 60s floor so one backoff pass happens rather than an immediate retry.
    """
    reference = time.time() if now is None else now
    full_match = _RESET_AT_RE.search(body)
    compact_match = None if full_match else _RESET_AT_COMPACT_RE.search(body)
    match = full_match or compact_match
    if match is None:
        return None
    groups = match.groups()
    try:
        if full_match:
            year, month, day = int(groups[0]), int(groups[1]), int(groups[2])
            hour = int(groups[3] or 0)
            minute = int(groups[4] or 0)
            second = int(groups[5] or 0)
        else:
            year = time.gmtime(reference).tm_year
            month, day = int(groups[0]), int(groups[1])
            hour = int(groups[2] or 0)
            minute = int(groups[3] or 0)
            second = int(groups[4] or 0)
        tz_text = groups[-1]
        offset_seconds = 0.0
        if tz_text and tz_text not in ("UTC", "GMT", "Z"):
            sign = 1 if tz_text[0] == "+" else -1
            digits = tz_text[1:].replace(":", "")
            offset_seconds = sign * (int(digits[:2]) * 3600 + int(digits[2:4]) * 60)
        import calendar

        reset_epoch = float(calendar.timegm((year, month, day, hour, minute, second, 0, 0, 0))) - offset_seconds
    except (ValueError, OverflowError, IndexError):
        return None
    delta = reset_epoch - reference
    if delta <= 0:
        return 60.0
    return delta



# Upstream rejections that describe the request rather than provider health:
# malformed body, unsupported parameter, oversized input. Media handlers apply
# this before recording a failure, because one bad model name previously
# cooled every embedding and rerank backend and the provider-wide window then
# made the whole surface answer 503 for an hour.
#
# 404 is deliberately absent: an upstream 404 on a model endpoint means the
# model is retired or delisted, and the route must still be pruned by
# ``mark_permanently_failed`` on every path. (Chat resolves unknown models
# catalog-side before dispatch, so a 404 here is always evidence about the
# route.)
REQUEST_LEVEL_STATUSES = frozenset({400, 405, 409, 413, 414, 415, 422})


def is_request_level_error(exc: Any) -> bool:
    """Return True when an upstream error describes the request, not health.

    Quota-shaped bodies are excluded: they describe the account rather than
    the request, and :func:`_cooldown_seconds_for_provider_error` assigns them
    the long window they deserve.
    """
    status = getattr(exc, "upstream_status", None)
    if isinstance(status, bool) or not isinstance(status, int):
        return False
    if status not in REQUEST_LEVEL_STATUSES:
        return False
    body = str(getattr(exc, "upstream_body", "") or "").lower()
    return not any(hint in body for hint in _QUOTA_HINTS)


def _transient_escalation_ladder() -> tuple[float, ...]:
    """Return the transient-failure cooldown ladder, longest last.

    Overridable with ``TUSKER_RETRY_TRANSIENT_ESCALATION_SECS`` as a
    comma-separated list of seconds (e.g. ``"60,300,3600"``). Malformed
    entries fall back to the defaults rather than disabling escalation.
    """
    raw = os.environ.get("TUSKER_RETRY_TRANSIENT_ESCALATION_SECS", "").strip()
    if not raw:
        return DEFAULT_TRANSIENT_ESCALATION_SECS
    parsed: list[float] = []
    for chunk in raw.split(","):
        chunk = chunk.strip()
        if not chunk:
            continue
        try:
            value = float(chunk)
        except ValueError:
            return DEFAULT_TRANSIENT_ESCALATION_SECS
        if value <= 0:
            return DEFAULT_TRANSIENT_ESCALATION_SECS
        parsed.append(min(value, MAX_COOLDOWN_SECS))
    if not parsed:
        return DEFAULT_TRANSIENT_ESCALATION_SECS
    return tuple(sorted(parsed))


def transient_cooldown_secs(consecutive_failures: int) -> float | None:
    """Cooldown for a transient (5xx / transport) failure, or ``None``.

    ``None`` means "use the breaker policy cooldown" — correct while the
    route is failing only a few times. Once the consecutive-failure count
    passes ``TRANSIENT_ESCALATE_AFTER`` the window grows along the ladder so
    a route that has failed hundreds of times stops being probed on the
    same 60s cadence as one that failed once.
    """
    try:
        count = int(consecutive_failures)
    except (TypeError, ValueError):
        return None
    if count <= TRANSIENT_ESCALATE_AFTER:
        return None
    ladder = _transient_escalation_ladder()
    index = min(count - TRANSIENT_ESCALATE_AFTER - 1, len(ladder) - 1)
    return ladder[index]


def _cooldown_seconds_for_provider_error(
    exc: Any, *, consecutive_failures: int = 0
) -> float | None:
    """Derive a circuit-breaker cooldown for a non-429 provider error.

    Returns the number of seconds to back off, or ``None`` to fall back to
    the breaker policy cooldown. The policy default is 60s, which is correct
    only for transient blips; a permanently-dead model (auth failure, WAF
    block, agentic-harness-only, or a quota-gated not-found) would otherwise
    be re-probed every 60s forever.

    - An explicit ``retry_after_secs`` on the error wins: a local transport
      (CLI adapter) may know the exact reset time (``resets 4am (UTC)``).
    - Local transports carry no upstream status; a quota-shaped error code or
      quota/usage-limit body still earns the long quota window.
    - 401 / 403 / 404 / other 4xx (and a quota/usage-limit body) → long
      cooldown.
    - 5xx and status-less transport failures → the escalating transient
      ladder, or ``None`` while the failure count is still low.

    Classification is by exception *attributes* (``upstream_status``,
    ``code``, ``upstream_body``, ``retry_after_secs``), not by type, so a
    provider failure that surfaces as a raw exception still earns the
    cooldown its status implies.
    """
    explicit = getattr(exc, "retry_after_secs", None)
    if isinstance(explicit, (int, float)) and not isinstance(explicit, bool) and explicit > 0:
        return min(float(explicit), MAX_COOLDOWN_SECS)
    quota_cooldown = float(os.environ.get("TUSKER_RETRY_QUOTA_COOLDOWN", "3600"))
    status = getattr(exc, "upstream_status", None)
    code = str(getattr(exc, "code", "") or "")
    body = getattr(exc, "upstream_body", None) or ""
    body_lower = body.lower()
    if any(hint in body_lower for hint in _QUOTA_HINTS) or any(
        marker in code for marker in _QUOTA_CODE_MARKERS
    ):
        # A quota-exhausted body is a long-lived daily/monthly window even
        # when it arrives on a 5xx or with no status at all.
        return quota_cooldown
    # Local (non-HTTP) transports such as the CLI adapters carry no upstream
    # status. Without quota evidence there is nothing to distinguish a
    # transient blip from a dead route, so use the escalating ladder.
    if status is None:
        return transient_cooldown_secs(consecutive_failures)
    # A transient 5xx may recover; escalate only once it has failed
    # repeatedly.
    if status >= 500:
        return transient_cooldown_secs(consecutive_failures)
    # 401 auth / 403 forbidden / 404 not-found / any other 4xx: permanent
    # for this key/account or this route.
    return PERMANENT_ERROR_COOLDOWN_SECS


# Module-level singleton shared across all request handlers
_tracker = CooldownTracker()


def global_tracker() -> CooldownTracker:
    return _tracker
