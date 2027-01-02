"""Dynamic catalog refresh for upstream model providers.

Each provider has its own model catalog that changes over time. To track
free-tier model availability (especially OpenRouter `:free` slugs that
come and go frequently) without manually editing TUSKER_POOL_*, the
gateway pulls live catalogs at startup and periodically refreshes them.

Architecture:
    CatalogClient (TTL cache + http GET)
        ├── CodexCatalog      (chatgpt.com/backend-api/codex/models)
        ├── CopilotCatalog    (api.githubcopilot.com/models)
        ├── OpenRouterCatalog (openrouter.ai/api/v1/models)
        ├── ProviderModelsCatalog (provider-native OpenAI-compatible /models)
        ├── OpenCodeCLICatalog (opencode models subprocess, CLI free set)
        ├── XiaomiCatalog      (token-plan-sgp.xiaomimimo.com/v1/models)
        └── ModelsDevCatalog   (models.dev/api.json, pricing DB)

    CatalogRegistry — orchestrates refresh, exposes a single
        `catalog_for(provider)` API. Falls back to last-known cached
        state on refresh failure so a transient upstream error doesn't
        empty the pool.

    refresh_task — aiohttp background task that wakes every
        CATALOG_REFRESH_INTERVAL_SECS, refreshes all catalogs, and
        applies the new state to the running PoolManager. Started in
        app.on_startup; cancelled in on_cleanup.

Pool integration:
    PoolManager merges the catalog entries with the static allowlist at
    request time. The catalog extends the pool; static entries are
    always kept regardless of catalog state. Slugs in the catalog that
    are NOT in the static allowlist are *not* surfaced — operators must
    opt in by adding the model to TUSKER_POOL_*.

The pool merging itself lives in pools.py (extend_pool_with_catalog).
"""
from __future__ import annotations

import asyncio
import logging
import os
import re
import shutil
import statistics
import time
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable, Iterable

import aiohttp

logger = logging.getLogger(__name__)


def _safe_catalog_error_summary(exc: Exception) -> str:
    """Reduce a catalog exception to a credential-safe diagnostic token."""
    match = re.search(r"\bHTTP\s+(\d{3})\b", str(exc), re.IGNORECASE)
    if match:
        return f"http_{match.group(1)}"
    return type(exc).__name__


def _normalize_provider_names(values: Iterable[str] | None) -> frozenset[str]:
    """Normalize a provider-name collection used by catalog policy."""
    return frozenset(
        str(value).strip().lower().replace("_", "-")
        for value in (values or ())
        if str(value).strip()
    )


# Per-provider TTLs. Mirrors hermes-agent's `_COPILOT_CATALOG_CACHE_TTL=300`
# and the hermes models_dev 1h cache.
DEFAULT_TTLS: dict[str, float] = {
    "openai-codex": 3600.0,        # Codex catalog changes rarely
    "github-copilot": 300.0,       # Copilot: 5 min
    "github-copilot-enterprise": 300.0,
    "openrouter": 3600.0,          # OpenRouter: 60 min
    "opencode-go": 3600.0,
    "opencode-cli": 3600.0,      # CLI free set: 60 min
    "kilo": 3600.0,              # Kilo auto catalog: 60 min
    "models.dev": 3600.0,        # models.dev: 60 min
    "xiaomi": 3600.0,             # Xiaomi Token Plan: 60 min
}

# Weight applied to auto-discovered heavyweight catalog entries in cheap-tier pools.
# This deprioritises (but does not exclude) expensive auto-discovered models so
# they are only selected after all weight-1.0 candidates are exhausted.
AUTO_DISCOVERED_HEAVYWEIGHT_WEIGHT: float = 0.05


# Ollama Cloud publishes per-1M-token prices on ollama.com/library pages but
# neither its /v1/models payload nor models.dev carries cost data, so the
# pricing-based heavyweight classifier ($1/M in, $3/M out) would see None
# and treat every model as cheap. Verified 2026-09-09.
#
# The prices below are the PEAK rates from ollama.com/pricing (verified
# 2026-11-07), not the off-peak rates. Off-peak pricing applies outside
# 12:00-18:00 UTC on weekdays and all day on weekends, so an off-peak row
# understates the cost of the same request at peak. Storing off-peak rates
# let `deepseek-v4-pro` ($1.32/$3.96 peak vs $0.66/$1.98 off-peak) fall
# under both thresholds and be admitted to the cheap code pool at weight 1.0,
# where it burned the subscription's "extra high usage" allowance. The
# heavyweight gate must see the rate a request is actually charged at the
# worst time of day, so peak wins.
#
# Slugs with no price in the table above (clef, qwen3.5:397b) stay
# non-heavyweight by the conservative default. `deepseek-v4-flash` and
# `mistral-large-3:675b` are retired upstream but kept here so a stale
# catalog row still classifies as cheap rather than unknown.
OLLAMA_CLOUD_PRICING: dict[str, tuple[float, float]] = {
    "beam": (0.125, 0.40),
    "deepseek-v4-flash": (0.22, 0.66),
    "deepseek-v4-flash:0731": (0.22, 0.66),
    "deepseek-v4.1-flash": (0.30, 1.20),
    "deepseek-v4.1-flash:1017": (0.30, 1.20),
    "deepseek-v4-pro": (1.32, 3.96),
    "deepseek-v4-pro:0813": (1.32, 3.96),
    "gemma4": (0.14, 0.40),
    "gemma4:31b": (0.14, 0.40),
    "glm-5.1": (1.00, 3.20),
    "glm-5.2": (1.40, 4.40),
    "glm-5.3": (1.40, 4.40),
    "glm-5.3-flash": (0.15, 0.50),
    "gpt-oss:20b": (0.07, 0.30),
    "gpt-oss:120b": (0.15, 0.60),
    "kimi-k2.6": (0.95, 4.00),
    "kimi-k2.7-code": (0.95, 4.00),
    "kimi-k3": (3.00, 15.00),
    "kimi-k3.1-pro": (2.00, 10.00),
    "mimo-v2.6-flash": (0.14, 0.28),
    "mimo-v2.6-pro": (0.435, 0.87),
    "minimax-m2.7": (0.30, 1.20),
    "minimax-m3": (0.60, 2.40),
    "minimax-m3.1-flash": (0.15, 0.60),
    "mistral-large-3:675b": (0.50, 1.50),
    "mistral-large-4": (0.70, 2.10),
    "muse-spark-open": (1.25, 4.25),
    "nemotron-3-nano:30b": (0.06, 0.24),
    "nemotron-3-super": (0.015, 0.60),
    "nemotron-3-ultra": (0.10, 3.00),
}


@dataclass
class CatalogEntry:
    """A single model advertised by an upstream catalog."""

    provider: str               # tusker-gateway provider key
    model: str                  # model slug (catalog-side naming)
    raw: dict[str, Any] = field(default_factory=dict)
    # Optional pricing (filled by models.dev lookup)
    cost_input: float | None = None
    cost_output: float | None = None
    # Published/advertised context window (tokens), when known.
    context_window: int | None = None
    # Known input modalities. None means the catalog does not advertise them.
    input_modalities: frozenset[str] | None = None
    # Known output modalities. None means the catalog does not advertise them.
    output_modalities: frozenset[str] | None = None
    # Relative weight for weighted selection. Auto-discovered heavyweights are
    # set to AUTO_DISCOVERED_HEAVYWEIGHT_WEIGHT so they are deprioritised
    # (not excluded) in cheap-tier pools, while non-heavyweight auto-discovered
    # models retain the default weight of 1.0.
    catalog_weight: float = 1.0


# Provider/model capability claims that are backed by current provider
# documentation rather than a name heuristic.  These are deliberately
# provider-qualified: the same model slug can be exposed through a gateway
# that does not preserve image blocks or tool calls.
RESEARCHED_INPUT_MODALITIES: dict[str, dict[str, frozenset[str]]] = {
    "openai-codex": {
        "gpt-5.4": frozenset({"text", "image"}),
        "gpt-5.4-mini": frozenset({"text", "image"}),
        "gpt-5.5": frozenset({"text", "image"}),
        "gpt-5.6-luna": frozenset({"text", "image"}),
        "gpt-5.6-sol": frozenset({"text", "image"}),
        "gpt-5.6-terra": frozenset({"text", "image"}),
        "gpt-6-astra": frozenset({"text", "image"}),
    },
    "github-copilot": {
        "gpt-5.4": frozenset({"text", "image"}),
        "gpt-5.4-mini": frozenset({"text", "image"}),
        "gpt-5.5": frozenset({"text", "image"}),
        "gpt-5.6-luna": frozenset({"text", "image"}),
        "gpt-5.6-sol": frozenset({"text", "image"}),
        "gpt-5.6-terra": frozenset({"text", "image"}),
        "gpt-6-astra": frozenset({"text", "image"}),
    },
    "github-copilot-enterprise": {
        "gpt-5.4": frozenset({"text", "image"}),
        "gpt-5.4-mini": frozenset({"text", "image"}),
        "gpt-5.5": frozenset({"text", "image"}),
        "gpt-5.6-luna": frozenset({"text", "image"}),
        "gpt-5.6-sol": frozenset({"text", "image"}),
        "gpt-5.6-terra": frozenset({"text", "image"}),
        "gpt-6-astra": frozenset({"text", "image"}),
    },
    "google": {
        "gemini-3.1-flash-lite": frozenset({"text", "image"}),
        "gemini-3.1-flash-lite-preview": frozenset({"text", "image"}),
        "gemini-3.5-flash": frozenset({"text", "image"}),
        "gemini-3.6-flash": frozenset({"text", "image"}),
        "gemini-3.7-flash": frozenset({"text", "image"}),
        "gemini-3.8-flash": frozenset({"text", "image"}),
        "gemini-3-pro": frozenset({"text", "image"}),
    },
    "minimax": {
        "minimax-m3": frozenset({"text", "image"}),
    },
    "xiaomi": {
        "mimo-v2.5": frozenset({"text", "image"}),
    },
    "zai": {
        "glm-5.3-flash": frozenset({"text", "image"}),
        "glm-4.6v": frozenset({"text", "image"}),
        "glm-4.6v-flash": frozenset({"text", "image"}),
    },
}


def researched_input_modalities(provider: str, model: str) -> frozenset[str] | None:
    """Return an exact, provider-qualified image claim when researched."""
    provider_key = str(provider).strip().lower().replace("_", "-")
    model_key = str(model).strip().lower()
    return RESEARCHED_INPUT_MODALITIES.get(provider_key, {}).get(model_key)


def _capability_values(value: Any) -> frozenset[str] | None:
    """Normalize a catalog capability list without trusting arbitrary values."""
    if not isinstance(value, (list, tuple, set, frozenset)):
        return None
    values = {
        str(item).strip().lower().replace("-", "_")
        for item in value
        if isinstance(item, str) and item.strip()
    }
    return frozenset(values)


# A few catalogs nest modalities as ``modalities: {input: [...], output: [...]}``
# and list MIME types rather than modality names (OpenCode Go publishes
# ``image/jpeg``, ``application/pdf``, ``audio/mpeg``, ``video/mp4``). Map the
# major type so a MIME list still answers "can this accept an image?".
_MIME_MODALITY_PREFIXES = {
    "image": "image",
    "audio": "audio",
    "video": "video",
}

# Ollama publishes a flat capability vocabulary (``completion``, ``tools``,
# ``vision``, ``thinking``, ``embedding``) instead of modality arrays. Only
# ``vision`` maps to a non-text input modality; Ollama chat models emit text.
_OLLAMA_CAPABILITY_INPUTS = {"vision": "image"}

# Capability names Ollama gives its chat-capable models. A row outside this
# set (an embedding or decision model) carries no chat contract.
_OLLAMA_CHAT_CAPABILITIES = frozenset({"completion", "vision", "tools", "thinking"})

# Row keys that carry capability metadata. Used to pick the richer of two
# model lists a provider publishes for the same model set.
_CAPABILITY_ROW_KEYS = (
    "architecture",
    "capabilities",
    "supports",
    "input_modalities",
    "inputModalities",
    "output_modalities",
    "outputModalities",
    "modality",
    "supported_parameters",
    "supportedParameters",
)

def _modality_values(value: Any) -> frozenset[str] | None:
    """Normalize a modality list, collapsing MIME types to their major type.

    Catalogs publish either modality names (``text``, ``image``) or the MIME
    types the endpoint accepts (``image/jpeg``, ``application/pdf``). Both
    answer the same routing question, so reduce a MIME entry to its major
    type and keep named modalities verbatim. Non-media types such as
    ``application/pdf`` describe a document, not an input modality this
    gateway requires, so they are dropped.
    """
    values = _capability_values(value)
    if values is None:
        return None
    modalities = {
        _MIME_MODALITY_PREFIXES[major]
        for value in values
        for major in [value.split("/", 1)[0].strip()]
        if "/" in value and major in _MIME_MODALITY_PREFIXES
    }
    modalities.update(value for value in values if "/" not in value)
    return frozenset(modalities) or None


def _nested_modalities(raw: Any, direction: str) -> frozenset[str] | None:
    """Read ``modalities: {<direction>: [...]}`` from a catalog row."""
    if not isinstance(raw, dict):
        return None
    nested = raw.get("modalities")
    if not isinstance(nested, dict):
        return None
    return _modality_values(nested.get(direction))


def _flat_capability_list(raw: Any) -> frozenset[str] | None:
    """Return a flat ``capabilities: [...]`` list from a catalog row.

    Ollama lists capabilities as flat strings (``completion``, ``tools``,
    ``vision``) rather than the modality arrays other catalogs use. ``None``
    means the row carries no list, so it stays unknown instead of turning a
    sparse payload into an explicit text-only claim.
    """
    if not isinstance(raw, dict):
        return None
    capabilities = raw.get("capabilities")
    if not isinstance(capabilities, (list, tuple, set, frozenset)):
        return None
    return _capability_values(capabilities) or None


def advertises_capability_metadata(collection: Any) -> bool:
    """Return whether any row of a model collection advertises capabilities."""
    rows = collection.values() if isinstance(collection, dict) else collection
    if isinstance(rows, (str, bytes)) or not hasattr(rows, "__iter__"):
        return False
    return any(
        isinstance(row, dict) and any(key in row for key in _CAPABILITY_ROW_KEYS)
        for row in rows
    )


def _row_is_served(raw: Any) -> bool:
    """Return whether a provider marks this row reachable over its API.

    Rich catalogs list discovery-only models alongside servable ones. Ollama
    Cloud's ``models`` block marks them ``visibility: "hide"`` and
    ``supported_in_api: false``; both are the provider's own statement that
    the route cannot serve a request, so it must not become a pool candidate.
    Absent fields leave the row eligible.
    """
    if not isinstance(raw, dict):
        return True
    if raw.get("supported_in_api") is False:
        return False
    visibility = raw.get("visibility")
    return not (
        isinstance(visibility, str)
        and visibility.strip().lower() in {"hide", "hidden"}
    )

def _advertised_modalities(
    entry: Any,
    direction: str,
) -> frozenset[str] | None:
    """Return one direction of modalities advertised by a catalog entry.

    OpenRouter puts this in ``architecture.{direction}_modalities`` while a
    few OpenAI-compatible catalogs expose it at the top level. Keep the helper
    permissive so a stale or provider-specific catalog shape leaves the model
    eligible rather than causing a routing failure.
    """
    if direction not in {"input", "output"}:
        raise ValueError(f"unsupported modality direction: {direction}")
    explicit = getattr(entry, f"{direction}_modalities", None)
    if explicit is not None:
        values = _capability_values(explicit)
        if values is not None:
            return values

    raw = getattr(entry, "raw", None)
    if not isinstance(raw, dict):
        return None
    sources = [raw]
    for key in ("architecture", "capabilities", "supports"):
        nested = raw.get(key)
        if isinstance(nested, dict) and nested not in sources:
            sources.append(nested)
        # Copilot/GHE nests a second level: capabilities.supports.vision.
        inner = nested.get("supports") if isinstance(nested, dict) else None
        if isinstance(inner, dict) and inner not in sources:
            sources.append(inner)
    field_name = f"{direction}_modalities"
    camel_field_name = f"{direction}Modalities"
    # ``modalities: {input: [...], output: [...]}`` is the shape OpenCode Go
    # and other multi-modal catalogs publish. It carries MIME types rather
    # than modality names, and the flat keys below never match it, so without
    # this read a route whose own catalog states ``image/jpeg`` stayed
    # "undeclared" and was held out of every image request.
    nested_modalities = _nested_modalities(raw, direction)
    if nested_modalities is not None:
        return nested_modalities
    for source in sources:
        # An explicit modality array is the most precise claim available,
        # so it wins over the coarser shapes below even when a payload
        # publishes several of them for the same model.
        for key in (field_name, camel_field_name):
            values = _modality_values(source.get(key))
            if values is not None:
                return values

        # Some catalogs only expose the compact form, e.g. text+image->text.
        modality = source.get("modality")
        if isinstance(modality, str) and "->" in modality:
            modality_part = modality.split("->", 1)[0 if direction == "input" else 1]
            values = frozenset(
                piece.strip().lower()
                for piece in modality_part.replace(",", "+").split("+")
                if piece.strip()
            )
            if values:
                return values

        # Ollama advertises a flat capability vocabulary instead of modality
        # arrays. ``vision`` is the only non-text input modality it publishes;
        # its chat models all emit text, so the output direction stays unknown
        # rather than becoming an explicit text-only claim.
        #
        # Only a row that actually declares a chat modality is read this way.
        # A capability list carrying none of ``completion``/``vision``/
        # ``tools``/``thinking`` (Ollama's ``["embedding"]`` and ``["decision"]``
        # rows) says nothing about input acceptance, so it stays unknown.
        if direction == "input":
            capabilities = _flat_capability_list(source)
            if capabilities and capabilities & _OLLAMA_CHAT_CAPABILITIES:
                return frozenset(
                    {"text"}
                    | {
                        modality_name
                        for capability, modality_name in _OLLAMA_CAPABILITY_INPUTS.items()
                        if capability in capabilities
                    }
                )

        # Copilot/GHE advertises vision as a boolean in
        # capabilities.supports.vision rather than a modality list. Only
        # image input is currently represented this way; there is no
        # equivalent output-side boolean, so this is input-direction only.
        if direction == "input" and source is not raw:
            key_map = (
                ("vision", "image"),
                ("audio", "audio"),
                ("video", "video"),
            )
            for bool_key, modality_name in key_map:
                if source.get(bool_key) is True:
                    return frozenset({"text", modality_name})
    return None


def advertised_input_modalities(entry: Any) -> frozenset[str] | None:
    """Return input modalities advertised by a catalog entry, if known."""
    return _advertised_modalities(entry, "input")


def advertised_output_modalities(entry: Any) -> frozenset[str] | None:
    """Return output modalities advertised by a catalog entry, if known."""
    return _advertised_modalities(entry, "output")


def advertised_tool_support(entry: Any) -> bool | None:
    """Return whether a catalog entry explicitly advertises tool support.

    ``None`` means unknown. An explicit ``supported_parameters`` list is
    authoritative: a model without ``tools`` in that list must not receive a
    tool-bearing request. This avoids sending requests to models that then
    fail with provider-router errors such as "no endpoints support tool use".
    """
    raw = getattr(entry, "raw", None)
    if not isinstance(raw, dict):
        return None

    sources = [raw]
    for key in ("capabilities", "architecture"):
        nested = raw.get(key)
        if isinstance(nested, dict):
            sources.append(nested)
            # Copilot/GHE: capabilities.supports.tool_calls carries the
            # tool-support boolean one level deeper than other catalogs.
            inner = nested.get("supports")
            if isinstance(inner, dict):
                sources.append(inner)
    boolean_keys = (
        "supports_tools",
        "supports_tool_use",
        "tool_support",
        "tool_use",
        "function_calling",
        "tool_calls",
    )
    parameter_keys = ("supported_parameters", "supportedParameters")
    tool_values = frozenset({
        "tools",
        "functions",
        "function_calling",
        "functioncalling",
        "tool_use",
        "tooluse",
    })

    for source in sources:
        for key in boolean_keys:
            value = source.get(key)
            if isinstance(value, bool):
                return value
        for key in parameter_keys:
            values = _capability_values(source.get(key))
            if values is not None:
                return bool(values & tool_values)

    # Ollama's flat capability vocabulary names the tool contract directly:
    # ``tools`` present means the model accepts function calls. Its absence is
    # not a denial — the local Ollama runtime omits ``tools`` from rows for
    # models that still return real tool calls (mlx-mac/qwen3.8-27b), so an
    # absent entry stays unknown rather than excluding the route.
    capabilities = _flat_capability_list(raw)
    if capabilities is not None and "tools" in capabilities:
        return True
    return None


@dataclass
class Catalog:
    """A snapshot of one provider's catalog."""

    provider: str
    fetched_at: float
    entries: list[CatalogEntry]
    error: str | None = None  # Set if the last refresh failed (cached state retained)


class CatalogError(Exception):
    """Raised when a catalog fetch fails."""


class CatalogClient:
    """Base class for catalog clients with TTL cache.

    Subclasses implement ``fetch(session)`` returning ``list[CatalogEntry]``.
    The base class handles the time-based cache invalidation; ``get()``
    returns the cached entries until TTL expires, then re-fetches.
    """

    provider: str = ""  # Subclasses set this to the tusker-gateway provider key
    ttl_secs: float = 3600.0  # Subclasses can override

    def __init__(self) -> None:
        self._entries: list[CatalogEntry] = []
        self._fetched_at: float = 0.0
        self._last_error: str | None = None
        self._last_refresh_status = "never"
        self._last_refresh_latency_ms: float | None = None
        self._last_refresh_error_class: str | None = None
        self._last_error_summary: str | None = None
        self._last_refresh_at: float | None = None
        self._lock = asyncio.Lock()
        # Subclasses can set ``api_key`` or ``api_key_env`` to inject
        # an Authorization: Bearer header into fetch requests. Set
        # explicitly via ``client.set_api_key(...)`` when wiring up
        # a registry — env-var lookup is the caller's responsibility.
        self._api_key: str | None = None
        self._token_source: Callable[[], Awaitable[str | None]] | None = None

    def set_api_key(self, api_key: str | None) -> None:
        """Inject an API key for catalog fetches. Pass None to clear."""
        self._api_key = api_key.strip() if isinstance(api_key, str) and api_key.strip() else None

    def set_token_source(
        self, source: Callable[[], Awaitable[str | None]] | None
    ) -> None:
        """Inject an async callable returning a per-refresh auth token.

        Used by Codex/Copilot catalogs whose endpoints require a
        short-lived OAuth bearer that the static ``set_api_key`` model
        can't represent. The callable is invoked from
        :meth:`_resolve_token`; a falsy return means the fetch has no
        bearer to send, which the subclass reports as a refresh failure
        instead of spending a request that can only be rejected. The
        cached catalog state is retained either way. Pass None to clear.
        """
        self._token_source = source

    async def _resolve_token(self) -> str | None:
        """Return the token to use for the next fetch, if any.

        Prefers the dynamic ``_token_source`` (OAuth rotator) and falls
        back to the static ``_api_key`` (long-lived bearer) so
        subclasses don't have to special-case either.
        """
        if self._token_source is not None:
            try:
                tok = await self._token_source()
            except Exception:
                tok = None
            if tok:
                return tok
        return self._api_key

    def _auth_headers(self, base: dict[str, str] | None = None) -> dict[str, str]:
        """Return headers dict including Authorization if an API key is set.
        Subclasses pass their default UA/accept dict; the Authorization
        header is layered on top when ``_api_key`` is configured.
        """
        h = dict(base) if base else {}
        if self._api_key:
            h["Authorization"] = f"Bearer {self._api_key}"
        return h

    async def get(self, session: aiohttp.ClientSession) -> list[CatalogEntry]:
        """Return cached entries, refreshing if expired."""
        if self._is_stale() or not self._entries:
            await self.refresh(session)
        return self._entries

    async def get_snapshot(self, session: aiohttp.ClientSession) -> Catalog:
        """Return a Catalog snapshot with fetched_at + entries + last error."""
        if self._is_stale() or not self._entries:
            await self.refresh(session)
        return Catalog(
            provider=self.provider,
            fetched_at=self._fetched_at,
            entries=list(self._entries),
            error=self._last_error,
        )

    def is_stale(self) -> bool:
        return self._is_stale()

    def _is_stale(self) -> bool:
        return (time.monotonic() - self._fetched_at) > self.ttl_secs

    async def refresh(self, session: aiohttp.ClientSession) -> None:
        """Re-fetch and replace cached entries. On error, retain last good state."""
        async with self._lock:
            started = time.monotonic()
            try:
                entries = await self.fetch(session)
                # Provider catalogs often omit modality metadata even when
                # their current model documentation is explicit. Enrich only
                # missing metadata; an explicit provider claim (including a
                # text-only claim) remains authoritative.
                for entry in entries:
                    if entry.input_modalities is None:
                        researched = researched_input_modalities(
                            entry.provider, entry.model
                        )
                        if researched is not None:
                            entry.input_modalities = researched
                self._entries = entries
                self._fetched_at = time.monotonic()
                self._last_error = None
                self._last_refresh_status = "ok"
                self._last_refresh_error_class = None
                self._last_error_summary = None
                self._last_refresh_latency_ms = round(
                    (time.monotonic() - started) * 1000, 1
                )
                self._last_refresh_at = time.time()
                logger.info(
                    "catalog refresh provider=%s status=ok entries=%d "
                    "elapsed_ms=%.1f auth=%s",
                    self.provider,
                    len(entries),
                    self._last_refresh_latency_ms,
                    self.auth_source,
                )
            except Exception as exc:
                # Retain last good state; just stamp the error.
                self._last_error = str(exc)
                self._last_refresh_status = "error"
                self._last_refresh_error_class = type(exc).__name__
                self._last_error_summary = _safe_catalog_error_summary(exc)
                self._last_refresh_latency_ms = round(
                    (time.monotonic() - started) * 1000, 1
                )
                self._last_refresh_at = time.time()
                logger.warning(
                    "catalog refresh provider=%s status=error "
                    "cached_entries=%d elapsed_ms=%.1f auth=%s "
                    "error_class=%s error=%s",
                    self.provider,
                    len(self._entries),
                    self._last_refresh_latency_ms,
                    self.auth_source,
                    self._last_refresh_error_class,
                    exc,
                )

    @property
    def auth_source(self) -> str:
        """Return a non-secret description of the configured auth source."""
        if self._token_source is not None:
            return "oauth"
        if self._api_key:
            return "api_key"
        return "none"

    def diagnostics(self) -> dict[str, Any]:
        """Return credential-safe refresh state for the authenticated status API."""
        endpoint = getattr(self, "endpoint", None) or getattr(self, "ENDPOINT", None)
        return {
            "provider": self.provider,
            "endpoint": str(endpoint) if endpoint else None,
            "auth_source": self.auth_source,
            "entries": len(self._entries),
            "stale": self._is_stale(),
            "last_refresh_status": self._last_refresh_status,
            "last_refresh_at": self._last_refresh_at,
            "last_refresh_latency_ms": self._last_refresh_latency_ms,
            "last_error": self._last_error_summary,
            "last_error_class": self._last_refresh_error_class,
        }

class CodexCatalog(CatalogClient):
    """Codex catalog from chatgpt.com/backend-api/codex/models."""

    provider = "openai-codex"
    ttl_secs = DEFAULT_TTLS["openai-codex"]

    ENDPOINT = "https://chatgpt.com/backend-api/codex/models?client_version=0.0.0"

    async def fetch(self, session: aiohttp.ClientSession) -> list[CatalogEntry]:
        # The Codex catalog requires a valid OAuth bearer. The token is
        # sourced from the same rotator the Codex chat path uses (see
        # codex_auth_headers / CodexAuthenticator); the Cloudflare bypass
        # header set is identical so the two paths can't drift.
        from tusker_gateway.auth_strategies import codex_auth_headers
        token = await self._resolve_token()
        if not token:
            # A tokenless request can only come back 401, which the refresh
            # path records as an upstream auth failure; the actual condition
            # is an empty or still-loading credential pool. Cached entries
            # are retained, as with any other catalog error.
            raise CatalogError("codex credential unavailable")
        headers = codex_auth_headers(token)
        headers["accept"] = "application/json"
        async with session.get(self.ENDPOINT, headers=headers) as resp:
            if resp.status != 200:
                raise CatalogError(f"codex models HTTP {resp.status}")
            data = await resp.json()
        models = data.get("models", []) if isinstance(data, dict) else []
        out: list[CatalogEntry] = []
        for m in models:
            if not isinstance(m, dict):
                continue
            slug = m.get("slug") or m.get("id") or m.get("name")
            if not isinstance(slug, str) or not slug.strip():
                continue
            visibility = (m.get("visibility") or "").strip().lower()
            if visibility in {"hide", "hidden"}:
                continue
            out.append(CatalogEntry(
                provider="openai-codex",
                model=slug.strip(),
                raw=m,
                context_window=extract_codex_context_window(m),
            ))
        return out


# ---------------------------------------------------------------------------
# GitHub Copilot
# ---------------------------------------------------------------------------


class CopilotCatalog(CatalogClient):
    """GitHub Copilot catalog from a Copilot models endpoint.

    Public Copilot lives at ``https://api.githubcopilot.com/models``;
    GHE.com Copilot (with data residency) serves inference and model
    listing from ``copilot-api.<org>.ghe.com``. Each instance is bound
    to a single provider key and its own endpoint so the public and
    enterprise catalogs stay distinct (different host, headers, token).
    """

    ttl_secs = DEFAULT_TTLS["github-copilot"]

    def __init__(
        self,
        *,
        provider: str,
        endpoint_base: str = "https://api.githubcopilot.com",
        endpoint: str = "https://api.githubcopilot.com/models",
    ) -> None:
        super().__init__()
        self.provider = provider
        self.endpoint_base = endpoint_base.rstrip("/")
        self.endpoint = endpoint
        # One instance per provider key; each serves only its own key.
        self.provider_keys = (provider,)

    async def fetch(self, session: aiohttp.ClientSession) -> list[CatalogEntry]:
        # The Copilot catalog requires a valid Copilot API bearer.
        # On GHE hosts (``copilot-api.``) the raw OAuth token is used
        # directly — GHE bypasses the ``copilot_internal/v2/token``
        # exchange entirely (hermes-agent issue #11442). On the public
        # host the raw token is exchanged for a short-lived API token.
        from tusker_gateway.copilot_exchange import (
            copilot_request_headers,
            exchange_copilot_token,
        )
        headers = {
            "User-Agent": "tusker-gateway/1.0 (catalog-refresh)",
            "accept": "application/json",
        }
        raw_token = await self._resolve_token()
        is_ghe = "copilot-api." in self.endpoint_base.lower()
        if raw_token:
            if is_ghe:
                headers["Authorization"] = f"Bearer {raw_token}"
            else:
                try:
                    api_token, _ = await exchange_copilot_token(
                        raw_token, base_url=self.endpoint_base, http=session
                    )
                    headers["Authorization"] = f"Bearer {api_token}"
                except ValueError:
                    # Exchange failed; fall back to the raw token. Some
                    # setups accept it directly and we'd rather log a
                    # downstream 401 than crash the refresh loop.
                    headers["Authorization"] = f"Bearer {raw_token}"
            headers.update(
                copilot_request_headers(
                    base_url=self.endpoint_base,
                    is_vision=False,
                )
            )
        async with session.get(self.endpoint, headers=headers) as resp:
            if resp.status != 200:
                raise CatalogError(f"copilot models HTTP {resp.status}")
            data = await resp.json()
        models = data.get("data", []) if isinstance(data, dict) else data
        out: list[CatalogEntry] = []
        for m in models:
            if not isinstance(m, dict):
                continue
            slug = m.get("id") or m.get("name")
            if not isinstance(slug, str) or not slug.strip():
                continue
            slug = slug.strip()
            out.append(CatalogEntry(
                provider=self.provider,
                model=slug,
                raw=m,
                context_window=extract_published_context_window(m),
            ))
        return out


# ---------------------------------------------------------------------------
# OpenRouter
# ---------------------------------------------------------------------------


class OpenRouterCatalog(CatalogClient):
    """OpenRouter catalog from openrouter.ai/api/v1/models."""

    provider = "openrouter"
    ttl_secs = DEFAULT_TTLS["openrouter"]

    ENDPOINT = "https://openrouter.ai/api/v1/models"

    async def fetch(self, session: aiohttp.ClientSession) -> list[CatalogEntry]:
        headers = self._auth_headers({
            "User-Agent": "tusker-gateway/1.0 (catalog-refresh)",
            "accept": "application/json",
        })
        async with session.get(self.ENDPOINT, headers=headers) as resp:
            if resp.status != 200:
                raise CatalogError(f"openrouter models HTTP {resp.status}")
            data = await resp.json()
        models = data.get("data", []) if isinstance(data, dict) else data
        out: list[CatalogEntry] = []
        for m in models:
            if not isinstance(m, dict):
                continue
            slug = m.get("id") or m.get("name")
            if not isinstance(slug, str) or not slug.strip():
                continue
            prompt_cost, completion_cost = _extract_openrouter_pricing(m)
            out.append(CatalogEntry(
                provider="openrouter",
                model=slug.strip(),
                raw=m,
                cost_input=prompt_cost,
                cost_output=completion_cost,
                context_window=extract_published_context_window(m),
            ))
        return out


# ---------------------------------------------------------------------------
class ProviderModelsCatalog(CatalogClient):
    """Authenticated catalog for providers exposing an OpenAI-style list.

    A number of providers implement ``GET /models`` but do not need a
    bespoke catalog parser. The endpoint is configured on the normalized
    provider registry so custom providers can opt in without code changes.
    """

    def __init__(
        self,
        *,
        provider: str,
        endpoint: str,
        ttl_secs: float = 3600.0,
        default_input_modalities: frozenset[str] | None = None,
        default_output_modalities: frozenset[str] | None = None,
        pricing_overrides: dict[str, tuple[float, float]] | None = None,
        model_allowlist: Iterable[str] | None = None,
        free_only: bool = False,
    ) -> None:
        super().__init__()
        self.provider = provider
        self.endpoint = endpoint
        self.ttl_secs = ttl_secs
        self.default_input_modalities = default_input_modalities
        self.default_output_modalities = default_output_modalities
        self.model_allowlist = frozenset(
            str(model).strip() for model in (model_allowlist or ()) if str(model).strip()
        )
        # Slug → (cost_input, cost_output) per 1M tokens for providers whose
        # model list carries no pricing (e.g. Ollama Cloud). Only fills
        # entries the payload itself doesn't price.
        self.pricing_overrides = pricing_overrides
        # Keep only zero-priced rows when set. Kilo's gateway lists paid
        # routers alongside free models and marks its sign-in-only routers
        # with pricing "-1", so a plain falsy cost check would admit routes
        # an anonymous request cannot serve.
        self.free_only = bool(free_only)

    async def fetch(self, session: aiohttp.ClientSession) -> list[CatalogEntry]:
        headers = {
            "User-Agent": "tusker-gateway/1.0 (catalog-refresh)",
            "accept": "application/json",
        }
        token = await self._resolve_token()
        if token:
            headers["Authorization"] = f"Bearer {token}"
        async with session.get(self.endpoint, headers=headers) as resp:
            if resp.status != 200:
                raise CatalogError(f"{self.provider} models HTTP {resp.status}")
            data = await resp.json()

        rows: list[tuple[str | None, Any]] = []
        if isinstance(data, list):
            rows = [(None, row) for row in data]
        elif isinstance(data, dict):
            # Providers may publish several model lists in one payload. Ollama
            # Cloud returns a sparse OpenAI-style ``data`` list plus a
            # ``models`` list carrying the same slugs alongside capability
            # metadata (``input_modalities``, ``visibility``). Reading only the
            # first key present would discard every capability claim, so pick
            # the first collection that actually advertises capabilities.
            collections = [
                data[key]
                for key in ("data", "models", "items")
                if isinstance(data.get(key), (list, dict))
            ]
            collection: Any = next(
                (
                    candidate
                    for candidate in collections
                    if advertises_capability_metadata(candidate)
                ),
                collections[0] if collections else None,
            )
            if isinstance(collection, list):
                rows = [(None, row) for row in collection]
            elif isinstance(collection, dict):
                rows = [(str(name), row) for name, row in collection.items()]

        out: list[CatalogEntry] = []
        for fallback_name, row in rows:
            if isinstance(row, str):
                slug = row.strip()
                raw: dict[str, Any] = {"id": slug}
            elif isinstance(row, dict):
                raw = row
                slug = next(
                    (
                        row.get(key)
                        for key in ("id", "slug", "model", "name", "model_name")
                        if isinstance(row.get(key), str) and row.get(key).strip()
                    ),
                    fallback_name,
                )
                slug = slug.strip() if isinstance(slug, str) else ""
            else:
                continue
            if not slug:
                continue
            if not _row_is_served(raw):
                # The richer collection also lists models the provider itself
                # marks hidden or excluded from the API (Ollama Cloud's
                # ``visibility: "hide"`` / ``supported_in_api: false``). They
                # are discovery metadata, not usable routes.
                continue
            if self.model_allowlist and slug not in self.model_allowlist:
                continue
            cost_input, cost_output = _extract_catalog_pricing(raw)
            if cost_input is None and cost_output is None and self.pricing_overrides:
                pricing = self.pricing_overrides.get(slug)
                if pricing is not None:
                    cost_input, cost_output = pricing
            if self.free_only and (cost_input != 0.0 or cost_output != 0.0):
                continue
            entry = CatalogEntry(
                provider=self.provider,
                model=slug,
                raw=raw,
                cost_input=cost_input,
                cost_output=cost_output,
                context_window=extract_published_context_window(raw),
            )
            if (
                entry.input_modalities is None
                and self.default_input_modalities is not None
                and advertised_input_modalities(entry) is None
            ):
                entry.input_modalities = self.default_input_modalities
            if (
                entry.output_modalities is None
                and self.default_output_modalities is not None
                and advertised_output_modalities(entry) is None
            ):
                entry.output_modalities = self.default_output_modalities
            out.append(entry)
        return out


# ---------------------------------------------------------------------------


class OpenCodeGoCatalog(CatalogClient):
    """Authenticated OpenCode Go model catalog."""

    provider = "opencode-go"
    ttl_secs = DEFAULT_TTLS["opencode-go"]
    ENDPOINT = "https://opencode.ai/inference/go/v1/models"
    OPENCODE_GO_CATALOG_SESSION = "tusker-catalog-opencode-go"

    async def fetch(self, session: aiohttp.ClientSession) -> list[CatalogEntry]:
        headers = self._auth_headers({
            "User-Agent": "tusker-gateway/1.0 (catalog-refresh)",
            "accept": "application/json",
            "x-opencode-session": self.OPENCODE_GO_CATALOG_SESSION,
        })
        async with session.get(self.ENDPOINT, headers=headers) as resp:
            if resp.status != 200:
                raise CatalogError(f"opencode {self.provider} HTTP {resp.status}")
            data = await resp.json()
        models = data.get("data", []) if isinstance(data, dict) else data
        return [
            CatalogEntry(
                provider=self.provider,
                model=slug.strip(),
                raw=model,
                context_window=extract_published_context_window(model),
            )
            for model in models
            if isinstance(model, dict)
            for slug in [model.get("id") or model.get("name")]
            if isinstance(slug, str) and slug.strip()
        ]

# ---------------------------------------------------------------------------
# OpenCode CLI (free models served through the local CLI adapter)
# ---------------------------------------------------------------------------


class OpenCodeCLICatalog(CatalogClient):
    """Free OpenCode models routable through the local ``opencode`` CLI.

    The gateway's HTTP zen route is gated by OpenCode's free tier
    (403 FreeTierError), but the pinned CLI passes that gate with the
    same key. ``opencode models`` lists exactly what the CLI can
    route: its ``opencode/`` namespace is the free Zen set, while
    paid Go-subscription models live in the separate ``opencode-go/``
    namespace the gateway already serves over HTTP. The CLI list is
    therefore the authoritative eligibility source for this route --
    the key-filtered HTTP catalog omits CLI-only free models, so it
    cannot act as an intersection filter.

    ``opencode models`` reports model names only: it does not say which
    models accept images. The CLI can materialize a base64 image block into a
    ``run --file`` attachment, but passing the file does not prove the model
    can see it (text-only free models answer HTTP 200 with a refusal). Entries
    therefore leave input modalities unknown; image admission requires a
    current passing modality probe. Any failure raises so the base class keeps
    the last-good snapshot; an empty list is treated as a glitch, not as every
    free model being retired at once.
    """

    provider = "opencode-cli"
    ttl_secs = DEFAULT_TTLS["opencode-cli"]

    NAMESPACE = "opencode/"
    timeout_secs = 30.0

    async def fetch(self, session: aiohttp.ClientSession) -> list[CatalogEntry]:
        del session  # subprocess-backed catalog; no HTTP involved
        executable = shutil.which(
            os.environ.get("TUSKER_OPENCODE_CLI_PATH") or "opencode"
        )
        if not executable:
            raise CatalogError("opencode CLI is not installed in this runtime")
        try:
            proc = await asyncio.create_subprocess_exec(
                executable,
                "models",
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.DEVNULL,
            )
        except OSError as exc:
            raise CatalogError(f"could not run '{executable} models': {exc}") from exc
        try:
            stdout, _ = await asyncio.wait_for(
                proc.communicate(), timeout=self.timeout_secs
            )
        except asyncio.TimeoutError:
            proc.kill()
            await proc.wait()
            raise CatalogError(
                f"'{executable} models' timed out after {self.timeout_secs:.0f}s"
            ) from None
        if proc.returncode != 0:
            raise CatalogError(
                f"'{executable} models' exited with code {proc.returncode}"
            )
        entries: list[CatalogEntry] = []
        for line in stdout.decode("utf-8", errors="replace").splitlines():
            name = line.strip()
            if not name.startswith(self.NAMESPACE):
                continue
            model = name[len(self.NAMESPACE) :].strip()
            if not model:
                continue
            raw = {"source": "opencode models"}
            entries.append(
                CatalogEntry(
                    provider=self.provider,
                    model=model,
                    raw=raw,
                    context_window=extract_published_context_window(raw),
                    input_modalities=None,
                    output_modalities=frozenset({"text"}),
                )
            )
        if not entries:
            raise CatalogError("'opencode models' listed no opencode/ models")
        return entries



# ---------------------------------------------------------------------------
# Xiaomi MiMo Token Plan
# ---------------------------------------------------------------------------


class XiaomiCatalog(CatalogClient):
    """Authenticated Xiaomi Token Plan chat-model catalog.

    Xiaomi's OpenAI-compatible model rows do not carry modality or pricing
    metadata, so the proven chat models are enriched here. Speech-only ASR
    and TTS variants are excluded from chat pool discovery.
    """

    provider = "xiaomi"
    ttl_secs = DEFAULT_TTLS["xiaomi"]

    ENDPOINT = "https://token-plan-sgp.xiaomimimo.com/v1/models"

    # Per-million-token USD pricing and input support verified for the current
    # Token Plan chat models. These values let pool policy apply the same
    # pricing-based heavyweight classification used for other catalogs.
    MODEL_METADATA: dict[str, tuple[frozenset[str], float, float]] = {
        "mimo-v2.5": (frozenset({"text", "image"}), 0.14, 0.28),
        "mimo-v2.5-pro": (frozenset({"text"}), 0.435, 0.87),
    }

    async def fetch(self, session: aiohttp.ClientSession) -> list[CatalogEntry]:
        headers = self._auth_headers({
            "User-Agent": "tusker-gateway/1.0 (catalog-refresh)",
            "accept": "application/json",
        })
        async with session.get(self.ENDPOINT, headers=headers) as resp:
            if resp.status != 200:
                raise CatalogError(f"xiaomi models HTTP {resp.status}")
            data = await resp.json()

        models = data.get("data", []) if isinstance(data, dict) else data
        out: list[CatalogEntry] = []
        if not isinstance(models, list):
            return out
        for row in models:
            if not isinstance(row, dict):
                continue
            model = row.get("id") or row.get("name")
            if not isinstance(model, str) or not model.strip():
                continue
            model = model.strip()
            normalized = model.lower()
            if normalized.endswith("-asr") or "-tts" in normalized:
                continue
            metadata = self.MODEL_METADATA.get(normalized)
            if metadata is None:
                # The endpoint mixes chat and speech products without a
                # modality field; only emit models proven to be chat-capable.
                continue
            out.append(CatalogEntry(
                provider=self.provider,
                model=model,
                raw=row,
                context_window=extract_published_context_window(row),
                cost_input=metadata[1],
                cost_output=metadata[2],
                input_modalities=metadata[0],
            ))
        return out


class WorkersAICatalog(CatalogClient):
    """Cloudflare Workers AI catalog via GET /ai/models/search.

    The search endpoint returns Cloudflare's native envelope
    (``{"success": ..., "result": [...]}``) instead of an OpenAI-style
    ``data`` list, and rows identify the model with ``name`` (``id`` is an
    internal UUID). Only ``Text Generation`` rows are advertised: the
    account also exposes image/speech/embedding tasks that the
    OpenAI-compatible chat passthrough does not serve.
    """

    provider = "workers-ai"
    ttl_secs = 3600.0

    # Cloudflare's model-search response does not currently expose the
    # vision/function-calling flags needed by the gateway's conservative pool
    # filter. Keep this small, source-backed overlay for models whose official
    # catalog pages explicitly document the capability. The route still goes
    # through the normal live modality/tool qualification and cooldown gates.
    RESEARCHED_INPUT_MODALITIES: dict[str, frozenset[str]] = {
        "@cf/meta/llama-4-scout-17b-16e-instruct": frozenset({"text", "image"}),
        "@cf/meta/llama-3.2-11b-vision-instruct": frozenset({"text", "image"}),
        "@cf/google/gemma-4-26b-a4b-it": frozenset({"text", "image"}),
        "@cf/moonshotai/kimi-k2.6": frozenset({"text", "image"}),
        "@cf/moonshotai/kimi-k2.7-code": frozenset({"text", "image"}),
        "@cf/qwen/qwen3.8-27b": frozenset({"text", "image"}),
    }

    def __init__(self) -> None:
        super().__init__()
        from tusker_gateway.config import expand_env_placeholders
        self.endpoint = expand_env_placeholders(
            "https://api.cloudflare.com/client/v4/accounts/{CF_ACCOUNT_ID}"
            "/ai/models/search?per_page=1000"
        )

    async def fetch(self, session: aiohttp.ClientSession) -> list[CatalogEntry]:
        headers = self._auth_headers({
            "User-Agent": "tusker-gateway/1.0 (catalog-refresh)",
            "accept": "application/json",
        })
        async with session.get(self.endpoint, headers=headers) as resp:
            if resp.status != 200:
                raise CatalogError(f"workers-ai models HTTP {resp.status}")
            data = await resp.json()

        models = data.get("result", []) if isinstance(data, dict) else data
        out: list[CatalogEntry] = []
        if not isinstance(models, list):
            return out
        for row in models:
            if not isinstance(row, dict):
                continue
            if not isinstance(row.get("task"), dict):
                continue
            if str(row["task"].get("name", "")).strip().lower() != "text generation":
                continue
            model = row.get("name")
            if not isinstance(model, str) or not model.strip():
                continue
            model = model.strip()
            # The Workers model-search API exposes capability flags in a
            # ``properties`` array rather than the architecture/capabilities
            # shapes handled by the generic catalog parser. Normalize the
            # documented flags so pool selection can enforce them.
            raw = dict(row)
            capabilities: dict[str, Any] = {}
            properties = row.get("properties")
            if isinstance(properties, list):
                for prop in properties:
                    if not isinstance(prop, dict):
                        continue
                    property_id = str(prop.get("property_id", "")).strip().lower()
                    value = prop.get("value")
                    enabled = value is True or str(value).strip().lower() == "true"
                    if property_id == "vision" and enabled:
                        capabilities["input_modalities"] = ["text", "image"]
                    elif property_id == "function_calling" and enabled:
                        capabilities["function_calling"] = True
            if capabilities:
                raw["capabilities"] = capabilities
            input_modalities = (
                self.RESEARCHED_INPUT_MODALITIES.get(model.lower())
                or advertised_input_modalities(CatalogEntry(
                    provider=self.provider,
                    model=model,
                    raw=raw,
                ))
            )
            out.append(CatalogEntry(
                provider=self.provider,
                model=model,
                raw=raw,
                context_window=extract_published_context_window(raw),
                input_modalities=input_modalities,
            ))
        return out


# ---------------------------------------------------------------------------
# models.dev (pricing DB)
# ---------------------------------------------------------------------------


class ModelsDevCatalog(CatalogClient):
    """models.dev pricing DB. Doesn't directly provide models for any
    provider — it provides pricing metadata keyed by ``provider/model``.

    Used to fill in ``cost_input`` / ``cost_output`` on CatalogEntry so
    the heavyweight classifier can do pricing-based detection.
    """

    provider = "models.dev"
    ttl_secs = DEFAULT_TTLS["models.dev"]

    ENDPOINT = "https://models.dev/api.json"

    async def fetch(self, session: aiohttp.ClientSession) -> list[CatalogEntry]:
        headers = {
            "User-Agent": "tusker-gateway/1.0 (catalog-refresh)",
            "accept": "application/json",
        }
        async with session.get(self.ENDPOINT, headers=headers) as resp:
            if resp.status != 200:
                raise CatalogError(f"models.dev api HTTP {resp.status}")
            data = await resp.json()
        # models.dev schema: { "<provider>": { "models": { "<model>": { ... } } } }
        out: list[CatalogEntry] = []
        if not isinstance(data, dict):
            return out
        for provider, info in data.items():
            if not isinstance(info, dict):
                continue
            models = info.get("models", {})
            if not isinstance(models, dict):
                continue
            for model_name, model_info in models.items():
                if not isinstance(model_info, dict):
                    continue
                cost_input, cost_output = _extract_pricing(model_info)
                out.append(CatalogEntry(
                    provider=str(provider),
                    model=str(model_name),
                    raw=model_info,
                    cost_input=cost_input,
                    cost_output=cost_output,
                    context_window=extract_published_context_window(model_info),
                ))
        return out


def _extract_pricing(model_info: dict[str, Any]) -> tuple[float | None, float | None]:
    """Extract (cost_input, cost_output) per 1M tokens from a models.dev entry.

    The schema uses nested keys like ``cost.input`` / ``cost.output`` with
    string values that include the unit (e.g. "0.5 / 1M tokens").
    """
    cost = model_info.get("cost")
    if not isinstance(cost, dict):
        return None, None
    return (
        _parse_cost_field(cost.get("input")),
        _parse_cost_field(cost.get("output")),
    )

def _extract_openrouter_pricing(model_info: dict[str, Any]) -> tuple[float | None, float | None]:
    """Extract (cost_input, cost_output) per 1M tokens from an OpenRouter entry.

    OpenRouter schema: ``{"pricing": {"prompt": "0", "completion": "0"}}``
    where the values are per-token dollar strings (e.g. "0.000003" ==
    $3 per 1M tokens). ``"0"`` is the explicit free-tier signal.
    """
    pricing = model_info.get("pricing")
    if not isinstance(pricing, dict):
        return None, None
    return (
        _parse_cost_field(pricing.get("prompt")),
        _parse_cost_field(pricing.get("completion")),
    )


def _extract_catalog_pricing(model_info: dict[str, Any]) -> tuple[float | None, float | None]:
    """Extract pricing from common provider catalog shapes."""
    prompt_cost, completion_cost = _extract_openrouter_pricing(model_info)
    if prompt_cost is not None or completion_cost is not None:
        return prompt_cost, completion_cost
    cost = model_info.get("cost")
    if not isinstance(cost, dict):
        cost = model_info.get("pricing")
    if not isinstance(cost, dict):
        return None, None
    return (
        _parse_cost_field(cost.get("input", cost.get("prompt"))),
        _parse_cost_field(cost.get("output", cost.get("completion"))),
    )


def _to_positive_int(value: Any) -> int | None:
    try:
        n = int(value)
    except (TypeError, ValueError):
        return None
    return n if n > 0 else None


def extract_published_context_window(model_info: dict[str, Any]) -> int | None:
    """Return a published context window from common catalog/model shapes."""
    if not isinstance(model_info, dict):
        return None
    for key in (
        "context_length",
        "context_window",
        "max_context_length",
        "max_model_len",
        "max_input_tokens",
        "inputTokenLimit",
    ):
        value = _to_positive_int(model_info.get(key))
        if value is not None:
            return value
    top = model_info.get("top_provider")
    if isinstance(top, dict):
        value = _to_positive_int(top.get("context_length"))
        if value is not None:
            return value
    limit = model_info.get("limit")
    if isinstance(limit, dict):
        for key in ("context", "input"):
            value = _to_positive_int(limit.get(key))
            if value is not None:
                return value
    info = model_info.get("info")
    if isinstance(info, dict):
        for key in ("context_length", "context_window", "max_context_length"):
            value = _to_positive_int(info.get(key))
            if value is not None:
                return value
    return None


def extract_codex_context_window(model_info: dict[str, Any]) -> int | None:
    """Return the Codex catalog's advertised maximum context window.

    The Codex model catalog publishes two different numbers per model:
    ``context_window`` is the default window Codex starts a session with,
    and ``max_context_window`` is the advertised ceiling for that account.
    A live capture of ``chatgpt.com/backend-api/codex/models`` (2026-12-02)
    shows every Codex slug — including ``gpt-5.6-luna`` — publishing
    ``context_window: 272000`` alongside ``max_context_window: 872000``.

    Reading only ``context_window`` made the gateway treat a 272K-token
    default as the model's ceiling, so a 272,699-token prompt was filtered
    out of the privacy pool on ``openai-codex/gpt-5.6-luna``. The gateway
    now uses the advertised maximum for admission; upstream acceptance of a
    particular request is still separately subject to provider capacity and
    request-specific limits.

    The advertised maximum is read from every catalog refresh rather than
    hardcoded, so an originator- or account-specific cap that upstream lowers
    still wins.
    """
    if not isinstance(model_info, dict):
        return None
    ceiling = _to_positive_int(model_info.get("max_context_window"))
    if ceiling is not None:
        return ceiling
    return extract_published_context_window(model_info)

def is_free_openrouter_model(model_info: dict[str, Any]) -> bool:
    """Return whether OpenRouter explicitly prices both token directions at zero."""
    prompt_cost, completion_cost = _extract_openrouter_pricing(model_info)
    return prompt_cost == 0.0 and completion_cost == 0.0

def _parse_cost_field(value: Any) -> float | None:
    """Parse a models.dev cost field like '0.5 / 1M tokens' or 0.5."""
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        # Strip everything after a slash ("/") and parse the leading number.
        head = value.split("/", 1)[0].strip()
        try:
            return float(head)
        except ValueError:
            return None
    return None


# ---------------------------------------------------------------------------
# Registry — orchestrates all clients
# ---------------------------------------------------------------------------


class CatalogRegistry:
    """Holds one client per provider and exposes catalog snapshots."""

    def __init__(
        self,
        clients: dict[str, CatalogClient] | None = None,
        model_capability_db: Any | None = None,
        disabled_providers: Iterable[str] | None = None,
    ) -> None:
        self.disabled_providers = _normalize_provider_names(disabled_providers)
        self._clients: dict[str, CatalogClient] = {
            str(provider).strip().lower().replace("_", "-"): client
            for provider, client in (clients or {}).items()
            if str(provider).strip().lower().replace("_", "-")
            not in self.disabled_providers
        }
        self._models_dev: ModelsDevCatalog | None = None
        self.model_capability_db = model_capability_db
        # Inject models.dev lookup into the other clients via attribute.
        for c in self._clients.values():
            c._pricing_lookup = self._pricing_lookup  # type: ignore[attr-defined]

    def register(self, provider: str, client: CatalogClient) -> None:
        normalized_provider = str(provider).strip().lower().replace("_", "-")
        if normalized_provider in self.disabled_providers:
            return
        self._clients[normalized_provider] = client
        client._pricing_lookup = self._pricing_lookup  # type: ignore[attr-defined]
        if isinstance(client, ModelsDevCatalog):
            self._models_dev = client

    def _pricing_lookup(self, provider: str, model: str) -> tuple[float | None, float | None]:
        """Best-effort pricing lookup from the models.dev catalog cache."""
        if self._models_dev is None:
            return None, None
        for entry in self._models_dev._entries:
            if entry.provider == provider and entry.model == model:
                return entry.cost_input, entry.cost_output
        return None, None

    def providers(self) -> tuple[str, ...]:
        """Return registered provider keys in stable insertion order."""
        return tuple(self._clients)

    def _bare_name_price_index(self) -> dict[str, tuple[float, float]]:
        """Median models.dev price per bare model name across all providers.

        Keyed by the lowercased final path segment so ``Qwen/Qwen4-Max`` and
        ``qwen/qwen4-max`` collide. The median is used deliberately: a
        single reseller listing a model at 10x the going rate must not
        classify a cheap model as heavyweight (the maximum over-classified
        63 model names, including ``gpt-5.6-luna`` at $1/$6 against a
        $0.2/$1.2 median), while a model priced consistently at the top of
        the range still resolves as heavyweight.
        """
        samples: dict[str, list[tuple[float, float]]] = {}
        if self._models_dev is None:
            return {}
        for entry in self._models_dev._entries:
            if entry.cost_input is None or entry.cost_output is None:
                continue
            key = entry.model.rsplit("/", 1)[-1].strip().lower()
            if not key:
                continue
            samples.setdefault(key, []).append(
                (entry.cost_input, entry.cost_output)
            )
        index: dict[str, tuple[float, float]] = {}
        for key, values in samples.items():
            index[key] = (
                statistics.median([v[0] for v in values]),
                statistics.median([v[1] for v in values]),
            )
        return index

    def _enrich_pricing(self) -> None:
        """Fill provider catalog prices from models.dev when available.

        An exact (provider, model) match wins. Otherwise the bare model name
        is matched across providers so routes a gateway catalog leaves
        unpriced (Command Code omits several) are still classified.
        """
        bare_index: dict[str, tuple[float, float]] | None = None
        for client in self._clients.values():
            if isinstance(client, ModelsDevCatalog):
                continue
            for entry in client._entries:
                if entry.cost_input is not None and entry.cost_output is not None:
                    continue
                cost_input, cost_output = self._pricing_lookup(
                    entry.provider, entry.model
                )
                if cost_input is None or cost_output is None:
                    if bare_index is None:
                        bare_index = self._bare_name_price_index()
                    fallback = bare_index.get(
                        entry.model.rsplit("/", 1)[-1].strip().lower()
                    )
                    if fallback is not None:
                        if cost_input is None:
                            cost_input = fallback[0]
                        if cost_output is None:
                            cost_output = fallback[1]
                if entry.cost_input is None:
                    entry.cost_input = cost_input
                if entry.cost_output is None:
                    entry.cost_output = cost_output

    def _record_catalog_capabilities(self) -> None:
        """Persist explicit catalog modality claims without calling models."""
        if self.model_capability_db is None:
            return
        from tusker_gateway.model_capability import MODEL_CAPABILITY_PROBE_VERSION

        for client in self._clients.values():
            for entry in client._entries:
                for direction, modalities in (
                    ("input", advertised_input_modalities(entry)),
                    ("output", advertised_output_modalities(entry)),
                ):
                    if not modalities:
                        continue
                    for modality in modalities:
                        if modality not in {"text", "image", "audio", "video"}:
                            continue
                        self.model_capability_db.record(
                            provider=entry.provider,
                            model=entry.model,
                            capability=f"{direction}_{modality}",
                            status="advertised",
                            source="catalog",
                            probe_version=MODEL_CAPABILITY_PROBE_VERSION,
                        )

    async def refresh_all(self, session: aiohttp.ClientSession) -> None:
        """Refresh every client concurrently."""
        results = await asyncio.gather(
            *(c.refresh(session) for c in self._clients.values()),
            return_exceptions=True,
        )
        for client, res in zip(self._clients.values(), results):
            if isinstance(res, Exception):
                logger.warning("%s catalog refresh raised: %s", client.provider, res)
        # Both passes can touch thousands of catalog rows (models.dev alone
        # commonly contains several thousand). Keep that synchronous work
        # off aiohttp's event loop so /health and /ready remain responsive
        # while the background catalog task updates its snapshot.
        await asyncio.to_thread(self._postprocess_refresh)

    def _postprocess_refresh(self) -> None:
        """Enrich and persist a completed catalog snapshot off-loop."""
        self._enrich_pricing()
        self._record_catalog_capabilities()
        self._publish_context_windows()

    def _publish_context_windows(self) -> None:
        """Publish catalog-advertised context windows for routing/clamping."""
        try:
            from tusker_gateway import context_limits
        except Exception:
            logger.debug("context window publish unavailable", exc_info=True)
            return
        windows: dict[tuple[str, str], int] = {}
        for client in self._clients.values():
            for entry in getattr(client, "_entries", []) or []:
                window = getattr(entry, "context_window", None)
                if window is None and isinstance(getattr(entry, "raw", None), dict):
                    window = extract_published_context_window(entry.raw)
                if isinstance(window, int) and window > 0:
                    windows[(entry.provider, entry.model)] = window
        if windows:
            context_limits.update_published_context_windows(windows)

    def get_client(self, provider: str) -> CatalogClient | None:
        return self._clients.get(provider)

    async def catalog_for(
        self,
        provider: str,
        session: aiohttp.ClientSession,
    ) -> Catalog | None:
        """Return the catalog snapshot for a provider, or None if no client."""
        client = self._clients.get(provider)
        if client is None:
            return None
        return await client.get_snapshot(session)

    def known_models(self, provider: str) -> set[str] | None:
        """Return set of model slugs known to the catalog for the provider.

        Returns None if no client is registered (catalog doesn't cover this
        provider) so callers can distinguish "unknown provider" from "empty
        catalog".
        """
        client = self._clients.get(provider)
        if client is None:
            return None
        return {e.model for e in client._entries}

    def entries_for(self, provider: str) -> list[CatalogEntry] | None:
        """Return the cached CatalogEntry list for ``provider``.

        Like ``known_models`` but returns the full entries (with
        cost_input/cost_output populated). Returns None when the
        provider has no catalog client, so callers can distinguish
        "unknown provider" from "empty catalog".
        """
        client = self._clients.get(provider)
        if client is None:
            return None
        return list(client._entries)

    def diagnostics(self) -> dict[str, dict[str, Any]]:
        """Return credential-safe refresh state for every registered catalog."""
        diagnostics = {
            provider: client.diagnostics()
            for provider, client in self._clients.items()
        }
        for provider in sorted(self.disabled_providers):
            diagnostics.setdefault(
                provider,
                {
                    "provider": provider,
                    "endpoint": None,
                    "auth_source": "disabled",
                    "entries": 0,
                    "stale": False,
                    "last_refresh_status": "disabled",
                    "last_refresh_at": None,
                    "last_refresh_latency_ms": None,
                    "last_error": "disabled_by_config",
                    "last_error_class": None,
                },
            )
        return diagnostics

    @classmethod
    def default(
        cls,
        provider_registry: dict[str, Any] | None = None,
        model_capability_db: Any | None = None,
        disabled_providers: Iterable[str] | None = None,
    ) -> "CatalogRegistry":
        """Build catalogs for every configured provider with a model endpoint.

        Provider-specific clients handle non-standard authentication or
        response shapes. Other providers use their configured native
        ``models_path`` and the generic OpenAI-compatible parser.
        """
        if provider_registry is None:
            from tusker_gateway.config import DEFAULT_PROVIDER_REGISTRY

            provider_registry = DEFAULT_PROVIDER_REGISTRY
        if disabled_providers is None:
            disabled_providers = os.environ.get(
                "TUSKER_CATALOG_DISABLED_PROVIDERS", ""
            ).split(",")
        reg = cls(
            model_capability_db=model_capability_db,
            disabled_providers=disabled_providers,
        )
        if "openai-codex" in provider_registry:
            reg.register("openai-codex", CodexCatalog())
        if "github-copilot" in provider_registry:
            reg.register("github-copilot", CopilotCatalog(provider="github-copilot"))
        if "github-copilot-enterprise" in provider_registry:
            reg.register(
                "github-copilot-enterprise",
                CopilotCatalog(
                    provider="github-copilot-enterprise",
                    endpoint_base="https://copilot-api.sita.ghe.com",
                    endpoint="https://copilot-api.sita.ghe.com/models",
                ),
            )
        if "openrouter" in provider_registry:
            reg.register("openrouter", OpenRouterCatalog())
        if "opencode-go" in provider_registry:
            reg.register("opencode-go", OpenCodeGoCatalog())
        if (
            "opencode-cli" in provider_registry
            and os.environ.get("TUSKER_OPENCODE_CLI_ENABLED", "").strip().lower()
            in {"1", "on", "yes", "true"}
        ):
            reg.register("opencode-cli", OpenCodeCLICatalog())
        if "kilo" in provider_registry:
            kilo_config = provider_registry["kilo"]
            if isinstance(kilo_config, dict):
                kilo_base_url = str(kilo_config.get("base_url", "")).strip()
                kilo_models_path = str(kilo_config.get("models_path", "/models")).strip()
            else:
                kilo_base_url = str(getattr(kilo_config, "base_url", "")).strip()
                kilo_models_path = str(getattr(kilo_config, "models_path", "/models")).strip()
            kilo_endpoint = kilo_models_path
            if not kilo_endpoint.startswith(("http://", "https://")):
                kilo_endpoint = f"{kilo_base_url.rstrip('/')}/{kilo_endpoint.lstrip('/')}"
            reg.register(
                "kilo",
                ProviderModelsCatalog(
                    provider="kilo",
                    endpoint=kilo_endpoint,
                    ttl_secs=DEFAULT_TTLS["kilo"],
                    free_only=True,
                ),
            )
        if "xiaomi" in provider_registry:
            reg.register("xiaomi", XiaomiCatalog())
        if "workers-ai" in provider_registry:
            reg.register("workers-ai", WorkersAICatalog())

        special = {
            "openai-codex",
            "github-copilot",
            "github-copilot-enterprise",
            "openrouter",
            "opencode-go",
            "opencode-cli",
            "kilo",
            "xiaomi",
            "workers-ai",
            "models.dev",
        }
        for provider, config in provider_registry.items():
            provider = str(provider).lower()
            if provider in special:
                continue
            if isinstance(config, dict):
                models_path = config.get("models_path", config.get("catalog_path"))
                model_allowlist = config.get("catalog_models", ())
                base_url = str(config.get("base_url", "")).strip()
            else:
                models_path = getattr(config, "models_path", None)
                model_allowlist = getattr(config, "catalog_models", ())
                base_url = str(getattr(config, "base_url", "")).strip()
            if not models_path:
                continue
            if not base_url:
                continue
            endpoint = str(models_path).strip()
            if not endpoint.startswith(("http://", "https://")):
                endpoint = f"{base_url.rstrip('/')}/{endpoint.lstrip('/')}"
            reg.register(
                provider,
                ProviderModelsCatalog(
                    provider=provider,
                    endpoint=endpoint,
                    ttl_secs=DEFAULT_TTLS.get(provider, 3600.0),
                    default_input_modalities=(
                        frozenset({"text"})
                        if provider in {"ollama-cloud", "cerebras"}
                        else None
                    ),
                    default_output_modalities=(
                        frozenset({"text"})
                        if provider in {"ollama-cloud", "cerebras"}
                        else None
                    ),
                    model_allowlist=model_allowlist,
                    pricing_overrides=(
                        OLLAMA_CLOUD_PRICING if provider == "ollama-cloud" else None
                    ),
                ),
            )
        reg.register("models.dev", ModelsDevCatalog())
        return reg


# ---------------------------------------------------------------------------
# Background refresh task
# ---------------------------------------------------------------------------


async def catalog_refresh_loop(
    registry: CatalogRegistry,
    session: aiohttp.ClientSession,
    interval_secs: float,
    stop_event: asyncio.Event,
    on_refresh: Callable[[], None] | None = None,
) -> None:
    """Background loop: refresh all catalogs every ``interval_secs``.

    First refresh happens immediately (so the pool has data on first
    request), then every ``interval_secs``. Returns when ``stop_event``
    is set. Exceptions are logged and swallowed so a transient upstream
    failure doesn't kill the loop.

    ``on_refresh`` is an optional zero-arg callback invoked after every
    successful refresh_all(); the pool manager uses it to merge
    auto-free catalog entries into the runtime pool, so newly free
    upstreams (e.g. ``stealth/ox-alpha``) enter rotation without a
    gateway restart. Synchronous hooks run in a worker thread because pool
    rebuilding can be expensive for large catalogs.
    """
    try:
        await registry.refresh_all(session)
    except Exception as exc:
        logger.warning("initial catalog refresh failed: %s", exc)
    if on_refresh is not None:
        try:
            await asyncio.to_thread(on_refresh)
        except Exception as exc:
            logger.warning("post-refresh hook failed: %s", exc)
    while not stop_event.is_set():
        try:
            await asyncio.wait_for(stop_event.wait(), timeout=interval_secs)
            return  # stop requested
        except asyncio.TimeoutError:
            pass
        try:
            await registry.refresh_all(session)
            if on_refresh is not None:
                await asyncio.to_thread(on_refresh)
        except Exception as exc:
            logger.warning("scheduled catalog refresh failed: %s", exc)
