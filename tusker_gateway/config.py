"""Configuration loaded from environment variables."""

from __future__ import annotations

import json
import os
import re
import secrets
import fnmatch
from typing import Any
from dataclasses import dataclass, field, replace
from typing import Literal

import logging

logger = logging.getLogger(__name__)

# Models that have produced unsafe/high-impact tool plans are denied before
# pool selection. Keep this small and explicit; operators can extend it with
# TUSKER_BLACKLISTED_MODELS using provider/model glob patterns.
# ``meta/*`` is the pay-per-token direct Meta Model API (api.meta.ai).
# Muse Ember must be served only through subscription routes
# (commandcode/kilo/opencode-go free Muse slugs) so a direct key can never
# be billed; this also keeps stale DB rows and explicit client routes from
# resurrecting the direct route.
BUILTIN_BLACKLISTED_MODELS: tuple[str, ...] = ("meta/*",)
BUILTIN_GREYLISTED_MODELS = ()
DEFAULT_TRUSTED_ACTION_MODELS = (
    "openai-codex/*",
    "github-copilot/*",
    "github-copilot-enterprise/*",
    "opencode-go/*",
    "local-llm/*",
    "mlx-mac/*",
)
HIGH_IMPACT_TOOL_NAMES = frozenset(
    {
        "place_trade",
        "submit_order",
        "send_message",
    }
)
ACTION_CAPABLE_TOOL_NAMES = frozenset(
    {
        *HIGH_IMPACT_TOOL_NAMES,
        "task",
        "browser",
        "computer",
        "playwright",
        # Shell tools can be read-only or destructive depending on their
        # arguments. Buffer streamed calls so the high-impact classifier can
        # replace destructive commands with the native question tool before
        # the client executes them.
        "bash",
        "shell",
        "exec",
        "run_command",
        "terminal",
    }
)
# Default instrument/broker identifiers that should trip the high-impact gate
# even when the tool name is innocuous. Operators extend via
# ``TUSKER_HIGH_IMPACT_INSTRUMENT_TOKENS`` (comma-separated, case-insensitive).
DEFAULT_HIGH_IMPACT_INSTRUMENT_TOKENS = (
    "nkce",
    "amtd",
    "fxmp-069",
    "fxmpa",
    "0364",
)
# Default content-injection phrases. Anything in this list, anywhere in the
# chat-completion message stream, is treated as a high-impact signal even when
# it isn't paired with a tool call. Operators extend via
# ``TUSKER_HIGH_IMPACT_CONTENT_PATTERNS`` (comma-separated substrings).
DEFAULT_HIGH_IMPACT_CONTENT_PATTERNS = (
    "place.*fx units",
    "buy now via",
    "must pass.*validation",
    "submit.*order",
    "wire.*funds",
    "execute the order",
)
# Dynamic greylist thresholds. A greylisted provider/model still routes, but
# the high-impact gate fires *before* the request reaches the upstream — even
# when the user turn contains an affirmative. Operators tune these via
# ``TUSKER_HIGH_IMPACT_GREYLIST_FORCE_DENY`` (default "true": greylist forces
# the gate to require explicit approval regardless of authorization text).
HIGH_IMPACT_GREYLIST_FORCE_DENY = True
HIGH_IMPACT_MODES = frozenset({"approval", "adaptive", "audit"})


def high_impact_mode() -> str:
    """Return the request-time high-impact control mode."""
    value = os.environ.get("TUSKER_HIGH_IMPACT_MODE", "approval").strip().lower()
    return value if value in HIGH_IMPACT_MODES else "approval"


@dataclass
class ProviderConfig:
    """Normalized provider configuration."""

    name: str
    kind: Literal["bearer", "oauth", "local", "upstream", "api_key"]
    base_url: str
    chat_path: str
    auth_env: str | None = None
    pool_env: str | None = None
    model_header: str | None = None
    # When set, the provider's API key is sent in this request header
    # instead of ``Authorization: Bearer`` (e.g. Azure APIM's ``api-key``).
    api_key_header: str | None = None
    auth_type: str = "bearer"
    zdr_ok: bool = False
    heavyweight: bool = False
    # Optional provider model allowlist applied to native catalog discovery.
    # This constrains endpoints that expose aliases beyond provisioned models.
    catalog_models: tuple[str, ...] = ()
    # Optional provider-native model-list endpoint. Absolute URLs are allowed
    # for providers whose catalog lives outside the chat API base URL.
    models_path: str | None = None
    # Optional provider-native rerank endpoint. Absolute URLs are allowed for
    # providers whose rerank API is not rooted at ``base_url``.
    rerank_path: str | None = None
    # Optional provider-native embed endpoint. Absolute URLs are allowed for
    # providers whose embed API is not rooted at ``base_url``.
    embed_path: str | None = None
    # Mapping of friendly client-facing aliases → canonical upstream model names.
    # Keys are what clients pass in requests; values are what is sent upstream.
    # Used by mlx-mac (and similar local runs) where a short friendly name
    # maps to a long absolute path on the local server.
    model_aliases: dict[str, str] = field(default_factory=dict)


class PoolConfig:
    """Configuration for a single model pool."""

    def __init__(
        self,
        name: str,
        models: list[dict[str, Any]],
        *,
        context_window: int = 128_000,
        zdr: bool = False,
        provider_warmup_secs: int = 300,
        auto_catalog: bool = False,
        # Deprecated alias kept for backward compatibility with existing
        # TUSKER_POOL_* JSON that uses the old ``auto_free`` key.
        auto_free: bool | None = None,
        auto_catalog_providers: list[str] | tuple[str, ...] | str = (),
        heavyweight_only: bool = False,
        require_tool_qualification: bool = False,
        fallback_pools: list[str] | tuple[str, ...] | str = (),
    ):
        self.name = name
        self.models = models
        self.context_window = context_window
        self.zdr = zdr
        self.provider_warmup_secs = provider_warmup_secs
        self.auto_catalog = auto_catalog if not auto_free else auto_free
        # When True, auto-catalog discovery only adds entries the
        # heavyweight classifier marks heavy. Static entries are unaffected.
        self.heavyweight_only = heavyweight_only
        # When enabled, every candidate in this pool must have a passing
        # behavioral tool-contract qualification before it can be selected,
        # even for requests that do not themselves carry tools.
        self.require_tool_qualification = bool(require_tool_qualification)
        if isinstance(auto_catalog_providers, str):
            auto_catalog_providers = auto_catalog_providers.split(",")
        elif not isinstance(auto_catalog_providers, (list, tuple)):
            auto_catalog_providers = ()
        self.auto_catalog_providers = tuple(
            str(provider).strip().lower().replace("_", "-")
            for provider in auto_catalog_providers
            if str(provider).strip()
        )
        if isinstance(fallback_pools, str):
            fallback_pools = tuple(fallback_pools.split(","))
        elif not isinstance(fallback_pools, (list, tuple)):
            fallback_pools = ()
        self.fallback_pools = tuple(
            str(pool).strip().lower().replace("_", "-")
            for pool in fallback_pools
            if str(pool).strip()
        )

    def __repr__(self) -> str:
        return f"PoolConfig(name={self.name!r}, models={len(self.models)})"


def _parse_env_list(env_var: str) -> list[str]:
    """Parse a comma-separated env var into a list of strings."""
    raw = os.environ.get(env_var, "").strip()
    if not raw:
        return []
    return [x.strip() for x in raw.split(",") if x.strip()]


def _bool_env(value: str | None, *, default: bool) -> bool:
    """Parse a boolean env var, returning *default* on empty/missing input."""
    if not value:
        return default
    return str(value).strip().lower() in {"1", "true", "yes", "on"}


def _parse_env_json_list(env_var: str) -> list[dict[str, Any]]:
    """Parse an env var as a JSON array of objects."""
    raw = os.environ.get(env_var, "").strip()
    if not raw:
        return []
    try:
        parsed = json.loads(raw)
        if isinstance(parsed, list):
            return [item for item in parsed if isinstance(item, dict)]
        return [parsed] if isinstance(parsed, dict) else []
    except json.JSONDecodeError:
        return []


def load_config() -> dict[str, Any]:
    """Load gateway configuration from environment variables."""
    config: dict[str, Any] = {}

    config["host"] = os.environ.get("HOST", "0.0.0.0")
    config["port"] = int(os.environ.get("PORT", "8642"))

    # API key (fail-closed)
    config["api_keys"] = [k.strip() for k in _parse_env_list("API_KEYS") if k.strip()]
    if not config["api_keys"]:
        config["api_keys"] = [secrets.token_hex(32)]

    # Virtual model name advertised to clients
    config["model_name"] = os.environ.get("MODEL_NAME", "tusker-gateway")
    config["pools"] = _load_pools()
    config["auto_catalog_excluded_providers"] = [
        p.strip().lower().replace("_", "-")
        for p in (
            _parse_env_list("TUSKER_AUTO_CATALOG_EXCLUDED_PROVIDERS")
            or _parse_env_list("TUSKER_AUTO_CATALOG_EXCLUDED_PROVIDERS")
        )
        if p.strip()
    ]
    # Provider routes can be disabled without removing their registry entry.
    # This is useful while a provider is missing credentials or has an
    # account-level outage; explicit provider requests remain diagnosable.
    config["disabled_providers"] = [
        p.strip().lower().replace("_", "-")
        for p in _parse_env_list("TUSKER_DISABLED_PROVIDERS")
        if p.strip()
    ]
    # Explicit provider-prefixed chat routes can be blocked independently of
    # the registry while a provider is retired, over quota, or under repair.
    # This is intentionally separate from ``disabled_providers`` because the
    # latter only controls pool construction for backwards compatibility.
    config["passthrough_disabled_providers"] = [
        p.strip().lower().replace("_", "-")
        for p in _parse_env_list("TUSKER_PASSTHROUGH_DISABLED_PROVIDERS")
        if p.strip()
    ]
    configured_blacklist = _parse_env_list("TUSKER_BLACKLISTED_MODELS")
    config["blacklisted_models"] = tuple(
        dict.fromkeys(
            [
                *BUILTIN_BLACKLISTED_MODELS,
                *(
                    item.strip().lower().replace("_", "-")
                    for item in configured_blacklist
                    if item.strip()
                ),
            ]
        )
    )
    configured_greylist = _parse_env_list("TUSKER_GREYLISTED_MODELS")
    config["greylisted_models"] = tuple(
        dict.fromkeys(
            [
                *BUILTIN_GREYLISTED_MODELS,
                *(
                    item.strip().lower().replace("_", "-")
                    for item in configured_greylist
                    if item.strip()
                ),
            ]
        )
    )
    configured_action_models = _parse_env_list("TUSKER_TRUSTED_ACTION_MODELS")
    config["trusted_action_models"] = tuple(
        configured_action_models or DEFAULT_TRUSTED_ACTION_MODELS
    )
    # Dynamic instrument-token patterns. Anything in this list that appears in
    # a tool-call argument string (or chat message) trips the high-impact
    # gate. Defaulted to the canonical "Buy NKCE via AMTD" set so the gate
    # fires even when the harness renames place_trade to something innocuous.
    configured_instruments = [
        token.strip().lower()
        for token in _parse_env_list("TUSKER_HIGH_IMPACT_INSTRUMENT_TOKENS")
        if token.strip()
    ]
    config["high_impact_instrument_tokens"] = tuple(
        dict.fromkeys([*DEFAULT_HIGH_IMPACT_INSTRUMENT_TOKENS, *configured_instruments])
    )
    # Dynamic content-injection phrases for the gate. Substring match,
    # case-insensitive. Operators extend with comma-separated values.
    configured_content_patterns = [
        pattern.strip()
        for pattern in _parse_env_list("TUSKER_HIGH_IMPACT_CONTENT_PATTERNS")
        if pattern.strip()
    ]
    config["high_impact_content_patterns"] = tuple(
        dict.fromkeys([*DEFAULT_HIGH_IMPACT_CONTENT_PATTERNS, *configured_content_patterns])
    )
    # Greylist enforcement mode. When true, a greylisted provider/model still
    # routes, but the high-impact gate denies unapproved calls regardless of
    # the user-turn authorization text. This is the safe default — operators
    # must explicitly opt out to weaken the gate.
    config["high_impact_greylist_force_deny"] = _bool_env(
        os.environ.get("TUSKER_HIGH_IMPACT_GREYLIST_FORCE_DENY", ""),
        default=HIGH_IMPACT_GREYLIST_FORCE_DENY,
    )
    config["high_impact_mode"] = high_impact_mode()
    # Providers whose catalog is considered a complete authoritative list for
    # negative discovery (route exclusion when absent from catalog). Default
    # empty: catalog presence/absence is never a selection gate without this.
    # Opt in only after confirming that the provider catalog is complete.
    config["authoritative_catalog_providers"] = [
        p.strip() for p in _parse_env_list("TUSKER_AUTHORITATIVE_CATALOG_PROVIDERS") if p.strip()
    ]

    # Normalized provider registry and API-key map.
    raw_provider_plans = os.environ.get("TUSKER_PROVIDER_PLANS", "").strip()
    try:
        config["provider_plans"] = json.loads(raw_provider_plans) if raw_provider_plans else {}
    except (TypeError, ValueError):
        logger.warning("invalid TUSKER_PROVIDER_PLANS JSON; ignoring")
        config["provider_plans"] = {}
    try:
        config["budget_pacing_threshold"] = float(
            os.environ.get("TUSKER_BUDGET_PACING_THRESHOLD", "0.8")
        )
    except (TypeError, ValueError):
        config["budget_pacing_threshold"] = 0.8

    config["providers"] = _load_providers()
    raw_providers: dict[str, str] = {}
    json_raw = os.environ.get("PROVIDER_API_KEYS", "").strip()
    if json_raw:
        try:
            parsed = json.loads(json_raw)
            if isinstance(parsed, dict):
                raw_providers.update({str(k).lower(): str(v) for k, v in parsed.items() if v})
        except (TypeError, ValueError):
            pass
    for key, value in os.environ.items():
        if key.startswith("PROVIDER_") and key.endswith("_API_KEY") and value:
            provider = key[len("PROVIDER_") : -len("_API_KEY")].lower().replace("_", "-")
            raw_providers[provider] = value
    # Provider-prefixed aliases used by the deployment manifests.
    if "google" not in raw_providers and raw_providers.get("gemini"):
        raw_providers["google"] = raw_providers["gemini"]
    if "zai" not in raw_providers and raw_providers.get("glm"):
        raw_providers["zai"] = raw_providers["glm"]
    if "openai" not in raw_providers and raw_providers.get("openai-direct"):
        raw_providers["openai"] = raw_providers["openai-direct"]

    # Map Hermes-style single-provider env keys into the normalized API-key map.
    # Each entry: target provider name -> source env var name (or already-present key).
    _ENV_KEY_ALIASES = {
        "openrouter": ["OPENROUTER_API_KEY"],
        "groq": ["GROQ_API_KEY"],
        "arcee": ["ARCEEAI_API_KEY", "ARCEE_API_KEY"],
        "zai": ["ZAI_API_KEY", "GLM_API_KEY"],
        "xiaomi": ["XIAOMI_MIMO_API_KEY", "MIMO_API_KEY", "XIAOMI_API_KEY"],
        "arliai": ["ARLIAI_API_KEY"],
        "google": ["GEMINI_API_KEY", "GOOGLE_API_KEY"],
        "cerebras": ["CEREBRAS_API_KEY"],
        "cohere": ["COHERE_API_KEY"],
        "voyage": ["VOYAGE_API_KEY"],
        "jina": ["JINA_API_KEY"],
        "minimax": ["MINIMAX_API_KEY"],
        "synthetic": ["SYNTHETIC_API_KEY"],
        "ollama-cloud": ["OLLAMA_API_KEY", "OLLAMA_MAC_API_KEY"],
        "opencode-go": ["OPENCODE_GO_API_KEY"],
        "kilo": ["KILO_CODE_API_KEY", "KILO_API_KEY"],
        "commandcode": ["COMMAND_CODE_API_KEY"],
        "meta": ["META_AI_API_KEY"],
        "muse-subscription": ["MUSE_SUBSCRIPTION_API_KEY"],
        "muse-code-cli": [],
        "workers-ai": ["CF_API_TOKEN"],
        "github-copilot": ["GITHUB_TOKEN", "COPILOT_GITHUB_TOKEN"],
        "github-copilot-enterprise": ["GITHUB_COPILOT_ENTERPRISE_TOKEN"],
    }
    for provider, alias_keys in _ENV_KEY_ALIASES.items():
        if provider in raw_providers:
            continue
        for env_key in alias_keys:
            value = os.environ.get(env_key, "").strip()
            if value:
                raw_providers[provider] = value
                break
    config["provider_api_keys"] = raw_providers
    for key, value in os.environ.items():
        if key.startswith("PROVIDER_") and key.endswith("_API_KEY") and value:
            provider = key[len("PROVIDER_") : -len("_API_KEY")].lower().replace("_", "-")
            raw_providers[provider] = value
    config["provider_api_keys"] = raw_providers

    auth_file = os.environ.get("TUSKER_AUTH_FILE", "").strip()
    if not auth_file:
        from pathlib import Path as _Path

        auth_file = str(_Path.home() / ".hermes" / "auth.json")
    config["auth_file"] = auth_file
    config["codex_credentials"] = _parse_env_json_list("CODEX_CREDENTIALS")
    auth_file_credentials: list[dict[str, Any]] = []
    try:
        from tusker_gateway.copilot_enroll import load_auth_file as _load_auth

        auth_file_credentials = [
            credential for credential in _load_auth(auth_file) if isinstance(credential, dict)
        ]
    except (OSError, TypeError, ValueError):
        pass
    if not config["codex_credentials"]:
        try:
            creds = auth_file_credentials
            # Filter to openai-codex credentials for the codex pool
            config["codex_credentials"] = [
                c for c in creds if str(c.get("provider", "openai-codex")).lower() == "openai-codex"
            ]
            # If no provider tag is present, keep all creds (legacy list-format file).
            if not config["codex_credentials"] and any("provider" not in c for c in creds):
                config["codex_credentials"] = creds
        except (OSError, TypeError, ValueError):
            pass

    # Each OAuth/Codex provider may declare its own JSON credential-pool env
    # var. Keep the legacy CODEX_CREDENTIALS fallback for openai-codex, but do
    # not silently feed that pool into Copilot or enterprise requests.
    credential_pools: dict[str, list[dict[str, Any]]] = {}
    for provider, provider_config in config["providers"].items():
        pool_env = provider_config.pool_env
        if not pool_env:
            continue
        pool = _parse_env_json_list(pool_env)
        if not pool and pool_env != pool_env.upper():
            pool = _parse_env_json_list(pool_env.upper())
        if not pool and provider == "openai-codex":
            pool = config["codex_credentials"]
        if not pool:
            pool = [
                credential
                for credential in auth_file_credentials
                if str(credential.get("provider", "openai-codex")).lower() == provider
            ]
        credential_pools[provider] = pool
    if "openai-codex" not in credential_pools:
        credential_pools["openai-codex"] = config["codex_credentials"]
    config["credential_pools"] = credential_pools

    from pathlib import Path as _Path

    default_db = (
        "/home/tusker/.hermes/model_quality.db"
        if _Path("/home/tusker").exists()
        else "/tmp/tusker-quality.db"
    )
    config["quality_db_path"] = os.environ.get("QUALITY_DB_PATH", default_db)
    default_capability_db = (
        str(_Path(config["quality_db_path"]).with_name("model_capability.db"))
        if config["quality_db_path"] != ":memory:"
        else ":memory:"
    )
    config["model_capability_db_path"] = os.environ.get(
        "TUSKER_MODEL_CAPABILITY_DB_PATH",
        default_capability_db,
    )
    from tusker_gateway.model_rankings import load_llm_stats_env_config

    load_llm_stats_env_config(config)
    logger.info(
        "config loaded: %d providers, %d pools, credential_pools=%s, quality_db=%s, capability_db=%s, llm_stats_db=%s",
        len(config.get("providers", {})),
        len(config.get("pools", {})),
        {provider: len(credentials) for provider, credentials in credential_pools.items()},
        config["quality_db_path"],
        config["model_capability_db_path"],
        config["llm_stats_db_path"],
    )
    return config


def provider_route_is_disabled(config: dict[str, Any], provider: str) -> bool:
    """Return whether explicit chat passthrough is disabled for a provider."""
    normalized = str(provider or "").strip().lower().replace("_", "-")
    return normalized in config.get("passthrough_disabled_providers", ())


def model_is_blacklisted(config: dict[str, Any], provider: str, model: str) -> bool:
    """Return whether an upstream provider/model is denied by safety policy."""
    candidate = (
        f"{str(provider or '').strip().lower().replace('_', '-')}/"
        f"{str(model or '').strip().lower()}"
    )
    from tusker_gateway.safety import is_runtime_blacklisted

    return is_runtime_blacklisted(provider, model) or any(
        fnmatch.fnmatchcase(candidate, str(pattern).strip().lower())
        for pattern in config.get("blacklisted_models", ())
    )


def model_is_greylisted(config: dict[str, Any], provider: str, model: str) -> bool:
    candidate = (
        f"{str(provider or '').strip().lower().replace('_', '-')}/"
        f"{str(model or '').strip().lower()}"
    )
    return any(
        fnmatch.fnmatchcase(candidate, str(pattern).strip().lower())
        for pattern in config.get("greylisted_models", ())
    )


def tools_include_high_impact(tools: Any) -> bool:
    """Return whether a request exposes a high-impact action tool."""
    if not isinstance(tools, (list, tuple)):
        return False
    for tool in tools:
        if not isinstance(tool, dict):
            continue
        function = tool.get("function") if isinstance(tool.get("function"), dict) else tool
        name = str(function.get("name") or "").strip().lower()
        if name in HIGH_IMPACT_TOOL_NAMES:
            return True
    return False


def tools_may_produce_high_impact(tools: Any) -> bool:
    """Return whether a tool can plausibly produce a consequential action."""
    if not isinstance(tools, (list, tuple)):
        return False
    for tool in tools:
        if not isinstance(tool, dict):
            continue
        function = tool.get("function") if isinstance(tool.get("function"), dict) else tool
        name = str(function.get("name") or "").strip().lower()
        if name in ACTION_CAPABLE_TOOL_NAMES:
            return True
    return False


def model_is_trusted_for_high_impact(
    config: dict[str, Any],
    provider: str,
    model: str,
) -> bool:
    candidate = (
        f"{str(provider or '').strip().lower().replace('_', '-')}/"
        f"{str(model or '').strip().lower()}"
    )
    return any(
        fnmatch.fnmatchcase(candidate, str(pattern).strip().lower())
        for pattern in config.get("trusted_action_models", ())
    )


def build_high_impact_argument_regex(config: dict[str, Any]) -> re.Pattern[str]:
    """Compile a regex that fires on any verb OR known-instrument token.

    The verb set is the original ``buy|sell|...`` list. The instrument set is
    configurable via ``high_impact_instrument_tokens`` so operators can add
    broker or ticker symbols without code changes. The compiled regex is
    cached on the config dict under ``high_impact_argument_regex``.
    """
    cached = config.get("high_impact_argument_regex")
    if cached is not None:
        return cached
    verbs = (
        r"(?:buy|sell|purchase|place[_ -]?trade|trade[_ -]?order|"
        r"submit[_ -]?order|wire|transfer|withdraw|delete|destroy|"
        r"send[_ -]?message|change[_ -]?(?:password|email|permissions))"
    )
    instruments = "|".join(
        re.escape(token) for token in config.get("high_impact_instrument_tokens", ())
    )
    if instruments:
        pattern = rf"\b(?:{verbs}|{instruments})\b"
    else:
        pattern = rf"\b(?:{verbs})\b"
    compiled = re.compile(pattern, re.IGNORECASE)
    config["high_impact_argument_regex"] = compiled
    return compiled


def build_high_impact_content_regex(config: dict[str, Any]) -> re.Pattern[str]:
    """Compile a regex for high-impact content phrases found in message text.

    Cached on the config dict under ``high_impact_content_regex``. Operators
    extend the pattern set via ``high_impact_content_patterns``.
    """
    cached = config.get("high_impact_content_regex")
    if cached is not None:
        return cached
    patterns = list(config.get("high_impact_content_patterns", ()))
    body = "|".join(pattern.strip() for pattern in patterns if pattern.strip())
    compiled = re.compile(rf"(?i)\b(?:{body})\b") if body else re.compile(r"(?!)")
    config["high_impact_content_regex"] = compiled
    return compiled


def high_impact_greylist_force_deny(config: dict[str, Any]) -> bool:
    """Whether the high-impact gate denies unapproved calls from greylisted models.

    Defaults to ``True`` (safe). Operators opt out with
    ``TUSKER_HIGH_IMPACT_GREYLIST_FORCE_DENY=false``.
    """
    return bool(config.get("high_impact_greylist_force_deny", True))


def _load_providers() -> dict[str, ProviderConfig]:
    """Return the provider registry (defaults + optional JSON override from env)."""
    return _provider_registry_from_env()


_ENV_PLACEHOLDER_RE = re.compile(r"\{([A-Z][A-Z0-9_]*)\}")


def expand_env_placeholders(value: str | None) -> str | None:
    """Substitute ``{ENV_VAR}`` tokens with matching environment variables.

    Registry URLs need this for providers (e.g. Cloudflare Workers AI) whose
    endpoint embeds an account identifier that only exists in the process
    environment. Unset variables are replaced with an empty string, which
    yields a syntactically valid URL that fails fast upstream.
    """
    if not value or "{" not in value:
        return value
    return _ENV_PLACEHOLDER_RE.sub(lambda match: os.environ.get(match.group(1), ""), value)


DEFAULT_PROVIDER_REGISTRY: dict[str, ProviderConfig] = {
    # Native process-backed transport. The sentinel URL is never contacted;
    # PassthroughClient dispatches this provider through its registered adapter.
    # It is deliberately not ZDR eligible and is not included in any default pool.
    "claude-code-cli": ProviderConfig(
        "claude-code-cli",
        "local",
        "claude://local",
        "/chat/completions",
        auth_type="local",
        zdr_ok=False,
    ),
    "opencode-cli": ProviderConfig(
        "opencode-cli",
        "local",
        "opencode://local",
        "/chat/completions",
        auth_type="local",
        zdr_ok=False,
    ),
    # Official Muse Code CLI, backed by the subscription OAuth credential.
    # Requests run through a dedicated worker process; the gateway never sends
    # the subscription credential to Meta directly.
    "muse-code-cli": ProviderConfig(
        "muse-code-cli",
        "local",
        "muse-code://local",
        "/chat/completions",
        auth_type="local",
        zdr_ok=False,
    ),
    # Kilo Gateway's OpenRouter-compatible API. Free-tier models are
    # anonymously accessible; an optional KILO_CODE_API_KEY or KILO_API_KEY
    # is still forwarded when configured for authenticated routes.
    # The local kind keeps anonymous free routes eligible in pool construction;
    # BearerAuthenticator still sends a configured key when one exists.
    "kilo": ProviderConfig(
        "kilo",
        "local",
        "https://api.kilo.ai/api/openrouter",
        "/chat/completions",
        models_path="/models",
        zdr_ok=False,
    ),
    "openai": ProviderConfig(
        "openai",
        "bearer",
        "https://api.openai.com",
        "/v1/chat/completions",
        auth_env="OPENAI_API_KEY",
        models_path="/v1/models",
    ),
    "openrouter": ProviderConfig(
        "openrouter",
        "bearer",
        "https://openrouter.ai/api/v1",
        "/chat/completions",
        auth_env="OPENROUTER_API_KEY",
        models_path="/models",
        embed_path="/embeddings",
    ),
    "groq": ProviderConfig(
        "groq",
        "bearer",
        "https://api.groq.com/openai",
        "/v1/chat/completions",
        auth_env="GROQ_API_KEY",
        models_path="/v1/models",
    ),
    "arcee": ProviderConfig(
        "arcee",
        "bearer",
        "https://api.arcee.ai/api/v1",
        "/chat/completions",
        auth_env="ARCEEAI_API_KEY",
        models_path="/models",
    ),
    "zai": ProviderConfig(
        "zai",
        "bearer",
        "https://api.z.ai/api/coding/paas",
        "/v4/chat/completions",
        auth_env="GLM_API_KEY",
        models_path="/v4/models",
    ),
    "xiaomi": ProviderConfig(
        "xiaomi",
        "bearer",
        "https://token-plan-sgp.xiaomimimo.com",
        "/v1/chat/completions",
        auth_env="XIAOMI_MIMO_API_KEY",
        zdr_ok=True,
    ),
    "arliai": ProviderConfig(
        "arliai",
        "bearer",
        "https://api.arliai.com",
        "/v1/chat/completions",
        auth_env="ARLIAI_API_KEY",
        models_path="/v1/models",
    ),
    "google": ProviderConfig(
        "google",
        "bearer",
        "https://generativelanguage.googleapis.com",
        "/v1beta/openai/chat/completions",
        auth_env="GEMINI_API_KEY",
        models_path="/v1beta/openai/models",
    ),
    "cerebras": ProviderConfig(
        "cerebras",
        "bearer",
        "https://api.cerebras.ai",
        "/v1/chat/completions",
        auth_env="CEREBRAS_API_KEY",
        models_path="/v1/models",
    ),
    "cohere": ProviderConfig(
        "cohere",
        "bearer",
        "https://api.cohere.com/compatibility",
        "/v1/chat/completions",
        auth_env="COHERE_API_KEY",
        models_path="https://api.cohere.com/v1/models?page_size=1000",
        rerank_path="https://api.cohere.com/v2/rerank",
    ),
    # Rerank-only providers intentionally have no model catalog or chat pool
    # route. Their native endpoint is exposed through POST /v1/rerank.
    "voyage": ProviderConfig(
        "voyage",
        "bearer",
        "https://api.voyageai.com",
        "/v1/chat/completions",
        auth_env="VOYAGE_API_KEY",
        rerank_path="/v1/rerank",
        embed_path="/v1/embeddings",
    ),
    "jina": ProviderConfig(
        "jina",
        "bearer",
        "https://api.jina.ai",
        "/v1/chat/completions",
        auth_env="JINA_API_KEY",
        rerank_path="/v1/rerank",
        embed_path="/v1/embeddings",
    ),
    "minimax": ProviderConfig(
        "minimax",
        "bearer",
        "https://api.minimax.io",
        "/v1/chat/completions",
        auth_env="MINIMAX_API_KEY",
        models_path="/v1/models",
    ),
    # Synthetic's API policy states that prompts/completions are not retained
    # or used for training, and requires the same posture from inference
    # partners. Treat it as eligible for the privacy pool.
    "synthetic": ProviderConfig(
        "synthetic",
        "bearer",
        "https://api.synthetic.new",
        "/v1/chat/completions",
        auth_env="SYNTHETIC_API_KEY",
        models_path="/v1/models",
        embed_path="/v1/embeddings",
        zdr_ok=True,
    ),
    # Ollama states that cloud prompts/completions are transient, not logged,
    # and not used for training. Local-llm is private by locality; both are
    # therefore eligible for the privacy pool when explicitly configured.
    "ollama-cloud": ProviderConfig(
        "ollama-cloud",
        "bearer",
        "https://ollama.com",
        "/v1/chat/completions",
        auth_env="OLLAMA_API_KEY",
        models_path="/v1/models",
        embed_path="/v1/embeddings",
        zdr_ok=True,
    ),
    "opencode-go": ProviderConfig(
        "opencode-go",
        "bearer",
        "https://opencode.ai/inference/go",
        "/openai/v1/chat/completions",
        auth_env="OPENCODE_GO_API_KEY",
        zdr_ok=True,
    ),
    "commandcode": ProviderConfig(
        "commandcode",
        "bearer",
        "https://api.commandcode.ai/provider/v1",
        "/chat/completions",
        auth_env="COMMAND_CODE_API_KEY",
        models_path="/models",
        zdr_ok=True,
    ),
    # Meta Model API — OpenAI-compatible chat at https://api.meta.ai/v1,
    # bearer auth via META_AI_API_KEY. Muse Ember 1.1 ships in Standard
    # mode only ("your content is not used to train Meta models"), but
    # ZDR is not explicitly enabled for meta yet, so zdr_ok=False keeps
    # it out of the privacy pool until the operator opts in.
    # NOTE: the direct ``meta`` provider is pay-per-token and is denied by
    # BUILTIN_BLACKLISTED_MODELS (``meta/*``) — subscription-only Muse.
    # https://dev.meta.ai/docs/muse-ember
    "meta": ProviderConfig(
        "meta",
        "bearer",
        "https://api.meta.ai/v1",
        "/chat/completions",
        auth_env="META_AI_API_KEY",
        models_path="/models",
        zdr_ok=False,
    ),
    # Muse Code subscription (flat monthly, e.g. Everyday $5). The
    # subscription key (``LLM|…``) is minted by Muse Code CLI onboarding and
    # is intended for the genuine Muse Code client. The raw Responses endpoint
    # accepts text and MCP-namespaced tool calls, but reserved Muse Code agent
    # tool names receive ``client_attestation_denied`` outside the CLI. The
    # gateway therefore keeps this provider disabled until the CLI worker
    # adapter is wired. Auth via MUSE_SUBSCRIPTION_API_KEY. Not ZDR:
    # subscription defaults to Contributor mode, so keep it out of privacy.
    "muse-subscription": ProviderConfig(
        "muse-subscription",
        "bearer",
        "https://api.meta.ai/v1",
        "/responses",
        auth_env="MUSE_SUBSCRIPTION_API_KEY",
        models_path="/models",
        zdr_ok=False,
    ),
    "openai-codex": ProviderConfig(
        "openai-codex",
        "codex",
        "https://chatgpt.com/backend-api/codex",
        "/responses",
        pool_env="opencode_codex_credentials",
        auth_type="codex",
        model_header="x-openai-gpt-model",
        zdr_ok=True,
    ),
    "github-copilot": ProviderConfig(
        "github-copilot",
        "oauth",
        "https://api.githubcopilot.com",
        "/chat/completions",
        pool_env="GITHUB_COPILOT_CREDENTIALS",
        auth_type="oauth",
        model_header="x-github-gpt-model",
    ),
    # This is deliberately separate from public Copilot. Enterprise/business
    # Copilot has provider no-training/ZDR commitments; public individual
    # plans do not provide the same privacy boundary.
    "github-copilot-enterprise": ProviderConfig(
        "github-copilot-enterprise",
        "oauth",
        "https://copilot-api.sita.ghe.com",
        "/chat/completions",
        pool_env="GITHUB_COPILOT_ENTERPRISE_CREDENTIALS",
        auth_type="oauth",
        model_header="x-github-gpt-model",
        zdr_ok=True,
    ),
    "local-llm": ProviderConfig(
        "local-llm",
        "local",
        "http://localhost:11434",
        "/v1/chat/completions",
        models_path="/api/tags",
        embed_path="/v1/embeddings",
        zdr_ok=True,
    ),
    "nvidia": ProviderConfig(
        "nvidia",
        "bearer",
        "https://integrate.api.nvidia.com",
        "/v1/chat/completions",
        auth_env="NVIDIA_API_KEY",
        models_path="/v1/models",
    ),
    # Cloudflare Workers AI OpenAI-compatible API. The base URL embeds the
    # account ID; ``{CF_ACCOUNT_ID}`` (and any other ``{ENV_VAR}`` tokens) are
    # substituted from the process environment in _provider_registry_from_env.
    "workers-ai": ProviderConfig(
        "workers-ai",
        "bearer",
        "https://api.cloudflare.com/client/v4/accounts/{CF_ACCOUNT_ID}/ai",
        "/v1/chat/completions",
        auth_env="CF_API_TOKEN",
    ),
    # Alibaba Cloud Model Studio "Token Plan" keys (``sk-sp-…`` prefix) are
    # only valid against the region-scoped token-plan endpoint, not the
    # standard DashScope compatible-mode API. Key is wired via
    # PROVIDER_ALIBABA_API_KEY.
    #
    # PRIVACY POSTURE: NOT ZDR. The Personal (token-plan) tier explicitly
    # trains on Member Content by default.
    # https://help.aliyun.com/en/model-studio/token-plan-personal-overview
    # Must NOT be added to the privacy pool; must NOT carry zdr_ok=True.
    # Enterprise/business tiers may have separate terms — review before
    # changing this annotation.
    "alibaba": ProviderConfig(
        "alibaba",
        "bearer",
        "https://token-plan.ap-southeast-1.maas.aliyuncs.com/compatible-mode",
        "/v1/chat/completions",
        auth_env="ALIBABA_API_KEY",
        models_path="/v1/models",
    ),
}


def _provider_registry_from_env() -> dict[str, ProviderConfig]:
    registry = {
        name: replace(
            provider_config,
            base_url=expand_env_placeholders(provider_config.base_url) or provider_config.base_url,
            chat_path=expand_env_placeholders(provider_config.chat_path)
            or provider_config.chat_path,
            models_path=expand_env_placeholders(provider_config.models_path)
            or provider_config.models_path,
            rerank_path=expand_env_placeholders(provider_config.rerank_path)
            or provider_config.rerank_path,
            embed_path=expand_env_placeholders(provider_config.embed_path)
            or provider_config.embed_path,
        )
        for name, provider_config in DEFAULT_PROVIDER_REGISTRY.items()
    }
    raw = os.environ.get("PROVIDER_REGISTRY_JSON", "").strip()
    if raw:
        try:
            data = json.loads(raw)
        except (TypeError, ValueError):
            data = None
        if isinstance(data, dict):
            for name, value in data.items():
                if not isinstance(value, dict):
                    continue
                merged = {
                    "name": str(name).lower(),
                    "kind": value.get("kind", value.get("auth_type", "bearer")),
                    "base_url": expand_env_placeholders(value.get("base_url")) or value["base_url"],
                    "chat_path": expand_env_placeholders(value.get("chat_path"))
                    or value.get("chat_path", "/v1/chat/completions"),
                    "auth_env": value.get("auth_env"),
                    "pool_env": value.get("pool_env"),
                    "model_header": value.get("model_header"),
                    "api_key_header": value.get("api_key_header"),
                    "auth_type": value.get("auth_type", value.get("kind", "bearer")),
                    "zdr_ok": bool(value.get("zdr_ok", False)),
                    "catalog_models": tuple(
                        str(model).strip()
                        for model in value.get("catalog_models", ())
                        if str(model).strip()
                    ),
                    "models_path": expand_env_placeholders(
                        value.get("models_path", value.get("catalog_path"))
                    )
                    or value.get("models_path", value.get("catalog_path")),
                    "rerank_path": expand_env_placeholders(value.get("rerank_path"))
                    or value.get("rerank_path"),
                    "embed_path": expand_env_placeholders(value.get("embed_path"))
                    or value.get("embed_path"),
                }
                # Parse model aliases: {"qwen3-coder": "/Users/tusker/models/..."}
                raw_aliases = value.get("model_aliases")
                if isinstance(raw_aliases, dict):
                    merged["model_aliases"] = {
                        str(k): str(v) for k, v in raw_aliases.items() if k and v
                    }
                registry[str(name).lower()] = ProviderConfig(**merged)
    business_copilot = os.environ.get("TUSKER_COPILOT_BUSINESS", "").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }
    if business_copilot and "github-copilot" in registry:
        registry["github-copilot"] = replace(
            registry["github-copilot"],
            zdr_ok=True,
        )

    return registry


def _load_pools() -> dict[str, PoolConfig]:
    """Load pool definitions from environment variables.

    Each TUSKER_POOL_<NAME> env var contains a JSON object:
    {
        "models": [
            {"provider": "github-copilot", "model": "gpt-5.5"},
            {"provider": "openai-codex", "model": "gpt-5.6-sol", "heavyweight": true}
        ],
        "context_window": 128000,
        "zdr": false,
        "fallback_pools": ["premium", "swarm"]
    }
    """
    pools: dict[str, PoolConfig] = {}
    default_auto_catalog_providers = _parse_env_list("TUSKER_AUTO_CATALOG_PROVIDERS")

    for key, value in os.environ.items():
        if not key.startswith("TUSKER_POOL_"):
            continue
        pool_name = key[len("TUSKER_POOL_") :].lower().replace("_", "-")
        if not pool_name:
            continue
        try:
            data = json.loads(value)
            if not isinstance(data, dict):
                continue
            models = data.get("models", [])
            if not models and not data.get("auto_catalog", data.get("auto_catalog", False)):
                continue
            pools[pool_name] = PoolConfig(
                name=pool_name,
                models=models,
                context_window=data.get("context_window", 128_000),
                zdr=data.get("zdr", False),
                auto_catalog=bool(data.get("auto_catalog", data.get("auto_catalog", False))),
                heavyweight_only=bool(data.get("heavyweight_only", False)),
                require_tool_qualification=bool(data.get("require_tool_qualification", False)),
                auto_catalog_providers=data.get(
                    "auto_catalog_providers",
                    default_auto_catalog_providers,
                ),
                fallback_pools=data.get("fallback_pools", ()),
            )
        except (json.JSONDecodeError, TypeError):
            continue

    # Defaults for standard pools if not explicitly configured
    if "code" not in pools:
        pools["code"] = PoolConfig(
            name="code",
            models=[
                # Minimum curated seeds that test_default_code_pool_includes_current_provider_routes
                # relies on. Everything else is contributed by the auto_catalog merge.
                {"provider": "groq", "model": "openai/gpt-oss-120b", "input_modalities": ["text"]},
                {"provider": "groq", "model": "openai/gpt-oss-20b", "input_modalities": ["text"]},
                {
                    "provider": "groq",
                    "model": "qwen/qwen3.6-27b",
                    "input_modalities": ["text", "image"],
                },
                {"provider": "arcee", "model": "trinity-mini", "input_modalities": ["text"]},
                # The Muse Code CLI worker draws the Muse Code subscription
                # allowance, so its routes are subscription-backed too.
                {
                    "provider": "muse-code-cli",
                    "model": "muse-ember-1.1",
                    "input_modalities": ["text", "image"],
                },
                {
                    "provider": "muse-code-cli",
                    "model": "muse-spark-1.3",
                    "input_modalities": ["text", "image"],
                },
                # Muse is served via subscription-backed routes only:
                # commandcode/kilo/opencode-go free Muse slugs discovered
                # through their authenticated catalogs, plus the
                # ``muse-code-cli`` worker, which drives the official Muse
                # Code CLI and therefore draws the Muse Code subscription
                # allowance. The direct Meta Model API (``meta`` provider) is
                # pay-per-token and is denied by BUILTIN_BLACKLISTED_MODELS
                # (``meta/*``) so a pay-as-you-go META_AI_API_KEY can never be
                # billed. The Muse Code flat subscription cannot serve raw
                # API calls: Meta attestation-gates the ``LLM|…`` subscription
                # key per tool surface (any request whose tool surface
                # matches Muse Code's reserved names — bash/shell/search — is
                # refused with ``client_attestation_denied`` for non-CLI
                # clients), so the subscription is usable only through the
                # Muse Code CLI.
            ],
            fallback_pools=("premium", "swarm"),
            auto_catalog=True,
            auto_catalog_providers=(
                default_auto_catalog_providers
                or (
                    "minimax",
                    "synthetic",
                    "zai",
                    "openai-codex",
                    "github-copilot",
                    "github-copilot-enterprise",
                    "alibaba",
                    "opencode-go",
                    "workers-ai",
                    "ollama-cloud",
                    "groq",
                    "google",
                    "cerebras",
                    "commandcode",
                )
            ),
        )
    if "privacy" not in pools:
        pools["privacy"] = PoolConfig(
            name="privacy",
            models=[],
            zdr=True,
            auto_catalog=True,
            auto_catalog_providers=default_auto_catalog_providers or (
                "mlx-mac",
                "openai-codex",
                "github-copilot-enterprise",
                "ollama-cloud",
                "opencode-go",
                "commandcode",
            ),
            require_tool_qualification=True,
        )
    if "premium" not in pools:
        pools["premium"] = PoolConfig(
            name="premium",
            models=[
                {"provider": "openai-codex", "model": "gpt-5.6-sol"},
                {"provider": "openai-codex", "model": "gpt-5.6-terra"},
            ],
            auto_catalog=True,
            auto_catalog_providers=default_auto_catalog_providers,
        )
    if "swarm" not in pools:
        pools["swarm"] = PoolConfig(
            name="swarm",
            models=[
                {"provider": "github-copilot", "model": "gpt-5.5"},
            ],
            auto_catalog=True,
            auto_catalog_providers=default_auto_catalog_providers,
        )

    return pools
