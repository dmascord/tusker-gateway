"""Tests for passthrough request shaping across every PROVIDER_ENDPOINTS entry.

Covers:
- OAuth providers (github-copilot, openai-codex): Authorization from codex_credentials, model_header in headers
- API-key providers (openai, openrouter): Authorization from provider_api_keys
- Provider-prefixed routing (provider::model)
- Slash-form routing (provider/model)
- Missing auth: no Authorization header set
- Config loading: codex_credentials from env
- LIVE smoke test for openrouter (when OPENROUTER_API_KEY is set)
"""
from __future__ import annotations

import json
import os
import tempfile
import time
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from tusker_gateway.config import load_config
from tusker_gateway.errors import ProviderError
from tusker_gateway.passthrough import (
    PROVIDER_ENDPOINTS,
    PassthroughClient,
    _upstream_failure_cooldown_seconds,
)
from tusker_gateway.quality import QualityDB
from tusker_gateway.routing import Route, resolve_route, split_model


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

def _base_config(**overrides: Any) -> dict[str, Any]:
    cfg: dict[str, Any] = {
        "api_keys": ["gw-test-key"],
        "provider_api_keys": {},
        "codex_credentials": [],
        "quality_db_path": ":memory:",
    }
    cfg.update(overrides)
    return cfg


def _oauth_config() -> dict[str, Any]:
    return _base_config(
        codex_credentials=[{"token": "test-oauth-token-abc", "refresh_token": "rt-1"}],
    )


def _codex_config_without_credentials() -> dict[str, Any]:
    """A config whose Codex pool is empty and cannot hydrate from disk.

    ``PassthroughClient`` falls back to the shared ``~/.hermes/auth.json`` when
    ``codex_credentials`` is empty, so an explicitly missing path is what keeps
    the pool deterministically empty.
    """
    return _base_config(
        codex_credentials=[],
        auth_file="/nonexistent/tusker-gateway-test-auth.json",
    )


@pytest.fixture
def mock_http():
    """A minimal mock aiohttp.ClientSession."""
    return MagicMock()


@pytest.fixture
def quality_db():
    return QualityDB(":memory:")


@pytest.fixture
def bearer_client(mock_http, quality_db):
    """PassthroughClient with no OAuth credentials (bearer-path providers)."""
    return PassthroughClient(_base_config(), quality_db, mock_http)


@pytest.fixture
def oauth_client(mock_http, quality_db):
    """PassthroughClient with OAuth credentials configured."""
    return PassthroughClient(_oauth_config(), quality_db, mock_http)


class _AsyncChunks:
    """Small async byte source used to exercise the stream prefetch path."""

    def __init__(self, chunks: list[bytes]):
        self._chunks = iter(chunks)

    def __aiter__(self):
        return self

    def iter_any(self):
        return self

    async def __anext__(self) -> bytes:
        try:
            return next(self._chunks)
        except StopIteration as exc:
            raise StopAsyncIteration from exc


# ---------------------------------------------------------------------------
# Routing: provider-prefixed and slash-form
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("model_id,expected_provider,expected_model", [
    # provider::model
    ("github-copilot::gpt-5.5", "github-copilot", "gpt-5.5"),
    ("openai-codex::gpt-5.6-sol", "openai-codex", "gpt-5.6-sol"),
    ("openai::gpt-4o", "openai", "gpt-4o"),
    ("openrouter::openai/gpt-4o-mini", "openrouter", "openai/gpt-4o-mini"),
    ("xiaomi::mimo-v2.5-pro", "xiaomi", "mimo-v2.5-pro"),
    ("zai::glm-5.2", "zai", "glm-5.2"),
    ("arliai::Fastest", "arliai", "Fastest"),
    # provider/model
    ("github-copilot/claude-sonnet-4.6", "github-copilot", "claude-sonnet-4.6"),
    ("openai/gpt-4o", "openai", "gpt-4o"),
    ("openrouter/openai/gpt-4o-mini", "openrouter", "openai/gpt-4o-mini"),
])
def test_routing_resolves_provider_passthrough(model_id, expected_provider, expected_model):
    route = resolve_route(model_id, {})
    assert route.kind == "passthrough", f"Expected passthrough, got {route.kind} for {model_id}"
    assert route.provider == expected_provider, f"Provider mismatch for {model_id}"
    assert route.model == expected_model, f"Model mismatch for {model_id}"


@pytest.mark.parametrize("alias,pool", [
    ("hermes-code", "code"),
    ("hermes-privacy", "privacy"),
    ("hermes-premium", "premium"),
    ("hermes-swarm", "swarm"),
])
def test_virtual_aliases_still_route_to_pools(alias, pool):
    route = resolve_route(alias, {})
    assert route.kind == "pool"
    assert route.pool_name == pool


def test_swarm_markers_still_route_to_swarm():
    route = resolve_route("hermes-gateway/gpt-5.5", {})
    assert route.kind == "swarm"


# ---------------------------------------------------------------------------
# Request shape: OAuth providers
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
@pytest.mark.parametrize("provider", ["github-copilot", "openai-codex"])
async def test_oauth_provider_request_shape(oauth_client, provider):
    """OAuth providers get Authorization from codex_credentials and a model_header."""
    endpoint = PROVIDER_ENDPOINTS[provider]
    msgs = [{"role": "user", "content": "hello"}]
    headers, body = await oauth_client._build_request(
        provider, "test-model", msgs,
        stream=False, api_key=None,
        extra_headers=None, extra_body=None,
        endpoint=endpoint,
    )
    # Auth: Bearer <token>
    assert headers["Authorization"] == "Bearer test-oauth-token-abc"
    # Model header present
    model_header = endpoint["model_header"]
    assert headers[model_header] == "test-model"
    # Body always has model and messages
    assert body["model"] == "test-model"
    assert body["messages"] == msgs
    assert body["stream"] is False


@pytest.mark.asyncio
async def test_copilot_image_request_sets_content_based_vision_header(oauth_client):
    endpoint = PROVIDER_ENDPOINTS["github-copilot-enterprise"]
    headers, _ = await oauth_client._build_request(
        "github-copilot-enterprise",
        "newly-added-multimodal-model",
        [{
            "role": "user",
            "content": [
                {"type": "text", "text": "describe this"},
                {
                    "type": "image_url",
                    "image_url": {"url": "data:image/png;base64,AA"},
                },
            ],
        }],
        stream=False,
        api_key=None,
        extra_headers=None,
        extra_body=None,
        endpoint=endpoint,
    )

    assert headers["Copilot-Vision-Request"] == "true"


# ---------------------------------------------------------------------------
# Request shape: API-key providers
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
@pytest.mark.parametrize("provider,key_env,expected_key", [
    ("groq", "groq", "sk-groq-test"),
    ("arcee", "arcee", "sk-arcee-test"),
    ("local-llm", "local-llm", "sk-local-test"),
    ("xiaomi", "xiaomi", "sk-mimo-test"),
    ("zai", "zai", "sk-zai-test"),
])
async def test_apikey_provider_request_shape(mock_http, quality_db, provider, key_env, expected_key):
    config = _base_config(provider_api_keys={key_env: expected_key})
    client = PassthroughClient(config, quality_db, mock_http)
    endpoint = PROVIDER_ENDPOINTS[provider]
    msgs = [{"role": "user", "content": "hi"}]
    headers, body = await client._build_request(
        provider, "test-model", msgs,
        stream=True, api_key=None,
        extra_headers=None, extra_body=None,
        endpoint=endpoint,
    )
    assert headers["Authorization"] == f"Bearer {expected_key}"
    # No model_header for bearer providers
    model_headers_present = [k for k in headers if k.startswith("x-")]
    assert model_headers_present == []
    assert body["stream"] is True
    assert body["model"] == "test-model"


# ---------------------------------------------------------------------------
# No provider key: no auth header (not gateway key leaked)
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
@pytest.mark.parametrize("provider", ["openai", "openrouter", "groq", "arcee", "local-llm", "zai"])
async def test_no_key_no_auth_header(bearer_client, provider):
    """When no provider key and no api_key, no Authorization header is set."""
    endpoint = PROVIDER_ENDPOINTS[provider]
    headers, _ = await bearer_client._build_request(
        provider, "m", [{"role": "user", "content": "x"}],
        stream=False, api_key=None,
        extra_headers=None, extra_body=None,
        endpoint=endpoint,
    )
    assert "Authorization" not in headers


# ---------------------------------------------------------------------------
# Explicit api_key overrides provider_api_keys
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_explicit_api_key_overrides_provider_key(mock_http, quality_db):
    config = _base_config(provider_api_keys={"openai": "sk-from-config"})
    client = PassthroughClient(config, quality_db, mock_http)
    endpoint = PROVIDER_ENDPOINTS["openai"]
    headers, _ = await client._build_request(
        "openai", "gpt-4o", [{"role": "user", "content": "hi"}],
        stream=False, api_key="sk-explicit-override",
        extra_headers=None, extra_body=None,
        endpoint=endpoint,
    )
    assert headers["Authorization"] == "Bearer sk-explicit-override"


# ---------------------------------------------------------------------------
# extra_headers and extra_body are merged correctly
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_extra_headers_and_body(bearer_client):
    endpoint = PROVIDER_ENDPOINTS["openai"]
    headers, body = await bearer_client._build_request(
        "openai", "gpt-4o", [{"role": "user", "content": "hi"}],
        stream=False, api_key=None,
        extra_headers={"X-Custom": "val", "Authorization": "Bearer explicit"},
        extra_body={"temperature": 0.5},
        endpoint=endpoint,
    )
    assert headers["X-Custom"] == "val"
    assert headers["Authorization"] == "Bearer explicit"
    assert body["temperature"] == 0.5


# ---------------------------------------------------------------------------
# Config loading: codex_credentials
# ---------------------------------------------------------------------------

def test_config_loads_codex_credentials():
    """CODEX_CREDENTIALS env var is parsed into config['codex_credentials']."""
    creds = [{"token": "t1", "refresh_token": "rt1"}, {"token": "t2", "refresh_token": "rt2"}]
    env = {"CODEX_CREDENTIALS": json.dumps(creds), "API_KEYS": "k1"}
    with patch.dict(os.environ, env, clear=False):
        cfg = load_config()
    assert cfg["codex_credentials"] == creds


def test_config_loads_codex_credentials_single_object():
    """A single dict (not a list) is wrapped into a list."""
    cred = {"token": "t1", "refresh_token": "rt1"}
    env = {"CODEX_CREDENTIALS": json.dumps(cred), "API_KEYS": "k1"}
    with patch.dict(os.environ, env, clear=False):
        cfg = load_config()
    assert cfg["codex_credentials"] == [cred]


def test_config_loads_independent_credential_pools(monkeypatch):
    """Each OAuth/Codex provider reads only its declared credential pool."""
    codex = [{"token": "codex-token"}]
    copilot = [{"token": "copilot-token"}]
    enterprise = [{"token": "enterprise-token"}]
    monkeypatch.setenv("CODEX_CREDENTIALS", json.dumps(codex))
    monkeypatch.delenv("OPENCODE_CODEX_CREDENTIALS", raising=False)
    monkeypatch.setenv("GITHUB_COPILOT_CREDENTIALS", json.dumps(copilot))
    monkeypatch.setenv(
        "GITHUB_COPILOT_ENTERPRISE_CREDENTIALS", json.dumps(enterprise)
    )

    cfg = load_config()

    assert cfg["credential_pools"]["openai-codex"] == codex
    assert cfg["credential_pools"]["github-copilot"] == copilot
    assert cfg["credential_pools"]["github-copilot-enterprise"] == enterprise


@pytest.mark.asyncio
async def test_passthrough_provider_rotator_selection(mock_http, quality_db):
    """A configured pool map prevents credentials crossing provider hosts."""
    client = PassthroughClient(
        _base_config(
            codex_credentials=[{"token": "legacy-codex"}],
            credential_pools={
                "openai-codex": [{"token": "codex-token"}],
                "github-copilot": [{"token": "copilot-token"}],
                "github-copilot-enterprise": [{"token": "enterprise-token"}],
            },
        ),
        quality_db,
        mock_http,
    )

    assert await client._rotator_for("openai-codex").get_token() == "codex-token"
    assert await client._rotator_for("github-copilot").get_token() == "copilot-token"
    assert (
        await client._rotator_for("github-copilot-enterprise").get_token()
        == "enterprise-token"
    )
    assert client._rotator_for("unknown-provider") is None


def test_config_loads_provider_api_keys_json():
    """PROVIDER_API_KEYS JSON dict is loaded."""
    env = {
        "PROVIDER_API_KEYS": '{"openai": "sk-oa", "openrouter": "sk-or"}',
        "API_KEYS": "k1",
    }
    # Clear provider keys that are set in the real environment
    clear_keys = [k for k in os.environ if k.startswith("PROVIDER_") and k != "PROVIDER_API_KEYS"]
    with patch.dict(os.environ, env, clear=False):
        for k in clear_keys:
            os.environ.pop(k, None)
        cfg = load_config()
    assert cfg["provider_api_keys"]["openai"] == "sk-oa"
    assert cfg["provider_api_keys"]["openrouter"] == "sk-or"


def test_config_loads_provider_api_keys_env_vars():
    """Individual PROVIDER_*_API_KEY env vars are loaded."""
    env = {
        "PROVIDER_OPENAI_API_KEY": "sk-oa-override",
        "PROVIDER_OPENROUTER_API_KEY": "sk-or-override",
        "API_KEYS": "k1",
    }
    with patch.dict(os.environ, env, clear=False):
        cfg = load_config()
    assert cfg["provider_api_keys"]["openai"] == "sk-oa-override"


@pytest.mark.asyncio
async def test_kilo_provider_uses_direct_openrouter_compatible_endpoint():
    from tusker_gateway.config import DEFAULT_PROVIDER_REGISTRY
    from tusker_gateway.passthrough import _configured_endpoint

    config = _base_config(provider_api_keys={"kilo": "kilo-test-key"})
    config["providers"] = {"kilo": DEFAULT_PROVIDER_REGISTRY["kilo"]}
    client = PassthroughClient(config, QualityDB(":memory:"), MagicMock())
    endpoint = _configured_endpoint(config, "kilo")
    assert endpoint is not None
    assert endpoint["base_url"] == "https://api.kilo.ai/api/openrouter"
    assert endpoint["chat_path"] == "/chat/completions"

    headers, body = await client._build_request(
        "kilo",
        "kilo-auto/free",
        [{"role": "user", "content": "hello"}],
        stream=False,
        api_key=None,
        extra_headers=None,
        extra_body=None,
        endpoint=endpoint,
    )
    assert headers["Authorization"] == "Bearer kilo-test-key"
    assert body["model"] == "kilo-auto/free"

@pytest.mark.asyncio
async def test_kilo_provider_without_optional_key_sends_no_authorization_header():
    from tusker_gateway.config import DEFAULT_PROVIDER_REGISTRY
    from tusker_gateway.passthrough import _configured_endpoint

    config = _base_config()
    config["providers"] = {"kilo": DEFAULT_PROVIDER_REGISTRY["kilo"]}
    client = PassthroughClient(config, QualityDB(":memory:"), MagicMock())
    endpoint = _configured_endpoint(config, "kilo")
    assert endpoint is not None

    headers, body = await client._build_request(
        "kilo",
        "kilo-auto/free",
        [{"role": "user", "content": "hello"}],
        stream=False,
        api_key=None,
        extra_headers=None,
        extra_body=None,
        endpoint=endpoint,
    )

    assert "Authorization" not in headers
    assert body["model"] == "kilo-auto/free"

def test_config_normalizes_hyphenated_provider_keys():
    """PROVIDER_*_API_KEY vars for hyphenated providers must map to the
    hyphenated provider name (not an underscore-keyed garbage entry)."""
    env = {
        "PROVIDER_GITHUB_COPILOT_API_KEY": "gho-public",
        "PROVIDER_GITHUB_COPILOT_ENTERPRISE_API_KEY": "gho-enterprise",
        "API_KEYS": "k1",
    }
    with patch.dict(os.environ, env, clear=False):
        cfg = load_config()
    pk = cfg["provider_api_keys"]
    # The enterprise key must land on the hyphenated provider name so
    # _wire_catalog_api_keys can find it; the public key stays separate.
    assert pk["github-copilot"] == "gho-public"
    assert pk["github-copilot-enterprise"] == "gho-enterprise"
    # No stray underscore-keyed copies pollute the map.
    assert "github_copilot" not in pk
    assert "github_copilot_enterprise" not in pk

def test_config_maps_manifest_provider_key_aliases():
    env = {
        "PROVIDER_GEMINI_API_KEY": "gemini-key",
        "PROVIDER_ZAI_API_KEY": "zai-key",
        "API_KEYS": "k1",
    }
    with patch.dict(os.environ, env, clear=False):
        cfg = load_config()
    assert cfg["provider_api_keys"]["google"] == "gemini-key"
    assert cfg["provider_api_keys"]["zai"] == "zai-key"


def test_config_maps_cf_credentials_to_workers_ai():
    env = {
        "CF_API_TOKEN": "cf-token",
        "CF_ACCOUNT_ID": "cf-account",
        "API_KEYS": "k1",
    }
    with patch.dict(os.environ, env, clear=False):
        cfg = load_config()
    assert cfg["provider_api_keys"]["workers-ai"] == "cf-token"
    provider = cfg["providers"]["workers-ai"]
    assert provider.base_url == (
        "https://api.cloudflare.com/client/v4/accounts/cf-account/ai"
    )
    assert provider.chat_path == "/v1/chat/completions"
    # The built-in registry keeps the placeholder; only the runtime
    # registry (what requests use) gets the account ID substituted.
    from tusker_gateway.config import DEFAULT_PROVIDER_REGISTRY
    assert "{CF_ACCOUNT_ID}" in DEFAULT_PROVIDER_REGISTRY["workers-ai"].base_url


def test_provider_endpoints_expand_account_placeholder():
    env = {"CF_ACCOUNT_ID": "cf-account"}
    with patch.dict(os.environ, env, clear=False):
        from tusker_gateway.passthrough import _init_provider_endpoints
        endpoints = _init_provider_endpoints()
    assert endpoints["workers-ai"]["base_url"].endswith("/accounts/cf-account/ai")


def test_business_copilot_can_be_enabled_for_privacy_pool(monkeypatch):
    """Business Copilot credentials may opt into the privacy provider policy."""
    monkeypatch.setenv("TUSKER_COPILOT_BUSINESS", "true")
    monkeypatch.delenv("PROVIDER_REGISTRY_JSON", raising=False)
    cfg = load_config()

    assert cfg["providers"]["github-copilot"].zdr_ok is True


def test_config_keeps_empty_auto_catalog_pool_for_catalog_discovery(monkeypatch):
    """An auto-configured pool may start empty and wait for its catalog."""
    monkeypatch.setenv(
        "TUSKER_POOL_CATALOG_TEST",
        json.dumps({"models": [], "auto_catalog": True}),
    )
    monkeypatch.setenv("API_KEYS", "k1")

    cfg = load_config()

    assert cfg["pools"]["catalog-test"].models == []
    assert cfg["pools"]["catalog-test"].auto_catalog is True


# ---------------------------------------------------------------------------
# All PROVIDER_ENDPOINTS entries have required fields
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("provider", list(PROVIDER_ENDPOINTS.keys()))
def test_endpoint_has_required_fields(provider):
    """Every provider entry must have base_url, chat_path, and auth_type."""
    ep = PROVIDER_ENDPOINTS[provider]
    assert "base_url" in ep, f"{provider} missing base_url"
    assert "chat_path" in ep, f"{provider} missing chat_path"
    assert ep["auth_type"] in ("oauth", "bearer", "codex"), f"{provider} has unexpected auth_type: {ep['auth_type']}"
    if ep["auth_type"] in ("oauth", "codex"):
        assert "model_header" in ep, f"{provider} ({ep['auth_type']}) missing model_header"


# ---------------------------------------------------------------------------
# PROVIDER_ENDPOINTS values: URLs are well-formed
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("provider", list(PROVIDER_ENDPOINTS.keys()))
def test_endpoint_urls_are_well_formed(provider):
    ep = PROVIDER_ENDPOINTS[provider]
    assert ep["base_url"].startswith("https://"), f"{provider} base_url not https"
    assert ep["chat_path"].startswith("/"), f"{provider} chat_path must start with /"


# ---------------------------------------------------------------------------
# OAuth provider: no credentials → no Authorization header
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
@pytest.mark.parametrize("provider", ["github-copilot", "openai-codex"])
async def test_oauth_no_credentials_no_auth(mock_http, quality_db, provider):
    config = _base_config(codex_credentials=[])
    client = PassthroughClient(config, quality_db, mock_http)
    endpoint = PROVIDER_ENDPOINTS[provider]
    # Note: openai-codex uses the codex auth strategy (raw JWT, not exchange).
    # Both oauth and codex strategies leave Authorization unset when no creds exist.
    headers, body = await client._build_request(
        provider, "model", [{"role": "user", "content": "hi"}],
        stream=False, api_key=None,
        extra_headers=None, extra_body=None,
        endpoint=endpoint,
    )
    assert "Authorization" not in headers, (
        f"{provider} leaked Authorization when no creds: {headers}"
    )
    model_header = endpoint["model_header"]
    assert headers[model_header] == "model"


@pytest.mark.parametrize("provider", list(PROVIDER_ENDPOINTS.keys()))
def test_endpoint_urls_are_well_formed(provider):
    ep = PROVIDER_ENDPOINTS[provider]
    # Allow http://localhost for local providers (e.g., local-llm)
    if ep["base_url"].startswith("http://localhost") or ep["base_url"].startswith("http://127.0.0.1"):
        assert ep["base_url"].startswith("http://"), f"{provider} base_url must be http for localhost"
    else:
        assert ep["base_url"].startswith("https://"), f"{provider} base_url not https"
    assert ep["chat_path"].startswith("/"), f"{provider} chat_path must start with /"

# ---------------------------------------------------------------------------
# OAuth rotator: get_token selects credentials round-robin
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_codex_rotator_get_token_round_robin():
    from tusker_gateway.passthrough import CodexTokenRotator
    creds = [{"token": "t1"}, {"token": "t2"}, {"token": "t3"}]
    rotator = CodexTokenRotator(creds)
    assert await rotator.get_token() == "t1"
    assert await rotator.get_token() == "t2"
    assert await rotator.get_token() == "t3"
    assert await rotator.get_token() == "t1"


@pytest.mark.asyncio
async def test_codex_model_exclusion_is_account_and_model_scoped():
    from tusker_gateway.passthrough import CodexTokenRotator

    rotator = CodexTokenRotator([
        {"access_token": "acct-a-token", "account_id": "acct-a"},
        {"access_token": "acct-b-token", "account_id": "acct-b"},
    ])
    assert rotator.exclude_model_for_token("acct-a-token", "gpt-5.4-mini")
    # Account B can still use that model; account A can still use other models.
    assert await rotator.get_token(model="gpt-5.4-mini") == "acct-b-token"
    assert await rotator.get_token(model="gpt-5.6-luna") == "acct-a-token"


@pytest.mark.asyncio
async def test_codex_model_exclusion_persists_by_hashed_account_identity(tmp_path):
    from tusker_gateway.passthrough import CodexTokenRotator
    from tusker_gateway.persistent_cooldown import PersistentCooldownStore

    store = PersistentCooldownStore(tmp_path / "cooldowns.db")
    credentials = [
        {"access_token": "acct-a-token", "account_id": "private-account-id"},
        {"access_token": "acct-b-token", "account_id": "account-b"},
    ]
    first = CodexTokenRotator(credentials, model_exclusion_store=store)
    assert first.exclude_model_for_token("acct-a-token", "gpt-5.4-mini")
    second = CodexTokenRotator(credentials, model_exclusion_store=store)

    assert await second.get_token(model="gpt-5.4-mini") == "acct-b-token"
    # Raw account identifiers are never written to the exclusion table.
    rows = store.credential_model_exclusions("openai-codex")
    assert len(rows) == 1
    assert "private-account-id" not in repr(rows)


@pytest.mark.asyncio
async def test_codex_rotator_reports_when_all_accounts_exclude_model():
    from tusker_gateway.passthrough import CodexTokenRotator

    rotator = CodexTokenRotator([
        {"access_token": "acct-a-token", "account_id": "acct-a"},
        {"access_token": "acct-b-token", "account_id": "acct-b"},
    ])
    assert rotator.exclude_model_for_token("acct-a-token", "gpt-5.4-mini")
    assert not rotator.model_excluded_for_all_credentials("gpt-5.4-mini")
    assert rotator.exclude_model_for_token("acct-b-token", "gpt-5.4-mini")
    assert rotator.model_excluded_for_all_credentials("gpt-5.4-mini")


@pytest.mark.asyncio
async def test_codex_unsupported_account_model_retries_next_credential(
    mock_http, quality_db,
):
    credentials = [
        {"access_token": "unsupported-account-token", "account_id": "acct-a"},
        {"access_token": "supported-account-token", "account_id": "acct-b"},
    ]
    config = _base_config(codex_credentials=credentials)
    client = PassthroughClient(config, quality_db, mock_http)

    unsupported = MagicMock()
    unsupported.status = 400
    unsupported.headers = {}
    unsupported.text = AsyncMock(return_value=(
        '{"error":{"message":"The \'gpt-5.4-mini\' model is not supported '
        'when using Codex with a ChatGPT account."}}'
    ))
    unsupported.release = MagicMock()
    success = MagicMock()
    success.status = 200
    success.content = _AsyncChunks([
        b'data: {"type":"response.completed","response":{"output":[{"type":"message",'
        b'"content":[{"type":"output_text","text":"ok"}]}]}}\n\n'
    ])
    mock_http.request = AsyncMock(side_effect=[unsupported, success])

    result = await client._chat_codex(
        provider="openai-codex",
        model="gpt-5.4-mini",
        messages=[{"role": "user", "content": "hello"}],
        stream=False,
        api_key=None,
    )

    assert result["choices"][0]["message"]["content"] == "ok"
    assert mock_http.request.await_count == 2
    first_headers = mock_http.request.await_args_list[0].kwargs["headers"]
    second_headers = mock_http.request.await_args_list[1].kwargs["headers"]
    assert first_headers["Authorization"] == "Bearer unsupported-account-token"
    assert second_headers["Authorization"] == "Bearer supported-account-token"


@pytest.mark.asyncio
async def test_codex_all_accounts_unsupported_stops_repeating_upstream_request(
    mock_http, quality_db,
):
    config = _base_config(codex_credentials=[
        {"access_token": "only-account-token", "account_id": "acct-a"},
    ])
    client = PassthroughClient(config, quality_db, mock_http)
    response = MagicMock()
    response.status = 400
    response.headers = {}
    response.text = AsyncMock(return_value=(
        '{"error":{"message":"The \'gpt-5.4-mini\' model is not supported '
        'when using Codex with a ChatGPT account."}}'
    ))
    response.release = MagicMock()
    mock_http.request = AsyncMock(return_value=response)

    with pytest.raises(ProviderError, match="Provider returned 400"):
        await client._chat_codex(
            provider="openai-codex",
            model="gpt-5.4-mini",
            messages=[{"role": "user", "content": "hello"}],
            stream=False,
            api_key=None,
        )
    assert mock_http.request.await_count == 1

    with pytest.raises(
        ProviderError,
        match="no usable OAuth credential|unsupported by all configured OAuth accounts",
    ):
        await client._chat_codex(
            provider="openai-codex",
            model="gpt-5.4-mini",
            messages=[{"role": "user", "content": "hello"}],
            stream=False,
            api_key=None,
        )
    assert mock_http.request.await_count == 1


@pytest.mark.asyncio
async def test_codex_rotator_logs_redacted_credential_slot(caplog):
    from tusker_gateway.passthrough import CodexTokenRotator

    rotator = CodexTokenRotator([
        {"token": "secret-a", "label": "account-a"},
        {"token": "secret-b", "label": "account-b"},
    ])
    with caplog.at_level("INFO", logger="tusker_gateway.passthrough"):
        assert await rotator.get_token() == "secret-a"
        assert await rotator.get_token() == "secret-b"

    selected = [
        record.getMessage()
        for record in caplog.records
        if "oauth credential selected" in record.getMessage()
    ]
    assert any(
        "credential_index=1/2" in message and "label=account-a" in message
        for message in selected
    )
    assert any(
        "credential_index=2/2" in message and "label=account-b" in message
        for message in selected
    )
    assert all(
        "secret-a" not in message and "secret-b" not in message
        for message in selected
    )


@pytest.mark.asyncio
async def test_codex_rotator_empty():
    from tusker_gateway.passthrough import CodexTokenRotator
    rotator = CodexTokenRotator([])
    assert await rotator.get_token() is None



@pytest.mark.asyncio
async def test_codex_has_available_credential_tracks_get_token():
    """The availability predicate must agree with a tokenless ``get_token()``.

    Callers use it to skip a request that could only be answered with 401, so
    it has to mirror every skip ``get_token()`` performs - with one deliberate
    exception: a pool whose every seat is cooling is *available* once per probe
    interval, because an in-memory quarantine is only a guess about the
    upstream's quota window and nothing else ever re-reads it (2026-12-10:
    1h20m of ``503 pool_empty_or_all_cooling`` while all three seats held
    valid bearers).
    """
    from tusker_gateway.passthrough import CodexTokenRotator

    assert CodexTokenRotator([]).has_available_credential("gpt-5.6-luna") is False

    pooled = CodexTokenRotator([{"token": "tok-a"}])
    assert pooled.has_available_credential("gpt-5.6-luna") is True

    # A refresh token with no access token cannot authenticate anything.
    assert CodexTokenRotator([{"refresh_token": "rt-1"}]).has_available_credential() is False

    # A credential cooling down after a quota 429 is skipped by both paths ...
    pooled.cooldown_credential(pooled.fingerprint("tok-a"), 60.0)
    assert pooled.has_available_credential("gpt-5.6-luna") is False
    assert await pooled.get_token(model="gpt-5.6-luna") is None
    # ... so the last seat may be probed once the interval elapses, and then
    # the pool backs off again instead of hammering a real quota window.
    pooled._pool_probe_at = 0.0
    assert pooled.has_available_credential("gpt-5.6-luna") is True
    assert await pooled.get_token(model="gpt-5.6-luna") == "tok-a"
    assert pooled.has_available_credential("gpt-5.6-luna") is False
    assert await pooled.get_token(model="gpt-5.6-luna") is None

@pytest.mark.asyncio
async def test_codex_quota_cooldown_keeps_other_accounts_available():
    """A quota window belongs to one account, never the Codex route."""
    from tusker_gateway.passthrough import CodexTokenRotator

    rotator = CodexTokenRotator([
        {"access_token": "account-a", "account_user_id": "seat-a"},
        {"access_token": "account-b", "account_user_id": "seat-b"},
    ])
    rotator.cooldown_credential(rotator.fingerprint("account-a"), 60.0)

    assert await rotator.get_token(model="gpt-5.6-luna") == "account-b"
    assert rotator.has_available_credential("gpt-5.6-luna")
    assert not rotator.credential_available(rotator.fingerprint("account-a"))

@pytest.mark.asyncio
async def test_codex_cooldown_follows_account_identity_after_token_rotation():
    from tusker_gateway.passthrough import CodexTokenRotator
    rotator = CodexTokenRotator([
        {"access_token": "old-token", "account_user_id": "seat-a"},
        {"access_token": "other-token", "account_user_id": "seat-b"},
    ])
    identity = rotator._credential_identity(rotator._creds[0], "old-token")
    rotator.cooldown_credential(
        rotator.fingerprint("old-token"), 60.0, identity=identity
    )
    rotator.reload([
        {"access_token": "new-token", "account_user_id": "seat-a"},
        {"access_token": "other-token", "account_user_id": "seat-b"},
    ])

    assert await rotator.get_token(model="gpt-5.6-luna") == "other-token"



@pytest.mark.asyncio
async def test_codex_without_credential_fails_before_sending_request(
    mock_http, quality_db, caplog,
):
    """An empty credential pool must not spend a request that can only 401.

    A tokenless call comes back 401, which the request path logs as an upstream
    auth failure - it reads as a broken credential while the pool is simply
    empty, e.g. while it reloads after a restart.
    """
    from tusker_gateway import passthrough as passthrough_module

    passthrough_module._OAUTH_NO_CREDENTIAL_LOGGED_AT.clear()
    client = PassthroughClient(_codex_config_without_credentials(), quality_db, mock_http)
    mock_http.request = AsyncMock()

    with caplog.at_level("WARNING", logger="tusker_gateway.passthrough"):
        with pytest.raises(ProviderError) as excinfo:
            await client._chat_codex(
                provider="openai-codex",
                model="gpt-5.6-luna",
                messages=[{"role": "user", "content": "hello"}],
                stream=False,
                api_key=None,
            )

    assert excinfo.value.code == "oauth_credential_unavailable"
    assert excinfo.value.upstream_status == 503
    assert mock_http.request.await_count == 0
    assert [r.levelname for r in caplog.records if r.levelno >= 40] == []
    warnings = [r for r in caplog.records if "oauth credential unavailable" in r.getMessage()]
    assert len(warnings) == 1


@pytest.mark.asyncio
async def test_codex_unavailable_warning_is_rate_limited(mock_http, quality_db, caplog):
    """A restart burst must not emit one warning per failed request."""
    from tusker_gateway import passthrough as passthrough_module

    passthrough_module._OAUTH_NO_CREDENTIAL_LOGGED_AT.clear()
    client = PassthroughClient(_codex_config_without_credentials(), quality_db, mock_http)
    mock_http.request = AsyncMock()

    with caplog.at_level("WARNING", logger="tusker_gateway.passthrough"):
        for _ in range(5):
            with pytest.raises(ProviderError):
                await client._chat_codex(
                    provider="openai-codex",
                    model="gpt-5.6-luna",
                    messages=[{"role": "user", "content": "hello"}],
                    stream=False,
                    api_key=None,
                )

    warnings = [r for r in caplog.records if "oauth credential unavailable" in r.getMessage()]
    assert len(warnings) == 1


@pytest.mark.asyncio
async def test_codex_static_provider_key_used_when_credential_pool_empty(
    mock_http, quality_db,
):
    """A static provider key is the credential source when the pool is empty.

    ``CodexAuthenticator`` prefers ``provider_api_keys[provider]`` over the
    rotator, so the empty-pool guard must not fire when one is configured:
    blocking there would break a route that can still authenticate.
    """
    config = _codex_config_without_credentials()
    config["provider_api_keys"] = {"openai-codex": "static-codex-key"}
    client = PassthroughClient(config, quality_db, mock_http)
    response = MagicMock()
    response.status = 400
    response.headers = {}
    response.text = AsyncMock(return_value='{"error":{"message":"bad request"}}')
    response.release = MagicMock()
    mock_http.request = AsyncMock(return_value=response)

    with pytest.raises(ProviderError) as excinfo:
        await client._chat_codex(
            provider="openai-codex",
            model="gpt-5.6-luna",
            messages=[{"role": "user", "content": "hello"}],
            stream=False,
            api_key=None,
            endpoint={
                "base_url": "http://127.0.0.1:9",
                "chat_path": "/responses",
                "auth_type": "codex",
            },
        )

    assert excinfo.value.code != "oauth_credential_unavailable"
    assert mock_http.request.await_count == 1
    headers = mock_http.request.await_args.kwargs["headers"]
    assert headers["Authorization"] == "Bearer static-codex-key"


@pytest.mark.asyncio
async def test_codex_rotator_advance_moves_to_next():
    """advance() should explicitly skip the next scheduled credential."""
    from tusker_gateway.passthrough import CodexTokenRotator
    creds = [{"token": "t1"}, {"token": "t2"}, {"token": "t3"}]
    rotator = CodexTokenRotator(creds)
    assert await rotator.get_token() == "t1"
    await rotator.advance()
    assert await rotator.get_token() == "t3"


@pytest.mark.asyncio
async def test_codex_rotator_advance_noop_for_single_credential():
    """Advance() on a single-credential rotator is a no-op (size > 1 guard)."""
    from tusker_gateway.passthrough import CodexTokenRotator
    rotator = CodexTokenRotator([{"token": "only"}])
    await rotator.advance()
    assert await rotator.get_token() == "only"


# ---------------------------------------------------------------------------
# Codex error path: a non-2xx response must leave the round-robin cursor on
# the next credential. The request already reserved the next slot, so the
# error handler must not advance a second time and skip a credential.
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_chat_codex_uses_next_rotator_credential_after_4xx():
    """A 4xx must leave the next round-robin credential ready for use."""
    from unittest.mock import AsyncMock, MagicMock

    from tusker_gateway.passthrough import CodexTokenRotator, PassthroughClient

    rotator = CodexTokenRotator([
        {"access_token": "tok-a", "expires_at_ms": 9999999999999},
        {"access_token": "tok-b", "expires_at_ms": 9999999999999},
    ])
    client = PassthroughClient.__new__(PassthroughClient)  # bypass __init__
    client._codex_rotator = rotator
    client._config = {"quality_db_path": "/tmp/q.db"}
    client._http = MagicMock()

    # Build a fake 400 response.
    fake_resp = MagicMock()
    fake_resp.status = 400
    fake_resp.text = AsyncMock(return_value='{"detail":"model not supported"}')

    class FakeHTTPRequest:
        async def __call__(self, *_a, **_kw):
            return fake_resp

    client._http.request = FakeHTTPRequest()

    with pytest.raises(Exception):
        await client._chat_codex(
            provider="openai-codex",
            model="gpt-5.4",
            messages=[{"role": "user", "content": "ok"}],
            stream=False,
            api_key=None,
        )
    assert await rotator.get_token() == "tok-b"


@pytest.mark.asyncio
async def test_stream_error_envelope_is_raised_before_stream_is_returned(
    mock_http, quality_db, tmp_path,
):
    """HTTP-200 SSE provider errors must remain eligible for pool fallback."""
    response = MagicMock()
    response.status = 200
    response.url = "https://upstream.example/v1/chat/completions"
    response.content = _AsyncChunks([
        b'data: {"choices":[{"delta":{"role":"assistant"}}]}\n\n',
        b'data: {"error":{"message":"Upstream error from Nvidia: '
        b'ResourceExhausted: Worker local total request limit reached (16/16)",'
        b'"code":502}}\n\n',
    ])
    response.release = MagicMock()
    mock_http.request = AsyncMock(return_value=response)
    config = _base_config(quality_db_path=str(tmp_path / "quality.db"))
    client = PassthroughClient(config, quality_db, mock_http)

    with pytest.raises(ProviderError) as caught:
        await client.chat(
            "openrouter",
            "nvidia/test-model",
            [{"role": "user", "content": "hello"}],
            stream=True,
        )

    assert caught.value.upstream_status == 502
    assert "ResourceExhausted" in caught.value.message
    assert response.release.called


@pytest.mark.asyncio
async def test_stream_prefetch_preserves_successful_upstream_bytes(
    mock_http, quality_db, tmp_path,
):
    """Prefetching an ordinary SSE event must not change stream bytes."""
    response = MagicMock()
    response.status = 200
    response.url = "https://upstream.example/v1/chat/completions"
    expected = [
        b'data: {"choices":[{"delta":{"content":"ok"}}]}\n',
        b'\ndata: [DONE]\n\n',
    ]
    response.content = _AsyncChunks(expected)
    response.release = MagicMock()
    mock_http.request = AsyncMock(return_value=response)
    config = _base_config(quality_db_path=str(tmp_path / "quality.db"))
    client = PassthroughClient(config, quality_db, mock_http)

    stream = await client.chat(
        "openrouter",
        "openai/test-model",
        [{"role": "user", "content": "hello"}],
        stream=True,
    )
    output = [chunk async for chunk in stream]

    assert output == expected


@pytest.mark.asyncio
async def test_chat_codex_uses_next_account_after_quota_rate_limit():
    """One account's quota 429 must fail over to a healthy pool entry."""
    from unittest.mock import AsyncMock, MagicMock

    from tusker_gateway.passthrough import CodexTokenRotator, PassthroughClient

    rotator = CodexTokenRotator([
        {"access_token": "tok-a", "expires_at_ms": 9999999999999},
        {"access_token": "tok-b", "expires_at_ms": 9999999999999},
    ])
    client = PassthroughClient.__new__(PassthroughClient)
    client._codex_rotator = rotator
    client._config = {"quality_db_path": "/tmp/q.db"}
    client._http = MagicMock()

    limited = MagicMock()
    limited.status = 429
    limited.headers = {"Retry-After": "60"}
    limited.text = AsyncMock(return_value='{"error":"usage_limit_reached"}')
    success = MagicMock()
    success.status = 200
    success.content = _AsyncChunks([
        b'data: {"type":"response.completed","response":{"output":[{"type":"message",'
        b'"content":[{"type":"output_text","text":"ok"}]}]}}\n\n'
    ])
    client._http.request = AsyncMock(side_effect=[limited, success])

    result = await client._chat_codex(
        provider="openai-codex",
        model="gpt-5.4",
        messages=[{"role": "user", "content": "ok"}],
        stream=False,
        api_key=None,
    )

    assert result["choices"][0]["message"]["content"] == "ok"
    assert client._http.request.await_count == 2
    assert [
        call.kwargs["headers"]["Authorization"]
        for call in client._http.request.await_args_list
    ] == ["Bearer tok-a", "Bearer tok-b"]
    assert not rotator.credential_available(rotator.fingerprint("tok-a"))
    assert rotator.has_available_credential("gpt-5.4")

@pytest.mark.asyncio
async def test_chat_codex_account_quota_does_not_cool_model_route():
    """Exhausting one account must not quarantine the shared Codex route."""
    from unittest.mock import AsyncMock, MagicMock

    from tusker_gateway.cooldown import global_tracker
    from tusker_gateway.errors import RateLimitError
    from tusker_gateway.passthrough import CodexTokenRotator, PassthroughClient

    rotator = CodexTokenRotator([
        {"access_token": "only-account", "expires_at_ms": 9999999999999},
    ])
    client = PassthroughClient.__new__(PassthroughClient)
    client._codex_rotator = rotator
    client._config = {"quality_db_path": "/tmp/q.db"}
    client._http = MagicMock()
    response = MagicMock()
    response.status = 429
    response.headers = {"Retry-After": "60"}
    response.text = AsyncMock(return_value='{"error":"usage_limit_reached"}')
    client._http.request = AsyncMock(return_value=response)

    with pytest.raises(RateLimitError):
        await client._chat_codex(
            provider="openai-codex",
            model="gpt-5.6-luna",
            messages=[{"role": "user", "content": "ok"}],
            stream=False,
            api_key=None,
        )

    assert not global_tracker().is_cooldown("openai-codex", "gpt-5.6-luna")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("status_code", "quality_failure_expected"),
    [(429, False), (502, True)],
)
async def test_stream_http_error_penalizes_quality_only_outside_429(
    mock_http, quality_db, tmp_path, status_code, quality_failure_expected,
):
    """Rate limits don't score the model; ordinary upstream failures still do."""
    class RecordingQuality:
        def __init__(self):
            self.records = []

        async def record(self, provider, model, success, latency_ms):
            self.records.append((provider, model, success, latency_ms))

    response = MagicMock()
    response.status = 200
    response.url = "https://upstream.example/v1/chat/completions"
    response.content = _AsyncChunks([
        (
            f'data: {{"error":{{"statusCode":{status_code},'
            f'"message":"upstream status {status_code}"}}}}\n\n'
        ).encode(),
    ])
    response.release = MagicMock()
    mock_http.request = AsyncMock(return_value=response)
    config = _base_config(quality_db_path=str(tmp_path / "quality.db"))
    client = PassthroughClient(config, quality_db, mock_http)
    recording_quality = RecordingQuality()
    client._quality = recording_quality

    with pytest.raises(ProviderError) as caught:
        await client.chat(
            "synthetic",
            "hf:deepseek-ai/DeepSeek-V4.1-Flash-1017",
            [{"role": "user", "content": "hello"}],
            stream=True,
        )

    assert caught.value.upstream_status == status_code
    assert bool(recording_quality.records) is quality_failure_expected
    if quality_failure_expected:
        assert recording_quality.records[0][:3] == (
            "synthetic", "hf:deepseek-ai/DeepSeek-V4.1-Flash-1017", False
        )
    totals = client._usage.status()["totals"]
    assert totals["requests"] == 1
    assert totals["failures"] == 1
    assert response.release.called


@pytest.mark.asyncio
async def test_passthrough_client_reuses_shared_rotator(mock_http, quality_db):
    """Short-lived request clients must share the app-level credential cursor."""
    from tusker_gateway.passthrough import CodexTokenRotator

    shared = CodexTokenRotator([
        {"token": "t1"},
        {"token": "t2"},
    ])
    rotators = {"openai-codex": shared}
    first = PassthroughClient(
        _base_config(), quality_db, mock_http, credential_rotators=rotators,
    )
    second = PassthroughClient(
        _base_config(), quality_db, mock_http, credential_rotators=rotators,
    )

    assert first._rotator_for("openai-codex") is shared
    assert second._rotator_for("openai-codex") is shared
    assert await first._rotator_for("openai-codex").get_token() == "t1"
    assert await second._rotator_for("openai-codex").get_token() == "t2"


@pytest.mark.asyncio
async def test_parse_codex_sse_assembles_item_id_argument_events():
    """Responses argument events use item_id and publish a final done value."""
    client = PassthroughClient.__new__(PassthroughClient)
    arguments = '{"path":"/tmp"}'
    events = [
        {
            "type": "response.output_item.added",
            "item": {
                "type": "function_call",
                "id": "fc_1",
                "call_id": "call_1",
                "name": "read",
                "arguments": "",
            },
        },
        {
            "type": "response.function_call_arguments.delta",
            "item_id": "fc_1",
            "delta": '{"path":',
        },
        {
            "type": "response.function_call_arguments.delta",
            "item_id": "fc_1",
            "delta": '"/tmp"}',
        },
        {
            "type": "response.function_call_arguments.done",
            "item_id": "fc_1",
            "arguments": arguments,
        },
        {
            "type": "response.output_item.done",
            "item": {
                "type": "function_call",
                "id": "fc_1",
                "call_id": "call_1",
                "name": "read",
                "arguments": arguments,
            },
        },
        {
            "type": "response.completed",
            "response": {"usage": {"input_tokens": 1, "output_tokens": 1}},
        },
    ]
    response = MagicMock()
    response.content = _AsyncChunks(
        [f"data: {json.dumps(event)}\n\n".encode() for event in events]
    )

    result = await client._parse_codex_sse_async(response)

    message = result["choices"][0]["message"]
    assert message["tool_calls"] == [{
        "id": "call_1",
        "type": "function",
        "function": {"name": "read", "arguments": arguments},
    }]
    assert result["usage"] == {"input_tokens": 1, "output_tokens": 1}


@pytest.mark.asyncio
async def test_parse_codex_sse_recovers_text_from_terminal_output_items():
    """Responses providers may put the only answer in response.completed."""
    client = PassthroughClient.__new__(PassthroughClient)
    events = [{
        "type": "response.completed",
        "response": {
            "output": [{
                "type": "message",
                "content": [{"type": "output_text", "text": "terminal answer"}],
            }],
            "usage": {"input_tokens": 2, "output_tokens": 3},
        },
    }]
    response = MagicMock()
    response.content = _AsyncChunks(
        [f"data: {json.dumps(event)}\n\n".encode() for event in events]
    )

    result = await client._parse_codex_sse_async(response)

    assert result["choices"][0]["message"]["content"] == "terminal answer"
    assert result["usage"] == {"input_tokens": 2, "output_tokens": 3}


@pytest.mark.asyncio
async def test_parse_codex_sse_recovers_tool_call_from_incomplete_response():
    """Incomplete Responses can still contain an actionable tool call.

    Reasoning models may hit an output limit after deciding on a tool call;
    the parser must not discard the terminal output items, or the gateway
    misclassifies the turn as reasoning-only/empty.
    """
    client = PassthroughClient.__new__(PassthroughClient)
    events = [{
        "type": "response.incomplete",
        "response": {
            "status": "incomplete",
            "incomplete_details": {"reason": "max_output_tokens"},
            "output": [{
                "type": "function_call",
                "id": "fc_1",
                "call_id": "call_1",
                "name": "bash",
                "arguments": '{"command":"ls"}',
            }],
            "usage": {"input_tokens": 10, "output_tokens": 20},
        },
    }]
    response = MagicMock()
    response.content = _AsyncChunks(
        [f"data: {json.dumps(event)}\n\n".encode() for event in events]
    )

    result = await client._parse_codex_sse_async(response)

    message = result["choices"][0]["message"]
    assert message["tool_calls"] == [{
        "id": "call_1",
        "type": "function",
        "function": {"name": "bash", "arguments": '{"command":"ls"}'},
    }]
    assert result["usage"] == {"input_tokens": 10, "output_tokens": 20}


@pytest.mark.asyncio
async def test_parse_codex_sse_recovers_message_from_incomplete_response():
    """Incomplete Responses may carry a final message in output items."""
    client = PassthroughClient.__new__(PassthroughClient)
    events = [{
        "type": "response.incomplete",
        "response": {
            "status": "incomplete",
            "incomplete_details": {"reason": "max_output_tokens"},
            "output": [{
                "type": "message",
                "content": [{"type": "output_text", "text": "partial but useful"}],
            }],
            "usage": {"input_tokens": 3, "output_tokens": 4},
        },
    }]
    response = MagicMock()
    response.content = _AsyncChunks(
        [f"data: {json.dumps(event)}\n\n".encode() for event in events]
    )

    result = await client._parse_codex_sse_async(response)

    assert result["choices"][0]["message"]["content"] == "partial but useful"


@pytest.mark.asyncio
async def test_chat_codex_preserves_tool_turns_in_responses_input():
    """A Responses request must include prior calls and their tool outputs."""
    from tusker_gateway.passthrough import CodexTokenRotator, PassthroughClient

    client = PassthroughClient.__new__(PassthroughClient)
    client._codex_rotator = CodexTokenRotator([
        {"access_token": "tok-a", "expires_at_ms": 9999999999999},
    ])
    client._config = {"quality_db_path": "/tmp/q.db"}
    client._http = MagicMock()
    captured: dict[str, Any] = {}

    class FakeHTTPRequest:
        async def __call__(self, _method, _url, *, headers=None, json=None, timeout=None, **_kw):
            captured["json"] = json
            response = MagicMock()
            response.status = 400
            response.text = AsyncMock(return_value='{"detail":"request captured"}')
            return response

    client._http.request = FakeHTTPRequest()

    with pytest.raises(Exception):
        await client._chat_codex(
            provider="openai-codex",
            model="gpt-5.6-luna",
            messages=[
                {"role": "user", "content": "inspect"},
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [{
                        "id": "call-read",
                        "type": "function",
                        "function": {
                            "name": "read",
                            "arguments": '{"path":"package.json"}',
                        },
                    }],
                },
                {
                    "role": "tool",
                    "tool_call_id": "call-read",
                    "content": "package contents",
                },
                {"role": "user", "content": "continue"},
            ],
            stream=True,
            api_key=None,
        )

    assert captured["json"]["input"] == [
        {
            "role": "user",
            "content": [{"type": "input_text", "text": "inspect"}],
        },
        {
            "type": "function_call",
            "call_id": "call-read",
            "name": "read",
            "arguments": '{"path":"package.json"}',
        },
        {
            "type": "function_call_output",
            "call_id": "call-read",
            "output": "package contents",
        },
        {
            "role": "user",
            "content": [{"type": "input_text", "text": "continue"}],
        },
    ]


@pytest.mark.parametrize(
    ("extra_body", "expected_effort"),
    [
        ({"reasoning_effort": "high"}, "high"),
        ({"reasoning_effort": "minimal"}, "low"),
        ({"reasoning_effort": "maximal"}, "max"),
        ({"reasoning": {"effort": "minimal"}}, "low"),
    ],
)
@pytest.mark.asyncio
async def test_chat_codex_folds_reasoning_effort_into_reasoning_object(
    extra_body, expected_effort,
):
    """_chat_codex must fold the chat-completions `reasoning_effort` top-level
    field into the Codex Responses API's nested `reasoning.effort` so the
    request isn't rejected with "Unsupported parameter: reasoning_effort".
    """
    from unittest.mock import AsyncMock, MagicMock

    from tusker_gateway.passthrough import CodexTokenRotator, PassthroughClient

    rotator = CodexTokenRotator([
        {"access_token": "tok-a", "expires_at_ms": 9999999999999},
    ])

    client = PassthroughClient.__new__(PassthroughClient)  # bypass __init__
    client._codex_rotator = rotator
    client._config = {"quality_db_path": "/tmp/q.db"}
    client._http = MagicMock()

    captured: dict = {}

    class FakeHTTPRequest:
        async def __call__(self, _method, _url, *, headers=None, json=None, timeout=None, **_kw):
            captured["headers"] = headers
            captured["json"] = json
            resp = MagicMock()
            resp.status = 400
            resp.text = AsyncMock(return_value='{"detail":"ignored for test"}')
            return resp

    client._http.request = FakeHTTPRequest()

    with pytest.raises(Exception):
        await client._chat_codex(
            provider="openai-codex",
            model="gpt-5.4-mini",
            messages=[{"role": "user", "content": "ok"}],
            stream=False,
            api_key=None,
            extra_body=extra_body,
        )

    body = captured["json"]
    # The flat chat-completions field must be folded into the nested object.
    assert "reasoning_effort" not in body
    assert body["reasoning"] == {"effort": expected_effort, "summary": "auto"}


def test_payment_required_stream_failure_uses_quota_cooldown(monkeypatch):
    """A quota-gated upstream must not be retried on every stream attempt."""
    monkeypatch.delenv("TUSKER_RETRY_QUOTA_COOLDOWN", raising=False)
    monkeypatch.delenv("TUSKER_UPSTREAM_FAILURE_COOLDOWN_SECS", raising=False)
    exc = ProviderError("upstream payment required", code="provider_error")
    exc.upstream_status = 402
    exc.upstream_body = "Payment required to access this resource"

    assert _upstream_failure_cooldown_seconds(exc) == 3600.0

    transient = ProviderError("upstream capacity unavailable", code="provider_error")
    transient.upstream_status = 503
    transient.upstream_body = "provider capacity unavailable"
    assert _upstream_failure_cooldown_seconds(transient) == 60.0


@pytest.mark.asyncio
async def test_chat_codex_preserves_explicit_tool_choice():
    """Codex must honor a caller's required/specific tool selection."""
    from unittest.mock import AsyncMock, MagicMock

    from tusker_gateway.passthrough import CodexTokenRotator, PassthroughClient

    client = PassthroughClient.__new__(PassthroughClient)
    client._codex_rotator = CodexTokenRotator([
        {"access_token": "tok-a", "expires_at_ms": 9999999999999},
    ])
    client._config = {"quality_db_path": "/tmp/q.db"}
    client._http = MagicMock()
    captured: dict = {}

    class FakeHTTPRequest:
        async def __call__(self, _method, _url, *, headers=None, json=None, timeout=None, **_kw):
            captured["json"] = json
            resp = MagicMock()
            resp.status = 400
            resp.text = AsyncMock(return_value='{"detail":"ignored for test"}')
            return resp

    client._http.request = FakeHTTPRequest()

    with pytest.raises(Exception):
        await client._chat_codex(
            provider="openai-codex",
            model="gpt-5.4-mini",
            messages=[{"role": "user", "content": "run it"}],
            stream=False,
            api_key=None,
            tools=[{"function": {"name": "bash"}}],
            tool_choice="required",
        )

    assert captured["json"]["tool_choice"] == "required"


@pytest.mark.asyncio
async def test_chat_codex_translates_chat_tool_choice_for_responses():
    """Responses API uses a top-level function name for named choices."""
    from unittest.mock import AsyncMock, MagicMock

    from tusker_gateway.passthrough import CodexTokenRotator, PassthroughClient

    client = PassthroughClient.__new__(PassthroughClient)
    client._codex_rotator = CodexTokenRotator([
        {"access_token": "tok-a", "expires_at_ms": 9999999999999},
    ])
    client._config = {"quality_db_path": "/tmp/q.db"}
    client._http = MagicMock()
    captured: dict = {}

    class FakeHTTPRequest:
        async def __call__(self, _method, _url, *, headers=None, json=None, timeout=None, **_kw):
            captured["json"] = json
            resp = MagicMock()
            resp.status = 400
            resp.text = AsyncMock(return_value='{"detail":"ignored for test"}')
            return resp

    client._http.request = FakeHTTPRequest()

    with pytest.raises(Exception):
        await client._chat_codex(
            provider="openai-codex",
            model="gpt-5.4-mini",
            messages=[{"role": "user", "content": "run it"}],
            stream=False,
            api_key=None,
            tools=[{"function": {"name": "bash"}}],
            tool_choice={"type": "function", "function": {"name": "bash"}},
        )

    assert captured["json"]["tool_choice"] == {"type": "function", "name": "bash"}


@pytest.mark.asyncio
async def test_chat_codex_drops_max_tokens_params():
    """_chat_codex must drop chat-only fields rejected by Responses.

    The Codex backend rejects max-token flavours and sampling controls rather
    than ignoring them, so the adapter lets the Responses model use defaults.
    """
    from unittest.mock import AsyncMock, MagicMock

    from tusker_gateway.passthrough import CodexTokenRotator, PassthroughClient

    rotator = CodexTokenRotator([
        {"access_token": "tok-a", "expires_at_ms": 9999999999999},
    ])

    client = PassthroughClient.__new__(PassthroughClient)
    client._codex_rotator = rotator
    client._config = {"quality_db_path": "/tmp/q.db"}
    client._http = MagicMock()

    captured: dict = {}

    class FakeHTTPRequest:
        async def __call__(self, _method, _url, *, headers=None, json=None, timeout=None, **_kw):
            captured["json"] = json
            resp = MagicMock()
            resp.status = 400
            resp.text = AsyncMock(return_value='{"detail":"ignored"}')
            return resp

    client._http.request = FakeHTTPRequest()

    with pytest.raises(Exception):
        await client._chat_codex(
            provider="openai-codex",
            model="gpt-5.4-mini",
            messages=[{"role": "user", "content": "ok"}],
            stream=False,
            api_key=None,
            extra_body={
                "max_tokens": 256,
                "max_completion_tokens": 512,
                "max_output_tokens": 1024,
                "stream_options": {"include_usage": True},
                "temperature": 0.7,
                "top_p": 0.9,
                "presence_penalty": 0.1,
                "frequency_penalty": 0.1,
                "stop": ["DONE"],
                "seed": 7,
                "n": 1,
                "logprobs": True,
                "top_logprobs": 2,
            },
        )

    body = captured["json"]
    assert "max_tokens" not in body
    assert "max_completion_tokens" not in body
    assert "max_output_tokens" not in body
    # stream_options is a chat-completions-only field that the Codex
    # Responses backend rejects as "Unknown parameter".
    assert "stream_options" not in body
    for field in (
        "temperature",
        "top_p",
        "presence_penalty",
        "frequency_penalty",
        "stop",
        "seed",
        "n",
        "logprobs",
        "top_logprobs",
    ):
        assert field not in body


@pytest.mark.parametrize(
    ("response_format", "expected_format"),
    [
        (
            {"type": "json_object"},
            {"type": "json_object"},
        ),
        (
            {
                "type": "json_schema",
                "json_schema": {
                    "name": "answer",
                    "strict": True,
                    "schema": {
                        "type": "object",
                        "properties": {"ok": {"type": "boolean"}},
                        "required": ["ok"],
                        "additionalProperties": False,
                    },
                },
            },
            {
                "type": "json_schema",
                "name": "answer",
                "strict": True,
                "schema": {
                    "type": "object",
                    "properties": {"ok": {"type": "boolean"}},
                    "required": ["ok"],
                    "additionalProperties": False,
                },
            },
        ),
    ],
)
@pytest.mark.asyncio
async def test_chat_codex_maps_response_format_to_responses_text(
    response_format, expected_format
):
    """Chat structured-output requests must use Responses ``text.format``."""
    from unittest.mock import AsyncMock, MagicMock

    from tusker_gateway.passthrough import CodexTokenRotator, PassthroughClient

    client = PassthroughClient.__new__(PassthroughClient)
    client._codex_rotator = CodexTokenRotator([
        {"access_token": "tok-a", "expires_at_ms": 9999999999999},
    ])
    client._config = {"quality_db_path": "/tmp/q.db"}
    client._http = MagicMock()
    captured: dict = {}

    class FakeHTTPRequest:
        async def __call__(self, _method, _url, *, headers=None, json=None, timeout=None, **_kw):
            captured["json"] = json
            resp = MagicMock()
            resp.status = 400
            resp.text = AsyncMock(return_value='{"detail":"ignored"}')
            return resp

    client._http.request = FakeHTTPRequest()

    with pytest.raises(Exception):
        await client._chat_codex(
            provider="openai-codex",
            model="gpt-5.6-luna",
            messages=[{"role": "user", "content": "return JSON"}],
            stream=False,
            api_key=None,
            extra_body={"response_format": response_format},
        )

    body = captured["json"]
    assert "response_format" not in body
    assert body["text"]["format"] == expected_format


# ---------------------------------------------------------------------------
# LIVE smoke: openrouter (requires OPENROUTER_API_KEY in env)
# ---------------------------------------------------------------------------

OPENROUTER_KEY = os.environ.get("OPENROUTER_API_KEY", "")
openrouter_live = pytest.mark.skipif(
    not OPENROUTER_KEY,
    reason="OPENROUTER_API_KEY not set",
)


@openrouter_live
@pytest.mark.asyncio
async def test_live_openrouter_chat():
    """Real OpenRouter call with openai/gpt-4o-mini."""
    import aiohttp
    from tusker_gateway.quality import QualityDB as QDB

    with tempfile.TemporaryDirectory() as tmpdir:
        config = _base_config(
            provider_api_keys={"openrouter": OPENROUTER_KEY},
            quality_db_path=os.path.join(tmpdir, "q.db"),
        )
        qdb = QDB(config["quality_db_path"])
        async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=30)) as session:
            client = PassthroughClient(config, qdb, session)
            result = await client.chat(
                "openrouter", "openai/gpt-4o-mini",
                [{"role": "user", "content": "Say exactly: PROVIDER_TEST_OK"}],
                stream=False,
            )
        assert "choices" in result
        content = result["choices"][0]["message"]["content"]
        assert "PROVIDER_TEST_OK" in content, f"Unexpected: {content}"


@openrouter_live
@pytest.mark.asyncio
async def test_live_openrouter_stream():
    """Real OpenRouter streaming call."""
    import aiohttp
    from tusker_gateway.quality import QualityDB as QDB

    with tempfile.TemporaryDirectory() as tmpdir:
        config = _base_config(
            provider_api_keys={"openrouter": OPENROUTER_KEY},
            quality_db_path=os.path.join(tmpdir, "q.db"),
        )
        qdb = QDB(config["quality_db_path"])
        async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=30)) as session:
            client = PassthroughClient(config, qdb, session)
            stream = await client.chat(
                "openrouter", "openai/gpt-4o-mini",
                [{"role": "user", "content": "Say exactly: STREAM_TEST_OK"}],
                stream=True,
            )
            chunks = []
            async for chunk in stream:
                chunks.append(chunk)
        body = b"".join(chunks)
        assert b"[DONE]" in body
        assert b"data:" in body

# ---------------------------------------------------------------------------
# Endpoint precedence: runtime config override wins over PROVIDER_ENDPOINTS
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
async def test_runtime_config_overrides_provider_endpoints(tmp_path, stream):
    """Runtime config for an existing provider must win over PROVIDER_ENDPOINTS.
    A real loopback server proves the override URL is contacted and that the
    upstream body carries a bare model name (not provider-prefixed)."""
    import aiohttp
    from tusker_gateway.quality import QualityDB as QDB

    seen_body: dict = {}

    async def handler(request: aiohttp.web.Request) -> aiohttp.web.Response:
        body = await request.json()
        seen_body.update(body)
        if stream:
            return aiohttp.web.Response(
                text='data: {"choices":[{"delta":{"content":"hi"}}]}\n\ndata: [DONE]\n\n',
                content_type="text/event-stream",
            )
        return aiohttp.web.json_response({
            "choices": [{"message": {"role": "assistant", "content": "hi"}}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1},
        })

    app = aiohttp.web.Application()
    app.router.add_post("/v1/chat/completions", handler)

    runner = aiohttp.web.AppRunner(app)
    await runner.setup()
    port = 0
    for p in range(9100, 9200):
        try:
            site = aiohttp.web.TCPSite(runner, "127.0.0.1", p)
            await site.start()
            port = p
            break
        except OSError:
            continue
    else:
        raise RuntimeError("no port available")

    try:
        config = _base_config(
            providers={
                "local-llm": {
                    "base_url": f"http://127.0.0.1:{port}",
                    "chat_path": "/v1/chat/completions",
                    "auth_type": "bearer",
                }
            },
            quality_db_path=str(tmp_path / "q.db"),
        )
        qdb = QDB(config["quality_db_path"])
        async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=30)) as session:
            client = PassthroughClient(config, qdb, session)
            if stream:
                result = await client.chat(
                    "local-llm", "llama3",
                    [{"role": "user", "content": "hi"}],
                    stream=True,
                )
                chunks = [chunk async for chunk in result]
                assert b"hi" in chunks[0]
            else:
                result = await client.chat(
                    "local-llm", "llama3",
                    [{"role": "user", "content": "hi"}],
                    stream=False,
                )
                assert result["choices"][0]["message"]["content"] == "hi"
        # Server was contacted and received the bare model name
        assert "model" in seen_body
        assert seen_body["model"] == "llama3"
    finally:
        await runner.cleanup()


# ---------------------------------------------------------------------------
# APIM reasoning models require `max_completion_tokens`, not `max_tokens`
# ---------------------------------------------------------------------------

class TestCompletionTokensParam:
    """Azure APIM's reasoning deployments reject the legacy `max_tokens` name."""

    def test_apim_max_tokens_renamed(self):
        from tusker_gateway.passthrough import _rename_max_tokens_for_provider

        body = {"model": "gpt-5.6-luna", "max_tokens": 256}
        _rename_max_tokens_for_provider(body, "apim")
        assert body["max_completion_tokens"] == 256
        assert "max_tokens" not in body

    def test_apim_case_insensitive(self):
        from tusker_gateway.passthrough import _rename_max_tokens_for_provider

        body = {"max_tokens": 64}
        _rename_max_tokens_for_provider(body, "APIM")
        assert body == {"max_completion_tokens": 64}

    def test_apim_explicit_completion_tokens_wins(self):
        from tusker_gateway.passthrough import _rename_max_tokens_for_provider

        body = {"max_tokens": 64, "max_completion_tokens": 512}
        _rename_max_tokens_for_provider(body, "apim")
        assert body == {"max_tokens": 64, "max_completion_tokens": 512}

    def test_apim_without_token_limit_untouched(self):
        from tusker_gateway.passthrough import _rename_max_tokens_for_provider

        body = {"model": "gpt-5.6-luna", "messages": []}
        _rename_max_tokens_for_provider(body, "apim")
        assert body == {"model": "gpt-5.6-luna", "messages": []}

    def test_other_providers_keep_max_tokens(self):
        from tusker_gateway.passthrough import _rename_max_tokens_for_provider

        body = {"max_tokens": 128}
        _rename_max_tokens_for_provider(body, "openrouter")
        assert body == {"max_tokens": 128}

class TestApimLunaTemperatureCompatibility:
    @pytest.mark.parametrize("temperature", [0, 0.2, 1])
    def test_apim_luna_temperature_is_stripped(self, temperature):
        from tusker_gateway.passthrough import _strip_apim_luna_temperature

        body = {"model": "gpt-5.6-luna-2026-07-09", "temperature": temperature}
        _strip_apim_luna_temperature(body, "apim")
        assert "temperature" not in body

    def test_other_routes_keep_temperature(self):
        from tusker_gateway.passthrough import _strip_apim_luna_temperature

        same_model = {"model": "gpt-5.6-luna", "temperature": 0.2}
        other_model = {"model": "gpt-5.4-mini", "temperature": 0.2}
        _strip_apim_luna_temperature(same_model, "openrouter")
        _strip_apim_luna_temperature(other_model, "apim")
        assert same_model["temperature"] == other_model["temperature"] == 0.2


class TestApimToolReasoningCompatibility:
    def test_gpt6_function_tools_disable_unsupported_reasoning_effort(self):
        from tusker_gateway.passthrough import _adapt_apim_tool_reasoning

        body = {
            "model": "gpt-6-luna",
            "reasoning_effort": "high",
            "tools": [{"type": "function", "function": {"name": "bash"}}],
        }
        _adapt_apim_tool_reasoning(body, "apim")
        assert body["reasoning_effort"] == "none"

    def test_apim_gpt6_without_function_tools_keeps_reasoning(self):
        from tusker_gateway.passthrough import _adapt_apim_tool_reasoning

        body = {"model": "gpt-6-luna", "reasoning_effort": "high", "tools": []}
        _adapt_apim_tool_reasoning(body, "apim")
        assert body["reasoning_effort"] == "high"

    def test_apim_gpt6_without_reasoning_setting_defaults_to_none(self):
        from tusker_gateway.passthrough import _adapt_apim_tool_reasoning

        body = {
            "model": "gpt-6-luna",
            "tools": [{"type": "function", "function": {"name": "bash"}}],
        }
        _adapt_apim_tool_reasoning(body, "apim")
        assert body["reasoning_effort"] == "none"

    def test_apim_gpt6_explicit_none_is_preserved(self):
        from tusker_gateway.passthrough import _adapt_apim_tool_reasoning

        body = {
            "model": "gpt-6-luna",
            "reasoning_effort": "none",
            "tools": [{"type": "function", "function": {"name": "bash"}}],
        }
        _adapt_apim_tool_reasoning(body, "apim")
        assert body["reasoning_effort"] == "none"

    def test_other_provider_and_unmapped_apim_models_are_unchanged(self):
        from tusker_gateway.passthrough import _adapt_apim_tool_reasoning

        tool = [{"type": "function", "function": {"name": "bash"}}]
        other_provider = {"model": "gpt-6-luna", "reasoning_effort": "high", "tools": tool}
        other_model = {"model": "gpt-5.4-mini", "reasoning_effort": "high", "tools": tool}
        _adapt_apim_tool_reasoning(other_provider, "openai")
        _adapt_apim_tool_reasoning(other_model, "apim")
        assert other_provider["reasoning_effort"] == other_model["reasoning_effort"] == "high"

    def test_apim_luna_alias_tools_default_to_none(self):
        from tusker_gateway.passthrough import _adapt_apim_tool_reasoning

        tool = [{"type": "function", "function": {"name": "bash"}}]
        body = {"model": "gpt-5.6-luna", "tools": tool}
        _adapt_apim_tool_reasoning(body, "apim")
        assert body["reasoning_effort"] == "none"

    def test_apim_luna_alias_dated_variant_covered(self):
        from tusker_gateway.passthrough import _adapt_apim_tool_reasoning

        tool = [{"type": "function", "function": {"name": "bash"}}]
        body = {"model": "gpt-5.6-luna-2026-07-09", "reasoning_effort": "high", "tools": tool}
        _adapt_apim_tool_reasoning(body, "apim")
        assert body["reasoning_effort"] == "none"

@pytest.mark.asyncio
async def test_codex_expired_seat_with_store_fails_before_sending_request(
    mock_http, quality_db, caplog,
):
    """An expired seat the store cannot recover must not spend a request.

    ``has_available_credential`` admits an expired entry when a store is
    wired, because adoption may recover it. When adoption finds nothing
    newer, the header build produces no ``Authorization`` value; the request
    must fail as an empty pool instead of going upstream to collect a 401.
    """
    from tusker_gateway import passthrough as passthrough_module
    from tusker_gateway.passthrough import CodexTokenRotator

    passthrough_module._OAUTH_NO_CREDENTIAL_LOGGED_AT.clear()
    rotator = CodexTokenRotator(
        [
            {
                "label": "codex-1",
                "account_user_id": "seat-1",
                "access_token": "expired-access",
                "refresh_token": "consumed-refresh",
                "expires_at_ms": int((time.time() - 60) * 1000),
            }
        ],
        provider="openai-codex",
        load_credentials=lambda _provider: None,
    )
    # A permanent OAuth rejection armed the long cooldown, so no refresh runs.
    rotator._refresh_failed_until[0] = time.time() + 86400
    assert rotator.has_available_credential("gpt-5.6-luna") is True

    client = PassthroughClient(
        _base_config(), quality_db, mock_http,
        credential_rotators={"openai-codex": rotator},
    )
    mock_http.request = AsyncMock()

    with caplog.at_level("WARNING", logger="tusker_gateway.passthrough"):
        with pytest.raises(ProviderError) as excinfo:
            await client._chat_codex(
                provider="openai-codex",
                model="gpt-5.6-luna",
                messages=[{"role": "user", "content": "hello"}],
                stream=False,
                api_key=None,
            )

    assert excinfo.value.code == "oauth_credential_unavailable"
    assert excinfo.value.upstream_status == 503
    assert mock_http.request.await_count == 0


@pytest.mark.asyncio
async def test_codex_pool_429_is_not_downgraded_to_a_503(
    mock_http, quality_db, monkeypatch,
):
    """A cooled pool that answers 429 must report 429, not "pool empty".

    The fail-fast guard at the top of the retry loop converted every
    exhausted-attempt state into ``503 oauth_credential_unavailable``. A
    client backs off on a 429 with its Retry-After; a 503 reads as a gateway
    fault and is retried straight back into the same quota window.
    """
    from tusker_gateway.errors import RateLimitError
    from tusker_gateway.passthrough import CodexTokenRotator

    rotator = CodexTokenRotator(
        [
            {"label": "codex-1", "access_token": "access-0", "account_user_id": "user-0"},
            {"label": "codex-2", "access_token": "access-1", "account_user_id": "user-1"},
        ],
        provider="openai-codex",
    )
    for index in range(2):
        rotator.cooldown_credential(rotator.fingerprint(f"access-{index}"), 3600.0)
    # The quarantines are older than one probe interval, so a probe is due.
    rotator._pool_probe_at = 0.0

    client = PassthroughClient(
        _base_config(), quality_db, mock_http,
        credential_rotators={"openai-codex": rotator},
    )
    response = MagicMock()
    response.release = MagicMock()
    mock_http.request = AsyncMock(return_value=response)
    monkeypatch.setattr(
        client,
        "_check_response",
        AsyncMock(
            side_effect=RateLimitError(
                "quota exceeded", headers={"retry-after": "1800"}
            )
        ),
    )

    with pytest.raises(RateLimitError):
        await client._chat_codex(
            provider="openai-codex",
            model="gpt-6-luna",
            messages=[{"role": "user", "content": "hello"}],
            stream=False,
            api_key=None,
        )

    # One probe was spent on the cooled pool, then the route's own verdict was
    # kept instead of being replaced by an empty-pool 503.
    assert mock_http.request.await_count == 1
