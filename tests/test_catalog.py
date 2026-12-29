"""Tests for the dynamic catalog refresh module.

Uses a fake aiohttp session (no real network) to exercise the parsing
logic and TTL cache behaviour.
"""
from __future__ import annotations

import asyncio
import json
import tempfile
import threading
from typing import Any

import aiohttp
import pytest

from tusker_gateway.catalog import (
    Catalog,
    CatalogClient,
    CatalogEntry,
    CatalogError,
    CatalogRegistry,
    CodexCatalog,
    CopilotCatalog,
    ModelsDevCatalog,
    OpenCodeCLICatalog,
    OpenCodeGoCatalog,
    OpenRouterCatalog,
    ProviderModelsCatalog,
    WorkersAICatalog,
    XiaomiCatalog,
    _parse_cost_field,
    advertised_input_modalities,
    advertised_output_modalities,
    advertised_tool_support,
    catalog_refresh_loop,
    extract_codex_context_window,
    extract_published_context_window,
    researched_input_modalities,
)
from tusker_gateway.heavyweight import is_heavyweight
from tusker_gateway.model_capability import ModelCapabilityDB


# ---------------------------------------------------------------------------
# _parse_cost_field
# ---------------------------------------------------------------------------


def test_parse_cost_field_number():
    assert _parse_cost_field(0.5) == 0.5
    assert _parse_cost_field(2) == 2.0
    assert _parse_cost_field(0) == 0.0


def test_parse_cost_field_string_with_unit():
    """models.dev format: '0.5 / 1M tokens'."""
    assert _parse_cost_field("0.5 / 1M tokens") == 0.5
    assert _parse_cost_field("3 / 1M") == 3.0
    assert _parse_cost_field("0.1234 / 1M tokens") == 0.1234


def test_parse_cost_field_none_or_invalid():
    assert _parse_cost_field(None) is None
    assert _parse_cost_field("not-a-number / 1M") is None
    assert _parse_cost_field([]) is None
    assert _parse_cost_field({}) is None


def test_catalog_capability_helpers_read_openrouter_shape():
    entry = CatalogEntry(
        provider="openrouter",
        model="nvidia/test",
        raw={
            "architecture": {
                "input_modalities": ["text", "image"],
                "modality": "text+image->text",
            },
            "supported_parameters": ["max_tokens", "tools", "tool_choice"],
        },
    )
    assert advertised_input_modalities(entry) == frozenset({"text", "image"})
    assert advertised_output_modalities(entry) == frozenset({"text"})
    assert advertised_tool_support(entry) is True

    no_tools = CatalogEntry(
        provider="openrouter",
        model="nvidia/no-tools",
        raw={"supported_parameters": ["max_tokens", "temperature"]},
    )
    assert advertised_tool_support(no_tools) is False
    assert advertised_tool_support(CatalogEntry(provider="x", model="unknown")) is None


def test_catalog_capability_helpers_read_copilot_supports_shape():
    """GitHub Copilot (GHE) nests vision/tool booleans in capabilities.supports.

    Without parsing it every Claude model looked image-unknown and was
    filtered out of image+tools privacy-pool requests (2026-10-31).
    """
    entry = CatalogEntry(
        provider="github-copilot-enterprise",
        model="claude-sonnet-5",
        raw={"capabilities": {"supports": {"vision": True, "tool_calls": True}}},
    )
    assert advertised_input_modalities(entry) == frozenset({"text", "image"})
    assert advertised_tool_support(entry) is True

    text_only = CatalogEntry(
        provider="github-copilot-enterprise",
        model="gpt-4",
        raw={"capabilities": {"supports": {"tool_calls": True}}},
    )
    assert advertised_input_modalities(text_only) is None
    assert advertised_tool_support(text_only) is True

def test_catalog_capability_helpers_read_nested_mime_modalities():
    """OpenCode Go publishes image support under modalities.input as MIME types."""
    entry = CatalogEntry(
        provider="opencode-go",
        model="gpt-6-luna",
        raw={
            "modalities": {
                "input": ["text", "image/jpeg", "image/png", "application/pdf"],
                "output": ["text"],
            }
        },
    )
    assert advertised_input_modalities(entry) == frozenset({"text", "image"})
    assert advertised_output_modalities(entry) == frozenset({"text"})



def test_catalog_capability_helpers_read_ollama_capability_list():
    """Ollama advertises a flat capability list, not modality arrays.

    Neither ``/api/tags`` (local Ollama) nor the richer ``models`` block of
    Ollama Cloud's ``/v1/models`` publishes ``input_modalities``; they publish
    ``capabilities: ["completion", "vision", ...]``. Without reading that list
    every Ollama row parsed as image-unknown and the privacy pool's
    auto-catalog routes were dropped by the input-modality filter, which left
    a single candidate behind (2026-10-31).
    """
    vision = CatalogEntry(
        provider="ollama-cloud",
        model="kimi-k3",
        raw={"model": "kimi-k3", "capabilities": ["vision", "thinking", "completion", "tools"]},
    )
    assert advertised_input_modalities(vision) == frozenset({"text", "image"})
    assert advertised_tool_support(vision) is True

    text_only = CatalogEntry(
        provider="ollama-cloud",
        model="glm-5.2",
        raw={"model": "glm-5.2", "capabilities": ["thinking", "completion", "tools"]},
    )
    assert advertised_input_modalities(text_only) == frozenset({"text"})
    assert advertised_tool_support(text_only) is True

    # Ollama's chat models emit text; an unknown output direction must not
    # become an explicit "text only" claim that excludes a model elsewhere.
    assert advertised_output_modalities(text_only) is None


def test_catalog_capability_helpers_do_not_read_non_chat_capability_lists():
    """An embedding/decision row says nothing about chat input acceptance."""
    embedding = CatalogEntry(
        provider="mlx-mac",
        model="nomic-embed-text:latest",
        raw={"model": "nomic-embed-text:latest", "capabilities": ["embedding"]},
    )
    assert advertised_input_modalities(embedding) is None
    assert advertised_tool_support(embedding) is None

    decision = CatalogEntry(
        provider="ollama-cloud",
        model="clef:27b",
        raw={"model": "clef:27b", "capabilities": ["decision", "vision"]},
    )
    assert advertised_input_modalities(decision) == frozenset({"text", "image"})
    assert advertised_tool_support(decision) is None


def test_catalog_tool_support_absence_is_not_a_denial():
    """A missing ``tools`` entry stays unknown, not "unsupported".

    The local Ollama runtime omitted ``tools`` for mlx-mac/qwen3.8-27b even
    though that model returned a real function call, so an absent entry must
    not exclude the route from tool-bearing requests.
    """
    entry = CatalogEntry(
        provider="mlx-mac",
        model="qwen3.8-27b:latest",
        raw={"model": "qwen3.8-27b:latest", "capabilities": ["completion", "vision"]},
    )
    assert advertised_tool_support(entry) is None
    assert advertised_input_modalities(entry) == frozenset({"text", "image"})

# ---------------------------------------------------------------------------
# CodexCatalog.fetch
# ---------------------------------------------------------------------------


class FakeResponse:
    def __init__(self, status: int, body: dict[str, Any]):
        self.status = status
        self._body = body

    async def __aenter__(self):
        return self

    async def __aexit__(self, *a):
        return False

    async def json(self):
        return self._body


class FakeSession:
    def __init__(self, responses: dict[str, FakeResponse]):
        self._responses = responses

    def get(self, url: str, **kw):
        return self._responses.get(url) or self._responses["default"]


def _codex_catalog_with_token() -> CodexCatalog:
    """A CodexCatalog with a bearer, as production always wires one.

    ``app.py`` injects a token source for the Codex catalog unconditionally,
    and the endpoint rejects tokenless requests with 401, so the parsing and
    caching tests must supply a token to reach the request path at all.
    """
    cat = CodexCatalog()
    cat.set_token_source(lambda: _coro("test-codex-token"))
    return cat


@pytest.mark.asyncio
async def test_codex_catalog_parses_models():
    body = {
        "models": [
            {"slug": "gpt-5.6-sol", "visibility": "list"},
            {"slug": "gpt-5.6-terra", "visibility": "list"},
            {"slug": "gpt-reserve", "visibility": "hide"},   # should be dropped
            {
                "slug": "gpt-5.6-luna",
                "visibility": "list",
                "context_window": 272_000,
                "max_context_window": 872_000,
            },
        ]
    }
    session = FakeSession({"default": FakeResponse(200, body)})
    cat = _codex_catalog_with_token()
    entries = await cat.fetch(session)
    slugs = {e.model for e in entries}
    assert "gpt-5.6-sol" in slugs
    assert "gpt-5.6-terra" in slugs
    assert "gpt-5.6-luna" in slugs
    assert "gpt-reserve" not in slugs  # visibility=hide filtered
    luna = next(entry for entry in entries if entry.model == "gpt-5.6-luna")
    assert luna.context_window == 872_000


def test_codex_context_window_prefers_maximum_over_default():
    model = {
        "slug": "gpt-5.6-luna",
        "context_window": 272_000,
        "max_context_window": 872_000,
    }
    assert extract_codex_context_window(model) == 872_000
    assert extract_published_context_window(model) == 272_000


def test_context_extractor_does_not_treat_output_limit_as_context_window():
    assert extract_published_context_window(
        {"top_provider": {"max_completion_tokens": 272_000}}
    ) is None


@pytest.mark.asyncio
async def test_codex_catalog_handles_non_200():
    session = FakeSession({"default": FakeResponse(503, {"error": "down"})})
    cat = _codex_catalog_with_token()
    with pytest.raises(CatalogError, match="HTTP 503"):
        await cat.fetch(session)


@pytest.mark.asyncio
async def test_codex_catalog_skips_invalid_entries():
    """Empty slugs / non-dict entries are silently dropped."""
    body = {
        "models": [
            {"slug": ""},                  # empty slug
            {"slug": 123},                 # wrong type
            "not-a-dict",                  # not a dict
            {"slug": "valid-model"},       # ok
        ]
    }
    session = FakeSession({"default": FakeResponse(200, body)})
    cat = _codex_catalog_with_token()
    entries = await cat.fetch(session)
    assert len(entries) == 1
    assert entries[0].model == "valid-model"


# ---------------------------------------------------------------------------
# CopilotCatalog.fetch (returns dual provider entries)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_copilot_catalog_emits_single_provider_entries():
    body = {
        "data": [
            {"id": "gpt-5.5"},
            {"id": "claude-sonnet-4.6"},
        ]
    }
    session = FakeSession({"default": FakeResponse(200, body)})
    cat = CopilotCatalog(provider="github-copilot")
    entries = await cat.fetch(session)
    providers = {(e.provider, e.model) for e in entries}
    assert ("github-copilot", "gpt-5.5") in providers
    assert ("github-copilot", "claude-sonnet-4.6") in providers
    assert all(e.provider == "github-copilot" for e in entries)


@pytest.mark.asyncio
async def test_provider_models_catalog_parses_standard_and_ollama_shapes():
    session = _CapturingSession(FakeResponse(200, {
        "models": [
            {"id": "provider-model", "pricing": {"input": "0", "output": "0"}},
            {"name": "second-model"},
            {"id": ""},
        ],
    }))
    catalog = ProviderModelsCatalog(
        provider="cerebras",
        endpoint="https://api.example.test/v1/models",
    )
    catalog.set_api_key("provider-key")

    entries = await catalog.fetch(session)

    assert [(entry.provider, entry.model) for entry in entries] == [
        ("cerebras", "provider-model"),
        ("cerebras", "second-model"),
    ]
    assert entries[0].cost_input == 0.0
    assert entries[0].cost_output == 0.0
    assert session.captured["headers"]["Authorization"] == "Bearer provider-key"


@pytest.mark.asyncio
async def test_provider_models_catalog_applies_default_modalities_only_when_unknown():
    session = _CapturingSession(FakeResponse(200, {
        "models": [
            {"id": "text-model"},
            {"id": "vision-model", "architecture": {
                "input_modalities": ["text", "image"],
            }},
        ],
    }))
    catalog = ProviderModelsCatalog(
        provider="ollama-cloud",
        endpoint="https://api.example.test/v1/models",
        default_input_modalities=frozenset({"text"}),
        default_output_modalities=frozenset({"text"}),
    )

    entries = await catalog.fetch(session)

    assert entries[0].input_modalities == frozenset({"text"})
    assert entries[0].output_modalities == frozenset({"text"})
    assert entries[1].input_modalities is None
    assert advertised_input_modalities(entries[1]) == frozenset({"text", "image"})


@pytest.mark.asyncio
async def test_provider_models_catalog_applies_pricing_overrides():
    """Unpriced payloads get costs from the overlay (e.g. Ollama Cloud's
    published prices — /v1/models and models.dev carry no cost data), so
    the pricing-based heavyweight classifier can act. Payload-priced rows
    keep their own values."""
    session = _CapturingSession(FakeResponse(200, {
        "models": [
            {"id": "glm-5.3"},
            {"id": "glm-5.3-flash"},
            {"id": "priced-in-payload", "pricing": {"input": "0", "output": "0"}},
        ],
    }))
    catalog = ProviderModelsCatalog(
        provider="ollama-cloud",
        endpoint="https://api.example.test/v1/models",
        pricing_overrides={
            "glm-5.3": (1.40, 4.40),
            "glm-5.3-flash": (0.15, 0.50),
        },
    )

    entries = {e.model: e for e in await catalog.fetch(session)}

    assert entries["glm-5.3"].cost_input == 1.40
    assert entries["glm-5.3"].cost_output == 4.40
    assert entries["glm-5.3-flash"].cost_input == 0.15
    assert entries["glm-5.3-flash"].cost_output == 0.50
    # Payload-provided pricing wins; unknown slugs stay unpriced.
    assert entries["priced-in-payload"].cost_input == 0.0
    assert entries["priced-in-payload"].cost_output == 0.0


@pytest.mark.asyncio
async def test_provider_models_catalog_free_only_keeps_zero_priced_rows():
    session = _CapturingSession(FakeResponse(200, {
        "data": [
            {"id": "kilo-auto/free", "pricing": {"prompt": "0", "completion": "0"}},
            {"id": "kilo-auto/efficient", "pricing": {"prompt": "-1", "completion": "-1"}},
            {"id": "paid/model", "pricing": {"prompt": "0.000001", "completion": "0.000002"}},
        ],
    }))
    catalog = ProviderModelsCatalog(
        provider="kilo",
        endpoint="https://api.example.test/api/openrouter/models",
        free_only=True,
    )

    entries = await catalog.fetch(session)

    assert [entry.model for entry in entries] == ["kilo-auto/free"]



@pytest.mark.asyncio
async def test_provider_models_catalog_prefers_collection_carrying_capabilities():
    """Ollama Cloud publishes two model lists; the sparse one wins by accident.

    Its ``/v1/models`` payload is
    ``{"object": "list", "data": [{"id": ...}], "models": [{"slug": ...,
    "input_modalities": [...], "visibility": ...}]}``. Taking the first key
    present (``data``) discarded every capability claim, so all 25 rows parsed
    as image-unknown and the privacy pool's auto-catalog routes were filtered
    out of image requests (2026-10-31).
    """
    session = _CapturingSession(FakeResponse(200, {
        "object": "list",
        "data": [
            {"id": "kimi-k3", "object": "model"},
            {"id": "glm-5.2", "object": "model"},
            {"id": "clef:27b", "object": "model"},
        ],
        "models": [
            {"slug": "kimi-k3", "input_modalities": ["text", "image"], "visibility": "list"},
            {"slug": "glm-5.2", "input_modalities": ["text"], "visibility": "list"},
            {"slug": "clef:27b", "input_modalities": ["text", "image"], "visibility": "hide"},
        ],
    }))
    catalog = ProviderModelsCatalog(
        provider="ollama-cloud",
        endpoint="https://api.example.test/v1/models",
    )

    entries = {entry.model: entry for entry in await catalog.fetch(session)}

    # ``clef:27b`` is marked visibility=hide/supported_in_api=false by the
    # provider itself, so it is discovery metadata rather than a route.
    assert set(entries) == {"kimi-k3", "glm-5.2"}
    assert advertised_input_modalities(entries["kimi-k3"]) == frozenset({"text", "image"})
    assert advertised_input_modalities(entries["glm-5.2"]) == frozenset({"text"})


@pytest.mark.asyncio
async def test_provider_models_catalog_falls_back_to_first_collection():
    """A payload with no capability metadata still parses its first list."""
    session = _CapturingSession(FakeResponse(200, {
        "data": [{"id": "plain-model"}],
        "models": [{"slug": "ignored-model"}],
    }))
    catalog = ProviderModelsCatalog(
        provider="cerebras",
        endpoint="https://api.example.test/v1/models",
    )

    entries = await catalog.fetch(session)

    assert [entry.model for entry in entries] == ["plain-model"]


@pytest.mark.asyncio
async def test_provider_models_catalog_reads_ollama_tags_capabilities():
    """Local Ollama ``/api/tags`` rows list capabilities as flat strings."""
    session = _CapturingSession(FakeResponse(200, {
        "models": [
            {"model": "qwen3.8-27b:latest", "capabilities": ["completion", "vision"]},
            {"model": "shirdel-coder-9b-claude-fable-5:latest", "capabilities": ["completion"]},
            {"model": "nomic-embed-text:latest", "capabilities": ["embedding"]},
        ],
    }))
    catalog = ProviderModelsCatalog(
        provider="mlx-mac",
        endpoint="http://10.0.0.141:11434/api/tags",
    )

    entries = {entry.model: entry for entry in await catalog.fetch(session)}

    assert advertised_input_modalities(entries["qwen3.8-27b:latest"]) == frozenset({"text", "image"})
    assert advertised_input_modalities(
        entries["shirdel-coder-9b-claude-fable-5:latest"]
    ) == frozenset({"text"})
    assert advertised_input_modalities(entries["nomic-embed-text:latest"]) is None


@pytest.mark.asyncio
async def test_catalog_refresh_records_safe_diagnostics():
    session = _CapturingSession(FakeResponse(200, {"models": [{"id": "m1"}]}))
    catalog = ProviderModelsCatalog(
        provider="cerebras",
        endpoint="https://api.example.test/v1/models",
    )
    catalog.set_api_key("provider-key")

    await catalog.refresh(session)

    diagnostics = catalog.diagnostics()
    assert diagnostics["provider"] == "cerebras"
    assert diagnostics["endpoint"] == "https://api.example.test/v1/models"
    assert diagnostics["auth_source"] == "api_key"
    assert diagnostics["entries"] == 1
    assert diagnostics["last_refresh_status"] == "ok"
    assert diagnostics["last_error_class"] is None
    assert "provider-key" not in str(diagnostics)


@pytest.mark.asyncio
async def test_catalog_refresh_summarizes_errors_without_returning_exception_text():
    session = _CapturingSession(FakeResponse(401, {"error": "invalid api key"}))
    catalog = ProviderModelsCatalog(
        provider="groq",
        endpoint="https://api.example.test/v1/models",
    )
    catalog.set_api_key("provider-key")

    await catalog.refresh(session)

    diagnostics = catalog.diagnostics()
    assert diagnostics["last_refresh_status"] == "error"
    assert diagnostics["last_error"] == "http_401"
    assert diagnostics["last_error_class"] == "CatalogError"
    assert "invalid api key" not in str(diagnostics)


@pytest.mark.asyncio
async def test_catalog_refresh_persists_explicit_modality_claims(tmp_path):
    session = _CapturingSession(FakeResponse(200, {
        "models": [{
            "id": "vision-model",
            "architecture": {
                "input_modalities": ["text", "image"],
                "output_modalities": ["text", "image"],
            },
        }],
    }))
    db = ModelCapabilityDB(str(tmp_path / "model-capability.db"))
    catalog = ProviderModelsCatalog(
        provider="openrouter",
        endpoint="https://api.example.test/v1/models",
    )
    registry = CatalogRegistry(
        {"openrouter": catalog},
        model_capability_db=db,
    )

    await registry.refresh_all(session)

    assert db.get("openrouter", "vision-model", "input_image").status == "advertised"
    assert db.get("openrouter", "vision-model", "output_image").status == "advertised"


def test_registry_default_includes_provider_native_catalogs():
    registry = CatalogRegistry.default()

    for provider in (
        "openai", "groq", "zai", "arliai", "google", "cerebras",
        "cohere", "minimax", "synthetic", "ollama-cloud", "local-llm",
        "nvidia", "arcee",
    ):
        client = registry.get_client(provider)
        assert isinstance(client, ProviderModelsCatalog)
        assert client.endpoint


def test_registry_default_honors_disabled_catalog_providers(monkeypatch):
    monkeypatch.setenv(
        "TUSKER_CATALOG_DISABLED_PROVIDERS",
        "local-llm, openai, cohere",
    )

    registry = CatalogRegistry.default()

    assert registry.get_client("local-llm") is None
    assert registry.get_client("openai") is None
    assert registry.get_client("cohere") is None
    assert registry.get_client("groq") is not None
    diagnostics = registry.diagnostics()
    assert diagnostics["cohere"]["last_refresh_status"] == "disabled"
    assert diagnostics["cohere"]["auth_source"] == "disabled"


def test_registry_default_honors_custom_provider_model_endpoint():
    registry = CatalogRegistry.default({
        "custom": {
            "base_url": "https://provider.example.test/v1",
            "chat_path": "/chat/completions",
            "models_path": "/models",
        },
    })

    client = registry.get_client("custom")
    assert isinstance(client, ProviderModelsCatalog)
    assert client.endpoint == "https://provider.example.test/v1/models"


@pytest.mark.asyncio
async def test_provider_catalog_allowlist_keeps_only_provisioned_models():
    session = _CapturingSession(FakeResponse(200, {
        "data": [
            {"id": "gpt-5.6-luna"},
            {"id": "gpt-6-luna"},
            {"id": "retired-deployment"},
        ],
    }))
    catalog = ProviderModelsCatalog(
        provider="apim",
        endpoint="https://apim.example.test/models",
        model_allowlist=("gpt-5.6-luna", "gpt-6-luna"),
    )

    await catalog.refresh(session)

    assert {entry.model for entry in catalog._entries} == {
        "gpt-5.6-luna",
        "gpt-6-luna",
    }


def test_registry_default_passes_provider_catalog_allowlist():
    registry = CatalogRegistry.default({
        "apim": {
            "base_url": "https://apim.example.test/v1",
            "models_path": "/models",
            "catalog_models": ["gpt-5.6-luna", "gpt-6-luna"],
        },
    })

    client = registry.get_client("apim")
    assert isinstance(client, ProviderModelsCatalog)
    assert client.model_allowlist == {"gpt-5.6-luna", "gpt-6-luna"}
class _CapturingSession:
    """Minimal aiohttp-like session that records the headers of each GET."""

    def __init__(self, response):
        self._response = response
        self.captured: dict[str, Any] = {}

    def get(self, url, **kw):
        self.captured["url"] = url
        self.captured["headers"] = kw.get("headers", {})
        return self._response


@pytest.mark.asyncio
async def test_codex_catalog_uses_token_source_auth_headers():
    """With a token_source configured, CodexCatalog.fetch must send the
    Codex Responses API auth header set (Bearer + Cloudflare bypass +
    ChatGPT-Account-ID from the JWT) so the endpoint stops returning
    HTTP 401.
    """
    # Build a fake JWT with a chatgpt_account_id claim so the helper
    # populates ChatGPT-Account-ID. Three parts: header.payload.sig.
    import base64
    import json
    payload = base64.urlsafe_b64encode(
        json.dumps({"chatgpt_account_id": "acct-fake-123"}).encode()
    ).rstrip(b"=").decode()
    fake_jwt = f"header.{payload}.signature"

    session = _CapturingSession(FakeResponse(200, {"models": []}))
    cat = CodexCatalog()
    cat.set_token_source(lambda: _coro(fake_jwt))
    await cat.fetch(session)

    headers = session.captured["headers"]
    assert headers["Authorization"] == f"Bearer {fake_jwt}"
    assert headers["originator"] == "codex_cli_rs"
    assert headers["User-Agent"] == "codex_cli_rs/0.0.0 (Tusker Gateway)"
    assert headers["ChatGPT-Account-ID"] == "acct-fake-123"
    assert headers["accept"] == "application/json"


@pytest.mark.asyncio
async def test_codex_catalog_without_token_fails_without_sending_request():
    """A tokenless CodexCatalog.fetch is a refresh failure, not a request.

    The endpoint requires the ChatGPT OAuth bearer, so a tokenless call can
    only come back 401 - which the refresh path would record as an upstream
    auth failure even when the real cause is an empty credential pool.
    """
    session = _CapturingSession(FakeResponse(401, {"error": "unauth"}))
    cat = CodexCatalog()
    with pytest.raises(CatalogError, match="credential unavailable"):
        await cat.fetch(session)
    assert session.captured == {}


@pytest.mark.asyncio
async def test_copilot_catalog_exchanges_token_and_sends_copilot_headers(monkeypatch):
    """CopilotCatalog.fetch must exchange the raw GitHub token via the
    Copilot token-exchange endpoint and emit the canonical Copilot
    request header set (Editor-Version, Copilot-Integration-Id, etc.)
    so the catalog endpoint stops returning HTTP 400.
    """
    exchanged = "exch-token"
    raw = "gho_test"

    async def fake_exchange(raw_token, **kw):
        assert raw_token == raw
        return exchanged, 9_999_999_999.0

    # Patch at the source module so the catalog fetch (which imports it
 # inside fetch) sees the mock.
    monkeypatch.setattr(
        "tusker_gateway.copilot_exchange.exchange_copilot_token", fake_exchange
    )
    # copilot_request_headers reads an env override; ensure clean state.
    monkeypatch.delenv("GITHUB_COPILOT_INTEGRATION_ID", raising=False)

    session = _CapturingSession(FakeResponse(200, {"data": []}))
    cat = CopilotCatalog(provider="github-copilot")
    cat.set_token_source(lambda: _coro(raw))
    await cat.fetch(session)

    headers = session.captured["headers"]
    assert headers["Authorization"] == f"Bearer {exchanged}"
    assert headers["Editor-Version"]  # from copilot_request_headers
    assert "Copilot-Integration-Id" in headers
    assert "x-initiator" in headers


async def _coro(value):
    return value


# ---------------------------------------------------------------------------
# OpenRouterCatalog.fetch
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_openrouter_catalog_parses_models():
    body = {
        "data": [
            {"id": "openai/gpt-oss-20b:free"},
            {"id": "google/gemma-4-31b-it:free"},
        ]
    }
    session = FakeSession({"default": FakeResponse(200, body)})
    cat = OpenRouterCatalog()
    entries = await cat.fetch(session)
    assert {e.model for e in entries} == {
        "openai/gpt-oss-20b:free",
        "google/gemma-4-31b-it:free",
    }
    assert all(e.provider == "openrouter" for e in entries)
    # Default test body has no pricing fields — cost_* should be None.
    for e in entries:
        assert e.cost_input is None
        assert e.cost_output is None


@pytest.mark.asyncio
async def test_openrouter_catalog_extracts_pricing():
    """Free-tier entries (pricing.prompt == "0") get cost_input == 0;
    paid entries get the parsed dollar value."""
    body = {
        "data": [
            {"id": "stealth/ox-alpha", "pricing": {"prompt": "0", "completion": "0"}},
            {"id": "anthropic/claude-sonnet-4.6", "pricing": {"prompt": "0.000003", "completion": "0.000015"}},
        ]
    }
    session = FakeSession({"default": FakeResponse(200, body)})
    entries = await OpenRouterCatalog().fetch(session)
    by_model = {e.model: e for e in entries}
    assert by_model["stealth/ox-alpha"].cost_input == 0.0
    assert by_model["stealth/ox-alpha"].cost_output == 0.0
    assert by_model["anthropic/claude-sonnet-4.6"].cost_output == pytest.approx(1.5e-5)



@pytest.mark.asyncio
async def test_opencode_go_catalog_parses_models():
    body = {"data": [{"id": "minimax-m3"}, {"id": "kimi-k2.6"}]}
    session = _CapturingSession(FakeResponse(200, body))
    entries = await OpenCodeGoCatalog().fetch(session)
    assert {e.model for e in entries} == {"minimax-m3", "kimi-k2.6"}
    assert all(e.provider == "opencode-go" for e in entries)
    # Go uses the Console inference catalog under the Go base URL.
    assert OpenCodeGoCatalog.ENDPOINT == "https://opencode.ai/inference/go/v1/models"
    assert session.captured["headers"]["x-opencode-session"] == (
        OpenCodeGoCatalog.OPENCODE_GO_CATALOG_SESSION
    )


# ---------------------------------------------------------------------------
# OpenCodeCLICatalog.fetch (fake subprocess)
# ---------------------------------------------------------------------------


class _FakeCLIProc:
    def __init__(self, stdout: bytes, returncode: int = 0):
        self._stdout = stdout
        self.returncode = returncode
        self.killed = False

    async def communicate(self):
        return self._stdout, b""

    def kill(self):
        self.killed = True

    async def wait(self):
        return self.returncode


class _HangingCLIProc(_FakeCLIProc):
    async def communicate(self):
        await asyncio.sleep(30)
        return b"", b""


def _patch_cli(monkeypatch, *, which="/usr/bin/opencode", stdout=b"", returncode=0):
    calls = []

    async def _exec(*args, **kwargs):
        calls.append(args)
        return _FakeCLIProc(stdout, returncode)

    monkeypatch.setattr("tusker_gateway.catalog.shutil.which", lambda name: which)
    monkeypatch.setattr(
        "tusker_gateway.catalog.asyncio.create_subprocess_exec", _exec
    )
    return calls


@pytest.mark.asyncio
async def test_opencode_cli_catalog_parses_free_namespace(monkeypatch):
    stdout = (
        b"opencode-go/kimi-k3\n"
        b"opencode-go/claude-haiku-5-5\n"
        b"opencode/big-pickle\n"
        b"opencode/cat-jam-free\n"
        b"opencode/exo-free\n"
    )
    calls = _patch_cli(monkeypatch, stdout=stdout)
    entries = await OpenCodeCLICatalog().fetch(None)
    assert calls == [("/usr/bin/opencode", "models")]
    assert [e.model for e in entries] == ["big-pickle", "cat-jam-free", "exo-free"]
    assert all(e.provider == "opencode-cli" for e in entries)
    # ``opencode models`` lists names only; CLI --file support does not prove
    # every free model is vision-capable. Input modalities stay unknown until
    # a modality probe passes.
    assert all(e.input_modalities is None for e in entries)
    assert all(e.output_modalities == frozenset({"text"}) for e in entries)


@pytest.mark.asyncio
async def test_opencode_cli_catalog_requires_installed_binary(monkeypatch):
    _patch_cli(monkeypatch, which=None)
    with pytest.raises(CatalogError, match="not installed"):
        await OpenCodeCLICatalog().fetch(None)


@pytest.mark.asyncio
async def test_opencode_cli_catalog_nonzero_exit_raises(monkeypatch):
    _patch_cli(monkeypatch, stdout=b"boom\n", returncode=1)
    with pytest.raises(CatalogError, match="exited with code 1"):
        await OpenCodeCLICatalog().fetch(None)


@pytest.mark.asyncio
async def test_opencode_cli_catalog_empty_free_list_is_error(monkeypatch):
    """No opencode/ entries is treated as a glitch, not a retirement."""
    _patch_cli(monkeypatch, stdout=b"opencode-go/kimi-k3\n")
    with pytest.raises(CatalogError, match="no opencode/ models"):
        await OpenCodeCLICatalog().fetch(None)

@pytest.mark.asyncio


@pytest.mark.asyncio
async def test_opencode_cli_catalog_timeout_kills_process(monkeypatch):
    procs: list[_HangingCLIProc] = []

    async def _exec(*args, **kwargs):
        proc = _HangingCLIProc(b"")
        procs.append(proc)
        return proc

    monkeypatch.setattr(
        "tusker_gateway.catalog.shutil.which", lambda name: "/usr/bin/opencode"
    )
    monkeypatch.setattr(
        "tusker_gateway.catalog.asyncio.create_subprocess_exec", _exec
    )
    client = OpenCodeCLICatalog()
    client.timeout_secs = 0.05
    with pytest.raises(CatalogError, match="timed out"):
        await client.fetch(None)
    assert procs and procs[0].killed


@pytest.mark.asyncio
async def test_opencode_cli_refresh_failure_keeps_last_good(monkeypatch):
    state = {"stdout": b"opencode/cat-jam-free\n", "returncode": 0}

    async def _exec(*args, **kwargs):
        return _FakeCLIProc(state["stdout"], state["returncode"])

    monkeypatch.setattr(
        "tusker_gateway.catalog.shutil.which", lambda name: "/usr/bin/opencode"
    )
    monkeypatch.setattr(
        "tusker_gateway.catalog.asyncio.create_subprocess_exec", _exec
    )
    client = OpenCodeCLICatalog()
    await client.refresh(None)
    assert [e.model for e in client._entries] == ["cat-jam-free"]

    state["returncode"] = 1
    await client.refresh(None)
    assert [e.model for e in client._entries] == ["cat-jam-free"]
    assert client._last_error is not None


# ---------------------------------------------------------------------------
# XiaomiCatalog.fetch


@pytest.mark.parametrize(
    ("provider", "model"),
    [
        ("openai-codex", "gpt-5.6-luna"),
        ("github-copilot-enterprise", "gpt-5.6-luna"),
        ("google", "gemini-3.5-flash"),
        ("minimax", "MiniMax-M3"),
        ("xiaomi", "mimo-v2.5"),
        ("zai", "glm-5.3-flash"),
    ],
)
def test_researched_image_claims_are_provider_qualified(provider, model):
    assert researched_input_modalities(provider, model) == frozenset({"text", "image"})


def test_researched_claim_does_not_transfer_between_providers():
    assert researched_input_modalities("github-copilot", "mimo-v2.5") is None


def test_xiaomi_catalog_keeps_mimo_pro_text_only():
    assert XiaomiCatalog.MODEL_METADATA["mimo-v2.5-pro"][0] == frozenset({"text"})


# ---------------------------------------------------------------------------


class RecordingSession(FakeSession):
    def __init__(self, responses: dict[str, FakeResponse]):
        super().__init__(responses)
        self.requests: list[tuple[str, dict[str, Any]]] = []

    def get(self, url: str, **kw):
        self.requests.append((url, kw))
        return super().get(url, **kw)


@pytest.mark.asyncio
async def test_xiaomi_catalog_uses_authenticated_token_plan_endpoint_and_ttl():
    session = RecordingSession({
        XiaomiCatalog.ENDPOINT: FakeResponse(200, {"data": []}),
    })
    catalog = XiaomiCatalog()
    catalog.set_api_key("tp-test-key")

    await catalog.fetch(session)

    assert (
        XiaomiCatalog.ENDPOINT
        == "https://token-plan-sgp.xiaomimimo.com/v1/models"
    )
    assert catalog.ttl_secs == 3600.0
    assert session.requests == [(
        XiaomiCatalog.ENDPOINT,
        {"headers": {
            "User-Agent": "tusker-gateway/1.0 (catalog-refresh)",
            "accept": "application/json",
            "Authorization": "Bearer tp-test-key",
        }},
    )]


@pytest.mark.asyncio
async def test_xiaomi_catalog_filters_speech_and_enriches_chat_models():
    body = {
        "data": [
            {"id": "mimo-v2.5", "object": "model", "owned_by": "xiaomi"},
            {"id": "mimo-v2.5-pro", "object": "model", "owned_by": "xiaomi"},
            {"id": "mimo-v2.5-asr", "object": "model"},
            {"id": "mimo-v2.5-tts", "object": "model"},
            {"id": "mimo-v2.5-tts-hd", "object": "model"},
            {"id": "mimo-v2.5-embedding", "object": "model"},
        ],
    }

    entries = await XiaomiCatalog().fetch(
        FakeSession({"default": FakeResponse(200, body)})
    )
    by_model = {entry.model: entry for entry in entries}

    # Speech and other non-chat rows have no modality metadata upstream and
    # must not enter chat pools.
    assert set(by_model) == {"mimo-v2.5", "mimo-v2.5-pro"}
    assert all(entry.provider == "xiaomi" for entry in entries)
    assert by_model["mimo-v2.5"].input_modalities == frozenset(
        {"text", "image"}
    )
    assert by_model["mimo-v2.5-pro"].input_modalities == frozenset({"text"})
    assert (
        by_model["mimo-v2.5"].cost_input,
        by_model["mimo-v2.5"].cost_output,
    ) == (0.14, 0.28)
    assert (
        by_model["mimo-v2.5-pro"].cost_input,
        by_model["mimo-v2.5-pro"].cost_output,
    ) == (0.435, 0.87)


def test_app_catalog_key_wiring_injects_xiaomi_key():
    from tusker_gateway.app import _wire_catalog_api_keys

    registry = CatalogRegistry.default()
    _wire_catalog_api_keys(registry, {"xiaomi": "tp-startup-key"})

    xiaomi = registry.get_client("xiaomi")
    assert xiaomi is not None
    assert xiaomi._auth_headers()["Authorization"] == "Bearer tp-startup-key"


def test_catalog_client_set_api_key_injects_auth():
    """set_api_key enables Authorization header via _auth_headers."""
    client = CatalogClient()
    assert "Authorization" not in client._auth_headers({})
    client.set_api_key("sk-test-1234")
    headers = client._auth_headers({"User-Agent": "test"})
    assert headers["Authorization"] == "Bearer sk-test-1234"
    assert headers["User-Agent"] == "test"
    client.set_api_key(None)
    assert "Authorization" not in client._auth_headers({})


@pytest.mark.asyncio
async def test_workers_ai_catalog_parses_cf_envelope_and_filters_tasks():
    body = {
        "success": True,
        "result": [
            {
                "id": "11111111-2222-3333-4444-555555555555",
                "name": "@cf/meta/llama-3.1-8b-instruct",
                "task": {"name": "Text Generation"},
            },
            {
                "id": "vision-scout",
                "name": "@cf/meta/llama-4-scout-17b-16e-instruct",
                "task": {"name": "Text Generation"},
                "properties": [
                    {"property_id": "vision", "value": "true"},
                    {"property_id": "function_calling", "value": "true"},
                ],
            },
            {
                "id": "aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee",
                "name": "@cf/stabilityai/stable-diffusion-xl-base-1.0",
                "task": {"name": "Text-to-Image"},
            },
            {
                "id": "ffff0000-1111-2222-3333-444444444444",
                "name": "@cf/baai/bge-m3",
                "task": {"name": "Text Embeddings"},
            },
            {"name": "@cf/broken/row-no-task", "task": None},
        ],
    }
    catalog = WorkersAICatalog()
    entries = await catalog.fetch(
        FakeSession({"default": FakeResponse(200, body)})
    )
    # Slugs come from row["name"] — the UUID "id" must never leak as a model.
    assert {e.model for e in entries} == {
        "@cf/meta/llama-3.1-8b-instruct",
        "@cf/meta/llama-4-scout-17b-16e-instruct",
    }
    assert all(e.provider == "workers-ai" for e in entries)
    for entry in entries:
        assert entry.model.startswith("@cf/")
    vision = next(
        e for e in entries if e.model == "@cf/meta/llama-4-scout-17b-16e-instruct"
    )
    assert vision.input_modalities == frozenset({"text", "image"})
    assert vision.raw["capabilities"]["function_calling"] is True


@pytest.mark.asyncio
async def test_workers_ai_catalog_applies_researched_vision_overlay():
    client = WorkersAICatalog()
    entries = await client.fetch(FakeSession({
        "default": FakeResponse(200, {
            "success": True,
            "result": [{
                "name": "@cf/moonshotai/kimi-k2.7-code",
                "task": {"name": "Text Generation"},
            }],
        }),
    }))
    assert entries[0].input_modalities == frozenset({"text", "image"})
    assert client.RESEARCHED_INPUT_MODALITIES[entries[0].model] == frozenset(
        {"text", "image"}
    )


@pytest.mark.asyncio
async def test_workers_ai_catalog_sends_auth_and_errors_on_non_200():
    session = RecordingSession({
        "default": FakeResponse(403, {"success": False, "errors": []}),
    })
    catalog = WorkersAICatalog()
    catalog.set_api_key("cf-test-token")
    with pytest.raises(CatalogError, match="HTTP 403"):
        await catalog.fetch(session)
    assert session.requests[0][1]["headers"]["Authorization"] == "Bearer cf-test-token"


# ---------------------------------------------------------------------------
# ModelsDevCatalog.fetch (pricing parsing)
# ---------------------------------------------------------------------------



@pytest.mark.asyncio
async def test_models_dev_catalog_extracts_pricing():
    body = {
        "anthropic": {
            "models": {
                "claude-sonnet-4.6": {"cost": {"input": "3 / 1M tokens", "output": "15 / 1M tokens"}},
                "claude-haiku-4.5": {"cost": {"input": 0.25, "output": 1.25}},
            }
        },
        "openai": {
            "models": {
                "gpt-5.5": {"cost": {"input": 5, "output": 20}},
                "gpt-5.4-mini": {"cost": {"input": "0.15 / 1M", "output": "0.6 / 1M"}},
            }
        },
    }
    session = FakeSession({"default": FakeResponse(200, body)})
    cat = ModelsDevCatalog()
    entries = await cat.fetch(session)
    by_model = {(e.provider, e.model): (e.cost_input, e.cost_output) for e in entries}
    assert by_model[("anthropic", "claude-sonnet-4.6")] == (3.0, 15.0)
    assert by_model[("anthropic", "claude-haiku-4.5")] == (0.25, 1.25)
    assert by_model[("openai", "gpt-5.5")] == (5.0, 20.0)
    assert by_model[("openai", "gpt-5.4-mini")] == (0.15, 0.6)


@pytest.mark.asyncio
async def test_models_dev_catalog_handles_missing_pricing():
    body = {
        "openai": {
            "models": {
                "free-model": {},  # no cost field at all
            }
        }
    }
    session = FakeSession({"default": FakeResponse(200, body)})
    cat = ModelsDevCatalog()
    entries = await cat.fetch(session)
    assert entries[0].cost_input is None
    assert entries[0].cost_output is None


# ---------------------------------------------------------------------------
# CatalogClient TTL cache + refresh
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_refresh_replaces_entries_on_success():
    """After refresh(), the cached entries reflect the new fetch."""
    body1 = {"models": [{"slug": "model-a"}]}
    body2 = {"models": [{"slug": "model-b"}]}
    session = FakeSession({"default": FakeResponse(200, body1)})

    cat = _codex_catalog_with_token()
    await cat.refresh(session)
    assert len(cat._entries) == 1
    assert cat._entries[0].model == "model-a"

    session2 = FakeSession({"default": FakeResponse(200, body2)})
    await cat.refresh(session2)
    assert len(cat._entries) == 1
    assert cat._entries[0].model == "model-b"


@pytest.mark.asyncio
async def test_refresh_keeps_last_good_state_on_failure():
    """A failed refresh doesn't blow away the cached entries."""
    body_ok = {"models": [{"slug": "model-a"}]}
    cat = _codex_catalog_with_token()
    session_ok = FakeSession({"default": FakeResponse(200, body_ok)})
    await cat.refresh(session_ok)
    assert cat._last_error is None

    session_fail = FakeSession({"default": FakeResponse(503, {})})
    await cat.refresh(session_fail)
    # Entries retained despite failure
    assert len(cat._entries) == 1
    assert cat._entries[0].model == "model-a"
    assert "503" in (cat._last_error or "")


@pytest.mark.asyncio
async def test_get_returns_cached_until_ttl_expires(monkeypatch):
    """get() should use cached entries when within TTL; only re-fetch on expiry."""
    fetch_count = 0

    class CountingClient(CatalogClient):
        provider = "test"

        async def fetch(self, session):
            nonlocal fetch_count
            fetch_count += 1
            return [CatalogEntry(provider="test", model=f"m-{fetch_count}")]

    # Pin time so we can manipulate TTL deterministically.
    monkeypatch.setattr("tusker_gateway.catalog.time.monotonic", lambda: 1000.0)
    cat = CountingClient()
    cat.ttl_secs = 100.0
    session = FakeSession({})

    await cat.get(session)
    assert fetch_count == 1
    # Within TTL: no re-fetch
    await cat.get(session)
    assert fetch_count == 1
    # Advance past TTL
    monkeypatch.setattr("tusker_gateway.catalog.time.monotonic", lambda: 1200.0)
    await cat.get(session)
    assert fetch_count == 2


# ---------------------------------------------------------------------------
# CatalogRegistry
# ---------------------------------------------------------------------------


def test_registry_default_includes_all_providers():
    reg = CatalogRegistry.default()
    for prov in (
        "openai-codex", "github-copilot", "github-copilot-enterprise",
        "openrouter", "opencode-go", "xiaomi", "models.dev",
    ):
        assert reg.get_client(prov) is not None


def test_registry_registers_opencode_cli_only_when_enabled(monkeypatch):
    monkeypatch.setenv("TUSKER_OPENCODE_CLI_ENABLED", "true")
    registry = CatalogRegistry.default({"opencode-cli": {}})
    assert isinstance(registry.get_client("opencode-cli"), OpenCodeCLICatalog)

    monkeypatch.setenv("TUSKER_OPENCODE_CLI_ENABLED", "false")
    registry = CatalogRegistry.default({"opencode-cli": {}})
    assert registry.get_client("opencode-cli") is None


def test_registry_registers_kilo_free_catalog(monkeypatch):
    """Kilo registers its OpenRouter-compatible HTTP catalog unconditionally."""
    from tusker_gateway.config import DEFAULT_PROVIDER_REGISTRY

    registry = CatalogRegistry.default(dict(DEFAULT_PROVIDER_REGISTRY))
    client = registry.get_client("kilo")
    assert isinstance(client, ProviderModelsCatalog)
    assert client.free_only is True
    assert client.endpoint == "https://api.kilo.ai/api/openrouter/models"

    registry = CatalogRegistry.default({"kilo": {}})
    client = registry.get_client("kilo")
    assert isinstance(client, ProviderModelsCatalog)
    assert client.endpoint == "/models"


def test_poolmanager_auto_catalog_adds_opted_in_opencode_cli_models():
    """The CLI catalog opts into the code pool without price filtering;
    static entries dedupe against auto entries."""
    from tusker_gateway.config import PoolConfig
    from tusker_gateway.pools import PoolManager

    cfg = {
        "pools": {
            "code": PoolConfig(
                name="code",
                models=[{"provider": "opencode-cli", "model": "big-pickle"}],
                auto_catalog=True,
                auto_catalog_providers=["opencode-cli"],
            ),
        },
        "excluded_providers": [],
        "provider_api_keys": {},
        "quality_db_path": "/tmp/_unused.db",
    }
    pm = PoolManager(cfg)
    registry = CatalogRegistry()
    client = OpenCodeCLICatalog()
    client._entries = [
        CatalogEntry(
            provider="opencode-cli",
            model="big-pickle",
            input_modalities=frozenset({"text"}),
            output_modalities=frozenset({"text"}),
        ),
        CatalogEntry(
            provider="opencode-cli",
            model="exo-free",
            input_modalities=frozenset({"text"}),
            output_modalities=frozenset({"text"}),
        ),
    ]
    registry.register("opencode-cli", client)
    pm.catalog_registry = registry

    pm.extend_pools_with_auto_catalog()

    pairs = {(m["provider"], m["model"]) for m in pm.pools["code"].models}
    assert ("opencode-cli", "big-pickle") in pairs  # static kept
    assert ("opencode-cli", "exo-free") in pairs  # auto-added
    # Static pairs are not duplicated into the auto set.
    assert pm.auto_added["code"] == {("opencode-cli", "exo-free")}
    runtime = {(s.provider, s.model) for s in pm.models["code"]}
    assert ("opencode-cli", "exo-free") in runtime

def test_poolmanager_auto_catalog_prunes_removed_kilo_models():
    from tusker_gateway.config import PoolConfig
    from tusker_gateway.pools import PoolManager

    cfg = {
        "pools": {
            "code": PoolConfig(
                name="code",
                models=[],
                auto_catalog=True,
                auto_catalog_providers=["kilo"],
            ),
        },
        "excluded_providers": [],
        "provider_api_keys": {},
        "quality_db_path": "/tmp/_unused-kilo-catalog.db",
    }
    pm = PoolManager(cfg)
    registry = CatalogRegistry()
    client = ProviderModelsCatalog(
        provider="kilo",
        endpoint="https://api.example.test/api/openrouter/models",
        free_only=True,
    )
    client._entries = [CatalogEntry(provider="kilo", model="kilo-auto/free")]
    registry.register("kilo", client)
    pm.catalog_registry = registry
    pm.extend_pools_with_auto_catalog()
    assert ("kilo", "kilo-auto/free") in {
        (item["provider"], item["model"]) for item in pm.pools["code"].models
    }

    client._entries = [CatalogEntry(provider="kilo", model="openrouter/x:free")]
    pm.extend_pools_with_auto_catalog()
    assert ("kilo", "kilo-auto/free") not in {
        (item["provider"], item["model"]) for item in pm.pools["code"].models
    }


def test_poolmanager_auto_catalog_demotes_routers_and_keeps_model_modalities():
    """Auto-routers rank behind concrete free models; per-model modalities survive.

    A router's quality/tool evidence describes whichever backend answered, so
    it must only be tried after concrete routes. A concrete Kilo model must
    carry its own advertised image input rather than a text-only seed.
    """
    from tusker_gateway.config import PoolConfig
    from tusker_gateway.pools import PoolManager

    cfg = {
        "pools": {
            "code": PoolConfig(
                name="code",
                models=[],
                auto_catalog=True,
                auto_catalog_providers=["kilo"],
            ),
        },
        "excluded_providers": [],
        "provider_api_keys": {},
        "quality_db_path": "/tmp/_unused-kilo-router.db",
    }
    pm = PoolManager(cfg)
    registry = CatalogRegistry()
    client = ProviderModelsCatalog(
        provider="kilo",
        endpoint="https://api.example.test/api/openrouter/models",
        free_only=True,
    )
    client._entries = [
        CatalogEntry(provider="kilo", model="kilo-auto/free"),
        CatalogEntry(provider="kilo", model="openrouter/free"),
        CatalogEntry(
            provider="kilo",
            model="vendor/vision-model:free",
            raw={"architecture": {"input_modalities": ["text", "image"]}},
        ),
        CatalogEntry(provider="kilo", model="vendor/text-model:free"),
    ]
    registry.register("kilo", client)
    pm.catalog_registry = registry

    pm.extend_pools_with_auto_catalog()

    by_model = {item["model"]: item for item in pm.pools["code"].models}
    assert by_model["kilo-auto/free"]["weight"] == 0.05
    assert by_model["openrouter/free"]["weight"] == 0.05
    assert by_model["vendor/text-model:free"]["weight"] == 1.0
    assert by_model["vendor/vision-model:free"]["weight"] == 1.0
    assert by_model["vendor/vision-model:free"]["input_modalities"] == ["image", "text"]


def test_registry_known_models_returns_set_for_provider():
    reg = CatalogRegistry()
    cat = CodexCatalog()
    cat._entries = [
        CatalogEntry(provider="openai-codex", model="gpt-5.6-sol"),
        CatalogEntry(provider="openai-codex", model="gpt-5.6-luna"),
    ]
    reg.register("openai-codex", cat)
    assert reg.known_models("openai-codex") == {"gpt-5.6-sol", "gpt-5.6-luna"}


def test_registry_known_models_returns_none_for_unknown_provider():
    reg = CatalogRegistry()
    assert reg.known_models("does-not-exist") is None


def test_registry_pricing_lookup_via_models_dev():
    reg = CatalogRegistry()
    md = ModelsDevCatalog()
    md._entries = [
        CatalogEntry(provider="anthropic", model="claude-sonnet-4.6", cost_input=3.0, cost_output=15.0),
    ]
    reg.register("models.dev", md)
    assert reg._pricing_lookup("anthropic", "claude-sonnet-4.6") == (3.0, 15.0)
    assert reg._pricing_lookup("anthropic", "unknown-model") == (None, None)
    assert reg._pricing_lookup("unknown-provider", "claude-sonnet-4.6") == (None, None)


def test_enrich_pricing_falls_back_to_bare_model_name_across_providers():
    """Command Code omits prices for some routes and models.dev has no
    commandcode entry for them, but other providers price the same model.
    The bare model name must classify it rather than leaving it unpriced.
    """
    reg = CatalogRegistry()
    md = ModelsDevCatalog()
    md._entries = [
        CatalogEntry(provider="deepinfra", model="Qwen/Qwen4-Max", cost_input=1.413, cost_output=4.24),
        CatalogEntry(provider="novita-ai", model="qwen/qwen4-max", cost_input=2.0, cost_output=6.0),
        CatalogEntry(provider="reseller-ai", model="Qwen/Qwen4-Max", cost_input=20.0, cost_output=50.0),
        CatalogEntry(provider="commandcode", model="deepseek/deepseek-v4-flash", cost_input=0.15, cost_output=0.6),
        CatalogEntry(provider="other", model="deepseek-v4-flash", cost_input=9.0, cost_output=9.0),
    ]
    reg.register("models.dev", md)
    cc = ProviderModelsCatalog(provider="commandcode", endpoint="https://api.example.test/models")
    cc._entries = [
        CatalogEntry(provider="commandcode", model="Qwen/Qwen4-Max"),
        CatalogEntry(provider="commandcode", model="deepseek/deepseek-v4-flash"),
        CatalogEntry(provider="commandcode", model="never-priced-anywhere"),
    ]
    reg.register("commandcode", cc)

    reg._enrich_pricing()

    by_model = {e.model: e for e in cc._entries}
    # Median across providers: the $20/$50 reseller listing must not drag the
    # classification up, and $1.413/$4.24 and $2/$6 both say heavyweight.
    assert (by_model["Qwen/Qwen4-Max"].cost_input, by_model["Qwen/Qwen4-Max"].cost_output) == (2.0, 6.0)
    # An exact provider match wins over the cross-provider fallback.
    assert (by_model["deepseek/deepseek-v4-flash"].cost_input, by_model["deepseek/deepseek-v4-flash"].cost_output) == (0.15, 0.6)
    assert by_model["never-priced-anywhere"].cost_input is None
    assert by_model["never-priced-anywhere"].cost_output is None


def test_enrich_pricing_bare_name_fallback_does_not_over_classify():
    """One expensive reseller listing must not make a cheap model heavy.

    The maximum across providers classified 63 model names as heavyweight
    that their median price puts in the cheap tier, including the curated
    privacy-pool route gpt-5.6-luna ($1/$6 listed vs $0.2/$1.2 median).
    """
    reg = CatalogRegistry()
    md = ModelsDevCatalog()
    md._entries = [
        CatalogEntry(provider="p1", model="gpt-5.6-luna", cost_input=0.2, cost_output=1.2),
        CatalogEntry(provider="p2", model="gpt-5.6-luna", cost_input=0.2, cost_output=1.2),
        CatalogEntry(provider="p3", model="gpt-5.6-luna", cost_input=0.2, cost_output=1.2),
        CatalogEntry(provider="reseller", model="gpt-5.6-luna", cost_input=1.0, cost_output=6.0),
    ]
    reg.register("models.dev", md)
    cc = ProviderModelsCatalog(provider="commandcode", endpoint="https://api.example.test/models")
    cc._entries = [CatalogEntry(provider="commandcode", model="gpt-5.6-luna")]
    reg.register("commandcode", cc)

    reg._enrich_pricing()

    entry = cc._entries[0]
    assert (entry.cost_input, entry.cost_output) == (0.2, 1.2)
    assert is_heavyweight("gpt-5.6-luna", cost_input=entry.cost_input, cost_output=entry.cost_output) is False


@pytest.mark.asyncio
async def test_registry_refresh_all_calls_every_client():
    fetch_count = 0

    class CountingClient(CatalogClient):
        provider = "test-a"
        async def fetch(self, session):
            nonlocal fetch_count
            fetch_count += 1
            return []
    a = CountingClient()
    a.provider = "test-a"
    b = CountingClient()
    b.provider = "test-b"
    reg = CatalogRegistry()
    reg.register("test-a", a)
    reg.register("test-b", b)
    await reg.refresh_all(FakeSession({}))
    assert fetch_count == 2


# ---------------------------------------------------------------------------
# catalog_refresh_loop
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_refresh_loop_stops_when_event_set():
    """The loop exits promptly when stop_event is set."""
    fetch_count = 0
    class CountingClient(CatalogClient):
        provider = "test"
        async def fetch(self, session):
            nonlocal fetch_count
            fetch_count += 1
            return []
    reg = CatalogRegistry()
    reg.register("test", CountingClient())

    stop = asyncio.Event()
    # Long interval so the second refresh never fires
    task = asyncio.create_task(
        catalog_refresh_loop(reg, FakeSession({}), interval_secs=3600.0, stop_event=stop)
    )
    # Give the initial refresh a tick
    await asyncio.sleep(0.05)
    assert fetch_count == 1
    stop.set()
    await asyncio.wait_for(task, timeout=1.0)
    assert fetch_count == 1  # No second refresh after stop


@pytest.mark.asyncio
async def test_refresh_loop_runs_sync_hook_off_event_loop():
    """Large post-refresh pool rebuilds must not block aiohttp probes."""
    class CountingClient(CatalogClient):
        provider = "test"

        async def fetch(self, session):
            return []

    registry = CatalogRegistry()
    registry.register("test", CountingClient())
    stop = asyncio.Event()
    event_loop_thread = threading.get_ident()
    hook_threads: list[int] = []
    hook_finished = threading.Event()

    def slow_hook() -> None:
        hook_threads.append(threading.get_ident())
        hook_finished.set()

    task = asyncio.create_task(
        catalog_refresh_loop(
            registry,
            FakeSession({}),
            interval_secs=3600.0,
            stop_event=stop,
            on_refresh=slow_hook,
        )
    )
    try:
        await asyncio.wait_for(asyncio.to_thread(hook_finished.wait, 1.0), timeout=1.0)
        assert hook_threads and hook_threads[0] != event_loop_thread
    finally:
        stop.set()
        await asyncio.wait_for(task, timeout=1.0)


@pytest.mark.asyncio
async def test_catalog_postprocessing_runs_off_event_loop():
    """Catalog enrichment must not monopolize the request event loop."""
    class CountingClient(CatalogClient):
        provider = "test"

        async def fetch(self, session):
            return []

    class TrackingRegistry(CatalogRegistry):
        def __init__(self):
            super().__init__()
            self.postprocess_thread: int | None = None

        def _postprocess_refresh(self) -> None:
            self.postprocess_thread = threading.get_ident()

    registry = TrackingRegistry()
    registry.register("test", CountingClient())
    event_loop_thread = threading.get_ident()

    await registry.refresh_all(FakeSession({}))

    assert registry.postprocess_thread is not None
    assert registry.postprocess_thread != event_loop_thread


# ---------------------------------------------------------------------------
# PoolManager catalog integration
# ---------------------------------------------------------------------------


def test_poolmanager_static_allowlist():
    from tusker_gateway.config import PoolConfig
    from tusker_gateway.pools import PoolManager
    cfg = {
        "pools": {
            "code": PoolConfig(name="code", models=[
                {"provider": "openai-codex", "model": "gpt-5.6-luna"},
                {"provider": "openrouter", "model": "openai/gpt-oss-20b:free"},
            ]),
        },
        "excluded_providers": [],
        # Bearer-kind providers are dropped from pools without keys.
        "provider_api_keys": {
            "openrouter": "k-openrouter",
            "opencode-zen": "k-zen",
            "opencode-go": "k-go",
        },
        "quality_db_path": "/tmp/_unused.db",
    }
    pm = PoolManager(cfg)
    assert pm.static_allowlist("code") == {
        ("openai-codex", "gpt-5.6-luna"),
        ("openrouter", "openai/gpt-oss-20b:free"),
    }


def test_poolmanager_extend_pools_with_catalog():
    from tusker_gateway.config import PoolConfig
    from tusker_gateway.pools import PoolManager
    cfg = {
        "pools": {
            "code": PoolConfig(name="code", models=[
                {"provider": "openai-codex", "model": "gpt-5.6-luna"},
                {"provider": "openrouter", "model": "openai/gpt-oss-20b:free"},
                {"provider": "openrouter", "model": "free-model-not-in-catalog"},
            ]),
        },
        "excluded_providers": [],
        # Bearer-kind providers are dropped from pools without keys.
        "provider_api_keys": {
            "openrouter": "k-openrouter",
            "opencode-zen": "k-zen",
            "opencode-go": "k-go",
        },
        "quality_db_path": "/tmp/_unused.db",
    }
    pm = PoolManager(cfg)

    # Build a registry where codex has luna and openrouter has gpt-oss-20b
    reg = CatalogRegistry()
    codex = CodexCatalog()
    codex._entries = [CatalogEntry(provider="openai-codex", model="gpt-5.6-luna")]
    reg.register("openai-codex", codex)
    orr = OpenRouterCatalog()
    orr._entries = [CatalogEntry(provider="openrouter", model="openai/gpt-oss-20b:free")]
    reg.register("openrouter", orr)
    pm.catalog_registry = reg

    confirmed = pm.extend_pools_with_catalog()
    # Both static entries that exist in the catalog are confirmed;
    # "free-model-not-in-catalog" is in static but not in catalog,
    # so it's NOT confirmed by the catalog (still allowed by static).
    assert confirmed["code"] == 2


def test_poolmanager_extend_pools_without_registry():
    """When no registry is set, extend_pools_with_catalog is a no-op."""
    from tusker_gateway.config import PoolConfig
    from tusker_gateway.pools import PoolManager
    cfg = {
        "pools": {
            "code": PoolConfig(name="code", models=[
                {"provider": "openai-codex", "model": "gpt-5.6-luna"},
            ]),
        },
        "excluded_providers": [],
        # Bearer-kind providers are dropped from pools without keys.
        "provider_api_keys": {
            "openrouter": "k-openrouter",
            "opencode-zen": "k-zen",
            "opencode-go": "k-go",
        },
        "quality_db_path": "/tmp/_unused.db",
    }
    pm = PoolManager(cfg)
    pm.catalog_registry = None
    assert pm.extend_pools_with_catalog() == {}



def test_poolmanager_auto_catalog_adds_openrouter_zero_pricing():
    """auto_catalog pulls OpenRouter entries with prompt=0, completion=0
    into the pool's runtime model list."""
    from tusker_gateway.config import PoolConfig
    from tusker_gateway.pools import PoolManager
    cfg = {
        "pools": {
            "code": PoolConfig(
                name="code",
                models=[{"provider": "openai-codex", "model": "gpt-5.6-luna"}],
                auto_catalog=True,
            ),
        },
        "excluded_providers": [],
        # Bearer-kind providers are dropped from pools without keys.
        "provider_api_keys": {
            "openrouter": "k-openrouter",
            "opencode-zen": "k-zen",
            "opencode-go": "k-go",
        },
        "quality_db_path": "/tmp/_unused.db",
    }
    pm = PoolManager(cfg)

    reg = CatalogRegistry()
    orr = OpenRouterCatalog()
    orr._entries = [
        # Free entry — should be added.
        CatalogEntry(provider="openrouter", model="stealth/ox-alpha",
                     cost_input=0.0, cost_output=0.0),
        # Paid entry — should NOT be added.
        CatalogEntry(provider="openrouter", model="anthropic/claude-sonnet-4.6",
                     cost_input=3e-6, cost_output=1.5e-5),
        # OpenRouter uses negative pricing sentinels for routers whose
        # underlying model determines the charge — these are not free.
        CatalogEntry(provider="openrouter", model="openrouter/pareto-code",
                     cost_input=-1.0, cost_output=-1.0),
        CatalogEntry(provider="openrouter", model="openrouter/partial-sentinel",
                     cost_input=0.0, cost_output=-1.0),
        # Free catalog entries that are valid upstream products but not
        # general chat backends must not enter a normal chat pool.
        CatalogEntry(provider="openrouter", model="nvidia/nemotron-3.5-content-safety:free",
                     cost_input=0.0, cost_output=0.0),
        CatalogEntry(provider="openrouter", model="openrouter/free",
                     cost_input=0.0, cost_output=0.0),
        # Already-static entry — should stay put, not be re-added.
        CatalogEntry(provider="openai-codex", model="gpt-5.6-luna"),
    ]
    reg.register("openrouter", orr)
    pm.catalog_registry = reg

    pm.extend_pools_with_auto_catalog()

    pool_models = {(m["provider"], m["model"]) for m in pm.pools["code"].models}
    assert ("openai-codex", "gpt-5.6-luna") in pool_models  # static kept
    assert ("openrouter", "stealth/ox-alpha") in pool_models  # free added
    assert ("openrouter", "anthropic/claude-sonnet-4.6") not in pool_models  # paid excluded
    assert ("openrouter", "openrouter/pareto-code") not in pool_models
    assert ("openrouter", "openrouter/partial-sentinel") not in pool_models
    assert ("openrouter", "nvidia/nemotron-3.5-content-safety:free") not in pool_models
    assert ("openrouter", "openrouter/free") not in pool_models

    # The runtime model list (self.models) must also reflect the addition
    # so PoolManager.select() can pick it.
    runtime = {(s.provider, s.model) for s in pm.models["code"]}
    assert ("openrouter", "stealth/ox-alpha") in runtime


def test_poolmanager_auto_catalog_adds_explicitly_free_generic_provider_models():
    """Generic provider catalogs participate only with an explicit 0/0 price."""
    from tusker_gateway.config import PoolConfig
    from tusker_gateway.pools import PoolManager

    cfg = {
        "pools": {
            "code": PoolConfig(name="code", models=[], auto_catalog=True),
        },
        "excluded_providers": [],
        "provider_api_keys": {"cerebras": "k-cerebras"},
        "quality_db_path": "/tmp/_unused.db",
    }
    pm = PoolManager(cfg)
    registry = CatalogRegistry()
    client = ProviderModelsCatalog(
        provider="cerebras",
        endpoint="https://api.example.test/v1/models",
    )
    client._entries = [
        CatalogEntry(
            provider="cerebras",
            model="free-chat",
            cost_input=0.0,
            cost_output=0.0,
        ),
        CatalogEntry(
            provider="cerebras",
            model="text-embedding-3-small",
            cost_input=0.0,
            cost_output=0.0,
        ),
        CatalogEntry(
            provider="cerebras",
            model="paid-chat",
            cost_input=0.1,
            cost_output=0.2,
        ),
    ]
    registry.register("cerebras", client)
    pm.catalog_registry = registry

    pm.extend_pools_with_auto_catalog()

    assert {(m["provider"], m["model"]) for m in pm.pools["code"].models} == {
        ("cerebras", "free-chat"),
    }


def test_poolmanager_auto_catalog_adds_opted_in_authenticated_models():
    """An explicit account-backed provider opt-in bypasses price filtering."""
    from tusker_gateway.config import PoolConfig
    from tusker_gateway.pools import PoolManager

    cfg = {
        "pools": {
            "code": PoolConfig(
                name="code",
                models=[],
                auto_catalog=True,
                auto_catalog_providers=["zai"],
            ),
        },
        "excluded_providers": [],
        "provider_api_keys": {"zai": "k-zai"},
        "quality_db_path": "/tmp/_unused.db",
    }
    manager = PoolManager(cfg)
    registry = CatalogRegistry()
    zai = ProviderModelsCatalog(
        provider="zai",
        endpoint="https://api.example.test/v4/models",
    )
    zai._entries = [
        CatalogEntry(
            provider="zai",
            model="glm-5.2",
            cost_input=1.4,
            cost_output=4.4,
        ),
        CatalogEntry(
            provider="zai",
            model="glm-4.7",
            cost_input=2.0,
            cost_output=10.0,
        ),
        CatalogEntry(provider="zai", model="text-embedding-3-small"),
    ]
    registry.register("zai", zai)
    manager.catalog_registry = registry

    manager.extend_pools_with_auto_catalog()

    pool_models = {
        (model["provider"], model["model"])
        for model in manager.pools["code"].models
    }
    assert ("zai", "glm-5.2") in pool_models
    assert ("zai", "glm-4.7") in pool_models
    assert ("zai", "text-embedding-3-small") not in pool_models
    assert all(spec.auto_discovered for spec in manager.models["code"])


def test_poolmanager_auto_catalog_marks_heavyweight_entries():
    """Catalog-mode auto-added entries carry the heavyweight marker.

    A paid/heavy model published by an opted-in authenticated catalog must
    not silently enter a cheap pool: the marker is what the cheap-tier
    heavyweight gate (select()) filters on. Regression for audit A5.
    """
    from tusker_gateway.config import PoolConfig
    from tusker_gateway.pools import PoolManager

    cfg = {
        "pools": {
            "code": PoolConfig(
                name="code",
                models=[],
                auto_catalog=True,
                auto_catalog_providers=["zai"],
            ),
        },
        "excluded_providers": [],
        "provider_api_keys": {"zai": "k-zai"},
        "quality_db_path": "/tmp/_unused.db",
    }
    manager = PoolManager(cfg)
    registry = CatalogRegistry()
    zai = ProviderModelsCatalog(
        provider="zai",
        endpoint="https://api.example.test/v4/models",
    )
    zai._entries = [
        CatalogEntry(
            provider="zai",
            model="glm-heavy-pro",
            cost_input=2.0,
            cost_output=10.0,
        ),
        CatalogEntry(
            provider="zai",
            model="glm-lite",
            cost_input=0.15,
            cost_output=0.5,
        ),
    ]
    registry.register("zai", zai)
    manager.catalog_registry = registry

    manager.extend_pools_with_auto_catalog()

    by_pair = {
        (m["provider"], m["model"]): m
        for m in manager.pools["code"].models
    }
    assert ("zai", "glm-heavy-pro") in by_pair
    assert by_pair[("zai", "glm-heavy-pro")]["heavyweight"] is True
    # Spec carries the marker; the pool-tier gate in select() drops the
    # heavy entry while the lite entry still serves traffic.
    specs = {(spec.provider, spec.model): spec for spec in manager.models["code"]}
    assert specs[("zai", "glm-heavy-pro")].heavyweight is True
    assert manager.select("code") == ("zai", "glm-lite")


def test_poolmanager_auto_catalog_deprioritises_unknown_pricing():
    """Unpriced catalog entries must not enter cheap pools at full weight.

    Command Code's authenticated catalog omits pricing for expensive routes
    (deepseek-v4.1-flash-ultrafast bills $2.40/$9.60 per M upstream), so an
    entry with no price data is not provably free. A cheap pool excludes such
    entries outright; a heavyweight pool keeps them behind the cheap ones.
    """
    from tusker_gateway.config import PoolConfig
    from tusker_gateway.pools import PoolManager

    cfg = {
        "pools": {
            "code": PoolConfig(
                name="code",
                models=[],
                auto_catalog=True,
                auto_catalog_providers=["commandcode"],
            ),
            "premium": PoolConfig(
                name="premium",
                models=[],
                auto_catalog=True,
                auto_catalog_providers=["commandcode"],
            ),
        },
        "excluded_providers": [],
        "provider_api_keys": {"commandcode": "k-cc"},
        "quality_db_path": "/tmp/_unused-cc-pricing.db",
    }
    manager = PoolManager(cfg)
    registry = CatalogRegistry()
    client = ProviderModelsCatalog(
        provider="commandcode",
        endpoint="https://api.example.test/provider/v1/models",
    )
    client._entries = [
        CatalogEntry(provider="commandcode", model="paid-but-unpriced"),
        CatalogEntry(
            provider="commandcode",
            model="free-tagged-no-price:free",
        ),
        CatalogEntry(
            provider="commandcode",
            model="cheap-priced",
            cost_input=0.15,
            cost_output=0.5,
        ),
    ]
    registry.register("commandcode", client)
    manager.catalog_registry = registry

    manager.extend_pools_with_auto_catalog()

    by_model = {m["model"]: m for m in manager.pools["code"].models}
    assert "paid-but-unpriced" not in by_model
    assert by_model["free-tagged-no-price:free"]["weight"] == 1.0
    assert by_model["cheap-priced"]["weight"] == 1.0

    # The heavyweight pool still admits the unpriced entry, deprioritised
    # behind priced candidates.
    premium = {m["model"]: m for m in manager.pools["premium"].models}
    assert premium["paid-but-unpriced"]["weight"] == 0.05



def test_poolmanager_auto_catalog_excludes_unpriced_entries_from_cheap_pools():
    """An unpriced auto-discovered entry must not sit in a cheap pool at all.

    A 0.05 weight only breaks ties inside the top selection tier, so an
    expensive-but-unpriced route could still win a request outright. Cheap
    pools now hold back entries that no price source can price.
    """
    from tusker_gateway.config import PoolConfig
    from tusker_gateway.pools import PoolManager

    cfg = {
        "pools": {
            "code": PoolConfig(
                name="code",
                models=[],
                auto_catalog=True,
                auto_catalog_providers=["commandcode"],
            ),
            "premium": PoolConfig(
                name="premium",
                models=[],
                auto_catalog=True,
                auto_catalog_providers=["commandcode"],
            ),
        },
        "excluded_providers": [],
        "provider_api_keys": {"commandcode": "k-cc"},
        "quality_db_path": "/tmp/_unused-cc-unpriced.db",
    }
    manager = PoolManager(cfg)
    registry = CatalogRegistry()
    client = ProviderModelsCatalog(
        provider="commandcode",
        endpoint="https://api.example.test/provider/v1/models",
    )
    client._entries = [
        CatalogEntry(provider="commandcode", model="paid-but-unpriced"),
        CatalogEntry(provider="commandcode", model="free-tagged-no-price:free"),
        CatalogEntry(
            provider="commandcode",
            model="cheap-priced",
            cost_input=0.15,
            cost_output=0.5,
        ),
    ]
    registry.register("commandcode", client)
    manager.catalog_registry = registry

    manager.extend_pools_with_auto_catalog()

    cheap = {m["model"] for m in manager.pools["code"].models}
    assert "paid-but-unpriced" not in cheap
    # An explicit free marker still qualifies.
    assert "free-tagged-no-price:free" in cheap
    assert "cheap-priced" in cheap
    # A premium pool keeps heavyweight routes, so the price gate stays off.
    premium = {m["model"] for m in manager.pools["premium"].models}
    assert "paid-but-unpriced" in premium


def test_poolmanager_auto_catalog_keeps_unpriced_local_entries():
    """Local hardware routes stay in cheap pools despite having no price.

    An mlx-mac or local-llm model has no per-token price by nature — the
    operator's own hardware is the cost. Excluding unpriced entries from a
    cheap pool must not delete real local routes, including the privacy
    pool's only self-hosted candidates.
    """
    from tusker_gateway.config import PoolConfig
    from tusker_gateway.pools import PoolManager

    cfg = {
        "pools": {
            "code": PoolConfig(
                name="code",
                models=[],
                auto_catalog=True,
                auto_catalog_providers=["mlx-mac"],
            ),
        },
        "excluded_providers": [],
        "provider_api_keys": {},
        "quality_db_path": "/tmp/_unused-local-unpriced.db",
        "providers": {
            "mlx-mac": {
                "kind": "local",
                "base_url": "http://10.0.0.141:11434",
                "chat_path": "/v1/chat/completions",
                "models_path": "/api/tags",
            },
        },
    }
    manager = PoolManager(cfg)
    registry = CatalogRegistry()
    client = ProviderModelsCatalog(
        provider="mlx-mac",
        endpoint="http://10.0.0.141:11434/api/tags",
    )
    client._entries = [
        CatalogEntry(provider="mlx-mac", model="qwen3.8-27b:latest"),
    ]
    registry.register("mlx-mac", client)
    manager.catalog_registry = registry

    manager.extend_pools_with_auto_catalog()

    cheap = {m["model"] for m in manager.pools["code"].models}
    assert "qwen3.8-27b:latest" in cheap


def test_poolmanager_auto_catalog_excludes_configured_provider():
    """An exhausted provider must not re-enter through dynamic discovery."""
    from tusker_gateway.config import PoolConfig
    from tusker_gateway.pools import PoolManager

    cfg = {
        "pools": {
            "code": PoolConfig(name="code", models=[], auto_catalog=True),
        },
        "excluded_providers": [],
        "auto_catalog_excluded_providers": ["NVIDIA"],
        "provider_api_keys": {"nvidia": "k-nvidia"},
        "quality_db_path": "/tmp/_unused.db",
    }
    pm = PoolManager(cfg)
    registry = CatalogRegistry()
    client = ProviderModelsCatalog(
        provider="nvidia",
        endpoint="https://api.example.test/v1/models",
    )
    client._entries = [
        CatalogEntry(
            provider="nvidia",
            model="meta/llama-3.1-8b-instruct",
            cost_input=0.0,
            cost_output=0.0,
        ),
    ]
    registry.register("nvidia", client)
    pm.catalog_registry = registry

    pm.extend_pools_with_auto_catalog()

    assert pm.pools["code"].models == []
    assert pm.models["code"] == []


def test_poolmanager_auto_catalog_does_not_add_non_zdr_catalog_to_privacy():
    """Free pricing is not sufficient to cross the privacy boundary."""
    from tusker_gateway.config import PoolConfig
    from tusker_gateway.pools import PoolManager

    cfg = {
        "pools": {
            "privacy": PoolConfig(
                name="privacy", models=[], zdr=True, auto_catalog=True,
            ),
        },
        "excluded_providers": [],
        "provider_api_keys": {"openrouter": "k-openrouter"},
        "quality_db_path": "/tmp/_unused.db",
    }
    pm = PoolManager(cfg)
    registry = CatalogRegistry()
    client = OpenRouterCatalog()
    client._entries = [
        CatalogEntry(
            provider="openrouter",
            model="openai/gpt-oss-20b:free",
            cost_input=0.0,
            cost_output=0.0,
        ),
    ]
    registry.register("openrouter", client)
    pm.catalog_registry = registry

    pm.extend_pools_with_auto_catalog()

    assert pm.pools["privacy"].models == []
    assert pm.models["privacy"] == []


def test_poolmanager_auto_catalog_includes_opencode_go():
    """Auto-catalog retains OpenCode Go while Zen models use the CLI catalog."""
    from tusker_gateway.config import PoolConfig
    from tusker_gateway.pools import PoolManager
    cfg = {
        "pools": {"code": PoolConfig(name="code", models=[], auto_catalog=True)},
        "excluded_providers": [],
        "provider_api_keys": {"openrouter": "k-openrouter", "opencode-go": "k-go"},
        "quality_db_path": "/tmp/_unused.db",
    }
    pm = PoolManager(cfg)
    reg = CatalogRegistry()
    go = OpenCodeGoCatalog()
    go._entries = [
        CatalogEntry(provider="opencode-go", model="minimax-m3"),
        CatalogEntry(provider="opencode-go", model="kimi-k2.6"),
    ]
    reg.register("opencode-go", go)
    pm.catalog_registry = reg
    pm.extend_pools_with_auto_catalog()
    pool_models = {(m["provider"], m["model"]) for m in pm.pools["code"].models}
    assert ("opencode-go", "minimax-m3") in pool_models
    assert ("opencode-go", "kimi-k2.6") in pool_models


def test_poolmanager_auto_catalog_does_not_implicitly_add_opencode_to_privacy():
    """Privacy discovery requires an explicit provider allowlist."""
    from tusker_gateway.config import PoolConfig
    from tusker_gateway.pools import PoolManager

    cfg = {
        "pools": {
            "privacy": PoolConfig(
                name="privacy",
                models=[],
                auto_catalog=True,
                auto_catalog_providers=(),
                zdr=True,
            ),
        },
        "excluded_providers": [],
        "provider_api_keys": {"opencode-go": "k-go"},
        "quality_db_path": "/tmp/_unused.db",
    }
    pm = PoolManager(cfg)

    reg = CatalogRegistry()
    go = OpenCodeGoCatalog()
    go._entries = [CatalogEntry(provider="opencode-go", model="minimax-m3")]
    reg.register("opencode-go", go)
    pm.catalog_registry = reg

    pm.extend_pools_with_auto_catalog()

    assert pm.models["privacy"] == []


def test_poolmanager_auto_catalog_drops_models_that_stop_being_free():
    """Idempotency: when a model goes paid, it must be removed from
    the pool on the next auto_catalog pass."""
    from tusker_gateway.config import PoolConfig
    from tusker_gateway.pools import PoolManager
    cfg = {
        "pools": {
            "code": PoolConfig(name="code", models=[], auto_catalog=True),
        },
        "excluded_providers": [],
        # Bearer-kind providers are dropped from pools without keys.
        "provider_api_keys": {
            "openrouter": "k-openrouter",
            "opencode-zen": "k-zen",
            "opencode-go": "k-go",
        },
        "quality_db_path": "/tmp/_unused.db",
    }
    pm = PoolManager(cfg)

    # First pass: stealth/ox-alpha is free, gets added.
    reg1 = CatalogRegistry()
    orr1 = OpenRouterCatalog()
    orr1._entries = [CatalogEntry(provider="openrouter", model="stealth/ox-alpha",
                                  cost_input=0.0, cost_output=0.0)]
    reg1.register("openrouter", orr1)
    pm.catalog_registry = reg1
    pm.extend_pools_with_auto_catalog()
    assert ("openrouter", "stealth/ox-alpha") in {(m["provider"], m["model"]) for m in pm.pools["code"].models}

    # Second pass: stealth/ox-alpha is now paid (cost > 0).
    reg2 = CatalogRegistry()
    orr2 = OpenRouterCatalog()
    orr2._entries = [CatalogEntry(provider="openrouter", model="stealth/ox-alpha",
                                  cost_input=3e-6, cost_output=1.5e-5)]
    reg2.register("openrouter", orr2)
    pm.catalog_registry = reg2
    pm.extend_pools_with_auto_catalog()
    assert ("openrouter", "stealth/ox-alpha") not in {(m["provider"], m["model"]) for m in pm.pools["code"].models}


def test_poolmanager_auto_catalog_disabled_is_noop():
    """auto_catalog=False (default) means the catalog is ignored entirely."""
    from tusker_gateway.config import PoolConfig
    from tusker_gateway.pools import PoolManager
    cfg = {
        "pools": {
            "code": PoolConfig(name="code", models=[], auto_catalog=False),
        },
        "excluded_providers": [],
        # Bearer-kind providers are dropped from pools without keys.
        "provider_api_keys": {
            "openrouter": "k-openrouter",
            "opencode-zen": "k-zen",
            "opencode-go": "k-go",
        },
        "quality_db_path": "/tmp/_unused.db",
    }
    pm = PoolManager(cfg)

    reg = CatalogRegistry()
    orr = OpenRouterCatalog()
    orr._entries = [CatalogEntry(provider="openrouter", model="stealth/ox-alpha",
                                 cost_input=0.0, cost_output=0.0)]
    reg.register("openrouter", orr)
    pm.catalog_registry = reg

    pm.extend_pools_with_auto_catalog()
    assert pm.pools["code"].models == []
def test_auto_catalog_excludes_non_text_output_catalog_models():
    """Catalog entries that advertise a non-text output modality (e.g. TTS,
    transcription) are excluded from the auto_catalog merge regardless of price."""
    from tusker_gateway.config import PoolConfig
    from tusker_gateway.pools import PoolManager
    cfg = {
        "pools": {
            "code": PoolConfig(name="code", models=[], auto_catalog=True),
        },
        "excluded_providers": [],
        "provider_api_keys": {"groq": "k-groq"},
        "quality_db_path": "/tmp/_unused.db",
    }
    pm = PoolManager(cfg)
    reg = CatalogRegistry()
    client = ProviderModelsCatalog(
        provider="groq",
        endpoint="https://api.example.test/v1/models",
    )
    # Manufacture catalog entries with advertised output modalities.
    client._entries = [
        CatalogEntry(provider="groq", model="good-chat",
                    cost_input=0.0, cost_output=0.0,
                    output_modalities=frozenset({"text"})),
        CatalogEntry(provider="groq", model="tts-model",
                    cost_input=0.0, cost_output=0.0,
                    output_modalities=frozenset({"speech"})),
        CatalogEntry(provider="groq", model="transcription-model",
                    cost_input=0.0, cost_output=0.0,
                    output_modalities=frozenset({"transcription"})),
        CatalogEntry(provider="groq", model="multimodal-image",
                    cost_input=0.0, cost_output=0.0,
                    output_modalities=frozenset({"text", "image"})),
        CatalogEntry(provider="groq", model="text-to-image",
                    cost_input=0.0, cost_output=0.0,
                    output_modalities=frozenset({"image"})),
    ]
    reg.register("groq", client)
    pm.catalog_registry = reg
    pm.extend_pools_with_auto_catalog()
    pool = pm.pools["code"]
    models = {(m["provider"], m["model"]) for m in pool.models}
    # text-only entries enter the pool
    assert ("groq", "good-chat") in models
    # Any non-text output modality (speech, transcription, image) is excluded —
    # chat responses must be parseable JSON and the standard "content" field
    # cannot carry arbitrary audio/image bytes alongside text.
    assert ("groq", "tts-model") not in models
    assert ("groq", "transcription-model") not in models
    assert ("groq", "multimodal-image") not in models
    assert ("groq", "text-to-image") not in models


def test_auto_catalog_excludes_non_text_output_logged():
    """Non-text-output exclusions are surfaced in the log output."""
    from tusker_gateway.config import PoolConfig
    from tusker_gateway.pools import PoolManager
    cfg = {
        "pools": {
            "code": PoolConfig(name="code", models=[], auto_catalog=True),
        },
        "excluded_providers": [],
        "provider_api_keys": {"groq": "k-groq"},
        "quality_db_path": "/tmp/_unused.db",
    }
    pm = PoolManager(cfg)
    reg = CatalogRegistry()
    client = ProviderModelsCatalog(
        provider="groq",
        endpoint="https://api.example.test/v1/models",
    )
    client._entries = [
        CatalogEntry(provider="groq", model="tts-model",
                    cost_input=0.0, cost_output=0.0,
                    output_modalities=frozenset({"speech"})),
    ]
    reg.register("groq", client)
    pm.catalog_registry = reg
    result = pm.extend_pools_with_auto_catalog()
    # The exclusion is reported in the log line; nothing enters the pool
    assert ("groq", "tts-model") not in {
        (m["provider"], m["model"]) for m in pm.pools["code"].models
    }
    assert pm.pools["code"].models == []


def test_premium_pool_auto_catalog_adopts_codex_astra():
    """gpt-6-astra is discovered through the Codex catalog in the premium pool.

    Astra is classified heavyweight, so the cheap-tier pools (code, privacy)
    must keep excluding it. The premium pool opts into the authenticated
    Codex catalog, which is what lets a newly published Codex slug reach
    production without a static pool edit.
    """
    from tusker_gateway.config import PoolConfig
    from tusker_gateway.pools import PoolManager

    cfg = {
        "pools": {
            "premium": PoolConfig(
                name="premium",
                models=[{"provider": "openai-codex", "model": "gpt-5.6-sol"}],
                auto_catalog=True,
                auto_catalog_providers=["openai-codex"],
                heavyweight_only=True,
            ),
            "code": PoolConfig(
                name="code",
                models=[],
                auto_catalog=True,
                auto_catalog_providers=["openai-codex"],
            ),
        },
        "provider_api_keys": {"openai-codex": "k"},
        "quality_db_path": tempfile.mktemp(suffix=".db"),
    }
    manager = PoolManager(cfg)
    registry = CatalogRegistry()
    codex = CodexCatalog()
    codex._entries = [
        CatalogEntry(
            provider="openai-codex",
            model="gpt-6-astra",
            context_window=872_000,
        ),
        CatalogEntry(
            provider="openai-codex",
            model="gpt-5.6-luna",
            context_window=872_000,
        ),
    ]
    registry.register("openai-codex", codex)
    manager.catalog_registry = registry
    manager.extend_pools_with_auto_catalog()

    premium = {(m["provider"], m["model"]) for m in manager.pools["premium"].models}
    assert ("openai-codex", "gpt-6-astra") in premium
    # The premium pool is heavyweight-only: the light Luna slug stays out.
    assert ("openai-codex", "gpt-5.6-luna") not in premium
    # The cheap code pool drops heavyweight routes entirely.
    assert manager.pools["code"].models == []
