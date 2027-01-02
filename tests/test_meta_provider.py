"""Regression coverage for meta provider routing and headers.

Meta Model API (https://api.meta.ai/v1): OpenAI-compatible chat completions,
bearer auth via META_AI_API_KEY. Muse Ember 1.1 is served in Standard mode
only (content not used for training), so meta is ZDR-safe but held out of
the privacy pool until ZDR is explicitly enabled.

The direct ``meta`` provider is pay-per-token and is denied by the builtin
blacklist (``meta/*``). Muse is served via the Muse Code flat subscription
(``muse-subscription`` on /responses): the subscription key is
attestation-gated to that endpoint and draws the flat allowance, while
/chat/completions returns ``client_attestation_denied``.
"""

from __future__ import annotations

import os
from unittest.mock import MagicMock, patch

import pytest

from tusker_gateway.config import DEFAULT_PROVIDER_REGISTRY, load_config


def test_meta_provider_registered():
    """Meta provider must be in the DEFAULT_PROVIDER_REGISTRY."""
    assert "meta" in DEFAULT_PROVIDER_REGISTRY
    pc = DEFAULT_PROVIDER_REGISTRY["meta"]
    assert pc.name == "meta"
    assert pc.kind == "bearer"
    assert pc.base_url == "https://api.meta.ai/v1"
    assert pc.chat_path == "/chat/completions"
    assert pc.auth_env == "META_AI_API_KEY"
    assert pc.models_path == "/models"
    assert pc.zdr_ok is False


def test_meta_key_loading():
    """META_AI_API_KEY env var is loaded into provider_api_keys."""
    env = {
        "API_KEYS": "k1",
        "META_AI_API_KEY": "meta-private-key",
    }
    clear_keys = [k for k in os.environ if k.startswith("PROVIDER_")]
    with patch.dict(os.environ, env, clear=False):
        for k in clear_keys:
            os.environ.pop(k, None)
        cfg = load_config()
    assert cfg["provider_api_keys"]["meta"] == "meta-private-key"


def test_muse_subscription_provider_registered():
    """muse-subscription must be a Responses provider with its own key."""
    assert "muse-subscription" in DEFAULT_PROVIDER_REGISTRY
    pc = DEFAULT_PROVIDER_REGISTRY["muse-subscription"]
    assert pc.name == "muse-subscription"
    assert pc.kind == "bearer"
    assert pc.base_url == "https://api.meta.ai/v1"
    assert pc.chat_path == "/responses"
    assert pc.auth_env == "MUSE_SUBSCRIPTION_API_KEY"
    assert pc.zdr_ok is False


def test_direct_meta_is_blacklisted_by_default():
    """meta/* (pay-per-token) is denied even without env configuration."""
    from tusker_gateway.config import BUILTIN_BLACKLISTED_MODELS, model_is_blacklisted

    assert "meta/*" in BUILTIN_BLACKLISTED_MODELS
    cfg = load_config()
    assert model_is_blacklisted(cfg, "meta", "muse-ember-1.1")
    assert model_is_blacklisted(cfg, "meta", "muse-spark-1.3")
    assert not model_is_blacklisted(cfg, "muse-subscription", "muse-ember-1.1")
    assert not model_is_blacklisted(cfg, "commandcode", "meta/muse-ember-1.1:free")


def test_muse_subscription_code_pool_route_static():
    """Neither the pay-per-token nor the subscription provider carries routes."""
    env_snapshot = {k: v for k, v in os.environ.items() if k.startswith("TUSKER_POOL_")}
    for key in tuple(os.environ):
        if key.startswith("TUSKER_POOL_") or key == "TUSKER_AUTO_CATALOG_PROVIDERS":
            os.environ.pop(key, None)
    try:
        from tusker_gateway.config import _load_pools

        pool = _load_pools()["code"]
        routes = {(m["provider"], m["model"]) for m in pool.models}
        assert ("meta", "muse-ember-1.1") not in routes
        assert not any(provider == "muse-subscription" for provider, _ in routes)
        assert "meta" not in pool.auto_catalog_providers
        assert "muse-subscription" not in pool.auto_catalog_providers
        # The Muse Code CLI worker is the subscription-backed route.
        assert ("muse-code-cli", "muse-ember-1.1") in routes
        assert ("muse-code-cli", "muse-spark-1.3") in routes
    finally:
        # Restore TUSKER_POOL_* env so other tests are not affected.
        for key in tuple(os.environ):
            if key.startswith("TUSKER_POOL_") or key == "TUSKER_AUTO_CATALOG_PROVIDERS":
                os.environ.pop(key, None)
        os.environ.update(env_snapshot)


def test_muse_subscription_headers_carry_cli_attestation():
    """Subscription requests carry the Muse Code CLI client markers."""
    from tusker_gateway.passthrough import _muse_subscription_headers

    messages = [{"role": "user", "content": "hello"}]
    headers = _muse_subscription_headers(messages)
    assert headers["x-client-id"] == "tbh:exec"
    assert headers["x-tbh-contributor-mode"] == "0"
    assert headers["x-tbh-agent-role"] == "main"
    assert headers["User-Agent"].startswith("muse-build/")
    session_id = headers["x-tbh-session-id"]
    assert session_id
    for key in (
        "x-meta-ai-gateway-session-id",
        "x-tbh-thread-id",
        "x-tbh-root-session-id",
    ):
        assert headers[key] == session_id
    # Stable per conversation opening.
    assert _muse_subscription_headers(messages)["x-tbh-session-id"] == session_id
    assert _muse_subscription_headers(
        [{"role": "user", "content": "different"}]
    )["x-tbh-session-id"] != session_id
