"""Regression coverage for meta provider routing and headers.

Meta Model API (https://api.meta.ai/v1): OpenAI-compatible chat completions,
bearer auth via META_AI_API_KEY. Muse Ember 1.1 is served in Standard mode
only (content not used for training), so meta is ZDR-safe but held out of
the privacy pool until ZDR is explicitly enabled.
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
    assert pc.chat_path == "/v1/chat/completions"
    assert pc.auth_env == "META_AI_API_KEY"
    assert pc.models_path == "/v1/models"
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


def test_meta_code_pool_route_static():
    """meta/muse-ember-1.1 is a static curated route in the code pool."""
    env_snapshot = {k: v for k, v in os.environ.items() if k.startswith("TUSKER_POOL_")}
    for key in tuple(os.environ):
        if key.startswith("TUSKER_POOL_") or key == "TUSKER_AUTO_CATALOG_PROVIDERS":
            os.environ.pop(key, None)
    try:
        from tusker_gateway.config import _load_pools

        pool = _load_pools()["code"]
        routes = {(m["provider"], m["model"]) for m in pool.models}
        assert ("meta", "muse-ember-1.1") in routes
        assert pool.auto_catalog_providers and "meta" in pool.auto_catalog_providers
    finally:
        # Restore TUSKER_POOL_* env so other tests are not affected.
        for key in tuple(os.environ):
            if key.startswith("TUSKER_POOL_") or key == "TUSKER_AUTO_CATALOG_PROVIDERS":
                os.environ.pop(key, None)
        os.environ.update(env_snapshot)
