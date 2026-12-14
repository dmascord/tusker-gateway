"""Tests for health and status endpoints."""
from __future__ import annotations

import json
from types import SimpleNamespace

import pytest
from .conftest import HEADERS_AUTH, HEADERS_NO_AUTH
from tusker_gateway.circuit_breaker import BreakerConfig, BreakerPolicy, CircuitBreaker
from tusker_gateway.config import DEFAULT_PROVIDER_REGISTRY, PoolConfig
from tusker_gateway.cooldown import global_tracker
from tusker_gateway.health import health_handler, ready_handler


@pytest.mark.asyncio
async def test_health(client):
    resp = await client.get("/health")
    assert resp.status == 200
    data = await resp.json()
    assert data["status"] == "ok"
    assert "provider_health" in data

    assert isinstance(data["provider_health"], dict)

@pytest.mark.asyncio
async def test_ready(client):
    resp = await client.get("/ready")
    assert resp.status == 200
    data = await resp.json()
    assert data["status"] == "ok"


def test_ready_ignores_empty_optional_pool_when_primary_is_usable():
    """An empty optional tier must not evict a healthy primary route."""
    cfg = {
        "providers": DEFAULT_PROVIDER_REGISTRY,
        "pools": {
            "code": PoolConfig(
                "code",
                [{"provider": "local-llm", "model": "primary"}],
                fallback_pools=("premium",),
            ),
            "premium": PoolConfig(
                "premium",
                [{"provider": "removed-provider", "model": "optional"}],
            ),
        },
    }
    manager = SimpleNamespace(
        models={
            "code": [SimpleNamespace(provider="local-llm", model="primary", zdr_ok=True)],
            "premium": [],
        },
        fallback_pools=lambda name: ("premium",) if name == "code" else (),
    )
    response = ready_handler(SimpleNamespace(app={"config": cfg, "pool_manager": manager}))

    assert response.status == 200
    data = json.loads(response.text)
    assert data["primary_route"] == ["code", "premium"]
    assert data["degraded_pools"] == ["premium"]
    assert data["pools"]["code"]["usable"] == 1
    assert data["pools"]["premium"]["usable"] == 0


def test_ready_fails_when_primary_and_fallbacks_are_empty():
    """Readiness still fails when the route clients actually use is empty."""
    cfg = {
        "providers": DEFAULT_PROVIDER_REGISTRY,
        "pools": {
            "code": PoolConfig(
                "code",
                [{"provider": "local-llm", "model": "primary"}],
                fallback_pools=("premium",),
            ),
            "premium": PoolConfig(
                "premium",
                [{"provider": "local-llm", "model": "fallback"}],
            ),
            "privacy": PoolConfig(
                "privacy",
                [{"provider": "local-llm", "model": "private"}],
                zdr=True,
            ),
        },
    }
    manager = SimpleNamespace(
        models={
            "code": [],
            "premium": [],
            "privacy": [
                SimpleNamespace(provider="local-llm", model="private", zdr_ok=True),
            ],
        },
        fallback_pools=lambda name: ("premium",) if name == "code" else (),
    )
    response = ready_handler(SimpleNamespace(app={"config": cfg, "pool_manager": manager}))

    assert response.status == 503
    data = json.loads(response.text)
    assert data["reason"] == "no usable candidates for primary route"
    assert data["primary_route"] == ["code", "premium"]
    assert data["empty_pools"] == ["code", "premium"]


def test_ready_does_not_count_oauth_candidate_without_credentials():
    """An OAuth route without a token pool is not operationally usable."""
    cfg = {
        "providers": DEFAULT_PROVIDER_REGISTRY,
        "credential_pools": {"openai-codex": []},
        "pools": {
            "code": PoolConfig(
                "code",
                [{"provider": "openai-codex", "model": "gpt-test"}],
            ),
        },
    }
    manager = SimpleNamespace(
        models={
            "code": [SimpleNamespace(provider="openai-codex", model="gpt-test", zdr_ok=True)],
        },
        fallback_pools=lambda name: (),
    )
    response = ready_handler(SimpleNamespace(app={"config": cfg, "pool_manager": manager}))

    assert response.status == 503
    data = json.loads(response.text)
    assert data["pools"]["code"]["usable"] == 0

def test_health_provider_breakdown_exposes_cooldown_without_key_material():
    cfg = {
        "providers": {"opencode-go": DEFAULT_PROVIDER_REGISTRY["opencode-go"]},
        "provider_api_keys": {"opencode-go": "secret-value"},
        "pools": {"code": PoolConfig("code", [{"provider": "opencode-go", "model": "m"}])},
    }
    manager = SimpleNamespace(
        models={"code": [SimpleNamespace(provider="opencode-go", model="m", zdr_ok=True)]},
        pools=cfg["pools"],
    )
    tracker = global_tracker()
    tracker.cooldown("opencode-go", "m", 3600)

    response = health_handler(SimpleNamespace(app={"config": cfg, "pool_manager": manager}))
    data = json.loads(response.text)
    provider = data["provider_health"]["opencode-go"]

    assert provider["key_configured"] is True
    assert provider["configured_candidates"] == 1
    assert provider["selectable_candidates"] == 0
    assert provider["cooldown_models"] == ["m"]
    assert "secret-value" not in response.text


def test_health_breaker_diagnostics_only_report_active_quarantines(tmp_path):
    cfg = {
        "providers": {"opencode-go": DEFAULT_PROVIDER_REGISTRY["opencode-go"]},
        "provider_api_keys": {"opencode-go": "secret-value"},
        "pools": {
            "code": PoolConfig(
                "code",
                [
                    {"provider": "opencode-go", "model": "expired"},
                    {"provider": "opencode-go", "model": "active"},
                ],
            )
        },
    }
    manager = SimpleNamespace(
        models={
            "code": [
                SimpleNamespace(provider="opencode-go", model="expired", zdr_ok=True),
                SimpleNamespace(provider="opencode-go", model="active", zdr_ok=True),
            ]
        },
        pools=cfg["pools"],
    )
    breaker = CircuitBreaker(
        BreakerConfig(
            enabled=True,
            path=str(tmp_path / "breaker.db"),
            policy=BreakerPolicy(consecutive_failures=1, cooldown_secs=60),
        )
    )
    breaker.record_failure("opencode-go", "expired", cooldown_secs=1)
    breaker.record_failure("opencode-go", "active", cooldown_secs=60)
    expired = breaker._read("opencode-go", "expired")
    assert expired is not None
    breaker._update("opencode-go", "expired", opened_at=expired["opened_at"] - 2)

    response = health_handler(
        SimpleNamespace(app={"config": cfg, "pool_manager": manager, "breaker": breaker})
    )
    provider = json.loads(response.text)["provider_health"]["opencode-go"]

    assert provider["configured_candidates"] == 2
    assert provider["selectable_candidates"] == 1
    assert provider["breaker_open_models"] == ["active"]


def test_health_reports_open_breakers_without_a_pool_manager(tmp_path):
    """Active quarantines must be reported even when no pool manager exists.

    The bulk breaker read is needed by the ``breaker_open_models`` breakdown
    regardless of whether a pool manager is present; scoping it to the
    manager branch silently emptied the breakdown.
    """
    cfg = {
        "providers": {"opencode-go": DEFAULT_PROVIDER_REGISTRY["opencode-go"]},
        "provider_api_keys": {"opencode-go": "secret-value"},
        "pools": {},
    }
    breaker = CircuitBreaker(
        BreakerConfig(
            enabled=True,
            path=str(tmp_path / "breaker.db"),
            policy=BreakerPolicy(consecutive_failures=1, cooldown_secs=60),
        )
    )
    breaker.record_failure("opencode-go", "active", cooldown_secs=60)

    response = health_handler(
        SimpleNamespace(app={"config": cfg, "pool_manager": None, "breaker": breaker})
    )
    provider = json.loads(response.text)["provider_health"]["opencode-go"]

    assert provider["breaker_open_models"] == ["active"]


@pytest.mark.asyncio
async def test_status_requires_auth(client):
    resp = await client.get("/status", headers=HEADERS_NO_AUTH)
    assert resp.status == 401
    data = await resp.json()
    assert "error" in data


@pytest.mark.asyncio
async def test_status_authenticated(client):
    resp = await client.get("/status", headers=HEADERS_AUTH)
    assert resp.status == 200
    data = await resp.json()
    assert data["status"] == "ok"
    assert "pools" in data
    assert "quality" in data
    assert "enterprise_controls" in data
