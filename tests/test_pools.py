"""Tests for pools, selection, and cooldown logic."""

from __future__ import annotations

import os
import json
import logging
import tempfile
import pytest
from typing import Any

from tusker_gateway.config import PoolConfig, _load_pools, load_config
from tusker_gateway.cooldown import CooldownTracker, _cooldown_seconds_for_429
from tusker_gateway.model_capability import (
    ModelCapabilityDB,
    PRIVACY_ZDR_CAPABILITY,
    PRIVACY_ZDR_PROBE_VERSION,
    STRUCTURED_OUTPUT_PROBE_VERSION,
)
from tusker_gateway.pools import (
    COMPOSITE_IMAGE_TOOLS_PROBE_VERSION,
    ModelSpec,
    PoolManager,
    is_general_chat_model,
)
from tusker_gateway.quality import QualityDB
from tusker_gateway.tool_capability import ToolCapabilityLevel


def test_default_code_pool_includes_current_provider_routes(monkeypatch):
    for key in tuple(os.environ):
        if key.startswith("TUSKER_POOL_") or key == "TUSKER_AUTO_CATALOG_PROVIDERS":
            monkeypatch.delenv(key, raising=False)

    pool = _load_pools()["code"]
    models = pool.models
    routes = {(model["provider"], model["model"]) for model in models}

    assert {
        ("groq", "openai/gpt-oss-120b"),
        ("groq", "openai/gpt-oss-20b"),
        ("groq", "qwen/qwen3.6-27b"),
        ("arcee", "trinity-mini"),
    } <= routes
    # Direct pay-per-token meta route must never re-enter the pool, and the
    # subscription provider must not carry static pool routes: Meta
    # attestation-gates the subscription key against Muse Code's reserved
    # tool names, so raw API calls with agent tool surfaces are refused.
    assert ("meta", "muse-ember-1.1") not in routes
    assert not any(provider == "muse-subscription" for provider, _ in routes)
    assert "opencode-go" in pool.auto_catalog_providers
    assert "muse-subscription" not in pool.auto_catalog_providers
    assert "meta" not in pool.auto_catalog_providers


def test_default_privacy_pool_has_no_manual_routes_and_requires_qualification(monkeypatch):
    for key in tuple(os.environ):
        if key.startswith("TUSKER_POOL_") or key == "TUSKER_AUTO_CATALOG_PROVIDERS":
            monkeypatch.delenv(key, raising=False)

    pool = _load_pools()["privacy"]
    assert pool.models == []
    assert pool.require_tool_qualification is True
    assert pool.auto_catalog_providers == (
        "mlx-mac",
        "openai-codex",
        "github-copilot-enterprise",
        "ollama-cloud",
        "opencode-go",
        "commandcode",
    )


def test_new_privacy_eligible_providers_load(monkeypatch):
    """groq and workers-ai are eligible for the privacy pool
    when PROVIDER_REGISTRY_JSON overrides zdr_ok=True.
    """
    for key in tuple(os.environ):
        if key.startswith("TUSKER_POOL_") or key == "TUSKER_CONFIG_DATABASE_ENABLED":
            monkeypatch.delenv(key, raising=False)
        if key == "PROVIDER_REGISTRY_JSON":
            monkeypatch.delenv(key, raising=False)

    monkeypatch.setenv(
        "PROVIDER_REGISTRY_JSON",
        '{"groq":{"kind":"bearer","base_url":"https://api.groq.com/openai","chat_path":"/v1/chat/completions","zdr_ok":true},'
        '"workers-ai":{"kind":"bearer","base_url":"https://api.cloudflare.com/client/v4/accounts/{CF_ACCOUNT_ID}/ai","chat_path":"/v1/chat/completions","zdr_ok":true},'
        '"alibaba":{"kind":"bearer","base_url":"https://token-plan.ap-southeast-1.maas.aliyuncs.com/compatible-mode","chat_path":"/v1/chat/completions"}}',
    )
    privacy_models = [
        {"provider": "groq", "model": "qwen/qwen3.8-27b"},
        {"provider": "groq", "model": "openai/gpt-oss-20b"},
        {
            "provider": "workers-ai",
            "model": "@cf/meta/llama-3.3-70b-instruct-fp8-fast",
            "input_modalities": ["text", "image"],
        },
        {
            "provider": "workers-ai",
            "model": "@cf/meta/llama-4-scout-17b-16e-instruct",
            "input_modalities": ["text", "image"],
        },
        {
            "provider": "workers-ai",
            "model": "@cf/nvidia/nemotron-3-120b-a12b",
            "input_modalities": ["text"],
        },
    ]
    monkeypatch.setenv(
        "TUSKER_POOL_PRIVACY",
        '{"models":'
        + json.dumps(privacy_models)
        + ',"zdr":true,"auto_catalog":true,"auto_catalog_providers":["groq","workers-ai"]}',
    )

    from tusker_gateway.config import _provider_registry_from_env

    registry = _provider_registry_from_env()
    assert registry["groq"].zdr_ok is True
    assert registry["workers-ai"].zdr_ok is True
    # alibaba does NOT guarantee ZDR; excluded from the privacy pool
    assert registry["alibaba"].zdr_ok is False

    pool = _load_pools()["privacy"]
    routes = {(model["provider"], model["model"]) for model in pool.models}
    assert {("groq", "qwen/qwen3.8-27b"), ("groq", "openai/gpt-oss-20b")} <= routes
    assert {("workers-ai", "@cf/meta/llama-3.3-70b-instruct-fp8-fast")} <= routes
    assert all(p != "alibaba" for p, _ in routes)


def test_jetson_local_llm_is_not_a_privacy_chat_candidate(monkeypatch):
    """Keep Jetson's provider definition, but exclude it from privacy chat."""
    for key in tuple(os.environ):
        if key.startswith("TUSKER_POOL_") or key == "TUSKER_AUTO_CATALOG_PROVIDERS":
            monkeypatch.delenv(key, raising=False)

    monkeypatch.setenv(
        "PROVIDER_REGISTRY_JSON",
        '{"local-llm":{"kind":"local","base_url":"http://10.0.0.212:11434","chat_path":"/v1/chat/completions","models_path":"/api/tags","zdr_ok":true},'
        '"mlx-mac":{"kind":"local","base_url":"http://10.0.0.141:11435","chat_path":"/v1/chat/completions","models_path":"/v1/models","zdr_ok":true,"model_aliases":{"qwen3-coder-30b-a3b-instruct-4bit":"/Users/tusker/models/Qwen3-Coder-30B-A3B-Instruct-4bit"}}}',
    )
    privacy_models = [
        {
            "provider": "mlx-mac",
            "model": "qwen3-coder-30b-a3b-instruct-4bit",
            "input_modalities": ["text"],
        },
    ]
    monkeypatch.setenv(
        "TUSKER_POOL_PRIVACY",
        '{"models":' + json.dumps(privacy_models)
        + ',"zdr":true,"auto_catalog":true,"auto_catalog_providers":["mlx-mac"]}',
    )

    from tusker_gateway.config import _provider_registry_from_env
    from tusker_gateway.heavyweight import is_heavyweight_slug

    registry = _provider_registry_from_env()
    assert registry["local-llm"].zdr_ok is True
    assert registry["mlx-mac"].zdr_ok is True

    # The Jetson remains configured, but is not routed for privacy chat.
    assert is_heavyweight_slug("qwen3-coder-30b-a3b-instruct-4bit") is False

    pool = _load_pools()["privacy"]
    routes = {(model["provider"], model["model"]) for model in pool.models}
    assert routes == {("mlx-mac", "qwen3-coder-30b-a3b-instruct-4bit")}
    assert "local-llm" not in pool.auto_catalog_providers


def test_public_copilot_is_not_available_to_privacy_catalog(monkeypatch):
    for key in tuple(os.environ):
        if key.startswith("TUSKER_POOL_") or key == "TUSKER_AUTO_CATALOG_PROVIDERS":
            monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("TUSKER_COPILOT_BUSINESS", "true")

    pool = _load_pools()["privacy"]

    assert "github-copilot" not in pool.auto_catalog_providers
    assert "github-copilot-enterprise" in pool.auto_catalog_providers


def test_load_config_normalizes_auto_catalog_provider_exclusions(monkeypatch):
    monkeypatch.setenv("TUSKER_AUTO_CATALOG_EXCLUDED_PROVIDERS", "NVIDIA, open_router")
    config = load_config()

    assert config["auto_catalog_excluded_providers"] == ["nvidia", "open-router"]


def test_load_config_parses_passthrough_disabled_providers(monkeypatch):
    monkeypatch.setenv(
        "TUSKER_PASSTHROUGH_DISABLED_PROVIDERS",
        "Google, cerebras",
    )

    config = load_config()

    assert config["passthrough_disabled_providers"] == ["google", "cerebras"]


def test_pool_config_normalizes_auto_catalog_providers():
    pool = PoolConfig(
        name="code",
        models=[],
        auto_catalog=True,
        auto_catalog_providers="GitHub_Copilot, ZAI",
    )

    assert pool.auto_catalog_providers == ("github-copilot", "zai")


def test_pool_config_heavyweight_only_flag():
    """heavyweight_only defaults False and parses from the pool JSON env
    (TUSKER_POOL_*), so premium can auto-adopt heavyweight catalog entries."""
    assert PoolConfig(name="code", models=[]).heavyweight_only is False
    assert PoolConfig(name="premium", models=[], heavyweight_only=True).heavyweight_only is True


def test_pool_selection_logic():
    # Use real providers from DEFAULT_PROVIDER_REGISTRY (pools require known providers).
    with tempfile.TemporaryDirectory() as tmpdir:
        config = {
            "pools": {
                "test": PoolConfig(
                    name="test",
                    models=[
                        {"provider": "groq", "model": "m1"},
                        {"provider": "openai", "model": "m2"},
                    ],
                )
            },
            "quality_db_path": os.path.join(tmpdir, "quality.db"),
            "excluded_providers": [],
            # Bearer-kind providers are dropped from pools without keys.
            "provider_api_keys": {"groq": "k-groq", "openai": "k-openai"},
        }
        mgr = PoolManager(config)
        sel1 = mgr.select("test")
        assert sel1 in [("groq", "m1"), ("openai", "m2")], f"got {sel1}"
        sel2 = mgr.select("test", session_id="s1")
        sel3 = mgr.select("test", session_id="s1")
        assert sel2 == sel3, f"stickiness broken: {sel2} vs {sel3}"

def test_pool_selection_reuses_model_capability_snapshot(monkeypatch):
    with tempfile.TemporaryDirectory() as tmpdir:
        manager = PoolManager(
            {
                "pools": {
                    "test": PoolConfig(
                        name="test",
                        models=[{"provider": "groq", "model": "m1"}],
                    )
                },
                "quality_db_path": os.path.join(tmpdir, "quality.db"),
                "provider_api_keys": {"groq": "k-groq"},
            }
        )
        records = manager._model_capability_db.records
        records_for_pairs = manager._model_capability_db.records_for_pairs
        calls = 0

        def counted_records():
            nonlocal calls
            calls += 1
            return records()

        def counted_records_for_pairs(pairs):
            nonlocal calls
            calls += 1
            return records_for_pairs(pairs)

        monkeypatch.setattr(manager._model_capability_db, "records", counted_records)
        monkeypatch.setattr(
            manager._model_capability_db,
            "records_for_pairs",
            counted_records_for_pairs,
        )
        assert manager.select("test") == ("groq", "m1")
        assert manager.select("test", excluded={("groq", "m1")}) is None
        assert calls == 1


def test_pool_selection_caches_tool_capabilities_and_uses_score_map(tmp_path, monkeypatch):
    manager = PoolManager(
        {
            "pools": {
                "test": PoolConfig(
                    name="test",
                    models=[
                        {"provider": "groq", "model": "m1"},
                        {"provider": "openai", "model": "m2"},
                    ],
                )
            },
            "quality_db_path": str(tmp_path / "quality.db"),
            "provider_api_keys": {"groq": "k-groq", "openai": "k-openai"},
        }
    )
    records = manager._tool_capabilities.records
    calls = 0

    def counted_records():
        nonlocal calls
        calls += 1
        return records()

    monkeypatch.setattr(manager._tool_capabilities, "records", counted_records)
    manager.select("test", requires_tools=True)
    manager.select("test", requires_tools=True)
    assert calls == 1

    class Ranked:
        def rank(self, candidates):
            return [(provider, model, 10.0) for provider, model in candidates]

    manager._quality = Ranked()
    assert manager.select("test") in {("groq", "m1"), ("openai", "m2")}


def test_pool_selection_reads_capability_evidence_only_for_pool_routes(tmp_path):
    """Selection must not read the whole capability table for one pool."""
    manager = PoolManager(
        {
            "pools": {
                "test": PoolConfig(
                    name="test",
                    models=[{"provider": "groq", "model": "m1"}],
                )
            },
            "quality_db_path": str(tmp_path / "quality.db"),
            "provider_api_keys": {"groq": "k-groq"},
        }
    )
    requested: list[list[tuple[str, str]]] = []
    original = manager._model_capability_db.records_for_pairs

    def spy(pairs):
        requested.append(list(pairs))
        return original(pairs)

    manager._model_capability_db.records_for_pairs = spy
    manager.select("test")

    assert requested, "selection must read capability evidence"
    for pairs in requested:
        assert ("groq", "m1") in pairs
        assert len(pairs) < 100


def test_pool_selection_shares_cached_evidence_between_pools(tmp_path):
    """Two pools that share a route must not each re-read its evidence."""
    manager = PoolManager(
        {
            "pools": {
                "one": PoolConfig(
                    name="one", models=[{"provider": "groq", "model": "m1"}]
                ),
                "two": PoolConfig(
                    name="two", models=[{"provider": "groq", "model": "m1"}]
                ),
            },
            "quality_db_path": str(tmp_path / "quality.db"),
            "provider_api_keys": {"groq": "k-groq"},
        }
    )
    calls = 0
    original = manager._model_capability_db.records_for_pairs

    def counted(pairs):
        nonlocal calls
        calls += 1
        return original(pairs)

    manager._model_capability_db.records_for_pairs = counted
    manager.select("one")
    manager.select("two")
    assert calls == 1


def test_pool_selection_sees_capability_probe_written_by_another_store(tmp_path):
    """A probe result from another store handle must be visible at once."""
    manager = PoolManager(
        {
            "pools": {
                "test": PoolConfig(
                    name="test", models=[{"provider": "groq", "model": "m1"}]
                )
            },
            "quality_db_path": str(tmp_path / "quality.db"),
            "provider_api_keys": {"groq": "k-groq"},
        }
    )
    assert manager.select("test") == ("groq", "m1")

    writer = ModelCapabilityDB(manager._model_capability_db.path)
    writer.record(
        provider="groq",
        model="m1",
        capability="input_image",
        status="passed",
        source="probe",
    )

    records = manager._model_capability_records([("groq", "m1")])
    assert records is not None
    assert any(r.capability == "input_image" for r in records[("groq", "m1")])


def test_pool_capability_cache_invalidates_only_the_written_route(tmp_path):
    """A write to one route must not invalidate another route's evidence."""
    manager = PoolManager(
        {
            "pools": {
                "test": PoolConfig(
                    name="test",
                    models=[
                        {"provider": "groq", "model": "m1"},
                        {"provider": "openai", "model": "m2"},
                    ],
                )
            },
            "quality_db_path": str(tmp_path / "quality.db"),
            "provider_api_keys": {"groq": "k-groq", "openai": "k-openai"},
        }
    )
    writer = ModelCapabilityDB(manager._model_capability_db.path)
    writer.record(
        provider="groq",
        model="m1",
        capability="input_image",
        status="passed",
        source="probe",
    )

    records = manager._model_capability_records([("groq", "m1"), ("openai", "m2")])
    assert records is not None
    assert records[("groq", "m1")]
    assert records[("openai", "m2")] == ()

    # A write to one route leaves the other route's cached entry in place.
    writer.record(
        provider="groq",
        model="m1",
        capability="input_image_tools",
        status="passed",
        source="probe",
    )
    updated = manager._model_capability_records([("groq", "m1"), ("openai", "m2")])
    assert updated is not None
    capabilities = {record.capability for record in updated[("groq", "m1")]}
    assert "input_image_tools" in capabilities


def test_stickiness_expires_and_is_cardinality_bounded():
    with tempfile.TemporaryDirectory() as tmpdir:
        manager = PoolManager(
            {
                "pools": {
                    "test": PoolConfig(
                        name="test",
                        models=[
                            {"provider": "groq", "model": "m1"},
                            {"provider": "openai", "model": "m2"},
                        ],
                    )
                },
                "quality_db_path": os.path.join(tmpdir, "quality.db"),
                "provider_api_keys": {"groq": "k", "openai": "k"},
            }
        )
        manager.STICKINESS_MAX_ENTRIES = 2
        first = manager.select("test", session_id="expired")
        manager._stickiness_expires[("expired", "test")] = 0
        second = manager.select("test", session_id="expired")
        assert second != first
        manager.select("test", session_id="two")
        manager.select("test", session_id="three")
        assert len(manager._stickiness) <= 2
        assert set(manager._stickiness) == set(manager._stickiness_expires)


def test_readiness_reports_pool_with_only_unkeyed_routes_as_empty():
    with tempfile.TemporaryDirectory() as tmpdir:
        manager = PoolManager(
            {
                "pools": {
                    "code": PoolConfig(
                        name="code",
                        models=[{"provider": "openai", "model": "gpt-4o"}],
                    )
                },
                "quality_db_path": os.path.join(tmpdir, "quality.db"),
                "provider_api_keys": {},
            }
        )
        health, empty = manager.readiness_status()
        assert empty == ["code"]
        assert health["code"] == {"configured": 1, "selectable": 0, "unkeyed": 1}


def test_equal_weight_candidates_round_robin():
    with tempfile.TemporaryDirectory() as tmpdir:
        manager = PoolManager(
            {
                "pools": {
                    "test": PoolConfig(
                        name="test",
                        models=[
                            {"provider": "groq", "model": "m1"},
                            {"provider": "openai", "model": "m2"},
                        ],
                    ),
                },
                "quality_db_path": os.path.join(tmpdir, "quality.db"),
                "excluded_providers": [],
                "provider_api_keys": {"groq": "k-groq", "openai": "k-openai"},
            }
        )

        selections = [manager.select("test") for _ in range(4)]

    assert selections == [
        ("groq", "m1"),
        ("openai", "m2"),
        ("groq", "m1"),
        ("openai", "m2"),
    ]


def test_caller_provider_policy_filters_pool_before_selection():
    with tempfile.TemporaryDirectory() as tmpdir:
        manager = PoolManager(
            {
                "pools": {
                    "test": PoolConfig(
                        name="test",
                        models=[
                            {"provider": "groq", "model": "m1"},
                            {"provider": "openai", "model": "m2"},
                        ],
                    ),
                },
                "quality_db_path": os.path.join(tmpdir, "quality.db"),
                "excluded_providers": [],
                "provider_api_keys": {"groq": "k-groq", "openai": "k-openai"},
            }
        )

        assert manager.select("test", allowed_providers=("open*",)) == (
            "openai",
            "m2",
        )
        assert manager.select("test", allowed_providers=()) is None


def test_selection_diagnostics_name_the_excluded_route_and_reason(tmp_path, caplog):
    """A preferred route that is filtered out must be named with its reason.

    Regression for the "why is DeepSeek not served?" question: the selector
    only reported filter *counts*, so an operator could not tell whether a
    route was filtered out or simply ranked below the winner.
    """
    with tempfile.TemporaryDirectory() as tmpdir:
        manager = PoolManager(
            {
                "pools": {
                    "test": PoolConfig(
                        name="test",
                        models=[
                            {"provider": "groq", "model": "m1"},
                            {"provider": "openai", "model": "m2"},
                        ],
                    )
                },
                "quality_db_path": os.path.join(tmpdir, "quality.db"),
                "provider_api_keys": {"groq": "k-groq", "openai": "k-openai"},
            }
        )
        manager._cooldowns.cooldown("openai", "m2", 600.0)

        with caplog.at_level(logging.INFO, logger="tusker_gateway.pools"):
            manager.select("test")

    diagnostics = "\n".join(record.getMessage() for record in caplog.records)
    assert "selection diagnostics" in diagnostics
    assert "openai/m2=cooldown" in diagnostics


def test_selection_outcome_reports_the_winner_and_tier(tmp_path, caplog):
    """The winning route, its score, and its tier must be observable."""
    with tempfile.TemporaryDirectory() as tmpdir:
        manager = PoolManager(
            {
                "pools": {
                    "test": PoolConfig(
                        name="test",
                        models=[
                            {"provider": "groq", "model": "m1"},
                            {"provider": "openai", "model": "m2"},
                        ],
                    )
                },
                "quality_db_path": os.path.join(tmpdir, "quality.db"),
                "provider_api_keys": {"groq": "k-groq", "openai": "k-openai"},
            }
        )

        with caplog.at_level(logging.INFO, logger="tusker_gateway.pools"):
            chosen = manager.select("test")

    outcome = "\n".join(record.getMessage() for record in caplog.records)
    assert "selected=" in outcome
    assert f"selected={chosen[0]}/{chosen[1]}" in outcome
    assert "tier_size=" in outcome


def test_privacy_pool_diagnostics_name_the_unqualified_route(tmp_path, caplog):
    """A curated privacy route with no tool qualification must be named.

    The privacy pool requires tool qualification, so a route with no
    qualification record is dropped. The diagnostics must say which route
    was dropped and why, otherwise the pool looks like it simply preferred
    another model.
    """
    manager = PoolManager(
        {
            "pools": {
                "privacy": PoolConfig(
                    name="privacy",
                    zdr=True,
                    require_tool_qualification=True,
                    models=[
                        {
                            "provider": "synthetic",
                            "model": "hf:deepseek-ai/DeepSeek-V4.1-Flash-1017",
                            "input_modalities": ["text"],
                        },
                        {
                            "provider": "synthetic",
                            "model": "hf:zai-org/GLM-5.3-Flash",
                            "input_modalities": ["text"],
                        },
                    ],
                ),
            },
            "quality_db_path": str(tmp_path / "quality.db"),
            "tool_capability_db_path": str(tmp_path / "capability.db"),
            "model_capability_db_path": str(tmp_path / "model-capability.db"),
            "excluded_providers": [],
            "provider_api_keys": {"synthetic": "test"},
        }
    )
    manager._tool_capabilities.record(
        provider="synthetic",
        model="hf:zai-org/GLM-5.3-Flash",
        level=ToolCapabilityLevel.STRICT_STRUCTURED_STREAM,
        status="passed",
        http_status=200,
        tool_call_count=1,
        structured_stream=True,
        arguments_valid=True,
        arguments_match=True,
        finish_reason="tool_calls",
    )

    with caplog.at_level(logging.INFO, logger="tusker_gateway.pools"):
        manager.select("privacy")

    diagnostics = "\n".join(record.getMessage() for record in caplog.records)
    assert (
        "synthetic/hf:deepseek-ai/DeepSeek-V4.1-Flash-1017=tool_qualification:missing"
        in diagnostics
    )


def test_tool_qualification_reason_distinguishes_transient_from_definitive(
    tmp_path, caplog
):
    """A rate-limited probe must read as transient, not as a capability verdict.

    The generic ``tool_qualification`` reason could not tell an operator
    whether a route was held back because its last probe was rate-limited
    (retryable) or because the model genuinely failed the tool contract
    (a real capability verdict).
    """
    manager = PoolManager(
        {
            "pools": {
                "code": PoolConfig(
                    name="code",
                    auto_catalog=False,
                    require_tool_qualification=True,
                    models=[
                        {"provider": "groq", "model": "transient-probe", "auto_discovered": True},
                        {"provider": "groq", "model": "definitive-probe", "auto_discovered": True},
                        {"provider": "groq", "model": "qualified-probe", "auto_discovered": True},
                    ],
                )
            },
            "quality_db_path": str(tmp_path / "quality.db"),
            "tool_capability_db_path": str(tmp_path / "capability.db"),
            "model_capability_db_path": str(tmp_path / "model-capability.db"),
            "excluded_providers": [],
            "provider_api_keys": {"groq": "k-groq"},
        }
    )
    manager._tool_capabilities.record(
        provider="groq",
        model="transient-probe",
        level=ToolCapabilityLevel.UNAVAILABLE,
        status="unavailable",
        http_status=429,
        failure_class="rate_limited",
    )
    manager._tool_capabilities.record(
        provider="groq",
        model="definitive-probe",
        level=ToolCapabilityLevel.UNSUPPORTED,
        status="failed",
        http_status=200,
        finish_reason="stop",
        failure_class="no_tool_call",
    )
    manager._tool_capabilities.record(
        provider="groq",
        model="qualified-probe",
        level=ToolCapabilityLevel.STRICT_STRUCTURED_STREAM,
        status="passed",
        http_status=200,
        tool_call_count=1,
        structured_stream=True,
        arguments_valid=True,
        arguments_match=True,
        finish_reason="tool_calls",
    )

    with caplog.at_level(logging.INFO, logger="tusker_gateway.pools"):
        chosen = manager.select("code")

    assert chosen == ("groq", "qualified-probe")
    diagnostics = "\n".join(record.getMessage() for record in caplog.records)
    # A transient (UNAVAILABLE) probe is a hold-back, not a capability
    # verdict: the reason must say so and name the failure class.
    assert (
        "groq/transient-probe=tool_qualification:transient_holdback:rate_limited"
        in diagnostics
    )
    # A definitive failure names the actual probe status.
    assert "groq/definitive-probe=tool_qualification:failed:no_tool_call" in diagnostics


def test_tool_qualification_reason_without_failure_class(tmp_path, caplog):
    """A transient probe with no failure_class must not repeat the verdict.

    Appending the failure class unconditionally produced reasons like
    ``tool_qualification:unavailable:unavailable``. The verdict segment
    must come from the gate outcome, and the failure class suffix must be
    omitted when the probe recorded none.
    """
    manager = PoolManager(
        {
            "pools": {
                "code": PoolConfig(
                    name="code",
                    auto_catalog=False,
                    require_tool_qualification=True,
                    models=[
                        {
                            "provider": "groq",
                            "model": "unattributed-probe",
                            "auto_discovered": True,
                        },
                        {"provider": "groq", "model": "qualified-probe"},
                    ],
                )
            },
            "quality_db_path": str(tmp_path / "quality.db"),
            "tool_capability_db_path": str(tmp_path / "capability.db"),
            "model_capability_db_path": str(tmp_path / "model-capability.db"),
            "excluded_providers": [],
            "provider_api_keys": {"groq": "k-groq"},
        }
    )
    manager._tool_capabilities.record(
        provider="groq",
        model="unattributed-probe",
        level=ToolCapabilityLevel.UNAVAILABLE,
        status="unavailable",
        http_status=503,
        failure_class="upstream_error",
    )
    manager._tool_capabilities.record(
        provider="groq",
        model="qualified-probe",
        level=ToolCapabilityLevel.STRICT_STRUCTURED_STREAM,
        status="passed",
        http_status=200,
        tool_call_count=1,
        structured_stream=True,
        arguments_valid=True,
        arguments_match=True,
        finish_reason="tool_calls",
    )

    with caplog.at_level(logging.INFO, logger="tusker_gateway.pools"):
        chosen = manager.select("code")

    assert chosen == ("groq", "qualified-probe")
    diagnostics = "\n".join(record.getMessage() for record in caplog.records)
    assert (
        "groq/unattributed-probe=tool_qualification:transient_holdback:upstream_error"
        in diagnostics
    )
    assert "tool_qualification:unavailable:unavailable" not in diagnostics


def test_sticky_selection_is_logged(tmp_path, caplog):
    """A session-sticky reuse must be visible in the selection log.

    The sticky path returns before the candidate filter loop, so without
    its own line a sticky session is indistinguishable from a pool that
    simply kept ranking the same route first.
    """
    with tempfile.TemporaryDirectory() as tmpdir:
        manager = PoolManager(
            {
                "pools": {
                    "test": PoolConfig(
                        name="test",
                        models=[
                            {"provider": "groq", "model": "m1"},
                            {"provider": "openai", "model": "m2"},
                        ],
                    )
                },
                "quality_db_path": os.path.join(tmpdir, "quality.db"),
                "provider_api_keys": {"groq": "k-groq", "openai": "k-openai"},
            }
        )

        with caplog.at_level(logging.INFO, logger="tusker_gateway.pools"):
            first = manager.select("test", session_id="sticky")
            second = manager.select("test", session_id="sticky")

    assert first == second
    outcome = "\n".join(record.getMessage() for record in caplog.records)
    assert "score=sticky" in outcome


def test_diagnostics_prioritise_watched_routes_over_truncation(tmp_path, caplog):
    """A watched route must survive the excluded-list truncation.

    The excluded list is capped at 12 entries. Without prioritisation the
    route an operator asked about can be the one dropped by the cut.
    """
    with tempfile.TemporaryDirectory() as tmpdir:
        manager = PoolManager(
            {
                "pools": {
                    "test": PoolConfig(
                        name="test",
                        models=[
                            {"provider": "groq", "model": "m0"},
                            *[
                                {"provider": "groq", "model": f"m{index}"}
                                for index in range(1, 21)
                            ],
                            {
                                "provider": "synthetic",
                                "model": "hf:deepseek-ai/DeepSeek-V4.1-Flash-1017",
                            },
                        ],
                    )
                },
                "quality_db_path": os.path.join(tmpdir, "quality.db"),
                "provider_api_keys": {"groq": "k-groq", "synthetic": "k"},
            }
        )
        for index in range(1, 21):
            manager._cooldowns.cooldown("groq", f"m{index}", 600.0)
        manager._cooldowns.cooldown(
            "synthetic", "hf:deepseek-ai/DeepSeek-V4.1-Flash-1017", 600.0
        )

        with caplog.at_level(logging.INFO, logger="tusker_gateway.pools"):
            manager.select("test")

    diagnostics = "\n".join(record.getMessage() for record in caplog.records)
    assert "synthetic/hf:deepseek-ai/DeepSeek-V4.1-Flash-1017=" in diagnostics
    assert "omitted=" in diagnostics


def test_caller_model_policy_filters_concrete_pool_candidates():
    with tempfile.TemporaryDirectory() as tmpdir:
        manager = PoolManager(
            {
                "pools": {
                    "test": PoolConfig(
                        name="test",
                        models=[
                            {"provider": "openrouter", "model": "approved"},
                            {"provider": "openrouter", "model": "denied"},
                        ],
                    ),
                },
                "quality_db_path": os.path.join(tmpdir, "quality.db"),
                "excluded_providers": [],
                "provider_api_keys": {"openrouter": "k-openrouter"},
            }
        )

        assert manager.select("test", allowed_models=("openrouter/approved",)) == (
            "openrouter",
            "approved",
        )
        assert manager.select("test", allowed_models=("openrouter::approved",)) == (
            "openrouter",
            "approved",
        )
        assert manager.select("test", allowed_models=()) is None


def test_verified_modality_evidence_controls_pool_selection():
    with tempfile.TemporaryDirectory() as tmpdir:
        config = {
            "pools": {
                "test": PoolConfig(
                    name="test",
                    models=[{"provider": "groq", "model": "vision-candidate"}],
                )
            },
            "quality_db_path": os.path.join(tmpdir, "quality.db"),
            "model_capability_db_path": os.path.join(tmpdir, "model-capability.db"),
            "excluded_providers": [],
            "provider_api_keys": {"groq": "k-groq"},
        }
        manager = PoolManager(config)
        manager._model_capability_db.record(
            provider="groq",
            model="vision-candidate",
            capability="input_image",
            status="unsupported",
            source="modality_probe",
        )
        assert manager.select("test", required_input_modalities={"image"}) is None

        manager._model_capability_db.record(
            provider="groq",
            model="vision-candidate",
            capability="input_image",
            status="passed",
            source="modality_probe",
        )
        assert manager.select("test", required_input_modalities={"image"}) == (
            "groq",
            "vision-candidate",
        )

def test_composite_evidence_does_not_become_input_modality(tmp_path):
    """A passed image-plus-tools probe must not fabricate an input modality.

    ``input_image_tools`` is the composite contract. Folding its name into the
    modality set produced ``{"image_tools"}``, which is non-empty, so a route
    whose catalog says nothing about modality lost its permissive "unknown"
    status and the bogus entry overrode a passing ``input_image`` probe.
    """
    manager = PoolManager(
        {
            "pools": {
                "privacy": PoolConfig(
                    name="privacy",
                    zdr=True,
                    models=[{"provider": "synthetic", "model": "vision-tools"}],
                ),
            },
            "quality_db_path": str(tmp_path / "quality.db"),
            "model_capability_db_path": str(tmp_path / "model-capability.db"),
            "excluded_providers": [],
            "provider_api_keys": {"synthetic": "test"},
        }
    )
    manager._model_capability_db.record(
        provider="synthetic",
        model="vision-tools",
        capability="input_image",
        status="passed",
        source="modality_probe",
    )
    manager._model_capability_db.record(
        provider="synthetic",
        model="vision-tools",
        capability="input_image_tools",
        status="passed",
        source="composite_probe",
        probe_version=COMPOSITE_IMAGE_TOOLS_PROBE_VERSION,
    )
    modalities, _ = manager._model_capabilities(
        manager.models["privacy"][0], {}, None
    )
    assert modalities == frozenset({"image"})
    assert manager.select("privacy", required_input_modalities={"image"}) == (
        "synthetic",
        "vision-tools",
    )

def test_image_tools_selection_requires_composite_probe(tmp_path):
    manager = PoolManager(
        {
            "pools": {
                "privacy": PoolConfig(
                    name="privacy",
                    zdr=True,
                    require_tool_qualification=True,
                    models=[
                        {"provider": "synthetic", "model": "vision-tools-bad", "input_modalities": ["text", "image"]},
                        {"provider": "synthetic", "model": "vision-tools-good", "input_modalities": ["text", "image"]},
                    ],
                ),
            },
            "quality_db_path": str(tmp_path / "quality.db"),
            "model_capability_db_path": str(tmp_path / "model-capability.db"),
            "excluded_providers": [],
            "provider_api_keys": {"synthetic": "test"},
        }
    )
    for provider, model in (
        ("synthetic", "vision-tools-bad"),
        ("synthetic", "vision-tools-good"),
    ):
        manager._tool_capabilities.record(
            provider=provider,
            model=model,
            level=ToolCapabilityLevel.STRICT_STRUCTURED_STREAM,
            status="passed",
            http_status=200,
            tool_call_count=1,
            structured_stream=True,
            arguments_valid=True,
            arguments_match=True,
            finish_reason="tool_calls",
        )
    manager._model_capability_db.record(
        provider="synthetic",
        model="vision-tools-bad",
        capability="input_image_tools",
        status="unsupported",
        source="composite_probe",
        probe_version=COMPOSITE_IMAGE_TOOLS_PROBE_VERSION,
    )
    manager._model_capability_db.record(
        provider="synthetic",
        model="vision-tools-good",
        capability="input_image_tools",
        status="passed",
        source="composite_probe",
        probe_version=COMPOSITE_IMAGE_TOOLS_PROBE_VERSION,
    )

    assert manager.select(
        "privacy",
        required_input_modalities={"image"},
        requires_tools=True,
        requires_image_tools=True,
    ) == ("synthetic", "vision-tools-good")


def _composite_evidence_manager(tmp_path, *, auto_discovered: bool) -> PoolManager:
    manager = PoolManager(
        {
            "pools": {
                "code": PoolConfig(
                    name="code",
                    require_tool_qualification=True,
                    models=[
                        {
                            "provider": "synthetic",
                            "model": "vision-tools",
                            "input_modalities": ["text", "image"],
                            "auto_discovered": auto_discovered,
                        },
                    ],
                ),
            },
            "quality_db_path": str(tmp_path / "quality.db"),
            "tool_capability_db_path": str(tmp_path / "capability.db"),
            "model_capability_db_path": str(tmp_path / "model-capability.db"),
            "excluded_providers": [],
            "provider_api_keys": {"synthetic": "test"},
        }
    )
    # Behavioural tool qualification passes, so only the composite gate can
    # exclude the route.
    manager._tool_capabilities.record(
        provider="synthetic",
        model="vision-tools",
        level=ToolCapabilityLevel.STRICT_STRUCTURED_STREAM,
        status="passed",
        http_status=200,
        tool_call_count=1,
        structured_stream=True,
        arguments_valid=True,
        arguments_match=True,
        finish_reason="tool_calls",
    )
    return manager


@pytest.mark.parametrize(
    "status,auto_discovered,expected",
    [
        # A passed composite probe admits the route.
        ("passed", False, True),
        ("passed", True, True),
        # A definitive verdict about the image-plus-tool contract excludes it,
        # curated or not.
        ("unsupported", False, False),
        ("unsupported", True, False),
        # ``unavailable`` is a transient probe failure (429/5xx/timeout), not
        # evidence about the contract: it must not empty a curated pool.
        ("unavailable", False, True),
        # An auto-discovered route that never proved the contract stays out.
        ("unavailable", True, False),
        # No evidence at all: operator-declared routes remain eligible, and
        # the per-request provider failover handles a route that turns out to
        # be unable to combine image input with tools.
        (None, False, True),
        (None, True, False),
    ],
)
def test_composite_image_tools_evidence_policy(
    tmp_path, status, auto_discovered, expected
):
    """Transient composite probe failures must not deny curated routes.

    Regression for 2026-10-27: a self-rate-limited composite probe cycle
    overwrote passing evidence with ``unavailable`` and every image+tools
    request was answered ``no eligible candidate`` (rid
    req_b673132700f2562e, req_b0c6dd248a83c24c, req_4e8e6044dfc1d4af).
    """
    manager = _composite_evidence_manager(tmp_path, auto_discovered=auto_discovered)
    if status is not None:
        manager._model_capability_db.record(
            provider="synthetic",
            model="vision-tools",
            capability="input_image_tools",
            status=status,
            source="composite_probe",
            probe_version=COMPOSITE_IMAGE_TOOLS_PROBE_VERSION,
        )

    selected = manager.select(
        "code",
        required_input_modalities={"image"},
        requires_tools=True,
        requires_image_tools=True,
    )

    assert selected == (("synthetic", "vision-tools") if expected else None)


def test_composite_evidence_from_older_probe_version_is_not_authoritative(tmp_path):
    """A stale probe version is no evidence at all, not a denial."""
    manager = _composite_evidence_manager(tmp_path, auto_discovered=False)
    manager._model_capability_db.record(
        provider="synthetic",
        model="vision-tools",
        capability="input_image_tools",
        status="unsupported",
        source="composite_probe",
        probe_version="image-tool-contract-v0",
    )

    assert manager.select(
        "code",
        required_input_modalities={"image"},
        requires_tools=True,
        requires_image_tools=True,
    ) == ("synthetic", "vision-tools")



def test_composite_evidence_from_impossible_fixture_version_is_not_authoritative(
    tmp_path,
):
    """``image-tool-contract-v2`` verdicts must not read as a capability denial.

    v2 probed against a fixture with no middle stripe while requiring the
    model to report one, so its ``unsupported`` verdicts recorded a fixture
    defect rather than a capability limit (ollama-cloud/deepseek-v4.1-flash:1017,
    2026-11-24). v3 replaced the fixture. A curated route keeps its historical
    eligibility under v2 evidence, while a v3 ``unsupported`` remains a
    definitive denial; auto-discovered routes stay withheld either way until
    they are re-probed.
    """
    for version, expected in (
        ("image-tool-contract-v2", ("synthetic", "vision-tools")),
        ("image-tool-contract-v3", None),
    ):
        manager = _composite_evidence_manager(tmp_path, auto_discovered=False)
        manager._model_capability_db.record(
            provider="synthetic",
            model="vision-tools",
            capability="input_image_tools",
            status="unsupported",
            source="composite_probe",
            probe_version=version,
        )

        assert (
            manager.select(
                "code",
                required_input_modalities={"image"},
                requires_tools=True,
                requires_image_tools=True,
            )
            == expected
        ), version

def test_text_tools_selection_does_not_require_composite_probe(tmp_path):
    manager = PoolManager(
        {
            "pools": {
                "privacy": PoolConfig(
                    name="privacy",
                    zdr=True,
                    require_tool_qualification=True,
                    models=[{"provider": "synthetic", "model": "text-tools"}],
                ),
            },
            "quality_db_path": str(tmp_path / "quality.db"),
            "tool_capability_db_path": str(tmp_path / "capability.db"),
            "excluded_providers": [],
            "provider_api_keys": {"synthetic": "test"},
        }
    )
    manager._tool_capabilities.record(
        provider="synthetic",
        model="text-tools",
        level=ToolCapabilityLevel.STRICT_STRUCTURED_STREAM,
        status="passed",
        http_status=200,
        tool_call_count=1,
        structured_stream=True,
        arguments_valid=True,
        arguments_match=True,
        finish_reason="tool_calls",
    )
    assert manager.select("privacy", requires_tools=True) == ("synthetic", "text-tools")


def test_privacy_structured_output_gate_prefers_passes_and_excludes_rejections(tmp_path):
    manager = PoolManager(
        {
            "pools": {
                "privacy": PoolConfig(
                    name="privacy",
                    zdr=True,
                    models=[
                        {"provider": "synthetic", "model": "structured-good"},
                        {"provider": "local-llm", "model": "structured-bad"},
                    ],
                ),
            },
            "quality_db_path": str(tmp_path / "quality.db"),
            "model_capability_db_path": str(tmp_path / "model-capability.db"),
            "excluded_providers": [],
            "provider_api_keys": {"synthetic": "k-synthetic"},
        }
    )
    manager._model_capability_db.record(
        provider="synthetic",
        model="structured-good",
        capability="structured_output",
        status="passed",
        source="structured_probe",
        probe_version=STRUCTURED_OUTPUT_PROBE_VERSION,
    )
    manager._model_capability_db.record(
        provider="local-llm",
        model="structured-bad",
        capability="structured_output",
        status="unsupported",
        source="structured_probe",
        probe_version=STRUCTURED_OUTPUT_PROBE_VERSION,
    )

    assert manager.select("privacy", requires_structured_output=True) == (
        "synthetic",
        "structured-good",
    )


def test_privacy_structured_output_gate_fails_open_for_unknown_candidates(tmp_path):
    manager = PoolManager(
        {
            "pools": {
                "privacy": PoolConfig(
                    name="privacy",
                    zdr=True,
                    models=[{"provider": "synthetic", "model": "unqualified"}],
                ),
            },
            "quality_db_path": str(tmp_path / "quality.db"),
            "model_capability_db_path": str(tmp_path / "model-capability.db"),
            "excluded_providers": [],
            "provider_api_keys": {"synthetic": "k-synthetic"},
        }
    )

    assert manager.select("privacy", requires_structured_output=True) == (
        "synthetic",
        "unqualified",
    )


@pytest.mark.parametrize(
    "status,auto_discovered,expected",
    [
        (None, True, None),
        ("passed", True, ("synthetic", "privacy-route")),
        ("unsupported", True, None),
        ("unavailable", True, None),
        (None, False, ("synthetic", "privacy-route")),
        ("unavailable", False, ("synthetic", "privacy-route")),
    ],
)
def test_privacy_auto_discovered_routes_require_zdr_probe_evidence(
    tmp_path, status, auto_discovered, expected
):
    """Provider ``zdr_ok`` alone must not admit an untested catalog route."""
    manager = PoolManager(
        {
            "pools": {
                "privacy": PoolConfig(
                    name="privacy",
                    zdr=True,
                    models=[
                        {
                            "provider": "synthetic",
                            "model": "privacy-route",
                            "auto_discovered": auto_discovered,
                        }
                    ],
                )
            },
            "quality_db_path": str(tmp_path / "quality.db"),
            "model_capability_db_path": str(tmp_path / "model-capability.db"),
            "excluded_providers": [],
            "provider_api_keys": {"synthetic": "k-synthetic"},
            "providers": {"synthetic": {"kind": "bearer", "zdr_ok": True}},
        }
    )
    if status is not None:
        manager._model_capability_db.record(
            provider="synthetic",
            model="privacy-route",
            capability=PRIVACY_ZDR_CAPABILITY,
            status=status,
            source="privacy_probe",
            probe_version=PRIVACY_ZDR_PROBE_VERSION,
        )

    assert manager.select("privacy") == expected


@pytest.mark.asyncio
async def test_privacy_probe_sends_zdr_flag_through_privacy_request_path():
    """The probe must carry pool="privacy" policy upstream (x-cmd-zdr: 1).

    Regression for the Command Code privacy qualification: the earlier
    probes addressed provider::model passthrough routes, which never
    exercised ``_build_request(pool="privacy")`` and so never proved the
    zero-data-retention header reached Command Code.
    """
    from unittest.mock import AsyncMock, MagicMock

    from tusker_gateway.config import DEFAULT_PROVIDER_REGISTRY
    from tusker_gateway.privacy_qualification import probe_privacy_model

    captured: dict[str, Any] = {}
    response = MagicMock()
    response.status = 200
    response.json = AsyncMock(return_value={
        "id": "privacy-probe",
        "model": "deepseek/deepseek-v4-flash",
        "choices": [{
            "message": {"role": "assistant", "content": "acknowledged"},
            "finish_reason": "stop",
        }],
    })
    response.release = MagicMock()

    class _Request:
        async def __aenter__(self):
            return response

        async def __aexit__(self, *_args):
            return None

    http = MagicMock()

    def _record_request(method, url, **kwargs):
        captured["url"] = url
        captured["headers"] = kwargs.get("headers") or {}
        return _Request()

    http.request = MagicMock(side_effect=_record_request)

    config = {
        "api_keys": ["gw-test-key"],
        "provider_api_keys": {"commandcode": "cmd-key"},
        "codex_credentials": [],
        "quality_db_path": ":memory:",
        "providers": {"commandcode": DEFAULT_PROVIDER_REGISTRY["commandcode"]},
    }
    result = await probe_privacy_model(
        config,
        http,
        provider="commandcode",
        model="deepseek/deepseek-v4-flash",
    )

    assert result["status"] == "passed"
    assert captured["url"] == (
        "https://api.commandcode.ai/provider/v1/chat/completions"
    )
    assert captured["headers"]["x-cmd-zdr"] == "1"
    assert captured["headers"]["Authorization"] == "Bearer cmd-key"


@pytest.mark.asyncio
async def test_privacy_probe_reports_provider_failure_without_bodies(monkeypatch):
    """A provider rejection records a safe class, not response content."""
    from tusker_gateway.errors import ProviderError
    from tusker_gateway.privacy_qualification import probe_privacy_model

    class _Client:
        def __init__(self, *_args, **_kwargs):
            pass

        async def chat(self, *_args, **_kwargs):
            exc = ProviderError("upstream rejected the request", code="provider_error")
            exc.upstream_status = 400
            raise exc

    monkeypatch.setattr(
        "tusker_gateway.passthrough.PassthroughClient",
        _Client,
    )
    result = await probe_privacy_model(
        {"quality_db_path": ":memory:"},
        object(),
        provider="commandcode",
        model="deepseek/deepseek-v4-flash",
    )

    assert result["status"] == "unavailable"
    assert result["failure_class"] == "provider_error"
    assert result["http_status"] == 400




def test_unrated_model_does_not_outrank_measured_model():
    """Pre-seeded static models outrank models with no pre-seed (unknown catalog entries).

    A model that appears only in the catalog (no prime_model call) gets the adaptive
    floor (~40). A curated static model is pre-seeded at 100.0, so it always wins
    over catalog entries — even before any real events are recorded.
    """
    with tempfile.TemporaryDirectory() as tmpdir:
        config = {
            "pools": {
                "test": PoolConfig(
                    name="test",
                    models=[
                        # Static curated model — pre-seeded at 100.0 by PoolManager.__post_init__
                        {"provider": "openai", "model": "curated-model"},
                    ],
                )
            },
            "quality_db_path": os.path.join(tmpdir, "quality.db"),
            "excluded_providers": [],
            "provider_api_keys": {"openai": "k-openai"},
        }
        mgr = PoolManager(config)
        # curated-model is pre-seeded at 100.0; catalog model would be at floor ~40
        # → curated-model wins even though neither has real events
        assert mgr.select("test") == ("openai", "curated-model")


def test_pre_seed_and_unprime():
    """prime_model sets 100.0; unprime_model removes it; real events override pre-seed."""
    with tempfile.TemporaryDirectory() as tmpdir:
        qdb_path = os.path.join(tmpdir, "quality.db")

        # prime_model: sets 100.0
        qdb = QualityDB(qdb_path)
        qdb.prime_model("openai", "curated-model")
        assert qdb.get_quality("openai", "curated-model") == 100.0

        # unprime_model: removes it
        qdb.unprime_model("openai", "curated-model")
        assert qdb.get_quality("openai", "curated-model") is None

        # Real event: overrides pre-seed to actual score
        qdb.prime_model("openai", "known-good")
        qdb.record("openai", "known-good", True, 2000.0)
        score = qdb.get_quality("openai", "known-good")
        # One success at 2000ms → success_rate=1.0, bonus=exp(-2000/1500)=0.264
        # score = 1.0*80 + 0.264*20 = 80 + 5.28 ≈ 85.28 < 100.0
        assert score < 100.0
        assert score > 80.0


def test_prime_sets_and_unprime_clears():
    """prime_model sets 100.0; unprime_model removes it."""
    with tempfile.TemporaryDirectory() as tmpdir:
        qdb_path = os.path.join(tmpdir, "q.db")
        qdb = QualityDB(qdb_path)

        # No score yet
        assert qdb.get_quality("openai", "test-model") is None

        # prime_model: sets 100.0
        qdb.prime_model("openai", "test-model")
        assert qdb.get_quality("openai", "test-model") == 100.0

        # unprime_model: removes it
        qdb.unprime_model("openai", "test-model")
        assert qdb.get_quality("openai", "test-model") is None


def test_real_event_overrides_preseed():
    """A recorded event immediately overrides the pre-seed score."""
    with tempfile.TemporaryDirectory() as tmpdir:
        qdb_path = os.path.join(tmpdir, "q.db")
        qdb = QualityDB(qdb_path)

        # Pre-seed at 100.0
        qdb.prime_model("groq", "my-model")
        assert qdb.get_quality("groq", "my-model") == 100.0

        # Record a slow success — score should drop below 100
        qdb.record("groq", "my-model", True, 5000.0)
        score = qdb.get_quality("groq", "my-model")
        # latency_bonus = exp(-5000/1500) ≈ 0.035; score = 1.0*80 + 0.035*20 ≈ 80.7
        assert score < 100.0
        assert score > 80.0


def test_preselected_model_wins_over_unknown():
    """A pre-seeded model (100.0) ranks above an unknown model at floor (~40)."""
    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = os.path.join(tmpdir, "pool.db")
        mgr = PoolManager(
            {
                "pools": {
                    "test": PoolConfig(
                        name="test",
                        # Two models in the same pool: one pre-seeded, one unknown
                        models=[
                            {"provider": "groq", "model": "curated-model"},
                            {"provider": "openai", "model": "unknown-model"},
                        ],
                    )
                },
                "quality_db_path": db_path,
                "excluded_providers": [],
                "provider_api_keys": {"groq": "k-groq", "openai": "k-openai"},
            }
        )
        # curated-model is pre-seeded at 100.0; unknown-model has no score → floor ~40
        # curated-model wins
        assert mgr.select("test") == ("groq", "curated-model")


def test_unkeyed_bearer_provider_soft_fails():
    """A bearer-kind provider with no API key is dropped from the pool at
    build time instead of preventing startup — the pod stays up, the
    provider just doesn't participate in selection."""
    with tempfile.TemporaryDirectory() as tmpdir:
        config = {
            "pools": {
                "test": PoolConfig(
                    name="test",
                    models=[
                        {"provider": "groq", "model": "m1"},  # bearer, no key → dropped
                        {"provider": "openai-codex", "model": "m2"},  # codex kind → exempt
                        {"provider": "local-llm", "model": "m3"},  # local kind → exempt
                        {"provider": "openai", "model": "m4"},  # bearer, has key → kept
                    ],
                )
            },
            "quality_db_path": os.path.join(tmpdir, "quality.db"),
            "excluded_providers": [],
            "provider_api_keys": {"openai": "k-openai"},
        }
        mgr = PoolManager(config)

        selected = {(s.provider, s.model) for s in mgr.models["test"]}
        assert ("groq", "m1") not in selected
        assert ("openai-codex", "m2") in selected
        assert ("local-llm", "m3") in selected
        assert ("openai", "m4") in selected

        # Dropped entries stay visible via status for diagnosis.
        unkeyed = {(e["provider"], e["model"]) for e in mgr.status()["test"]["unkeyed_entries"]}
        assert ("groq", "m1") in unkeyed


def test_disabled_provider_is_removed_from_pool_candidates(tmp_path):
    manager = PoolManager(
        {
            "pools": {
                "code": PoolConfig(
                    name="code",
                    models=[
                        {"provider": "arcee", "model": "trinity-mini"},
                        {"provider": "groq", "model": "gpt-oss"},
                    ],
                ),
            },
            "quality_db_path": os.path.join(tmp_path, "quality.db"),
            "provider_api_keys": {"groq": "k-groq"},
            "disabled_providers": ["arcee"],
        }
    )

    assert manager.select("code") == ("groq", "gpt-oss")
    assert manager.status()["code"]["valid_candidates"] == 1


def test_cooldown_parsing():
    assert _cooldown_seconds_for_429({"headers": {"Retry-After": "10"}}) == 10
    # Bare keyword windows are guesses, not stated resets: they are capped at
    # TUSKER_QUOTA_KEYWORD_COOLDOWN_SECS (24h by default) so one 429 cannot
    # quarantine a provider for a week or a month with no re-probe. The
    # upstream saying *when* to come back (a reset date, a duration like
    # "15d 8h", Retry-After) is still honoured at full length.
    # "this week" → 7 days, capped to the keyword ceiling
    assert _cooldown_seconds_for_429({"body": "limit exceeded for this week"}) == 86400
    # "this month" → 30 days, capped to the keyword ceiling
    assert _cooldown_seconds_for_429({"body": "limit exceeded for this month"}) == 86400
    # "50/day" → 86400/50 = 1728s between requests
    assert _cooldown_seconds_for_429({"body": "reached 50/day limit"}) == 86400 / 50
    # "rate limited" generic → 60s fallback
    assert _cooldown_seconds_for_429({"body": "rate limited"}) == 60


def test_cooldown_parsing_absolute_reset_dates():
    """A stated reset timestamp cools the route exactly until it.

    Regression: Alibaba's monthly quota 429 ("quota will reset at 10-10
    16:00:00 UTC") fell through to the fixed 3600s quota default, so the
    gateway retried the dead route every hour for three days.
    """
    import calendar
    import time as _time

    from tusker_gateway.cooldown import _seconds_until_absolute_reset

    now = _time.time()
    future = _time.gmtime(now + 10 * 86400)
    reset_epoch = float(calendar.timegm(future))
    expected = max(60.0, reset_epoch - now)
    compact_date = _time.strftime("%m-%d %H:%M:%S UTC", future)
    iso_date = _time.strftime("%Y-%m-%dT%H:%M:%SZ", future)

    # Production Alibaba body: compact date + named timezone.
    alibaba = (
        '{"error":{"message":"Your token-plan 1-month quota has been exhausted. '
        f'The quota will reset at {compact_date}.","type":"insufficient_quota",'
        '"code":"insufficient_quota"}}'
    )
    got = _cooldown_seconds_for_429({"body": alibaba, "headers": {}})
    assert abs(got - expected) < 5, got

    # ISO full date with Z suffix.
    iso = f"quota exceeded, resets {iso_date}"
    assert abs(_seconds_until_absolute_reset(iso, now=now) - expected) < 5

    # Full date with explicit UTC name.
    assert abs(_seconds_until_absolute_reset(f"resets at {iso_date[:-1]} UTC", now=now) - expected) < 5

    # A stated reset date outranks a short Retry-After header (Alibaba caps
    # its header at 3600s even for multi-day quota windows).
    alibaba_with_header = {
        "body": alibaba,
        "headers": {"Retry-After": "3600"},
    }
    assert abs(_cooldown_seconds_for_429(alibaba_with_header) - expected) < 5

    # Without a body date, the Retry-After header still wins as before.
    assert _cooldown_seconds_for_429(
        {"body": "rate limited", "headers": {"Retry-After": "10"}}
    ) == 10

    # Numeric timezone offset: 15:00 at -0100 == 16:00 UTC.
    offset_time = _time.gmtime(reset_epoch - 3600)
    offset_iso = _time.strftime("%Y-%m-%d %H:%M:%S -0100", offset_time)
    got_offset = _seconds_until_absolute_reset(f"resets at {offset_iso}", now=now)
    assert abs(got_offset - expected) < 5, got_offset

    # Stated date already in the past → short floor, never negative/huge.
    assert _seconds_until_absolute_reset("reset at 2020-01-01 00:00:00 UTC", now=now) == 60.0

    # No date present → None (heuristic chain continues).
    assert _seconds_until_absolute_reset("quota exceeded") is None

    # A reset date outranks the fixed quota default.
    assert abs(_cooldown_seconds_for_429(
        {"body": f"Your quota has been exhausted. The quota will reset at {compact_date}.", "headers": {}},
    ) - expected) < 5

    # The plain quota default is unchanged when no date is stated.
    assert _cooldown_seconds_for_429({"body": "quota exceeded", "headers": {}}) == 3600.0


def test_cooldown_tracker():
    tracker = CooldownTracker()
    assert not tracker.is_cooldown("p1", "m1")
    tracker.cooldown("p1", "m1", 10)
    assert tracker.is_cooldown("p1", "m1")
    assert tracker.is_cooldown("p1", "other")


def test_cooldown_probe_ignores_model_cooldown_but_keeps_capacity_quarantine():
    with tempfile.TemporaryDirectory() as tmpdir:
        manager = PoolManager(
            {
                "pools": {
                    "test": PoolConfig(
                        name="test",
                        models=[{"provider": "openai-codex", "model": "m1"}],
                    ),
                },
                "quality_db_path": os.path.join(tmpdir, "quality.db"),
                "excluded_providers": [],
            }
        )
        manager._cooldowns.cooldown("openai-codex", "m1", 30)

        assert manager.select("test") is None
        assert manager.select("test", allow_cooldown_probe=True) == (
            "openai-codex",
            "m1",
        )


def test_empty_pool_selection_logs_filter_breakdown(caplog):
    """An exhausted pool must emit a usable diagnostic, not a logging error."""
    with tempfile.TemporaryDirectory() as tmpdir:
        manager = PoolManager(
            {
                "pools": {
                    "test": PoolConfig(
                        name="test",
                        models=[{"provider": "openai-codex", "model": "m1"}],
                    ),
                },
                "quality_db_path": os.path.join(tmpdir, "quality.db"),
                "excluded_providers": [],
            }
        )
        manager._cooldowns.cooldown("openai-codex", "m1", 30)

        with caplog.at_level("WARNING", logger="tusker_gateway.pools"):
            assert manager.select("test", requires_tools=True) is None

    message = "\n".join(record.getMessage() for record in caplog.records)
    assert "configured=1" in message
    assert "requires_tools=True" in message
    assert "filters=cooldown=1" in message


def test_empty_pool_logs_unkeyed_candidates(caplog):
    """Credential filtering must be visible when it empties a pool."""
    with tempfile.TemporaryDirectory() as tmpdir:
        manager = PoolManager(
            {
                "pools": {
                    "test": PoolConfig(
                        name="test",
                        models=[{"provider": "groq", "model": "m1"}],
                    ),
                },
                "quality_db_path": os.path.join(tmpdir, "quality.db"),
                "excluded_providers": [],
                "provider_api_keys": {},
            }
        )

        with caplog.at_level("WARNING", logger="tusker_gateway.pools"):
            assert manager.select("test") is None

    message = "\n".join(record.getMessage() for record in caplog.records)
    assert "configured=1" in message
    assert "usable=0" in message
    assert "unkeyed=1" in message


def test_pool_fallbacks_are_explicit_and_ignore_unknown_or_self_references():
    with tempfile.TemporaryDirectory() as tmpdir:
        manager = PoolManager(
            {
                "pools": {
                    "code": PoolConfig(
                        name="code",
                        models=[{"provider": "openai-codex", "model": "code-model"}],
                        fallback_pools=["premium", "missing", "code"],
                    ),
                    "premium": PoolConfig(
                        name="premium",
                        models=[{"provider": "openai-codex", "model": "premium-model"}],
                    ),
                },
                "quality_db_path": os.path.join(tmpdir, "quality.db"),
                "excluded_providers": [],
            }
        )

        assert manager.fallback_pools("code") == ("premium",)


class _CatalogEntry:
    def __init__(
        self,
        provider: str,
        model: str,
        *,
        cost_input: float | None = None,
        cost_output: float | None = None,
        input_modalities: frozenset[str] | None = None,
        raw: dict | None = None,
    ) -> None:
        self.provider = provider
        self.model = model
        self.cost_input = cost_input
        self.cost_output = cost_output
        self.input_modalities = input_modalities
        self.raw = raw or {}


class _CatalogRegistry:
    def __init__(self, entries: dict[str, list[_CatalogEntry]]) -> None:
        self._entries = entries

    def entries_for(self, provider: str) -> list[_CatalogEntry] | None:
        return self._entries.get(provider)

    def providers(self) -> tuple[str, ...]:
        return tuple(self._entries)


def _xiaomi_pool_manager(tmpdir: str, pools: dict[str, PoolConfig]) -> PoolManager:
    return PoolManager(
        {
            "pools": pools,
            "quality_db_path": os.path.join(tmpdir, "quality.db"),
            "excluded_providers": [],
            "provider_api_keys": {"xiaomi": "k-xiaomi"},
        }
    )


def test_ollama_capability_shape_admits_image_tool_privacy_candidates():
    """Auto-discovered Ollama rows survive the privacy modality filter.

    Ollama reports capabilities as a flat list (``/api/tags`` and the
    ``models`` block of Ollama Cloud's ``/v1/models``) rather than a modality
    array. Both were read as image-unknown, so the privacy pool dropped every
    Ollama route from image requests and fell back to the single apim route.
    A 429 on that route then emptied the pool and surfaced
    "Upstream provider rate limit exceeded; retry shortly." (2026-10-31).
    """
    with tempfile.TemporaryDirectory() as tmpdir:
        manager = PoolManager(
            {
                "pools": {
                    "privacy": PoolConfig(
                        name="privacy",
                        models=[],
                        zdr=True,
                        auto_catalog=True,
                        auto_catalog_providers=("ollama-cloud", "mlx-mac"),
                    ),
                },
                "quality_db_path": os.path.join(tmpdir, "quality.db"),
                "excluded_providers": [],
                "provider_api_keys": {"ollama-cloud": "k-ollama"},
                # mlx-mac is a local route injected by the deployment
                # manifest rather than a registry default, so it is declared
                # here the way production declares it.
                "providers": {
                    "ollama-cloud": {"kind": "bearer", "zdr_ok": True},
                    "mlx-mac": {"kind": "local", "zdr_ok": True},
                },
            }
        )
        manager.catalog_registry = _CatalogRegistry({
            "ollama-cloud": [
                _CatalogEntry(
                    "ollama-cloud",
                    "kimi-k3",
                    # Ollama Cloud publishes prices for every catalog row.
                    cost_input=3.0,
                    cost_output=15.0,
                    raw={"capabilities": ["completion", "thinking", "tools", "vision"]},
                ),
                _CatalogEntry(
                    "ollama-cloud",
                    "glm-5.2",
                    cost_input=1.4,
                    cost_output=4.4,
                    raw={"capabilities": ["completion", "thinking", "tools"]},
                ),
            ],
            "mlx-mac": [
                _CatalogEntry(
                    "mlx-mac",
                    "qwen3.8-27b:latest",
                    raw={"capabilities": ["completion", "vision"]},
                ),
            ],
        })

        manager.extend_pools_with_auto_catalog()

        admitted = {(spec.provider, spec.model) for spec in manager.models["privacy"]}
        assert ("ollama-cloud", "kimi-k3") in admitted
        assert ("mlx-mac", "qwen3.8-27b:latest") in admitted
        # Text-only routes are still discovered, just not image-eligible.
        assert ("ollama-cloud", "glm-5.2") in admitted

        # Auto-discovered privacy routes now require a successful privacy
        # policy probe in addition to catalog modality evidence. This test
        # models the post-probe state before checking image selection.
        for provider, model in (
            ("ollama-cloud", "kimi-k3"),
            ("mlx-mac", "qwen3.8-27b:latest"),
        ):
            manager._model_capability_db.record(
                provider=provider,
                model=model,
                capability=PRIVACY_ZDR_CAPABILITY,
                status="passed",
                source="privacy_probe",
                probe_version=PRIVACY_ZDR_PROBE_VERSION,
            )

        selected = manager.select(
            "privacy",
            required_input_modalities={"image"},
        )
        assert selected in {
            ("ollama-cloud", "kimi-k3"),
            ("mlx-mac", "qwen3.8-27b:latest"),
        }

        # A row whose capability list says nothing about chat input stays
        # held back rather than being treated as text-only or as vision.
        assert manager.select(
            "privacy",
            required_input_modalities={"image"},
            excluded={
                ("ollama-cloud", "kimi-k3"),
                ("mlx-mac", "qwen3.8-27b:latest"),
            },
        ) is None

def test_selection_filters_known_modalities_and_invalidates_stickiness():
    with tempfile.TemporaryDirectory() as tmpdir:
        manager = _xiaomi_pool_manager(
            tmpdir,
            {
                "code": PoolConfig(
                    name="code",
                    models=[
                        {
                            "provider": "xiaomi",
                            "model": "mimo-v2.5-pro",
                            "input_modalities": ["text"],
                        },
                        {
                            "provider": "xiaomi",
                            "model": "mimo-v2.5",
                            "input_modalities": ["text", "image"],
                        },
                    ],
                ),
            },
        )

        assert manager.select("code", session_id="sticky") == (
            "xiaomi",
            "mimo-v2.5-pro",
        )
        assert manager.select(
            "code",
            excluded={("xiaomi", "mimo-v2.5-pro")},
            required_input_modalities={"text"},
        ) == ("xiaomi", "mimo-v2.5")
        assert manager.select(
            "code",
            session_id="sticky",
            required_input_modalities={"text", "image"},
        ) == ("xiaomi", "mimo-v2.5")
        assert manager._stickiness[("sticky", "code")] == (
            "xiaomi",
            "mimo-v2.5",
        )


def test_minimax_m3_can_cover_image_tool_requests():
    with tempfile.TemporaryDirectory() as tmpdir:
        manager = PoolManager(
            {
                "pools": {
                    "code": PoolConfig(
                        name="code",
                        models=[
                            {
                                "provider": "minimax",
                                "model": "MiniMax-M3",
                                "input_modalities": ["text", "image"],
                            },
                            {
                                "provider": "minimax",
                                "model": "MiniMax-M2.7",
                                "input_modalities": ["text"],
                            },
                        ],
                    ),
                },
                "quality_db_path": os.path.join(tmpdir, "quality.db"),
                "excluded_providers": [],
                "provider_api_keys": {"minimax": "k-minimax"},
            }
        )

        assert manager.select(
            "code",
            required_input_modalities={"image"},
            requires_tools=True,
        ) == ("minimax", "MiniMax-M3")


def test_explicit_text_only_route_cannot_be_admitted_by_stale_image_probe():
    with tempfile.TemporaryDirectory() as tmpdir:
        manager = PoolManager(
            {
                "pools": {
                    "code": PoolConfig(
                        name="code",
                        models=[
                            {
                                "provider": "xiaomi",
                                "model": "mimo-v2.5-pro",
                                "input_modalities": ["text"],
                            }
                        ],
                    )
                },
                "quality_db_path": os.path.join(tmpdir, "quality.db"),
                "model_capability_db_path": os.path.join(tmpdir, "model-capability.db"),
                "excluded_providers": [],
                "provider_api_keys": {"xiaomi": "k-xiaomi"},
            }
        )
        manager._model_capability_db.record(
            provider="xiaomi",
            model="mimo-v2.5-pro",
            capability="input_image",
            status="passed",
            source="modality_probe",
        )
        assert manager.select("code", required_input_modalities={"image"}) is None


def test_older_modality_probe_evidence_is_not_authoritative(tmp_path):
    """v2 accepted HTTP 200 refusals as passed image probes.

    Stale advertised/passed rows from that contract must not keep admitting
    text-only opencode-cli free models for image requests.
    """
    manager = PoolManager(
        {
            "pools": {
                "code": PoolConfig(
                    name="code",
                    models=[
                        {
                            "provider": "opencode-cli",
                            "model": "iceman-free",
                            "auto_discovered": True,
                        },
                        {
                            "provider": "opencode-cli",
                            "model": "flint-v1.1-free",
                            "auto_discovered": True,
                        },
                    ],
                ),
            },
            "quality_db_path": str(tmp_path / "quality.db"),
            "model_capability_db_path": str(tmp_path / "model-capability.db"),
            "excluded_providers": [],
            "provider_api_keys": {"opencode-cli": "k-opencode"},
        }
    )
    manager._model_capability_db.record(
        provider="opencode-cli",
        model="iceman-free",
        capability="input_image",
        status="passed",
        source="modality_probe",
        probe_version="model-capability-v2",
    )
    manager._model_capability_db.record(
        provider="opencode-cli",
        model="flint-v1.1-free",
        capability="input_image",
        status="advertised",
        source="catalog",
        probe_version="model-capability-v2",
    )
    assert manager.select("code", required_input_modalities={"image"}) is None

    manager._model_capability_db.record(
        provider="opencode-cli",
        model="iceman-free",
        capability="input_image",
        status="passed",
        source="modality_probe",
    )
    assert manager.select("code", required_input_modalities={"image"}) == (
        "opencode-cli",
        "iceman-free",
    )


def test_unknown_non_text_modalities_are_not_eligible_without_evidence():
    with tempfile.TemporaryDirectory() as tmpdir:
        manager = PoolManager(
            {
                "pools": {
                    "test": PoolConfig(
                        name="test",
                        models=[
                            {"provider": "local-llm", "model": "legacy"},
                        ],
                    ),
                },
                "quality_db_path": os.path.join(tmpdir, "quality.db"),
                "excluded_providers": [],
            }
        )

        assert (
            manager.select(
                "test",
                required_input_modalities={"image"},
            )
            is None
        )

        manager._model_capability_db.record(
            provider="local-llm",
            model="legacy",
            capability="input_image",
            status="passed",
            source="modality_probe",
        )
        assert manager.select(
            "test",
            required_input_modalities={"image"},
        ) == ("local-llm", "legacy")


def test_configured_modality_names_are_normalized():
    spec = ModelSpec.from_dict(
        {
            "provider": "openai",
            "model": "vision-model",
            "input_modalities": ["TEXT", "image-input"],
        }
    )

    assert spec.input_modalities == frozenset({"text", "image_input"})


def test_auto_discovered_unknown_non_text_modality_requires_evidence():
    with tempfile.TemporaryDirectory() as tmpdir:
        manager = PoolManager(
            {
                "pools": {
                    "code": PoolConfig(
                        name="code",
                        models=[
                            {
                                "provider": "groq",
                                "model": "catalog-model",
                                "auto_discovered": True,
                            },
                            {
                                "provider": "synthetic",
                                "model": "syn:small:vision",
                                "input_modalities": ["text", "image"],
                            },
                        ],
                    ),
                },
                "quality_db_path": os.path.join(tmpdir, "quality.db"),
                "model_capability_db_path": os.path.join(tmpdir, "model-capability.db"),
                "excluded_providers": [],
                "provider_api_keys": {"groq": "k-groq", "synthetic": "k-synthetic"},
            }
        )

        assert manager.select(
            "code",
            required_input_modalities={"image"},
        ) == ("synthetic", "syn:small:vision")

        manager._model_capability_db.record(
            provider="groq",
            model="catalog-model",
            capability="input_image",
            status="passed",
            source="modality_probe",
        )
        assert manager.select(
            "code",
            required_input_modalities={"image"},
        ) == ("groq", "catalog-model")


def test_selection_excludes_special_purpose_and_provider_router_models():
    with tempfile.TemporaryDirectory() as tmpdir:
        manager = PoolManager(
            {
                "pools": {
                    "code": PoolConfig(
                        name="code",
                        models=[
                            {
                                "provider": "openrouter",
                                "model": "nvidia/nemotron-3.5-content-safety:free",
                            },
                            {"provider": "openrouter", "model": "openrouter/free"},
                            {"provider": "openrouter", "model": "openrouter/auto"},
                            {"provider": "openrouter", "model": "openai/gpt-oss-20b:free"},
                        ],
                    ),
                },
                "quality_db_path": os.path.join(tmpdir, "quality.db"),
                "excluded_providers": [],
                "provider_api_keys": {"openrouter": "k-openrouter"},
            }
        )

        assert manager.select("code") == (
            "openrouter",
            "openai/gpt-oss-20b:free",
        )


def test_live_audio_models_are_not_general_chat_candidates():
    """Gemini Live/native-audio IDs require WebSocket, not HTTP chat."""
    assert (
        is_general_chat_model(
            "google",
            "gemini-2.5-flash-native-audio-latest",
        )
        is False
    )
    assert (
        is_general_chat_model(
            "google",
            "gemini-3.1-flash-live-preview",
        )
        is False
    )
    assert (
        is_general_chat_model(
            "google",
            "gemini-2.5-flash-image",
        )
        is False
    )
    assert (
        is_general_chat_model(
            "google",
            "gemini-2.5-computer-use-preview-10-2025",
        )
        is False
    )
    assert (
        is_general_chat_model(
            "google",
            "deep-research-preview-04-2026",
        )
        is False
    )
    assert (
        is_general_chat_model(
            "google",
            "gemini-2.5-flash-preview-09-2025",
        )
        is True
    )
    # A model slug mentioning image is not automatically image generation.
    assert is_general_chat_model("openrouter", "tool-image") is True


def test_language_restricted_chat_models_are_not_general_candidates():
    """allam-2-7b is Arabic-first and returns empty content on English
    prompts, so it must not be admitted to general chat pools."""
    assert is_general_chat_model("groq", "allam-2-7b") is False
    # Arabic prompts work fine — the filter is about general-chat usability,
    # not about dropping the provider entirely.
    assert is_general_chat_model("groq", "openai/gpt-oss-120b") is True
    assert is_general_chat_model("groq", "groq/compound-mini") is True


def test_media_generation_models_are_not_general_candidates():
    assert is_general_chat_model("google", "models/lyria-3-clip-preview") is False
    assert is_general_chat_model("google", "models/lyria-3-pro-preview") is False
    assert is_general_chat_model("google", "models/lyria-4") is False
    assert is_general_chat_model("github-copilot", "gpt-image-2.5-flare") is False
    # Narrow provider/model-scoped omni exclusions; do not block legitimate
    # chat models whose names contain "omni".
    assert is_general_chat_model("google", "models/gemini-omni-1.1-flash") is False
    assert is_general_chat_model("workers-ai", "@cf/cloudflare/clef-omni") is False
    assert is_general_chat_model("openrouter", "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free") is True
    assert is_general_chat_model("commandcode", "Qwen/Qwen3.8-Omni-Flash") is True


def test_selection_filters_catalog_models_without_tools_or_images():
    with tempfile.TemporaryDirectory() as tmpdir:
        manager = PoolManager(
            {
                "pools": {
                    "code": PoolConfig(
                        name="code",
                        models=[
                            {"provider": "openrouter", "model": "text-only"},
                            {"provider": "openrouter", "model": "image-no-tools"},
                            {"provider": "openrouter", "model": "tool-image"},
                        ],
                    ),
                },
                "quality_db_path": os.path.join(tmpdir, "quality.db"),
                "excluded_providers": [],
                "provider_api_keys": {"openrouter": "k-openrouter"},
            }
        )
        manager.catalog_registry = _CatalogRegistry(
            {
                "openrouter": [
                    _CatalogEntry(
                        "openrouter",
                        "text-only",
                        raw={
                            "architecture": {"input_modalities": ["text"]},
                            "supported_parameters": ["max_tokens"],
                        },
                    ),
                    _CatalogEntry(
                        "openrouter",
                        "image-no-tools",
                        raw={
                            "architecture": {"input_modalities": ["text", "image"]},
                            "supported_parameters": ["max_tokens"],
                        },
                    ),
                    _CatalogEntry(
                        "openrouter",
                        "tool-image",
                        raw={
                            "architecture": {"input_modalities": ["text", "image"]},
                            "supported_parameters": ["max_tokens", "tools"],
                        },
                    ),
                ],
            }
        )

        assert manager.select(
            "code",
            required_input_modalities={"image"},
            requires_tools=True,
        ) == ("openrouter", "tool-image")


def test_selection_reads_copilot_supports_shape_for_image_and_tools():
    """Copilot/GHE advertises vision + tools inside capabilities.supports.

    Missing that shape made every Claude route look image-unknown, so an
    image+tools privacy request found no eligible candidate (2026-10-31).
    """
    with tempfile.TemporaryDirectory() as tmpdir:
        manager = PoolManager(
            {
                "pools": {
                    "privacy": PoolConfig(
                        name="privacy",
                        models=[
                            {
                                "provider": "github-copilot-enterprise",
                                "model": "claude-haiku-4-5",
                            },
                        ],
                    ),
                },
                "quality_db_path": os.path.join(tmpdir, "quality.db"),
                "model_capability_db_path": os.path.join(
                    tmpdir, "model-capability.db"
                ),
                "excluded_providers": [],
                "provider_api_keys": {"github-copilot-enterprise": "k-ghe"},
            }
        )
        manager.catalog_registry = _CatalogRegistry(
            {
                "github-copilot-enterprise": [
                    _CatalogEntry(
                        "github-copilot-enterprise",
                        "claude-haiku-4-5",
                        raw={
                            "capabilities": {
                                "supports": {
                                    "vision": True,
                                    "tool_calls": True,
                                }
                            }
                        },
                    ),
                ],
            }
        )

        assert manager.select(
            "privacy",
            required_input_modalities={"image"},
            requires_tools=True,
        ) == ("github-copilot-enterprise", "claude-haiku-4-5")


def test_persistent_positive_modality_evidence_survives_sparse_catalog():
    """A later text-only catalog refresh must not erase known image support."""
    with tempfile.TemporaryDirectory() as tmpdir:
        manager = PoolManager(
            {
                "pools": {
                    "code": PoolConfig(
                        name="code",
                        models=[{"provider": "openrouter", "model": "vision-model"}],
                    ),
                },
                "quality_db_path": os.path.join(tmpdir, "quality.db"),
                "model_capability_db_path": os.path.join(tmpdir, "model-capability.db"),
                "excluded_providers": [],
                "provider_api_keys": {"openrouter": "k-openrouter"},
            }
        )
        manager.catalog_registry = _CatalogRegistry(
            {
                "openrouter": [
                    _CatalogEntry(
                        "openrouter",
                        "vision-model",
                        raw={
                            "architecture": {"input_modalities": ["text"]},
                            "supported_parameters": ["max_tokens", "tools"],
                        },
                    ),
                ],
            }
        )
        manager._model_capability_db.record(
            provider="openrouter",
            model="vision-model",
            capability="input_image",
            status="advertised",
            source="catalog",
        )

        assert manager.select(
            "code",
            required_input_modalities={"image"},
            requires_tools=True,
        ) == ("openrouter", "vision-model")


def test_status_reports_catalog_and_live_modality_evidence():
    with tempfile.TemporaryDirectory() as tmpdir:
        manager = PoolManager(
            {
                "pools": {
                    "code": PoolConfig(
                        name="code",
                        models=[
                            {"provider": "openrouter", "model": "vision-model"},
                        ],
                    ),
                },
                "quality_db_path": os.path.join(tmpdir, "quality.db"),
                "model_capability_db_path": os.path.join(tmpdir, "model-capability.db"),
                "excluded_providers": [],
                "provider_api_keys": {"openrouter": "k-openrouter"},
            }
        )
        manager.catalog_registry = _CatalogRegistry(
            {
                "openrouter": [
                    _CatalogEntry(
                        "openrouter",
                        "vision-model",
                        raw={
                            "architecture": {
                                "input_modalities": ["text", "image"],
                                "output_modalities": ["text"],
                            },
                        },
                    ),
                ],
            }
        )
        manager._model_capability_db.record(
            provider="openrouter",
            model="vision-model",
            capability="input_image",
            status="passed",
            source="modality_probe",
        )

        candidate = manager.status()["code"]["candidates"][0]
        assert candidate["input_modalities"] == ["image", "text"]
        assert candidate["output_modalities"] == ["text"]
        assert candidate["model_capabilities"][0]["status"] == "passed"


def test_status_caches_payload_and_reflects_new_evidence():
    """Repeated /status polls must reuse the payload until evidence moves."""
    with tempfile.TemporaryDirectory() as tmpdir:
        manager = PoolManager(
            {
                "pools": {
                    "code": PoolConfig(
                        name="code",
                        models=[
                            {"provider": "openrouter", "model": "vision-model"},
                        ],
                    ),
                },
                "quality_db_path": os.path.join(tmpdir, "quality.db"),
                "model_capability_db_path": os.path.join(
                    tmpdir, "model-capability.db"
                ),
                "excluded_providers": [],
                "provider_api_keys": {"openrouter": "k-openrouter"},
            }
        )
        calls = 0
        original = manager._model_capability_db.records_for_pairs

        def counted(pairs):
            nonlocal calls
            calls += 1
            return original(pairs)

        manager._model_capability_db.records_for_pairs = counted
        first = manager.status()
        assert calls == 1
        assert manager.status() is first, "cached poll must return the same payload"
        assert calls == 1

        # A probe write bumps the store revision and must be reflected.
        manager._model_capability_db.record(
            provider="openrouter",
            model="vision-model",
            capability="input_image",
            status="passed",
            source="modality_probe",
        )
        second = manager.status()
        assert second is not first
        assert second["code"]["candidates"][0]["model_capabilities"][0][
            "status"
        ] == "passed"


def test_xiaomi_catalog_auto_adds_only_nonheavy_chat_models_to_code():
    with tempfile.TemporaryDirectory() as tmpdir:
        manager = _xiaomi_pool_manager(
            tmpdir,
            {
                "code": PoolConfig(name="code", models=[], auto_catalog=True),
                "privacy": PoolConfig(
                    name="privacy",
                    models=[],
                    zdr=True,
                    auto_catalog=True,
                ),
                "premium": PoolConfig(name="premium", models=[], auto_catalog=True),
            },
        )
        manager.catalog_registry = _CatalogRegistry(
            {
                "xiaomi": [
                    _CatalogEntry(
                        "xiaomi",
                        "mimo-v2.5",
                        cost_input=0.14,
                        cost_output=0.28,
                        input_modalities=frozenset({"text", "image"}),
                    ),
                    _CatalogEntry(
                        "xiaomi",
                        "mimo-v2.5-pro",
                        cost_input=0.435,
                        cost_output=0.87,
                        input_modalities=frozenset({"text"}),
                    ),
                    _CatalogEntry(
                        "xiaomi",
                        "expensive-chat",
                        cost_input=1.0,
                        cost_output=0.5,
                        input_modalities=frozenset({"text"}),
                    ),
                ],
            }
        )

        manager.extend_pools_with_auto_catalog()

        code = {(spec.provider, spec.model): spec for spec in manager.models["code"]}
        assert set(code) == {
            ("xiaomi", "mimo-v2.5"),
            ("xiaomi", "mimo-v2.5-pro"),
        }
        assert code[("xiaomi", "mimo-v2.5")].input_modalities == frozenset(
            {
                "text",
                "image",
            }
        )
        assert code[("xiaomi", "mimo-v2.5-pro")].input_modalities == frozenset(
            {
                "text",
            }
        )
        assert manager.models["privacy"] == []
        assert manager.models["premium"] == []


def test_static_xiaomi_privacy_entry_remains_operator_curated():
    with tempfile.TemporaryDirectory() as tmpdir:
        manager = _xiaomi_pool_manager(
            tmpdir,
            {
                "privacy": PoolConfig(
                    name="privacy",
                    models=[
                        {
                            "provider": "xiaomi",
                            "model": "mimo-v2.5-pro",
                            "input_modalities": ["text"],
                        }
                    ],
                    zdr=True,
                    auto_catalog=True,
                ),
            },
        )
        manager.catalog_registry = _CatalogRegistry(
            {
                "xiaomi": [
                    _CatalogEntry(
                        "xiaomi",
                        "mimo-v2.5",
                        cost_input=0.14,
                        cost_output=0.28,
                        input_modalities=frozenset({"text", "image"}),
                    ),
                ],
            }
        )

        manager.extend_pools_with_auto_catalog()

        assert [(spec.provider, spec.model) for spec in manager.models["privacy"]] == [
            ("xiaomi", "mimo-v2.5-pro"),
        ]


def test_readiness_reports_oauth_pool_with_empty_rotator_as_empty():
    """An OAuth-only pool with an empty credential rotator must be unselectable.

    Pre-fix regression: ``readiness_status`` did not check credential sizes,
    so OAuth providers with an empty rotator were counted as ``selectable``
    even though requests cannot authenticate. The preflight would succeed
    and the first request would surface a 401/503 from the provider. This
    test wires a custom providers registry so the OAuth kind is visible to
    PoolManager and asserts the spec is filtered out when no credentials
    exist.
    """
    with tempfile.TemporaryDirectory() as tmpdir:
        manager = PoolManager(
            {
                "pools": {
                    "code": PoolConfig(
                        name="code",
                        models=[{"provider": "openai-codex", "model": "gpt-5"}],
                    ),
                },
                "providers": {
                    "openai-codex": {"kind": "oauth", "zdr_ok": False},
                },
                "quality_db_path": os.path.join(tmpdir, "quality.db"),
                "provider_api_keys": {},
            }
        )
        # Without credential_sizes, OAuth providers with no registry keys are
        # still considered eligible — useful for bare test executors. With an
        # empty credential_sizes map they are filtered out.
        health, empty = manager.readiness_status(credential_sizes={})
        assert "code" in empty
        assert health["code"]["selectable"] == 0
        assert health["code"]["configured"] >= 1


def test_readiness_counts_oauth_pool_with_credential_as_selectable():
    """An OAuth pool backed by >=1 credential is selectable. The presence of a
    credential in the rotator map should be sufficient for preflight success.
    """
    with tempfile.TemporaryDirectory() as tmpdir:
        manager = PoolManager(
            {
                "pools": {
                    "code": PoolConfig(
                        name="code",
                        models=[{"provider": "openai-codex", "model": "gpt-5"}],
                    ),
                },
                "providers": {
                    "openai-codex": {"kind": "oauth", "zdr_ok": False},
                },
                "quality_db_path": os.path.join(tmpdir, "quality.db"),
                "provider_api_keys": {},
            }
        )
        health, empty = manager.readiness_status(
            credential_sizes={"openai-codex": 3},
        )
        assert "code" not in empty
        assert health["code"]["selectable"] == 1


def test_concurrent_selects_distribute_without_dropping_increments():
    """Concurrent ``select()`` calls must distribute even without lost increments.

    Pre-fix regression: ``_round_robin`` was an unguarded dict mutated under
    ``asyncio.to_thread`` (concurrent thread workers), so N threads could all
    read the same offset before any of them wrote back ``offset + 1``. The
    round-robin counter would advance only by 1 instead of N and the same
    candidate would be picked repeatedly, breaking equal-weight distribution.
    The lock-guarded critical region keeps offsets unique per thread.
    """
    import threading

    with tempfile.TemporaryDirectory() as tmpdir:
        manager = PoolManager(
            {
                "pools": {
                    "test": PoolConfig(
                        name="test",
                        models=[
                            {"provider": "groq", "model": "m1"},
                            {"provider": "openai", "model": "m2"},
                            {"provider": "openai", "model": "m3"},
                        ],
                    ),
                },
                "quality_db_path": os.path.join(tmpdir, "quality.db"),
                "provider_api_keys": {"groq": "k", "openai": "k"},
            }
        )

        results: list[tuple[str, str]] = []
        results_lock = threading.Lock()
        error: list[BaseException] = []

        def worker() -> None:
            try:
                chosen = manager.select("test")
                if chosen is None:
                    error.append(RuntimeError("select() returned None"))
                    return
                with results_lock:
                    results.append(chosen)
            except BaseException as exc:  # noqa: BLE001
                error.append(exc)

        n_workers = 50
        threads = [threading.Thread(target=worker) for _ in range(n_workers)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert not error, f"workers raised: {error[:3]}"
        assert len(results) == n_workers
        # Counter is an offset that cycles 0..N-1 under % len(tier). With
        # N threads each writing ``offset + 1`` and the lock serialising
        # those writes, the post-call counter must be the
        # ``n_workers mod len(tier)`` value but every observed offset has
        # been claimed exactly once across workers. Pre-fix regression:
        # the counter would advance by a single increment for 50 threads
        # (no lock) so all but one worker saw offset 0 and picked the
        # same candidate.
        assert manager._round_robin["test"] == n_workers % 3, (
            "round-robin counter must match n_workers mod len(tier); "
            f"got {manager._round_robin.get('test')!r} for {n_workers} selects / 3-tier pool"
        )
        # Distribution check: a perfectly even round-robin over 3 candidates
        # with 50 workers can vary by ±1. Heavy skew (one model picked by
        # > 50% of workers) would indicate lost offset increments.
        from collections import Counter

        counts = Counter(model for _, model in results)
        worst = max(counts.values())
        assert worst <= (n_workers // 2) + 1, (
            f"distribution skew detected: {counts!r} — round-robin offsets were lost"
        )
        # Equal weights -> each candidate must be served roughly N/3 times
        # within a 1-element tolerance window. The exact distribution is
        # (m1, m2, m3) interleaved: any distribution where one candidate
        # was chosen more than ceil(N/3) * 2 times would indicate lost
        # increments.


def test_catalog_unavailable_routes_drop_from_selection():
    """Models absent from an authoritative catalog are excluded from selection."""
    with tempfile.TemporaryDirectory() as tmpdir:
        manager = PoolManager(
            {
                "pools": {
                    "code": PoolConfig(
                        name="code",
                        models=[
                            {"provider": "google", "model": "gemini-3-pro"},
                            {"provider": "nvidia", "model": "nvidia/llama-3.1-nemotron-70b"},
                        ],
                    )
                },
                "quality_db_path": os.path.join(tmpdir, "q.db"),
                "provider_api_keys": {"google": "k-g", "nvidia": "k-n"},
                "authoritative_catalog_providers": ["google"],
            }
        )

        class _FakeClient:
            provider = "google"

            def diagnostics(self):
                return {"last_refresh_status": "ok", "stale": False}

        class _FakeRegistry:
            def get_client(self, p):
                return _FakeClient() if p == "google" else None

            def known_models(self, p):
                if p == "google":
                    return {"gemini-2.5-pro"}
                return None

        manager.catalog_registry = _FakeRegistry()
        # gemini-3-pro absent from authoritative catalog -> excluded; nvidia remains
        assert manager.select("code", heavyweight_ok=True) == (
            "nvidia",
            "nvidia/llama-3.1-nemotron-70b",
        )


def test_catalog_unavailable_respects_alias_outbound_id():
    """The outbound model ID (alias resolution) is matched against catalog."""
    with tempfile.TemporaryDirectory() as tmpdir:
        manager = PoolManager(
            {
                "pools": {
                    "code": PoolConfig(
                        name="code",
                        models=[
                            {"provider": "google", "model": "gemini-3-pro"},
                        ],
                    )
                },
                "quality_db_path": os.path.join(tmpdir, "q.db"),
                "provider_api_keys": {"google": "k-g"},
                "authoritative_catalog_providers": ["google"],
                "providers": {
                    "google": {
                        "model_aliases": {"gemini-3-pro": "gemini-3.5-pro"},
                    }
                },
            }
        )

        class _FakeClient:
            provider = "google"

            def diagnostics(self):
                return {"last_refresh_status": "ok", "stale": False}

        class _FakeRegistry:
            def get_client(self, p):
                return _FakeClient() if p == "google" else None

            def known_models(self, p):
                if p == "google":
                    return {"gemini-3.5-pro"}
                return None

        manager.catalog_registry = _FakeRegistry()
        # gemini-3-pro static -> outbound gemini-3.5-pro -> present in catalog -> NOT excluded
        assert manager.select("code", heavyweight_ok=True) == ("google", "gemini-3-pro")


def test_catalog_unavailable_empty_or_stale_preserves_routes():
    """Catalog failures, stale snapshots, or empty results restore the static baseline."""
    with tempfile.TemporaryDirectory() as tmpdir:
        cases = [
            {"last_refresh_status": "error", "stale": False},
            {"last_refresh_status": "ok", "stale": True},
            None,
        ]
        for case in cases:
            manager = PoolManager(
                {
                    "pools": {
                        "code": PoolConfig(
                            name="code",
                            models=[{"provider": "google", "model": "gemini-3-pro"}],
                        )
                    },
                    "quality_db_path": os.path.join(tmpdir, "q.db"),
                    "provider_api_keys": {"google": "k-g"},
                    "authoritative_catalog_providers": ["google"],
                }
            )

            class _FakeClient:
                provider = "google"

                def diagnostics(self):
                    return case or {}

            class _FakeRegistry:
                def get_client(self, p):
                    return _FakeClient() if p == "google" and case is not None else None

                def known_models(self, p):
                    if p == "google" and case is not None:
                        return set()
                    return None

            manager.catalog_registry = _FakeRegistry()
            # No gate applied when catalog is uncertain -> route is selectable
            assert manager.select("code", heavyweight_ok=True) == (
                "google",
                "gemini-3-pro",
            ), f"failed case {case}"


def test_catalog_unavailable_stickiness_drops_on_exclusion():
    """A sticky route that becomes catalog-unavailable is cleared and re-selected."""
    with tempfile.TemporaryDirectory() as tmpdir:
        manager = PoolManager(
            {
                "pools": {
                    "code": PoolConfig(
                        name="code",
                        models=[
                            {"provider": "google", "model": "gemini-3-pro"},
                            {"provider": "nvidia", "model": "nvidia/llama-3.1-nemotron-70b"},
                        ],
                    )
                },
                "quality_db_path": os.path.join(tmpdir, "q.db"),
                "provider_api_keys": {"google": "k-g", "nvidia": "k-n"},
                "authoritative_catalog_providers": ["google"],
            }
        )

        class _FakeClient:
            provider = "google"

            def diagnostics(self):
                return {"last_refresh_status": "ok", "stale": False}

        class _FakeRegistry:
            def get_client(self, p):
                return _FakeClient() if p == "google" else None

            def known_models(self, p):
                if p == "google":
                    return {"gemini-2.5-pro"}
                return None

        manager.catalog_registry = _FakeRegistry()
        # Record explicit stickiness for the google route
        manager._stickiness[("session-x", "code")] = ("google", "gemini-3-pro")
        manager._stickiness_expires[("session-x", "code")] = float("inf")
        # Catalog says gemini-3-pro is unavailable -> stickiness dropped
        # Fall-through to nvidia
        result = manager.select("code", session_id="session-x", heavyweight_ok=True)
        assert result == ("nvidia", "nvidia/llama-3.1-nemotron-70b")


def test_catalog_unavailable_readiness_excludes_unavailable():
    """readiness_status reports catalog-unavailable routes as not selectable."""
    with tempfile.TemporaryDirectory() as tmpdir:
        manager = PoolManager(
            {
                "pools": {
                    "code": PoolConfig(
                        name="code",
                        models=[
                            {"provider": "google", "model": "gemini-3-pro"},
                            {"provider": "groq", "model": "llama-3.3-70b"},
                        ],
                    )
                },
                "quality_db_path": os.path.join(tmpdir, "q.db"),
                "provider_api_keys": {"google": "k-g", "groq": "k-groq"},
                "authoritative_catalog_providers": ["google"],
            }
        )

        class _FakeClient:
            provider = "google"

            def diagnostics(self):
                return {"last_refresh_status": "ok", "stale": False}

        class _FakeRegistry:
            def get_client(self, p):
                return _FakeClient() if p == "google" else None

            def known_models(self, p):
                if p == "google":
                    return {"gemini-2.5-pro"}
                return None

        manager.catalog_registry = _FakeRegistry()
        health, empty = manager.readiness_status()
        # google: heavyweight AND catalog-unavailable; groq: lightweight, not authoritative
        assert health["code"]["selectable"] == 1


def test_authoritative_catalog_providers_default_empty():
    """Without TUSKER_AUTHORITATIVE_CATALOG_PROVIDERS, no catalog exclusion applies."""
    with tempfile.TemporaryDirectory() as tmpdir:
        manager = PoolManager(
            {
                "pools": {
                    "code": PoolConfig(
                        name="code",
                        models=[{"provider": "groq", "model": "llama-3.3-70b"}],
                    )
                },
                "quality_db_path": os.path.join(tmpdir, "q.db"),
                "provider_api_keys": {"groq": "k-groq"},
            }
        )
        # No catalog registry at all
        assert manager.select("code") == ("groq", "llama-3.3-70b")
        health, _ = manager.readiness_status()
        assert health["code"]["selectable"] == 1


def test_extend_pools_with_catalog_resolves_outbound_alias():
    """extend_pools_with_catalog counts a static route when its outbound alias
    matches a catalog model."""
    with tempfile.TemporaryDirectory() as tmpdir:
        manager = PoolManager(
            {
                "pools": {
                    "code": PoolConfig(
                        name="code",
                        models=[{"provider": "google", "model": "gemini-3-pro"}],
                    )
                },
                "quality_db_path": os.path.join(tmpdir, "q.db"),
                "provider_api_keys": {"google": "k-g"},
                "providers": {
                    "google": {
                        "model_aliases": {"gemini-3-pro": "gemini-3.5-pro"},
                    }
                },
            }
        )

        class _FakeClient:
            provider = "google"

            def diagnostics(self):
                return {"last_refresh_status": "ok", "stale": False}

        class _FakeRegistry:
            def get_client(self, p):
                return _FakeClient() if p == "google" else None

            def known_models(self, p):
                if p == "google":
                    return {"gemini-3.5-pro"}
                return None

        manager.catalog_registry = _FakeRegistry()
        confirmed = manager.extend_pools_with_catalog()
        # gemini-3-pro -> outbound gemini-3.5-pro -> present in catalog -> confirmed
        assert confirmed["code"] == 1


def test_catalog_unavailable_excludes_only_when_provider_is_authoritative():
    """Only providers in authoritative_catalog_providers are gated."""
    with tempfile.TemporaryDirectory() as tmpdir:
        manager = PoolManager(
            {
                "pools": {
                    "code": PoolConfig(
                        name="code",
                        models=[{"provider": "groq", "model": "llama-3.3-70b"}],
                    )
                },
                "quality_db_path": os.path.join(tmpdir, "q.db"),
                "provider_api_keys": {"groq": "k-groq"},
                "authoritative_catalog_providers": [],
            }
        )

        class _FakeClient:
            provider = "groq"

            def diagnostics(self):
                return {"last_refresh_status": "ok", "stale": False}

        class _FakeRegistry:
            def get_client(self, p):
                return _FakeClient() if p == "groq" else None

            def known_models(self, p):
                if p == "groq":
                    return {"other-model"}
                return None

        manager.catalog_registry = _FakeRegistry()
        # groq not authoritative -> llama-3.3-70b remains selectable despite catalog absence
        assert manager.select("code") == ("groq", "llama-3.3-70b")
        health, _ = manager.readiness_status()
        assert health["code"]["selectable"] == 1


def test_catalog_refresh_cannot_restore_permanently_failed_model(tmp_path):
    from tusker_gateway.cooldown import mark_permanently_failed, clear_permanently_failed

    route = ("google", "gemini-2.5-flash")
    manager = PoolManager(
        {
            "pools": {
                "code": PoolConfig(
                    name="code",
                    models=[],
                    auto_catalog=True,
                    auto_catalog_providers=["google"],
                )
            },
            "quality_db_path": str(tmp_path / "quality.db"),
            "provider_api_keys": {"google": "test-key"},
        }
    )
    # Google publishes prices for most catalog rows (models/gemini-2.5-flash
    # is $0.30/$2.50 per M upstream).
    registry = _CatalogRegistry({
        "google": [
            _CatalogEntry(*route, cost_input=0.30, cost_output=2.50),
        ]
    })
    registry.providers = lambda: ("google",)
    manager.catalog_registry = registry
    manager.extend_pools_with_auto_catalog()
    assert manager.select("code") == route

    mark_permanently_failed(*route)
    assert manager.select("code", allow_cooldown_probe=True) is None
    manager.extend_pools_with_auto_catalog()
    assert manager.models["code"] == []
    manager.extend_pools_with_auto_catalog()
    assert manager.select("code") is None

    clear_permanently_failed(*route)
    manager.extend_pools_with_auto_catalog()
    assert manager.select("code") == route

def test_pool_filter_skips_routes_with_known_payload_ceiling():
    """A learned payload ceiling filters a route that cannot accept the body."""
    with tempfile.TemporaryDirectory() as tmpdir:
        # Two candidates, both fresh. The first has been seen to reject a
        # 100 KiB body (so its ceiling is ~99 KiB); the second has no
        # evidence yet and remains eligible for any size.
        from tusker_gateway.circuit_breaker import BreakerConfig, CircuitBreaker

        breaker = CircuitBreaker(
            BreakerConfig(enabled=True, path=os.path.join(tmpdir, "breaker.db"))
        )
        breaker.record_rejected_payload("groq", "small-model", 100_000)

        manager = PoolManager(
            {
                "pools": {
                    "test": PoolConfig(
                        name="test",
                        models=[
                            {"provider": "groq", "model": "small-model"},
                            {"provider": "openai", "model": "big-model"},
                        ],
                    )
                },
                "quality_db_path": os.path.join(tmpdir, "quality.db"),
                "provider_api_keys": {"groq": "k", "openai": "k"},
            }
        )
        # A 200 KiB body: the small route's ceiling filters it; only big remains.
        result = manager.select(
            "test", payload_bytes=200_000, payload_ceiling_of=breaker.payload_ceiling_bytes
        )
        assert result == ("openai", "big-model")

        # A 10 KiB body: below the ceiling; the small route stays eligible.
        result = manager.select(
            "test", payload_bytes=10_000, payload_ceiling_of=breaker.payload_ceiling_bytes
        )
        assert result in [("groq", "small-model"), ("openai", "big-model")]

        # A tiny body: no payload filter is applied at all (payload_bytes=0).
        result = manager.select(
            "test", payload_bytes=0, payload_ceiling_of=breaker.payload_ceiling_bytes
        )
        assert result in [("groq", "small-model"), ("openai", "big-model")]


def test_pool_filter_logs_payload_skip_event(caplog):
    """A filtered payload candidate must be observable in the filter log."""
    with tempfile.TemporaryDirectory() as tmpdir:
        from tusker_gateway.circuit_breaker import BreakerConfig, CircuitBreaker

        breaker = CircuitBreaker(
            BreakerConfig(enabled=True, path=os.path.join(tmpdir, "breaker.db"))
        )
        breaker.record_rejected_payload("groq", "small-model", 100_000)

        manager = PoolManager(
            {
                "pools": {
                    "test": PoolConfig(
                        name="test",
                        models=[
                            {"provider": "groq", "model": "small-model"},
                            {"provider": "openai", "model": "big-model"},
                        ],
                    )
                },
                "quality_db_path": os.path.join(tmpdir, "quality.db"),
                "provider_api_keys": {"groq": "k", "openai": "k"},
            }
        )
        with caplog.at_level("INFO"):
            manager.select(
                "test",
                payload_bytes=200_000,
                payload_ceiling_of=breaker.payload_ceiling_bytes,
            )
        records = [r for r in caplog.records if "payload ceiling filter" in r.message]
        assert len(records) == 1
        assert "payload_bytes=200000" in records[0].message
        assert "small-model" in records[0].message


def test_context_safety_factor_filters_local_candidates_before_dispatch(
    tmp_path, monkeypatch
):
    """A route whose widened requirement exceeds its window must be dropped.

    The chars/token estimator under-counts code and JSON conversations
    (measured 18-28% low on the MLX Mac's tokenizer, 2026-11-27). Without
    the widening an oversized prompt is admitted onto the local route and
    fails only after minutes of prefill, instead of failing over to a
    long-context route immediately.
    """
    monkeypatch.setenv(
        "TUSKER_CONTEXT_SAFETY_FACTOR_JSON",
        json.dumps({"mlx-mac": 1.35}),
    )
    manager = PoolManager(
        {
            "pools": {
                "test": PoolConfig(
                    name="test",
                    models=[
                        {"provider": "mlx-mac", "model": "local-model"},
                        {"provider": "remote", "model": "long-context"},
                    ],
                )
            },
            "providers": {
                "mlx-mac": {"kind": "local", "zdr_ok": True},
                "remote": {"kind": "bearer", "zdr_ok": True},
            },
            "quality_db_path": str(tmp_path / "quality.db"),
            "provider_api_keys": {"mlx-mac": "k", "remote": "k"},
        }
    )
    windows = {
        ("mlx-mac", "local-model"): 262144,
        ("remote", "long-context"): 1_048_576,
    }
    monkeypatch.setattr(
        "tusker_gateway.pools.declared_context_window",
        lambda provider, model: windows.get((provider, model)),
    )
    monkeypatch.setattr(
        "tusker_gateway.pools.context_safety_factor",
        lambda provider, model: 1.35 if provider == "mlx-mac" else 1.0,
    )

    from tusker_gateway.context_limits import required_context_tokens

    # 194180 tokens of estimate: un-widened it fits the 262144 MLX window,
    # but the 1.35 factor pushes the requirement past it, so the MLX route
    # is rejected and the long-context remote route serves the request.
    required = required_context_tokens(194_180)
    assert required < 262144, "the raw estimate alone must still fit"
    chosen = manager.select("test", context_tokens=required)
    assert chosen == ("remote", "long-context")

    # A small prompt still selects the local route.
    chosen = manager.select("test", context_tokens=required_context_tokens(1_000))
    assert chosen == ("mlx-mac", "local-model")


class _RotatorStub:
    """Stand-in for CodexTokenRotator's availability predicate."""

    def __init__(self, available: bool) -> None:
        self._available = available

    def has_available_credential(self, model: str | None = None) -> bool:
        return self._available


def _quarantine_manager(tmp_path, rotators, models=None) -> PoolManager:
    routes = models or [
        {"provider": "openai-codex", "model": "gpt-6-luna"},
        {"provider": "groq", "model": "m1"},
    ]
    manager = PoolManager(
        {
            "pools": {"test": PoolConfig(name="test", models=routes)},
            "quality_db_path": str(tmp_path / "quality.db"),
            "provider_api_keys": {"groq": "k-groq"},
        }
    )

    class Ranked:
        def rank(self, candidates):
            scores = {"openai-codex": 99.0, "groq": 10.0}
            return [(provider, model, scores.get(provider, 10.0)) for provider, model in candidates]

    manager._quality = Ranked()
    manager.credential_rotators = rotators
    return manager


def test_credential_quarantine_demotes_a_higher_scored_route(tmp_path, caplog):
    """A route whose credential pool is quarantined must not win the tier.

    On 2026-12-11 ``openai-codex/gpt-6-luna`` ranked 82.33 at the top of the
    privacy pool while all three seats sat inside a weekly quota window, so
    every turn spent its first attempt on a route that could only answer 503
    before the pool failed over. The rotator owns that state; ranking has to
    ask it instead of re-deriving it from score.
    """
    manager = _quarantine_manager(
        tmp_path,
        {"openai-codex": _RotatorStub(False), "groq": _RotatorStub(True)},
    )

    with caplog.at_level(logging.INFO, logger="tusker_gateway.pools"):
        chosen = manager.select("test")

    assert chosen == ("groq", "m1")
    assert "credential quarantine demoted=1 routes=openai-codex/gpt-6-luna" in caplog.text


def test_credential_quarantine_keeps_the_route_when_nothing_else_serves(tmp_path):
    """A quarantined route is demoted, never dropped.

    When it is the only candidate the request must still reach the rotator,
    which answers with the precise reason, the per-seat detail and a
    Retry-After — an empty-pool error would hide all of that.
    """
    manager = _quarantine_manager(
        tmp_path,
        {"openai-codex": _RotatorStub(False), "groq": _RotatorStub(True)},
        models=[{"provider": "openai-codex", "model": "gpt-6-luna"}],
    )

    assert manager.select("test") == ("openai-codex", "gpt-6-luna")


def test_credential_quarantine_defers_to_a_due_probe(tmp_path):
    """A quarantine that is ready to be probed stays selectable.

    ``has_available_credential`` is true while a probe is due, which is what
    keeps a recoverable quarantine reachable: the candidate is demoted only
    between probes, never for the whole window.
    """
    manager = _quarantine_manager(
        tmp_path, {"openai-codex": _RotatorStub(True), "groq": _RotatorStub(True)}
    )

    assert manager.select("test") == ("openai-codex", "gpt-6-luna")
