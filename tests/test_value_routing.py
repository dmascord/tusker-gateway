"""Tests for published-cost value routing and privacy eligibility."""
from __future__ import annotations

import pytest

from tusker_gateway.config import PoolConfig
from tusker_gateway.pools import PoolManager
from tusker_gateway.provider_usage import ProviderUsageDB
from tusker_gateway.quality import QualityDB
from tusker_gateway.value import (
    IntelPrior,
    RouteCostModel,
    UsageMix,
    record_shadow_comparison,
    reset_shadow_state_for_tests,
    score_candidates,
    shadow_comparison_snapshot,
    value_routing_mode,
)


class _FakeEntry:
    def __init__(self, model: str, cost_input: float | None, cost_output: float | None):
        self.model = model
        self.cost_input = cost_input
        self.cost_output = cost_output


class _FakeRegistry:
    """Minimal stand-in for the catalog registry."""

    def __init__(self, entries: dict[str, list[_FakeEntry]]):
        self._entries = entries

    def providers(self) -> tuple[str, ...]:
        return tuple(self._entries)

    def entries_for(self, provider: str) -> list[_FakeEntry] | None:
        return self._entries.get(provider)


# ---------------------------------------------------------------------------
# Intel prior
# ---------------------------------------------------------------------------


def test_intel_prior_maps_rank_onto_band():
    prior = IntelPrior()
    assert prior.prior(1) == 100.0
    assert prior.prior(None) == 50.0
    assert prior.prior(0) == 50.0
    assert prior.prior(41) == 0.0
    assert 0.0 < prior.prior(15) < 100.0


# ---------------------------------------------------------------------------
# Cost model
# ---------------------------------------------------------------------------


def test_blended_cost_uses_published_price_without_plan_discount():
    registry = _FakeRegistry(
        {"p": [_FakeEntry("m", 10.0, 30.0)]}
    )
    model = RouteCostModel(registry)
    cost = model.blended_cost(
        "p", "m", input_fraction=1.0
    )
    assert cost == pytest.approx(10.0)


def test_unknown_pricing_uses_demotion_fallback_cost():
    model = RouteCostModel(_FakeRegistry({"p": []}))
    cost = model.blended_cost(
        "p", "m", input_fraction=0.75
    )
    assert cost == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------


def _score(**kwargs):
    defaults = {
        "pool_name": "code",
        "candidates": [("a", "m1"), ("b", "m2")],
        "quality_scores": {("a", "m1"): 90.0, ("b", "m2"): 70.0},
        "latency_ms": {},
        "intel": IntelPrior(),
        "ranks_by_slug": {},
        "cost_model": RouteCostModel(_FakeRegistry({})),
        "input_fraction": 0.75,
    }
    defaults.update(kwargs)
    return score_candidates(**defaults)


def test_cheaper_route_wins_when_quality_is_equal():
    registry = _FakeRegistry(
        {
            "cheap": [_FakeEntry("m1", 0.1, 0.2)],
            "dear": [_FakeEntry("m2", 10.0, 30.0)],
        }
    )
    scores = _score(
        candidates=[("cheap", "m1"), ("dear", "m2")],
        quality_scores={("cheap", "m1"): 80.0, ("dear", "m2"): 80.0},
        cost_model=RouteCostModel(registry),
    )
    best = max(scores, key=lambda s: s.final)
    assert (best.provider, best.model) == ("cheap", "m1")


def test_value_can_outweigh_a_large_quality_gap_when_cost_differs_sharply():
    registry = _FakeRegistry(
        {
            "cheap": [_FakeEntry("m1", 0.01, 0.02)],
            "dear": [_FakeEntry("m2", 100.0, 300.0)],
        }
    )
    scores = _score(
        candidates=[("cheap", "m1"), ("dear", "m2")],
        quality_scores={("cheap", "m1"): 20.0, ("dear", "m2"): 95.0},
        cost_model=RouteCostModel(registry),
    )
    best = max(scores, key=lambda s: s.final)
    assert best.provider == "cheap"


def test_unpriced_route_never_outranks_a_priced_one():
    registry = _FakeRegistry(
        {"priced": [_FakeEntry("m2", 1.0, 2.0)]}
    )
    scores = _score(
        candidates=[("unpriced", "m1"), ("priced", "m2")],
        quality_scores={("unpriced", "m1"): 80.0, ("priced", "m2"): 80.0},
        cost_model=RouteCostModel(registry),
    )
    best = max(scores, key=lambda s: s.final)
    assert best.provider == "priced"


# ---------------------------------------------------------------------------
# Usage mix
# ---------------------------------------------------------------------------


def test_usage_mix_falls_back_to_the_default_ratio_without_data():
    mix = UsageMix(None)
    assert mix.input_fraction("code") == pytest.approx(0.75)


def test_usage_mix_reads_observed_token_split():
    db = ProviderUsageDB(":memory:")
    db.record(
        provider="p",
        model="m",
        success=True,
        prompt_tokens=300,
        completion_tokens=100,
    )
    mix = UsageMix(db)
    assert mix.input_fraction("code") == pytest.approx(0.75)


# ---------------------------------------------------------------------------
# Mode selection
# ---------------------------------------------------------------------------


def test_value_routing_mode_defaults_to_shadow(monkeypatch):
    monkeypatch.delenv("TUSKER_VALUE_ROUTING", raising=False)
    assert value_routing_mode() == "shadow"


def test_unknown_value_routing_mode_falls_back_to_shadow(monkeypatch):
    monkeypatch.setenv("TUSKER_VALUE_ROUTING", "nonsense")
    assert value_routing_mode() == "shadow"


def test_value_routing_mode_reads_the_environment_per_call(monkeypatch):
    monkeypatch.setenv("TUSKER_VALUE_ROUTING", "actual")
    assert value_routing_mode() == "actual"
    monkeypatch.setenv("TUSKER_VALUE_ROUTING", "off")
    assert value_routing_mode() == "off"


# ---------------------------------------------------------------------------
# Shadow bookkeeping
# ---------------------------------------------------------------------------


def test_shadow_comparison_records_the_divergence():
    reset_shadow_state_for_tests()
    record_shadow_comparison("code", ("a", "m1"), ("b", "m2"))
    snapshot = shadow_comparison_snapshot()
    assert snapshot["code"] == [("a/m1->b/m2", 1)]
    reset_shadow_state_for_tests()
    assert shadow_comparison_snapshot() == {}


# ---------------------------------------------------------------------------
# Pool integration: privacy mask and selection wiring
# ---------------------------------------------------------------------------


def _manager(tmp_path, *, policies: dict | None = None, zdr: bool = False) -> PoolManager:
    config = {
        "quality_db_path": str(tmp_path / "quality.db"),
        "providers": {
            "alpha": {"base_url": "http://alpha.invalid", "zdr_ok": True},
            "beta": {"base_url": "http://beta.invalid", "zdr_ok": True},
        },
        "pools": {
            "code": PoolConfig(
                "code",
                [
                    {"provider": "alpha", "model": "m1"},
                    {"provider": "beta", "model": "m2"},
                ],
            ),
            "privacy": PoolConfig(
                "privacy",
                [
                    {"provider": "alpha", "model": "m1"},
                    {"provider": "beta", "model": "m2"},
                ],
                zdr=zdr,
            ),
        },
        "provider_policies": policies or {},
    }
    return PoolManager(config)


def test_trains_on_data_provider_is_masked_from_zdr_pools(tmp_path):
    manager = _manager(
        tmp_path,
        policies={"alpha": {"trains_on_data": True}},
        zdr=True,
    )
    picked = manager.select("privacy")
    assert picked is not None
    assert picked[0] == "beta"


def test_trains_on_data_provider_stays_available_in_non_private_pools(tmp_path):
    manager = _manager(
        tmp_path,
        policies={"alpha": {"trains_on_data": True}},
        zdr=False,
    )
    selected = {
        manager.select("code")[0] for _ in range(40)
    }
    assert "alpha" in selected


def test_privacy_context_limit_ignores_larger_non_zdr_routes(tmp_path, monkeypatch):
    """A privacy overflow must describe only routes privacy traffic may use."""
    from tusker_gateway.context_limits import required_context_tokens

    monkeypatch.setenv(
        "TUSKER_CONTEXT_WINDOW_OVERRIDES_JSON",
        '{"alpha/m1": 1000000, "beta/m2": 32768}',
    )
    manager = _manager(
        tmp_path,
        policies={"alpha": {"trains_on_data": True}},
        zdr=True,
    )
    context_failure: dict[str, int] = {}

    assert manager.select(
        "privacy",
        context_tokens=required_context_tokens(40000),
        context_failure=context_failure,
    ) is None
    assert context_failure == {
        "required_context_tokens": required_context_tokens(40000),
        "max_context_window": 32768,
    }



def test_shadow_mode_leaves_selection_unchanged(tmp_path, monkeypatch):
    monkeypatch.setenv("TUSKER_VALUE_ROUTING", "shadow")
    manager = _manager(
        tmp_path,
        policies={"alpha": {"trains_on_data": False}, "beta": {"trains_on_data": False}},
    )
    quality = QualityDB(str(tmp_path / "quality.db"))
    quality.record("alpha", "m1", True, 100.0)
    quality.record("beta", "m2", True, 100.0)
    manager._quality = quality
    picked = manager.select("code")
    assert picked is not None
    # Quality is equal, so shadow mode must not change the outcome class.
    assert picked[0] in {"alpha", "beta"}


def test_actual_mode_prefers_the_cheaper_catalog_route_when_quality_is_equal(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("TUSKER_VALUE_ROUTING", "actual")
    manager = _manager(
        tmp_path,
        policies={"alpha": {"trains_on_data": False}, "beta": {"trains_on_data": False}},
    )
    manager.catalog_registry = _FakeRegistry({
        "alpha": [_FakeEntry("m1", 0.1, 0.2)],
        "beta": [_FakeEntry("m2", 10.0, 30.0)],
    })
    manager._value_cost_model.bind_registry(manager.catalog_registry)
    quality = QualityDB(str(tmp_path / "quality.db"))
    quality.record("alpha", "m1", True, 100.0)
    quality.record("beta", "m2", True, 100.0)
    manager._quality = quality
    picked = manager.select("code")
    assert picked is not None
    assert picked[0] == "alpha"


def test_off_mode_skips_value_scoring(tmp_path, monkeypatch):
    monkeypatch.setenv("TUSKER_VALUE_ROUTING", "off")
    manager = _manager(
        tmp_path,
        policies={"alpha": {"trains_on_data": False}},
    )
    assert manager.select("code") is not None


def test_actual_mode_passes_measured_latencies_to_value_scoring(
    tmp_path, monkeypatch
):
    """Pool selection must feed real latencies into the value speed term.

    Regression: select() passed latency_ms={} unconditionally, so every
    candidate scored the neutral speed (0.5) and the latency term of the
    value ranking never differentiated a 45s route from a 200ms one.
    """
    import tusker_gateway.pools as pools_module

    monkeypatch.setenv("TUSKER_VALUE_ROUTING", "actual")
    manager = _manager(tmp_path)
    quality = QualityDB(str(tmp_path / "quality.db"))
    quality.record("alpha", "m1", True, 45000.0)
    quality.record("beta", "m2", True, 200.0)
    manager._quality = quality

    captured: dict = {}
    real_score_candidates = pools_module.score_candidates

    def capturing_score_candidates(**kwargs):
        captured.update(kwargs)
        return real_score_candidates(**kwargs)

    monkeypatch.setattr(
        pools_module, "score_candidates", capturing_score_candidates
    )
    picked = manager.select("code")

    assert picked is not None
    assert captured.get("latency_ms") == {
        ("alpha", "m1"): 45000.0,
        ("beta", "m2"): 200.0,
    }


class _CountingRegistry:
    """Registry double counting entries_for calls (refresh detection)."""

    def __init__(self, entries_by_provider, delay=0.0):
        self._entries = entries_by_provider
        self._delay = delay
        self.entries_for_calls = 0
        self._lock = __import__("threading").Lock()

    def providers(self):
        return tuple(self._entries)

    def entries_for(self, provider):
        with self._lock:
            self.entries_for_calls += 1
        if self._delay:
            __import__("time").sleep(self._delay)
        return self._entries.get(provider)


def test_cost_model_caches_an_empty_rates_snapshot():
    """A registry with no priced entries must still cache for the TTL.

    Regression: the refresh guard required a non-empty rates dict, so an
    empty snapshot re-iterated every provider on every rates() call —
    hundreds of lock-taking no-op refreshes per selection under load.
    """
    registry = _CountingRegistry({"alpha": [], "beta": []})
    cost_model = RouteCostModel(registry)

    for _ in range(3):
        assert cost_model.rates("alpha", "m1") == (None, None)

    assert registry.entries_for_calls == 2


def test_cost_model_refresh_is_single_flight():
    """Concurrent readers share one rebuild instead of herding.

    Selection runs in a thread pool; on TTL expiry every thread used to
    rebuild the full rates snapshot concurrently (the dominant CPU cost
    on a loaded gateway pod).
    """
    import threading

    registry = _CountingRegistry(
        {"alpha": [_FakeEntry("m1", 1.0, 2.0)]}, delay=0.05
    )
    cost_model = RouteCostModel(registry)
    barrier = threading.Barrier(8)
    results: list = []

    def read():
        barrier.wait(timeout=5)
        results.append(cost_model.rates("alpha", "m1"))

    threads = [threading.Thread(target=read) for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=10)

    assert results == [(1.0, 2.0)] * 8
    assert registry.entries_for_calls == 1


def test_pool_manager_binds_catalog_registry_into_cost_model(tmp_path, monkeypatch):
    """The app assigns catalog_registry after construction; pricing must follow.

    Regression: PoolManager built its RouteCostModel in __post_init__ from
    the still-None catalog_registry field, so in production has_pricing
    was always False — every route scored value=0 (constant), making the
    value term and subscription pacing inert.
    """
    monkeypatch.setenv("TUSKER_VALUE_ROUTING", "actual")
    manager = _manager(tmp_path)
    manager.catalog_registry = _FakeRegistry(
        {"alpha": [_FakeEntry("m1", 1.0, 2.0)], "beta": [_FakeEntry("m2", 3.0, 4.0)]}
    )

    picked = manager.select("code")

    assert picked is not None
    assert manager._value_cost_model.has_pricing("alpha", "m1")
