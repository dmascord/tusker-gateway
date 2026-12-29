"""Periodic re-hydration keeps every replica's tracker aligned with the store.

``PersistentCooldownStore`` is shared, but a tracker is process-local: only
startup hydration read the store, so with more than one replica a long quota
cooldown recorded by one pod went unenforced on the other until a restart.
On 2026-11-30 the same ``opencode-go`` models were dispatched upstream at
11:23Z and again at 13:05Z despite a 15-day monthly-quota cooldown.

The merge must only ever widen a window: a pod that already honoured a
longer window than the store's row must keep it.
"""

from __future__ import annotations

from pathlib import Path

from tusker_gateway.cooldown import CooldownTracker
from tusker_gateway.persistent_cooldown import PersistentCooldownStore


def _store(tmp_path: Path) -> PersistentCooldownStore:
    return PersistentCooldownStore(db_path=str(tmp_path / "cooldowns.db"))


def test_rehydrate_imports_a_window_this_replica_never_saw(tmp_path):
    """Cooldowns recorded by another pod become active here."""
    other = _store(tmp_path)
    other.record("opencode-go", "minimax-m3", 15 * 86400)

    tracker = CooldownTracker()
    assert not tracker.is_cooldown("opencode-go", "minimax-m3")

    merged = _store(tmp_path).rehydrate(tracker)

    assert merged >= 1
    assert tracker.is_cooldown("opencode-go", "minimax-m3")


def test_rehydrate_never_shrinks_a_longer_live_window(tmp_path):
    """A stored window shorter than one already honoured must win nothing."""
    store = _store(tmp_path)
    store.record("p", "m", 60)

    tracker = CooldownTracker()
    # This pod already holds a longer window for the same route.
    tracker.cooldown("p", "m", 3600)

    store.rehydrate(tracker)

    assert tracker.remaining_cooldown_seconds("p", "m") > 3000


def test_rehydrate_widens_when_the_store_holds_a_longer_window(tmp_path):
    """A stored window longer than one already honoured must win."""
    store = _store(tmp_path)
    tracker = CooldownTracker()
    tracker.cooldown("p", "m", 60)
    store.record("p", "m", 7200)

    store.rehydrate(tracker)

    assert tracker.remaining_cooldown_seconds("p", "m") > 7000



def test_rehydrate_skips_expired_rows(tmp_path):
    """Expired stored windows must not resurrect anything."""
    tracker = CooldownTracker()

    _store(tmp_path).rehydrate(tracker)

    assert not tracker.is_cooldown("x", "y")


def test_rehydrate_imports_provider_wide_sentinels(tmp_path):
    """Provider-wide cooldowns (recorded under the empty model) apply too."""
    store = _store(tmp_path)
    store.record("p", "", 3600)

    tracker = CooldownTracker()
    store.rehydrate(tracker)

    # The empty-model sentinel covers every model on the provider.
    assert tracker.is_cooldown("p", "any-model")
    assert tracker.is_cooldown("p", "other-model")


def test_rehydrate_does_not_resurrect_model_scoped_provider_mirror(tmp_path):
    """A stale provider-wide row for a model-scoped provider must not
    quarantine its healthy siblings after a restart.

    On 2026-12-14 Command Code's paid deepseek route exhausted credits and
    the gateway wrote a provider-wide mirror. After treating Command Code as
    model-scoped, that mirror must be deleted on hydration so the free
    Muse/Beam/Flint/Glyph/Crux routes remain selectable.
    """
    store = _store(tmp_path)
    store.record_provider("commandcode", 3600.0)

    tracker = CooldownTracker()

    # Simulate startup hydration of this replica (or a periodic rehydrate).
    store.hydrate_providers(tracker)

    # The provider-wide mirror must not block any model on commandcode.
    assert not tracker.is_cooldown("commandcode", "meta/muse-ember-1.1:free")
    assert not tracker.is_cooldown("commandcode", "reflection/beam-contributor:free")
    assert not tracker.is_cooldown("commandcode", "recursive/flint-v1.1:free")
    assert not tracker.is_cooldown("commandcode", "stealth/glyph-cluster:free")
    assert not tracker.is_cooldown("commandcode", "stealth/crux-alpha:free")


def test_rehydrate_deletes_stale_model_scoped_provider_mirror(tmp_path):
    """Periodic rehydration must also clear stale provider-wide mirrors."""
    store = _store(tmp_path)
    store.record_provider("commandcode", 3600.0)

    tracker = CooldownTracker()

    store.rehydrate(tracker)

    assert not tracker.is_cooldown("commandcode", "meta/muse-ember-1.1:free")
    assert not tracker.is_cooldown("commandcode", "reflection/beam-contributor:free")
    assert not tracker.is_cooldown("commandcode", "recursive/flint-v1.1:free")
    assert not tracker.is_cooldown("commandcode", "stealth/glyph-cluster:free")
    assert not tracker.is_cooldown("commandcode", "stealth/crux-alpha:free")


def _age_provider_row(tmp_path: Path, provider: str, age_secs: float) -> None:
    import sqlite3
    import time as _time

    conn = sqlite3.connect(str(tmp_path / "cooldowns.db"))
    try:
        conn.execute(
            "UPDATE provider_cooldowns SET updated_at = ? WHERE provider = ?",
            (_time.time() - age_secs, provider),
        )
        conn.commit()
    finally:
        conn.close()


def test_rehydrate_caps_a_legacy_provider_window_from_its_update_time(tmp_path):
    """Pre-cap provider rows must not quarantine a provider for weeks.

    Rows written before the provider-wide mirror cap (2026-12-12) can hold
    7-30 day windows. Rehydration restored them verbatim every 90s, so the
    provider stayed at zero selectable routes with nothing re-probing it.
    The restored window is anchored at the row's updated_at + cap.
    """
    store = _store(tmp_path)
    store.record_provider("workers-ai", 26 * 86400)
    _age_provider_row(tmp_path, "workers-ai", 3 * 86400)

    tracker = CooldownTracker()
    store.rehydrate(tracker)

    assert not tracker.is_cooldown("workers-ai", "any-model")


def test_hydrate_providers_caps_a_fresh_oversized_provider_window(tmp_path):
    """A fresh legacy row is restored for at most the provider-wide cap."""
    from tusker_gateway.cooldown import provider_wide_cooldown_cap

    store = _store(tmp_path)
    store.record_provider("ollama-cloud", 7 * 86400)

    tracker = CooldownTracker()
    store.hydrate_providers(tracker)

    remaining = tracker.remaining_cooldown_seconds("ollama-cloud", "any-model")
    assert 0 < remaining <= provider_wide_cooldown_cap()


def test_model_scoped_provider_mirror_does_not_reanchor_legacy_row(tmp_path):
    """A later model cooldown must not turn an expired capped mirror into a
    fresh 24h provider quarantine for non-model-scoped providers."""
    store = _store(tmp_path)
    store.record_provider("workers-ai", 26 * 86400)
    _age_provider_row(tmp_path, "workers-ai", 3 * 86400)

    # A later short cooldown writes a capped mirror; this must not bump
    # updated_at back to now and revive the provider-wide quarantine.
    store.record("workers-ai", "some/model", 120)

    tracker = CooldownTracker()
    store.rehydrate(tracker)

    # The 120s model cooldown legitimately mirrors for 120s; the legacy 26-day
    # row must not re-anchor it to a fresh ~24h provider-wide window.
    remaining = tracker.remaining_cooldown_seconds("workers-ai", "any-model")
    assert remaining <= 150


def test_purge_expired_removes_legacy_provider_row_by_cap(tmp_path):
    store = _store(tmp_path)
    store.record_provider("workers-ai", 26 * 86400)
    _age_provider_row(tmp_path, "workers-ai", 3 * 86400)

    deleted = store.purge_expired()

    assert deleted >= 1
    tracker = CooldownTracker()
    store.hydrate_providers(tracker)
    assert not tracker.is_cooldown("workers-ai", "any-model")