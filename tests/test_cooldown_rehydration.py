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
