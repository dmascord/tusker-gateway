"""Persistent cooldown store.

Wraps `CooldownTracker` with SQLite-backed persistence so cooldowns survive
container restarts.  Records use wall-clock time, not monotonic, so we can
differentiate "still active" from "stale" after a restart.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import logging

logger = logging.getLogger(__name__)

from tusker_gateway.cooldown import (
    MODEL_SCOPED_COOLDOWN_PROVIDERS,
    Cooldown,
    CooldownTracker,
    MAX_COOLDOWN_SECS,
    provider_wide_cooldown_cap,
)
from tusker_gateway.storage import shared_database


@dataclass
class PersistentCooldownStore:
    db_path: Path

    def __post_init__(self) -> None:
        self._db = shared_database(self.db_path, timeout=5.0)
        if not self._db.is_postgres:
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS cooldowns (
                    provider TEXT NOT NULL,
                    model TEXT NOT NULL,
                    until_epoch REAL NOT NULL,
                    updated_at REAL NOT NULL,
                    PRIMARY KEY (provider, model)
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS provider_cooldowns (
                    provider TEXT PRIMARY KEY,
                    until_epoch REAL NOT NULL,
                    updated_at REAL NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS capacity_group_cooldowns (
                    group_name TEXT PRIMARY KEY,
                    until_epoch REAL NOT NULL,
                    updated_at REAL NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS permanent_failures (
                    provider TEXT NOT NULL,
                    model TEXT NOT NULL,
                    failed_at REAL NOT NULL,
                    expires_at REAL,
                    PRIMARY KEY (provider, model)
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS credential_model_exclusions (
                    provider TEXT NOT NULL,
                    credential_id TEXT NOT NULL,
                    model TEXT NOT NULL,
                    failed_at REAL NOT NULL,
                    PRIMARY KEY (provider, credential_id, model)
                )
                """
            )
            conn.commit()

    def _connect(self):
        return self._db.connection()

    def record(self, provider: str, model: str, seconds: float) -> None:
        """Persist a (provider, model) cooldown until `seconds` from now."""
        if seconds <= 0:
            return
        seconds = min(seconds, MAX_COOLDOWN_SECS)
        now = time.time()
        until_epoch = now + seconds
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO cooldowns (provider, model, until_epoch, updated_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(provider, model) DO UPDATE SET
                    until_epoch = excluded.until_epoch,
                    updated_at = excluded.updated_at
                """,
                (provider, model, until_epoch, now),
            )
            # Cooldowns are provider-wide unless the provider publishes
            # model-scoped limits. Persist the same scope that
            # CooldownTracker enforces in memory so a restart cannot
            # immediately probe every model in a quota-exhausted provider.
            if not model or provider.lower() not in MODEL_SCOPED_COOLDOWN_PROVIDERS:
                mirror_until = until_epoch
                if model:
                    # Mirror of one model's window, not a window the upstream
                    # stated provider-wide: cap it exactly as the in-memory
                    # tracker does, or a restart would restore the uncapped
                    # provider-wide quarantine the tracker had already
                    # shortened.
                    mirror_until = now + min(seconds, provider_wide_cooldown_cap())
                self._upsert_provider(conn, provider, mirror_until, now)
            conn.commit()
        logger.debug('persisted cooldown %s/%s for %.0fs', provider, model, seconds)

    @staticmethod
    def _upsert_provider(
        conn: Any,
        provider: str,
        until_epoch: float,
        updated_at: float,
    ) -> None:
        """Store the longest active provider-wide cooldown.

        Only advance ``updated_at`` when the window is actually extended. A
        shorter/later mirror must not re-anchor ``updated_at`` to now, because
        hydration caps legacy oversized rows at ``updated_at + cap``; bumping
        the anchor would turn an already-capped row into a fresh cap-length
        quarantine (and ``purge_expired`` keys off the raw ``until_epoch``).
        """
        greatest = "GREATEST" if getattr(conn, "is_postgres", False) else "MAX"
        conn.execute(
            f"""
            INSERT INTO provider_cooldowns (provider, until_epoch, updated_at)
            VALUES (?, ?, ?)
            ON CONFLICT(provider) DO UPDATE SET
                until_epoch = {greatest}(provider_cooldowns.until_epoch, excluded.until_epoch),
                updated_at = CASE
                    WHEN excluded.until_epoch > provider_cooldowns.until_epoch
                    THEN excluded.updated_at
                    ELSE provider_cooldowns.updated_at
                END
            """,
            (provider, until_epoch, updated_at),
        )

    def record_provider(self, provider: str, seconds: float) -> None:
        """Persist a provider cooldown until `seconds` from now."""
        if seconds <= 0:
            return
        seconds = min(seconds, MAX_COOLDOWN_SECS)
        now = time.time()
        until_epoch = now + seconds
        with self._connect() as conn:
            self._upsert_provider(conn, provider, until_epoch, now)
            conn.commit()

    def record_group(self, group: str, seconds: float) -> None:
        """Persist a shared provider-capacity quarantine window."""
        if not group or seconds <= 0:
            return
        seconds = min(seconds, MAX_COOLDOWN_SECS)
        now = time.time()
        until_epoch = now + seconds
        with self._connect() as conn:
            greatest = "GREATEST" if getattr(conn, "is_postgres", False) else "MAX"
            conn.execute(
                f"""
                INSERT INTO capacity_group_cooldowns (group_name, until_epoch, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(group_name) DO UPDATE SET
                    until_epoch = {greatest}(capacity_group_cooldowns.until_epoch, excluded.until_epoch),
                    updated_at = excluded.updated_at
                """,
                (group, until_epoch, now),
            )
            conn.commit()

    def hydrate_groups(self, tracker: CooldownTracker) -> int:
        """Load active capacity-group quarantines into memory."""
        now_wall = time.time()
        loaded = 0
        with self._connect() as conn:
            for group, until_epoch, _updated in conn.execute(
                "SELECT group_name, until_epoch, updated_at FROM capacity_group_cooldowns"
            ):
                remaining = until_epoch - now_wall
                if remaining <= 0:
                    continue
                tracker.cooldown_group(group, remaining)
                loaded += 1
        logger.info('hydrated %d capacity group cooldowns from store', loaded)
        return loaded

    @staticmethod
    def _capped_provider_remaining(
        until_epoch: float, updated_at: float | None, now_wall: float
    ) -> float:
        """Remaining provider-wide window, anchored at the row's update.

        Rows written before the provider-wide mirror cap existed can hold
        multi-week windows (ollama-cloud to 2027-01-05, workers-ai to
        2027-01-09 in production). Restoring them verbatim quarantined
        the whole provider with nothing re-probing it. Anchoring the cap
        at ``updated_at + cap`` (not ``now + cap``) lets a legacy row
        expire on its own schedule instead of sliding forever.
        """
        cap_until = (updated_at or now_wall) + provider_wide_cooldown_cap()
        return min(until_epoch, cap_until) - now_wall

    def is_provider_active(self, provider: str) -> bool:
        """Return True if provider cooldown is still active."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT until_epoch, updated_at FROM provider_cooldowns WHERE provider = ?",
                (provider,),
            ).fetchone()
        if not row:
            return False
        return self._capped_provider_remaining(row[0], row[1], time.time()) > 0

    def hydrate_providers(self, tracker: CooldownTracker) -> int:
        """Load active provider cooldowns into an in-memory `CooldownTracker`.

        Provider-wide mirror rows for a model-scoped provider are stale as
        soon as that provider is treated per-model: hydrating them would
        resurrect a whole-provider quarantine that the tracker no longer
        creates, blocking healthy sibling routes (for example Command Code's
        free Muse/Beam/Flint/Glyph/Crux routes while one paid route is in
        cooldown). Such rows are deleted rather than restored.
        """
        now_wall = time.time()
        loaded = 0
        removed = 0
        with self._connect() as conn:
            for provider, until_epoch, updated_at in conn.execute(
                "SELECT provider, until_epoch, updated_at FROM provider_cooldowns"
            ):
                remaining = self._capped_provider_remaining(
                    until_epoch, updated_at, now_wall
                )
                if remaining <= 0:
                    continue
                if provider.lower() in MODEL_SCOPED_COOLDOWN_PROVIDERS:
                    # Stale provider-wide mirror for a model-scoped provider.
                    conn.execute(
                        "DELETE FROM provider_cooldowns WHERE provider = ?",
                        (provider,),
                    )
                    removed += 1
                    continue
                tracker.cooldown(provider, "", remaining) # model='' sentinel
                loaded += 1
            conn.commit()
        logger.info(
            'hydrated %d provider cooldowns from store, removed %d stale model-scoped mirrors',
            loaded,
            removed,
        )
        return loaded

    def is_active(self, provider: str, model: str) -> bool:
        """Return True if (provider, model) cooldown is still active in storage."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT until_epoch FROM cooldowns WHERE provider = ? AND model = ?",
                (provider, model),
            ).fetchone()
        if not row:
            return False
        return row[0] > time.time()

    def purge_expired(self) -> int:
        """Remove cooldown rows whose window has elapsed. Returns deleted count."""
        now = time.time()
        cap = provider_wide_cooldown_cap()
        with self._connect() as conn:
            cur = conn.execute(
                "DELETE FROM cooldowns WHERE until_epoch <= ?", (now,)
            )
            group_cur = conn.execute(
                "DELETE FROM capacity_group_cooldowns WHERE until_epoch <= ?",
                (now,),
            )
            # Provider rows written before mirror capping can keep a raw
            # ``until_epoch`` far in the future while ``updated_at + cap`` has
            # already elapsed. Those rows are inert after hydration but would
            # otherwise live forever and can be re-anchored by a bad upsert.
            provider_cur = conn.execute(
                """
                DELETE FROM provider_cooldowns
                WHERE until_epoch <= ?
                   OR (COALESCE(updated_at, 0) + ?) <= ?
                """,
                (now, cap, now),
            )
            conn.commit()
        count = cur.rowcount + group_cur.rowcount + provider_cur.rowcount
        logger.info('purged %d expired cooldowns', count)
        return count

    def hydrate(self, tracker: CooldownTracker) -> int:
        """Load active cooldowns into an in-memory `CooldownTracker`.

        Returns the number of entries hydrated.
        """
        now = time.monotonic()
        now_wall = time.time()
        loaded = 0
        with self._connect() as conn:
            for provider, model, until_epoch, _updated in conn.execute(
                "SELECT provider, model, until_epoch, updated_at FROM cooldowns"
            ):
                remaining = until_epoch - now_wall
                if remaining <= 0:
                    continue
                # Use monotonic remaining time in the in-memory tracker
                tracker.cooldown(provider, model, remaining)
                loaded += 1
        logger.info('hydrated %d cooldowns from store', loaded)
        return loaded

    def rehydrate(self, tracker: CooldownTracker) -> int:
        """Merge stored cooldowns into the tracker, widening but never shrinking.

        A multi-replica deployment writes cooldowns to this shared store on
        every event, but only hydrates it once at process start. A replica
        that never saw the 429 keeps dispatching upstream for the whole
        window: on 2026-11-30 the same ``opencode-go`` models were dispatched
        at 11:23Z and again at 13:05Z despite a 15-day quota cooldown.

        Re-running :meth:`hydrate` is not safe here: setting a cooldown
        replaces rather than extends, so a stored ``updated_at`` older than
        a longer live window could shorten it. This method therefore applies
        only the rows whose stored window is longer than the tracker already
        holds, taking ``max(existing_until, stored_until)``.
        """
        now_wall = time.time()
        loaded = 0
        with self._connect() as conn:
            for provider, model, until_epoch in conn.execute(
                "SELECT provider, model, until_epoch FROM cooldowns"
            ):
                remaining = until_epoch - now_wall
                if remaining <= 0:
                    continue
                current = tracker._cooldowns.get((provider, model))
                monotonic_until = time.monotonic() + remaining
                if current is not None and current.until >= monotonic_until:
                    continue
                tracker.cooldown(provider, model, remaining)
                loaded += 1
            for provider, until_epoch, updated_at in conn.execute(
                "SELECT provider, until_epoch, updated_at FROM provider_cooldowns"
            ):
                remaining = self._capped_provider_remaining(
                    until_epoch, updated_at, now_wall
                )
                if remaining <= 0:
                    continue
                # A model-scoped provider no longer keeps provider-wide mirror
                # rows; hydrating one would resurrect a whole-provider
                # quarantine for healthy sibling routes. Delete the stale row
                # instead of restoring it.
                if provider.lower() in MODEL_SCOPED_COOLDOWN_PROVIDERS:
                    conn.execute(
                        "DELETE FROM provider_cooldowns WHERE provider = ?",
                        (provider,),
                    )
                    continue
                current = tracker._provider_default.get(provider)
                monotonic_until = time.monotonic() + remaining
                if current is not None and current.until >= monotonic_until:
                    continue
                tracker.cooldown(provider, "", remaining)
                loaded += 1
            conn.commit()
        return loaded

    def clear(self, provider: str, model: str) -> None:
        with self._connect() as conn:
            conn.execute(
                "DELETE FROM cooldowns WHERE provider = ? AND model = ?",
                (provider, model),
            )
            conn.commit()

    def record_permanent_failure(self, provider: str, model: str) -> None:
        """Persist a permanent failure marker for a model."""
        now = time.time()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO permanent_failures (provider, model, failed_at, expires_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(provider, model) DO UPDATE SET
                    failed_at = excluded.failed_at,
                    expires_at = excluded.expires_at
                """,
                (provider, model, now, now + MAX_COOLDOWN_SECS),
            )
            conn.commit()
        logger.info("recorded permanent failure %s/%s", provider, model)

    def hydrate_permanent_failures(self) -> int:
        """Load active permanent failure markers into the module-level registry."""
        from tusker_gateway.cooldown import mark_permanently_failed

        now = time.time()
        loaded = 0
        with self._connect() as conn:
            for provider, model, _failed_at, expires_at in conn.execute(
                "SELECT provider, model, failed_at, expires_at FROM permanent_failures"
            ):
                if expires_at is not None and expires_at <= now:
                    continue
                remaining = (expires_at - now) if expires_at is not None else None
                mark_permanently_failed(provider, model, seconds=remaining)
                loaded += 1
        logger.info('hydrated %d permanent failure markers from store', loaded)
        return loaded

    def record_credential_model_exclusion(
        self, provider: str, credential_id: str, model: str
    ) -> None:
        """Persist an account-specific model entitlement failure."""
        if not provider or not credential_id or not model:
            return
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO credential_model_exclusions
                    (provider, credential_id, model, failed_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(provider, credential_id, model) DO UPDATE SET
                    failed_at = excluded.failed_at
                """,
                (provider, credential_id, model, time.time()),
            )
            conn.commit()

    def credential_model_exclusions(self, provider: str) -> set[tuple[str, str]]:
        """Return (credential identity, model) exclusions for one provider."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT credential_id, model FROM credential_model_exclusions WHERE provider = ?",
                (provider,),
            ).fetchall()
        return {(str(credential_id), str(model)) for credential_id, model in rows}

    def status(self) -> dict[str, Any]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT provider, model, until_epoch FROM cooldowns ORDER BY until_epoch DESC"
            ).fetchall()
            group_rows = conn.execute(
                "SELECT group_name, until_epoch FROM capacity_group_cooldowns ORDER BY until_epoch DESC"
            ).fetchall()
        return {
            "active_count": len(rows),
            "entries": [
                {
                    "provider": p,
                    "model": m,
                    "until_epoch": u,
                    "seconds_remaining": max(0.0, u - time.time()),
                }
                for p, m, u in rows
            ],
            "capacity_groups": [
                {
                    "group": group,
                    "until_epoch": until_epoch,
                    "seconds_remaining": max(0.0, until_epoch - time.time()),
                }
                for group, until_epoch in group_rows
            ],
        }
