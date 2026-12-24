"""Elect one gateway replica to run the background probe cycles.

Qualification maintenance (tool, structured, composite, modality, privacy,
quality warm-up) and media qualification all spend upstream requests from
background loops.  With more than one gateway replica each pod ran its own
copies of those loops: shared Postgres evidence lets the second replica skip
some fresh candidates, but overlapping startup/rollout batches and the media
runner (which has no freshness check) still duplicated probes.

This module holds a session-level PostgreSQL advisory lock for the lifetime of
the maintenance supervisor.  Only the lock holder starts the probe loops; the
other replicas stand by.  A replica that crashes or loses its database session
releases the lock, and a standby acquires it and starts the loops after its
normal startup delay.  SQLite storage is single-process by contract, so it is
always primary.

The lock key is deliberately in its own namespace, disjoint from the OAuth
refresh lock namespace in ``oauth_refresh_lock``.
"""

from __future__ import annotations

import asyncio
import logging
import os
import time
from typing import Any

from tusker_gateway.config import load_config
from tusker_gateway.maintenance import (
    _env_float,
    _wait_or_stop,
    qualification_maintenance_loop,
)
from tusker_gateway.media_qualification import media_qualification_loop
from tusker_gateway.storage import Database, shared_database, storage_mode

logger = logging.getLogger(__name__)

# ASCII "MAIN" in the high 32 bits, "TUSK" in the low 32 bits.  Positive
# signed 64-bit value (PostgreSQL bigint advisory lock key).
MAINTENANCE_PRIMARY_LOCK_KEY = 0x4D41494E << 32 | 0x5455534B

_DEFAULT_RETRY_SECS = 5.0
_DEFAULT_HEARTBEAT_SECS = 5.0


def _env_enabled(name: str, default: str = "0") -> bool:
    raw = os.environ.get(name, default)
    return raw.strip().lower() not in {"0", "false", "no", "off"}


class MaintenancePrimaryLease:
    """Session-level PostgreSQL advisory lease for maintenance leadership.

    For PostgreSQL the lease is held on one dedicated pooled connection for
    the lifetime of leadership.  The connection is kept open (and committed
    after lock probes) so the server keeps the advisory lock assigned to this
    session; closing the connection or losing the database session releases it
    automatically.  ``verify`` pings that same session before each cycle so a
    disconnected former primary stops instead of racing a newly promoted one.

    SQLite mode has no cross-process coordination contract, so it is treated
    as always primary.  Tests and local single-replica runs therefore behave
    exactly as before.
    """

    def __init__(
        self,
        *,
        database: Database | Any | None = None,
        lock_key: int = MAINTENANCE_PRIMARY_LOCK_KEY,
    ) -> None:
        self._database = database
        self._lock_key = int(lock_key)
        self._connection_cm: Any = None
        self._connection: Any = None
        self._primary = False
        self._single_process = False

    @property
    def is_primary(self) -> bool:
        return self._primary

    def _db(self) -> Any:
        if self._database is None:
            if storage_mode() != "postgres":
                return None
            config = load_config()
            self._database = shared_database(
                config.get("quality_db_path", "data/quality.db"),
                fallback_policy="critical",
            )
        return self._database

    async def try_acquire(self) -> bool:
        """Try once to become the maintenance primary without blocking."""
        if self._primary:
            return True
        db = self._db()
        if db is None or not db.is_postgres:
            self._single_process = True
            self._primary = True
            return True

        connection_cm = db.connection()
        conn: Any = None
        acquired = False
        try:
            conn = connection_cm.__enter__()
            if not getattr(conn, "is_postgres", False) or getattr(
                conn, "degraded", False
            ):
                raise RuntimeError(
                    "state store unavailable during maintenance primary election"
                )
            row = await asyncio.to_thread(
                lambda: conn.execute(
                    "SELECT pg_try_advisory_lock(?)", (self._lock_key,)
                ).fetchone()
            )
            acquired = bool(row and row[0])
            if acquired:
                # Session advisory locks survive commit; commit the lock probe
                # so this connection is not left idle-in-transaction while it
                # holds leadership for hours.
                await asyncio.to_thread(conn.commit)
                self._connection_cm = connection_cm
                self._connection = conn
                self._primary = True
                return True
            connection_cm.__exit__(None, None, None)
            return False
        except BaseException:
            if conn is not None:
                if acquired:
                    try:
                        await asyncio.to_thread(
                            lambda: conn.execute(
                                "SELECT pg_advisory_unlock(?)", (self._lock_key,)
                            )
                        )
                    except Exception:
                        logger.debug(
                            "maintenance primary unlock after acquire failure failed",
                            exc_info=True,
                        )
                try:
                    connection_cm.__exit__(None, None, None)
                except Exception:
                    logger.debug(
                        "maintenance primary connection cleanup failed",
                        exc_info=True,
                    )
            raise

    async def verify(self) -> bool:
        """Return whether this process still holds the lease session."""
        if not self._primary:
            return False
        if self._single_process:
            return True
        conn = self._connection
        if conn is None:
            self._primary = False
            return False
        try:
            row = await asyncio.to_thread(
                lambda: conn.execute("SELECT 1").fetchone()
            )
            await asyncio.to_thread(conn.commit)
        except Exception:
            self._primary = False
            return False
        if not row or getattr(conn, "degraded", False):
            self._primary = False
            return False
        return True

    async def release(self) -> None:
        """Release the lease and return the dedicated connection to the pool."""
        cm = self._connection_cm
        conn = self._connection
        was_primary = self._primary
        self._primary = False
        self._single_process = False
        self._connection_cm = None
        self._connection = None
        if cm is None:
            return
        if conn is not None and was_primary:
            try:
                await asyncio.to_thread(
                    lambda: conn.execute(
                        "SELECT pg_advisory_unlock(?)", (self._lock_key,)
                    )
                )
                await asyncio.to_thread(conn.commit)
            except Exception:
                logger.debug("maintenance primary unlock failed", exc_info=True)
        try:
            cm.__exit__(None, None, None)
        except Exception:
            logger.debug("maintenance primary release failed", exc_info=True)


async def maintenance_primary_loop(
    stop_event: asyncio.Event,
    *,
    credential_rotators: dict[str, Any] | None = None,
    base_url: str = "http://127.0.0.1:8642",
    lease: MaintenancePrimaryLease | Any | None = None,
    retry_secs: float | None = None,
    heartbeat_secs: float | None = None,
    status: dict[str, Any] | None = None,
    shutdown_grace_secs: float = 2.0,
) -> None:
    """Run qualification and media probe loops only while elected primary."""
    qualification_enabled = _env_enabled(
        "TUSKER_QUALIFICATION_MAINTENANCE_ENABLED", "0"
    )
    media_enabled = _env_enabled("TUSKER_MEDIA_QUALIFICATION_ENABLED", "0")
    if status is not None:
        status.clear()
        status.update(
            {
                "qualification_enabled": qualification_enabled,
                "media_enabled": media_enabled,
                "primary": False,
                "role": (
                    "standby"
                    if qualification_enabled or media_enabled
                    else "disabled"
                ),
                "last_acquired_at": None,
                "last_lost_at": None,
            }
        )
    if not qualification_enabled and not media_enabled:
        return

    retry = (
        max(0.1, float(retry_secs))
        if retry_secs is not None
        else _env_float(
            "TUSKER_MAINTENANCE_PRIMARY_RETRY_SECS",
            _DEFAULT_RETRY_SECS,
            minimum=0.1,
        )
    )
    heartbeat = (
        max(0.1, float(heartbeat_secs))
        if heartbeat_secs is not None
        else _env_float(
            "TUSKER_MAINTENANCE_PRIMARY_HEARTBEAT_SECS",
            _DEFAULT_HEARTBEAT_SECS,
            minimum=0.5,
        )
    )
    lease = lease if lease is not None else MaintenancePrimaryLease()
    waiting_logged = False
    last_error_log = 0.0

    while not stop_event.is_set():
        acquired = False
        election_error: Exception | None = None
        try:
            acquired = await lease.try_acquire()
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            election_error = exc
            now = time.monotonic()
            if now - last_error_log >= 300.0:
                logger.warning(
                    "maintenance primary election unavailable error_class=%s",
                    type(exc).__name__,
                )
                last_error_log = now
            if status is not None:
                status["primary"] = False
                status["role"] = "unavailable"
        if not acquired:
            if election_error is None:
                if not waiting_logged:
                    logger.info(
                        "maintenance primary lease held by another replica; standing by"
                    )
                    waiting_logged = True
                if status is not None and status.get("role") != "standby":
                    status["role"] = "standby"
            if await _wait_or_stop(stop_event, retry):
                break
            continue

        waiting_logged = False
        if status is not None:
            status["primary"] = True
            status["role"] = "primary"
            status["last_acquired_at"] = time.time()
        logger.info(
            "maintenance primary lease acquired; starting maintenance cycles"
        )

        child_stop = asyncio.Event()
        tasks: list[asyncio.Task[Any]] = []
        lease_lost = False
        try:
            if qualification_enabled:
                tasks.append(
                    asyncio.create_task(
                        qualification_maintenance_loop(
                            child_stop,
                            credential_rotators=credential_rotators,
                        ),
                        name="qualification-maintenance",
                    )
                )
            if media_enabled:
                tasks.append(
                    asyncio.create_task(
                        media_qualification_loop(
                            child_stop,
                            base_url=base_url,
                            credential_rotators=credential_rotators,
                        ),
                        name="media-qualification",
                    )
                )
            active = set(tasks)
            while not stop_event.is_set() and active:
                try:
                    await asyncio.wait_for(stop_event.wait(), timeout=heartbeat)
                except asyncio.TimeoutError:
                    pass
                for task in list(active):
                    if not task.done():
                        continue
                    active.discard(task)
                    if task.cancelled():
                        continue
                    exc = task.exception()
                    if exc is not None:
                        logger.warning(
                            "maintenance cycle task failed task=%s error_class=%s",
                            task.get_name(),
                            type(exc).__name__,
                        )
                if stop_event.is_set():
                    break
                try:
                    still_primary = await lease.verify()
                except asyncio.CancelledError:
                    raise
                except Exception:
                    still_primary = False
                if not still_primary:
                    logger.warning(
                        "maintenance primary lease lost; stopping maintenance cycles"
                    )
                    lease_lost = True
                    break
        finally:
            pending: list[asyncio.Task[Any]] = []
            try:
                child_stop.set()
                pending = [task for task in tasks if not task.done()]
                if (
                    pending
                    and not lease_lost
                    and stop_event.is_set()
                    and shutdown_grace_secs > 0
                ):
                    try:
                        _done, still_pending = await asyncio.wait(
                            pending, timeout=shutdown_grace_secs
                        )
                        pending = list(still_pending)
                    except asyncio.CancelledError:
                        pending = [
                            task for task in tasks if not task.done()
                        ]
                        raise
            finally:
                for task in pending:
                    task.cancel()
                try:
                    if tasks:
                        await asyncio.gather(*tasks, return_exceptions=True)
                finally:
                    try:
                        await lease.release()
                    finally:
                        if status is not None:
                            status["primary"] = False
                            if stop_event.is_set():
                                status["role"] = "stopped"
                            else:
                                status["role"] = "standby"
                                status["last_lost_at"] = time.time()

        if stop_event.is_set():
            break
        if await _wait_or_stop(stop_event, retry):
            break


__all__ = [
    "MAINTENANCE_PRIMARY_LOCK_KEY",
    "MaintenancePrimaryLease",
    "maintenance_primary_loop",
]
