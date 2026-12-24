"""Offline tests for single-primary maintenance election."""
from __future__ import annotations

import asyncio
import pathlib

import pytest

from tusker_gateway.maintenance_primary import (
    MAINTENANCE_PRIMARY_LOCK_KEY,
    MaintenancePrimaryLease,
    maintenance_primary_loop,
)

REPO = pathlib.Path(__file__).resolve().parent.parent


class _Cursor:
    def __init__(self, row):
        self._row = row

    def fetchone(self):
        return self._row


class _FakeConnection:
    def __init__(
        self,
        lock_result: bool = True,
        *,
        is_postgres: bool = True,
        degraded: bool = False,
    ):
        self.is_postgres = is_postgres
        self.degraded = degraded
        self.lock_result = lock_result
        self.queries: list[tuple[str, tuple]] = []
        self.commits = 0
        self.fail_ping = False

    def execute(self, sql: str, parameters=()):
        self.queries.append((sql, tuple(parameters)))
        if "pg_try_advisory_lock" in sql:
            return _Cursor((self.lock_result,))
        if "pg_advisory_unlock" in sql:
            return _Cursor((True,))
        if sql == "SELECT 1":
            if self.fail_ping:
                raise OSError("session lost")
            return _Cursor((1,))
        return _Cursor(None)

    def commit(self) -> None:
        self.commits += 1


class _FakeConnectionContext:
    def __init__(self, connection):
        self.connection = connection
        self.entered = 0
        self.exited = 0

    def __enter__(self):
        self.entered += 1
        return self.connection

    def __exit__(self, *exc):
        self.exited += 1
        return False


class _FakeDatabase:
    is_postgres = True

    def __init__(
        self,
        lock_result: bool = True,
        *,
        degraded: bool = False,
    ):
        self.connection_obj = _FakeConnection(
            lock_result,
            is_postgres=not degraded,
            degraded=degraded,
        )
        self.connection_context = _FakeConnectionContext(self.connection_obj)

    def connection(self):
        return self.connection_context


class _SharedLockState:
    def __init__(self):
        self.holder = None

    def try_lock(self, owner) -> bool:
        if self.holder is not None:
            return False
        self.holder = owner
        return True

    def unlock(self, owner) -> bool:
        if self.holder == owner:
            self.holder = None
            return True
        return False


class _SharedLockConnection(_FakeConnection):
    def __init__(self, owner, state):
        super().__init__(True)
        self.owner = owner
        self.state = state

    def execute(self, sql: str, parameters=()):
        self.queries.append((sql, tuple(parameters)))
        if "pg_try_advisory_lock" in sql:
            return _Cursor((self.state.try_lock(self.owner),))
        if "pg_advisory_unlock" in sql:
            return _Cursor((self.state.unlock(self.owner),))
        if sql == "SELECT 1":
            return _Cursor((1,))
        return _Cursor(None)


class _SharedLockDatabase:
    is_postgres = True

    def __init__(self, owner, state):
        self.connection_obj = _SharedLockConnection(owner, state)
        self.connection_context = _FakeConnectionContext(self.connection_obj)

    def connection(self):
        return self.connection_context


class _ScriptedLease:
    def __init__(self, acquire_results, verify_results):
        self._acquire = list(acquire_results)
        self._verify = list(verify_results)
        self.primary = False
        self.released = 0
        self.try_calls = 0

    @property
    def is_primary(self) -> bool:
        return self.primary

    async def try_acquire(self) -> bool:
        self.try_calls += 1
        entry = self._acquire.pop(0) if self._acquire else False
        if isinstance(entry, BaseException):
            self.primary = False
            raise entry
        self.primary = bool(entry)
        return self.primary

    async def verify(self) -> bool:
        return bool(self._verify.pop(0)) if self._verify else False

    async def release(self) -> None:
        self.released += 1
        self.primary = False


def test_primary_lock_key_is_namespaced_and_disjoint_from_oauth():
    from tusker_gateway.oauth_refresh_lock import _lock_key

    assert MAINTENANCE_PRIMARY_LOCK_KEY == (0x4D41494E << 32 | 0x5455534B)
    assert 0 < MAINTENANCE_PRIMARY_LOCK_KEY < 2**63
    assert (MAINTENANCE_PRIMARY_LOCK_KEY >> 32) != (
        _lock_key("openai-codex", "seat-1") >> 32
    )


@pytest.mark.asyncio
async def test_postgres_lease_acquires_verifies_and_releases():
    db = _FakeDatabase(True)
    lease = MaintenancePrimaryLease(database=db, lock_key=777)

    assert await lease.try_acquire() is True
    assert lease.is_primary is True
    assert db.connection_context.entered == 1
    assert db.connection_context.exited == 0
    assert ("SELECT pg_try_advisory_lock(?)", (777,)) in db.connection_obj.queries
    assert db.connection_obj.commits >= 1

    assert await lease.verify() is True
    assert any(sql == "SELECT 1" for sql, _ in db.connection_obj.queries)

    await lease.release()
    assert lease.is_primary is False
    assert any(
        "pg_advisory_unlock" in sql
        for sql, _ in db.connection_obj.queries
    )
    assert db.connection_context.exited == 1

    # Release is idempotent.
    await lease.release()
    assert db.connection_context.exited == 1


@pytest.mark.asyncio
async def test_postgres_lease_stands_by_when_lock_is_held_elsewhere():
    db = _FakeDatabase(False)
    lease = MaintenancePrimaryLease(database=db, lock_key=777)

    assert await lease.try_acquire() is False
    assert lease.is_primary is False
    assert db.connection_context.entered == 1
    assert db.connection_context.exited == 1
    assert not any(
        "pg_advisory_unlock" in sql
        for sql, _ in db.connection_obj.queries
    )


@pytest.mark.asyncio
async def test_postgres_lease_verify_reports_lost_session():
    db = _FakeDatabase(True)
    lease = MaintenancePrimaryLease(database=db, lock_key=777)
    assert await lease.try_acquire() is True

    db.connection_obj.fail_ping = True
    assert await lease.verify() is False
    assert lease.is_primary is False


@pytest.mark.asyncio
async def test_postgres_lease_rejects_degraded_connection():
    db = _FakeDatabase(True, degraded=True)
    lease = MaintenancePrimaryLease(database=db, lock_key=777)

    with pytest.raises(RuntimeError, match="state store unavailable"):
        await lease.try_acquire()

    assert lease.is_primary is False
    assert db.connection_context.entered == 1
    assert db.connection_context.exited == 1


@pytest.mark.asyncio
async def test_postgres_lease_hands_off_after_primary_release():
    state = _SharedLockState()
    db_a = _SharedLockDatabase("pod-a", state)
    db_b = _SharedLockDatabase("pod-b", state)
    lease_a = MaintenancePrimaryLease(database=db_a, lock_key=777)
    lease_b = MaintenancePrimaryLease(database=db_b, lock_key=777)

    assert await lease_a.try_acquire() is True
    assert await lease_b.try_acquire() is False
    assert db_b.connection_context.exited == 1
    assert state.holder == "pod-a"

    await lease_a.release()
    assert state.holder is None
    assert await lease_b.try_acquire() is True
    assert await lease_b.verify() is True
    assert state.holder == "pod-b"
    await lease_b.release()
    assert state.holder is None


@pytest.mark.asyncio
async def test_sqlite_lease_is_always_primary(monkeypatch):
    monkeypatch.setenv("TUSKER_STORAGE_MODE", "sqlite")
    lease = MaintenancePrimaryLease()

    assert await lease.try_acquire() is True
    assert lease.is_primary is True
    assert await lease.verify() is True

    await lease.release()
    assert lease.is_primary is False


@pytest.mark.asyncio
async def test_primary_supervisor_starts_loops_and_stops_on_lease_loss(
    monkeypatch,
):
    monkeypatch.setenv("TUSKER_QUALIFICATION_MAINTENANCE_ENABLED", "1")
    monkeypatch.setenv("TUSKER_MEDIA_QUALIFICATION_ENABLED", "1")
    started: list[str] = []
    stopped: list[str] = []
    both_started = asyncio.Event()
    both_stopped = asyncio.Event()

    async def fake_qualification(stop_event, **kwargs):
        started.append("qualification")
        if len(started) == 2:
            both_started.set()
        try:
            await stop_event.wait()
        finally:
            stopped.append("qualification")
            if len(stopped) == 2:
                both_stopped.set()

    async def fake_media(stop_event, **kwargs):
        started.append("media")
        if len(started) == 2:
            both_started.set()
        try:
            await stop_event.wait()
        finally:
            stopped.append("media")
            if len(stopped) == 2:
                both_stopped.set()

    monkeypatch.setattr(
        "tusker_gateway.maintenance_primary.qualification_maintenance_loop",
        fake_qualification,
    )
    monkeypatch.setattr(
        "tusker_gateway.maintenance_primary.media_qualification_loop",
        fake_media,
    )
    lease = _ScriptedLease([True, False], [True, False])
    stop = asyncio.Event()
    status: dict = {}
    task = asyncio.create_task(
        maintenance_primary_loop(
            stop,
            lease=lease,
            retry_secs=0.01,
            heartbeat_secs=0.01,
            status=status,
        )
    )

    await asyncio.wait_for(both_started.wait(), timeout=1)
    assert status["primary"] is True
    assert status["role"] == "primary"
    await asyncio.wait_for(both_stopped.wait(), timeout=1)
    for _ in range(100):
        await asyncio.sleep(0.01)
        if status["role"] == "standby" and status.get("last_lost_at"):
            break

    assert set(started) == {"qualification", "media"}
    assert lease.released >= 1
    assert status["primary"] is False
    assert status["role"] == "standby"

    stop.set()
    await asyncio.wait_for(task, timeout=1)


@pytest.mark.asyncio
async def test_standby_supervisor_promotes_when_lease_becomes_available(
    monkeypatch,
):
    monkeypatch.setenv("TUSKER_QUALIFICATION_MAINTENANCE_ENABLED", "1")
    monkeypatch.setenv("TUSKER_MEDIA_QUALIFICATION_ENABLED", "0")
    started = asyncio.Event()

    async def fake_qualification(stop_event, **kwargs):
        started.set()
        await stop_event.wait()

    monkeypatch.setattr(
        "tusker_gateway.maintenance_primary.qualification_maintenance_loop",
        fake_qualification,
    )
    lease = _ScriptedLease([False, True], [True])
    stop = asyncio.Event()
    status: dict = {}
    task = asyncio.create_task(
        maintenance_primary_loop(
            stop,
            lease=lease,
            retry_secs=0.01,
            heartbeat_secs=0.05,
            status=status,
        )
    )
    await asyncio.wait_for(started.wait(), timeout=1)

    assert lease.try_calls >= 2
    assert status["primary"] is True
    assert status["role"] == "primary"

    stop.set()
    await asyncio.wait_for(task, timeout=1)


@pytest.mark.asyncio
async def test_supervisor_reports_unavailable_then_standby(monkeypatch):
    monkeypatch.setenv("TUSKER_QUALIFICATION_MAINTENANCE_ENABLED", "1")
    monkeypatch.setenv("TUSKER_MEDIA_QUALIFICATION_ENABLED", "0")
    started: list[str] = []

    async def fake_qualification(stop_event, **kwargs):
        started.append("qualification")
        await stop_event.wait()

    monkeypatch.setattr(
        "tusker_gateway.maintenance_primary.qualification_maintenance_loop",
        fake_qualification,
    )
    lease = _ScriptedLease([RuntimeError("db unavailable"), False], [])
    stop = asyncio.Event()
    status: dict = {}
    task = asyncio.create_task(
        maintenance_primary_loop(
            stop,
            lease=lease,
            retry_secs=0.2,
            heartbeat_secs=0.05,
            status=status,
        )
    )

    for _ in range(100):
        await asyncio.sleep(0.001)
        if status.get("role") == "unavailable":
            break
    assert status["role"] == "unavailable"
    assert status["primary"] is False

    for _ in range(400):
        await asyncio.sleep(0.001)
        if status.get("role") == "standby":
            break
    assert status["role"] == "standby"
    assert status["primary"] is False
    assert started == []

    stop.set()
    await asyncio.wait_for(task, timeout=1)


@pytest.mark.asyncio
async def test_standby_supervisor_does_not_start_probe_cycles(monkeypatch):
    monkeypatch.setenv("TUSKER_QUALIFICATION_MAINTENANCE_ENABLED", "1")
    monkeypatch.setenv("TUSKER_MEDIA_QUALIFICATION_ENABLED", "1")
    started: list[str] = []

    async def fake_loop(stop_event, **kwargs):
        started.append(kwargs.get("name", "loop"))
        await stop_event.wait()

    monkeypatch.setattr(
        "tusker_gateway.maintenance_primary.qualification_maintenance_loop",
        fake_loop,
    )
    monkeypatch.setattr(
        "tusker_gateway.maintenance_primary.media_qualification_loop",
        fake_loop,
    )
    lease = _ScriptedLease([False, False], [])
    stop = asyncio.Event()
    status: dict = {}
    task = asyncio.create_task(
        maintenance_primary_loop(
            stop,
            lease=lease,
            retry_secs=0.01,
            heartbeat_secs=0.01,
            status=status,
        )
    )
    await asyncio.sleep(0.05)

    assert started == []
    assert lease.try_calls >= 1
    assert lease.released == 0
    assert status["primary"] is False
    assert status["role"] == "standby"

    stop.set()
    await asyncio.wait_for(task, timeout=1)


@pytest.mark.asyncio
async def test_supervisor_gracefully_stops_primary_cycles_on_shutdown(
    monkeypatch,
):
    monkeypatch.setenv("TUSKER_QUALIFICATION_MAINTENANCE_ENABLED", "1")
    monkeypatch.setenv("TUSKER_MEDIA_QUALIFICATION_ENABLED", "0")
    started = asyncio.Event()
    stopped = asyncio.Event()

    async def fake_qualification(stop_event, **kwargs):
        started.set()
        await stop_event.wait()
        stopped.set()

    monkeypatch.setattr(
        "tusker_gateway.maintenance_primary.qualification_maintenance_loop",
        fake_qualification,
    )
    lease = _ScriptedLease([True], [True])
    stop = asyncio.Event()
    status: dict = {}
    task = asyncio.create_task(
        maintenance_primary_loop(
            stop,
            lease=lease,
            retry_secs=0.01,
            heartbeat_secs=0.05,
            status=status,
        )
    )
    await asyncio.wait_for(started.wait(), timeout=1)
    stop.set()
    await asyncio.wait_for(task, timeout=1)

    assert stopped.is_set()
    assert lease.released == 1
    assert status["role"] == "stopped"
    assert status["primary"] is False


def test_app_starts_single_primary_supervisor_not_raw_loops():
    source = (REPO / "tusker_gateway" / "app.py").read_text()
    assert "maintenance_primary_loop" in source
    assert "qualification_maintenance_loop" not in source
    assert "media_qualification_loop" not in source
