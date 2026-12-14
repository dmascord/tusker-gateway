"""Tests for the SQLite/PostgreSQL state target selection."""
from __future__ import annotations

import logging

from tusker_gateway import storage as storage_module
from tusker_gateway.storage import (
    StorageUnavailableError,
    _DEFAULT_EPOCH_WIDEN_MAX_TABLE_BYTES,
    epoch_widen_max_table_bytes,
    is_postgres_target,
    shared_database,
    shared_state_target,
    state_degraded_mode,
    state_database_url,
    storage_status,
    widen_epoch_columns,
    widen_epoch_columns_on,
)
from tusker_gateway.rate_limit import RateLimitConfig, RateLimitPolicy, RateLimiter


def test_state_database_url_prefers_explicit_state_name():
    assert state_database_url({
        "TUSKER_STORAGE_MODE": "postgres",
        "TUSKER_STATE_DATABASE_URL": "postgresql://state",
        "TUSKER_DATABASE_URL": "postgresql://alias",
    }) == "postgresql://state"


def test_state_database_url_accepts_compatibility_alias():
    assert state_database_url({
        "TUSKER_STORAGE_MODE": "postgres",
        "TUSKER_DATABASE_URL": "postgresql://alias",
    }) == (
        "postgresql://alias"
    )


def test_state_degraded_mode_accepts_only_known_policies():
    assert state_degraded_mode({"TUSKER_STATE_DEGRADED_MODE": "critical"}) == "critical"
    assert state_degraded_mode({"TUSKER_STATE_DEGRADED_MODE": "unexpected"}) == "advisory"


def test_shared_state_target_preserves_memory_databases(monkeypatch):
    monkeypatch.setenv("TUSKER_STORAGE_MODE", "postgres")
    monkeypatch.setenv("TUSKER_STATE_DATABASE_URL", "postgresql://state")
    assert shared_state_target(":memory:") == ":memory:"


def test_shared_state_target_uses_postgres_when_configured(monkeypatch):
    monkeypatch.setenv("TUSKER_STORAGE_MODE", "postgres")
    monkeypatch.setenv("TUSKER_STATE_DATABASE_URL", "postgresql://state")
    assert shared_state_target("/tmp/quality.db") == "postgresql://state"
    assert is_postgres_target("postgres://state")
    assert is_postgres_target("postgresql://state")
    assert not is_postgres_target("/tmp/quality.db")


def test_advisory_postgres_outage_uses_noop_process_local_fallback(monkeypatch):
    monkeypatch.setenv("TUSKER_STORAGE_MODE", "postgres")
    monkeypatch.setenv("TUSKER_STATE_DATABASE_URL", "postgresql://state")
    database = shared_database("/tmp/ignored-quality.db")

    with database.connection() as connection:
        assert connection.execute("SELECT 1").fetchone() is None
        connection.commit()

    status = storage_status()
    assert status["configured"] is True
    assert status["degraded"] is True
    assert status["backend"] == "degraded"


def test_critical_postgres_outage_raises_without_sqlite_fallback(monkeypatch):
    monkeypatch.setenv("TUSKER_STORAGE_MODE", "postgres")
    monkeypatch.setenv("TUSKER_STATE_DATABASE_URL", "postgresql://state")
    database = shared_database("/tmp/ignored-rate-limit.db", fallback_policy="critical")

    try:
        with database.connection():
            pass
    except StorageUnavailableError:
        pass
    else:
        raise AssertionError("critical state unexpectedly used a fallback connection")


def test_rate_limiter_stays_enabled_and_fails_closed_when_postgres_is_down(monkeypatch):
    monkeypatch.setenv("TUSKER_STORAGE_MODE", "postgres")
    monkeypatch.setenv("TUSKER_STATE_DATABASE_URL", "postgresql://state")
    limiter = RateLimiter(
        RateLimitConfig(
            enabled=True,
            path="/tmp/ignored-rate-limit.db",
            default_policy=RateLimitPolicy(),
        )
    )
    assert limiter._config.enabled is True
    try:
        limiter.check("test-key")
    except StorageUnavailableError:
        pass
    else:
        raise AssertionError("rate limiter did not fail closed")


# ---------------------------------------------------------------------------
# Single-precision epoch columns
# ---------------------------------------------------------------------------
#
# ``REAL`` is float4 on PostgreSQL: at ~1.7e9 epoch seconds one ulp is 128 s,
# so cooldown expiry, rate-limit refill and TTL timestamps were stored up to
# ±64 s away from the value the gateway passed in (the audit ``created_at``
# anomaly was one instance of this). SQLite's ``REAL`` is float64 and must be
# left alone.


class _StubCursor:
    def __init__(self, rows=()):
        self._rows = list(rows)

    def fetchall(self):
        return list(self._rows)

    def fetchone(self):
        return self._rows[0] if self._rows else None


class _StubConnection:
    degraded = False

    def __init__(self, real_columns):
        self.real_columns = list(real_columns)
        self.statements: list[str] = []

    def execute(self, sql, parameters=()):
        text = " ".join(str(sql).split())
        self.statements.append(text)
        if "information_schema.columns" in text:
            return _StubCursor(self.real_columns)
        return _StubCursor()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class _StubDatabase:
    is_postgres = True

    def __init__(self, real_columns):
        self._conn = _StubConnection(real_columns)

    def connection(self):
        return self._conn


def test_widen_epoch_columns_is_a_noop_for_sqlite(monkeypatch):
    monkeypatch.setenv("TUSKER_STORAGE_MODE", "sqlite")
    monkeypatch.delenv("TUSKER_STATE_DATABASE_URL", raising=False)

    assert widen_epoch_columns(shared_database(":memory:")) == []


def test_widen_epoch_columns_widens_only_epoch_columns():
    db = _StubDatabase([
        ("cooldowns", "until_epoch"),
        ("buckets", "last_refill_at"),
        ("usage", "period_start"),
        ("model_events", "latency_ms"),
        ("breakers", "cooldown_secs"),
        ("model_quality", "quality_score"),
    ])

    widened = widen_epoch_columns(db)

    assert widened == [
        "cooldowns.until_epoch",
        "buckets.last_refill_at",
        "usage.period_start",
    ]
    alters = [s for s in db._conn.statements if s.startswith("ALTER TABLE")]
    assert alters[0] == (
        "ALTER TABLE cooldowns ALTER COLUMN until_epoch "
        "TYPE double precision USING until_epoch::double precision"
    )
    # Scores, durations and token counts are not epoch seconds; rewriting
    # them would be pointless churn on the startup path.
    assert not any(
        name in " ".join(alters)
        for name in ("latency_ms", "cooldown_secs", "quality_score")
    )


def test_widen_epoch_columns_is_idempotent():
    db = _StubDatabase([])

    assert widen_epoch_columns(db) == []
    assert [s for s in db._conn.statements if s.startswith("ALTER TABLE")] == []


def test_widen_epoch_columns_on_accepts_an_open_connection():
    conn = _StubConnection([("audit_events", "created_at")])

    widened = widen_epoch_columns_on(conn, table="audit_events")

    assert widened == ["audit_events.created_at"]
    assert conn.statements[0].endswith("AND table_name = ?")


# ---------------------------------------------------------------------------
# Per-table transaction isolation of the epoch sweep
# ---------------------------------------------------------------------------
#
# 9387d74 shipped the hardening with three defects the SQLite-only tests
# could not see (see docs/incidents/2026-12-13-epoch-sweep-startup-wedge.md):
#
# 1. The catalog query opens an implicit transaction on psycopg, so the
#    helper's ``transaction()`` created SAVEPOINTs and the ALTER's
#    AccessExclusiveLock survived every RELEASE until the whole sweep ended —
#    the exact lock accumulation that wedged the gateway.
# 2. ``SET LOCAL lock_timeout = 15s`` unquoted is a PostgreSQL syntax error,
#    so every ALTER failed and the sweep silently widened nothing.
# 3. One failed ALTER aborted the whole sweep, despite the docstring's
#    "never raises" promise.
#
# ``_FakeRaw`` models psycopg's real transaction state machine so these
# tests fail against each defect.


class _FakeLockNotAvailable(Exception):
    """Stands in for psycopg.errors.LockNotAvailable."""


class _FakeRaw:
    """Mimics psycopg's implicit-transaction + savepoint behavior.

    Exposes ``set_autocommit`` (psycopg 3 connections always do) so the code
    under test takes its real PostgreSQL branch rather than a test-stub
    fallback.
    """

    def set_autocommit(self, value):  # pragma: no cover - interface shim
        raise AssertionError("the sweep must not switch the pooled connection to autocommit")

    def __init__(self, real_columns):
        self.statements: list[str] = []
        self.commits = 0
        self.rollbacks = 0
        # psycopg is not in autocommit: any execute starts a transaction.
        self._in_transaction = False
        self._savepoints: list[str] = []
        self.fail_on: set[str] = set()
        self._real_columns = list(real_columns)

    def execute(self, sql, parameters=()):
        text = " ".join(str(sql).split())
        self.statements.append(text)
        upper = text.upper()
        lowered = text.lower()
        if upper.startswith("BEGIN"):
            self._in_transaction = True
            return _StubCursor()
        if upper.startswith("SAVEPOINT"):
            self._savepoints.append(text)
            return _StubCursor()
        if upper.startswith("RELEASE"):
            self._savepoints.pop()
            return _StubCursor()
        if upper.startswith("ROLLBACK TO"):
            self._savepoints.pop()
            self._in_transaction = True  # aborted transaction stays open
            return _StubCursor()
        if "information_schema" in lowered:
            # Any read on a non-autocommit psycopg connection opens a
            # transaction; the sweep must commit it before altering.
            self._in_transaction = True
            return _StubCursor(self._real_columns)
        if "pg_total_relation_size" in lowered:
            table = str(parameters[0]) if parameters else ""
            if table == "turn_captures":
                return _StubCursor([(200 * 1024 * 1024,)])
            return _StubCursor([(1024,)])
        if upper.startswith("SET LOCAL"):
            return _StubCursor()
        if upper.startswith("ALTER TABLE"):
            target = text.split()[2]
            if target in self.fail_on:
                raise _FakeLockNotAvailable("lock timeout exceeded (fake)")
            self._in_transaction = True
            return _StubCursor()
        self._in_transaction = True
        return _StubCursor()

    # psycopg semantics the sweep depends on: entering transaction() while a
    # transaction is already open creates a SAVEPOINT instead of BEGIN.
    def transaction(self):
        return _FakeTransaction(self)

    def commit(self):
        self.commits += 1
        self.statements.append("COMMIT")
        self._in_transaction = False
        self._savepoints.clear()

    def rollback(self):
        self.rollbacks += 1
        self.statements.append("ROLLBACK")
        self._in_transaction = False
        self._savepoints.clear()


class _FakeTransaction:
    """A psycopg ``transaction()`` block over ``_FakeRaw``.

    Mirrors psycopg 3 exactly: an open transaction means a SAVEPOINT whose
    exit RELEASEs it and leaves the enclosing transaction (and every lock it
    holds) alive; only a block entered from the idle state issues BEGIN and
    commits on success.
    """

    def __init__(self, raw):
        self._raw = raw
        self._savepoint = None

    def __enter__(self):
        if self._raw._in_transaction:
            self._savepoint = f"sp_{len(self._raw._savepoints) + 1}"
            self._raw.execute(f"SAVEPOINT {self._savepoint}")
        else:
            self._raw.execute("BEGIN")
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        if self._savepoint is not None:
            if exc_type is not None:
                self._raw.execute(f"ROLLBACK TO {self._savepoint}")
                self._raw.execute(f"RELEASE {self._savepoint}")
            else:
                self._raw.execute(f"RELEASE {self._savepoint}")
            return False
        if exc_type is not None:
            self._raw.rollback()
        else:
            self._raw.commit()
        return False


class _FakeConnWrapper:
    """A DatabaseConnection-shaped wrapper exposing ``_raw``."""

    is_postgres = True
    degraded = False

    def __init__(self, raw):
        self._raw = raw

    def execute(self, sql, parameters=()):
        return self._raw.execute(sql, parameters)

    def commit(self):
        self._raw.commit()

    def rollback(self):
        self._raw.rollback()


def _statements(raw):
    return [" ".join(s.split()).upper() for s in raw.statements]


def _assert_widens_via_real_transactions(raw):
    """Each ALTER must run inside its own committed transaction.

    A table whose ALTER is wrapped in a SAVEPOINT keeps its
    AccessExclusiveLock until the enclosing transaction ends, so the sweep
    must emit BEGIN and never SAVEPOINT (the defect that made 9387d74 a no-op
    hardening), and must COMMIT before touching the next table.
    """
    statements = _statements(raw)
    alters = [i for i, s in enumerate(statements) if s.startswith("ALTER TABLE")]
    assert alters, "no ALTER TABLE executed"
    assert not any(s.startswith("SAVEPOINT") for s in statements), (
        "sweep nested ALTERs in SAVEPOINTs: locks accumulate until the "
        "outer commit instead of being released per table"
    )
    begins = [i for i, s in enumerate(statements) if s == "BEGIN"]
    assert len(begins) == len(alters), (
        f"one BEGIN per ALTER expected: {len(begins)} BEGIN vs "
        f"{len(alters)} ALTER — locks would accumulate across tables"
    )
    for index, alter_index in enumerate(alters):
        bound = alters[index + 1] if index + 1 < len(alters) else len(statements)
        following = statements[alter_index + 1:bound]
        assert any(s in ("COMMIT", "ROLLBACK") for s in following), (
            f"ALTER at {alter_index} left its transaction open across tables: "
            + " | ".join(following)
        )


def test_sweep_commits_each_alter_in_its_own_transaction():
    raw = _FakeRaw([
        ("cooldowns", "until_epoch"),
        ("buckets", "last_refill_at"),
    ])
    conn = _FakeConnWrapper(raw)

    widened = widen_epoch_columns_on(conn)

    assert widened == ["cooldowns.until_epoch", "buckets.last_refill_at"]
    _assert_widens_via_real_transactions(raw)
    assert raw.rollbacks == 0


def test_sweep_timeouts_use_valid_sql_and_precede_each_alter():
    raw = _FakeRaw([("audit_events", "created_at")])
    conn = _FakeConnWrapper(raw)

    widened = widen_epoch_columns_on(conn)

    assert widened == ["audit_events.created_at"]
    statements = _statements(raw)
    alter_indexes = [i for i, s in enumerate(statements) if s.startswith("ALTER TABLE")]
    for idx in alter_indexes:
        window = statements[max(0, idx - 3):idx]
        assert any("SET LOCAL LOCK_TIMEOUT" in s for s in window), (
            f"no lock_timeout before ALTER at {idx}"
        )
        assert any("SET LOCAL STATEMENT_TIMEOUT" in s for s in window), (
            f"no statement_timeout before ALTER at {idx}"
        )
        lock = next(s for s in window if "LOCK_TIMEOUT" in s)
        statement = next(s for s in window if "STATEMENT_TIMEOUT" in s)
        # PostgreSQL rejects unquoted unit strings ("trailing junk after
        # numeric literal"); only bare integers or quoted strings are valid.
        assert lock.split("=")[1].strip().isdigit()
        assert statement.split("=")[1].strip().isdigit()


def test_sweep_isolates_a_failed_table_and_continues():
    raw = _FakeRaw([
        ("a_table", "created_at"),
        ("b_table", "until_epoch"),
        ("c_table", "expires_at"),
    ])
    raw.fail_on = {"a_table"}
    conn = _FakeConnWrapper(raw)

    widened = widen_epoch_columns_on(conn)

    assert widened == ["b_table.until_epoch", "c_table.expires_at"]
    _assert_widens_via_real_transactions(raw)
    assert raw.rollbacks >= 1


def test_sweep_skips_oversized_tables_with_a_warning(monkeypatch, caplog):
    raw = _FakeRaw([
        ("turn_captures", "created_at"),
        ("cooldowns", "until_epoch"),
    ])
    conn = _FakeConnWrapper(raw)
    monkeypatch.setattr(storage_module, "epoch_widen_max_table_bytes", lambda: 100 * 1024 * 1024)

    with caplog.at_level(logging.WARNING, logger="tusker_gateway.storage"):
        widened = widen_epoch_columns_on(conn)

    assert widened == ["cooldowns.until_epoch"]
    alters = [s for s in _statements(raw) if s.startswith("ALTER TABLE")]
    assert not any("turn_captures" in s for s in alters), "oversized table was rewritten"
    assert any("turn_captures" in record.message for record in caplog.records)


def test_sweep_size_guard_disabled_widens_large_tables(monkeypatch):
    raw = _FakeRaw([("turn_captures", "created_at")])
    conn = _FakeConnWrapper(raw)
    monkeypatch.setattr(storage_module, "epoch_widen_max_table_bytes", lambda: 0)

    widened = widen_epoch_columns_on(conn)

    assert widened == ["turn_captures.created_at"]
    _assert_widens_via_real_transactions(raw)


def test_size_guard_override_env_is_parsed(monkeypatch):
    monkeypatch.setenv("TUSKER_EPOCH_WIDEN_MAX_TABLE_BYTES", "52428800")
    assert epoch_widen_max_table_bytes() == 52428800

    monkeypatch.setenv("TUSKER_EPOCH_WIDEN_MAX_TABLE_BYTES", "not-a-number")
    assert epoch_widen_max_table_bytes() == _DEFAULT_EPOCH_WIDEN_MAX_TABLE_BYTES


def test_state_pool_disables_server_side_prepared_statements():
    """Pooled state connections must not reuse PostgreSQL cached plans.

    2026-12-14: psycopg prepared the breaker ``SELECT`` on live connections
    after five executions; a column-type migration on another connection
    invalidated those plans and the next execution failed with SQLSTATE 0A000
    ``cached plan must not change result type``, breaking client requests
    (req_b940c9e02c7a52cd). Disabling auto-prepare removes the whole class:
    without server-side plans there is nothing for a migration to invalidate.
    """
    dsn = "postgresql://tusker@127.0.0.1:1/tusker_prepare_threshold_test"
    pool = storage_module._pool_for(dsn)
    try:
        assert pool.kwargs.get("prepare_threshold", "absent") is None
        assert pool.kwargs.get("application_name") == "tusker-gateway"
    finally:
        pool.close()
        storage_module._POOLS.pop(dsn, None)
