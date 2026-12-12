"""Tests for the SQLite/PostgreSQL state target selection."""
from __future__ import annotations

from tusker_gateway.storage import (
    StorageUnavailableError,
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
