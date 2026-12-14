"""Small storage abstraction for gateway state.

The gateway supports two explicit storage modes:

* ``postgres`` (default): PostgreSQL is the only backend used for state.
  SQLite files are never opened in this mode.
* ``sqlite``: SQLite is the only backend used for state. PostgreSQL is never
  contacted in this mode.

Mode selection is controlled by ``TUSKER_STORAGE_MODE``.  Production defaults
to PostgreSQL; local development and tests can opt into SQLite with
``TUSKER_STORAGE_MODE=sqlite``.
"""
from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
import logging
import os
from pathlib import Path
import sqlite3
import threading
import time
from typing import Any, Iterator


_POSTGRES_PREFIXES = ("postgres://", "postgresql://")
_POOL_LOCK = threading.Lock()
_POOLS: dict[str, Any] = {}
_STATUS_LOCK = threading.Lock()
_STORAGE_STATUS: dict[str, Any] = {
    "configured": False,
    "backend": "sqlite",
    "mode": "postgres",
    "degraded": False,
    "last_error": None,
    "last_error_at": None,
    "recovery_count": 0,
}
_REVISION_LOCK = threading.Lock()
_REVISIONS: dict[tuple[str, str], int] = {}
_KEY_REVISIONS: dict[tuple[str, str, Any], int] = {}
_LOGGER = logging.getLogger(__name__)


class StorageUnavailableError(RuntimeError):
    """Raised when the authoritative state store is unavailable."""

    def __init__(self, message: str, *, target: str | None = None):
        super().__init__(message)
        self.target = target


class StorageModeError(RuntimeError):
    """Raised when a storage operation is incompatible with the active mode."""


def storage_mode(env: dict[str, str] | None = None) -> str:
    """Return the active storage mode: ``postgres`` (default) or ``sqlite``."""
    values = os.environ if env is None else env
    mode = str(values.get("TUSKER_STORAGE_MODE", "postgres") or "postgres").strip().lower()
    return mode if mode in {"postgres", "sqlite"} else "postgres"


def postgres_storage_enabled(env: dict[str, str] | None = None) -> bool:
    return storage_mode(env) == "postgres"


def sqlite_storage_enabled(env: dict[str, str] | None = None) -> bool:
    return storage_mode(env) == "sqlite"


def _database_connect_timeout() -> float:
    try:
        return max(
            0.1,
            float(os.environ.get("TUSKER_STATE_DATABASE_CONNECT_TIMEOUT", "2")),
        )
    except (TypeError, ValueError):
        return 2.0


def state_degraded_mode(env: dict[str, str] | None = None) -> str:
    """Return the configured unavailable-state policy."""
    values = os.environ if env is None else env
    mode = values.get("TUSKER_STATE_DEGRADED_MODE", "advisory").strip().lower()
    return mode if mode in {"advisory", "critical"} else "advisory"


def _postgres_failure_types() -> tuple[type[BaseException], ...]:
    """Return connection/pool failures that should enter degraded mode."""
    failures: list[type[BaseException]] = [OSError, TimeoutError]
    try:
        import psycopg

        failures.extend((psycopg.OperationalError, psycopg.InterfaceError))
    except ImportError:
        pass
    try:
        from psycopg_pool import PoolTimeout

        failures.append(PoolTimeout)
    except ImportError:
        pass
    return tuple(dict.fromkeys(failures))


def _mark_storage_degraded(exc: BaseException) -> None:
    now = time.time()
    with _STATUS_LOCK:
        was_degraded = bool(_STORAGE_STATUS["degraded"])
        _STORAGE_STATUS.update(
            {
                "configured": True,
                "backend": "degraded",
                "degraded": True,
                "last_error": type(exc).__name__,
                "last_error_at": datetime.fromtimestamp(
                    now, tz=timezone.utc
                ).isoformat(),
            }
        )
    if not was_degraded:
        _LOGGER.warning(
            "PostgreSQL state store unavailable; entering in-memory degraded mode: %s",
            exc,
        )


def _mark_storage_recovered() -> None:
    with _STATUS_LOCK:
        was_degraded = bool(_STORAGE_STATUS["degraded"])
        _STORAGE_STATUS.update(
            {
                "configured": True,
                "backend": "postgres",
                "degraded": False,
                "last_error": None,
                "last_error_at": None,
            }
        )
        if was_degraded:
            _STORAGE_STATUS["recovery_count"] = int(
                _STORAGE_STATUS["recovery_count"]
            ) + 1
    if was_degraded:
        _LOGGER.info("PostgreSQL state store recovered")


def storage_status() -> dict[str, Any]:
    """Return safe, non-secret health information about gateway state storage."""
    with _STATUS_LOCK:
        return dict(_STORAGE_STATUS)


def state_database_url(env: dict[str, str] | None = None) -> str:
    """Return the configured shared state DSN, if any.

    In SQLite mode this always returns an empty string so PostgreSQL is never
    contacted.
    """
    values = os.environ if env is None else env
    if storage_mode(values) == "sqlite":
        return ""
    return (
        values.get("TUSKER_STATE_DATABASE_URL", "").strip()
        or values.get("TUSKER_DATABASE_URL", "").strip()
    )


def is_postgres_target(target: object) -> bool:
    """Return whether a storage target is a PostgreSQL URL."""
    return isinstance(target, str) and target.lower().startswith(_POSTGRES_PREFIXES)


def storage_error_types() -> tuple[type[BaseException], ...]:
    """Return database exception classes appropriate for the active mode."""
    errors: list[type[BaseException]] = [
        StorageUnavailableError,
        StorageModeError,
        OSError,
        TimeoutError,
    ]
    if sqlite_storage_enabled():
        errors.insert(0, sqlite3.Error)
        return tuple(errors)
    # Postgres mode: psycopg errors are authoritative; sqlite3.Error is kept
    # for compatibility with mixed call sites but should not be produced.
    errors.insert(0, sqlite3.Error)
    try:
        import psycopg
    except ImportError:
        return tuple(errors)
    errors.append(psycopg.Error)
    try:
        from psycopg_pool import PoolTimeout

        errors.append(PoolTimeout)
    except ImportError:
        pass
    return tuple(errors)


def shared_state_target(path: str | os.PathLike[str]) -> str:
    """Resolve a store path to the active backend target.

    PostgreSQL mode: returns the configured DSN for persistent stores.
    SQLite mode: returns the local path (or ``:memory:``).
    """
    raw_path = os.fspath(path)
    mode = storage_mode()
    if mode == "sqlite":
        return raw_path
    # Ephemeral in-memory stores are allowed for tests/tooling even in
    # PostgreSQL mode; persistent state must use PostgreSQL.
    if raw_path == ":memory:":
        return raw_path
    dsn = state_database_url()
    if not dsn:
        raise StorageModeError(
            "PostgreSQL mode requires TUSKER_STATE_DATABASE_URL "
            "(or TUSKER_DATABASE_URL)"
        )
    return dsn

def state_revision(target: str | os.PathLike[str], namespace: str = "") -> int:
    """Return the current write revision for a state target.

    Several store objects may address the same target in one process (the
    pool manager, the qualification runner and the catalog refresh each
    open their own handle). A revision shared per target lets a write from
    any of them invalidate a cache held by another. The namespace keeps
    unrelated tables that share one database from invalidating each other.
    """
    key = (os.fspath(target), namespace)
    with _REVISION_LOCK:
        return _REVISIONS.get(key, 0)


def bump_state_revision(target: str | os.PathLike[str], namespace: str = "") -> int:
    """Record a write against a state target and return the new revision."""
    key = (os.fspath(target), namespace)
    with _REVISION_LOCK:
        revision = _REVISIONS.get(key, 0) + 1
        _REVISIONS[key] = revision
        return revision


def state_key_revision(
    target: str | os.PathLike[str], namespace: str, key: Any
) -> int:
    """Return the write revision for one row key of a state table."""
    lookup = (os.fspath(target), namespace, key)
    with _REVISION_LOCK:
        return _KEY_REVISIONS.get(lookup, 0)


def bump_state_key_revision(
    target: str | os.PathLike[str], namespace: str, key: Any
) -> int:
    """Record a write to one row key of a state table."""
    lookup = (os.fspath(target), namespace, key)
    with _REVISION_LOCK:
        revision = _KEY_REVISIONS.get(lookup, 0) + 1
        _KEY_REVISIONS[lookup] = revision
        return revision



# Bound the number of bound parameters in one statement. A candidate pair
# binds two parameters, so a chunk of pairs must stay well under the
# lowest backend limit: SQLite builds before 3.32 allow 999 parameters
# per statement and PostgreSQL allows 65535.
MAX_PAIR_CHUNK = 400


def chunked_pairs(
    pairs: list[tuple[str, str]], size: int = MAX_PAIR_CHUNK
) -> Iterator[list[tuple[str, str]]]:
    """Yield the given pairs in chunks of at most ``size`` entries."""
    for start in range(0, len(pairs), size):
        yield pairs[start : start + size]



def _pool_for(dsn: str) -> Any:
    """Return the process-wide PostgreSQL pool for ``dsn``."""
    with _POOL_LOCK:
        pool = _POOLS.get(dsn)
        if pool is not None:
            return pool
        try:
            from psycopg_pool import ConnectionPool
        except ImportError as exc:  # pragma: no cover - exercised in deployment
            raise RuntimeError(
                "PostgreSQL state is configured but psycopg_pool is not installed"
            ) from exc

        try:
            max_size = max(
                2,
                int(os.environ.get("TUSKER_STATE_DATABASE_POOL_MAX", "12")),
            )
        except (TypeError, ValueError):
            max_size = 12
        pool = ConnectionPool(
            conninfo=dsn,
            # Do not synchronously open a connection here.  App construction
            # must remain possible during a PostgreSQL restart or outage.
            min_size=0,
            max_size=max_size,
            timeout=_database_connect_timeout(),
            kwargs={
                "application_name": "tusker-gateway",
                # Never let psycopg prepare statements server-side on the
                # shared state database. After ``prepare_threshold`` executions
                # on one connection psycopg creates a PostgreSQL prepared
                # statement and reuses its cached plan; any migration that
                # changes a *result type* invalidates those plans and the next
                # execution fails with SQLSTATE 0A000 ``cached plan must not
                # change result type``. That failure arrives after the request
                # was already committed to a streaming 200, psycopg does not
                # retry it, and it breaks *other* replicas' connections, not
                # the one that ran the DDL — on 2026-12-14 an in-place
                # ``ALTER TABLE breakers ALTER COLUMN cooldown_secs TYPE double
                # precision`` failed live requests across replicas until every
                # workload sharing the pool was restarted
                # (req_b940c9e02c7a52cd). State-DB statements are tiny and rare
                # next to upstream LLM latency, so paying a server-side parse
                # per execution costs nothing measurable, while cached plans
                # make every future column-type migration a request-path
                # hazard. See docs/incidents/2026-12-14-cached-plan-invalidation.md.
                "prepare_threshold": None,
            },
            open=True,
        )
        _POOLS[dsn] = pool
        return pool


class _NoopCursor:
    """Cursor-shaped result for SQLite-only PRAGMAs on PostgreSQL."""

    rowcount = 0

    def fetchone(self) -> None:
        return None

    def fetchall(self) -> list[Any]:
        return []

    def __iter__(self):
        return iter(())


class _DegradedConnection:
    """A process-local, read-empty/write-no-op advisory connection.

    This is intentionally not a SQLite fallback.  It prevents an outage from
    reintroducing the old shared RWX SQLite writer while advisory stores use
    safe defaults until PostgreSQL recovers.
    """

    is_postgres = False
    degraded = True

    def execute(self, _sql: str, _parameters: Any = ()) -> _NoopCursor:
        return _NoopCursor()

    def executemany(self, _sql: str, _parameters: Any) -> _NoopCursor:
        return _NoopCursor()

    def commit(self) -> None:
        return None

    def rollback(self) -> None:
        return None

    def close(self) -> None:
        return None


def _replace_qmark_placeholders(sql: str) -> str:
    """Translate SQLite qmark parameters to psycopg's ``%s`` parameters."""
    output: list[str] = []
    in_single = False
    in_double = False
    index = 0
    while index < len(sql):
        char = sql[index]
        if char == "'" and not in_double:
            # SQL escapes a quote inside a string by doubling it.
            if in_single and index + 1 < len(sql) and sql[index + 1] == "'":
                output.extend((char, char))
                index += 2
                continue
            in_single = not in_single
        elif char == '"' and not in_single:
            in_double = not in_double
        if char == "?" and not in_single and not in_double:
            output.append("%s")
        else:
            output.append(char)
        index += 1
    return "".join(output)


class DatabaseConnection:
    """Minimal connection adapter shared by the existing store classes."""

    def __init__(
        self,
        raw: Any,
        *,
        postgres: bool,
        fallback_policy: str = "advisory",
    ):
        self._raw = raw
        self.is_postgres = postgres
        self._fallback_policy = fallback_policy
        self.degraded = False

    def execute(self, sql: str, parameters: Any = ()) -> Any:
        try:
            if self.is_postgres:
                stripped = sql.lstrip().upper()
                if stripped.startswith("PRAGMA"):
                    return _NoopCursor()
                if stripped.startswith("BEGIN IMMEDIATE"):
                    sql = "BEGIN" + sql.lstrip()[len("BEGIN IMMEDIATE"):]
                sql = _replace_qmark_placeholders(sql)
                return self._raw.execute(sql, parameters)
            return self._raw.execute(sql, parameters)
        except _postgres_failure_types() as exc:
            if self._fallback_policy == "advisory":
                _mark_storage_degraded(exc)
                self.degraded = True
                return _NoopCursor()
            raise StorageUnavailableError(
                "PostgreSQL state connection failed during query",
            ) from exc

    def executemany(self, sql: str, parameters: Any) -> Any:
        try:
            if self.is_postgres:
                sql = _replace_qmark_placeholders(sql)
                with self._raw.cursor() as cursor:
                    cursor.executemany(sql, parameters)
                    return cursor
            return self._raw.executemany(sql, parameters)
        except _postgres_failure_types() as exc:
            if self._fallback_policy == "advisory":
                _mark_storage_degraded(exc)
                self.degraded = True
                return _NoopCursor()
            raise StorageUnavailableError(
                "PostgreSQL state connection failed during batch query",
            ) from exc

    def commit(self) -> None:
        try:
            self._raw.commit()
        except _postgres_failure_types() as exc:
            if self._fallback_policy == "advisory":
                _mark_storage_degraded(exc)
                self.degraded = True
                return None
            raise StorageUnavailableError(
                "PostgreSQL state connection failed while committing",
            ) from exc

    def rollback(self) -> None:
        try:
            self._raw.rollback()
        except _postgres_failure_types() as exc:
            if self._fallback_policy == "advisory":
                _mark_storage_degraded(exc)
                self.degraded = True
                return None
            raise StorageUnavailableError(
                "PostgreSQL state connection failed while rolling back",
            ) from exc

    def close(self) -> None:
        # PostgreSQL connections are owned by the pool context.  Closing the
        # raw connection here would remove it from the pool permanently.
        if not self.is_postgres:
            self._raw.close()

    def __getattr__(self, name: str) -> Any:
        return getattr(self._raw, name)


class Database:
    """A SQLite or PostgreSQL database with a uniform context-manager API."""

    def __init__(self, target: str | os.PathLike[str], *, timeout: float = 30.0):
        self.target = os.fspath(target)
        self.timeout = timeout
        self.is_postgres = is_postgres_target(self.target)
        self.fallback_policy = state_degraded_mode()
        self._pool = None
        if self.is_postgres:
            with _STATUS_LOCK:
                _STORAGE_STATUS["configured"] = True
                _STORAGE_STATUS["backend"] = "postgres"
            try:
                self._pool = _pool_for(self.target)
            except _postgres_failure_types() as exc:
                _mark_storage_degraded(exc)
            except Exception as exc:
                # Missing psycopg_pool and malformed pool configuration are
                # also an unavailable authoritative backend, but should not
                # prevent advisory-only app construction.
                _mark_storage_degraded(exc)
        self._memory_connection: sqlite3.Connection | None = None
        if self.target == ":memory:":
            self._memory_connection = sqlite3.connect(self.target)
            self._memory_connection.execute(
                f"PRAGMA busy_timeout={max(1, int(timeout * 1000))}"
            )

    @contextmanager
    def connection(self) -> Iterator[DatabaseConnection]:
        """Yield a connection and commit or roll back the short transaction."""
        if self.is_postgres:
            yielded = False
            try:
                if self._pool is None:
                    self._pool = _pool_for(self.target)
                with self._pool.connection(
                    timeout=_database_connect_timeout()
                ) as raw:
                    connection = DatabaseConnection(
                        raw,
                        postgres=True,
                        fallback_policy=self.fallback_policy,
                    )
                    try:
                        yielded = True
                        yield connection
                    except BaseException:
                        raw.rollback()
                        raise
                    else:
                        raw.commit()
                if not connection.degraded:
                    _mark_storage_recovered()
            except StorageUnavailableError as exc:
                if yielded:
                    raise
                if self.fallback_policy == "advisory":
                    _mark_storage_degraded(exc)
                    yield _DegradedConnection()
                    return
                raise
            except _postgres_failure_types() as exc:
                _mark_storage_degraded(exc)
                if yielded and self.fallback_policy != "advisory":
                    raise StorageUnavailableError(
                        "PostgreSQL state store is unavailable",
                        target=self.target,
                    ) from exc
                if yielded:
                    return
                if self.fallback_policy == "advisory":
                    yield _DegradedConnection()
                    return
                raise StorageUnavailableError(
                    "PostgreSQL state store is unavailable",
                    target=self.target,
                ) from exc
            except Exception as exc:
                if yielded:
                    raise
                # Pool creation can fail before psycopg has a chance to expose
                # an OperationalError (for example, a missing driver). Treat
                # it the same way for graceful degraded-mode operation.
                _mark_storage_degraded(exc)
                if self.fallback_policy == "advisory":
                    yield _DegradedConnection()
                    return
                raise StorageUnavailableError(
                    "PostgreSQL state store could not provide a connection",
                    target=self.target,
                ) from exc
            return

        if self._memory_connection is not None:
            yield DatabaseConnection(
                self._memory_connection,
                postgres=False,
                fallback_policy=self.fallback_policy,
            )
            return

        raw = sqlite3.connect(self.target, timeout=self.timeout)
        raw.execute(f"PRAGMA busy_timeout={max(1, int(self.timeout * 1000))}")
        connection = DatabaseConnection(
            raw,
            postgres=False,
            fallback_policy=self.fallback_policy,
        )
        try:
            yield connection
        except BaseException:
            raw.rollback()
            raise
        else:
            raw.commit()
        finally:
            raw.close()


def shared_database(
    path: str | os.PathLike[str],
    *,
    timeout: float = 30.0,
    fallback_policy: str | None = None,
) -> Database:
    """Build a database for shared gateway state."""
    database = Database(shared_state_target(path), timeout=timeout)
    if fallback_policy is not None:
        database.fallback_policy = fallback_policy
    return database


# Columns that hold absolute epoch seconds rather than a score, a duration or
# a token count. ``REAL`` is float4 on PostgreSQL: at ~1.7e9 epoch seconds one
# ulp is 128 s, so every such value was stored up to ±64 s away from the
# number the gateway passed in (cooldown expiry, rate-limit refill, TTLs,
# audit ``created_at``). SQLite's ``REAL`` is float64 and needs no change.
_EPOCH_COLUMN_SUFFIXES = ("_at", "_epoch", "_until")
_EPOCH_COLUMN_NAMES = frozenset({"period_start"})

# The sweep runs *while the gateway serves*, so it is bounded on three
# sides: one transaction per rewritten table (an AccessExclusiveLock dies
# with its own commit), a lock/statement timeout (a busy or slow rewrite
# fails fast instead of parking the request path behind it), and a table
# size guard (a multi-gigabyte rewrite is skipped with an actionable
# warning rather than attempted).  See
# docs/incidents/2026-12-13-epoch-sweep-startup-wedge.md.
_DEFAULT_EPOCH_WIDEN_MAX_TABLE_BYTES = 100 * 1024 * 1024
# Milliseconds: ``SET lock_timeout`` accepts bare integers unambiguously,
# while unit-suffixed strings are only valid quoted.
_EPOCH_WIDEN_LOCK_TIMEOUT_MS = 15_000
_EPOCH_WIDEN_STATEMENT_TIMEOUT_MS = 60_000


def epoch_widen_max_table_bytes() -> int:
    """Size guard for the sweep, in bytes (``<= 0`` disables it).

    ``TUSKER_EPOCH_WIDEN_MAX_TABLE_BYTES`` overrides the default so an
    operator can widen the guard — or switch it off to keep retrying a large
    table under the statement timeout — without a rebuild.
    """
    raw = os.environ.get("TUSKER_EPOCH_WIDEN_MAX_TABLE_BYTES", "").strip()
    if not raw:
        return _DEFAULT_EPOCH_WIDEN_MAX_TABLE_BYTES
    try:
        return int(raw)
    except ValueError:
        _LOGGER.warning(
            "invalid TUSKER_EPOCH_WIDEN_MAX_TABLE_BYTES=%r; using %d",
            raw,
            _DEFAULT_EPOCH_WIDEN_MAX_TABLE_BYTES,
        )
        return _DEFAULT_EPOCH_WIDEN_MAX_TABLE_BYTES


def _epoch_alter_sql(table: str, column: str) -> str:
    """The exact rewrite for one epoch column (exact cast, no value moves)."""
    return (
        f"ALTER TABLE {table} ALTER COLUMN {column} "
        f"TYPE double precision USING {column}::double precision"
    )


def _is_epoch_column(name: str) -> bool:
    return name.endswith(_EPOCH_COLUMN_SUFFIXES) or name in _EPOCH_COLUMN_NAMES


def widen_epoch_columns_on(conn: Any, *, table: str | None = None) -> list[str]:
    """Widen single-precision epoch columns on an open connection, one table at a time.

    Each table gets its own short transaction with a ``lock_timeout`` and
    ``statement_timeout`` so that a slow or blocked ALTER does not hold
    AccessExclusiveLocks on every already-altered table — which was the root
    cause of the 13-h intermittent 503 window (2026-12-12).

    A size guard (``TUSKER_EPOCH_WIDEN_MAX_TABLE_BYTES``) skips tables whose
    total on-disk size exceeds the configured limit.  See
    docs/incidents/2026-12-13-epoch-sweep-startup-wedge.md for the postmortem.

    Idempotent: PostgreSQL reports ``data_type`` per column, so only columns
    still declared ``real`` are touched, and each rewrite is an exact
    ``USING`` cast — no stored value moves, only future writes gain precision.
    Returns the widened ``table.column`` names. A failed ALTER for one table
    is logged and skipped — it must not stop the sweep, reach the startup
    caller, or flip the whole gateway into degraded mode.
    """
    widened: list[str] = []
    if conn.degraded:
        return widened

    sql = (
        "SELECT table_name, column_name FROM information_schema.columns "
        "WHERE table_schema = current_schema() AND data_type = 'real'"
    )
    parameters: tuple[Any, ...] = ()
    if table is not None:
        sql += " AND table_name = ?"
        parameters = (table,)

    rows = conn.execute(sql, parameters).fetchall()
    # The catalog query opens an implicit transaction on psycopg; commit it
    # so each per-table block below starts from IDLE and its ``transaction()``
    # issues a real BEGIN instead of a SAVEPOINT nested inside this sweep's
    # own transaction — a savepoint's RELEASE never drops the ALTER's
    # AccessExclusiveLock, which is exactly the lock accumulation that wedged
    # the gateway on 2026-12-12.
    if getattr(conn, "is_postgres", False):
        conn.commit()

    for row in rows:
        row_table, column = str(row[0]), str(row[1])
        if not _is_epoch_column(column):
            continue

        try:
            # Size guard and ALTER must share one transaction per table: a
            # read between transactions would re-open an implicit transaction
            # and demote the helper's BEGIN back to a savepoint. The lock the
            # ALTER takes is therefore released at this block's own commit,
            # before the next table is even looked at.
            if _widen_one_column(conn, row_table, column):
                widened.append(f"{row_table}.{column}")
        except Exception as exc:  # pragma: no cover - PostgreSQL-only guardrail
            conn.rollback()
            _LOGGER.warning(
                "epoch column widening failed for %s.%s: %s",
                row_table,
                column,
                exc.__class__.__name__,
            )

    if widened:
        _LOGGER.info(
            "widened single-precision epoch columns: %s", ", ".join(widened)
        )
    return widened



def _widen_one_column(conn: Any, table: str, column: str) -> bool:
    """Widen one column, including its size check, in one real transaction.

    Returns ``True`` when the column was rewritten, ``False`` when the size
    guard skipped it.
    """
    size_sql = (
        "SELECT pg_total_relation_size(cls.oid) FROM pg_class cls "
        "JOIN pg_namespace ns ON ns.oid = cls.relnamespace "
        "WHERE cls.relname = ? AND ns.nspname = current_schema()"
    )
    raw = getattr(conn, "_raw", None)  # type: ignore[attr-defined]
    if raw is None or not hasattr(raw, "transaction"):
        size_row = conn.execute(size_sql, (table,)).fetchone()
        max_bytes = epoch_widen_max_table_bytes()
        if (
            size_row
            and size_row[0] is not None
            and max_bytes > 0
            and int(size_row[0]) > max_bytes
        ):
            _LOGGER.warning(
                "epoch column %s.%s is %d bytes; skipping "
                "(TUSKER_EPOCH_WIDEN_MAX_TABLE_BYTES)",
                table,
                column,
                int(size_row[0]),
            )
            return False
        conn.execute(_epoch_alter_sql(table, column))
        return True

    # The caller has committed the catalog query. This context therefore emits
    # BEGIN, not SAVEPOINT; its commit releases this table's AccessExclusiveLock
    # before the next table is inspected.
    with raw.transaction():
        raw.execute(f"SET LOCAL lock_timeout = {_EPOCH_WIDEN_LOCK_TIMEOUT_MS}")
        raw.execute(
            f"SET LOCAL statement_timeout = {_EPOCH_WIDEN_STATEMENT_TIMEOUT_MS}"
        )
        size_row = raw.execute(
            _replace_qmark_placeholders(size_sql),
            (table,),
        ).fetchone()
        max_bytes = epoch_widen_max_table_bytes()
        if (
            size_row
            and size_row[0] is not None
            and max_bytes > 0
            and int(size_row[0]) > max_bytes
        ):
            _LOGGER.warning(
                "epoch column %s.%s is %d bytes; skipping "
                "(TUSKER_EPOCH_WIDEN_MAX_TABLE_BYTES)",
                table,
                column,
                int(size_row[0]),
            )
            return False
        raw.execute(_epoch_alter_sql(table, column))
        return True


def widen_epoch_columns(db: Database, *, table: str | None = None) -> list[str]:
    """Widen every single-precision epoch column, one table per transaction."""
    if not getattr(db, "is_postgres", False):
        return []
    try:
        with db.connection() as conn:
            return widen_epoch_columns_on(conn, table=table)
    except Exception as exc:  # pragma: no cover - startup resilience
        _LOGGER.warning(
            "epoch column widening skipped: %s", exc.__class__.__name__
        )
        return []


def purge_sqlite_state_files(
    source_dir: str | os.PathLike[str],
    *,
    filenames: list[str] | tuple[str, ...] | None = None,
) -> list[str]:
    """Delete SQLite state files in ``source_dir`` and return removed paths.

    This is used after a verified migration to PostgreSQL to avoid operator
    confusion. Callers must perform the destructive confirmation.
    """
    base = Path(source_dir)
    removed: list[str] = []
    if filenames is None:
        candidates = sorted(base.glob("*.db"))
    else:
        candidates = [base / name for name in filenames]
    for db_path in candidates:
        for candidate in (
            db_path,
            Path(str(db_path) + "-wal"),
            Path(str(db_path) + "-shm"),
            Path(str(db_path) + "-journal"),
        ):
            if candidate.exists():
                candidate.unlink()
                removed.append(str(candidate))
    return removed


def close_shared_pools() -> None:
    """Close process-wide PostgreSQL pools, primarily for controlled shutdowns."""
    with _POOL_LOCK:
        pools = list(_POOLS.values())
        _POOLS.clear()
    for pool in pools:
        pool.close()


__all__ = [
    "Database",
    "DatabaseConnection",
    "MAX_PAIR_CHUNK",
    "StorageModeError",
    "bump_state_key_revision",
    "bump_state_revision",
    "chunked_pairs",
    "close_shared_pools",
    "is_postgres_target",
    "postgres_storage_enabled",
    "purge_sqlite_state_files",
    "shared_database",
    "shared_state_target",
    "sqlite_storage_enabled",
    "state_database_url",
    "state_degraded_mode",
    "state_key_revision",
    "state_revision",
    "storage_mode",
    "storage_status",
    "storage_error_types",
    "StorageUnavailableError",
]
