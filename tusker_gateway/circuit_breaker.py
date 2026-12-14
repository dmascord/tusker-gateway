"""Per-provider circuit breaker.

Complements `cooldown.py`: cooldowns track explicit rate-limit responses
(429 + Retry-After). Circuit breakers track everything else that signals
"this provider is sick right now" — 5xx errors, transport failures, auth
failures. We don't know how long these take to heal, so we use a
fixed-duration open period followed by a half-open probe.

State machine:
    CLOSED ──[failures >= threshold]──> OPEN
    OPEN   ──[cooldown elapsed]────────> HALF_OPEN
    HALF_OPEN ──[probe success]────────> CLOSED
    HALF_OPEN ──[probe failure]────────> OPEN  (cooldown restarts)

Trigger policy (configurable per provider):
    - consecutive_failures: trip after N consecutive failures (default 5)
    - failure_ratio: trip when failures / total >= ratio over the rolling
      window (default 0.5 over last 20 calls)

Half-open semantics:
    A configurable number of probes (default 1) may be in flight while
    half-open. The probe gate is atomic: concurrent check() calls increment a
    per-route counter; when the counter reaches the limit, subsequent requests
    are short-circuited. The breaker closes only after EVERY admitted probe
    succeeds — recorded atomically on the row — and reopens for another
    cooldown on the first failure.

Storage:
    SQLite at the configured path. State per (provider, model) is small:
    `state`, `consecutive_failures`, `window_failures`, `window_total`,
    `window_started_at`, `opened_at`, `half_open_probe_inflight` (the count
    of currently leased half-open probes), `half_open_probes`.
    Failure events are NOT persisted (we only keep the rolling counter)
    because the breaker is a coarse-grained mechanism; precise per-call
    failure history belongs in `quality.py`.
"""
from __future__ import annotations

import functools
import os
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Iterator, TypeVar

import logging

from tusker_gateway.storage import shared_database

logger = logging.getLogger(__name__)

_F = TypeVar("_F", bound=Callable[..., Any])

# How long a repeated breaker-store fault stays silent. A schema change or a
# database restart produces one fault per request on every replica; logging
# each one buries the operator signal it is trying to send.
_STORE_FAULT_REPORT_INTERVAL_SECS = 60.0


def _advisory_on_store_fault(fallback: Any = None) -> Callable[[_F], _F]:
    """Make a breaker operation advisory: a state-store fault must not fail a request.

    Breakers are an additional control on top of the pool's cooldown and
    capability filters, so "the breaker table cannot be read/written right
    now" must degrade to "no breaker opinion", never to a failed client
    request. On 2026-12-14 a column-type migration invalidated the cached
    plan of the breaker ``SELECT`` on live pooled connections; the resulting
    ``cached plan must not change result type`` propagated out of ``check()``
    and two OMP turns were terminated with a 502
    (req_b940c9e02c7a52cd, req_326569796a16f847). The same fault inside
    ``record_failure`` also masked the real upstream error it was called to
    account for.
    """

    def decorate(method: _F) -> _F:
        @functools.wraps(method)
        def wrapper(self: "CircuitBreaker", *args: Any, **kwargs: Any) -> Any:
            try:
                return method(self, *args, **kwargs)
            except Exception as exc:  # noqa: BLE001 - breaker state is advisory
                self._note_store_fault(method.__name__, exc)
                return fallback

        return wrapper  # type: ignore[return-value]

    return decorate


def _default_path() -> str:
    home = os.environ.get("HOME", "")
    if home:
        return os.path.join(home, ".hermes", "circuit.db")
    return "cache/circuit.db"


class BreakerState(str, Enum):
    CLOSED = "closed"
    OPEN = "open"
    HALF_OPEN = "half_open"


@dataclass
class BreakerPolicy:
    """Per-provider breaker policy. Use the same policy for all providers by default."""
    consecutive_failures: int = 5
    window_size: int = 20
    failure_ratio: float = 0.5
    cooldown_secs: float = 60.0
    half_open_max_probes: int = 1
    # How long an admitted half-open probe may hold its lease before the
    # breaker reclaims it as abandoned. A probe that never completes
    # (cancelled dispatch, stranded upstream, killed worker) otherwise
    # blocks the route until a process restart runs startup recovery.
    # The value must exceed the longest possible in-flight attempt, so a
    # live probe is never stolen from under a running request.
    probe_lease_secs: float = 900.0


@dataclass
class BreakerConfig:
    enabled: bool = False
    path: str = field(default_factory=_default_path)
    policy: BreakerPolicy = field(default_factory=BreakerPolicy)
    # Per-provider overrides keyed by provider name; falls back to `policy`.
    overrides: dict[str, BreakerPolicy] = field(default_factory=dict)


# Margin below a rejected size for the ceiling we record. The real cap is
# somewhere between ``size - margin`` and ``size`` (e.g. an ingress proxy
# in front of the provider may have rounded its cap), so we conservatively
# pick the lower bound.
PAYLOAD_CEILING_MARGIN_BYTES = 1024
# A 413 on a tiny body must not be able to lower the ceiling to zero and
# filter every request. Pick a value that comfortably covers a normal
# OpenAI-shaped chat payload (~10 KiB) so the filter never trips on
# ordinary traffic.
MIN_PAYLOAD_CEILING_BYTES = 32 * 1024


@dataclass
class BreakerStats:
    trips: int = 0
    short_circuits: int = 0
    half_open_probes: int = 0
    half_open_successes: int = 0
    half_open_failures: int = 0

    def snapshot(self) -> dict[str, int]:
        return {
            "trips": self.trips,
            "short_circuits": self.short_circuits,
            "half_open_probes": self.half_open_probes,
            "half_open_successes": self.half_open_successes,
            "half_open_failures": self.half_open_failures,
        }


@dataclass
class BreakerDecision:
    allowed: bool
    state: BreakerState
    reason: str | None = None
    # The half-open generation that admitted this request. It is set only
    # for an admitted probe, and must be passed back to record_success /
    # record_failure so a completion from a superseded generation cannot
    # close or reopen the breaker.
    half_open_epoch: int | None = None


class CircuitBreaker:
    """Per-(provider, model) circuit breaker with SQLite-backed state."""

    def __init__(self, config: BreakerConfig):
        self._config = config
        self.stats = BreakerStats()
        self._store_fault_count = 0
        self._store_fault_reported_at = 0.0
        self._db = shared_database(config.path) if config.enabled else None
        if not config.enabled:
            return
        try:
            assert self._db is not None
            if not self._db.is_postgres:
                Path(config.path).parent.mkdir(parents=True, exist_ok=True)
            self._ensure_db()
        except (PermissionError, OSError) as exc:
            logger.warning("circuit breaker disabled: cannot create %s: %s", config.path, exc)
            self._config.enabled = False

    def _ensure_db(self) -> None:
        assert self._db is not None
        with self._db.connection() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS breakers (
                    provider TEXT NOT NULL,
                    model TEXT NOT NULL,
                    state TEXT NOT NULL,
                    consecutive_failures INTEGER NOT NULL DEFAULT 0,
                    window_failures INTEGER NOT NULL DEFAULT 0,
                    window_total INTEGER NOT NULL DEFAULT 0,
                    window_started_at REAL NOT NULL DEFAULT 0,
                    opened_at REAL,
                    cooldown_secs DOUBLE PRECISION,
                    half_open_probe_inflight INTEGER NOT NULL DEFAULT 0,
                    half_open_probes INTEGER NOT NULL DEFAULT 0,
                    half_open_successes INTEGER NOT NULL DEFAULT 0,
                    half_open_failures INTEGER NOT NULL DEFAULT 0,
                    half_open_epoch INTEGER NOT NULL DEFAULT 0,
                    PRIMARY KEY (provider, model)
                )
                """
            )
            # Idempotent migration for pre-existing DBs created before the
            # per-row cooldown override column existed.
            if self._db.is_postgres:
                cur = conn.execute(
                    "SELECT column_name FROM information_schema.columns "
                    "WHERE table_schema = current_schema() AND table_name = ?",
                    ("breakers",),
                )
                cols = {str(r[0]) for r in cur.fetchall()}
            else:
                cur = conn.execute("PRAGMA table_info(breakers)")
                cols = {r[1] for r in cur.fetchall()}
            if "cooldown_secs" not in cols:
                conn.execute(
                    "ALTER TABLE breakers ADD COLUMN "
                    + ("IF NOT EXISTS " if self._db.is_postgres else "")
                    + "cooldown_secs DOUBLE PRECISION"
                )
            # Migration: add half_open_probes column for atomic per-row probe
            # reservation counting under concurrency.
            if "half_open_probes" not in cols:
                conn.execute(
                    "ALTER TABLE breakers ADD COLUMN "
                    + ("IF NOT EXISTS " if self._db.is_postgres else "")
                    + "half_open_probes INTEGER NOT NULL DEFAULT 0"
                )
            if "half_open_successes" not in cols:
                conn.execute(
                    "ALTER TABLE breakers ADD COLUMN "
                    + ("IF NOT EXISTS " if self._db.is_postgres else "")
                    + "half_open_successes INTEGER NOT NULL DEFAULT 0"
                )
            if "half_open_failures" not in cols:
                conn.execute(
                    "ALTER TABLE breakers ADD COLUMN "
                    + ("IF NOT EXISTS " if self._db.is_postgres else "")
                    + "half_open_failures INTEGER NOT NULL DEFAULT 0"
                )
            # Migration: half_open_epoch identifies the half-open generation
            # that admitted the in-flight probes. A probe completion carries
            # the epoch it was admitted under, so a late completion from a
            # superseded generation cannot close or reopen the breaker.
            if "half_open_epoch" not in cols:
                conn.execute(
                    "ALTER TABLE breakers ADD COLUMN "
                    + ("IF NOT EXISTS " if self._db.is_postgres else "")
                    + "half_open_epoch INTEGER NOT NULL DEFAULT 0"
                )
            # Migration: cooldown_secs was REAL (float4 on PostgreSQL). An
            # upstream-stated monthly-reset window is ~2.6e6 seconds; while
            # that stays below float4's exact-integer boundary (2**24) the
            # values round-trip exactly, so the observable damage today is
            # sub-second drift. Widening to DOUBLE PRECISION eliminates the
            # whole float4 class for this duration column and matches the
            # epoch sweep's treatment of the absolute timestamp columns.
            if self._db.is_postgres:
                cur = conn.execute(
                    "SELECT data_type FROM information_schema.columns "
                    "WHERE table_schema = current_schema() "
                    "AND table_name = 'breakers' "
                    "AND column_name = 'cooldown_secs'"
                )
                dtype_row = cur.fetchone()
                if dtype_row and str(dtype_row[0]) == "real":
                    conn.execute(
                        "ALTER TABLE breakers ALTER COLUMN cooldown_secs "
                        "TYPE double precision USING cooldown_secs::double precision"
                    )
            # Migration: add payload_ceiling_bytes for learned per-route
            # request-body limits. A successful dispatch of N bytes raises
            # the ceiling to N; an upstream 413 at N lowers it below N.
            # NULL means "no evidence yet" (never filtered).
            if "payload_ceiling_bytes" not in cols:
                conn.execute(
                    "ALTER TABLE breakers ADD COLUMN "
                    + ("IF NOT EXISTS " if self._db.is_postgres else "")
                    + "payload_ceiling_bytes INTEGER"
                )
            # Migration: add lease_expires_at for half-open probe leases. A
            # probe that never completes (cancelled dispatch, stranded
            # upstream, worker killed mid-request) leaves inflight=1 and
            # blocks the route until a restart runs startup recovery.
            # Stale leases self-heal once the TTL elapses instead.
            if "lease_expires_at" not in cols:
                conn.execute(
                    "ALTER TABLE breakers ADD COLUMN "
                    + ("IF NOT EXISTS " if self._db.is_postgres else "")
                    + "lease_expires_at REAL"
                )
            # A half-open reservation belongs to the process that made the
            # probe. If that process was restarted or killed while the
            # request was in flight, the persisted reservation would
            # otherwise block this route forever. Re-open abandoned probes
            # and restart their normal cooldown.
            conn.execute(
                "UPDATE breakers SET state = ?, half_open_probe_inflight = 0, "
                "half_open_probes = 0, half_open_successes = 0, "
                "half_open_failures = 0, opened_at = ?, lease_expires_at = NULL "
                "WHERE state = ? AND half_open_probe_inflight > 0",
                (BreakerState.OPEN.value, time.time(), BreakerState.HALF_OPEN.value),
            )
            conn.commit()

    def _note_store_fault(self, operation: str, exc: BaseException) -> None:
        """Report a breaker-store fault without flooding the log.

        Rate limited per process: one warning, then at most one per
        ``_STORE_FAULT_REPORT_INTERVAL_SECS`` carrying the number of faults
        suppressed in between. The breaker is advisory, so callers fail open
        or drop bookkeeping instead of surfacing the fault.
        """
        self._store_fault_count += 1
        now = time.monotonic()
        if (
            self._store_fault_reported_at
            and now - self._store_fault_reported_at < _STORE_FAULT_REPORT_INTERVAL_SECS
        ):
            return
        logger.warning(
            "breaker store %s failed (%s: %s); breaker state is advisory, "
            "failing open (%d fault(s) since last report)",
            operation,
            exc.__class__.__name__,
            exc,
            self._store_fault_count,
        )
        self._store_fault_count = 0
        self._store_fault_reported_at = now

    def _policy_for(self, provider: str) -> BreakerPolicy:
        return self._config.overrides.get(provider, self._config.policy)

    # -- public API ------------------------------------------------------

    def check(
        self,
        provider: str,
        model: str,
        *,
        allow_open_probe: bool = False,
    ) -> BreakerDecision:
        """Decide whether a request to (provider, model) should proceed.

        ``allow_open_probe`` is reserved for an explicit operator or
        maintenance qualification request. It admits one half-open probe
        before the normal cooldown expires, while retaining the same atomic
        lease and success/failure accounting as an ordinary recovery probe.
        Normal traffic leaves this disabled.
        """
        if not self._config.enabled:
            return BreakerDecision(allowed=True, state=BreakerState.CLOSED)
        try:
            return self._check(provider, model, allow_open_probe=allow_open_probe)
        except Exception as exc:  # noqa: BLE001 - fail open, breaker state is advisory
            self._note_store_fault("check", exc)
            return BreakerDecision(
                allowed=True,
                state=BreakerState.CLOSED,
                reason="breaker store unavailable",
            )

    def _check(
        self,
        provider: str,
        model: str,
        *,
        allow_open_probe: bool = False,
    ) -> BreakerDecision:
        now = time.time()
        row = self._read(provider, model)
        state = BreakerState(row["state"]) if row else BreakerState.CLOSED
        opened_at = row["opened_at"] if row else None

        if state == BreakerState.CLOSED:
            return BreakerDecision(allowed=True, state=BreakerState.CLOSED)

        policy = self._policy_for(provider)
        max_probes = policy.half_open_max_probes

        if state == BreakerState.OPEN:
            cooldown = (
                row.get("cooldown_secs")
                if row and row.get("cooldown_secs")
                else policy.cooldown_secs
            )
            cooldown_expired = opened_at is None or (now - opened_at) >= cooldown
            if allow_open_probe or cooldown_expired:
                # Transition to HALF_OPEN and atomically reserve a probe slot.
                probe_epoch = self._reserve_probe(
                    provider, model, max_probes, from_open=True
                )
                if probe_epoch is not None:
                    self.stats.half_open_probes += 1
                    reason = "forced_probe" if not cooldown_expired else "half_open_probe"
                    logger.info(
                        "breaker %s/%s -> HALF_OPEN (%s)",
                        provider,
                        model,
                        reason,
                    )
                    return BreakerDecision(
                        allowed=True,
                        state=BreakerState.HALF_OPEN,
                        reason=reason,
                        half_open_epoch=probe_epoch,
                    )
                self.stats.short_circuits += 1
                return BreakerDecision(
                    allowed=False,
                    state=BreakerState.HALF_OPEN,
                    reason="half-open probe limit",
                )
            self.stats.short_circuits += 1
            logger.debug("breaker %s/%s OPEN, short-circuiting", provider, model)
            remaining = max(0.0, cooldown - (now - (opened_at or now)))
            return BreakerDecision(
                allowed=False,
                state=BreakerState.OPEN,
                reason=f"circuit open ({remaining:.0f}s remaining)",
            )

        # HALF_OPEN: atomically reserve another slot when available.
        probe_epoch = self._reserve_probe(provider, model, max_probes)
        if probe_epoch is not None:
            self.stats.half_open_probes += 1
            return BreakerDecision(
                allowed=True,
                state=BreakerState.HALF_OPEN,
                reason="half_open_probe",
                half_open_epoch=probe_epoch,
            )
        self.stats.short_circuits += 1
        return BreakerDecision(
            allowed=False,
            state=BreakerState.HALF_OPEN,
            reason="half-open probe limit",
        )

    def _reserve_probe(
        self, provider: str, model: str, max_probes: int, *, from_open: bool = False
    ) -> int | None:
        """Atomically reserve a half-open probe slot; return its epoch.

        ``None`` means the route was not in a reservable state. The epoch
        identifies the half-open generation the probe belongs to, so a
        completion can be matched to the generation that admitted it.
        """
        assert self._db is not None
        if from_open:
            # Transition from OPEN to HALF_OPEN. Match rows already in either
            # OPEN (stale read) or HALF_OPEN (concurrent transition) state.
            # Reset probe count and reserve the first slot.
            where = (
                "provider = ? AND model = ? AND state IN (?, ?) "
                "AND half_open_probes < ?"
            )
            params = (
                provider,
                model,
                BreakerState.OPEN.value,
                BreakerState.HALF_OPEN.value,
                max_probes,
            )
            # Rows in OPEN/HALF_OPEN always enter with half_open_probes=0
            # (every reopen path resets it), so a pure increment reserves
            # the slot without clobbering a concurrent reservation. The
            # epoch is bumped per open->half-open transition; a concurrent
            # transition competes on the same WHERE clause and the epoch
            # ends up shared by all reservations of this generation.
            sets = (
                "state = ?, half_open_probes = half_open_probes + 1, "
                "half_open_probe_inflight = half_open_probe_inflight + 1, "
                "half_open_epoch = half_open_epoch + "
                "CASE WHEN state = ? THEN 1 ELSE 0 END, "
                "lease_expires_at = ?"
            )
            with self._db.connection() as conn:
                cursor = conn.execute(
                    f"UPDATE breakers SET {sets} WHERE {where} "
                    "RETURNING half_open_epoch",
                    (
                        BreakerState.HALF_OPEN.value,
                        BreakerState.OPEN.value,
                        time.time() + self._policy_for(provider).probe_lease_secs,
                        *params,
                    ),
                )
                row = cursor.fetchone()
                if row is None:
                    return None
                return int(row[0])
        else:
            # Already in HALF_OPEN: reclaim an abandoned lease whose TTL
            # has expired, then atomically increment the probe count if
            # under limit and read back the generation's epoch.
            #
            # A probe that never completes (cancelled dispatch, stranded
            # upstream, killed worker) would otherwise hold the route's
            # probe slot until a process restart ran startup recovery.
            # Reclaiming on TTL keeps the route self-healing.
            lease_secs = self._policy_for(provider).probe_lease_secs
            with self._db.connection() as conn:
                conn.execute(
                    "UPDATE breakers SET half_open_probe_inflight = 0, "
                    "half_open_probes = 0, lease_expires_at = NULL "
                    "WHERE provider = ? AND model = ? AND state = ? "
                    "AND half_open_probe_inflight > 0 "
                    "AND (lease_expires_at IS NULL OR lease_expires_at <= ?)",
                    (
                        provider,
                        model,
                        BreakerState.HALF_OPEN.value,
                        time.time(),
                    ),
                )
                where = (
                    "provider = ? AND model = ? AND state = ? "
                    "AND half_open_probes < ?"
                )
                params = (
                    provider,
                    model,
                    BreakerState.HALF_OPEN.value,
                    max_probes,
                )
                sets = (
                    "half_open_probes = half_open_probes + 1, "
                    "half_open_probe_inflight = half_open_probe_inflight + 1, "
                    "lease_expires_at = ?"
                )
                cursor = conn.execute(
                    f"UPDATE breakers SET {sets} WHERE {where} "
                    "RETURNING half_open_epoch",
                    (time.time() + lease_secs, *params),
                )
                row = cursor.fetchone()
                if row is None:
                    return None
                return int(row[0])

    @_advisory_on_store_fault()
    def record_success(
        self,
        provider: str,
        model: str,
        *,
        probe: bool = False,
        half_open_epoch: int | None = None,
    ) -> None:
        if not self._config.enabled:
            return
        policy = self._policy_for(provider)

        with self._locked_row(provider, model) as (conn, row, _created):
            if row is None:
                # Nothing to do — no state was ever recorded.
                return
            state = BreakerState(row["state"])
            if probe and state != BreakerState.HALF_OPEN:
                # A probe completion is only allowed to modify the HALF_OPEN
                # generation that admitted it. If another probe failed and
                # reopened the breaker, ignore later successes/failures from
                # that old generation. Ordinary successes still record while
                # the breaker is OPEN, preserving the original semantics.
                return
            if probe and not self._epoch_matches(row, half_open_epoch):
                # Stale probe completion from an older half-open generation.
                return
            if state == BreakerState.HALF_OPEN:
                # One admitted probe succeeded. Count it on the row, and
                # close only when every admitted probe has succeeded: with
                # half_open_max_probes=N the Nth success closes the breaker,
                # the (N-1) earlier successes leave it half-open so the
                # remaining probes are still accounted for.
                successes = int(row["half_open_successes"] or 0) + 1
                total_admitted = int(row["half_open_probes"] or 0)
                self.stats.half_open_successes += 1
                if successes >= total_admitted:
                    logger.info('breaker %s/%s -> CLOSED (probe succeeded)', provider, model)
                    self._write_on(
                        conn,
                        provider,
                        model,
                        state=BreakerState.CLOSED.value,
                        consecutive_failures=0,
                        window_failures=0,
                        window_total=0,
                        window_started_at=time.time(),
                        opened_at=None,
                        cooldown_secs=None,
                        half_open_probe_inflight=0,
                        half_open_probes=0,
                        half_open_successes=0,
                        half_open_failures=0,
                        lease_expires_at=None,
                    )
                else:
                    self._write_on(
                        conn,
                        provider,
                        model,
                        half_open_probe_inflight=max(
                            0, int(row["half_open_probe_inflight"] or 0) - 1
                        ),
                        half_open_successes=successes,
                        lease_expires_at=None,
                    )
                return
            # CLOSED: roll the window.
            new_window = self._roll_window(row, success=True, policy=policy)
            self._write_on(
                conn,
                provider,
                model,
                state=BreakerState.CLOSED.value,
                consecutive_failures=0,
                window_failures=new_window["window_failures"],
                window_total=new_window["window_total"],
                window_started_at=new_window["window_started_at"],
                cooldown_secs=None,
            )

    @_advisory_on_store_fault()
    def record_failure(
        self,
        provider: str,
        model: str,
        *,
        cooldown_secs: float | None = None,
        probe: bool = False,
        half_open_epoch: int | None = None,
    ) -> None:
        if not self._config.enabled:
            return
        policy = self._policy_for(provider)

        # The counters are read-modify-write, so the read and the write
        # happen in ONE transaction while holding the row's write lock.
        # Otherwise two concurrent failures read the same value and the
        # second increment is lost, so a breaker with a threshold of 3
        # can stay closed after three failures.
        with self._locked_row(provider, model) as (conn, row, created):
            if created or row is None:
                # First-ever failure — _locked_row has inserted a default
                # CLOSED row; initialize its counters from this first event.
                consecutive = 1
                new_window = {
                    "window_total": 1,
                    "window_failures": 1,
                    "window_started_at": time.time(),
                }
            else:
                state = BreakerState(row["state"])
                if probe and state != BreakerState.HALF_OPEN:
                    # A probe completion is only allowed to modify the
                    # HALF_OPEN generation that admitted it; if another
                    # probe already reopened the route, this late completion
                    # must not restart the cooldown. Ordinary failures keep
                    # incrementing the counters in every state, so the
                    # escalating-cooldown reader still sees the real count.
                    return
                if probe and not self._epoch_matches(row, half_open_epoch):
                    # Stale probe completion from an older half-open
                    # generation.
                    return
                if state == BreakerState.HALF_OPEN:
                    # Probe failed — re-open, and count the failure so the
                    # probe accounting survives the state change.
                    self.stats.half_open_failures += 1
                    self._write_on(
                        conn,
                        provider,
                        model,
                        state=BreakerState.OPEN.value,
                        opened_at=time.time(),
                        half_open_probe_inflight=0,
                        half_open_probes=0,
                        half_open_successes=0,
                        half_open_failures=int(row["half_open_failures"] or 0) + 1,
                        lease_expires_at=None,
                        **({"cooldown_secs": cooldown_secs} if cooldown_secs else {}),
                    )
                    return
                # CLOSED: bump counters, check trip conditions.
                consecutive = int(row["consecutive_failures"] or 0) + 1
                new_window = self._roll_window(row, success=False, policy=policy)

            should_trip = (
                consecutive >= policy.consecutive_failures
                or (
                    new_window["window_total"] >= policy.window_size
                    and (new_window["window_failures"] / new_window["window_total"]) >= policy.failure_ratio
                )
            )

            if should_trip:
                self.stats.trips += 1
                logger.warning('breaker %s/%s TRIPPED (consecutive=%d)', provider, model, consecutive)

            if should_trip:
                self._write_on(
                    conn,
                    provider,
                    model,
                    state=BreakerState.OPEN.value,
                    consecutive_failures=consecutive,
                    window_failures=new_window["window_failures"],
                    window_total=new_window["window_total"],
                    window_started_at=new_window["window_started_at"],
                    opened_at=time.time(),
                    half_open_probes=0,
                    half_open_successes=0,
                    half_open_failures=0,
                    **({"cooldown_secs": cooldown_secs} if cooldown_secs else {}),
                )
            else:
                self._write_on(
                    conn,
                    provider,
                    model,
                    state=BreakerState.CLOSED.value,
                    consecutive_failures=consecutive,
                    window_failures=new_window["window_failures"],
                    window_total=new_window["window_total"],
                    window_started_at=new_window["window_started_at"],
                    # A first-ever failure records the route's cooldown even
                    # before the breaker trips, so a later trip inherits the
                    # upstream-stated duration (e.g. 3600s for a 401).
                    **(
                        {"cooldown_secs": cooldown_secs}
                        if (created or row is None) and cooldown_secs
                        else {}
                    ),
                )

    @_advisory_on_store_fault()
    def release_probe(self, provider: str, model: str) -> None:
        """Release an admitted probe lease without judging the route.

        Clears both the in-flight lease and the probe slot, so a route
        whose probe was abandoned (the request was cancelled, or the
        attempt never completed) can admit a fresh probe instead of
        staying wedged in half-open with its slot consumed.
        """
        if not self._config.enabled:
            return
        assert self._db is not None
        with self._db.connection() as conn:
            conn.execute(
                "UPDATE breakers SET half_open_probe_inflight = 0, "
                "half_open_probes = 0, lease_expires_at = NULL "
                "WHERE provider = ? AND model = ? AND state = ? "
                "AND half_open_probes > 0",
                (provider, model, BreakerState.HALF_OPEN.value),
            )
    @_advisory_on_store_fault()
    def check_and_release_on_cancel(
        self,
        provider: str,
        model: str,
        *,
        allow_open_probe: bool = False,
    ) -> BreakerDecision:
        """Reserve a probe slot, releasing it if the reservation fails.

        This is a synchronous call with no await inside it, so an asyncio
        task cancellation cannot interrupt the handoff between the store
        commit and the return: the caller either receives the decision or
        observes the exception here. The release below therefore covers
        the case where ``check`` itself raises *after* the reservation was
        committed in the store (a store fault between the two statements),
        not a cancelled await.

        The cancellation path for a dispatched attempt is handled by the
        ``except asyncio.CancelledError`` blocks in
        ``_call_with_pool_fallback``, which release the lease the attempt
        reserved.
        """
        try:
            return self.check(
                provider, model, allow_open_probe=allow_open_probe
            )
        except BaseException:
            # The reservation may already be committed in the store by the
            # time we observe the cancellation.
            self.release_probe(provider, model)
            raise

    @_advisory_on_store_fault(set())
    def is_available_for_readonly_use(
        self,
        provider: str,
        model: str,
        *,
        now: float | None = None,
    ) -> bool:
        """Report whether a route may be *read* without dispatching to it.

        A caller that only needs to know whether a route is healthy — a
        cache-scope lookup, a dashboard filter — must not consume a probe
        slot. ``check`` reserves a half-open probe slot, so a read-only
        caller using it leaves the route holding a lease for a request that
        may never be dispatched, and the route stays wedged in half-open.

        This is a pure read: it applies the same cooldown window as
        ``is_active`` but never reserves, transitions, or mutates state.
        """
        if not self._config.enabled:
            return True
        row = self._read(provider, model)
        if row is None:
            return True
        state = BreakerState(row["state"])
        if state != BreakerState.OPEN:
            return True
        opened_at = row.get("opened_at")
        if opened_at is None:
            return True
        policy = self._policy_for(provider)
        cooldown = row.get("cooldown_secs") or policy.cooldown_secs
        current = now if now is not None else time.time()
        return current - float(opened_at) >= float(cooldown)

    @_advisory_on_store_fault(set())
    def active_open_routes(self, *, now: float | None = None) -> set[tuple[str, str]]:
        """Return every route currently inside an OPEN quarantine window.

        One bulk read instead of one per route: the health view checks every
        configured model, and a per-route query on the liveness path made
        ``/health`` two orders of magnitude slower than ``/ready`` and pushed
        it past the kubelet's probe timeout.
        """
        if not self._config.enabled:
            return set()
        assert self._db is not None
        current = now if now is not None else time.time()
        with self._db.connection() as conn:
            rows = conn.execute(
                "SELECT provider, model, opened_at, cooldown_secs FROM breakers "
                "WHERE state = ?",
                (BreakerState.OPEN.value,),
            ).fetchall()
        active: set[tuple[str, str]] = set()
        for provider, model, opened_at, cooldown_secs in rows:
            if opened_at is None:
                continue
            policy = self._policy_for(provider)
            cooldown = cooldown_secs or policy.cooldown_secs
            if current - float(opened_at) < float(cooldown):
                active.add((provider, model))
        return active

    @_advisory_on_store_fault(False)
    def is_active(self, provider: str, model: str, *, now: float | None = None) -> bool:
        """Return whether the route is still inside an OPEN quarantine window.

        Expired OPEN rows remain persisted until the next request probes them;
        callers such as health diagnostics must not report those historical rows
        as active or exclude the route before the probe is due.
        """
        if not self._config.enabled:
            return False
        row = self._read(provider, model)
        if row is None or row.get("state") != BreakerState.OPEN.value:
            return False
        opened_at = row.get("opened_at")
        if opened_at is None:
            return False
        policy = self._policy_for(provider)
        cooldown = row.get("cooldown_secs") or policy.cooldown_secs
        return (now if now is not None else time.time()) - float(opened_at) < float(cooldown)

    @_advisory_on_store_fault({})
    def snapshot(self) -> dict[str, dict[str, Any]]:
        """Return current breaker state for the dashboard."""
        if not self._config.enabled:
            return {}
        assert self._db is not None
        with self._db.connection() as conn:
            rows = conn.execute(
                "SELECT provider, model, state, opened_at, window_failures, window_total, consecutive_failures FROM breakers"
            ).fetchall()
        return {
            f"{p}|{m}": {
                "provider": p,
                "model": m,
                "state": s,
                "opened_at": oa,
                "window_failures": wf,
                "window_total": wt,
                "consecutive_failures": cf,
            }
            for p, m, s, oa, wf, wt, cf in rows
        }

    def stats_snapshot(self) -> dict[str, int]:
        return self.stats.snapshot()

    @_advisory_on_store_fault(0)
    def consecutive_failures(self, provider: str, model: str) -> int:
        """Return the current consecutive-failure count, or 0.

        Lets callers compute an escalating cooldown (5xx → 60s → 300s → 3600s)
        *before* recording the new failure, so the first 60s probe is not
        already at the 3600s step. Returns 0 when the breaker is disabled
        or the row does not yet exist.
        """
        if not self._config.enabled:
            return 0
        row = self._read(provider, model)
        if row is None:
            return 0
        return int(row.get("consecutive_failures") or 0)

    @_advisory_on_store_fault(None)
    def payload_ceiling_bytes(self, provider: str, model: str) -> int | None:
        """Return the largest request body known to be accepted, or ``None``.

        ``None`` means "no evidence yet" and must not filter the route. The
        value is raised by successful dispatches and lowered by upstream
        413s, so it is monotonically safe in the direction that matters:
        a route is only skipped for a payload we have positive evidence it
        cannot take.
        """
        if not self._config.enabled:
            return None
        row = self._read(provider, model)
        if row is None:
            return None
        value = row.get("payload_ceiling_bytes")
        return int(value) if value is not None else None

    @_advisory_on_store_fault()
    def record_accepted_payload(self, provider: str, model: str, size: int) -> None:
        """Raise the route's accepted-payload ceiling after a success.

        Only ever widens: a later smaller success does not lower a ceiling
        proven by a larger one.
        """
        if not self._config.enabled:
            return
        try:
            size = int(size)
        except (TypeError, ValueError):
            return
        if size <= 0:
            return
        row = self._read(provider, model)
        if row is None:
            self._upsert(
                provider,
                model,
                state=BreakerState.CLOSED.value,
                payload_ceiling_bytes=size,
            )
            return
        current = row.get("payload_ceiling_bytes")
        if current is not None and int(current) >= size:
            return
        self._update(provider, model, payload_ceiling_bytes=size)

    @_advisory_on_store_fault()
    def record_rejected_payload(self, provider: str, model: str, size: int) -> None:
        """Lower the route's accepted-payload ceiling after an upstream 413.

        Only ever narrows: a later larger rejection does not raise a ceiling
        that a smaller rejection already lowered. The recorded value is one
        margin below the rejected size, clamped at
        ``MIN_PAYLOAD_CEILING_BYTES`` so a 413 on a tiny body cannot drive
        the ceiling to zero and filter every request.
        """
        if not self._config.enabled:
            return
        try:
            size = int(size)
        except (TypeError, ValueError):
            return
        if size <= 0:
            return
        candidate = max(MIN_PAYLOAD_CEILING_BYTES, size - PAYLOAD_CEILING_MARGIN_BYTES)
        row = self._read(provider, model)
        if row is None:
            self._upsert(
                provider,
                model,
                state=BreakerState.CLOSED.value,
                payload_ceiling_bytes=candidate,
            )
            return
        current = row.get("payload_ceiling_bytes")
        if current is not None and int(current) <= candidate:
            return
        self._update(provider, model, payload_ceiling_bytes=candidate)

    # -- internals -------------------------------------------------------

    @contextmanager
    def _locked_row(
        self, provider: str, model: str
    ) -> Iterator[tuple[Any, dict[str, Any] | None, bool]]:
        """Yield a connection holding a write lock on one breaker row.

        The counters below are read-modify-write, so the read and the write
        must share one transaction or a concurrent failure is lost. On
        PostgreSQL the row is locked with ``SELECT ... FOR UPDATE``; on
        SQLite the whole write transaction is serialized with
        ``BEGIN IMMEDIATE`` so the read-modify-write is atomic too.

        The caller must issue its write on the yielded connection and let
        the context manager commit (or roll back on an exception).

        Yields ``(connection, row, created)``. ``created`` is True when this
        call created the row, so the caller can tell a first-ever failure
        from a failure on an existing route.
        """
        assert self._db is not None
        with self._db.connection() as conn:
            created = False
            if conn.is_postgres:
                # Ensure there is a row to lock. Concurrent first failures
                # serialize on the unique key; the subsequent FOR UPDATE
                # then protects the read-modify-write below.
                cursor = conn.execute(
                    "INSERT INTO breakers (provider, model, state) "
                    "VALUES (?, ?, ?) ON CONFLICT(provider, model) DO NOTHING",
                    (provider, model, BreakerState.CLOSED.value),
                )
                created = getattr(cursor, "rowcount", 0) == 1
                conn.execute(
                    "SELECT provider FROM breakers "
                    "WHERE provider = ? AND model = ? FOR UPDATE",
                    (provider, model),
                )
            else:
                conn.execute("BEGIN IMMEDIATE")
                cursor = conn.execute(
                    "INSERT INTO breakers (provider, model, state) "
                    "VALUES (?, ?, ?) ON CONFLICT(provider, model) DO NOTHING",
                    (provider, model, BreakerState.CLOSED.value),
                )
                created = getattr(cursor, "rowcount", 0) == 1
            row = self._select_row(conn, provider, model)
            yield conn, row, created

    def _select_row(
        self, conn: Any, provider: str, model: str
    ) -> dict[str, Any] | None:
        """Read one breaker row on an existing connection."""
        columns = (
            "provider, model, state, consecutive_failures, window_failures, "
            "window_total, window_started_at, opened_at, cooldown_secs, "
            "half_open_probe_inflight, half_open_probes, half_open_successes, "
            "half_open_failures, half_open_epoch, payload_ceiling_bytes, "
            "lease_expires_at"
        )
        row = conn.execute(
            f"SELECT {columns} FROM breakers WHERE provider = ? AND model = ?",
            (provider, model),
        ).fetchone()
        if row is None:
            return None
        return dict(zip(columns.replace(" ", "").split(","), row))

    def _read(self, provider: str, model: str) -> dict[str, Any] | None:
        assert self._db is not None
        columns = (
            "provider, model, state, consecutive_failures, window_failures, "
            "window_total, window_started_at, opened_at, cooldown_secs, "
            "half_open_probe_inflight, half_open_probes, half_open_successes, "
            "half_open_failures, half_open_epoch, payload_ceiling_bytes, "
            "lease_expires_at"
        )
        with self._db.connection() as conn:
            row = conn.execute(
                f"SELECT {columns} FROM breakers WHERE provider = ? AND model = ?",
                (provider, model),
            ).fetchone()
        if row is None:
            return None
        return dict(zip(columns.replace(" ", "").split(","), row))

    def _upsert(self, provider: str, model: str, **fields: Any) -> None:
        assert self._db is not None
        cols = ["provider", "model", *fields.keys()]
        placeholders = ",".join("?" for _ in cols)
        values = [provider, model, *fields.values()]
        updates = ",".join(f"{k}=excluded.{k}" for k in fields.keys())
        with self._db.connection() as conn:
            conn.execute(
                f"INSERT INTO breakers ({','.join(cols)}) VALUES ({placeholders}) "
                f"ON CONFLICT(provider, model) DO UPDATE SET {updates}",
                values,
            )
            conn.commit()

    def _update(self, provider: str, model: str, **fields: Any) -> None:
        if not fields:
            return
        assert self._db is not None
        with self._db.connection() as conn:
            self._write_on(conn, provider, model, **fields)

    @staticmethod
    def _epoch_matches(row: dict[str, Any], epoch: int | None) -> bool:
        """Whether a probe completion belongs to the current half-open generation.

        Completions without an epoch (legacy callers, operator tools) are
        accepted: they were admitted by the current generation in practice,
        and rejecting them would strand a probe lease.
        """
        if epoch is None:
            return True
        return int(row.get("half_open_epoch") or 0) == int(epoch)

    @staticmethod
    def _write_on(conn: Any, provider: str, model: str, **fields: Any) -> None:
        """Write breaker fields on an existing (already locked) connection."""
        if not fields:
            return
        sets = ",".join(f"{k}=?" for k in fields.keys())
        values = [*fields.values(), provider, model]
        conn.execute(
            f"UPDATE breakers SET {sets} WHERE provider = ? AND model = ?",
            values,
        )

    def _roll_window(self, row: dict[str, Any], *, success: bool,
                     policy: BreakerPolicy) -> dict[str, int]:
        """Update rolling-window counters, resetting if the window has aged out."""
        now = time.time()
        window_total = row["window_total"] + 1
        window_failures = row["window_failures"] + (0 if success else 1)
        window_started_at = row["window_started_at"]
        # If window grew past `window_size`, the OLDEST call slides out.
        # We approximate: when window_total exceeds window_size, halve both
        # counters and reset started_at. This is intentionally coarse —
        # a real implementation would use a deque of timestamps.
        if window_total > policy.window_size:
            window_total = max(1, window_total // 2)
            window_failures = window_failures // 2
            window_started_at = now
        return {
            "window_total": window_total,
            "window_failures": window_failures,
            "window_started_at": window_started_at,
        }


def load_circuit_config_from_env(env: dict[str, str] | None = None) -> BreakerConfig:
    env = env if env is not None else os.environ
    enabled = env.get("TUSKER_CIRCUIT_ENABLED", "false").strip().lower() in (
        "1", "true", "yes", "on"
    )
    return BreakerConfig(
        enabled=enabled,
        path=env.get("TUSKER_CIRCUIT_PATH") or _default_path(),
        policy=BreakerPolicy(
            consecutive_failures=int(env.get("TUSKER_CIRCUIT_CONSECUTIVE", "5")),
            window_size=int(env.get("TUSKER_CIRCUIT_WINDOW", "20")),
            failure_ratio=float(env.get("TUSKER_CIRCUIT_RATIO", "0.5")),
            cooldown_secs=float(env.get("TUSKER_CIRCUIT_COOLDOWN", "60")),
            probe_lease_secs=float(env.get("TUSKER_CIRCUIT_PROBE_LEASE_SECS", "900")),
        ),
    )


__all__ = [
    "BreakerConfig",
    "BreakerDecision",
    "BreakerPolicy",
    "BreakerState",
    "BreakerStats",
    "CircuitBreaker",
    "load_circuit_config_from_env",
]
