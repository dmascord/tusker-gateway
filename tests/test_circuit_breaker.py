"""Unit tests for the circuit breaker (Release 2)."""
from __future__ import annotations

import asyncio
import os
import time

from contextlib import contextmanager
from types import SimpleNamespace

import logging

import pytest

from tusker_gateway.circuit_breaker import (
    BreakerConfig,
    BreakerPolicy,
    BreakerState,
    CircuitBreaker,
    load_circuit_config_from_env,
)


@pytest.fixture
def tmp_breaker_path(tmp_path):
    return os.path.join(str(tmp_path), "circuit.db")


def _cfg(path: str, **policy_kwargs) -> BreakerConfig:
    return BreakerConfig(
        enabled=True, path=path,
        policy=BreakerPolicy(**policy_kwargs),
    )


def test_first_failure_persists_row_and_cooldown(tmp_breaker_path):
    """The locked-row helper seeds the row before the first counter update."""
    cb = CircuitBreaker(_cfg(tmp_breaker_path, consecutive_failures=3))

    assert cb._read("p", "m") is None
    cb.record_failure("p", "m", cooldown_secs=3600.0)

    row = cb._read("p", "m")
    assert row is not None
    assert row["consecutive_failures"] == 1
    assert row["window_failures"] == 1
    assert row["window_total"] == 1
    assert row["cooldown_secs"] == 3600.0


def test_concurrent_failures_do_not_lose_increments(tmp_breaker_path):
    """Two concurrent failures must both be counted.

    record_failure() is a read-modify-write; if the read and the write do
    not share one transaction, two threads can read the same counter and
    the second increment is lost, so a breaker with a threshold of 3 can
    stay closed after three failures.
    """
    import threading

    cb = CircuitBreaker(_cfg(tmp_breaker_path, consecutive_failures=5))
    threads = [
        threading.Thread(target=cb.record_failure, args=("p", "m"))
        for _ in range(5)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    row = cb._read("p", "m")
    assert row is not None
    assert int(row["consecutive_failures"]) == 5, (
        f"lost increments: consecutive_failures={row['consecutive_failures']}"
    )
    decision = cb.check("p", "m")
    assert not decision.allowed
    assert decision.state == BreakerState.OPEN
    assert cb.stats_snapshot()["trips"] == 1


def test_probe_success_cannot_close_reopened_breaker(tmp_breaker_path):
    """A late probe success must not close a breaker another probe reopened.

    With half_open_max_probes=2, probe A and probe B are both admitted. B
    fails and reopens the breaker; A's success completes afterwards. That
    late success must leave the breaker OPEN.
    """
    cb = CircuitBreaker(_cfg(
        tmp_breaker_path,
        consecutive_failures=1,
        cooldown_secs=0.02,
        half_open_max_probes=2,
    ))
    cb.record_failure("p", "m")
    time.sleep(0.05)

    first = cb.check("p", "m")
    assert first.allowed and first.state == BreakerState.HALF_OPEN
    second = cb.check("p", "m")
    assert second.allowed and second.state == BreakerState.HALF_OPEN
    assert first.half_open_epoch == second.half_open_epoch

    # Probe B fails first, reopening the breaker; probe A's success completes
    # afterwards and must not close the route again.
    cb.record_failure(
        "p", "m", probe=True, half_open_epoch=second.half_open_epoch
    )
    cb.record_success(
        "p", "m", probe=True, half_open_epoch=first.half_open_epoch
    )
    decision = cb.check("p", "m")
    assert not decision.allowed
    assert decision.state == BreakerState.OPEN


def test_multi_probe_breaker_closes_only_after_all_succeed(tmp_breaker_path):
    """With half_open_max_probes=N, the breaker closes only after N successes.

    The earlier first-success-closes behavior contradicted the documented
    "if all admitted probes succeed, full traffic resumes".
    """
    cb = CircuitBreaker(_cfg(
        tmp_breaker_path,
        consecutive_failures=1,
        cooldown_secs=0.02,
        half_open_max_probes=2,
    ))
    cb.record_failure("p", "m")
    time.sleep(0.05)
    assert cb.check("p", "m").allowed
    assert cb.check("p", "m").allowed  # both probes admitted

    cb.record_success("p", "m")
    row = cb._read("p", "m")
    assert row["state"] == BreakerState.HALF_OPEN.value, (
        "breaker closed before every admitted probe succeeded"
    )

    cb.record_success("p", "m")
    row = cb._read("p", "m")
    assert row["state"] == BreakerState.CLOSED.value
    assert cb.check("p", "m").allowed


def test_disabled_breaker_allows_everything(tmp_breaker_path):
    cb = CircuitBreaker(BreakerConfig(enabled=False, path=tmp_breaker_path))
    for _ in range(100):
        d = cb.check("p", "m")
        assert d.allowed and d.state == BreakerState.CLOSED


def test_consecutive_failures_trip(tmp_breaker_path):
    cb = CircuitBreaker(_cfg(tmp_breaker_path, consecutive_failures=3))
    assert cb.check("p", "m").allowed
    cb.record_failure("p", "m")
    cb.record_failure("p", "m")
    assert cb.check("p", "m").allowed  # 2 < 3
    cb.record_failure("p", "m")
    d = cb.check("p", "m")
    assert not d.allowed
    assert d.state == BreakerState.OPEN
    assert cb.stats_snapshot()["trips"] == 1


def test_success_resets_consecutive_count(tmp_breaker_path):
    cb = CircuitBreaker(_cfg(tmp_breaker_path, consecutive_failures=3))
    cb.record_failure("p", "m")
    cb.record_failure("p", "m")
    cb.record_success("p", "m")  # resets consecutive_failures to 0
    cb.record_failure("p", "m")
    assert cb.check("p", "m").allowed  # not yet at threshold


def test_window_ratio_trips(tmp_breaker_path):
    cb = CircuitBreaker(_cfg(tmp_breaker_path, consecutive_failures=100, window_size=4, failure_ratio=0.5))
    # The trip check runs on each FAILURE. So sequence: 1 fail, 1 succ, 1 fail, 1 fail.
    # After the 4th call (a failure), window is 3/4 = 0.75 >= 0.5 -> trip.
    cb.record_failure("p", "m")  # 1/1 = 1.0
    cb.record_success("p", "m")  # 1/2 = 0.5
    cb.record_failure("p", "m")  # 2/3 = 0.67
    cb.record_failure("p", "m")  # 3/4 = 0.75 -> trips
    assert not cb.check("p", "m").allowed


def test_open_to_half_open_after_cooldown(tmp_breaker_path):
    cb = CircuitBreaker(_cfg(tmp_breaker_path, consecutive_failures=1, cooldown_secs=0.05))
    cb.record_failure("p", "m")
    assert not cb.check("p", "m").allowed
    time.sleep(0.1)
    d = cb.check("p", "m")
    assert d.allowed
    assert d.state == BreakerState.HALF_OPEN
    assert cb.stats_snapshot()["half_open_probes"] == 1


def test_half_open_probe_success_closes(tmp_breaker_path):
    cb = CircuitBreaker(_cfg(tmp_breaker_path, consecutive_failures=1, cooldown_secs=0.05))
    cb.record_failure("p", "m")
    time.sleep(0.1)
    cb.check("p", "m")  # this transitions to HALF_OPEN and reserves the probe
    cb.release_probe("p", "m")
    cb.record_success("p", "m")
    # State should be CLOSED again.
    assert cb.check("p", "m").allowed
    assert cb.stats_snapshot()["half_open_successes"] == 1
def test_forced_open_probe_reserves_half_open_slot(tmp_breaker_path):
    cb = CircuitBreaker(_cfg(tmp_breaker_path, consecutive_failures=1, cooldown_secs=3600))
    cb.record_failure("openai-codex", "gpt-5.6-luna", cooldown_secs=3600)

    decision = cb.check("openai-codex", "gpt-5.6-luna", allow_open_probe=True)

    assert decision.allowed
    assert decision.state == BreakerState.HALF_OPEN
    assert decision.reason == "forced_probe"
    assert cb._read("openai-codex", "gpt-5.6-luna")["half_open_probe_inflight"] == 1
    assert not cb.check("openai-codex", "gpt-5.6-luna").allowed

def test_restart_recovers_remaining_lease_after_partial_successes(tmp_breaker_path):
    """One completed and one abandoned probe must not strand the route.

    With half_open_max_probes=2, probe A succeeds (completion decrements the
    in-flight count to 1) and probe B is abandoned by a restart. The
    recovery on startup must reopen the breaker so admission is not
    exhausted (half_open_probes=2 with no lease left would otherwise leave
    the route stuck in HALF_OPEN forever).
    """
    cb = CircuitBreaker(_cfg(
        tmp_breaker_path,
        consecutive_failures=1,
        cooldown_secs=0.02,
        half_open_max_probes=2,
    ))
    cb.record_failure("p", "m")
    time.sleep(0.05)

    first = cb.check("p", "m")
    second = cb.check("p", "m")
    assert first.allowed and second.allowed
    assert cb._read("p", "m")["half_open_probe_inflight"] == 2

    # Probe A completes; probe B's worker disappears without completing.
    cb.record_success("p", "m", probe=True, half_open_epoch=first.half_open_epoch)
    assert cb._read("p", "m")["half_open_probe_inflight"] == 1

    restarted = CircuitBreaker(_cfg(
        tmp_breaker_path,
        consecutive_failures=1,
        cooldown_secs=60,
        half_open_max_probes=2,
    ))
    decision = restarted.check("p", "m")
    assert not decision.allowed
    assert decision.state == BreakerState.OPEN, (
        "an abandoned half-open lease must reopen the breaker, "
        f"got {decision.state} ({decision.reason})"
    )
    row = restarted._read("p", "m")
    assert row["half_open_probe_inflight"] == 0
    assert row["half_open_probes"] == 0
    # The reopen restarted the cooldown, so the route is not probeable yet.
    assert restarted.is_active("p", "m")


def test_success_clears_quota_cooldown_override(tmp_breaker_path):
    cb = CircuitBreaker(_cfg(tmp_breaker_path, consecutive_failures=1, cooldown_secs=0.01))
    cb.record_failure("p", "m", cooldown_secs=0.01)
    assert cb._read("p", "m")["cooldown_secs"] == 0.01
    time.sleep(0.02)
    cb.check("p", "m")
    cb.release_probe("p", "m")
    cb.record_success("p", "m")
    assert cb._read("p", "m")["cooldown_secs"] is None


def test_is_active_ignores_expired_open_row(tmp_breaker_path):
    cb = CircuitBreaker(_cfg(tmp_breaker_path, consecutive_failures=1, cooldown_secs=60))
    cb.record_failure("p", "m", cooldown_secs=1.0)
    row = cb._read("p", "m")
    assert row is not None
    assert cb.is_active("p", "m", now=float(row["opened_at"]) + 1.1) is False


def test_active_open_routes_reads_all_routes_in_one_query(tmp_breaker_path):
    """The health view checks every configured route; it must not do N queries."""
    cb = CircuitBreaker(_cfg(tmp_breaker_path, consecutive_failures=1, cooldown_secs=60))
    for i in range(5):
        cb.record_failure(f"p{i}", "m", cooldown_secs=60)

    queries = []
    original = cb._db.connection

    @contextmanager
    def counting_connection():
        with original() as conn:
            real_execute = conn.execute

            def execute(*args, **kwargs):
                queries.append(args[0] if args else "")
                return real_execute(*args, **kwargs)

            conn.execute = execute
            yield conn

    cb._db.connection = counting_connection
    active = cb.active_open_routes()
    cb._db.connection = original

    assert len(queries) == 1, f"expected one bulk read, got {len(queries)}: {queries}"
    assert len(active) == 5
    assert ("p0", "m") in active


def test_active_open_routes_matches_is_active(tmp_breaker_path):
    """The bulk read must agree with the per-route check it replaces."""
    cb = CircuitBreaker(_cfg(tmp_breaker_path, consecutive_failures=1, cooldown_secs=60))
    cb.record_failure("open-route", "m", cooldown_secs=60)
    cb.record_failure("closed-route", "m", cooldown_secs=60)
    # Drive one route back to closed.
    cb.record_success("closed-route", "m")

    active = cb.active_open_routes()
    for provider in ("open-route", "closed-route"):
        expected = cb.is_active(provider, "m")
        assert ((provider, "m") in active) is expected


def test_active_open_routes_excludes_expired_open_rows(tmp_breaker_path):
    cb = CircuitBreaker(_cfg(tmp_breaker_path, consecutive_failures=1, cooldown_secs=60))
    cb.record_failure("p", "m", cooldown_secs=1.0)
    row = cb._read("p", "m")
    assert row is not None
    expired_now = float(row["opened_at"]) + 1.1
    assert cb.active_open_routes(now=expired_now) == set()


def test_half_open_probe_failure_reopens(tmp_breaker_path):
    cb = CircuitBreaker(_cfg(tmp_breaker_path, consecutive_failures=1, cooldown_secs=0.05))
    cb.record_failure("p", "m")
    time.sleep(0.1)
    cb.check("p", "m")
    cb.release_probe("p", "m")
    cb.record_failure("p", "m")
    d = cb.check("p", "m")
    assert not d.allowed
    assert d.state == BreakerState.OPEN


def test_concurrent_probe_blocked(tmp_breaker_path):
    """While a half-open probe is in flight, additional checks are short-circuited."""
    cb = CircuitBreaker(_cfg(tmp_breaker_path, consecutive_failures=1, cooldown_secs=0.05))
    cb.record_failure("p", "m")
    time.sleep(0.1)
    first = cb.check("p", "m")
    assert first.allowed
    # Now the probe is in flight — second check should be blocked.
    second = cb.check("p", "m")
    assert not second.allowed


def test_restart_recovers_abandoned_half_open_probe(tmp_breaker_path):
    """A killed worker must not permanently strand a persisted probe lock."""
    cb = CircuitBreaker(_cfg(tmp_breaker_path, consecutive_failures=1, cooldown_secs=60))
    cb.record_failure("p", "m")

    # Simulate a worker that reached HALF_OPEN and then disappeared.
    cb._update(
        "p", "m",
        state=BreakerState.HALF_OPEN.value,
        half_open_probe_inflight=1,
    )
    restarted = CircuitBreaker(_cfg(tmp_breaker_path, consecutive_failures=1, cooldown_secs=60))
    decision = restarted.check("p", "m")
    assert not decision.allowed
    assert decision.state == BreakerState.OPEN
    assert "circuit open" in (decision.reason or "")


def test_short_circuits_counter(tmp_breaker_path):
    cb = CircuitBreaker(_cfg(tmp_breaker_path, consecutive_failures=1, cooldown_secs=60))
    cb.record_failure("p", "m")
    for _ in range(5):
        cb.check("p", "m")
    assert cb.stats_snapshot()["short_circuits"] >= 4


def test_per_provider_override(tmp_breaker_path):
    cb = CircuitBreaker(BreakerConfig(
        enabled=True, path=tmp_breaker_path,
        policy=BreakerPolicy(consecutive_failures=10),
        overrides={"strict": BreakerPolicy(consecutive_failures=2)},
    ))
    cb.record_failure("strict", "m")
    cb.record_failure("strict", "m")
    assert not cb.check("strict", "m").allowed
    cb.record_failure("lenient", "m")
    assert cb.check("lenient", "m").allowed


def test_snapshot(tmp_breaker_path):
    cb = CircuitBreaker(_cfg(tmp_breaker_path, consecutive_failures=2))
    cb.record_failure("p1", "m1")
    cb.record_failure("p1", "m1")
    snap = cb.snapshot()
    assert "p1|m1" in snap
    assert snap["p1|m1"]["state"] == "open"


def test_load_config_from_env_defaults():
    cfg = load_circuit_config_from_env(env={})
    assert cfg.enabled is False


def test_load_config_from_env_overrides():
    cfg = load_circuit_config_from_env(env={
        "TUSKER_CIRCUIT_ENABLED": "true",
        "TUSKER_CIRCUIT_CONSECUTIVE": "7",
        "TUSKER_CIRCUIT_WINDOW": "30",
        "TUSKER_CIRCUIT_RATIO": "0.7",
        "TUSKER_CIRCUIT_COOLDOWN": "120",
    })
    assert cfg.enabled
    assert cfg.policy.consecutive_failures == 7
    assert cfg.policy.window_size == 30
    assert cfg.policy.failure_ratio == 0.7
    assert cfg.policy.cooldown_secs == 120


def test_quota_failure_uses_long_cooldown_override(tmp_breaker_path):
    """A 429 that signals quota exhaustion must back off far longer than the
    60s default so the gateway stops probing an exhausti provider."""
    cb = CircuitBreaker(_cfg(tmp_breaker_path, consecutive_failures=2, cooldown_secs=60))
    cb.record_failure("p", "m", cooldown_secs=3600.0)
    cb.record_failure("p", "m", cooldown_secs=3600.0)
    d = cb.check("p", "m")
    assert not d.allowed
    assert "circuit open" in d.reason
    # The remaining time must reflect the 3600s override, not the 60s policy.
    import re as _re
    remaining = float(_re.search(r"(\d+)s remaining", d.reason).group(1))
    assert remaining > 3000, f"expected long cooldown, got {remaining}s"


def test_quota_exhaustion_429_returns_long_cooldown():
    """_cooldown_seconds_for_429 must treat quota-exhaustion as a long-lived
    backoff rather than the 60s transient rate-limit default."""
    from unittest.mock import patch

    from tusker_gateway.cooldown import _cooldown_seconds_for_429

    with patch.dict(os.environ, {}, clear=True):
        assert _cooldown_seconds_for_429(
            {"body": "quota exceeded", "headers": {}}
        ) == 3600.0
    # A plain rate limit still uses the short default.
    assert _cooldown_seconds_for_429(
        {"body": "rate limit", "headers": {}}
    ) == 60.0


def test_retry_after_is_capped_at_one_hour():
    """A provider reset header must not create a multi-week quarantine."""
    from tusker_gateway.cooldown import _cooldown_seconds_for_429

    assert _cooldown_seconds_for_429(
        {"body": "quota exceeded", "headers": {"Retry-After": "9999999"}}
    ) == 3600.0


def test_google_compound_duration_cooldown_is_honoured():
    """Google states exact Go-style durations ("Please retry in 15h45m48.7s").

    The cooldown must track the provider-stated reset instead of the static
    3600s quota default — a per-minute quota ("Please retry in 26s") must not
    quarantine the model for an hour, and a per-day quota must not be
    re-probed hourly for 15h.
    """
    from tusker_gateway.cooldown import _cooldown_seconds_for_429

    body = (
        'You exceeded your current quota, please check your plan and billing'
        ' details. For more information on this error, head to:'
        ' https://ai.google.dev/gemini-api/docs/rate-limits.'
        ' Quota exceeded for metric:'
        ' generativelanguage.googleapis.com/generate_content_free_tier_requests,'
        ' limit: 20, model: gemini-3.6-flash. Please retry in 15h45m48.711411753s.'
    )
    seconds = _cooldown_seconds_for_429({"body": body, "headers": {}})
    assert 15 * 3600 + 45 * 60 + 48 <= seconds <= 15 * 3600 + 45 * 60 + 49

    per_minute = _cooldown_seconds_for_429(
        {"body": "Quota exceeded for metric: requests. Please retry in 26s.", "headers": {}}
    )
    assert per_minute == 30.0  # 26s stated, 30s floor applied

    compound = _cooldown_seconds_for_429(
        {"body": "wait 2m5s and try again", "headers": {}}
    )
    assert compound == 125.0

    fractional = _cooldown_seconds_for_429(
        {"body": "retry after 250ms", "headers": {}}
    )
    assert fractional == 30.0  # sub-second stated, floor applied

def test_payment_required_non429_returns_long_cooldown():
    """Payment-required responses must quarantine the route like quota errors."""
    from types import SimpleNamespace

    from tusker_gateway.cooldown import _cooldown_seconds_for_provider_error

    exc = SimpleNamespace(
        upstream_status=402,
        upstream_body="Payment required to access this resource",
    )
    assert _cooldown_seconds_for_provider_error(exc) == 3600.0


def test_half_open_admits_exactly_max_probes(tmp_breaker_path):
    """When half_open_max_probes=N, concurrent check() calls admit exactly N probes."""
    import threading
    # Test with max_probes=1: only 1 allowed.
    cb1 = CircuitBreaker(_cfg(tmp_breaker_path, consecutive_failures=1, cooldown_secs=0.02, half_open_max_probes=1))
    cb1.record_failure("p", "m")
    import time
    time.sleep(0.05)  # wait for cooldown
    results = []
    def try_check():
        results.append(cb1.check("p", "m"))
    threads = [threading.Thread(target=try_check) for _ in range(10)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    allowed = [d for d in results if d.allowed]
    assert len(allowed) == 1, f"Expected 1 allowed probe, got {len(allowed)}"
    # Test with max_probes=2: exactly 2 allowed.
    cb2 = CircuitBreaker(_cfg(tmp_breaker_path, consecutive_failures=1, cooldown_secs=0.02, half_open_max_probes=2))
    cb2.record_failure("p", "m")
    time.sleep(0.05)
    results2 = []
    def try_check2():
        results2.append(cb2.check("p", "m"))
    threads2 = [threading.Thread(target=try_check2) for _ in range(10)]
    for t in threads2:
        t.start()
    for t in threads2:
        t.join()
    allowed2 = [d for d in results2 if d.allowed]
    assert len(allowed2) == 2, f"Expected 2 allowed probes, got {len(allowed2)}"


def test_probe_success_resets_counter(tmp_breaker_path):
    """After a half-open probe records success, the breaker closes and counter resets."""
    cb = CircuitBreaker(_cfg(tmp_breaker_path, consecutive_failures=1, cooldown_secs=0.05, half_open_max_probes=2))
    cb.record_failure("p", "m")
    time.sleep(0.1)
    d = cb.check("p", "m")
    assert d.allowed and d.state == BreakerState.HALF_OPEN
    # Record success - should close the breaker and reset the probe counter.
    cb.record_success("p", "m")
    # Subsequent check should be allowed (closed).
    d2 = cb.check("p", "m")
    assert d2.allowed and d2.state == BreakerState.CLOSED


def test_probe_failure_reopens(tmp_breaker_path):
    cb = CircuitBreaker(_cfg(tmp_breaker_path, consecutive_failures=1, cooldown_secs=0.05))
    cb.record_failure("p", "m")
    time.sleep(0.1)
    d = cb.check("p", "m")
    assert d.allowed and d.state == BreakerState.HALF_OPEN
    # Record failure - should reopen the breaker.
    cb.record_failure("p", "m")
    d2 = cb.check("p", "m")
    assert not d2.allowed and d2.state == BreakerState.OPEN


def test_consecutive_failures_reader_tracks_count(tmp_breaker_path):
    """The escalation ladder needs the count *before* the new failure lands."""
    cb = CircuitBreaker(_cfg(tmp_breaker_path, consecutive_failures=10))
    assert cb.consecutive_failures("p", "m") == 0
    cb.record_failure("p", "m")
    assert cb.consecutive_failures("p", "m") == 1
    cb.record_failure("p", "m")
    assert cb.consecutive_failures("p", "m") == 2
    # Success resets it, so escalation does not outlive the outage.
    cb.record_success("p", "m")
    assert cb.consecutive_failures("p", "m") == 0


def test_consecutive_failures_reader_is_zero_when_disabled(tmp_breaker_path):
    cb = CircuitBreaker(BreakerConfig(enabled=False, path=tmp_breaker_path))
    assert cb.consecutive_failures("p", "m") == 0


def test_escalated_cooldown_is_stored_on_the_route_row(tmp_breaker_path):
    """A 3600s escalation must survive into the persisted breaker row, not be
    replaced by the 60s policy cooldown on the next check."""
    cb = CircuitBreaker(_cfg(tmp_breaker_path, consecutive_failures=1, cooldown_secs=60.0))
    cb.record_failure("p", "m", cooldown_secs=3600.0)
    d = cb.check("p", "m")
    assert not d.allowed and d.state == BreakerState.OPEN
    # Past the 60s policy window but inside the 3600s escalation, the route
    # must still be short-circuited.
    time.sleep(0.05)
    row = cb._read("p", "m")
    assert row is not None
    assert row["cooldown_secs"] == 3600.0

def test_payload_ceiling_is_none_until_first_evidence(tmp_breaker_path):
    cb = CircuitBreaker(_cfg(tmp_breaker_path, consecutive_failures=5))
    assert cb.payload_ceiling_bytes("p", "m") is None
    cb.record_accepted_payload("p", "m", 1024)
    assert cb.payload_ceiling_bytes("p", "m") == 1024


def test_record_accepted_payload_only_widens(tmp_breaker_path):
    """A later smaller success must not lower a ceiling proven by a larger one."""
    cb = CircuitBreaker(_cfg(tmp_breaker_path, consecutive_failures=5))
    cb.record_accepted_payload("p", "m", 100_000)
    cb.record_accepted_payload("p", "m", 50_000)
    assert cb.payload_ceiling_bytes("p", "m") == 100_000


def test_record_rejected_payload_only_narrows(tmp_breaker_path):
    """A later larger rejection must not raise a ceiling already lowered."""
    cb = CircuitBreaker(_cfg(tmp_breaker_path, consecutive_failures=5))
    cb.record_rejected_payload("p", "m", 100_000)
    # 1 KiB margin below 100_000 -> 98_976.
    first = cb.payload_ceiling_bytes("p", "m")
    assert first is not None and first < 100_000
    cb.record_rejected_payload("p", "m", 200_000)
    second = cb.payload_ceiling_bytes("p", "m")
    assert second == first


def test_rejected_payload_clamps_to_minimum_ceiling(tmp_breaker_path):
    """A 413 on a tiny body must not drive the ceiling to zero."""
    from tusker_gateway.circuit_breaker import MIN_PAYLOAD_CEILING_BYTES
    cb = CircuitBreaker(_cfg(tmp_breaker_path, consecutive_failures=5))
    cb.record_rejected_payload("p", "m", 64)
    assert cb.payload_ceiling_bytes("p", "m") == MIN_PAYLOAD_CEILING_BYTES


def test_accepted_and_rejected_evidence_together(tmp_breaker_path):
    """A success at 100k, then a 413 at 50k: ceiling moves to 50k - margin."""
    from tusker_gateway.circuit_breaker import (
        MIN_PAYLOAD_CEILING_BYTES,
        PAYLOAD_CEILING_MARGIN_BYTES,
    )
    cb = CircuitBreaker(_cfg(tmp_breaker_path, consecutive_failures=5))
    cb.record_accepted_payload("p", "m", 100_000)
    assert cb.payload_ceiling_bytes("p", "m") == 100_000
    cb.record_rejected_payload("p", "m", 50_000)
    expected = max(MIN_PAYLOAD_CEILING_BYTES, 50_000 - PAYLOAD_CEILING_MARGIN_BYTES)
    assert cb.payload_ceiling_bytes("p", "m") == expected
    # A later smaller success (3k) must not raise the lowered ceiling.
    cb.record_accepted_payload("p", "m", 3_000)
    assert cb.payload_ceiling_bytes("p", "m") == expected


def test_disabled_breaker_returns_none_for_ceiling(tmp_breaker_path):
    cb = CircuitBreaker(BreakerConfig(enabled=False, path=tmp_breaker_path))
    assert cb.payload_ceiling_bytes("p", "m") is None
    # No-op writes must not raise either.
    cb.record_accepted_payload("p", "m", 1024)
    cb.record_rejected_payload("p", "m", 1024)
    assert cb.payload_ceiling_bytes("p", "m") is None


class _CooldownTypeCursor:
    def __init__(self, rows=()):
        self._rows = list(rows)

    def fetchone(self):
        return self._rows[0] if self._rows else None

    def fetchall(self):
        return list(self._rows)


class _CooldownTypeConnection:
    """Just enough of ``DatabaseConnection`` to run ``_ensure_db``."""

    is_postgres = True
    degraded = False

    def __init__(self, cooldown_type: str):
        self.cooldown_type = cooldown_type
        self.statements: list[str] = []

    def execute(self, sql, parameters=()):
        text = " ".join(str(sql).split())
        self.statements.append(text)
        if "information_schema.columns" in text:
            if "column_name" in text and "data_type" not in text:
                # The column-name query: every column already exists, so no
                # ADD COLUMN migration fires in this stub.
                return _CooldownTypeCursor([
                    ("provider",), ("model",), ("state",),
                    ("consecutive_failures",), ("window_failures",),
                    ("window_total",), ("window_started_at",),
                    ("opened_at",), ("cooldown_secs",),
                    ("half_open_probe_inflight",), ("half_open_probes",),
                    ("half_open_successes",), ("half_open_failures",),
                    ("half_open_epoch",),
                ])
            # The data-type query: the cooldown column reports its type.
            return _CooldownTypeCursor([(self.cooldown_type,)])
        if "CREATE TABLE" in text.upper() or "ALTER TABLE" in text.upper():
            return _CooldownTypeCursor([])
        return _CooldownTypeCursor()

    def commit(self):  # pragma: no cover - parity with the real connection
        pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class _CooldownTypeDatabase:
    is_postgres = True

    def __init__(self, conn):
        self._conn = conn

    def connection(self):
        return self._conn


def _ensure_db_with_cooldown_type(cooldown_type: str):
    conn = _CooldownTypeConnection(cooldown_type)
    cb = CircuitBreaker.__new__(CircuitBreaker)
    cb._config = BreakerConfig(enabled=True, path="postgres://stub")
    cb._db = _CooldownTypeDatabase(conn)
    cb._ensure_db()
    return conn


def test_postgres_schema_widens_a_real_cooldown_secs_column():
    conn = _ensure_db_with_cooldown_type("real")

    alters = [s for s in conn.statements if s.startswith("ALTER TABLE")]
    assert alters, "a single-precision cooldown_secs column was never migrated"
    assert any(
        "ALTER COLUMN cooldown_secs TYPE double precision" in s and
        "USING cooldown_secs::double precision" in s
        for s in alters
    )


def test_postgres_schema_leaves_a_double_precision_cooldown_alone():
    conn = _ensure_db_with_cooldown_type("double precision")

    alters = [s for s in conn.statements if s.startswith("ALTER TABLE")]
    assert not any("cooldown_secs" in s for s in alters)


class _StoreFault(RuntimeError):
    """Stand-in for psycopg's FeatureNotSupported (SQLSTATE 0A000).

    ``cached plan must not change result type`` is raised when a plan cached
    on a long-lived pooled connection is invalidated by a column-type change
    on another connection, e.g. the epoch/cooldown widening migrations.
    """

    sqlstate = "0A000"


class _FailingDatabase:
    """A state database whose every connection raises a stale-plan fault."""

    is_postgres = True

    def connection(self):
        raise _StoreFault("cached plan must not change result type")


def _fail_store(cb) -> None:
    cb._db = _FailingDatabase()


def test_store_fault_fails_open_rather_than_failing_the_request(tmp_breaker_path):
    """A breaker-store fault must not terminate a client request.

    2026-12-14: a column-type migration on the ``breakers`` table invalidated
    cached plans on live pooled connections; ``check()`` raised
    ``cached plan must not change result type`` into the request path and two
    OMP turns ended with a 502 (req_b940c9e02c7a52cd).
    """
    cb = CircuitBreaker(_cfg(tmp_breaker_path, consecutive_failures=1))
    cb.record_failure("p", "m")
    # Even with the breaker OPEN and the store unreadable, the request runs:
    # the breaker is advisory, the pool's cooldown/capability filters still
    # apply and a closed breaker cannot be *worse* than no breaker at all.
    _fail_store(cb)

    decision = cb.check("p", "m")

    assert decision.allowed is True
    assert decision.reason == "breaker store unavailable"


def test_store_fault_never_raises_from_bookkeeping(tmp_breaker_path):
    """record_* / advisory reads degrade to their safe default.

    ``record_failure`` runs inside the failover handler's ``except`` block, so
    a store fault there replaced the real upstream error the caller was
    already reporting.
    """
    cb = CircuitBreaker(_cfg(tmp_breaker_path))
    _fail_store(cb)

    cb.record_failure("p", "m")
    cb.record_success("p", "m")
    cb.record_accepted_payload("p", "m", 1024)
    cb.record_rejected_payload("p", "m", 1024)

    assert cb.consecutive_failures("p", "m") == 0
    assert cb.payload_ceiling_bytes("p", "m") is None
    assert cb.is_active("p", "m") is False
    assert cb.snapshot() == {}


def test_store_fault_warning_is_rate_limited(caplog, tmp_breaker_path):
    cb = CircuitBreaker(_cfg(tmp_breaker_path))
    _fail_store(cb)

    with caplog.at_level(logging.WARNING, logger="tusker_gateway.circuit_breaker"):
        for _ in range(5):
            cb.check("p", "m")

    faults = [r for r in caplog.records if "breaker store" in r.getMessage()]
    assert len(faults) == 1


@pytest.mark.asyncio
async def test_pool_fallback_cancellation_releases_the_probe_lease(tmp_breaker_path):
    """A cancelled pool attempt must not strand the probe lease it took.

    ``_call_with_pool_fallback`` reserves a half-open probe slot before it
    dispatches. If the request task is cancelled while the attempt is in
    flight, the reservation is already committed in the store, and the
    route stays HALF_OPEN with its probe slot consumed - every later
    request is short-circuited with "half-open probe limit" until a process
    restart runs the startup recovery.
    """
    from unittest.mock import AsyncMock, MagicMock

    from tusker_gateway.endpoints import _call_with_pool_fallback

    cb = CircuitBreaker(_cfg(tmp_breaker_path))
    cb.record_failure("alibaba", "stream-model")
    time.sleep(0.05)

    pool_manager = MagicMock()
    pool_manager.fallback_pools.return_value = ()
    pool_manager.select.return_value = ("alibaba", "stream-model")

    upstream = MagicMock()
    started = asyncio.Event()

    async def _never_returns(*args, **kwargs):
        started.set()
        await asyncio.sleep(3600)

    upstream.chat = _never_returns

    task = asyncio.create_task(
        _call_with_pool_fallback(
            {"pools": {}},
            {
                "model": "hermes-code",
                "messages": [{"role": "user", "content": "hello"}],
                "stream": True,
            },
            upstream,
            breaker=cb,
            request=SimpleNamespace(app={"pool_manager": pool_manager}),
        )
    )
    await asyncio.wait_for(started.wait(), timeout=5)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    row = cb._read("alibaba", "stream-model")
    assert row is not None
    assert row["half_open_probe_inflight"] == 0, (
        "the cancelled attempt left a probe lease behind: "
        f"inflight={row['half_open_probe_inflight']} state={row['state']}"
    )
    assert row["half_open_probes"] == 0, (
        "the cancelled attempt consumed the route's probe slot: "
        f"probes={row['half_open_probes']}"
    )


@pytest.mark.asyncio
async def test_direct_route_reservation_survives_a_cancelled_dispatch(tmp_breaker_path):
    """The direct-route reservation happens outside the cancellable block.

    ``_call_with_pool_fallback`` reserves the probe slot for an explicit
    ``provider/model`` route *before* it enters the block that catches
    ``asyncio.CancelledError`` and releases the lease. A request cancelled
    in that window leaves the route HALF_OPEN with its probe slot
    consumed, and every later request is short-circuited with
    "half-open probe limit".
    """
    from unittest.mock import AsyncMock, MagicMock

    from tusker_gateway.endpoints import _call_with_pool_fallback

    cb = CircuitBreaker(_cfg(tmp_breaker_path))
    cb.record_failure("alibaba", "stream-model")
    time.sleep(0.05)

    upstream = MagicMock()
    upstream.chat = AsyncMock(side_effect=asyncio.CancelledError())

    with pytest.raises(asyncio.CancelledError):
        await _call_with_pool_fallback(
            {"pools": {}},
            {
                "model": "alibaba/stream-model",
                "messages": [{"role": "user", "content": "hello"}],
                "stream": True,
            },
            upstream,
            breaker=cb,
        )

    row = cb._read("alibaba", "stream-model")
    assert row is not None
    assert row["half_open_probe_inflight"] == 0, (
        "the cancelled direct-route dispatch left a probe lease behind: "
        f"inflight={row['half_open_probe_inflight']} state={row['state']}"
    )


def test_cache_scope_lookup_must_not_consume_a_probe_slot(tmp_breaker_path):
    """A read-only scope lookup must not take a probe lease.

    ``_select_cache_route_target`` resolves the route a semantic-cache
    namespace is keyed on. That lookup may never dispatch to the route, so
    reserving a half-open probe slot for it leaves the route holding a
    lease for a request that never happens - and the route stays wedged in
    half-open with its probe slot consumed.
    """
    from unittest.mock import MagicMock

    from tusker_gateway.endpoints import _select_cache_route_target

    cb = CircuitBreaker(_cfg(tmp_breaker_path, consecutive_failures=1, cooldown_secs=0.05))
    cb.record_failure("alibaba", "stream-model")
    # Let the cooldown expire so the next check admits a half-open probe
    # and reserves a lease for it.
    time.sleep(0.15)

    pool_manager = MagicMock()
    pool_manager.select.return_value = ("alibaba", "stream-model")
    request = MagicMock()
    request.app = {"pool_manager": pool_manager}

    target = _select_cache_route_target(
        {"pools": {}},
        {"model": "hermes-code", "messages": [{"role": "user", "content": "hi"}]},
        request,
        cb,
    )

    assert target == ("alibaba", "stream-model")

    row = cb._read("alibaba", "stream-model")
    assert row is not None
    assert row["half_open_probe_inflight"] == 0, (
        "the read-only scope lookup took a probe lease: "
        f"inflight={row['half_open_probe_inflight']}"
    )
    assert row["half_open_probes"] == 0, (
        "the read-only scope lookup consumed a probe slot: "
        f"probes={row['half_open_probes']}"
    )


def test_admitted_probe_carries_a_lease_expiry(tmp_breaker_path):
    """An admitted half-open probe must record when its lease expires.

    The lease expiry is what lets the breaker reclaim a probe that never
    completed. Without it the route holds its probe slot until a process
    restart runs the startup recovery.
    """
    cb = CircuitBreaker(_cfg(
        tmp_breaker_path,
        consecutive_failures=1,
        cooldown_secs=0.02,
        probe_lease_secs=900.0,
    ))
    cb.record_failure("p", "m")
    time.sleep(0.05)

    decision = cb.check("p", "m")
    assert decision.allowed and decision.state == BreakerState.HALF_OPEN

    row = cb._read("p", "m")
    assert row is not None
    assert row["half_open_probe_inflight"] == 1
    assert row["lease_expires_at"] is not None, (
        "the admitted probe recorded no lease expiry"
    )
    # The lease must outlive the probe's own completion, i.e. it is in
    # the future relative to now.
    assert float(row["lease_expires_at"]) > time.time()


def test_expired_probe_lease_is_reclaimed_and_a_fresh_probe_admitted(tmp_breaker_path):
    """A probe that never completed must not block the route forever.

    The abandoned lease holds inflight=1 and consumes the route's probe
    slot, so every later request is short-circuited with "half-open probe
    limit" until a process restart runs startup recovery. Once the lease
    TTL elapses the breaker must reclaim the slot and admit a fresh probe.
    """
    cb = CircuitBreaker(_cfg(
        tmp_breaker_path,
        consecutive_failures=1,
        cooldown_secs=0.02,
        probe_lease_secs=0.05,
    ))
    cb.record_failure("p", "m")
    time.sleep(0.05)

    first = cb.check("p", "m")
    assert first.allowed and first.state == BreakerState.HALF_OPEN

    # The probe is admitted and never completes: the lease is stranded.
    row = cb._read("p", "m")
    assert row is not None
    assert row["half_open_probe_inflight"] == 1

    # While the lease is live the route is still short-circuited.
    blocked = cb.check("p", "m")
    assert not blocked.allowed, (
        "the route admitted a second probe while the first lease was live"
    )
    assert blocked.reason == "half-open probe limit"

    # Once the TTL elapses the lease is abandoned and must be reclaimed.
    time.sleep(0.1)
    reclaimed = cb.check("p", "m")
    assert reclaimed.allowed, (
        "the expired probe lease was not reclaimed: "
        f"reason={reclaimed.reason}"
    )
    assert reclaimed.state == BreakerState.HALF_OPEN

    row = cb._read("p", "m")
    assert row is not None
    assert row["half_open_probe_inflight"] == 1, (
        "the reclaimed route did not take a fresh lease: "
        f"inflight={row['half_open_probe_inflight']}"
    )
    assert row["lease_expires_at"] is not None, (
        "the fresh probe recorded no lease expiry"
    )


def test_live_probe_lease_is_not_stolen_before_the_ttl(tmp_breaker_path):
    """A probe that is still running must not be reclaimed mid-flight.

    The TTL bounds how long a lease is honoured; it must exceed the
    longest possible attempt so a live probe is never taken away from
    under a running request.
    """
    cb = CircuitBreaker(_cfg(
        tmp_breaker_path,
        consecutive_failures=1,
        cooldown_secs=0.02,
        probe_lease_secs=900.0,
    ))
    cb.record_failure("p", "m")
    time.sleep(0.05)

    cb.check("p", "m")
    # A second check inside the TTL must not reclaim the live lease.
    blocked = cb.check("p", "m")
    assert not blocked.allowed
    assert blocked.reason == "half-open probe limit"

    row = cb._read("p", "m")
    assert row is not None
    assert row["half_open_probe_inflight"] == 1, (
        "the live probe's lease was stolen before the TTL elapsed: "
        f"inflight={row['half_open_probe_inflight']}"
    )


def test_release_probe_clears_the_lease_expiry(tmp_breaker_path):
    """Releasing a probe must clear the lease expiry with the lease."""
    cb = CircuitBreaker(_cfg(
        tmp_breaker_path,
        consecutive_failures=1,
        cooldown_secs=0.02,
    ))
    cb.record_failure("p", "m")
    time.sleep(0.05)
    cb.check("p", "m")

    row = cb._read("p", "m")
    assert row is not None
    assert row["lease_expires_at"] is not None

    cb.release_probe("p", "m")

    row = cb._read("p", "m")
    assert row is not None
    assert row["lease_expires_at"] is None, (
        "the released lease kept its expiry: "
        f"lease_expires_at={row['lease_expires_at']}"
    )
    assert row["half_open_probe_inflight"] == 0
    assert row["half_open_probes"] == 0


def test_probe_completion_clears_the_lease_expiry(tmp_breaker_path):
    """A completed probe must clear the lease expiry with the lease."""
    cb = CircuitBreaker(_cfg(
        tmp_breaker_path,
        consecutive_failures=1,
        cooldown_secs=0.02,
    ))
    cb.record_failure("p", "m")
    time.sleep(0.05)
    decision = cb.check("p", "m")
    assert decision.allowed

    cb.record_success(
        "p", "m", probe=True, half_open_epoch=decision.half_open_epoch
    )

    row = cb._read("p", "m")
    assert row is not None
    assert row["lease_expires_at"] is None, (
        "the completed probe kept its lease expiry: "
        f"lease_expires_at={row['lease_expires_at']}"
    )


def test_probe_lease_ttl_is_configurable_from_env():
    cfg = load_circuit_config_from_env(env={
        "TUSKER_CIRCUIT_ENABLED": "true",
        "TUSKER_CIRCUIT_PROBE_LEASE_SECS": "1200",
    })
    assert cfg.policy.probe_lease_secs == 1200


def test_legacy_lease_without_an_expiry_is_reclaimed(tmp_breaker_path):
    """A lease written before the TTL column existed must still self-heal.

    Rows created before the ``lease_expires_at`` column was added carry no
    expiry, so a reclaim that only looks at expired timestamps would never
    touch them. Those rows are exactly the ones stranded in production:
    their probe was abandoned before the TTL existed, so the lease must be
    reclaimed without an expiry to compare against.
    """
    cb = CircuitBreaker(_cfg(
        tmp_breaker_path,
        consecutive_failures=1,
        cooldown_secs=0.02,
    ))
    cb.record_failure("p", "m")
    time.sleep(0.05)
    cb.check("p", "m")

    # Simulate a row written by the pre-TTL code: the probe was abandoned
    # and the lease carries no expiry.
    cb._update("p", "m", lease_expires_at=None)
    row = cb._read("p", "m")
    assert row is not None
    assert row["half_open_probe_inflight"] == 1
    assert row["lease_expires_at"] is None

    # The route must be recoverable: the legacy lease is reclaimed and a
    # fresh probe admitted.
    decision = cb.check("p", "m")
    assert decision.allowed, (
        "the legacy lease without an expiry was never reclaimed: "
        f"reason={decision.reason}"
    )
    assert decision.state == BreakerState.HALF_OPEN

    row = cb._read("p", "m")
    assert row is not None
    assert row["lease_expires_at"] is not None, (
        "the reclaimed route did not take a fresh lease expiry"
    )
