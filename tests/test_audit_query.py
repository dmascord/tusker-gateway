"""Read-only audit query surface used by the unattended diagnostic agent.

The surface exists so an agent can see what the gateway recorded without
pod-log RBAC and without any write capability.  These tests pin the two
properties that matter: the query is read-only and window/filter bounded,
and a key holding only ``diagnostics:read`` cannot reach any other admin
route.
"""

from __future__ import annotations

import time

import pytest

from tusker_gateway.audit import AuditConfig, AuditLogger
from tusker_gateway.identity import _ROUTE_SCOPES, CallerIdentity


@pytest.fixture()
def audited_db(tmp_path):
    """An AuditLogger writing to a temp SQLite database."""
    db_path = str(tmp_path / "audit.db")
    config = AuditConfig(
        backend="database",
        database_path=db_path,
        retention_days=90,
        fail_closed=False,
        fsync=False,
    )
    logger = AuditLogger(config)
    assert config.database_enabled
    now = time.time()
    events = [
        {"event_type": "gateway.request", "status": 200, "model": "glm-5.3-flash",
         "pool": "code", "provider": "zai", "request_id": "req_ok"},
        {"event_type": "gateway.request", "status": 502, "model": "gpt-5.6-luna",
         "pool": "privacy", "provider": "apim", "request_id": "req_bad"},
        {"event_type": "tool.policy.evaluation", "status": 403,
         "request_id": "req_policy"},
    ]
    for event in events:
        # Space the writes out so created_at ordering is deterministic.
        logger.write_sync({**event, "timestamp": "2026-11-30T00:00:00Z"})
        time.sleep(0.01)
    return config, db_path, now


def test_query_returns_newest_first(audited_db):
    config, _db_path, _now = audited_db
    rows, _scan = AuditLogger.query_db(config, since_seconds=3600, limit=10)
    assert [r["payload"]["request_id"] for r in rows] == [
        "req_policy", "req_bad", "req_ok",
    ]
    assert rows[0]["sequence"] > rows[-1]["sequence"]


def test_query_filters_by_event_type(audited_db):
    config, _db_path, _now = audited_db
    rows, _scan = AuditLogger.query_db(
        config, event_type="gateway.request", since_seconds=3600, limit=10
    )
    assert {r["event_type"] for r in rows} == {"gateway.request"}
    assert len(rows) == 2


def test_query_filters_by_status_min(audited_db):
    config, _db_path, _now = audited_db
    rows, _scan = AuditLogger.query_db(
        config, event_type="gateway.request", since_seconds=3600,
        status_min=400, limit=10,
    )
    assert [r["payload"]["request_id"] for r in rows] == ["req_bad"]


def test_failed_only_selects_post_commit_failures(audited_db):
    """A status-200 event carrying a failure is a failure.

    ``status_min=400`` cannot see it: a provider failure that happens after
    the 200 is committed is stored with ``status: 200`` and a populated
    ``failure_class``.  On the live gateway that hid roughly half of all
    provider failures from the query the diagnostic agent is told to run.
    """
    config, _db_path, _now = audited_db
    logger = AuditLogger(config)
    logger.write_sync({
        "event_type": "gateway.request",
        "status": 200,
        "request_id": "req_post_commit",
        "provider": "openrouter",
        "failure_class": "rate_limit_exceeded",
        "error_detail": "upstream 429 after the response was committed",
    })

    rows, _scan = AuditLogger.query_db(
        config, event_type="gateway.request", since_seconds=3600,
        limit=10, failed_only=True,
    )
    ids = [r["payload"]["request_id"] for r in rows]
    # The clean 200 is excluded; the committed-200 failure and the real 502
    # are both returned.
    assert ids == ["req_post_commit", "req_bad"], ids


def test_failed_only_still_honours_status_min(audited_db):
    """The filters combine: both must match."""
    config, _db_path, _now = audited_db
    logger = AuditLogger(config)
    logger.write_sync({
        "event_type": "gateway.request",
        "status": 200,
        "request_id": "req_post_commit",
        "failure_class": "rate_limit_exceeded",
    })

    rows, _scan = AuditLogger.query_db(
        config, event_type="gateway.request", since_seconds=3600,
        limit=10, failed_only=True, status_min=400,
    )
    assert [r["payload"]["request_id"] for r in rows] == ["req_bad"]


def test_failed_only_treats_a_stream_error_as_a_failure(audited_db):
    """A post-commit stream failure is recorded on a 200 too."""
    config, _db_path, _now = audited_db
    logger = AuditLogger(config)
    logger.write_sync({
        "event_type": "gateway.request",
        "status": 200,
        "request_id": "req_stream_died",
        "stream_error": "provider_stream_closed",
        "stream_error_code": "provider_stream_closed",
    })

    rows, _scan = AuditLogger.query_db(
        config, event_type="gateway.request", since_seconds=3600,
        limit=10, failed_only=True,
    )
    ids = [r["payload"]["request_id"] for r in rows]
    assert "req_stream_died" in ids, ids
    assert "req_ok" not in ids, ids


def test_failure_class_filter_selects_one_class(audited_db):
    """An operator can ask for one fault class across statuses."""
    config, _db_path, _now = audited_db
    logger = AuditLogger(config)
    for request_id, status, failure_class in (
        ("req_timeout_a", 504, "provider_timeout"),
        ("req_timeout_b", 200, "provider_timeout"),
        ("req_rate_limit", 429, "rate_limit_exceeded"),
    ):
        logger.write_sync({
            "event_type": "gateway.request",
            "status": status,
            "request_id": request_id,
            "failure_class": failure_class,
        })

    rows, _scan = AuditLogger.query_db(
        config, event_type="gateway.request", since_seconds=3600,
        limit=10, failure_class="provider_timeout",
    )
    ids = {r["payload"]["request_id"] for r in rows}
    # The status-200 timeout is selected: the class filter is not a status
    # filter in disguise.
    assert ids == {"req_timeout_a", "req_timeout_b"}, ids


def test_failure_class_filter_with_no_match_returns_empty(audited_db):
    config, _db_path, _now = audited_db
    rows, scan = AuditLogger.query_db(
        config, event_type="gateway.request", since_seconds=3600,
        limit=10, failure_class="no_such_class",
    )
    assert rows == []
    assert scan["window_exhausted"] is True
    assert scan["matched"] == 0


def test_filtered_query_does_not_append_to_the_chain(audited_db):
    """New filters must stay read-only like the ones they sit beside."""
    config, _db_path, _now = audited_db
    before = AuditLogger.verify_db(config)
    AuditLogger.query_db(
        config, event_type="gateway.request", since_seconds=3600,
        limit=50, failed_only=True, failure_class="rate_limit_exceeded",
    )
    after = AuditLogger.verify_db(config)
    assert before == after == (True, 3)


def test_query_honours_limit(audited_db):
    config, _db_path, _now = audited_db
    rows, _scan = AuditLogger.query_db(config, since_seconds=3600, limit=2)
    assert len(rows) == 2
    # The limit keeps the newest rows, not the oldest.
    assert rows[0]["payload"]["request_id"] == "req_policy"


def test_query_excludes_events_outside_the_window(audited_db):
    config, _db_path, _now = audited_db
    rows, _scan = AuditLogger.query_db(config, since_seconds=0.001, limit=10)
    assert rows == []


def test_query_does_not_append_to_the_chain(audited_db):
    """A read must not extend or rewrite the integrity chain."""
    config, _db_path, _now = audited_db
    before = AuditLogger.verify_db(config)
    AuditLogger.query_db(config, since_seconds=3600, limit=50)
    after = AuditLogger.verify_db(config)
    assert before == after == (True, 3)


def test_audit_route_requires_the_diagnostics_scope():
    """The audit route is gated on ``diagnostics:read``, not ``admin:read``."""
    required = _ROUTE_SCOPES.get(("GET", "/admin/audit/events"))
    assert required == "diagnostics:read"

    diagnostics_only = CallerIdentity.from_raw(
        "a" * 64,
        {
            "principal": "sillage-agent",
            "tenant": "operations",
            "scopes": ["diagnostics:read"],
        },
    )
    assert diagnostics_only.allows_scope("diagnostics:read")
    assert not diagnostics_only.allows_scope("admin:read")
    assert not diagnostics_only.allows_scope("admin:write")


def test_diagnostics_scope_does_not_unlock_other_admin_routes():
    """A diagnostics-only key must not satisfy any other admin route scope."""
    required_scopes = {
        path: scope for (method, path), scope in _ROUTE_SCOPES.items()
        if path.startswith("/admin/") and method == "GET"
    }
    assert required_scopes["/admin/keys"] == "admin:read"
    assert required_scopes["/admin/providers"] == "admin:read"

    diagnostics_only = CallerIdentity.from_raw(
        "b" * 64,
        {
            "principal": "sillage-agent",
            "tenant": "operations",
            "scopes": ["diagnostics:read"],
        },
    )
    for path, scope in required_scopes.items():
        if path == "/admin/audit/events":
            continue
        assert not diagnostics_only.allows_scope(scope), path


def test_status_filter_is_not_hidden_by_newer_successes(audited_db):
    """A failure older than the limit window must still be found.

    Filtering by status happens after JSON decoding, so the query has to look
    back further than the caller's limit before it starts dropping rows.
    """
    config, _db_path, _now = audited_db
    logger = AuditLogger(config)
    # 40 successes newer than one failure.
    for index in range(40):
        logger.write_sync({
            "event_type": "gateway.request",
            "status": 200,
            "request_id": f"req_ok_{index}",
        })
        time.sleep(0.001)
    rows, _scan = AuditLogger.query_db(
        config, event_type="gateway.request", since_seconds=3600,
        limit=5, status_min=400,
    )
    assert [r["payload"]["request_id"] for r in rows] == ["req_bad"]


def test_scan_reaches_past_more_than_one_page_of_newer_successes(audited_db):
    """An older failure must be found even behind thousands of successes.

    The status filter runs in Python over decoded payloads, so the scan has
    to page backwards through the window.  A single ``LIMIT`` over the
    newest rows hid every failure older than the most recent batch: on the
    live gateway the newest 1,000 request rows covered only about an hour,
    so a query claiming a 24-hour window silently returned only recent
    failures -- and a burst that had definitely happened vanished from the
    result as traffic moved on.
    """
    config, _db_path, _now = audited_db
    logger = AuditLogger(config)
    # More successes than one internal page (1_000), all newer than the
    # failure the fixture already wrote.
    for index in range(1_050):
        logger.write_sync({
            "event_type": "gateway.request",
            "status": 200,
            "request_id": f"req_bulk_{index}",
            "pool": "code",
        })

    rows, scan = AuditLogger.query_db(
        config, event_type="gateway.request", since_seconds=3600,
        limit=10, status_min=400,
    )
    assert [r["payload"]["request_id"] for r in rows] == ["req_bad"]
    # The scan had to walk past the whole success burst to find it.
    assert scan["scanned"] > 1_000


def test_scan_reports_truncation_when_it_stops_early(audited_db):
    """A caller must be able to tell a partial scan from a complete one."""
    config, _db_path, _now = audited_db
    rows, scan = AuditLogger.query_db(
        config, event_type="gateway.request", since_seconds=3600, limit=1,
    )
    assert len(rows) == 1
    # Rows remain unscanned inside the window, so this is a partial view.
    assert scan["truncated"] is True
    assert scan["window_exhausted"] is False
    assert scan["oldest_scanned_at"] is not None


def test_scan_reports_complete_window_when_it_drains_it(audited_db):
    """A limit larger than the window yields a complete, untruncated scan."""
    config, _db_path, _now = audited_db
    rows, scan = AuditLogger.query_db(
        config, event_type="gateway.request", since_seconds=3600, limit=1_000,
    )
    assert len(rows) == 2  # two gateway.request events in the fixture
    assert scan["truncated"] is False
    assert scan["window_exhausted"] is True
    assert scan["matched"] == 2


def test_audit_route_is_registered_exactly_once(monkeypatch, tmp_path):
    """The route must not be registered in two places.

    ``app.py`` registers the admin read routes unconditionally, and the
    config-runtime startup path calls ``register_admin_config_routes`` again.
    A route added to both would be registered twice once config runtime is
    enabled, which aiohttp resolves by first match — an ambiguous route that
    silently diverges from the intended handler.
    """
    monkeypatch.setenv("API_KEYS", "factory-route-test-key")
    monkeypatch.setenv("TUSKER_STATE_DATABASE_URL", f"sqlite:///{tmp_path}/state.db")
    monkeypatch.setenv("TUSKER_CONFIG_DATABASE_ENABLED", "0")

    from tusker_gateway.admin import register_admin_config_routes
    from tusker_gateway.app import create_app

    app = create_app()
    register_admin_config_routes(app)

    paths = [
        resource.canonical
        for resource in app.router.resources()
        if getattr(resource, "canonical", "") == "/admin/audit/events"
    ]
    assert len(paths) == 1, paths
