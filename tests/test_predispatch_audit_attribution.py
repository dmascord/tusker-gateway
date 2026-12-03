"""Pre-dispatch rejections must be attributable in the audit chain.

The cooldown gate records its own reason (``failure_class`` /
``error_detail``), but the rate-limit and budget pre-flight rejections did
not: their audit events carried only a bare status, so an operator reading
the audit chain could not tell a rate-limit refusal from a budget refusal
from any other pre-dispatch guard.  A burst of 429s in the audit chain was
therefore unattributable without reading the deployment environment.

These tests drive the real endpoint and assert the audit event says why the
request was refused.
"""

from __future__ import annotations

import json
import os

import aiohttp
import pytest
import pytest_asyncio
from aiohttp.test_utils import TestClient, TestServer

from tusker_gateway.audit import AuditConfig, AuditLogger, attach_audit_middleware
from tusker_gateway.budget import _key_fingerprint

API_KEY = "sk-predispatch-test"
# 10k characters is ~2500 estimated tokens, well over the 1000-token daily
# cap below, so the budget check refuses before any provider is contacted.
OVER_CAP_MESSAGE = "x" * 10_000


@pytest_asyncio.fixture
async def audited_client(tmp_path):
    """Build apps whose audit chains write to JSONL files we can read back.

    The rate limiter and the budget tracker are configured independently so a
    test can enable only the guard it exercises: the chat handler runs the
    rate-limit check first (it is the cheaper check), so a budget refusal is
    only reachable with the limiter disabled.
    """
    from tusker_gateway.app import create_app

    started: list[tuple] = []

    async def _start(*, rate_limit: bool, budget: bool):
        os.environ["API_KEYS"] = API_KEY
        os.environ["TUSKER_RATELIMIT_ENABLED"] = "true" if rate_limit else "false"
        os.environ["TUSKER_RATELIMIT_PATH"] = str(tmp_path / "ratelimit.db")
        os.environ["TUSKER_RATELIMIT_JSON"] = json.dumps({
            # No burst and a rate that cannot refill within the test, so the
            # request is refused before dispatch.
            _key_fingerprint(API_KEY): {"rate_per_sec": 0.0001, "burst": 0}
        })
        os.environ["TUSKER_BUDGETS_ENABLED"] = "true" if budget else "false"
        os.environ["TUSKER_BUDGETS_PATH"] = str(tmp_path / "budget.db")
        os.environ["TUSKER_BUDGETS_JSON"] = json.dumps({
            _key_fingerprint(API_KEY): {"daily_tokens": 1000}
        })

        app = create_app()
        app.on_startup.clear()
        app["config"] = dict(app["config"])
        app["config"]["api_keys"] = [API_KEY]
        app["http_session"] = aiohttp.ClientSession(
            timeout=aiohttp.ClientTimeout(total=10)
        )

        audit_path = tmp_path / f"audit-{rate_limit}-{budget}.jsonl"
        audit = AuditLogger(
            AuditConfig(path=str(audit_path), hmac_key="test", fsync=False)
        )
        app["audit"] = audit
        attach_audit_middleware(app, audit)

        client = TestClient(TestServer(app))
        await client.start_server()
        started.append((client, app))
        return client, audit_path

    yield _start

    for client, app in started:
        await client.close()
        await app["http_session"].close()


def _records(path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _refusals(path) -> list[dict]:
    return [record for record in _records(path) if record.get("status") == 429]


@pytest.mark.asyncio
async def test_rate_limited_request_records_its_reason_in_the_audit_chain(
    audited_client,
):
    """A rate-limited request must say it was rate limited."""
    client, audit_path = await audited_client(rate_limit=True, budget=False)

    resp = await client.post(
        "/v1/chat/completions",
        json={"model": "hermes-code", "messages": [{"role": "user", "content": "hi"}]},
        headers={"Authorization": f"Bearer {API_KEY}"},
    )
    assert resp.status == 429, await resp.text()

    refused = _refusals(audit_path)
    assert refused, "no 429 audit event was recorded"
    record = refused[-1]
    assert record.get("failure_class") == "ratelimit_blocked", record
    assert record.get("error_detail"), record

@pytest.mark.asyncio
async def test_audit_records_resolved_session_fingerprint(audited_client):
    client, audit_path = await audited_client(rate_limit=True, budget=False)
    session_id = "sillage-conversation-123"
    resp = await client.post(
        "/v1/chat/completions",
        json={
            "model": "hermes-code",
            "messages": [{"role": "user", "content": "hi"}],
            "session_id": session_id,
        },
        headers={"Authorization": f"Bearer {API_KEY}"},
    )
    assert resp.status == 429, await resp.text()
    refused = _refusals(audit_path)
    assert refused
    assert len(refused[-1].get("session_fingerprint", "")) == 64


@pytest.mark.asyncio
async def test_budget_blocked_request_records_its_reason_in_the_audit_chain(
    audited_client,
):
    """A budget-refused request must say it was a budget refusal."""
    client, audit_path = await audited_client(rate_limit=False, budget=True)

    resp = await client.post(
        "/v1/chat/completions",
        json={
            "model": "hermes-code",
            "messages": [{"role": "user", "content": OVER_CAP_MESSAGE}],
        },
        headers={"Authorization": f"Bearer {API_KEY}"},
    )
    assert resp.status == 429, await resp.text()
    body = await resp.json()
    assert body["error"]["code"] == "budget_exceeded"

    refused = _refusals(audit_path)
    assert refused, "no 429 audit event was recorded"
    record = refused[-1]
    assert record.get("failure_class") == "budget_blocked", record
    assert record.get("error_detail"), record


@pytest.mark.asyncio
async def test_pre_dispatch_rejections_are_distinguishable(audited_client):
    """A budget refusal must not be reported as a rate-limit refusal."""
    client, audit_path = await audited_client(rate_limit=False, budget=True)

    resp = await client.post(
        "/v1/chat/completions",
        json={
            "model": "hermes-code",
            "messages": [{"role": "user", "content": OVER_CAP_MESSAGE}],
        },
        headers={"Authorization": f"Bearer {API_KEY}"},
    )
    assert resp.status == 429

    classes = {record.get("failure_class") for record in _refusals(audit_path)}
    assert classes == {"budget_blocked"}, classes
