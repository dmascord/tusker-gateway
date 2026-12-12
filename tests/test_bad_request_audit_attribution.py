"""A client-side 400 must say why in the audit chain.

``chat_completions_handler`` catches ``(BadRequestError,
PayloadTooLargeError)`` separately from its generic provider-failure path,
and that branch never called ``set_access_log_context``.  The generic path
does, so the same class of rejection was attributable in one handler and
bare in the other: an operator reading the audit chain saw a status with no
``failure_class`` and no ``error_detail`` for a request that never reached a
provider.

These tests drive the real endpoint and assert the audit event records the
client-error class.
"""

from __future__ import annotations

import json
import os

import aiohttp
import pytest
import pytest_asyncio
from aiohttp.test_utils import TestClient, TestServer

from tusker_gateway.audit import AuditConfig, AuditLogger, attach_audit_middleware

API_KEY = "sk-badrequest-test"


@pytest_asyncio.fixture
async def audited_client(tmp_path):
    """An app whose audit chain writes to a JSONL file we can read back."""
    from tusker_gateway.app import create_app

    os.environ["API_KEYS"] = API_KEY
    os.environ["TUSKER_RATELIMIT_ENABLED"] = "false"
    os.environ["TUSKER_BUDGETS_ENABLED"] = "false"

    app = create_app()
    app.on_startup.clear()
    app["config"] = dict(app["config"])
    app["config"]["api_keys"] = [API_KEY]
    app["http_session"] = aiohttp.ClientSession(
        timeout=aiohttp.ClientTimeout(total=10)
    )

    audit_path = tmp_path / "audit-bad-request.jsonl"
    audit = AuditLogger(AuditConfig(path=str(audit_path), hmac_key="test", fsync=False))
    app["audit"] = audit
    attach_audit_middleware(app, audit)

    client = TestClient(TestServer(app))
    await client.start_server()
    try:
        yield client, audit_path
    finally:
        await client.close()
        await app["http_session"].close()


def _records(path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


@pytest.mark.asyncio
async def test_invalid_stream_type_is_attributed_in_the_audit_chain(audited_client):
    """A body rejected by validation records its class, not just a status."""
    client, audit_path = audited_client

    resp = await client.post(
        "/v1/chat/completions",
        json={
            "model": "hermes-code",
            "messages": [{"role": "user", "content": "hi"}],
            "stream": "yes",
        },
        headers={"Authorization": f"Bearer {API_KEY}"},
    )
    assert resp.status == 400, await resp.text()
    payload = await resp.json()
    assert payload["error"]["code"] == "invalid_stream"

    records = [r for r in _records(audit_path) if r.get("status") == 400]
    assert records, "no 400 audit event was recorded"
    record = records[-1]
    assert record.get("failure_class") == "invalid_stream", record
    assert record.get("error_detail"), record


@pytest.mark.asyncio
async def test_malformed_json_body_is_attributed_in_the_audit_chain(audited_client):
    """The parse failure itself is a client error with a recorded class."""
    client, audit_path = audited_client

    resp = await client.post(
        "/v1/chat/completions",
        data=b'{"model": "hermes-code",',
        headers={
            "Authorization": f"Bearer {API_KEY}",
            "Content-Type": "application/json",
        },
    )
    assert resp.status == 400, await resp.text()

    records = [r for r in _records(audit_path) if r.get("status") == 400]
    assert records, "no 400 audit event was recorded"
    record = records[-1]
    assert record.get("failure_class"), record
    assert record.get("error_detail"), record
