"""The worker must accept the large payloads the gateway forwards to it.

A real 291K-token code-pool turn was rejected by every CLI worker candidate
with ``400 {"error": "invalid json"}``. aiohttp's default
``client_max_size`` is 1 MiB; a long tool history exceeds that, and the
worker's body-parse handler reported every such rejection as malformed JSON.
The gateway then burned all fallback candidates on a request no CLI adapter
ever saw.

These tests drive the real worker app with an oversized body.
"""

from __future__ import annotations

import pytest
from aiohttp.test_utils import TestClient, TestServer

from tusker_gateway import worker as worker_module


@pytest.mark.asyncio
async def test_worker_accepts_payloads_above_the_aiohttp_default(monkeypatch):
    """A body over 1 MiB reaches the adapter instead of being rejected."""
    seen: dict = {}

    class _StubAdapter:
        async def chat(self, **kwargs):
            seen["messages_count"] = len(kwargs["messages"])
            return {"choices": [], "usage": {}}

    from tusker_gateway.provider_adapters import provider_adapters

    monkeypatch.setattr(provider_adapters, "_adapters",
                        {"opencode-cli": _StubAdapter()})

    client = TestClient(TestServer(worker_module.create_app()))
    await client.start_server()
    try:
        # 1.5 MiB of message text: over aiohttp's 1 MiB default, under the
        # worker's configured limit.
        payload = {
            "provider": "opencode-cli",
            "model": "test-model",
            "messages": [{"role": "user", "content": "x" * (1_500 * 1024)}],
        }
        resp = await client.post("/worker/chat", json=payload)
        assert resp.status == 200, await resp.text()
        assert seen["messages_count"] == 1
    finally:
        await client.close()


@pytest.mark.asyncio
async def test_worker_reports_oversized_body_as_413_not_invalid_json(monkeypatch):
    """A body over the configured limit is rejected with an honest status."""
    # The setting is expressed in MiB; pin it to 1 MiB so a 2 MiB body is
    # over the limit without depending on the default.
    monkeypatch.setenv("TUSKER_WORKER_MAX_BODY_MIB", "1")

    client = TestClient(TestServer(worker_module.create_app()))
    await client.start_server()
    try:
        payload = {
            "provider": "opencode-cli",
            "model": "test-model",
            "messages": [{"role": "user", "content": "x" * (2 * 1024 * 1024)}],
        }
        resp = await client.post("/worker/chat", json=payload)
        assert resp.status == 413, await resp.text()
        body = await resp.json()
        assert body["error"] == "request body too large"
        assert body["limit_bytes"] == 1024 * 1024
    finally:
        await client.close()
