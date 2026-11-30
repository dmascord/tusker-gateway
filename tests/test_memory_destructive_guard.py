"""Regression tests for the memory proxy's destructive-delete guard.

Hindsight's ``DELETE /v1/default/banks/{bank}/memories`` clears EVERY memory
unit in the bank, ``DELETE .../observations`` clears every derived observation,
and ``DELETE /v1/default/banks/{bank}`` deletes the bank. All three are hard
deletes with no undo endpoint. The gateway proxies the whole
``/v1/default/banks/{bank}/{tail}`` shape straight through, so without a guard
a single call wipes the bank by accident.

The guard requires ``?confirm=clear-bank`` for a bank-wide delete and offers
``?dry_run=1`` to report the blast radius. There is no per-memory DELETE
upstream at all, so the reversible single-memory PATCH is not gated.
"""
from __future__ import annotations

import json

import pytest
from aiohttp import web

from tusker_gateway.identity import (
    IdentityStore,
    fingerprint_api_key,
    load_identity_config_from_env,
)
from tusker_gateway.memory import hindsight_compat_handler, memory_handler


def _auth_middleware(store: IdentityStore):
    @web.middleware
    async def middleware(request: web.Request, handler):
        from tusker_gateway.identity import extract_api_key

        token = extract_api_key(request)
        identity = store.resolve(token)
        request["identity"] = identity
        return await handler(request)

    return middleware


async def _client(app: web.Application):
    from aiohttp.test_utils import TestClient, TestServer

    client = TestClient(TestServer(app))
    await client.start_server()
    return client


class _Response:
    status = 200
    headers = {"Content-Type": "application/json"}

    def __init__(self, payload: bytes = b'{"deleted_count": 0}'):
        self._payload = payload

    async def read(self) -> bytes:
        return self._payload

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc_info):
        return False


def _memory_app(api_key: str, calls: list, list_payload: bytes = b'{"total": 42, "items": []}'):
    cfg = load_identity_config_from_env({
        "TUSKER_IDENTITIES_JSON": json.dumps({
            fingerprint_api_key(api_key): {
                "principal": "svc-memory-guard",
                "tenant": "engineering",
                "scopes": ["memory:read", "memory:write"],
                "allowed_memory_banks": ["shared-code"],
            }
        })
    })

    class Session:
        def request(self, method, url, **kwargs):
            calls.append((method, url, kwargs))
            if url.endswith("/memories/list"):
                return _Response(list_payload)
            return _Response()

    app = web.Application()
    app["config"] = {"api_keys": [api_key]}
    app.middlewares.append(_auth_middleware(IdentityStore(cfg)))
    app["http_session"] = Session()
    app.router.add_route("*", "/v1/default/banks/{bank}/{tail:.*}", hindsight_compat_handler)
    app.router.add_route("*", "/v1/default/banks/{bank}", hindsight_compat_handler)
    app.router.add_delete("/v1/memory/memories", memory_handler)
    app.router.add_delete("/v1/memory/bank", memory_handler)
    return app


@pytest.mark.asyncio
async def test_bank_wide_clear_is_refused_without_confirmation():
    api_key = "sk-memory-clear-refuse"
    calls: list = []
    app = _memory_app(api_key, calls)
    client = await _client(app)
    try:
        response = await client.delete(
            "/v1/default/banks/shared-code/memories",
            headers={"Authorization": f"Bearer {api_key}"},
        )
        assert response.status == 409
        body = await response.json()
        assert body["error"]["code"] == "destructive_operation_requires_confirmation"
        assert "confirm=clear-bank" in body["error"]["message"]
        # Nothing was forwarded upstream: the bank was never touched.
        assert calls == []
    finally:
        await client.close()


@pytest.mark.asyncio
async def test_bank_wide_clear_proceeds_with_explicit_confirmation():
    api_key = "sk-memory-clear-confirm"
    calls: list = []
    app = _memory_app(api_key, calls)
    client = await _client(app)
    try:
        response = await client.delete(
            "/v1/default/banks/shared-code/memories?confirm=clear-bank",
            headers={"Authorization": f"Bearer {api_key}"},
        )
        assert response.status == 200
        assert len(calls) == 1
        method, url, kwargs = calls[0]
        assert method == "DELETE"
        assert url == (
            "http://hindsight.hindsight.svc.cluster.local:8888"
            "/v1/default/banks/shared-code/memories"
        )
        # The confirm/dry_run control parameters must not leak upstream.
        assert "confirm" not in url and "dry_run" not in url
    finally:
        await client.close()


@pytest.mark.asyncio
async def test_bank_wide_clear_dry_run_reports_without_deleting():
    api_key = "sk-memory-clear-dryrun"
    calls: list = []
    app = _memory_app(api_key, calls)
    client = await _client(app)
    try:
        response = await client.delete(
            "/v1/default/banks/shared-code/memories?dry_run=1",
            headers={"Authorization": f"Bearer {api_key}"},
        )
        assert response.status == 200
        body = await response.json()
        assert body["dry_run"] is True
        assert body["bank"] == "shared-code"
        assert body["memory_units"] == 42
        # Only the listing call was made; no delete was forwarded.
        assert [c[0] for c in calls] == ["GET"]
        assert calls[0][1].endswith("/v1/default/banks/shared-code/memories/list")
    finally:
        await client.close()


@pytest.mark.asyncio
async def test_deleting_the_bank_itself_also_requires_confirmation():
    api_key = "sk-memory-bank-delete"
    calls: list = []
    app = _memory_app(api_key, calls)
    client = await _client(app)
    try:
        response = await client.delete(
            "/v1/memory/bank?bank=shared-code",
            headers={"Authorization": f"Bearer {api_key}"},
        )
        assert response.status == 409
        body = await response.json()
        assert body["error"]["code"] == "destructive_operation_requires_confirmation"
        assert calls == []
    finally:
        await client.close()

@pytest.mark.asyncio
async def test_observations_clear_is_also_gated():
    """DELETE .../observations clears every derived observation bank-wide."""
    api_key = "sk-memory-observations-clear"
    calls: list = []
    app = _memory_app(api_key, calls)
    client = await _client(app)
    try:
        response = await client.delete(
            "/v1/default/banks/shared-code/observations",
            headers={"Authorization": f"Bearer {api_key}"},
        )
        assert response.status == 409
        assert calls == []
    finally:
        await client.close()


@pytest.mark.asyncio
async def test_observations_clear_proceeds_with_confirmation():
    api_key = "sk-memory-observations-confirmed"
    calls: list = []
    app = _memory_app(api_key, calls)
    client = await _client(app)
    try:
        response = await client.delete(
            "/v1/default/banks/shared-code/observations?confirm=clear-bank",
            headers={"Authorization": f"Bearer {api_key}"},
        )
        assert response.status == 200
        assert calls[0][0] == "DELETE"
        # The confirm/dry_run controls must not be forwarded upstream.
        assert "confirm" not in calls[0][1].split("?", 1)[1] if "?" in calls[0][1] else True
    finally:
        await client.close()


@pytest.mark.asyncio
async def test_per_memory_soft_retire_is_not_gated():
    """PATCH {state:invalidated} soft-retires one memory; it must pass through.

    Hindsight has no per-memory DELETE upstream (verified 2026-11-30:
    /memories/{id} answers GET and PATCH only; DELETE answers 405), so the
    supported way to remove one memory is the reversible PATCH.
    """
    api_key = "sk-memory-soft-retire"
    calls: list = []
    app = _memory_app(api_key, calls)
    client = await _client(app)
    try:
        response = await client.patch(
            "/v1/default/banks/shared-code/memories/9a728478-bf4",
            headers={"Authorization": f"Bearer {api_key}"},
            json={"state": "invalidated", "reason": "superseded"},
        )
        assert response.status == 200
        method, url, kwargs = calls[0]
        assert method == "PATCH"
        assert url.endswith("/v1/default/banks/shared-code/memories/9a728478-bf4")
        assert kwargs["json"] == {"state": "invalidated", "reason": "superseded"}
    finally:
        await client.close()




@pytest.mark.asyncio
async def test_reads_are_unaffected_by_the_guard():
    api_key = "sk-memory-read-ok"
    calls: list = []
    app = _memory_app(api_key, calls)
    client = await _client(app)
    try:
        response = await client.post(
            "/v1/default/banks/shared-code/memories/recall",
            headers={"Authorization": f"Bearer {api_key}"},
            json={"query": "shared bank"},
        )
        assert response.status == 200
        assert calls[0][0] == "POST"
    finally:
        await client.close()
