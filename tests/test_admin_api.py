"""Deterministic coverage for the read-only admin API."""
from __future__ import annotations

import json

import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from tusker_gateway.admin import (
    admin_audit_events,
    admin_breakers,
    admin_catalog,
    admin_claude_auth_status,
    admin_cooldowns,
    admin_diagnostics,
    admin_keys,
    admin_login,
    admin_logout,
    admin_page,
    admin_pools,
    admin_providers,
    admin_session,
    admin_usage,
    attach_admin_access_middleware,
    register_admin_config_routes,
)
from tusker_gateway.admin import SessionManager, _login_limiter
from tusker_gateway.auth import AuthMiddleware
from tusker_gateway.config import DEFAULT_PROVIDER_REGISTRY
from tusker_gateway.errors import GatewayError, openai_error
from tusker_gateway.identity import (
    IdentityStore,
    attach_authorization_middleware,
    fingerprint_api_key,
    load_identity_config_from_env,
)


def _auth_middleware(store: IdentityStore | None = None):
    auth = AuthMiddleware(store)

    @web.middleware
    async def middleware(request, handler):
        if request.path == "/admin" or request.path.startswith("/admin/"):
            return await handler(request)
        try:
            await auth.verify(request)
        except GatewayError as exc:
            return web.json_response(
                openai_error(exc.message, code=exc.code, error_type=exc.error_type),
                status=exc.status,
            )
        return await handler(request)

    return middleware


_ADMIN_IDENTITY_KEY = "sk-admin-test"


def _admin_identities(scopes=None):
    fingerprint = fingerprint_api_key(_ADMIN_IDENTITY_KEY)
    return load_identity_config_from_env({
        "TUSKER_IDENTITIES_JSON": json.dumps({
            fingerprint: {
                "principal": "admin-test",
                "tenant": "operations",
                "scopes": scopes or ["admin:read"],
            }
        })
    })


_ADMIN_WRITE_IDENTITY_KEY = "sk-admin-write"


def _admin_write_identities():
    fingerprint = fingerprint_api_key(_ADMIN_WRITE_IDENTITY_KEY)
    return load_identity_config_from_env({
        "TUSKER_IDENTITIES_JSON": json.dumps({
            fingerprint: {
                "principal": "admin-write",
                "tenant": "operations",
                "scopes": ["admin:read", "admin:write"],
            }
        })
    })


async def _client(app: web.Application) -> TestClient:
    client = TestClient(TestServer(app))
    await client.start_server()
    return client


def _admin_app(api_key: str, identities=None):
    app = web.Application()
    app["config"] = {
        "api_keys": [api_key],
        "providers": DEFAULT_PROVIDER_REGISTRY,
        "provider_api_keys": {"openrouter": "sk-test-openrouter-secret"},
        "excluded_providers": [],
        "disabled_providers": [],
    }
    identity_cfg = (
        identities
        if identities is not None
        else load_identity_config_from_env({})
    )
    store = IdentityStore(identity_cfg)
    app["identity_store"] = store
    app["audit"] = type("Audit", (), {"events": [], "write_sync": lambda self, event: self.events.append(event)})()
    app.middlewares.append(_auth_middleware(store))
    attach_authorization_middleware(app)
    attach_admin_access_middleware(app)
    app.router.add_get("/admin", admin_page)
    app.router.add_get("/admin/", admin_page)
    app.router.add_post("/admin/login", admin_login)
    app.router.add_post("/admin/logout", admin_logout)
    app.router.add_get("/admin/session", admin_session)
    app.router.add_get("/admin/diagnostics", admin_diagnostics)
    app.router.add_get("/admin/claude/auth", admin_claude_auth_status)
    app.router.add_get("/admin/providers", admin_providers)
    app.router.add_get("/admin/pools", admin_pools)
    app.router.add_get("/admin/catalog", admin_catalog)
    app.router.add_get("/admin/cooldowns", admin_cooldowns)
    app.router.add_get("/admin/breakers", admin_breakers)
    app.router.add_get("/admin/keys", admin_keys)
    app.router.add_get("/admin/usage", admin_usage)
    app.router.add_get("/admin/audit/events", admin_audit_events)
    register_admin_config_routes(app)
    return app

ADMIN_PATHS = [
    "/admin/diagnostics",
    "/admin/claude/auth",
    "/admin/providers",
    "/admin/pools",
    "/admin/catalog",
    "/admin/cooldowns",
    "/admin/breakers",
    "/admin/keys",
    "/admin/usage",
]


@pytest.mark.asyncio
async def test_admin_routes_require_auth():
    app = _admin_app("sk-admin-test")
    client = await _client(app)
    try:
        for path in ADMIN_PATHS:
            resp = await client.get(path)
            assert resp.status == 401, path
            data = await resp.json()
            assert "error" in data, path
    finally:
        await client.close()


@pytest.mark.asyncio
async def test_admin_rejects_wrong_key():
    app = _admin_app("sk-admin-test")
    client = await _client(app)
    try:
        resp = await client.get(
            "/admin/diagnostics", headers={"Authorization": "Bearer not-the-key"}
        )
        assert resp.status == 401
    finally:
        await client.close()


@pytest.mark.asyncio
async def test_admin_legacy_key_denied_without_admin_profile():
    """A valid key with no identity profile is rejected — admin console needs a dedicated key."""
    app = _admin_app("sk-admin-test")
    client = await _client(app)
    try:
        for path in ADMIN_PATHS:
            resp = await client.get(
                path, headers={"Authorization": "Bearer sk-admin-test"}
            )
            assert resp.status == 403, path
        # Login is also blocked for unscoped keys
        resp = await client.post("/admin/login", json={"api_key": "sk-admin-test"})
        assert resp.status == 403
    finally:
        await client.close()


@pytest.mark.asyncio
async def test_admin_scoped_identity_without_admin_scope_denied():
    fingerprint = fingerprint_api_key("sk-scoped")
    identities = load_identity_config_from_env(
        {
            "TUSKER_IDENTITIES_JSON": json.dumps(
                {
                    fingerprint: {
                        "principal": "svc-app",
                        "tenant": "engineering",
                        "scopes": ["inference:chat", "models:read"],
                    }
                }
            )
        }
    )
    app = _admin_app("sk-scoped", identities=identities)
    client = await _client(app)
    try:
        resp = await client.get(
            "/admin/diagnostics", headers={"Authorization": "Bearer sk-scoped"}
        )
        assert resp.status == 403
    finally:
        await client.close()


@pytest.mark.asyncio
async def test_admin_scoped_identity_with_admin_scope_allowed():
    fingerprint = fingerprint_api_key("sk-ops")
    identities = load_identity_config_from_env(
        {
            "TUSKER_IDENTITIES_JSON": json.dumps(
                {
                    fingerprint: {
                        "principal": "svc-ops",
                        "tenant": "operations",
                        "scopes": ["admin:read"],
                    }
                }
            )
        }
    )
    app = _admin_app("sk-ops", identities=identities)
    client = await _client(app)
    try:
        for path in ADMIN_PATHS:
            resp = await client.get(
                path, headers={"Authorization": "Bearer sk-ops"}
            )
            assert resp.status == 200, path
    finally:
        await client.close()


@pytest.mark.asyncio
async def test_admin_providers_never_returns_raw_keys():
    app = _admin_app("sk-admin-test", identities=_admin_identities())
    client = await _client(app)
    try:
        resp = await client.get(
            "/admin/providers", headers={"Authorization": "Bearer sk-admin-test"}
        )
        assert resp.status == 200
        body = await resp.text()
        assert "sk-test-openrouter-secret" not in body
        assert "sk-admin-test" not in body
        data = json.loads(body)
        openrouter = data["providers"]["openrouter"]
        assert openrouter["has_key"] is True
        assert openrouter["key_fingerprint"]
        assert openrouter["base_url"].startswith("https://openrouter.ai")
        assert openrouter["auth_kind"] == "bearer"
    finally:
        await client.close()


@pytest.mark.asyncio
async def test_admin_keys_reports_identity_metadata_not_raw_keys():
    fingerprint = fingerprint_api_key("sk-ops")
    identities = load_identity_config_from_env(
        {
            "TUSKER_IDENTITIES_JSON": json.dumps(
                {
                    fingerprint: {
                        "principal": "svc-ops",
                        "tenant": "operations",
                        "scopes": ["admin:read"],
                        "allowed_pools": ["code"],
                    }
                }
            )
        }
    )
    app = _admin_app("sk-ops", identities=identities)
    client = await _client(app)
    try:
        resp = await client.get(
            "/admin/keys", headers={"Authorization": "Bearer sk-ops"}
        )
        assert resp.status == 200
        body = await resp.text()
        assert "sk-ops" not in body
        data = json.loads(body)
        assert data["total"] == 1
        entry = data["keys"][0]
        assert entry["fingerprint"] == fingerprint
        assert entry["principal"] == "svc-ops"
        assert entry["tenant"] == "operations"
        assert entry["allowed_pools"] == ["code"]
    finally:
        await client.close()


@pytest.mark.asyncio
async def test_admin_diagnostics_aggregates_subsystems():
    app = _admin_app("sk-admin-test", identities=_admin_identities())
    client = await _client(app)
    try:
        resp = await client.get(
            "/admin/diagnostics", headers={"Authorization": "Bearer sk-admin-test"}
        )
        assert resp.status == 200
        data = await resp.json()
        for section in (
            "pools",
            "catalog",
            "quality",
            "provider_usage",
            "cooldowns",
            "circuit_breakers",
            "state_store",
        ):
            assert section in data, section
    finally:
        await client.close()


@pytest.mark.asyncio
async def test_claude_auth_admin_route_reads_worker_when_configured(monkeypatch):
    """The credential lives in the worker, so admin status must ask the worker."""
    import tusker_gateway.admin as admin_module

    monkeypatch.setenv("TUSKER_CLAUDE_WORKER_URL", "http://worker.test")

    class _Resp:
        status = 200

        async def json(self, content_type=None):
            return {"status": "authenticated", "auth_method": "claude.ai"}

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_args):
            return None

    class _Session:
        def __init__(self, *_args, **_kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_args):
            return None

        def get(self, url):
            assert url == "http://worker.test/worker/claude/auth"
            return _Resp()

    monkeypatch.setattr(admin_module, "ClientSession", _Session)
    app = _admin_app("sk-admin-test", identities=_admin_identities())
    client = await _client(app)
    try:
        resp = await client.get(
            "/admin/claude/auth", headers={"Authorization": "Bearer sk-admin-test"}
        )
        assert resp.status == 200
        assert await resp.json() == {
            "status": "authenticated",
            "auth_method": "claude.ai",
            "source": "worker",
            "login_command": "k8s/claude-code-login.sh",
        }
    finally:
        await client.close()


@pytest.mark.asyncio
async def test_claude_auth_admin_route_returns_only_sanitized_status(monkeypatch):
    from tusker_gateway.provider_adapters import claude_code

    async def fake_status():
        return {"status": "authenticated", "auth_method": "claude.ai"}

    monkeypatch.setattr(claude_code, "claude_auth_status", fake_status)
    app = _admin_app("sk-admin-test", identities=_admin_identities())
    client = await _client(app)
    try:
        resp = await client.get(
            "/admin/claude/auth", headers={"Authorization": "Bearer sk-admin-test"}
        )
        assert resp.status == 200
        assert await resp.json() == {
            "status": "authenticated",
            "auth_method": "claude.ai",
            "login_command": "k8s/claude-code-login.sh",
        }
    finally:
        await client.close()


@pytest.mark.asyncio
async def test_admin_console_page_served():
    app = _admin_app("sk-admin-test")
    client = await _client(app)
    try:
        resp = await client.get("/admin/")
        assert resp.status == 200
        assert resp.content_type == "text/html"
        body = await resp.text()
        assert "Tusker Gateway Admin" in body
        # The SPA must never inline a key.
        assert "sk-admin-test" not in body
    finally:
        await client.close()


@pytest.mark.asyncio
async def test_login_sets_session_cookie_and_grants_data_routes():
    app = _admin_app("sk-admin-test", identities=_admin_identities())
    client = await _client(app)
    try:
        resp = await client.post(
            "/admin/login", json={"api_key": "sk-admin-test"}
        )
        assert resp.status == 200
        data = await resp.json()
        assert data["ok"] is True
        assert "sk-admin-test" not in await resp.text()
        set_cookie = resp.headers.get("Set-Cookie", "")
        assert "HttpOnly" in set_cookie
        assert "Path=/admin" in set_cookie
        assert "tusker_admin_session=" in set_cookie

        # Cookie-authenticated data access (no Bearer header).
        resp = await client.get("/admin/providers")
        assert resp.status == 200
        # Data routes with a cookie never leak the raw key either.
        assert "sk-admin-test" not in await resp.text()
    finally:
        await client.close()


@pytest.mark.asyncio
async def test_login_rejects_wrong_key_and_non_admin_scope():
    # Wrong key -> 401
    app = _admin_app("sk-admin-test")
    client = await _client(app)
    try:
        resp = await client.post("/admin/login", json={"api_key": "nope"})
        assert resp.status == 401

        # Scoped key without admin:read -> 403
        scoped_fp = fingerprint_api_key("sk-app-key")
        scoped = load_identity_config_from_env(
            {
                "TUSKER_IDENTITIES_JSON": json.dumps(
                    {
                        scoped_fp: {
                            "principal": "svc-app",
                            "tenant": "engineering",
                            "scopes": ["inference:chat"],
                        }
                    }
                )
            }
        )
        app2 = _admin_app("sk-app-key", identities=scoped)
        client2 = await _client(app2)
        try:
            resp = await client2.post("/admin/login", json={"api_key": "sk-app-key"})
            assert resp.status == 403
        finally:
            await client2.close()
    finally:
        await client.close()


@pytest.mark.asyncio
async def test_logout_revokes_session():
    app = _admin_app("sk-admin-test", identities=_admin_identities())
    client = await _client(app)
    try:
        await client.post("/admin/login", json={"api_key": "sk-admin-test"})
        resp = await client.post("/admin/logout")
        assert resp.status == 200
        # The revoked cookie must no longer grant access.
        resp = await client.get("/admin/providers")
        assert resp.status == 401
    finally:
        await client.close()


def test_session_rejects_forged_and_expired_cookies():
    manager = SessionManager(["sk-admin-test"])
    cookie, _ = manager.issue()
    assert manager.validate(cookie) is not None
    # Tampered signature
    sid, expiry, sig = cookie.split(".")
    assert manager.validate(f"{sid}.{expiry}.{'0' * 64}") is None
    # Wrong signing key
    other = SessionManager(["another-key"])
    assert other.validate(cookie) is None
    # Expired
    short = SessionManager(["sk-admin-test"], ttl_secs=-1)
    expired_cookie, _ = short.issue()
    assert short.validate(expired_cookie) is None
    # Restart scenario: fresh manager doesn't honor another manager's SID.
    fresh = SessionManager(["sk-admin-test"])
    assert fresh.validate(cookie) is None


@pytest.mark.asyncio
async def test_login_rate_limited_after_repeated_failures():
    _login_limiter.reset()
    app = _admin_app("sk-admin-test")
    client = await _client(app)
    try:
        statuses = []
        for _ in range(7):
            resp = await client.post("/admin/login", json={"api_key": "nope"})
            statuses.append(resp.status)
        assert statuses[:5] == [401] * 5
        assert 429 in statuses
    finally:
        _login_limiter.reset()
        await client.close()


@pytest.mark.asyncio
async def test_bearer_still_works_alongside_sessions():
    app = _admin_app("sk-admin-test", identities=_admin_identities())
    client = await _client(app)
    try:
        resp = await client.get(
            "/admin/providers", headers={"Authorization": "Bearer sk-admin-test"}
        )
        assert resp.status == 200
    finally:
        await client.close()


@pytest.mark.asyncio
async def test_patch_pool_preserves_omitted_fields(tmp_path):
    """PATCH must update only supplied fields and preserve the rest."""
    from tusker_gateway.config_store import ConfigStore

    store = ConfigStore(database=tmp_path / "config.db")
    store.upsert_client_key({
        "api_key": _ADMIN_WRITE_IDENTITY_KEY,
        "principal": "admin-write",
        "tenant": "operations",
        "scopes": ["admin:read", "admin:write"],
    })
    store.upsert_pool({
        "name": "code",
        "models": [{"provider": "minimax", "model": "MiniMax-M3"}],
        "context_window": 128000,
        "auto_catalog_providers": ["minimax"],
    })

    app = _admin_app(_ADMIN_WRITE_IDENTITY_KEY, identities=_admin_write_identities())
    app["config_store"] = store
    app["config_runtime"] = None
    client = await _client(app)
    try:
        # Only update auto_catalog_providers; models and context_window must be preserved.
        resp = await client.patch(
            "/admin/pools/code",
            json={"auto_catalog_providers": ["minimax", "xiaomi", "zai"]},
            headers={"Authorization": f"Bearer {_ADMIN_WRITE_IDENTITY_KEY}"},
        )
        assert resp.status == 200
        after = store.get_pool("code")
        assert after["models"] == [{"provider": "minimax", "model": "MiniMax-M3"}]
        assert after["context_window"] == 128000
        assert after["auto_catalog_providers"] == ["minimax", "xiaomi", "zai"]
    finally:
        await client.close()


@pytest.mark.asyncio
async def test_patch_pool_rejects_mismatched_body_name(tmp_path):
    """PATCH body name must match the URL pool."""
    from tusker_gateway.config_store import ConfigStore

    store = ConfigStore(database=tmp_path / "config.db")
    store.upsert_client_key({
        "api_key": _ADMIN_WRITE_IDENTITY_KEY,
        "principal": "admin-write",
        "tenant": "operations",
        "scopes": ["admin:read", "admin:write"],
    })
    store.upsert_pool({
        "name": "code",
        "models": [{"provider": "minimax", "model": "MiniMax-M3"}],
    })

    app = _admin_app(_ADMIN_WRITE_IDENTITY_KEY, identities=_admin_write_identities())
    app["config_store"] = store
    app["config_runtime"] = None
    client = await _client(app)
    try:
        resp = await client.patch(
            "/admin/pools/code",
            json={"name": "privacy", "auto_catalog_providers": ["local-llm"]},
            headers={"Authorization": f"Bearer {_ADMIN_WRITE_IDENTITY_KEY}"},
        )
        assert resp.status == 400
        body = await resp.json()
        assert "does not match" in body["error"]["message"]
        # Code pool must be unchanged
        after = store.get_pool("code")
        assert after["name"] == "code"
    finally:
        await client.close()


@pytest.mark.asyncio
async def test_patch_pool_404_for_missing_pool(tmp_path):
    """PATCH on a nonexistent pool must return 404, not silently create."""
    from tusker_gateway.config_store import ConfigStore

    store = ConfigStore(database=tmp_path / "config.db")
    store.upsert_client_key({
        "api_key": _ADMIN_WRITE_IDENTITY_KEY,
        "principal": "admin-write",
        "tenant": "operations",
        "scopes": ["admin:read", "admin:write"],
    })

    app = _admin_app(_ADMIN_WRITE_IDENTITY_KEY, identities=_admin_write_identities())
    app["config_store"] = store
    app["config_runtime"] = None
    client = await _client(app)
    try:
        resp = await client.patch(
            "/admin/pools/missing",
            json={"auto_catalog": True},
            headers={"Authorization": f"Bearer {_ADMIN_WRITE_IDENTITY_KEY}"},
        )
        assert resp.status == 404
    finally:
        await client.close()


@pytest.mark.asyncio
async def test_put_pool_rejects_mismatched_body_name(tmp_path):
    """PUT body name must match the URL pool."""
    from tusker_gateway.config_store import ConfigStore

    store = ConfigStore(database=tmp_path / "config.db")
    store.upsert_client_key({
        "api_key": _ADMIN_WRITE_IDENTITY_KEY,
        "principal": "admin-write",
        "tenant": "operations",
        "scopes": ["admin:read", "admin:write"],
    })
    store.upsert_pool({
        "name": "code",
        "models": [{"provider": "minimax", "model": "MiniMax-M3"}],
    })

    app = _admin_app(_ADMIN_WRITE_IDENTITY_KEY, identities=_admin_write_identities())
    app["config_store"] = store
    app["config_runtime"] = None
    client = await _client(app)
    try:
        resp = await client.put(
            "/admin/pools/code",
            json={"name": "privacy", "models": []},
            headers={"Authorization": f"Bearer {_ADMIN_WRITE_IDENTITY_KEY}"},
        )
        assert resp.status == 400
        after = store.get_pool("code")
        assert after["name"] == "code"
        assert after["models"] == [{"provider": "minimax", "model": "MiniMax-M3"}]
    finally:
        await client.close()


@pytest.mark.asyncio
async def test_patch_pool_rejects_stale_generation(tmp_path):
    """A stale config editor must not overwrite a newer pool definition."""
    from tusker_gateway.config_store import ConfigStore

    store = ConfigStore(database=tmp_path / "config.db")
    store.upsert_client_key({
        "api_key": _ADMIN_WRITE_IDENTITY_KEY,
        "principal": "admin-write",
        "tenant": "operations",
        "scopes": ["admin:read", "admin:write"],
    })
    store.upsert_pool({
        "name": "code",
        "models": [{"provider": "minimax", "model": "MiniMax-M3"}],
        "auto_catalog_providers": ["minimax"],
    })
    stale_generation = store.generation
    store.upsert_pool({
        "name": "code",
        "models": [{"provider": "minimax", "model": "MiniMax-M3"}],
        "auto_catalog_providers": ["minimax", "zai"],
    })

    app = _admin_app(_ADMIN_WRITE_IDENTITY_KEY, identities=_admin_write_identities())
    app["config_store"] = store
    app["config_runtime"] = None
    client = await _client(app)
    try:
        resp = await client.patch(
            "/admin/pools/code",
            json={"auto_catalog_providers": ["minimax", "xiaomi"]},
            headers={
                "Authorization": f"Bearer {_ADMIN_WRITE_IDENTITY_KEY}",
                "If-Match": f'"{stale_generation}"',
            },
        )
        assert resp.status == 409
        body = await resp.json()
        assert body["error"]["code"] == "config_conflict"
        assert store.get_pool("code")["auto_catalog_providers"] == ["minimax", "zai"]
    finally:
        await client.close()


@pytest.mark.asyncio
async def test_put_pool_uses_url_name_when_body_omits_it(tmp_path):
    """PUT cannot accidentally create an empty-name pool from a valid URL."""
    from tusker_gateway.config_store import ConfigStore

    store = ConfigStore(database=tmp_path / "config.db")
    store.upsert_client_key({
        "api_key": _ADMIN_WRITE_IDENTITY_KEY,
        "principal": "admin-write",
        "tenant": "operations",
        "scopes": ["admin:read", "admin:write"],
    })

    app = _admin_app(_ADMIN_WRITE_IDENTITY_KEY, identities=_admin_write_identities())
    app["config_store"] = store
    app["config_runtime"] = None
    client = await _client(app)
    try:
        resp = await client.put(
            "/admin/pools/privacy",
            json={"models": [], "auto_catalog": True},
            headers={
                "Authorization": f"Bearer {_ADMIN_WRITE_IDENTITY_KEY}",
                "If-Match": f'"{store.generation}"',
            },
        )
        assert resp.status == 200
        assert store.get_pool("privacy")["auto_catalog"] is True
    finally:
        await client.close()


# ─── diagnostics:read scope gate ─────────────────────────────────────────────


def _diagnostics_identities(key: str):
    fingerprint = fingerprint_api_key(key)
    return load_identity_config_from_env(
        {
            "TUSKER_IDENTITIES_JSON": json.dumps(
                {
                    fingerprint: {
                        "principal": "sillage-agent",
                        "tenant": "operations",
                        "scopes": ["diagnostics:read"],
                    }
                }
            )
        }
    )


@pytest.mark.asyncio
async def test_diagnostics_scope_reaches_audit_route_but_not_admin_routes():
    """A diagnostics-only key reads the audit chain and is refused elsewhere."""
    from tusker_gateway.admin import admin_audit_events

    key = "sk-diagnostics-only"
    app = _admin_app(key, identities=_diagnostics_identities(key))
    app.router.add_get("/admin/audit/events", admin_audit_events)
    client = await _client(app)
    try:
        # The audit surface is reachable (the handler may report an empty
        # window in the test environment, but it must not be refused).
        allowed = await client.get(
            "/admin/audit/events", headers={"Authorization": f"Bearer {key}"}
        )
        assert allowed.status == 200, await allowed.text()

        # Every other admin read route stays closed to this key.
        for path in ADMIN_PATHS:
            refused = await client.get(path, headers={"Authorization": f"Bearer {key}"})
            assert refused.status == 403, (path, refused.status)
    finally:
        await client.close()


@pytest.mark.asyncio
async def test_admin_scope_still_reaches_audit_route():
    """The existing admin:read grant keeps working on the new route."""
    from tusker_gateway.admin import admin_audit_events

    key = "sk-admin-scope-audit"
    fingerprint = fingerprint_api_key(key)
    identities = load_identity_config_from_env(
        {
            "TUSKER_IDENTITIES_JSON": json.dumps(
                {
                    fingerprint: {
                        "principal": "tusker-gateway-admin",
                        "tenant": "operations",
                        "scopes": ["admin:read", "admin:write"],
                    }
                }
            )
        }
    )
    app = _admin_app(key, identities=identities)
    app.router.add_get("/admin/audit/events", admin_audit_events)
    client = await _client(app)
    try:
        resp = await client.get(
            "/admin/audit/events", headers={"Authorization": f"Bearer {key}"}
        )
        assert resp.status == 200, await resp.text()
    finally:
        await client.close()
