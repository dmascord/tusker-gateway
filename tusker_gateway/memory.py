"""Authenticated proxy for selected Hindsight and gateway memory operations."""
from __future__ import annotations

import json
import os
from typing import Any
from urllib.parse import quote, urlencode

from aiohttp import ClientError, web
from tusker_gateway.identity import CallerIdentity


_DEFAULT_BASE_URL = "http://hindsight.hindsight.svc.cluster.local:8888"
_ROUTES = {
    # (method, upstream suffix, requires memory:write). Write flags mirror the
    # _ROUTE_SCOPES policy in tusker_gateway.identity so recall and reflect
    # stay readable by memory:read callers even though they are POSTs.
    ("POST", "/v1/memory/retain"): ("POST", "/memories", True),
    ("POST", "/v1/memory/recall"): ("POST", "/memories/recall", False),
    ("GET", "/v1/memory/list"): ("GET", "/memories/list", False),
    ("GET", "/v1/memory/profile"): ("GET", "/profile", False),
    ("PUT", "/v1/memory/profile"): ("PUT", "/profile", True),
    ("DELETE", "/v1/memory/memories"): ("DELETE", "/memories", True),
    ("DELETE", "/v1/memory/bank"): ("DELETE", "", True),
    ("POST", "/v1/memory/reflect"): ("POST", "/reflect", False),
    ("POST", "/v1/memory/consolidate"): ("POST", "/consolidate", True),
    ("GET", "/v1/memory/stats"): ("GET", "/stats", False),
    ("GET", "/v1/memory/health"): ("GET", "/health", False),
}

_READ_METHODS = frozenset({"GET", "HEAD", "OPTIONS"})
_HINDSIGHT_BANK_PREFIX = "/v1/default/banks/"

# Destructive upstream operations, and what the gateway demands before
# forwarding them.
#
# Hindsight's DELETE /v1/default/banks/{bank}/memories CLEARS THE WHOLE BANK
# (its only filter is the optional `type`), and DELETE
# /v1/default/banks/{bank} deletes the bank itself. Both are irreversible:
# the rows are hard-deleted, there is no undo endpoint, and the recovery path
# is a Longhorn backup restore of the whole Postgres volume.
#
# There is NO per-memory DELETE upstream (verified 2026-11-30 against the
# running Hindsight: /memories/{memory_id} answers GET and PATCH only — PATCH
# with {"state":"invalidated"} soft-retires one memory and is reversible with
# {"state":"valid"}; DELETE answers 405). The supported way to remove one
# memory is that reversible PATCH, so nothing needs an unguarded delete.
#
# The suffix match below assumes the request path is already normalised: a
# dot-segment variant such as `memories/../memories` must arrive as
# `memories`. aiohttp's server-side parser resolves `..` before routing, so
# the handler sees the normalised path (verified 2026-11-30 against the
# running handler: every variant returns 409 and forwards nothing; a
# percent-encoded `..` collapses to a different bank and is refused by the
# allowlist with 403). If that normalisation ever changes, the suffix match
# must normalise the path itself.
#
# The catch-all route below proxies every /v1/default/banks/{bank}/{tail}
# shape straight through, so without a guard a single call with a plausible
# query string wipes the bank. A bank-wide clear must therefore be asked for
# explicitly:
#   ?confirm=clear-bank   the caller intends to erase the bank
#   ?dry_run=1            report what would be deleted, delete nothing
_CLEAR_BANK_CONFIRM = "clear-bank"
# /memories clears every memory unit; /observations clears every derived
# observation; "" is the bank itself. All three are bank-wide destructive
# operations.
_BANK_WIDE_DELETE_SUFFIXES = frozenset({"/memories", "/observations", ""})
_DESTRUCTIVE_ERROR = "destructive_operation_requires_confirmation"


def _is_bank_wide_delete(suffix: str) -> bool:
    """Return whether a proxied DELETE would erase much of a bank.

    Verified upstream (2026-11-30): DELETE .../memories clears every memory
    unit in the bank, DELETE .../observations clears every derived observation
    (the memories survive but lose their graph entries and a re-consolidation
    is triggered), and DELETE .../{bank} removes the bank itself.
    """
    normalized = suffix.rstrip("/")
    return normalized in {s.rstrip("/") for s in _BANK_WIDE_DELETE_SUFFIXES}


def _base_url() -> str:
    return os.environ.get("TUSKER_MEMORY_BASE_URL", _DEFAULT_BASE_URL).rstrip("/")


def _bank_path(bank: str, suffix: str) -> str:
    return f"/v1/default/banks/{quote(bank, safe='')}{suffix}"


def _request_bank(request: web.Request) -> str:
    bank = request.query.get("bank", "").strip()
    if not bank:
        raise ValueError("memory bank is required")
    if len(bank) > 128 or any(ch in bank for ch in "/\\\x00"):
        raise ValueError("invalid memory bank")
    return bank


def _authorize_bank(request: web.Request, bank: str, *, write: bool) -> None:
    identity = request.get("identity")
    scope = "memory:write" if write else "memory:read"
    if not isinstance(identity, CallerIdentity) or not identity.allows_scope(scope):
        raise PermissionError("Caller is not authorized for this memory operation")
    if not identity.allows_memory_bank(bank):
        raise PermissionError("Caller is not authorized for this memory bank")


async def _read_body(request: web.Request) -> Any:
    if not request.can_read_body:
        return None
    try:
        return await request.json()
    except (json.JSONDecodeError, ValueError, UnicodeDecodeError) as exc:
        raise web.HTTPBadRequest(
            text=json.dumps({"error": {"message": "Invalid JSON body", "code": "malformed_payload"}}),
            content_type="application/json",
        ) from exc


async def _forward(
    request: web.Request,
    method: str,
    url: str,
    body: Any = None,
    *,
    bank: str = "",
    suffix: str = "",
) -> web.Response:
    session = request.app.get("http_session")
    if session is None:
        return web.json_response({"error": {"message": "memory service unavailable", "code": "memory_unavailable"}}, status=503)
    params = [(key, value) for key, value in request.query.items()
              if key not in ("bank", "confirm", "dry_run")]
    if params:
        url += "?" + urlencode(params)
    headers = {"Accept": "application/json"}
    if body is not None:
        headers["Content-Type"] = "application/json"
    try:
        async with session.request(method, url, json=body, headers=headers) as response:
            return web.Response(body=await response.read(), status=response.status,
                                headers={"Content-Type": response.headers.get("Content-Type", "application/json")})
    except (ClientError, TimeoutError, RuntimeError):
        return web.json_response({"error": {"message": "memory service unavailable", "code": "memory_unavailable"}}, status=503)


async def _guard_destructive_delete(
    request: web.Request,
    bank: str,
    suffix: str,
) -> web.Response | None:
    """Refuse a bank-wide delete unless the caller confirmed it.

    Returns the refusal response, or None when the request may proceed.
    ``?dry_run=1`` reports the blast radius instead of deleting.
    """
    if request.method != "DELETE" or not _is_bank_wide_delete(suffix):
        return None
    normalized = suffix.rstrip("/")
    blast = (
        "every derived observation in the bank" if normalized == "/observations"
        else "every memory unit in the bank"
    )
    confirm = (request.query.get("confirm") or "").strip()
    if confirm == _CLEAR_BANK_CONFIRM:
        return None
    dry_run = (request.query.get("dry_run") or "").strip().lower() in ("1", "true", "yes")
    if dry_run:
        listed = await _forward(
            request, "GET", f"{_base_url()}{_bank_path(bank, '/memories/list')}", bank=bank,
        )
        try:
            payload = json.loads(listed.text)
        except (json.JSONDecodeError, ValueError):
            payload = {}
        total = payload.get("total") if isinstance(payload, dict) else None
        return web.json_response({
            "dry_run": True,
            "bank": bank,
            "would_delete": blast,
            "memory_units": total,
            "message": (
                f"Dry run: clearing bank '{bank}' would delete {blast}"
                + (f" ({total} memories currently)" if isinstance(total, int) else "")
                + ". Re-run with ?confirm=clear-bank to perform it."
            ),
        })
    return web.json_response({
        "error": {
            "message": (
                f"Refusing to clear memory bank '{bank}': this deletes {blast} "
                "and cannot be undone. Re-run with ?confirm=clear-bank to proceed, "
                "or ?dry_run=1 to see what would be deleted."
            ),
            "code": _DESTRUCTIVE_ERROR,
        },
    }, status=409)


async def memory_handler(request: web.Request) -> web.Response:
    route = _ROUTES.get((request.method, request.path))
    if route is None:
        raise web.HTTPNotFound()
    try:
        bank = _request_bank(request)
        _authorize_bank(request, bank, write=route[2])
    except ValueError as exc:
        return web.json_response({"error": {"message": str(exc), "code": "invalid_memory_bank"}}, status=400)
    except PermissionError as exc:
        return web.json_response({"error": {"message": str(exc), "code": "memory_bank_not_allowed"}}, status=403)
    upstream_method, suffix, _write = route
    guard = await _guard_destructive_delete(request, bank, suffix)
    if guard is not None:
        return guard
    upstream_url = f"{_base_url()}/health" if request.path == "/v1/memory/health" else f"{_base_url()}{_bank_path(bank, suffix)}"
    return await _forward(request, upstream_method, upstream_url, await _read_body(request),
                          bank=bank, suffix=suffix)


async def hindsight_compat_handler(request: web.Request) -> web.Response:
    """Proxy the Hindsight API shape used by OMP/OpenCode."""
    bank = request.match_info.get("bank", "")
    tail = request.match_info.get("tail", "")
    suffix = f"/{tail}" if tail else ""
    if not bank or len(bank) > 128 or any(ch in bank for ch in "/\\\x00"):
        raise web.HTTPBadRequest(text="invalid memory bank")
    try:
        _authorize_bank(request, bank, write=request.method not in _READ_METHODS)
    except PermissionError as exc:
        return web.json_response({"error": {"message": str(exc), "code": "memory_bank_not_allowed"}}, status=403)
    guard = await _guard_destructive_delete(request, bank, suffix)
    if guard is not None:
        return guard
    return await _forward(request, request.method, f"{_base_url()}{_bank_path(bank, suffix)}",
                          await _read_body(request), bank=bank, suffix=suffix)


async def hindsight_version_handler(request: web.Request) -> web.Response:
    return await _forward(request, "GET", f"{_base_url()}/version")


__all__ = ["hindsight_compat_handler", "hindsight_version_handler", "memory_handler"]
