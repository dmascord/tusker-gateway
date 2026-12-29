"""Anthropic Messages API adapter.

Dispatches ``POST /v1/messages`` through Tusker's passthrough pool,
translating Anthropic's request/response shapes via the registered
:mod:`tusker_gateway.translators` module. Format conversion is no longer
in this file — see ``translators/anthropic.py`` for the pure conversion
functions.

This module is HTTP glue: auth, budget/circuit/rate-limit preflight,
pool fallback, and SSE framing. It owns:

- ``anthropic_messages_handler`` — the aiohttp handler for ``/v1/messages``.
- ``_call_with_pool_fallback_anthropic`` — pool selection + breaker + dispatch.
- ``_AnthropicSSEStreamAdapter`` — adapts an upstream OpenAI byte stream
  to the registered Anthropic streaming translator (parses each OpenAI
  SSE event into a dict, hands it to the translator, yields the raw
  Anthropic SSE bytes).
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import time
from typing import Any, AsyncIterator

from aiohttp import web

from tusker_gateway import translators
from tusker_gateway.budget import BudgetTracker
from tusker_gateway.circuit_breaker import CircuitBreaker, BreakerDecision, BreakerState
from tusker_gateway.cooldown import cooldown_gate_error, is_permanently_failed
from tusker_gateway.config import provider_route_is_disabled
from tusker_gateway.context_advisory import context_advisory_headers
from tusker_gateway.errors import (
    BadRequestError,
    NoHealthyModelsError,
    PayloadTooLargeError,
    ProviderRouteDisabledError,
    RateLimitError,
)
from tusker_gateway.endpoints import (
    _BreakerSettlement,
    _PreparedStream,
    _build_extra_body,
    _close_async_iterator,
    _complete_chat_result_stream,
    _cooldown_for_exc,
    _is_loopback_qualification_probe,
    _json_request_body,
    _normalize_stream,
    _prepare_stream_result,
    _provider_rate_limit_is_external,
    _quarantine_tool_response_failure,
    _request_conversation_id,
    _required_input_modalities,
    _retry_after_seconds_for_exc,
    _tool_choice_requires_call,
    _validate_tool_choice_request,
)
from tusker_gateway.metrics import MetricsRegistry
from tusker_gateway.identity import (
    extract_api_key,
    model_patterns_for_request,
    pool_allowed_for_request,
    provider_patterns_for_request,
)
from tusker_gateway.observability import set_access_log_context
from tusker_gateway.provider_usage import caller_fingerprint_for, session_fingerprint_for
from tusker_gateway.passthrough import PassthroughClient
from tusker_gateway.pools import PoolManager
from tusker_gateway.quality import QualityDB
from tusker_gateway.rate_limit import RateLimiter
from tusker_gateway.routing import resolve_route
from tusker_gateway.sse import sse_comment, sse_heartbeat_loop
from tusker_gateway.storage import StorageUnavailableError
from tusker_gateway.tool_formats import normalize_response_tool_calls, tool_names
from tusker_gateway.tracing import Tracer

logger = logging.getLogger(__name__)

# Importing translators.anthropic registers the format converter on import.
from tusker_gateway.translators import ANTHROPIC  # noqa: F401
from tusker_gateway.translators.anthropic import (  # noqa: F401
    init_anthropic_stream_state,
    update_stream_state,
)


# ---------------------------------------------------------------------------
# HTTP-level helpers
# ---------------------------------------------------------------------------


def _anthropic_to_openai(body: dict[str, Any]) -> dict[str, Any]:
    """Thin wrapper around the registry for the Anthropic → OpenAI request.

    Equivalent to ``translators.translate_request(ANTHROPIC, body)``; kept
    as a module-level alias because callers in this file already pass the
    body around as ``openai_body``.
    """
    return translators.translate_request(ANTHROPIC, body)


def _openai_to_anthropic(result: dict[str, Any], original_model: str) -> dict[str, Any]:
    """Convert a non-streaming OpenAI response to Anthropic format.

    Wraps ``translators.translate_response(ANTHROPIC, ...)`` and unwraps
    the single-element list (Anthropic responses are always one chunk).
    """
    chunks = translators.translate_response(
        ANTHROPIC, result, {"original_model": original_model},
    )
    return chunks[0] if chunks else {}


# ---------------------------------------------------------------------------
# Streaming adapter
# ---------------------------------------------------------------------------


def _parse_openai_sse_chunk(raw: bytes) -> dict[str, Any] | None:
    """Extract and parse the JSON ``data:`` payload from an OpenAI SSE line.

    Returns ``None`` for non-JSON frames and ``_OPENAI_SSE_DONE`` for the
    ``[DONE]`` sentinel. Keeping those cases distinct prevents a provider
    heartbeat or comment from closing an Anthropic stream prematurely.
    """
    try:
        text = raw.decode("utf-8").strip()
    except Exception:
        return None
    for line in text.split("\n"):
        if line.startswith("data: "):
            data_str = line[6:]
            if data_str == "[DONE]":
                return _OPENAI_SSE_DONE
            try:
                return json.loads(data_str)
            except json.JSONDecodeError:
                return None
    return None


_OPENAI_SSE_DONE = object()


class _AnthropicSSEStreamAdapter:
    """Adapts an upstream OpenAI byte stream to Anthropic SSE bytes.

    Uses the registered Anthropic streaming translator to convert each
    parsed OpenAI chunk into the appropriate ``content_block_delta`` (or
    message lifecycle) bytes. The wrapper is intentionally thin: HTTP
    framing, heartbeats, and error handling live in the calling handler.
    """

    def __init__(
        self,
        openai_stream: AsyncIterator[bytes],
        model: str,
        input_tokens: int = 0,
        tokenizer: Any = None,
    ):
        self._stream = openai_stream.__aiter__()
        self._state = init_anthropic_stream_state()
        # Reversible redaction: the upstream OpenAI-shaped chunks may carry
        # sealed tokens; restore them before translation so Anthropic
        # clients receive the plaintext they originally sent.
        self._tokenizer = tokenizer
        update_stream_state(
            self._state, model=model, input_tokens=input_tokens,
        )

    def __aiter__(self) -> "_AnthropicSSEStreamAdapter":
        return self

    async def aclose(self) -> None:
        await _close_async_iterator(self._stream)

    async def __anext__(self) -> bytes:
        # Pump the upstream until we have at least one non-empty frame to
        # emit (translators may return [] for chunks that have no content —
        # e.g. usage-only or finish-only frames).
        while True:
            try:
                raw = await self._stream.__anext__()
            except StopAsyncIteration:
                # Upstream closed — translate the close signal.
                frames = translators.stream_chunk(ANTHROPIC, None, self._state)
                if not frames:
                    raise StopAsyncIteration
                # Concatenate all frames so the caller sees them as one
                # logical SSE event burst.
                return b"".join(frames)

            parsed = _parse_openai_sse_chunk(raw)
            if parsed is _OPENAI_SSE_DONE:
                # [DONE] — emit the closing sequence.
                frames = translators.stream_chunk(ANTHROPIC, None, self._state)
                if not frames:
                    raise StopAsyncIteration
                return b"".join(frames)
            if parsed is None:
                # Comments/unknown frames carry no Anthropic content, but do
                # not imply that the upstream stream has ended.
                continue

            if self._tokenizer is not None:
                from tusker_gateway.redaction import restore_response
                parsed = restore_response(parsed, self._tokenizer)
            frames = translators.stream_chunk(ANTHROPIC, parsed, self._state)
            if frames:
                return b"".join(frames)
            # No output for this chunk — loop and pull the next one.


# Backwards-compatible aliases for callers (including tests) that imported
# the old module-level names. The actual implementations now live in
# ``tusker_gateway.translators.anthropic`` and are dispatched through the
# translator registry.
anthropic_to_openai = _anthropic_to_openai
openai_to_anthropic = _openai_to_anthropic
# Backwards-compatible alias for callers that imported the old class name.
# Internal use only — external callers should not depend on the class.
AnthropicSSEStreamTranslator = _AnthropicSSEStreamAdapter


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _resolve_api_key(request: web.Request) -> str:
    """Return the single validated client credential."""
    return extract_api_key(request)


def _anthropic_error(message: str, *, type: str = "error") -> dict[str, Any]:
    """Build an Anthropic-compatible error response body."""
    return {
        "type": "error",
        "error": {
            "type": type,
            "message": message,
        },
    }


def _validate_anthropic_body(body: Any) -> dict[str, Any]:
    """Validate the Anthropic Messages API request body."""
    if not isinstance(body, dict):
        raise BadRequestError("Request body must be a JSON object", code="invalid_request")
    if "model" not in body:
        raise BadRequestError("model is required", code="invalid_request")
    if "messages" not in body:
        raise BadRequestError("messages is required", code="invalid_request")
    messages = body["messages"]
    if not isinstance(messages, list) or not messages:
        raise BadRequestError("messages must be a non-empty array", code="invalid_messages")
    for idx, msg in enumerate(messages):
        if not isinstance(msg, dict):
            raise BadRequestError(f"messages[{idx}]: must be a JSON object", code="invalid_messages")
        role = msg.get("role")
        if role not in ("user", "assistant"):
            raise BadRequestError(
                f"messages[{idx}]: role must be 'user' or 'assistant', got '{role}'",
                code="invalid_messages",
            )
    if "max_tokens" not in body:
        raise BadRequestError("max_tokens is required", code="invalid_request")
    return body


def _pool_name_for_anthropic(model: str) -> str:
    """Determine pool name from an Anthropic model id."""
    route = resolve_route(model, {"model": model})
    if route.kind in {"pool", "code"} and route.pool_name:
        return route.pool_name
    if route.kind == "swarm":
        return "swarm"
    return "passthrough"


def _sse_heartbeat_secs() -> float:
    return float(os.environ.get("TUSKER_SSE_HEARTBEAT_SECS", "15"))


def _rtk_opt_out(request: Any) -> bool:
    """Honor the documented ``X-Rtk-Token-Saver: off`` per-request opt-out."""
    try:
        return request.headers.get("X-Rtk-Token-Saver", "").strip().lower() != "off"
    except Exception:  # noqa: BLE001
        return True


def _advisory_headers(
    body: dict[str, Any] | None,
    provider: str | None,
    model: str | None,
) -> dict[str, str]:
    """Anthropic-route context advisory. Never raises."""
    try:
        messages = (body or {}).get("messages")
        tools = (body or {}).get("tools") if isinstance(body, dict) else None
        return context_advisory_headers(
            messages,
            tools if isinstance(tools, list) else None,
            provider=provider,
            model=model,
            model_hint=(body or {}).get("model") if isinstance(body, dict) else None,
        )
    except Exception:  # noqa: BLE001 - advisory must never fail a turn
        logger.debug("anthropic context advisory failed", exc_info=True)
        return {}


def _estimated_tokens(messages: list[dict[str, Any]]) -> int:
    """Rough prompt-token estimate for budget pre-flight."""
    chars = sum(len(str(m.get("content", ""))) for m in messages)
    return max(1, chars // 4)


class _NoOpCM:
    """Null context manager that yields None."""
    def __enter__(self):
        return None
    def __exit__(self, *a):
        return False


def _noop_cm():
    return _NoOpCM()


# ---------------------------------------------------------------------------
# Pool dispatch
# ---------------------------------------------------------------------------

async def _call_with_pool_fallback_anthropic(
    config: dict[str, Any],
    body: dict[str, Any],
    client: PassthroughClient,
    tools: list[dict[str, Any]] | None = None,
    breaker: CircuitBreaker | None = None,
    request: web.Request | None = None,
    conversation_id: str | None = None,
    settlement_out: list[_BreakerSettlement] | None = None,
) -> tuple[str, str, Any]:
    """Dispatch OpenAI-format body through pool fallback.

    If the result is a streaming iterator, wraps it in
    ``_AnthropicSSEStreamAdapter`` to produce Anthropic SSE events.
    """
    model = body.get("model", "")
    route = resolve_route(model, body)

    if route.kind in {"pool", "code"} and route.pool_name:
        pool_name = route.pool_name
        excluded: set[tuple[str, str]] = set()
        last_error: Exception | None = None
        required_input_modalities = _required_input_modalities(body.get("messages"))
        requires_tools = bool(tools)
        pool_mgr = (
            request.app.get("pool_manager") or PoolManager(config)
            if request is not None
            else PoolManager(config)
        )
        configured_fallbacks = pool_mgr.fallback_pools(pool_name)
        if not isinstance(configured_fallbacks, (list, tuple)):
            configured_fallbacks = ()
        configured_fallbacks = tuple(
            fallback
            for fallback in configured_fallbacks
            if pool_allowed_for_request(request, fallback)
        )
        pool_names = [pool_name, *configured_fallbacks]
        pool_index = 0
        active_pool = pool_names[pool_index]
        anthropic_first_provider: str | None = None
        while True:
            select_kwargs: dict[str, Any] = {
                "excluded": set(excluded),
                "required_input_modalities": required_input_modalities,
            }
            allowed_providers = provider_patterns_for_request(request)
            if allowed_providers is not None:
                select_kwargs["allowed_providers"] = allowed_providers
            allowed_models = model_patterns_for_request(request)
            if allowed_models is not None:
                select_kwargs["allowed_models"] = allowed_models
            if requires_tools:
                select_kwargs["requires_tools"] = True
            selected = await asyncio.to_thread(
                pool_mgr.select, active_pool, **select_kwargs
            )
            decision = None
            if breaker is not None and selected is not None:
                while selected is not None:
                    decision = await asyncio.to_thread(
                        breaker.check, selected[0], selected[1]
                    )
                    if decision.allowed:
                        break
                    excluded.add(selected)
                    select_kwargs = {
                        "excluded": set(excluded),
                        "required_input_modalities": required_input_modalities,
                    }
                    if allowed_providers is not None:
                        select_kwargs["allowed_providers"] = allowed_providers
                    if allowed_models is not None:
                        select_kwargs["allowed_models"] = allowed_models
                    if requires_tools:
                        select_kwargs["requires_tools"] = True
                    selected = await asyncio.to_thread(
                        pool_mgr.select, active_pool, **select_kwargs
                    )
            if not selected:
                if pool_index + 1 < len(pool_names):
                    previous_pool = active_pool
                    pool_index += 1
                    active_pool = pool_names[pool_index]
                    logger.warning(
                        "anthropic pool exhausted requested_pool=%s exhausted_pool=%s "
                        "fallback_pool=%s",
                        pool_name,
                        previous_pool,
                        active_pool,
                    )
                    continue
                if last_error is not None:
                    raise last_error
                raise NoHealthyModelsError(pool=pool_name)
            prov, mdl = selected
            # Cross-provider failover: strip opaque replay state on a copy
            # (see _sanitize_cross_provider_messages in endpoints).
            from tusker_gateway.endpoints import _sanitize_cross_provider_messages

            if anthropic_first_provider is not None and prov != anthropic_first_provider:
                candidate_messages = _sanitize_cross_provider_messages(body["messages"])
            else:
                candidate_messages = body["messages"]
            if anthropic_first_provider is None:
                anthropic_first_provider = prov
            try:
                result = await client.chat(prov, mdl, candidate_messages,
                                          stream=bool(body.get("stream")), tools=tools,
                                          tool_choice=body.get("tool_choice"),
                                          extra_body=_build_extra_body(body) or None,
                                          conversation_id=conversation_id,
                                          caller_fingerprint=caller_fingerprint_for(
                                              extract_api_key(request) if request is not None else None
                                          ),
                                          request_id=(
                                              request.get("_request_id")
                                              if request is not None
                                              else None
                                          ),
                                          pool=pool_name,
                                          rtk_compress=_rtk_opt_out(request))
                if isinstance(result, dict):
                    result = normalize_response_tool_calls(
                        result,
                        source=f"{prov}/{mdl}",
                        allowed_tool_names=tool_names(tools),
                    )
                result = await _prepare_stream_result(
                    result,
                    provider=prov,
                    model=mdl,
                    request_id=(request.get("_request_id") if request is not None else None),
                    tools_requested=(
                        bool(body.get("stream"))
                        and (bool(tools) or body.get("tool_choice") == "none")
                    ),
                    tools=tools,
                    require_tool_call=_tool_choice_requires_call(body.get("tool_choice")),
                    tool_choice=body.get("tool_choice"),
                )
                if breaker is not None:
                    if body.get("stream") and settlement_out is not None:
                        settlement_out[:] = [
                            _BreakerSettlement(
                                breaker, prov, mdl,
                                probe=decision.state == BreakerState.HALF_OPEN
                                if decision else False,
                                half_open_epoch=decision.half_open_epoch if decision else None,
                            )
                        ]
                    else:
                        await asyncio.to_thread(breaker.record_success, prov, mdl)
                if body.get("stream"):
                    if isinstance(result, dict):
                        # Restore sealed secrets before re-encoding so tool-call
                        # arguments reach the Anthropic client in plaintext.
                        _tok = (
                            request.app.get("redaction_tokenizer")
                            if request is not None else None
                        )
                        if _tok is not None:
                            from tusker_gateway.redaction import restore_response
                            result = restore_response(result, _tok)
                        # Codex/Responses providers are parsed into a complete
                        # Chat result even when the caller requested a stream.
                        # Re-encode it before the Anthropic SSE adapter; a dict
                        # is iterable over keys and would otherwise produce an
                        # empty successful stream.
                        result = _complete_chat_result_stream(result)
                    if not hasattr(result, "__aiter__"):
                        raise BadRequestError(
                            "streaming Anthropic output is unavailable from the provider",
                            code="unsupported_streaming",
                        )
                    openai_stream = (
                        result
                        if isinstance(result, _PreparedStream)
                        else _normalize_stream(
                            result,
                            provider=prov,
                            model=mdl,
                            restorer=(
                                request.app.get("redaction_tokenizer")
                                if request is not None else None
                            ),
                            allowed_tool_names=tool_names(tools),
                        )
                    )
                    result = _AnthropicSSEStreamAdapter(
                        openai_stream,
                        model=model,
                        input_tokens=_estimated_tokens(body.get("messages", [])),
                        tokenizer=(
                            request.app.get("redaction_tokenizer")
                            if request is not None else None
                        ),
                    )
                return prov, mdl, result
            except Exception as exc:
                _quarantine_tool_response_failure(config, prov, mdl, exc)
                if breaker is not None:
                    await asyncio.to_thread(breaker.record_failure, prov, mdl)
                last_error = exc
                excluded.add(selected)
    elif route.kind == "passthrough" and route.provider and route.model:
        if provider_route_is_disabled(config, route.provider):
            raise ProviderRouteDisabledError(route.provider)
        decision = (
            await asyncio.to_thread(breaker.check, route.provider, route.model)
            if breaker
            else BreakerDecision(allowed=True, state=None)
        )
        if not decision.allowed:
            raise BadRequestError(
                f"circuit open for {route.provider}/{route.model}: {decision.reason}",
                code="circuit_open",
            )
        # Explicit provider/model routes bypass pool selection, so they need
        # the same cooldown/permanent-failure gates the OpenAI chat path
        # applies. Without them a quarantined/dead route kept receiving
        # Anthropic traffic.
        if not _is_loopback_qualification_probe(request):
            if is_permanently_failed(route.provider, route.model):
                if request is not None:
                    set_access_log_context(
                        request,
                        failure_class="permanent_failure",
                        error_detail=f"{route.provider}/{route.model} is permanently unavailable",
                    )
                raise BadRequestError(
                    f"provider route {route.provider}/{route.model} is permanently unavailable",
                    code="provider_route_unavailable",
                )
            cooldown_error = cooldown_gate_error(route.provider, route.model)
            if cooldown_error is not None:
                if request is not None:
                    set_access_log_context(
                        request,
                        failure_class="provider_cooldown",
                        error_detail=f"{route.provider}/{route.model} is in cooldown",
                    )
                raise cooldown_error
        try:
            result = await client.chat(route.provider, route.model, body["messages"],
                                      stream=bool(body.get("stream")), tools=tools,
                                      tool_choice=body.get("tool_choice"),
                                      extra_body=_build_extra_body(body) or None,
                                      conversation_id=conversation_id,
                                      caller_fingerprint=caller_fingerprint_for(
                                          extract_api_key(request) if request is not None else None
                                      ),
                                      rtk_compress=_rtk_opt_out(request))
            if isinstance(result, dict):
                result = normalize_response_tool_calls(
                    result,
                    source=f"{route.provider}/{route.model}",
                    allowed_tool_names=tool_names(tools),
                )
            result = await _prepare_stream_result(
                result,
                provider=route.provider,
                model=route.model,
                request_id=(request.get("_request_id") if request is not None else None),
                tools_requested=(
                    bool(body.get("stream"))
                    and (bool(tools) or body.get("tool_choice") == "none")
                ),
                tools=tools,
                require_tool_call=_tool_choice_requires_call(body.get("tool_choice")),
                tool_choice=body.get("tool_choice"),
            )
            if breaker is not None:
                if body.get("stream") and settlement_out is not None:
                    settlement_out[:] = [
                        _BreakerSettlement(
                            breaker, route.provider, route.model,
                            probe=decision.state == BreakerState.HALF_OPEN
                            if decision else False,
                            half_open_epoch=decision.half_open_epoch if decision else None,
                        )
                    ]
                else:
                    await asyncio.to_thread(
                        breaker.record_success, route.provider, route.model
                    )
            if body.get("stream"):
                if isinstance(result, dict):
                    result = _complete_chat_result_stream(result)
                if not hasattr(result, "__aiter__"):
                    raise BadRequestError(
                        "streaming Anthropic output is unavailable from the provider",
                        code="unsupported_streaming",
                    )
                openai_stream = (
                    result
                    if isinstance(result, _PreparedStream)
                    else _normalize_stream(
                        result,
                        provider=route.provider,
                        model=route.model,
                        restorer=(
                            request.app.get("redaction_tokenizer")
                            if request is not None else None
                        ),
                        allowed_tool_names=tool_names(tools),
                    )
                )
                result = _AnthropicSSEStreamAdapter(
                    openai_stream,
                    model=model,
                    input_tokens=_estimated_tokens(body.get("messages", [])),
                    tokenizer=(
                        request.app.get("redaction_tokenizer")
                        if request is not None else None
                    ),
                )
            return route.provider, route.model, result
        except Exception as exc:
            _quarantine_tool_response_failure(
                config,
                route.provider,
                route.model,
                exc,
            )
            if breaker is not None:
                await asyncio.to_thread(
                    breaker.record_failure, route.provider, route.model
                )
            raise
    else:
        raise BadRequestError("Unsupported model route", code="unsupported_route")


# ---------------------------------------------------------------------------
# HTTP Handler
# ---------------------------------------------------------------------------

async def anthropic_messages_handler(request: web.Request) -> web.Response | web.StreamResponse:
    """POST /v1/messages — Anthropic Messages API endpoint."""
    metrics: MetricsRegistry | None = request.app.get("metrics")
    budget: BudgetTracker | None = request.app.get("budget")
    breaker: CircuitBreaker | None = request.app.get("breaker")
    ratelimit: RateLimiter | None = request.app.get("ratelimit")
    tracer: Tracer | None = request.app.get("tracer")

    started = time.monotonic()
    pool_name = "passthrough"
    provider = "unknown"
    target_model = "unknown"
    status = "ok"
    body: dict[str, Any] | None = None
    budget_recorded = False
    budget_charged = 0
    stream_resp: web.StreamResponse | None = None
    stream_stop: asyncio.Event | None = None
    stream_hb_task: asyncio.Task[None] | None = None
    stream_hb_interval = 0.0
    async def _stop_stream_heartbeat() -> None:
        if stream_stop is None or stream_hb_task is None:
            return
        stream_stop.set()
        try:
            await asyncio.wait_for(stream_hb_task, timeout=stream_hb_interval + 1.0)
        except asyncio.TimeoutError:
            stream_hb_task.cancel()

    openai_body: dict[str, Any] = {}
    api_key = _resolve_api_key(request)
    original_model = ""

    def _emit(status_label: str, provider_label: str | None = None,
              model_label: str | None = None) -> None:
        if metrics is None:
            return
        pl = provider_label if provider_label is not None else provider
        ml = model_label if model_label is not None else target_model
        metrics.requests_total.inc({"pool": pool_name, "provider": pl, "model": ml, "status": status_label})
        metrics.request_duration.observe(time.monotonic() - started, {"pool": pool_name, "provider": pl, "model": ml})

    span_cm = (
        tracer.span("anthropic_message", attributes={
            "http.method": request.method,
            "http.path": "/v1/messages",
            "tusker.api_key_fingerprint": api_key[:16],
            **{
                k: v for k, v in {
                    "tusker.client_profile": getattr(
                        request.get("client_profile"), "profile", None
                    ) and request["client_profile"].profile.value,
                    "tusker.client_profile_source": getattr(
                        request.get("client_profile"), "detection_source", None
                    ) or "",
                }.items() if v
            },
        })
        if tracer is not None and tracer.enabled
        else _noop_cm()
    )

    with span_cm:
        try:
            body = _validate_anthropic_body(await _json_request_body(request))
            original_model = body.get("model", "")
            logger.info("anthropic request model=%s stream=%s", original_model, body.get("stream"))
            # Re-resolve with body available so the first-message tie-breaker and
            # body.harness rules can fire; mirrors endpoints.py chat handler.
            from tusker_gateway.normalization import (
                record_resolved,
                resolve_profile,
                set_current as set_client_profile,
            )
            headers = dict(request.headers) if request.headers else None
            api_key_token = (request.headers.get("Authorization", "").removeprefix("Bearer ").strip() or None)
            anthropic_resolved = resolve_profile(headers=headers, body=body, api_key=api_key_token)
            request["client_profile"] = anthropic_resolved
            set_client_profile(anthropic_resolved)
            if not request.get("_client_profile_recorded"):
                record_resolved(anthropic_resolved)
                request["_client_profile_recorded"] = True
            # Convert to OpenAI format.
            openai_body = _anthropic_to_openai(body)
            # Reversible secret redaction: seal secrets in the converted
            # body before dispatch so Anthropic-native clients get the same
            # protection as OpenAI-route clients. The response side restores
            # them (non-streaming here, streaming in the SSE adapter).
            from tusker_gateway.guardrails import run_guard_pipeline
            _guard_pipeline = request.app.get("guard_pipeline")
            if _guard_pipeline is not None:
                _guard_result = await run_guard_pipeline(
                    _guard_pipeline, openai_body, request=request
                )
                if not _guard_result.allowed:
                    return web.json_response(
                        _anthropic_error(
                            _guard_result.message or "request blocked by guardrail",
                            type="invalid_request_error",
                        ),
                        status=400,
                    )
                if _guard_result.modified_body is not None:
                    openai_body = _guard_result.modified_body
            _validate_tool_choice_request(
                openai_body.get("tool_choice"),
                openai_body.get("tools"),
            )
            conversation_body = {
                **body,
                "messages": openai_body.get("messages", []),
            }
            conversation_id = _request_conversation_id(
                request,
                conversation_body,
                api_key,
            )

            config = request.app["config"]
            client = PassthroughClient(
                config,
                request.app.get("quality_db") or QualityDB(config["quality_db_path"]),
                request.app["http_session"],
                catalog_registry=request.app.get("catalog_registry"),
                credential_rotators=request.app.get("credential_rotators"),
                conversation_id=conversation_id,
                caller_fingerprint=caller_fingerprint_for(api_key),
            )
            tools = openai_body.pop("tools", None)
            pool_name = _pool_name_for_anthropic(original_model)
            set_access_log_context(request, pool=pool_name)
            set_access_log_context(
                request,
                session_fingerprint=session_fingerprint_for(conversation_id),
            )

            # Rate-limit pre-flight.
            if ratelimit is not None and api_key:
                try:
                    rl = await asyncio.to_thread(ratelimit.check, api_key)
                except StorageUnavailableError:
                    status = "state_store_unavailable"
                    _emit(status)
                    return web.json_response(
                        _anthropic_error(
                            "Gateway state storage is temporarily unavailable",
                            type="server_error",
                        ),
                        status=503,
                        headers={"Retry-After": "2"},
                    )
                if not rl.allowed:
                    status = "ratelimit_blocked"
                    if metrics is not None:
                        metrics.budget_blocks.inc({"kind": "ratelimit_blocked"})
                    _emit(status)
                    headers = {
                        "Retry-After": str(int(rl.retry_after) + 1),
                        "X-Tusker-RateLimit-Reason": rl.reason or "rate limit exceeded",
                    }
                    return web.json_response(
                        _anthropic_error(rl.reason or "rate limit exceeded", type="rate_limit_error"),
                        status=429,
                        headers=headers,
                    )

            # Budget pre-flight.
            if budget is not None and api_key:
                est = _estimated_tokens(openai_body.get("messages", []))
                try:
                    decision = await asyncio.to_thread(
                        budget.check, api_key, pool_name, est
                    )
                except StorageUnavailableError:
                    status = "state_store_unavailable"
                    _emit(status)
                    return web.json_response(
                        _anthropic_error(
                            "Gateway state storage is temporarily unavailable",
                            type="server_error",
                        ),
                        status=503,
                        headers={"Retry-After": "2"},
                    )
                if not decision.allowed:
                    status = "budget_blocked"
                    if metrics is not None:
                        metrics.budget_blocks.inc({"kind": decision.cap_name or "unknown"})
                    _emit(status)
                    return web.json_response(
                        _anthropic_error(decision.reason or "budget exceeded", type="rate_limit_error"),
                        status=429,
                    )

            if body.get("stream"):
                stream_resp = web.StreamResponse(
                    status=200,
                    headers={
                        "Content-Type": "text/event-stream",
                        "Cache-Control": "no-cache",
                        "Connection": "keep-alive",
                        "X-Request-ID": request.get("_request_id", ""),
                        "X-Accel-Buffering": "no",
                        **_advisory_headers(openai_body, provider, target_model),
                    },
                )
                await stream_resp.prepare(request)
                await stream_resp.write(sse_comment("keepalive"))
                stream_stop = asyncio.Event()
                stream_hb_interval = _sse_heartbeat_secs()
                stream_hb_task = asyncio.create_task(
                    sse_heartbeat_loop(
                        stream_resp.write,
                        stream_stop,
                        interval_secs=stream_hb_interval,
                        comment="keepalive",
                    ),
                    name="anthropic-sse-heartbeat",
                )
                await asyncio.sleep(0)

            # Dispatch to backend.
            settlement_box: list[_BreakerSettlement] = []
            provider, target_model, result = await _call_with_pool_fallback_anthropic(
                config, openai_body, client, tools, breaker=breaker, request=request,
                conversation_id=conversation_id,
                settlement_out=settlement_box if body.get("stream") else None,
            )
            settlement = settlement_box[0] if settlement_box else None
            logger.debug("selected %s/%s for anthropic model=%s", provider, target_model, original_model)
            set_access_log_context(
                request,
                provider=provider,
                model=target_model,
                pool=pool_name,
            )

            # Budget recording.
            if budget is not None and api_key and isinstance(result, dict):
                usage = result.get("usage") or {}
                used = int(usage.get("total_tokens") or _estimated_tokens(openai_body.get("messages", [])))
                await asyncio.to_thread(budget.record, api_key, pool_name, used)
                budget_recorded = True
                budget_charged = used

            # Streaming response.
            if body.get("stream"):
                if budget is not None and api_key and not budget_recorded:
                    await asyncio.to_thread(
                        budget.record,
                        api_key,
                        pool_name,
                        _estimated_tokens(openai_body.get("messages", [])),
                    )
                    budget_recorded = True
                    budget_charged = _estimated_tokens(openai_body.get("messages", []))
                stream_ok = True
                try:
                    async for chunk in result:
                        await stream_resp.write(chunk)
                    if settlement is not None:
                        settlement.settle_success()
                except (ConnectionResetError, ConnectionError, BrokenPipeError) as exc:
                    stream_ok = False
                    status = "client_disconnected"
                    request["_stream_error"] = status
                    if settlement is not None:
                        settlement.settle_cancelled()
                    logger.info(
                        "anthropic stream client disconnected provider=%s model=%s err=%s",
                        provider, target_model, exc,
                    )
                    if budget_recorded and budget is not None and api_key:
                        await asyncio.to_thread(budget.refund, api_key, pool_name, budget_charged)
                        budget_recorded = False
                except asyncio.CancelledError:
                    stream_ok = False
                    status = "stream_cancelled"
                    request["_stream_error"] = status
                    if settlement is not None and settlement.pending:
                        settlement.settle_cancelled()
                    if budget_recorded and budget is not None and api_key:
                        await asyncio.to_thread(budget.refund, api_key, pool_name, budget_charged)
                        budget_recorded = False
                    raise
                except Exception as exc:  # noqa: BLE001
                    stream_ok = False
                    status = "upstream_stream_error"
                    request["_stream_error"] = status
                    if settlement is not None and settlement.pending:
                        settlement.settle_failure(cooldown_secs=_cooldown_for_exc(exc))
                    logger.warning(
                        "anthropic stream pump failed provider=%s model=%s err=%s",
                        provider, target_model, exc,
                        exc_info=True,
                    )
                    if budget_recorded and budget is not None and api_key:
                        await asyncio.to_thread(budget.refund, api_key, pool_name, budget_charged)
                        budget_recorded = False
                finally:
                    if settlement is not None and settlement.pending:
                        settlement.settle_cancelled()
                    await _close_async_iterator(result)
                    await _stop_stream_heartbeat()
                status = "ok" if stream_ok else status
                return stream_resp

            # Non-streaming: restore sealed tokens, then convert to the
            # Anthropic shape so the client receives plaintext.
            _tok = request.app.get("redaction_tokenizer")
            if _tok is not None and isinstance(result, dict):
                from tusker_gateway.redaction import restore_response
                result = restore_response(result, _tok)
            anthropic_resp = _openai_to_anthropic(result, original_model)
            _emit(status)
            if metrics is not None:
                usage = (result or {}).get("usage") or {} if isinstance(result, dict) else {}
                for direction, key in (("prompt", "prompt_tokens"), ("completion", "completion_tokens")):
                    n = int(usage.get(key) or 0)
                    if n:
                        metrics.tokens_total.inc({"pool": pool_name, "provider": provider, "model": target_model, "direction": direction}, n)
            return web.json_response(
                anthropic_resp,
                headers=_advisory_headers(openai_body, provider, target_model),
            )

        except (BadRequestError, PayloadTooLargeError) as exc:
            status = exc.code or "bad_request"
            _emit(status)
            if stream_resp is not None:
                await _stop_stream_heartbeat()
                try:
                    await stream_resp.write(
                        f"event: error\ndata: {json.dumps(_anthropic_error(exc.message, type=exc.error_type), ensure_ascii=False)}\n\n".encode()
                    )
                except (ConnectionResetError, ConnectionError, BrokenPipeError):
                    pass
                return stream_resp
            return web.json_response(
                _anthropic_error(exc.message, type=exc.error_type),
                status=exc.status,
                headers=getattr(exc, "headers", None),
            )
        except RateLimitError as exc:
            # A route in cooldown (or an upstream 429) must reach the client
            # with the gateway's own enforced window, not a generic 502, so
            # the caller backs off instead of retrying into the quarantine.
            status = "rate_limited"
            _emit(status)
            if budget_recorded and budget is not None and api_key and body is not None:
                await asyncio.to_thread(budget.refund, api_key, pool_name, budget_charged)
                budget_recorded = False
            retry_after = _retry_after_seconds_for_exc(exc)
            if not _provider_rate_limit_is_external(exc):
                return web.json_response(
                    _anthropic_error(
                        "Upstream provider capacity is unavailable; retry shortly.",
                        type="server_error",
                    ),
                    status=503,
                    headers={"Retry-After": str(retry_after)},
                )
            if stream_resp is not None:
                await _stop_stream_heartbeat()
                try:
                    await stream_resp.write(
                        f"event: error\ndata: {json.dumps(_anthropic_error('Upstream provider rate limit exceeded.', type='rate_limit_error'), ensure_ascii=False)}\n\n".encode()
                    )
                except (ConnectionResetError, ConnectionError, BrokenPipeError):
                    pass
                return stream_resp
            return web.json_response(
                _anthropic_error(
                    "Upstream provider rate limit exceeded; retry after the upstream quota window resets.",
                    type="rate_limit_error",
                ),
                status=429,
                headers={"Retry-After": str(retry_after)},
            )
        except Exception as exc:
            logger.warning("anthropic request failed: %s", exc)
            status = "provider_error"
            _emit(status)
            if budget_recorded and budget is not None and api_key and body is not None:
                await asyncio.to_thread(budget.refund, api_key, pool_name, budget_charged)
            if stream_resp is not None:
                await _stop_stream_heartbeat()
                try:
                    await stream_resp.write(
                        f"event: error\ndata: {json.dumps(_anthropic_error(str(exc), type='api_error'), ensure_ascii=False)}\n\n".encode()
                    )
                except (ConnectionResetError, ConnectionError, BrokenPipeError):
                    pass
                return stream_resp
            return web.json_response(
                _anthropic_error(str(exc), type="api_error"),
                status=502,
            )
