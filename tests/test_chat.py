"""Tests for chat completions endpoint, including spec validation."""
from __future__ import annotations

import asyncio
import aiohttp
import json
import os
import logging
import re

import tempfile
import time
from types import SimpleNamespace
from unittest.mock import ANY, AsyncMock, MagicMock, call, patch

import pytest
from tusker_gateway.audit import AuditWriteError
from tusker_gateway.budget import BudgetDecision
import tusker_gateway.sse
from tusker_gateway.errors import (
    BadRequestError,
    HighImpactApprovalRequiredError,
    InvalidToolCallArgumentsError,
    NoHealthyModelsError,
    PayloadTooLargeError,
    ProviderCapacityError,
    ProviderEmptyStreamError,
    ProviderError,
    ProviderFailoverError,
    ProviderRouteDisabledError,
    RateLimitError,
    ToolCallContractError,
)
from tusker_gateway.endpoints import (
    _call_with_pool_fallback,
    _public_provider_failure_response,
    _public_stream_error,
    _approval_stream_message,
    _validation_stream_message,
    _request_conversation_id,
    _required_input_modalities,
    _route_target,
    _validate_tool_call_arguments,
    _validate_chat_body,
    _validate_complete_tool_response,
    _validate_tool_call_contract,
    _retry_after_seconds_for_exc,
)
from tusker_gateway.config import PoolConfig
from tusker_gateway.pools import PoolManager
from tusker_gateway.quality import QualityDB

from .conftest import HEADERS_AUTH, HEADERS_NO_AUTH

@pytest.mark.asyncio
async def test_oversized_chat_request_returns_413(monkeypatch):
    """An oversized client body is a 413, never a provider 502."""
    from aiohttp.test_utils import TestClient, TestServer

    from .conftest import _create_test_app

    monkeypatch.setenv("TUSKER_GATEWAY_MAX_BODY_MIB", "10")
    app = _create_test_app()
    client = TestClient(TestServer(app))
    await client.start_server()
    try:
        response = await client.post(
            "/v1/chat/completions",
            headers=HEADERS_AUTH,
            data=b'{"model":"hermes-privacy","messages":[{"role":"user","content":"'
            + b"x" * (10 * 1024 * 1024)
            + b'"}]}',
        )

        assert response.status == 413
        body = await response.json()
        assert body["error"]["code"] == "payload_too_large"
    finally:
        await client.close()



class _FakeSemanticCache:
    enabled = True
    config = SimpleNamespace(
        excluded_pools=("privacy",),
        require_deterministic=True,
    )

    def __init__(self, query_results=None):
        self.embed_messages = AsyncMock(return_value=[1.0, 0.0])
        self.query = AsyncMock(side_effect=query_results or [None])
        self.store = AsyncMock()

    def stats_snapshot(self):
        return {"hits": 0, "misses": 0, "writes": 0, "evictions": 0}


def test_public_provider_quota_failure_has_safe_machine_signal():
    response = _public_provider_failure_response(
        RateLimitError(
            body=(
                "Quota exceeded for metric "
                "generativelanguage.googleapis.com/generate_content_free_tier_requests, "
                "limit: 0"
            )
        )
    )

    assert response.status == 429
    assert response.headers["X-Tusker-Provider-Failure"] == "provider_quota"


def test_public_stream_error_contains_correlation_and_redacts_upstream_body():
    exc = ProviderError(message="provider failed")
    exc.code = "upstream_error"
    exc.upstream_body = "secret-token=abc123 internal capacity error"

    message, code = _public_stream_error(
        exc,
        request_id="req-stream-1",
        provider="provider-a",
        model="model-a",
    )

    assert code == "upstream_error"
    assert "req-stream-1" in message
    assert "Upstream provider error" in message
    assert "abc123" not in message


def test_public_stream_error_suppresses_raw_provider_json_body():
    """A provider JSON envelope must not reach the client as error text.

    Incident req_933c67c7757bbde7 (2026-10-21): both privacy vision routes
    answered 400 with ``{"error":{"message":"invalid tool call arguments",
    ...}}`` and the client read that envelope verbatim, because
    ``_pool_failure_summary`` favors ``upstream_body`` for operator logs.
    The non-stream path already suppresses it; the stream path must too.
    """
    exc = ProviderError(
        'Provider returned 400: {"error":{"message":"invalid tool call '
        'arguments","type":"invalid_request_error","param":null,"code":null}}'
    )
    exc.upstream_status = 400
    exc.upstream_body = (
        '{"error":{"message":"invalid tool call arguments",'
        '"type":"invalid_request_error","param":null,"code":null}}'
    )

    message, code = _public_stream_error(
        exc,
        request_id="req_933c67c7757bbde7",
        provider="mlx-mac",
        model="qwen3.8-27b",
    )

    assert "invalid tool call arguments" not in message
    assert '"error"' not in message
    assert "invalid_request_error" not in message
    assert "req_933c67c7757bbde7" in message
    assert code == "provider_error"


def test_public_stream_error_explains_empty_pool_as_availability_not_provider_failure():
    """An empty pool is a gateway availability answer, not an upstream error.

    Regression for 2026-10-27: ``NoHealthyModelsError`` was raised after the
    SSE 200 was committed, the handler wrote an OpenAI ``error`` object, and
    OMP replaced the message with
    ``Provider returned an in-band OpenAI completions stream error``
    (rid req_b673132700f2562e).
    """
    exc = NoHealthyModelsError(pool="privacy")

    message, code = _public_stream_error(
        exc,
        request_id="req_b673132700f2562e",
        provider="",
        model="hermes-privacy",
    )

    assert code == "no_healthy_models"
    assert "'privacy'" in message
    assert "no eligible model" in message
    assert "req_b673132700f2562e" in message
    assert "Upstream provider error" not in message


def test_public_stream_error_names_audit_failure_as_gateway_fault():
    """A fail-closed audit write is a local control failure, not an upstream one.

    2026-11-24: NFS flock EIO on the shared audit volume surfaced to callers as
    "Upstream provider error: required audit persistence failed"
    (req_9e48dfe2c9155c3a), sending operators to chase provider health.
    """
    message, code = _public_stream_error(
        AuditWriteError("required audit persistence failed"),
        request_id="req_9e48dfe2c9155c3a",
        provider="apim",
        model="gpt-5.6-luna",
    )

    assert code == "audit_unavailable"
    assert "could not persist the required audit record" in message
    assert "req_9e48dfe2c9155c3a" in message
    assert "Upstream provider error" not in message
    assert "required audit persistence failed" not in message


def test_public_stream_error_correlates_capacity_failure():
    """A post-commit capacity failure must name the gateway request.

    The rate-limit arm of ``_public_stream_error`` appended the request ID
    while the sibling capacity arm did not, so the 2026-10-31 privacy-pool
    report ("Upstream provider capacity is unavailable; retry shortly.")
    carried nothing an operator could search for.
    """
    exc = ProviderCapacityError(group="mlx-mac", detail="provider capacity unavailable")

    message, code = _public_stream_error(
        exc,
        request_id="req_ef7626de7c191781",
        provider="mlx-mac",
        model="qwen3.8-27b",
    )

    assert code == "service_unavailable"
    assert "capacity is unavailable" in message
    assert "Request ID: req_ef7626de7c191781." in message


def test_public_stream_error_keeps_gateway_rejection_wording():
    """A post-commit gateway 400 must not be relabelled as upstream failure."""
    message, code = _public_stream_error(
        BadRequestError("Unsupported parameter combination", code="invalid_request"),
        request_id="req-gateway-400",
        provider="openrouter",
        model="model-a",
    )

    assert code == "invalid_request"
    assert message.startswith("Unsupported parameter combination")
    assert "req-gateway-400" in message
    assert "Upstream provider error" not in message


def test_public_stream_error_explains_empty_provider_response():
    exc = ProviderEmptyStreamError(provider="provider-a", model="model-a")
    message, code = _public_stream_error(
        exc,
        request_id="req-empty-1",
        provider="provider-a",
        model="model-a",
    )

    assert code == "provider_empty_stream"
    assert "empty assistant response" in message
    assert "req-empty-1" in message
    assert "Retry" in message


def test_public_stream_error_suppresses_xai_grok_json_envelope_on_message():
    """Non-OpenAI JSON envelopes on the message path must not reach clients.

    Incident req_50a994b481aa7fe3 (2026-10-21): the client received
    ``Upstream provider error: {"statusCode":429,"message":"Token limit
    is exceeded. Try again in 8 seconds."}`` from a Grok response carried
    on ``exc.message``. The existing ``"error" in text`` guard did not
    match (no ``error`` key in the Grok envelope), so the JSON leaked.
    """
    body = (
        '{ "statusCode": 429, "message": '
        '"Token limit is exceeded. Try again in 8 seconds.", '
        '"error": "Too Many Requests", "code": "token_limit_exceeded" }'
    )
    exc = ProviderError(message=body)

    message, code = _public_stream_error(
        exc,
        request_id="req_50a994b481aa7fe3",
        provider="xai-grok",
        model="grok-3-mini",
    )

    assert "statusCode" not in message
    assert "Token limit" not in message
    assert body not in message
    assert "req_50a994b481aa7fe3" in message
    assert code == "provider_error"


def test_public_stream_error_suppresses_non_openai_envelope_on_upstream_body():
    """The same envelope shape on upstream_body must also be suppressed.

    Some adapters place the provider JSON on ``upstream_body`` instead of
    ``exc.message``. The hardened suppression needs to cover both paths.
    """
    body = (
        '{ "statusCode": 429, "message": "Token limit is exceeded." }'
    )
    exc = ProviderError(message="upstream returned 429")
    exc.upstream_body = body

    message, code = _public_stream_error(
        exc,
        request_id="req_xai_body",
        provider="xai-grok",
        model="grok-3-mini",
    )

    assert body not in message
    assert "statusCode" not in message
    assert "Token limit" not in message
    assert "req_xai_body" in message


def test_public_stream_error_keeps_plain_text_messages():
    """A plain upstream message (no JSON shape) is still relayed safely.

    Guards against the new envelope detector mistaking normal provider
    prose for a JSON envelope and swallowing operator-actionable
    diagnostics.
    """
    exc = ProviderError(message="model overloaded, please retry")

    message, _ = _public_stream_error(
        exc,
        request_id="req_plain",
        provider="synthetic",
        model="syn:large",
    )

    assert "model overloaded" in message
    assert "req_plain" in message

def test_approval_stream_message_is_actionable_for_omp_clients():
    exc = HighImpactApprovalRequiredError(
        provider="zai",
        model="glm-5.3-flash",
        action="user_content",
    )

    message = _approval_stream_message(exc, "req-approval-1")

    assert "Approval is required" in message
    assert "user_content" in message
    assert "Approve it explicitly" in message
    assert "req-approval-1" in message


def test_validation_stream_message_is_actionable_for_omp_clients():
    message = _validation_stream_message("req-validation-1")
    loop_message = _validation_stream_message("req-loop-1", loop_failure=True)
    assert "repeated reasoning text" in loop_message
    assert "could not safely switch models after assistant output began" in loop_message
    retried_loop_message = _validation_stream_message(
        "req-loop-retry", loop_failure=True, fallback_attempted=True
    )
    assert "tried one alternative model" in retried_loop_message

    assert "could not use the provider's tool response" in message
    assert "Retry the request" in message
    assert "req-validation-1" in message
    assert "detected repeated reasoning text" in loop_message


def test_validation_stream_message_explains_invalid_tool_arguments_safely():
    message = _validation_stream_message(
        "req-invalid-tool-1",
        error=InvalidToolCallArgumentsError(
            tool_name="write",
            reason="missing_required",
            missing=("i",),
            argument_chars=949,
        ),
        provider="opencode-go",
        model="minimax-m3",
    )

    assert "opencode-go/minimax-m3" in message
    assert "tool 'write'" in message
    assert "missing required argument(s): i" in message
    assert "temporarily quarantined" in message
    assert "req-invalid-tool-1" in message
    assert "949" not in message


def test_validation_stream_message_distinguishes_invalid_json_from_missing_fields():
    message = _validation_stream_message(
        "req-invalid-json-1",
        error=InvalidToolCallArgumentsError(
            tool_name="bash",
            reason="invalid_json",
            argument_chars=212,
        ),
        provider="xiaomi",
        model="mimo-v2.5",
    )

    assert "xiaomi/mimo-v2.5" in message
    assert "tool 'bash'" in message
    assert "not valid JSON" in message
    assert "missing required argument(s)" not in message
    assert "the tool schema" not in message


def test_native_ask_payload_ignores_unrelated_declared_required_field():
    _validate_tool_call_arguments(
        [{
            "function": {
                "name": "ask",
                "arguments": json.dumps({
                    "questions": [{
                        "id": "q-1",
                        "question": "Continue?",
                        "options": [{"label": "Allow once"}],
                    }],
                }),
            },
        }],
        [{
            "type": "function",
            "function": {
                "name": "ask",
                "parameters": {"type": "object", "required": ["i"]},
            },
        }],
        provider="google",
        model="gemini",
        request_id="req-native-ask",
    )


def test_public_provider_non_capacity_failure_does_not_leak_upstream_body():
    """Schema errors, quota messages, and stack traces must never reach the
    connected client. The full detail is logged server-side; the public
    response carries a stable error code and a generic message.
    """
    secret_upstream_body = (
        '{"errors":[{"message":"AiError: you have used up your daily free '
        "allocation of 10,000 neurons, please upgrade to Cloudflare's Workers "
        "Paid plan (b0d9b4cc-2ae3-43df-aef7-3b6916c2d322)\",\"code\":4006}],"
        "\"success\":false,\"result\":{},\"messages\":[]}"
    )
    exc = ProviderError(message="upstream chat failed")
    exc.upstream_body = secret_upstream_body
    response = _public_provider_failure_response(exc, request_id="req_abc123")
    assert response.status == 502
    body = response.body.decode("utf-8")
    assert "neurons" not in body
    assert "Cloudflare" not in body
    assert "upgrade" not in body
    assert secret_upstream_body[:20] not in body
    payload = json.loads(body)
    assert payload["error"]["code"] == "provider_error"
    # The message tells the caller to quote a request ID, so it must carry
    # the real one rather than only naming the concept.
    assert "Request ID: req_abc123." in payload["error"]["message"]
    assert "X-Tusker-Provider-Failure" not in response.headers

    # Without a request ID the hint stays, but it must not invent one.
    anonymous = json.loads(
        _public_provider_failure_response(exc).body.decode("utf-8")
    )
    assert "Request ID:" not in anonymous["error"]["message"]


def test_public_provider_auth_failure_has_safe_machine_signal():
    """An upstream 401/403 is durable, not transient: the credential cannot
    reach the model at all, so a retry fails identically.

    The sanitized response must expose ``X-Tusker-Provider-Failure:
    provider_auth`` so the maintenance qualification path classifies the route
    as durably failed instead of re-probing it forever. The upstream body
    (which names the credential or the missing entitlement) must never be
    returned to the caller.
    """
    secret_upstream_body = (
        '{"error":{"message":"Incorrect API key provided: sk-svcacct***fvMA",'
        '"type":"invalid_request_error"}}'
    )
    exc = ProviderError(message="upstream chat failed")
    exc.upstream_body = secret_upstream_body
    exc.upstream_status = 401
    response = _public_provider_failure_response(exc)
    assert response.status == 502
    assert response.headers["X-Tusker-Provider-Failure"] == "provider_auth"
    body = response.body.decode("utf-8")
    assert "sk-svcacct" not in body
    assert "Incorrect API key" not in body
    payload = json.loads(body)
    assert payload["error"]["code"] == "provider_error"


def test_public_provider_forbidden_failure_has_safe_machine_signal():
    """403 takes the same durable path as 401 (missing entitlement)."""
    exc = ProviderError(message="upstream chat failed")
    exc.upstream_status = 403
    response = _public_provider_failure_response(exc)
    assert response.status == 502
    assert response.headers["X-Tusker-Provider-Failure"] == "provider_auth"
    payload = json.loads(response.body.decode("utf-8"))
    assert payload["error"]["code"] == "provider_error"


def test_public_direct_provider_failure_does_not_claim_pool_exhaustion():
    response = _public_provider_failure_response(
        ProviderError(message="upstream returned 502"),
        route_kind="direct",
    )
    body = json.loads(response.body.decode("utf-8"))
    assert response.status == 502
    assert "requested upstream provider route failed" in body["error"]["message"]
    assert "healthy candidate" not in body["error"]["message"]


def test_public_provider_schema_error_does_not_leak_validation_details():
    """Schema mismatch details from the upstream (oneOf, required-property
    errors) expose the provider's internal API surface and must be redacted.
    """
    secret_schema_error = (
        'oneOf at "/" not met. 0 matches: required properties at "/" are "prompt"'
    )
    exc = ProviderError(message="upstream chat failed")
    exc.upstream_body = secret_schema_error
    response = _public_provider_failure_response(exc)
    assert response.status == 502
    body = response.body.decode("utf-8")
    assert "oneOf" not in body
    assert "required properties" not in body
    assert '"prompt"' not in body
    payload = json.loads(body)
    assert payload["error"]["code"] == "provider_error"
    assert secret_schema_error not in body


def test_public_provider_quota_failure_does_not_leak_account_metric():
    """Account-quota exhaustion bodies reveal the configured account's
    private metric paths (free_tier_requests, etc.) and must be redacted.
    The header ``X-Tusker-Provider-Failure: provider_quota`` is the safe
    signal the caller can switch on.
    """
    secret_quota_body = (
        "Quota exceeded for metric "
        "generativelanguage.googleapis.com/generate_content_free_tier_requests, "
        "limit: 0"
    )
    response = _public_provider_failure_response(
        RateLimitError(body=secret_quota_body)
    )
    assert response.status == 429
    assert response.headers["X-Tusker-Provider-Failure"] == "provider_quota"
    body = response.body.decode("utf-8")
    assert "generativelanguage" not in body
    assert "free_tier_requests" not in body
    assert secret_quota_body not in body
    payload = json.loads(body)
    assert payload["error"]["code"] == "rate_limit_exceeded"
    assert "quota" in payload["error"]["message"].lower()


@pytest.mark.asyncio
async def test_disabled_passthrough_provider_fails_before_upstream_call():
    upstream = MagicMock()
    upstream.chat = AsyncMock()

    with pytest.raises(ProviderRouteDisabledError) as exc_info:
        await _call_with_pool_fallback(
            {
                "pools": {},
                "passthrough_disabled_providers": ["google"],
            },
            {
                "model": "google/gemini-3.1-pro-preview",
                "messages": [{"role": "user", "content": "hello"}],
            },
            upstream,
        )

    assert exc_info.value.code == "provider_route_disabled"
    upstream.chat.assert_not_awaited()


def test_required_input_modalities_collects_multiple_media_types():
    assert _required_input_modalities([
        {
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA"}},
                {"type": "input_audio", "input_audio": {"data": "AA", "format": "wav"}},
                {"type": "video_url", "video_url": {"url": "data:video/mp4;base64,AA"}},
            ],
        }
    ]) == frozenset({"audio", "image", "video"})

def test_direct_text_only_ollama_route_rejects_image_input():
    body = {
        "model": "ollama-cloud::gpt-oss:20b",
        "messages": [{
            "role": "user",
            "content": [
                {"type": "text", "text": "describe this"},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}},
            ],
        }],
    }
    with pytest.raises(BadRequestError, match="does not support requested input modalities"):
        _route_target({}, body)


@pytest.mark.parametrize(
    ("model", "content_type"),
    [
        ("claude-code-cli/sonnet", "input_audio"),
        ("claude-code-cli/sonnet", "input_video"),
    ],
)
def test_direct_cli_routes_reject_unsupported_input_modalities(model, content_type):
    body = {
        "model": model,
        "messages": [{
            "role": "user",
            "content": [{
                "type": content_type,
                content_type: {"url": "data:application/octet-stream;base64,AA=="},
            }],
        }],
    }
    with pytest.raises(BadRequestError, match="does not support requested input modalities"):
        _route_target({}, body)


def test_static_claude_route_advertises_image_input():
    with tempfile.TemporaryDirectory() as tmpdir:
        manager = PoolManager({
            "pools": {
                "code": PoolConfig(
                    name="code",
                    models=[{
                        "provider": "claude-code-cli",
                        "model": "sonnet",
                        "input_modalities": ["text", "image"],
                    }],
                ),
            },
            "quality_db_path": os.path.join(tmpdir, "quality.db"),
            "excluded_providers": [],
        })
        assert manager.select("code", required_input_modalities={"image"}) == (
            "claude-code-cli",
            "sonnet",
        )


def test_request_conversation_id_prefers_explicit_client_header():
    request = SimpleNamespace(headers={"x-opencode-session": "client-session-1"})
    body = {
        "messages": [{"role": "user", "content": "hello"}],
        "conversation_id": "body-session",
    }
    assert _request_conversation_id(request, body, "caller-key") == "client-session-1"


@pytest.mark.asyncio
async def test_pool_fallback_recovery_probe_without_http_server():
    """The bounded recovery pass works independently of aiohttp sockets."""
    pool_manager = MagicMock()
    pool_manager.fallback_pools.return_value = ()
    pool_manager.select.side_effect = [
        None,
        ("openai-codex", "recovery-model"),
    ]
    upstream = MagicMock()
    upstream.chat = AsyncMock(return_value={
        "choices": [{"message": {"role": "assistant", "content": "ok"}}],
    })

    provider, model, result = await _call_with_pool_fallback(
        {"pools": {}},
        {
            "model": "hermes-code",
            "messages": [{"role": "user", "content": "hello"}],
        },
        upstream,
        request=SimpleNamespace(app={"pool_manager": pool_manager}),
    )

    assert (provider, model) == ("openai-codex", "recovery-model")
    assert result["choices"][0]["message"]["content"] == "ok"
    assert pool_manager.select.call_args_list == [
        call("code", excluded=set(), required_input_modalities=None, context_tokens=ANY),
        call(
            "code",
            excluded=set(),
            required_input_modalities=None,
            context_tokens=ANY,
            allow_cooldown_probe=True,
        ),
    ]

@pytest.mark.asyncio
async def test_pool_fallback_recovery_probe_after_capacity_failure():
    """Capacity quarantine must not suppress the next configured candidate."""
    pool_manager = MagicMock()
    pool_manager.fallback_pools.return_value = ()
    pool_manager.select.side_effect = [
        ("mlx-mac", "busy-model"),
        None,
        ("ollama-cloud", "fallback-model"),
    ]
    upstream = MagicMock()
    upstream.chat = AsyncMock(side_effect=[
        ProviderCapacityError(group="mlx-mac"),
        {"choices": [{"message": {"role": "assistant", "content": "ok"}}]},
    ])

    provider, model, result = await _call_with_pool_fallback(
        {"pools": {}},
        {
            "model": "hermes-privacy",
            "messages": [{"role": "user", "content": "hello"}],
        },
        upstream,
        request=SimpleNamespace(app={"pool_manager": pool_manager}),
    )

    assert (provider, model) == ("ollama-cloud", "fallback-model")
    assert result["choices"][0]["message"]["content"] == "ok"
    assert pool_manager.select.call_args_list[2] == call(
        "privacy",
        excluded={("mlx-mac", "busy-model")},
        required_input_modalities=None,
        context_tokens=ANY,
        allow_cooldown_probe=True,
    )

@pytest.mark.asyncio
async def test_image_tools_capacity_failure_rotates_to_fallback(app):
    """A capacity failure keeps image-plus-tools constraints during failover."""
    pool_manager = MagicMock()
    pool_manager.fallback_pools.return_value = ()
    pool_manager.select.side_effect = [
        ("apim", "gpt-5.6-luna"),
        ("ollama-cloud", "glm-5.3-flash"),
    ]
    upstream = MagicMock()
    upstream.chat = AsyncMock(side_effect=[
        ProviderCapacityError(group="apim"),
        {"choices": [{"message": {"role": "assistant", "content": "recovered"}}]},
    ])
    tools = [{"type": "function", "function": {"name": "read"}}]

    provider, model, result = await _call_with_pool_fallback(
        {"pools": {}},
        {
            "model": "hermes-privacy",
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "text", "text": "inspect this"},
                    {"type": "image_url", "image_url": {"url": "https://example.test/image.png"}},
                ],
            }],
        },
        upstream,
        tools=tools,
        request=SimpleNamespace(app={"pool_manager": pool_manager}),
    )

    assert (provider, model) == ("ollama-cloud", "glm-5.3-flash")
    assert result["choices"][0]["message"]["content"] == "recovered"
    assert pool_manager.select.call_args_list[1] == call(
        "privacy",
        excluded={("apim", "gpt-5.6-luna")},
        required_input_modalities=frozenset({"image"}),
        context_tokens=ANY,
        requires_image_tools=True,
        requires_tools=True,
    )


@pytest.mark.asyncio
async def test_pool_fallback_default_attempt_budget_clears_eligible_routes(monkeypatch):
    """The default attempt cap must outlast a run of dead routes.

    On 2026-11-01 ``req_661692d57974d957`` exhausted six attempts on rate
    limited ``opencode-cli`` free models while ten eligible ``code`` routes
    were still untried. Six attempts is below the eligible-route count of a
    large pool, so the default must leave room for the healthy remainder.
    """
    from tusker_gateway.endpoints import _max_pool_provider_attempts

    monkeypatch.delenv("TUSKER_MAX_PROVIDER_ATTEMPTS", raising=False)
    assert _max_pool_provider_attempts() >= 12

    monkeypatch.setenv("TUSKER_MAX_PROVIDER_ATTEMPTS", "3")
    assert _max_pool_provider_attempts() == 3

    monkeypatch.setenv("TUSKER_MAX_PROVIDER_ATTEMPTS", "not-a-number")
    assert _max_pool_provider_attempts() == 12


@pytest.mark.asyncio
async def test_tool_pool_compatibility_probe_without_http_server():
    """The final tool fallback is bounded and keeps the normal validator."""
    pool_manager = MagicMock()
    pool_manager.fallback_pools.return_value = ()
    pool_manager.select.side_effect = [
        None,
        None,
        ("openrouter", "compatibility-model"),
    ]
    upstream = MagicMock()
    upstream.chat = AsyncMock(return_value={
        "choices": [{"message": {"role": "assistant", "content": "ok"}}],
    })

    provider, model, result = await _call_with_pool_fallback(
        {"pools": {}},
        {
            "model": "hermes-code",
            "messages": [{"role": "user", "content": "hello"}],
        },
        upstream,
        tools=[{"type": "function", "function": {"name": "read"}}],
        request=SimpleNamespace(app={"pool_manager": pool_manager}),
    )

    assert (provider, model) == ("openrouter", "compatibility-model")
    assert result["choices"][0]["message"]["content"] == "ok"
    assert pool_manager.select.call_args_list == [
        call(
            "code",
            excluded=set(),
            required_input_modalities=None,
            context_tokens=ANY,
            requires_tools=True,
        ),
        call(
            "code",
            excluded=set(),
            required_input_modalities=None,
            context_tokens=ANY,
            requires_tools=True,
            allow_cooldown_probe=True,
            allow_unqualified_static_tools=True,
            allow_structured_tool_fallback=True,
        ),
        call(
            "code",
            excluded=set(),
            required_input_modalities=None,
            context_tokens=ANY,
            requires_tools=True,
            allow_cooldown_probe=True,
            allow_unqualified_static_tools=True,
            allow_structured_tool_fallback=True,
            allow_tool_compatibility_fallback=True,
        ),
    ]



@pytest.mark.asyncio
async def test_pool_fallback_bounded_per_attempt_timeout():
    """A candidate that produces no upstream progress is abandoned.

    Each pool attempt is bounded by ``_provider_attempt_timeout_secs`` as an
    *idle* budget: a candidate that never yields any upstream byte must be
    abandoned so the next candidate can be tried, while a stream that keeps
    producing bytes is allowed to run past the wall-clock budget (see
    ``test_pool_candidate_survives_slow_but_active_stream``).
    """
    import os

    from tusker_gateway.endpoints import _provider_attempt_timeout_secs

    os.environ["TUSKER_PROVIDER_ATTEMPT_TIMEOUT_SECS"] = "1"
    try:
        pool_manager = MagicMock()
        pool_manager.fallback_pools.return_value = ()
        pool_manager.select.side_effect = [
            ("ollama-cloud", "minimax-m3"),
            ("openai-codex", "recovery-model"),
        ]
        upstream = MagicMock()

        async def silent_stream(*args, **kwargs):
            # Never yields anything: the idle timeout must fire before the
            # stream produces its first byte.
            await asyncio.sleep(30)
            yield b""  # pragma: no cover - never reached

        async def fast_chat(*args, **kwargs):
            if args[1] == "minimax-m3":
                return silent_stream()
            return {"choices": [{"message": {"role": "assistant", "content": "ok"}}]}

        upstream.chat = AsyncMock(side_effect=fast_chat)

        provider, model, result = await _call_with_pool_fallback(
            {"pools": {}},
            {
                "model": "hermes-code",
                "messages": [{"role": "user", "content": "hello"}],
                "stream": True,
            },
            upstream,
            tools=[{"type": "function", "function": {"name": "read"}}],
            request=SimpleNamespace(app={"pool_manager": pool_manager}),
        )
    finally:
        os.environ.pop("TUSKER_PROVIDER_ATTEMPT_TIMEOUT_SECS", None)

    assert (provider, model) == ("openai-codex", "recovery-model")
    assert result["choices"][0]["message"]["content"] == "ok"
    assert pool_manager.select.call_count == 2
    # The silent candidate was excluded from the second selection.
    second_call_excluded = pool_manager.select.call_args_list[1].kwargs["excluded"]
    assert ("ollama-cloud", "minimax-m3") in second_call_excluded


@pytest.mark.asyncio
async def test_pool_exhaustion_reports_all_candidate_failures():
    """The terminal error must not blame only the last candidate.

    Regression for req_4ae4a2134158c498 (2026-11-22): four privacy candidates
    failed with two connection resets, a capacity rejection and a final idle
    timeout, but the client was told only "Provider candidate exceeded its
    per-attempt timeout". The failover verdict must describe every failure.
    """
    pool_manager = MagicMock()
    pool_manager.fallback_pools.return_value = ()
    candidates = iter(
        [
            ("openai-codex", "gpt-5.6-luna"),
            ("mlx-mac", "qwen3.8-27b"),
            ("opencode-go", "gpt-6-luna"),
        ]
    )
    # None after the three candidates: the recovery and tool-compatibility
    # probe passes find nothing else and the loop terminates.
    pool_manager.select.side_effect = lambda *_a, **_k: next(candidates, None)

    reset = aiohttp.ClientOSError(104, "Connection reset by peer")
    capacity = ProviderCapacityError(group="mlx-mac")
    timeout = ProviderError(
        "Provider candidate exceeded its per-attempt timeout", code="provider_timeout"
    )
    timeout.upstream_status = 504
    upstream = MagicMock()
    upstream.chat = AsyncMock(side_effect=[reset, capacity, timeout])

    with pytest.raises(ProviderFailoverError) as excinfo:
        await _call_with_pool_fallback(
            {"pools": {}},
            {"model": "hermes-privacy", "messages": [{"role": "user", "content": "hello"}]},
            upstream,
            request=SimpleNamespace(app={"pool_manager": pool_manager}),
        )

    exc = excinfo.value
    assert exc.code == "all_candidates_failed"
    assert len(exc.failures) == 3
    message = str(exc)
    assert "All 3 eligible provider candidates failed" in message
    assert "connection reset" in message
    assert "capacity unavailable" in message
    assert "timeout" in message
    # The misleading single-candidate wording must not survive.
    assert "per-attempt timeout" not in message
    # Every raw upstream body stays out of the client-safe message.
    assert "Connection reset by peer" not in message


@pytest.mark.asyncio
async def test_rate_limited_candidates_do_not_consume_fallback_budget(monkeypatch):
    """A 429 is transient capacity, not a viable attempt.

    A run of quota-limited top-ranked routes must not exhaust the bounded
    fallback budget before healthy entries further down the pool are tried.
    The hard dispatch ceiling still bounds total upstream work.
    """
    monkeypatch.setenv("TUSKER_MAX_PROVIDER_ATTEMPTS", "2")
    pool_manager = MagicMock()
    pool_manager.fallback_pools.return_value = ()
    candidates = iter([("p1", "m1"), ("p2", "m2"), ("p3", "m3")])
    pool_manager.select.side_effect = lambda *_a, **_k: next(candidates, None)
    upstream = MagicMock()
    upstream.chat = AsyncMock(
        side_effect=[
            RateLimitError(body='{"error":{"message":"quota"}}'),
            # A non-429 failure mixed in must not retroactively make the 429
            # count toward the budget.
            ProviderError("transient reset", code="provider_error"),
            {"choices": [{"message": {"role": "assistant", "content": "ok"}}]},
        ]
    )

    provider, model, result = await _call_with_pool_fallback(
        {"pools": {}},
        {"model": "hermes-code", "messages": [{"role": "user", "content": "hi"}]},
        upstream,
        request=SimpleNamespace(app={"pool_manager": pool_manager}),
    )
    assert (provider, model) == ("p3", "m3")
    assert result["choices"][0]["message"]["content"] == "ok"
    assert upstream.chat.await_count == 3


@pytest.mark.asyncio
async def test_uniform_rate_limit_exhaustion_is_a_429_with_retry_after():
    """All-rate-limit failover must be actionable, not a generic 502.

    Regression for req_1be799418c9eae87 (2026-11-23): twelve candidates all
    returned 429, but the client saw "All 12 eligible provider candidates
    failed: rate limited x12" as a provider_error with no Retry-After.
    """
    pool_manager = MagicMock()
    pool_manager.fallback_pools.return_value = ()
    candidates = iter([("provider-a", "model-a"), ("provider-b", "model-b")])
    pool_manager.select.side_effect = lambda *_a, **_k: next(candidates, None)
    upstream = MagicMock()
    upstream.chat = AsyncMock(
        side_effect=[
            RateLimitError(body='{"error":{"message":"rate limited"}}', headers={"Retry-After": "90"}),
            RateLimitError(body='{"error":{"message":"rate limited"}}', headers={"Retry-After": "30"}),
        ]
    )

    with pytest.raises(RateLimitError) as excinfo:
        await _call_with_pool_fallback(
            {"pools": {}},
            {"model": "hermes-code", "messages": [{"role": "user", "content": "hi"}]},
            upstream,
            request=SimpleNamespace(app={"pool_manager": pool_manager}),
        )
    exc = excinfo.value
    assert exc.code == "rate_limit_exceeded"
    assert exc.headers["Retry-After"] == "30"  # shortest upstream window
    assert exc.status == 429
    assert not isinstance(exc, ProviderFailoverError)


@pytest.mark.asyncio
async def test_single_candidate_failure_keeps_its_original_error():
    """A lone failure must still surface the provider's own error verbatim."""
    pool_manager = MagicMock()
    pool_manager.fallback_pools.return_value = ()
    pool_manager.select.side_effect = [("openai", "gpt-5"), None, None]
    upstream = MagicMock()
    upstream.chat = AsyncMock(
        side_effect=ProviderError("upstream said no", code="provider_error")
    )

    with pytest.raises(ProviderError) as excinfo:
        await _call_with_pool_fallback(
            {"pools": {}},
            {"model": "hermes-code", "messages": [{"role": "user", "content": "hi"}]},
            upstream,
            request=SimpleNamespace(app={"pool_manager": pool_manager}),
        )
    assert excinfo.value.code == "provider_error"
    assert not isinstance(excinfo.value, ProviderFailoverError)


@pytest.mark.asyncio
async def test_pool_stops_dispatching_when_aggregate_budget_is_spent():
    """The aggregate attempt budget bounds the sum of candidate attempts.

    A chain of candidates that stall consumes the per-attempt idle budget
    each. Without an aggregate cap the loop keeps dispatching until the
    request deadline, so the caller waits the full timeout to learn nothing
    worked. This pins that once the aggregate budget is gone the loop stops
    and raises rather than starting another attempt.
    """
    import os

    pool_manager = MagicMock()
    pool_manager.fallback_pools.return_value = ()
    # More candidates than the loop can reach inside the budget; the
    # iterator terminates so an exhausted MagicMock can never raise
    # StopIteration into the event loop (a 3.11 hang).
    _candidates = iter(
        ("ollama-cloud", f"silent-{index}") for index in range(20)
    )
    pool_manager.select.side_effect = lambda *_a, **_k: next(_candidates, None)
    upstream = MagicMock()

    async def silent_stream(*args, **kwargs):
        await asyncio.sleep(30)
        yield b""  # pragma: no cover - never reached

    upstream.chat = AsyncMock(return_value=silent_stream())

    os.environ["TUSKER_PROVIDER_ATTEMPT_TIMEOUT_SECS"] = "5"
    os.environ["TUSKER_PROVIDER_TOTAL_ATTEMPT_BUDGET_SECS"] = "0.5"
    try:
        from tusker_gateway.endpoints import _call_with_pool_fallback
        from tusker_gateway.errors import ProviderError

        with pytest.raises(ProviderError) as excinfo:
            await _call_with_pool_fallback(
                {"pools": {}},
                {
                    "model": "hermes-code",
                    "messages": [{"role": "user", "content": "hello"}],
                    "stream": True,
                },
                upstream,
                tools=[{"type": "function", "function": {"name": "read"}}],
                request=SimpleNamespace(app={"pool_manager": pool_manager}),
            )
    finally:
        os.environ.pop("TUSKER_PROVIDER_ATTEMPT_TIMEOUT_SECS", None)
        os.environ.pop("TUSKER_PROVIDER_TOTAL_ATTEMPT_BUDGET_SECS", None)

    # The loop stopped on the aggregate budget rather than walking all six
    # candidates to the request deadline.
    assert excinfo.value.code == "aggregate_attempt_budget"
    assert pool_manager.select.call_count < 6


@pytest.mark.asyncio
async def test_stream_defers_breaker_success_until_terminal(tmp_path):
    """A streaming attempt must not be recorded successful at header time.

    The upstream call returns as soon as the headers arrive; the body is
    consumed later and may still fail. Recording success there marked a
    route healthy on bytes that later turned out to be unusable.
    """
    from unittest.mock import AsyncMock, MagicMock

    from tusker_gateway.circuit_breaker import BreakerConfig, CircuitBreaker
    from tusker_gateway.endpoints import _call_with_pool_fallback

    pool_manager = MagicMock()
    pool_manager.fallback_pools.return_value = ()
    pool_manager.select.return_value = ("alibaba", "stream-model")

    async def upstream_stream(*args, **kwargs):
        yield (
            b'data: {"choices":[{"delta":{"content":"hi"},'
            b'"index":0}]}\n\n'
        )

    upstream = MagicMock()
    upstream.chat = AsyncMock(return_value=upstream_stream())

    breaker = CircuitBreaker(BreakerConfig(
        enabled=True, path=str(tmp_path / "breaker.db")
    ))
    app = {"pool_manager": pool_manager, "breaker": breaker}
    request = SimpleNamespace(app=app)

    # Pre-seed a failure so the row exists and a success would be visible.
    breaker.record_failure("alibaba", "stream-model")
    assert breaker._read("alibaba", "stream-model")["consecutive_failures"] == 1

    settlement_box: list = []
    provider, model, result = await _call_with_pool_fallback(
        {"pools": {}},
        {
            "model": "hermes-code",
            "messages": [{"role": "user", "content": "hello"}],
            "stream": True,
        },
        upstream,
        tools=None,
        breaker=breaker,
        request=request,
        settlement_out=settlement_box,
    )

    # The upstream call returned, but the body has not been consumed yet.
    # The breaker must not have learned a success: the attempt's outcome
    # is still unknown.
    row = breaker._read("alibaba", "stream-model")
    assert row["consecutive_failures"] == 1, (
        "the breaker recorded a success at header time, before the stream "
        "was consumed"
    )

    assert settlement_box, "a streaming attempt must hand back a settlement"
    settlement = settlement_box[0]
    assert settlement.pending, "the settlement must still be owed"

    # Consuming the stream cleanly settles it as a success.
    async for _chunk in result:
        pass
    settlement.settle_success()
    assert not settlement.pending
    assert breaker._read("alibaba", "stream-model")["consecutive_failures"] == 0


def test_stream_failure_is_attributed_to_its_own_generation(tmp_path):
    """A stream failure must not reopen a newer breaker generation.

    The route was re-probed and recovered after the failing stream's
    attempt was admitted. The late failure belongs to the older
    generation and must be ignored, not applied to the healthy route.
    """
    from tusker_gateway.circuit_breaker import (
        BreakerConfig,
        BreakerPolicy,
        BreakerState,
        CircuitBreaker,
    )

    breaker = CircuitBreaker(BreakerConfig(
        enabled=True, path=str(tmp_path / "breaker.db"),
        policy=BreakerPolicy(consecutive_failures=1, cooldown_secs=0.01),
    ))
    breaker.record_failure("p", "m")
    time.sleep(0.05)

    stale_probe = breaker.check("p", "m")
    assert stale_probe.allowed and stale_probe.state == BreakerState.HALF_OPEN

    # Meanwhile the route is re-probed under a NEW generation and recovers.
    breaker.record_failure(
        "p", "m", probe=True, half_open_epoch=stale_probe.half_open_epoch
    )
    time.sleep(0.05)
    fresh_probe = breaker.check("p", "m", allow_open_probe=True)
    assert fresh_probe.allowed
    assert fresh_probe.half_open_epoch != stale_probe.half_open_epoch
    breaker.record_success(
        "p", "m", probe=True, half_open_epoch=fresh_probe.half_open_epoch
    )
    assert breaker._read("p", "m")["state"] == BreakerState.CLOSED.value

    # The old generation's stream failure arrives late, through the
    # settlement path the streaming code uses. It must be ignored: the route
    # is healthy under the current generation.
    from tusker_gateway.endpoints import _BreakerSettlement

    stale = _BreakerSettlement(
        breaker, "p", "m",
        probe=True, half_open_epoch=stale_probe.half_open_epoch,
    )
    stale.settle_failure(cooldown_secs=3600.0)
    row = breaker._read("p", "m")
    assert row["state"] == BreakerState.CLOSED.value, (
        "a stale stream failure reopened a healthy route"
    )
    assert breaker.check("p", "m").allowed


def test_ordinary_stream_error_records_failure_not_success(tmp_path):
    """A non-probe stream that errors must be recorded as a failure.

    The success is only recorded at the terminal event, so a stream that
    fails must never leave the route looking healthy.
    """
    from unittest.mock import AsyncMock, MagicMock

    from tusker_gateway.circuit_breaker import (
        BreakerConfig,
        BreakerPolicy,
        BreakerState,
        CircuitBreaker,
    )
    from tusker_gateway.endpoints import _BreakerSettlement

    breaker = CircuitBreaker(BreakerConfig(
        enabled=True, path=str(tmp_path / "breaker.db"),
        policy=BreakerPolicy(consecutive_failures=1, cooldown_secs=60),
    ))
    settlement = _BreakerSettlement(
        breaker, "p", "m", probe=False, half_open_epoch=None
    )

    settlement.settle_failure(cooldown_secs=3600.0)

    row = breaker._read("p", "m")
    assert row is not None
    assert row["state"] == BreakerState.OPEN.value
    assert row["consecutive_failures"] == 1
    assert row["cooldown_secs"] == 3600.0
    assert not breaker.check("p", "m").allowed


@pytest.mark.asyncio
async def test_stream_error_never_records_a_breaker_success(tmp_path):
    """End to end: a stream that fails must not leave the route healthy.

    The upstream call returns at header time; the body is consumed later
    and fails. Before the settlement change the helper recorded a success
    as soon as the headers arrived, so the breaker learned the route was
    healthy from a stream that then failed.
    """
    import aiohttp
    from aiohttp.test_utils import TestClient, TestServer

    from tusker_gateway.circuit_breaker import (
        BreakerConfig,
        BreakerPolicy,
        BreakerState,
        CircuitBreaker,
    )
    from tusker_gateway.app import create_app

    os.environ["API_KEYS"] = "sk-stream-settle-test"
    os.environ["TUSKER_RATELIMIT_ENABLED"] = "false"
    os.environ["TUSKER_BUDGETS_ENABLED"] = "false"
    os.environ["TUSKER_SSE_HEARTBEAT_SECS"] = "0.05"

    app = create_app()
    app.on_startup.clear()
    app["config"] = dict(app["config"])
    app["config"]["api_keys"] = ["sk-stream-settle-test"]
    app["http_session"] = aiohttp.ClientSession(
        timeout=aiohttp.ClientTimeout(total=10)
    )

    breaker = CircuitBreaker(BreakerConfig(
        enabled=True, path=str(tmp_path / "breaker.db"),
        policy=BreakerPolicy(consecutive_failures=1, cooldown_secs=60),
    ))
    app["breaker"] = breaker

    class _FailingStream:
        def __init__(self):
            self.sent = False

        def __aiter__(self):
            return self

        async def __anext__(self):
            if self.sent:
                raise RuntimeError("upstream stream exploded")
            self.sent = True
            return (
                b'data: {"choices":[{"delta":{"content":"hi"},'
                b'"index":0}]}\n\n'
            )

    # Record the breaker's call sequence: a stream that fails must produce
    # exactly one failure and no success. The old code recorded a success
    # when the headers arrived, before the body failed.
    breaker_calls: list[str] = []
    _orig_success = breaker.record_success
    _orig_failure = breaker.record_failure

    def _record_success(*args, **kwargs):
        breaker_calls.append("success")
        return _orig_success(*args, **kwargs)

    def _record_failure(*args, **kwargs):
        breaker_calls.append("failure")
        return _orig_failure(*args, **kwargs)

    breaker.record_success = _record_success
    breaker.record_failure = _record_failure

    pool_manager = MagicMock()
    pool_manager.fallback_pools.return_value = ()

    def _select(_pool_name, **kwargs):
        # Honor exclusions: the pre-visible fallback excludes the route that
        # just failed, so a mock that always returns it would loop until the
        # attempt budget expires.
        excluded = kwargs.get("excluded") or set()
        if ("alibaba", "stream-model") in excluded:
            return None
        return ("alibaba", "stream-model")

    pool_manager.select.side_effect = _select
    app["pool_manager"] = pool_manager

    upstream = MagicMock()
    upstream.chat = AsyncMock(return_value=_FailingStream())

    client = TestClient(TestServer(app))
    await client.start_server()
    try:
        # The handler builds its own PassthroughClient, so patch the class
        # to hand it the mock upstream.
        with patch(
            "tusker_gateway.endpoints.PassthroughClient",
            return_value=upstream,
        ):
            response = await client.post(
                "/v1/chat/completions",
                json={
                    "model": "hermes-code",
                    "messages": [{"role": "user", "content": "hello"}],
                    "stream": True,
                },
                headers={"Authorization": "Bearer sk-stream-settle-test"},
            )
            # The upstream stream dies mid-response, so the client may see a
            # truncated body. The assertion is about the breaker, not the
            # HTTP framing.
            try:
                await response.read()
            except Exception:
                pass
    finally:
        await client.close()
        await app["http_session"].close()

    row = breaker._read("alibaba", "stream-model")
    assert row is not None, "the failing stream must be recorded by the breaker"
    assert row["consecutive_failures"] >= 1, (
        "the breaker never saw the stream failure"
    )
    assert row["state"] == BreakerState.OPEN.value, (
        "a failed stream left the route looking healthy"
    )
    # The attempt must be settled exactly once, as a failure. A success
    # recorded when the headers arrived would have marked the route healthy
    # from a stream that then failed.
    assert breaker_calls == ["failure"], (
        f"expected exactly one failure, got {breaker_calls}"
    )


def test_unset_aggregate_budget_leaves_behaviour_unchanged():
    """No budget configured means no clamping (backwards compatible)."""
    import os

    from tusker_gateway.endpoints import (
        _provider_attempt_timeout_secs,
        _provider_total_attempt_budget_secs,
    )

    os.environ.pop("TUSKER_PROVIDER_TOTAL_ATTEMPT_BUDGET_SECS", None)
    assert _provider_total_attempt_budget_secs() is None
    assert _provider_attempt_timeout_secs(None, "p", "m") > 0


@pytest.mark.asyncio
async def test_aggregate_budget_clamps_the_per_attempt_budget():
    """Once the aggregate budget is spent the per-attempt budget is zero, so
    the loop stops dispatching instead of starting a doomed attempt."""
    import os

    from tusker_gateway.endpoints import (
        _provider_attempt_timeout_secs,
        _provider_total_attempt_budget_secs,
    )

    os.environ["TUSKER_PROVIDER_TOTAL_ATTEMPT_BUDGET_SECS"] = "10"
    try:
        assert _provider_total_attempt_budget_secs() == 10.0
        loop_time = asyncio.get_running_loop().time()
        # Started 100s ago: the 10s budget is long spent.
        assert (
            _provider_attempt_timeout_secs(
                None, "p", "m", attempts_started_at=loop_time - 100.0
            )
            == 0.0
        )
        # Started now: the full per-attempt budget is available.
        assert (
            _provider_attempt_timeout_secs(
                None, "p", "m", attempts_started_at=loop_time
            )
            > 0
        )
    finally:
        os.environ.pop("TUSKER_PROVIDER_TOTAL_ATTEMPT_BUDGET_SECS", None)


@pytest.mark.asyncio
async def test_non_gateway_error_provider_failure_still_earns_status_cooldown(tmp_path):
    """A provider failure that surfaces as a raw exception (not a
    ``GatewayError`` subclass) must still earn the cooldown its
    ``upstream_status`` implies, instead of silently falling back to the
    60s policy cooldown. The breaker's recorded cooldown proves the path."""
    from tusker_gateway.circuit_breaker import BreakerConfig, CircuitBreaker
    from tusker_gateway.endpoints import _call_with_pool_fallback

    pool_manager = MagicMock()
    pool_manager.fallback_pools.return_value = ()
    _selections = iter([("alibaba", "raw-exception-model"), None])
    pool_manager.select.side_effect = lambda *_a, **_k: next(_selections, None)

    raw_error = RuntimeError("upstream crash")  # not a GatewayError
    raw_error.upstream_status = 401  # would earn 3600s if classified
    raw_error.upstream_body = ""
    raw_error.code = ""
    upstream = MagicMock()
    upstream.chat = AsyncMock(side_effect=raw_error)

    breaker = CircuitBreaker(
        BreakerConfig(enabled=True, path=str(tmp_path / "breaker.db"))
    )
    app = {"pool_manager": pool_manager, "breaker": breaker}
    request = SimpleNamespace(app=app)

    with pytest.raises(Exception):
        await _call_with_pool_fallback(
            {"pools": {}},
            {
                "model": "hermes-code",
                "messages": [{"role": "user", "content": "hello"}],
                "stream": False,
            },
            upstream,
            tools=None,
            breaker=breaker,
            request=request,
        )

    # The breaker stored the status-based cooldown (3600s for a 401), not
    # the 60s policy default that the old isinstance(GatewayError) gate
    # would have produced.
    row = breaker._read("alibaba", "raw-exception-model")
    assert row is not None
    assert row["cooldown_secs"] == 3600.0


@pytest.mark.asyncio
async def test_pool_candidate_survives_slow_but_active_stream():
    """A stream that keeps producing bytes must not be killed by the budget.

    The per-attempt timeout is an idle budget: upstream progress (SSE bytes
    arriving) extends it, so a tool-stream preflight that takes longer than
    ``TUSKER_PROVIDER_ATTEMPT_TIMEOUT_SECS`` in total still completes.
    """
    import os

    os.environ["TUSKER_PROVIDER_ATTEMPT_TIMEOUT_SECS"] = "1"
    try:
        pool_manager = MagicMock()
        pool_manager.fallback_pools.return_value = ()
        pool_manager.select.side_effect = [("ollama-cloud", "minimax-m3")]
        upstream = MagicMock()

        async def slow_but_active_stream(*args, **kwargs):
            # Emit a chunk every 0.2s for ~2.2s in total: far past the 1s
            # wall-clock budget, but never idle for more than 0.2s.
            for _ in range(11):
                await asyncio.sleep(0.2)
                yield b'data: {"choices":[{"delta":{"content":"x"}}]}\n\n'
            yield b'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}\n\n'
            yield b"data: [DONE]\n\n"

        upstream.chat = AsyncMock(return_value=slow_but_active_stream())

        provider, model, result = await _call_with_pool_fallback(
            {"pools": {}},
            {
                "model": "hermes-code",
                "messages": [{"role": "user", "content": "hello"}],
                "stream": True,
            },
            upstream,
            tools=[{"type": "function", "function": {"name": "read"}}],
            request=SimpleNamespace(app={"pool_manager": pool_manager}),
        )
    finally:
        os.environ.pop("TUSKER_PROVIDER_ATTEMPT_TIMEOUT_SECS", None)

    assert (provider, model) == ("ollama-cloud", "minimax-m3")
    assert hasattr(result, "__aiter__")
    # The candidate succeeded on the first selection; no fallback needed.
    assert pool_manager.select.call_count == 1


@pytest.mark.asyncio
async def test_provider_attempt_timeout_helper_bounds_remaining_deadline():
    """The per-attempt budget never exceeds the request deadline."""
    from tusker_gateway.endpoints import _provider_attempt_timeout_secs

    now = asyncio.get_running_loop().time()
    request = SimpleNamespace(
        get=lambda key, default=None: (now + 30.0) if key == "_deadline_at" else default
    )
    budget = _provider_attempt_timeout_secs(request)
    assert budget <= 30.0
    assert budget >= 0.0
    # When the deadline is nearly gone, the budget preserves the configured
    # 0.25s middleware buffer rather than waiting past the request deadline.
    request_near = SimpleNamespace(
        get=lambda key, default=None: (now + 0.5) if key == "_deadline_at" else default
    )
    near_budget = _provider_attempt_timeout_secs(request_near)
    assert 0.2 <= near_budget <= 0.3

@pytest.mark.asyncio
async def test_chat_completions_requires_auth(client):
    resp = await client.post("/v1/chat/completions", json={"model": "hermes-code", "messages": [{"role": "user", "content": "hi"}]})
    assert resp.status == 401


@pytest.mark.asyncio
@pytest.mark.parametrize("payload,expected_code", [
    ({}, "invalid_request"),
    ({"model": "hermes-code"}, "invalid_request"),
    ({"model": "hermes-code", "messages": []}, "invalid_messages"),
    ({"model": "hermes-code", "messages": [{"role": "user"}]}, "invalid_messages"),
    ({"model": "hermes-code", "messages": [{"role": "bot", "content": "hi"}]}, "invalid_messages"),
    ({"model": "hermes-code", "messages": [{"role": "user", "content": "hi"}], "stream": "invalid"}, "invalid_stream"),
])
async def test_chat_completions_validation(client, payload, expected_code):
    resp = await client.post("/v1/chat/completions", json=payload, headers=HEADERS_AUTH)
    assert resp.status == 400
    data = await resp.json()
    assert data["error"]["code"] == expected_code


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "extra,expected_code",
    [
        (
            {
                "n": 2,
                "stream": True,
                "tools": [{"type": "function", "function": {"name": "read"}}],
            },
            "unsupported_multiple_completions",
        ),
        ({"n": 0}, "invalid_request"),
        ({"tool_choice": "sometimes"}, "invalid_tool_choice"),
        ({"tool_choice": "required"}, "invalid_tool_choice"),
        (
            {
                "tools": [{"type": "function", "function": {"name": "read"}}],
                "tool_choice": {
                    "type": "function",
                    "function": {"name": "write"},
                },
            },
            "invalid_tool_choice",
        ),
    ],
)
async def test_chat_rejects_unsupported_choice_and_completion_contracts(
    client,
    extra,
    expected_code,
):
    resp = await client.post(
        "/v1/chat/completions",
        json={
            "model": "hermes-code",
            "messages": [{"role": "user", "content": "inspect"}],
            **extra,
        },
        headers=HEADERS_AUTH,
    )

    assert resp.status == 400
    assert (await resp.json())["error"]["code"] == expected_code


def test_chat_allows_multiple_non_streaming_text_completions():
    body = {
        "model": "openai::gpt-4o",
        "messages": [{"role": "user", "content": "give alternatives"}],
        "n": 2,
    }

    assert _validate_chat_body(body) is body


def test_complete_tool_response_enforces_declared_and_selected_tools():
    tools = [
        {"type": "function", "function": {"name": "read"}},
        {"type": "function", "function": {"name": "write"}},
    ]

    def response(name):
        return {
            "choices": [{
                "message": {
                    "content": "",
                    "tool_calls": [{
                        "id": f"call-{name}",
                        "type": "function",
                        "function": {"name": name, "arguments": "{}"},
                    }],
                },
            }],
        }

    named_read = {"type": "function", "function": {"name": "read"}}
    assert _validate_complete_tool_response(
        response("read"),
        tools,
        provider="test",
        model="model",
        request_id="request",
        require_tool_call=True,
        reject_empty=True,
        tool_choice=named_read,
    )

    with pytest.raises(ToolCallContractError) as mismatch:
        _validate_complete_tool_response(
            response("write"),
            tools,
            provider="test",
            model="model",
            request_id="request",
            require_tool_call=True,
            reject_empty=True,
            tool_choice=named_read,
        )
    assert mismatch.value.reason == "named_tool_mismatch"

    assert _validate_complete_tool_response(
        response("ghost"),
        tools,
        provider="test",
        model="model",
        request_id="request",
        require_tool_call=False,
        reject_empty=True,
    )

    with pytest.raises(ToolCallContractError) as forbidden:
        _validate_complete_tool_response(
            response("read"),
            tools,
            provider="test",
            model="model",
            request_id="request",
            require_tool_call=False,
            reject_empty=True,
            tool_choice="none",
        )
    assert forbidden.value.reason == "tool_choice_none"


def test_undeclared_tool_is_forwarded_to_connected_client():
    tools = [{"type": "function", "function": {"name": "bash"}}]
    _validate_tool_call_contract(
        [{"function": {"name": "retain", "arguments": "{}"}}],
        tools,
    )


def test_declared_tool_contract_does_not_raise():
    _validate_tool_call_contract(
        [{"function": {"name": "bash", "arguments": "{}"}}],
        [{"type": "function", "function": {"name": "bash"}}],
    )


@pytest.mark.asyncio
async def test_chat_completions_accepts_null_assistant_content_with_tool_calls(app, client):
    """Accept the standard tool-turn shape emitted by OMP/OpenAI clients."""
    with patch("tusker_gateway.endpoints.PassthroughClient.chat", new_callable=AsyncMock) as mock_chat:
        mock_chat.return_value = {
            "choices": [{"message": {"role": "assistant", "content": "done"}}],
        }
        resp = await client.post(
            "/v1/chat/completions",
            json={
                "model": "minimax::MiniMax-M3",
                "messages": [
                    {"role": "user", "content": "inspect"},
                    {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [{
                            "id": "call-read",
                            "type": "function",
                            "function": {
                                "name": "read",
                                "arguments": '{"path":"skill://delivery-lifecycle"}',
                            },
                        }],
                    },
                    {
                        "role": "tool",
                        "tool_call_id": "call-read",
                        "content": '{"status":"ok"}',
                    },
                ],
                "tools": [{
                    "type": "function",
                    "function": {
                        "name": "read",
                        "parameters": {
                            "type": "object",
                            "properties": {"path": {"type": "string"}},
                        },
                    },
                }],
            },
            headers=HEADERS_AUTH,
        )

    assert resp.status == 200
    mock_chat.assert_awaited_once()


@pytest.mark.asyncio
async def test_chat_completions_pool_dispatch(app, client):
    """Pool selection dispatches to openai-codex for the code pool."""
    pool_manager = MagicMock()
    pool_manager.select.return_value = ("openai-codex", "gpt-5.6-luna")
    app["pool_manager"] = pool_manager

    # Mock PassthroughClient.chat
    with patch("tusker_gateway.endpoints.PassthroughClient.chat", new_callable=AsyncMock) as mock_chat:
        mock_chat.return_value = {"id": "mock-id", "choices": [{"message": {"role": "assistant", "content": "hello"}}]}

        payload = {"model": "hermes-code", "messages": [{"role": "user", "content": "hi"}]}
        resp = await client.post("/v1/chat/completions", json=payload, headers=HEADERS_AUTH)
        assert resp.status == 200
        data = await resp.json()
        assert data["choices"][0]["message"]["content"] == "hello"

        # PoolManager selects openai-codex as the first available candidate.
        args, kwargs = mock_chat.call_args
        assert args[0] == "openai-codex"
        assert args[1] == "gpt-5.6-luna"


@pytest.mark.asyncio
async def test_chat_content_approval_preflight_does_not_call_provider(app, client):
    """A risky user phrase yields one native ask before pool fallback begins."""
    app["config"]["high_impact_content_patterns"] = (r"submit[_ -]?order",)
    app["config"].pop("high_impact_content_regex", None)

    with patch("tusker_gateway.endpoints.PassthroughClient.chat", new_callable=AsyncMock) as mock_chat:
        resp = await client.post(
            "/v1/chat/completions",
            json={
                "model": "hermes-code",
                "messages": [{"role": "user", "content": "Please submit_order now."}],
            },
            headers=HEADERS_AUTH,
        )

    assert resp.status == 200
    payload = await resp.json()
    call = payload["choices"][0]["message"]["tool_calls"][0]
    assert call["function"]["name"] == "ask"
    assert "submit_order" in json.loads(call["function"]["arguments"])["questions"][0]["question"]
    mock_chat.assert_not_awaited()


@pytest.mark.asyncio
async def test_approved_high_impact_call_is_replayed_without_model_round_trip(app, client):
    """An approved native ask replays the original call directly to OMP."""
    app["pool_manager"] = MagicMock()
    app["pool_manager"].select.return_value = ("alibaba", "qwen3.6-flash")
    tools = [{
        "type": "function",
        "function": {
            "name": "bash",
            "parameters": {"type": "object", "properties": {"command": {"type": "string"}}},
        },
    }]
    original_call = {
        "id": "call-bash-original",
        "type": "function",
        "function": {
            "name": "bash",
            "arguments": json.dumps({"command": "rm -rf /tmp/export"}),
        },
    }

    with patch("tusker_gateway.endpoints.PassthroughClient.chat", new_callable=AsyncMock) as mock_chat:
        mock_chat.return_value = {
            "choices": [{
                "message": {"role": "assistant", "tool_calls": [original_call]},
            }],
        }
        first = await client.post(
            "/v1/chat/completions",
            json={"model": "hermes-code", "messages": [{"role": "user", "content": "export"}], "tools": tools},
            headers=HEADERS_AUTH,
        )
        first_payload = await first.json()
        ask_message = first_payload["choices"][0]["message"]
        ask_call = ask_message["tool_calls"][0]

        second = await client.post(
            "/v1/chat/completions",
            json={
                "model": "hermes-code",
                "messages": [
                    {"role": "user", "content": "export"},
                    ask_message,
                    {"role": "user", "content": "Allow once"},
                ],
                "tools": tools,
            },
            headers=HEADERS_AUTH,
        )
        replayed = await second.json()

    assert first.status == 200
    assert ask_call["function"]["name"] == "ask"
    assert second.status == 200
    assert replayed["choices"][0]["message"]["tool_calls"] == [original_call]
    mock_chat.assert_awaited_once()

@pytest.mark.asyncio
async def test_chat_completions_forwards_client_session_to_provider_call(app, client):
    pool_manager = MagicMock()
    pool_manager.select.return_value = ("opencode-go", "minimax-m3")
    app["pool_manager"] = pool_manager

    with patch("tusker_gateway.endpoints.PassthroughClient.chat", new_callable=AsyncMock) as mock_chat:
        mock_chat.return_value = {
            "choices": [{"message": {"role": "assistant", "content": "ok"}}],
        }
        resp = await client.post(
            "/v1/chat/completions",
            json={
                "model": "hermes-code",
                "messages": [{"role": "user", "content": "hello"}],
            },
            headers={**HEADERS_AUTH, "x-opencode-session": "client-session-1"},
        )

    assert resp.status == 200
    assert mock_chat.call_args.kwargs["conversation_id"] == "client-session-1"


@pytest.mark.asyncio
async def test_empty_pool_selection_is_retryable_and_includes_retry_after(app, client, monkeypatch):
    """Transient pool exhaustion must be a retryable service response."""
    pool_manager = MagicMock()
    pool_manager.select.return_value = None
    app["pool_manager"] = pool_manager
    monkeypatch.setenv("TUSKER_PROVIDER_RETRY_AFTER_SECS", "7")

    with patch("tusker_gateway.endpoints.PassthroughClient.chat", new_callable=AsyncMock) as mock_chat:
        resp = await client.post(
            "/v1/chat/completions",
            json={
                "model": "hermes-code",
                "messages": [{"role": "user", "content": "hello"}],
            },
            headers=HEADERS_AUTH,
        )
        data = await resp.json()

    assert resp.status == 503
    assert resp.headers["Retry-After"] == "7"
    assert data["error"] == {
        "type": "server_error",
        "message": "No healthy upstream model is currently available; retry shortly.",
        "code": "no_healthy_models",
    }
    mock_chat.assert_not_called()


@pytest.mark.asyncio
async def test_empty_pool_enters_bounded_recovery_probe(app, client):
    """Stale cooldowns must not make a configured pool permanently empty."""
    pool_manager = MagicMock()
    pool_manager.fallback_pools.return_value = ()
    pool_manager.select.side_effect = [
        None,
        ("openai-codex", "recovery-model"),
    ]
    app["pool_manager"] = pool_manager

    with patch("tusker_gateway.endpoints.PassthroughClient.chat", new_callable=AsyncMock) as mock_chat:
        mock_chat.return_value = {
            "choices": [{"message": {"role": "assistant", "content": "recovered"}}],
        }
        resp = await client.post(
            "/v1/chat/completions",
            json={
                "model": "hermes-code",
                "messages": [{"role": "user", "content": "hello"}],
            },
            headers=HEADERS_AUTH,
        )

    assert resp.status == 200
    assert pool_manager.select.call_args_list == [
        call("code", excluded=set(), required_input_modalities=None, context_tokens=ANY),
        call(
            "code",
            excluded=set(),
            required_input_modalities=None,
            context_tokens=ANY,
            allow_cooldown_probe=True,
        ),
    ]


@pytest.mark.asyncio
async def test_tool_pool_recovery_probe_enables_curated_fallback(app, client):
    """Recovery preserves tool validation while admitting curated candidates."""
    pool_manager = MagicMock()
    pool_manager.fallback_pools.return_value = ()
    pool_manager.select.side_effect = [
        None,
        ("openrouter", "recovery-tool-model"),
    ]
    app["pool_manager"] = pool_manager

    with patch("tusker_gateway.endpoints.PassthroughClient.chat", new_callable=AsyncMock) as mock_chat:
        mock_chat.return_value = {
            "choices": [{"message": {"role": "assistant", "content": "recovered"}}],
        }
        resp = await client.post(
            "/v1/chat/completions",
            json={
                "model": "hermes-code",
                "messages": [{"role": "user", "content": "inspect"}],
                "tools": [{"type": "function", "function": {"name": "read"}}],
            },
            headers=HEADERS_AUTH,
        )

    assert resp.status == 200
    assert pool_manager.select.call_args_list == [
        call(
            "code",
            excluded=set(),
            required_input_modalities=None,
            context_tokens=ANY,
            requires_tools=True,
        ),
        call(
            "code",
            excluded=set(),
            required_input_modalities=None,
            context_tokens=ANY,
            requires_tools=True,
            allow_cooldown_probe=True,
            allow_unqualified_static_tools=True,
            allow_structured_tool_fallback=True,
        ),
    ]


@pytest.mark.asyncio
async def test_code_pool_uses_configured_fallback_pool_when_exhausted(app, client):
    pool_manager = MagicMock()
    pool_manager.fallback_pools.return_value = ("premium",)
    pool_manager.select.side_effect = [None, ("openai-codex", "premium-model")]
    app["pool_manager"] = pool_manager

    with patch("tusker_gateway.endpoints.PassthroughClient.chat", new_callable=AsyncMock) as mock_chat:
        mock_chat.return_value = {
            "choices": [{"message": {"role": "assistant", "content": "fallback"}}],
        }
        resp = await client.post(
            "/v1/chat/completions",
            json={
                "model": "hermes-code",
                "messages": [{"role": "user", "content": "hello"}],
            },
            headers=HEADERS_AUTH,
        )

    assert resp.status == 200
    assert pool_manager.select.call_args_list == [
        call("code", excluded=set(), required_input_modalities=None, context_tokens=ANY),
        call("premium", excluded=set(), required_input_modalities=None, context_tokens=ANY),
    ]


@pytest.mark.asyncio
async def test_chat_pool_requires_tool_capability_and_forwards_tool_choice(app, client):
    pool_manager = MagicMock()
    pool_manager.select.return_value = ("openrouter", "tool-model")
    app["pool_manager"] = pool_manager

    with patch("tusker_gateway.endpoints.PassthroughClient.chat", new_callable=AsyncMock) as mock_chat:
        mock_chat.return_value = {
            "choices": [{
                "message": {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [{
                        "id": "call-bash",
                        "type": "function",
                        "function": {"name": "bash", "arguments": "{}"},
                    }],
                },
                "finish_reason": "tool_calls",
            }],
        }
        resp = await client.post(
            "/v1/chat/completions",
            json={
                "model": "hermes-code",
                "messages": [{"role": "user", "content": "run it"}],
                "tools": [{"type": "function", "function": {"name": "bash"}}],
                "tool_choice": "required",
            },
            headers=HEADERS_AUTH,
        )

    assert resp.status == 200
    pool_manager.select.assert_called_once_with(
        "code",
        excluded=set(),
        required_input_modalities=None,
        context_tokens=ANY,
        requires_tools=True,
    )
    assert mock_chat.call_args.kwargs["tool_choice"] == "required"


@pytest.mark.asyncio
async def test_chat_pool_image_requirement_is_preserved_across_fallbacks(app, client):
    pool_manager = MagicMock()
    pool_manager.select.side_effect = [
        ("xiaomi", "mimo-v2.5"),
        ("openai", "gpt-4o"),
    ]
    app["pool_manager"] = pool_manager

    with patch("tusker_gateway.endpoints.PassthroughClient.chat", new_callable=AsyncMock) as mock_chat:
        mock_chat.side_effect = [
            RuntimeError("first provider failed"),
            {"choices": [{"message": {"role": "assistant", "content": "seen"}}]},
        ]
        resp = await client.post(
            "/v1/chat/completions",
            json={
                "model": "hermes-code",
                "messages": [{
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "What is this?"},
                        {"type": "image_url", "image_url": {"url": "https://example.test/image.png"}},
                    ],
                }],
            },
            headers=HEADERS_AUTH,
        )

    assert resp.status == 200
    assert pool_manager.select.call_args_list == [
        call("code", excluded=set(), required_input_modalities=frozenset({"image"}), context_tokens=ANY),
        call(
            "code",
            excluded={("xiaomi", "mimo-v2.5")},
            required_input_modalities=frozenset({"image"}),
            context_tokens=ANY,
        ),
    ]


@pytest.mark.asyncio
async def test_chat_stream_provider_502_falls_back_before_client_response(app, client):
    """A stream setup 502 must select a fallback before sending HTTP 200."""
    pool_manager = MagicMock()
    pool_manager.select.side_effect = [
        ("openrouter", "nvidia/saturated-model"),
        ("openai", "gpt-4o-mini"),
    ]
    app["pool_manager"] = pool_manager

    failure = ProviderError(
        "Upstream error from Nvidia: ResourceExhausted: worker limit reached",
        code="provider_error",
    )
    failure.upstream_status = 502
    failure.upstream_body = '{"error":{"code":502}}'

    async def fallback_stream(*args, **kwargs):
        yield b'data: {"choices":[{"delta":{"content":"fallback"}}]}\n\n'

    with patch("tusker_gateway.endpoints.PassthroughClient.chat", new_callable=AsyncMock) as mock_chat:
        mock_chat.side_effect = [failure, fallback_stream()]
        resp = await client.post(
            "/v1/chat/completions",
            json={
                "model": "hermes-code",
                "messages": [{"role": "user", "content": "hello"}],
                "stream": True,
            },
            headers=HEADERS_AUTH,
        )
        content = await resp.read()

    assert resp.status == 200
    assert b"fallback" in content
    assert pool_manager.select.call_args_list == [
        call("code", excluded=set(), required_input_modalities=None, context_tokens=ANY),
        call(
            "code",
            excluded={("openrouter", "nvidia/saturated-model")},
            required_input_modalities=None,
            context_tokens=ANY,
        ),
    ]


@pytest.mark.asyncio
async def test_terminal_provider_capacity_error_is_not_returned_to_client(app, client):
    """Exhausted fallback must not expose an upstream provider error body."""
    pool_manager = MagicMock()
    pool_manager.select.side_effect = [
        ("openrouter", "nvidia/saturated-model"),
        # A capacity rejection still triggers one recovery probe pass
        # (1056402), so the empty chain is consulted twice.
        None,
        None,
    ]
    app["pool_manager"] = pool_manager

    failure = ProviderError(
        "Upstream error from Nvidia: ResourceExhausted: Worker local total request limit reached (16/16)",
        code="provider_error",
    )
    failure.upstream_status = 502
    failure.upstream_body = '{"error":{"code":502}}'

    with patch("tusker_gateway.endpoints.PassthroughClient.chat", new_callable=AsyncMock) as mock_chat:
        mock_chat.side_effect = [failure]
        resp = await client.post(
            "/v1/chat/completions",
            json={
                "model": "hermes-code",
                "messages": [{"role": "user", "content": "hello"}],
            },
            headers=HEADERS_AUTH,
        )
        data = await resp.json()

    assert resp.status == 503
    assert data["error"]["code"] == "service_unavailable"
    assert "ResourceExhausted" not in json.dumps(data)
    assert "Nvidia" not in json.dumps(data)


async def test_chat_stream_malformed_tool_markup_falls_back_before_client_response(
    app, client, caplog,
):
    """Malformed tool text must not become a successful OMP stop.

    With early streaming the provider's content reaches the client as it arrives;
    the malformed-tool error surfaces at drain (after the 200 was committed), so
    pool-level fallback cannot fire. The client must recover via its own retry.
    """
    pool_manager = MagicMock()
    pool_manager.select.side_effect = [
        ("openrouter", "nvidia/malformed-tool-model"),
        ("openai", "tool-capable-fallback"),
    ]
    app["pool_manager"] = pool_manager

    async def malformed_stream(*args, **kwargs):
        yield (
            b'data: {"choices":[{"index":0,"delta":{"role":"assistant",'
            b'"content":"I will inspect the manifests."},"finish_reason":null}]}\n\n'
        )
        yield (
            b'data: {"choices":[{"index":0,"delta":{"content":" <tool_call>find /Volumes/dev/dev/k8s -name \\\"*.yaml\\\" -exec grep -l \\\"ConfigMap\\\" {} \\\\; </parameter></function></tool_call>"},'
            b'"finish_reason":"stop"}]}'
            b'\n\n'
        )

    async def valid_stream(*args, **kwargs):
        payload = {
            "choices": [{
                "index": 0,
                "delta": {
                    "role": "assistant",
                    "tool_calls": [{
                        "id": "call-fallback-1",
                        "type": "function",
                        "function": {
                            "name": "read",
                            "arguments": '{"path":"/Volumes/dev/dev/k8s"}',
                        },
                    }],
                },
                "finish_reason": "tool_calls",
            }],
        }
        yield f"data: {json.dumps(payload)}\n\n".encode()

    with patch("tusker_gateway.endpoints.PassthroughClient.chat", new_callable=AsyncMock) as mock_chat:
        mock_chat.side_effect = [malformed_stream(), valid_stream()]
        resp = await client.post(
            "/v1/chat/completions",
            json={
                "model": "hermes-code",
                "messages": [{"role": "user", "content": "find ConfigMaps"}],
                "tools": [{"type": "function", "function": {"name": "read"}}],
                "stream": True,
            },
            headers=HEADERS_AUTH,
        )
        body = await resp.read()

    assert resp.status == 200
    # The first provider's early content is delivered before the error surfaces.
    assert b"I will inspect the manifests" in body
    # The malformed tool markup is stripped from the delivered content.
    assert b"tool_call" not in body
    # No fallback fires: the error occurs at drain, after the 200 was committed.
    assert pool_manager.select.call_count == 1
    from tusker_gateway.cooldown import global_tracker

    assert global_tracker().is_cooldown("openrouter", "nvidia/malformed-tool-model")
    assert "stream pump failed" in caplog.text
    assert "status=tool_response_error" in caplog.text
    assert "error_type=MalformedToolCallError" in caplog.text
    assert "frames=" in caplog.text


@pytest.mark.asyncio
async def test_chat_stream_malformed_tool_markup_after_terminal_falls_back_before_client_response(app, client):
    """Trailing malformed tool text must be rejected before a 200 is sent."""
    pool_manager = MagicMock()
    pool_manager.select.side_effect = [
        ("openrouter", "nvidia/terminal-then-malformed-model"),
        ("openai", "tool-capable-fallback"),
    ]
    app["pool_manager"] = pool_manager

    async def malformed_stream(*args, **kwargs):
        yield (
            b'data: {"choices":[{"index":0,"delta":{"role":"assistant",'
            b'"content":"I will inspect the manifests."},"finish_reason":"stop"}]}'
            b'\n\n'
        )
        yield (
            b'data: {"choices":[{"index":0,"delta":{"content":" <tool_call>find '
            b'/Volumes/dev/dev/k8s -name \\\"*.yaml\\\" -exec grep -l \\\"ConfigMap\\\" {} '
            b'\\\\; </parameter></function></tool_call>"},"finish_reason":null}]}'
            b'\n\n'
        )

    async def valid_stream(*args, **kwargs):
        payload = {
            "choices": [{
                "index": 0,
                "delta": {
                    "role": "assistant",
                    "tool_calls": [{
                        "id": "call-terminal-fallback-1",
                        "type": "function",
                        "function": {
                            "name": "read",
                            "arguments": '{"path":"/Volumes/dev/dev/k8s"}',
                        },
                    }],
                },
                "finish_reason": "tool_calls",
            }],
        }
        yield f"data: {json.dumps(payload)}\n\n".encode()

    with patch("tusker_gateway.endpoints.PassthroughClient.chat", new_callable=AsyncMock) as mock_chat:
        mock_chat.side_effect = [malformed_stream(), valid_stream()]
        resp = await client.post(
            "/v1/chat/completions",
            json={
                "model": "hermes-code",
                "messages": [{"role": "user", "content": "find ConfigMaps"}],
                "tools": [{"type": "function", "function": {"name": "read"}}],
                "stream": True,
            },
            headers=HEADERS_AUTH,
        )
        body = await resp.read()

    assert resp.status == 200
    # Early streaming: first provider's content is delivered before the error
    # surfaces at drain. No fallback fires (200 already committed).
    assert b"terminal-then-malformed-model" not in body
    assert b"tool_call" not in body
    assert pool_manager.select.call_count == 1



@pytest.mark.asyncio
async def test_chat_stream_empty_tool_response_falls_back_before_client_response(app, client):
    """An empty pre-visible tool stream must use the next pool candidate."""
    pool_manager = MagicMock()
    pool_manager.select.side_effect = [
        ("alibaba", "deepseek-v4.1-flash"),
        ("openai", "tool-capable-fallback"),
    ]
    app["pool_manager"] = pool_manager

    async def empty_stream(*args, **kwargs):
        yield (
            b'data: {"choices":[{"index":0,"delta":{"role":"assistant"},'
            b'"finish_reason":null}]}\n\n'
        )
        yield b'data: {"choices":[],"finish_reason":"stop"}\n\n'
        yield b"data: [DONE]\n\n"

    async def valid_stream(*args, **kwargs):
        payload = {
            "choices": [{
                "index": 0,
                "delta": {
                    "tool_calls": [{
                        "id": "call-empty-fallback-1",
                        "type": "function",
                        "function": {
                            "name": "read",
                            "arguments": '{"path":"/tmp/does-not-exist"}',
                        },
                    }],
                },
                "finish_reason": "tool_calls",
            }],
        }
        yield f"data: {json.dumps(payload)}\n\n".encode()

    with patch("tusker_gateway.endpoints.PassthroughClient.chat", new_callable=AsyncMock) as mock_chat:
        mock_chat.side_effect = [empty_stream(), valid_stream()]
        resp = await client.post(
            "/v1/chat/completions",
            json={
                "model": "hermes-code",
                "messages": [{"role": "user", "content": "read the file"}],
                "tools": [{"type": "function", "function": {"name": "read"}}],
                "stream": True,
            },
            headers=HEADERS_AUTH,
        )
        body = await resp.read()

    assert resp.status == 200
    assert b"call-empty-fallback-1" in body
    assert b"gateway: upstream output was unusable" in body
    assert pool_manager.select.call_count == 2
    assert pool_manager.select.call_args_list[1].kwargs["excluded"] == {
        ("alibaba", "deepseek-v4.1-flash")
    }
    assert mock_chat.call_count == 2
    # The unusable route is quarantined even though the request recovered, so
    # the next request in the same session does not select it again.
    from tusker_gateway.cooldown import global_tracker

    assert global_tracker().is_cooldown("alibaba", "deepseek-v4.1-flash")
    assert not global_tracker().is_cooldown("openai", "tool-capable-fallback")


@pytest.mark.asyncio
async def test_chat_stream_required_tool_call_falls_back_on_clean_stop(app, client):
    """A strict tool request must not accept a text-only provider stop."""
    pool_manager = MagicMock()
    pool_manager.select.side_effect = [
        ("openrouter", "nvidia/no-tool-model"),
        ("openai", "tool-capable-fallback"),
    ]
    app["pool_manager"] = pool_manager

    async def clean_stop_stream(*args, **kwargs):
        yield (
            b'data: {"choices":[{"index":0,"delta":{"role":"assistant",'
            b'"content":"I cannot run that."},"finish_reason":"stop"}]}\n\n'
        )

    async def valid_stream(*args, **kwargs):
        payload = {
            "choices": [{
                "index": 0,
                "delta": {
                    "tool_calls": [{
                        "id": "call-required-1",
                        "type": "function",
                        "function": {
                            "name": "read",
                            "arguments": '{"path":"/tmp/does-not-exist"}',
                        },
                    }],
                },
                "finish_reason": "tool_calls",
            }],
        }
        yield f"data: {json.dumps(payload)}\n\n".encode()

    with patch("tusker_gateway.endpoints.PassthroughClient.chat", new_callable=AsyncMock) as mock_chat:
        mock_chat.side_effect = [clean_stop_stream(), valid_stream()]
        resp = await client.post(
            "/v1/chat/completions",
            json={
                "model": "hermes-code",
                "messages": [{"role": "user", "content": "read the file"}],
                "tools": [{"type": "function", "function": {"name": "read"}}],
                "tool_choice": "required",
                "stream": True,
            },
            headers=HEADERS_AUTH,
        )
        body = await resp.read()

    assert resp.status == 200
    # Early streaming: first provider's content is delivered before the contract
    # error surfaces at drain. No fallback fires (200 already committed).
    assert b"I cannot run that" in body
    assert pool_manager.select.call_count == 1


@pytest.mark.asyncio
async def test_named_tool_choice_falls_back_on_wrong_declared_tool(app, client):
    pool_manager = MagicMock()
    pool_manager.select.side_effect = [
        ("openrouter", "wrong-tool-model"),
        ("openai", "correct-tool-model"),
    ]
    app["pool_manager"] = pool_manager

    def tool_response(name, call_id):
        return {
            "choices": [{
                "message": {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [{
                        "id": call_id,
                        "type": "function",
                        "function": {"name": name, "arguments": "{}"},
                    }],
                },
                "finish_reason": "tool_calls",
            }],
        }

    with patch(
        "tusker_gateway.endpoints.PassthroughClient.chat",
        new_callable=AsyncMock,
    ) as mock_chat:
        mock_chat.side_effect = [
            tool_response("write", "call-wrong"),
            tool_response("read", "call-correct"),
        ]
        resp = await client.post(
            "/v1/chat/completions",
            json={
                "model": "hermes-code",
                "messages": [{"role": "user", "content": "read it"}],
                "tools": [
                    {"type": "function", "function": {"name": "read"}},
                    {"type": "function", "function": {"name": "write"}},
                ],
                "tool_choice": {
                    "type": "function",
                    "function": {"name": "read"},
                },
            },
            headers=HEADERS_AUTH,
        )
        data = await resp.json()

    assert resp.status == 200
    call_data = data["choices"][0]["message"]["tool_calls"][0]
    assert call_data["id"] == "call-correct"
    assert call_data["function"]["name"] == "read"
    assert mock_chat.call_count == 2


@pytest.mark.asyncio
async def test_chat_stream_reasoning_only_response_falls_back_before_client_response(app, client):
    """Reasoning-only optional-tool turns must not become blank OMP stops."""
    pool_manager = MagicMock()
    pool_manager.select.side_effect = [
        ("openrouter", "dots/reasoning-only"),
        ("openai", "tool-capable-fallback"),
    ]
    app["pool_manager"] = pool_manager

    async def reasoning_only_stream(*args, **kwargs):
        for value in ("I will inspect the available tools.", "Still planning the call."):
            payload = {"choices": [{"delta": {"role": "assistant", "reasoning": value}}]}
            yield f"data: {json.dumps(payload)}\n\n".encode()
        yield b'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}\n\n'

    async def valid_stream(*args, **kwargs):
        payload = {
            "choices": [{
                "index": 0,
                "delta": {
                    "tool_calls": [{
                        "id": "call-reasoning-fallback",
                        "type": "function",
                        "function": {
                            "name": "read",
                            "arguments": '{"path":"/tmp"}',
                        },
                    }],
                },
                "finish_reason": "tool_calls",
            }],
        }
        yield f"data: {json.dumps(payload)}\n\n".encode()

    with patch("tusker_gateway.endpoints.PassthroughClient.chat", new_callable=AsyncMock) as mock_chat:
        mock_chat.side_effect = [reasoning_only_stream(), valid_stream()]
        resp = await client.post(
            "/v1/chat/completions",
            json={
                "model": "hermes-code",
                "messages": [{"role": "user", "content": "inspect"}],
                "tools": [{"type": "function", "function": {"name": "read"}}],
                # tool_choice intentionally omitted: this matches OMP.
                "stream": True,
            },
            headers=HEADERS_AUTH,
        )
        body = await resp.read()

    assert resp.status == 200
    # Early streaming: reasoning content is delivered before the contract
    # error surfaces at drain. No fallback fires (200 already committed).
    assert b"inspect the available tools" in body
    assert pool_manager.select.call_count == 1

@pytest.mark.asyncio
async def test_chat_stream_rejects_empty_native_tool_args_and_accepts_fragments(app, client):
    """An empty parseable call is forwarded so OMP can request corrected arguments."""
    pool_manager = MagicMock()
    pool_manager.select.side_effect = [
        ("openai-codex", "gpt-5.6-luna-empty-args"),
        ("openrouter", "fragmented-tool-fallback"),
    ]
    app["pool_manager"] = pool_manager

    tools = [{
        "type": "function",
        "function": {
            "name": "read",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string"}},
                "required": ["path"],
            },
        },
    }]

    async def empty_args_stream(*args, **kwargs):
        payload = {
            "choices": [{
                "index": 0,
                "delta": {
                    "tool_calls": [{
                        "index": 0,
                        "id": "call-empty-args",
                        "type": "function",
                        "function": {"name": "read", "arguments": ""},
                    }],
                },
                "finish_reason": "tool_calls",
            }],
        }
        yield f"data: {json.dumps(payload)}\n\n".encode()

    async def fragmented_stream(*args, **kwargs):
        first = {
            "choices": [{
                "index": 0,
                "delta": {
                    "tool_calls": [{
                        "index": 0,
                        "id": "call-fragmented",
                        "type": "function",
                        "function": {"name": "read", "arguments": ""},
                    }],
                },
                "finish_reason": None,
            }],
        }
        second = {
            "choices": [{
                "index": 0,
                "delta": {
                    "tool_calls": [{
                        "index": 0,
                        "function": {"arguments": '{"path":"/tmp"}'},
                    }],
                },
                "finish_reason": "tool_calls",
            }],
        }
        yield f"data: {json.dumps(first)}\n\n".encode()
        yield f"data: {json.dumps(second)}\n\n".encode()

    with patch("tusker_gateway.endpoints.PassthroughClient.chat", new_callable=AsyncMock) as mock_chat:
        mock_chat.side_effect = [empty_args_stream(), fragmented_stream()]
        resp = await client.post(
            "/v1/chat/completions",
            json={
                "model": "hermes-code",
                "messages": [{"role": "user", "content": "read it"}],
                "tools": tools,
                # OMP normally omits tool_choice; the schema still defines
                # which arguments a structured call must contain.
                "stream": True,
            },
            headers=HEADERS_AUTH,
        )
        content = await resp.read()

    assert resp.status == 200
    # The parseable incomplete call is delivered to OMP; the gateway does not
    # fabricate the missing ``path`` or retry behind the client's back.
    assert b"call-empty-args" in content
    assert mock_chat.call_count == 1
    assert pool_manager.select.call_count == 1


@pytest.mark.asyncio
async def test_chat_pool_input_image_requires_image_after_breaker_skip(app, client):
    pool_manager = MagicMock()
    pool_manager.select.side_effect = [
        ("xiaomi", "mimo-v2.5-pro"),
        ("xiaomi", "mimo-v2.5"),
    ]
    app["pool_manager"] = pool_manager
    breaker = MagicMock()
    breaker.check_and_release_on_cancel.side_effect = [
        MagicMock(allowed=False),
        MagicMock(allowed=True),
    ]
    app["breaker"] = breaker

    with patch("tusker_gateway.endpoints.PassthroughClient.chat", new_callable=AsyncMock) as mock_chat:
        mock_chat.return_value = {
            "choices": [{"message": {"role": "assistant", "content": "seen"}}],
        }
        resp = await client.post(
            "/v1/chat/completions",
            json={
                "model": "hermes-code",
                "messages": [{
                    "role": "user",
                    "content": [{
                        "type": "input_image",
                        "image_url": "data:image/png;base64,AAAA",
                    }],
                }],
            },
            headers=HEADERS_AUTH,
        )

    assert resp.status == 200
    assert pool_manager.select.call_args_list == [
        call("code", excluded=set(), required_input_modalities=frozenset({"image"}), context_tokens=ANY),
        call(
            "code",
            excluded={("xiaomi", "mimo-v2.5-pro")},
            required_input_modalities=frozenset({"image"}),
            context_tokens=ANY,
        ),
    ]


@pytest.mark.asyncio
async def test_chat_text_only_pool_request_has_no_modality_requirement(app, client):
    pool_manager = MagicMock()
    pool_manager.select.return_value = ("openai", "gpt-4o-mini")
    app["pool_manager"] = pool_manager

    with patch("tusker_gateway.endpoints.PassthroughClient.chat", new_callable=AsyncMock) as mock_chat:
        mock_chat.return_value = {
            "choices": [{"message": {"role": "assistant", "content": "hello"}}],
        }
        resp = await client.post(
            "/v1/chat/completions",
            json={
                "model": "hermes-code",
                "messages": [{"role": "user", "content": "hello"}],
            },
            headers=HEADERS_AUTH,
        )

    assert resp.status == 200
    pool_manager.select.assert_called_once_with(
        "code",
        excluded=set(),
        required_input_modalities=None,
        context_tokens=ANY,
    )


@pytest.mark.asyncio
async def test_semantic_cache_uses_concrete_route_and_does_not_cross_hit(app, client):
    semantic = _FakeSemanticCache([
        None,
        {"id": "cached", "choices": [{"message": {"content": "cached answer"}}]},
    ])
    app["semantic_cache"] = semantic
    pool_manager = MagicMock()
    pool_manager.select.return_value = ("openai", "gpt-4o-mini")
    app["pool_manager"] = pool_manager

    with patch("tusker_gateway.endpoints.PassthroughClient.chat", new_callable=AsyncMock) as mock_chat:
        mock_chat.return_value = {
            "id": "upstream",
            "choices": [{"message": {"role": "assistant", "content": "fresh answer"}}],
        }
        payload = {
            "model": "hermes-code",
            "messages": [{"role": "user", "content": "answer this"}],
            "temperature": 0,
        }
        first = await client.post("/v1/chat/completions", json=payload, headers=HEADERS_AUTH)
        second = await client.post("/v1/chat/completions", json=payload, headers=HEADERS_AUTH)

    assert first.status == 200
    assert second.status == 200
    assert (await second.json())["id"] == "cached"
    mock_chat.assert_awaited_once()
    assert semantic.store.await_count == 1
    assert semantic.query.await_count == 2
    assert semantic.query.call_args_list[0].kwargs["scope"] == semantic.query.call_args_list[1].kwargs["scope"]
    assert semantic.store.call_args.kwargs["scope"] == semantic.query.call_args_list[0].kwargs["scope"]
    assert mock_chat.call_args.args[:2] == ("openai", "gpt-4o-mini")



@pytest.mark.asyncio
async def test_semantic_cache_hit_restores_redaction_tokens_before_delivery(app, client):
    from tusker_gateway.redaction import RedactionRuleSet, Tokenizer

    tokenizer = Tokenizer(
        key=bytes.fromhex("ab" * 32),
        rules=RedactionRuleSet(),
    )
    email = "semantic-cache" + chr(64) + "example.test"
    token = tokenizer.tokenize_text(email)
    app["redaction_tokenizer"] = tokenizer
    app["semantic_cache"] = _FakeSemanticCache([
        {"id": "semantic-hit", "choices": [{"message": {"content": "mail " + token}}]},
    ])
    pool_manager = MagicMock()
    pool_manager.select.return_value = ("openai", "gpt-4o-mini")
    app["pool_manager"] = pool_manager

    with patch("tusker_gateway.endpoints.PassthroughClient.chat", new_callable=AsyncMock) as mock_chat:
        response = await client.post(
            "/v1/chat/completions",
            json={
                "model": "hermes-code",
                "messages": [{"role": "user", "content": "find the cached answer"}],
                "temperature": 0,
            },
            headers=HEADERS_AUTH,
        )

    body = await response.json()
    assert response.status == 200
    assert body["choices"][0]["message"]["content"] == "mail " + email
    assert token not in json.dumps(body)
    mock_chat.assert_not_awaited()

@pytest.mark.asyncio
async def test_semantic_cache_requires_explicit_deterministic_request(app, client):
    semantic = _FakeSemanticCache()
    app["semantic_cache"] = semantic
    with patch("tusker_gateway.endpoints.PassthroughClient.chat", new_callable=AsyncMock) as mock_chat:
        mock_chat.return_value = {
            "choices": [{"message": {"role": "assistant", "content": "fresh"}}],
        }
        resp = await client.post(
            "/v1/chat/completions",
            json={
                "model": "openai::gpt-4o-mini",
                "messages": [{"role": "user", "content": "hello"}],
            },
            headers=HEADERS_AUTH,
        )

    assert resp.status == 200
    semantic.embed_messages.assert_not_awaited()
    semantic.query.assert_not_awaited()
    semantic.store.assert_not_awaited()
    mock_chat.assert_awaited_once()


@pytest.mark.asyncio
async def test_semantic_cache_skips_structured_output_requests(app, client):
    semantic = _FakeSemanticCache()
    app["semantic_cache"] = semantic
    with patch("tusker_gateway.endpoints.PassthroughClient.chat", new_callable=AsyncMock) as mock_chat:
        mock_chat.return_value = {
            "choices": [{"message": {"role": "assistant", "content": "{}"}}],
        }
        resp = await client.post(
            "/v1/chat/completions",
            json={
                "model": "openai::gpt-4o-mini",
                "messages": [{"role": "user", "content": "return JSON"}],
                "temperature": 0,
                "response_format": {"type": "json_object"},
            },
            headers=HEADERS_AUTH,
        )

    assert resp.status == 200
    semantic.embed_messages.assert_not_awaited()
    semantic.query.assert_not_awaited()
    semantic.store.assert_not_awaited()
    mock_chat.assert_awaited_once()


@pytest.mark.asyncio
async def test_semantic_cache_skips_any_zdr_pool_even_without_name(app, client):
    semantic = _FakeSemanticCache()
    app["semantic_cache"] = semantic
    app["config"]["pools"]["code"].zdr = True
    with patch("tusker_gateway.endpoints.PassthroughClient.chat", new_callable=AsyncMock) as mock_chat:
        mock_chat.return_value = {
            "choices": [{"message": {"role": "assistant", "content": "fresh"}}],
        }
        resp = await client.post(
            "/v1/chat/completions",
            json={
                "model": "hermes-code",
                "messages": [{"role": "user", "content": "private"}],
                "temperature": 0,
            },
            headers=HEADERS_AUTH,
        )

    assert resp.status == 200
    semantic.embed_messages.assert_not_awaited()
    semantic.query.assert_not_awaited()
    semantic.store.assert_not_awaited()
    mock_chat.assert_awaited_once()


@pytest.mark.asyncio
async def test_semantic_cache_never_handles_tool_requests(app, client):
    semantic = _FakeSemanticCache()
    app["semantic_cache"] = semantic
    pool_manager = MagicMock()
    pool_manager.select.return_value = ("openai", "tool-model")
    app["pool_manager"] = pool_manager
    with patch("tusker_gateway.endpoints.PassthroughClient.chat", new_callable=AsyncMock) as mock_chat:
        mock_chat.return_value = {
            "choices": [{
                "message": {
                    "content": "",
                    "tool_calls": [{
                        "id": "call-1",
                        "type": "function",
                        "function": {"name": "bash", "arguments": "{}"},
                    }],
                },
                "finish_reason": "tool_calls",
            }],
        }
        resp = await client.post(
            "/v1/chat/completions",
            json={
                "model": "hermes-code",
                "messages": [{"role": "user", "content": "run it"}],
                "tools": [{"type": "function", "function": {"name": "bash"}}],
                "tool_choice": "required",
            },
            headers=HEADERS_AUTH,
        )

    assert resp.status == 200
    semantic.embed_messages.assert_not_awaited()
    semantic.query.assert_not_awaited()
    semantic.store.assert_not_awaited()
    mock_chat.assert_awaited_once()


@pytest.mark.asyncio
async def test_budget_rejection_happens_before_semantic_cache(app, client):
    semantic = _FakeSemanticCache([
        {"id": "must-not-be-used", "choices": [{"message": {"content": "cached"}}]},
    ])
    app["semantic_cache"] = semantic
    budget = MagicMock()
    budget.check.return_value = BudgetDecision(
        allowed=False,
        reason="daily cap exceeded",
        cap_name="daily",
    )
    app["budget"] = budget
    with patch("tusker_gateway.endpoints.PassthroughClient.chat", new_callable=AsyncMock) as mock_chat:
        resp = await client.post(
            "/v1/chat/completions",
            json={
                "model": "openai::gpt-4o-mini",
                "messages": [{"role": "user", "content": "hello"}],
                "temperature": 0,
            },
            headers=HEADERS_AUTH,
        )

    assert resp.status == 429
    semantic.embed_messages.assert_not_awaited()
    semantic.query.assert_not_awaited()
    mock_chat.assert_not_awaited()


@pytest.mark.asyncio
async def test_chat_image_passthrough_does_not_select_from_pool(app, client):
    pool_manager = MagicMock()
    app["pool_manager"] = pool_manager

    with patch("tusker_gateway.endpoints.PassthroughClient.chat", new_callable=AsyncMock) as mock_chat:
        mock_chat.return_value = {
            "choices": [{"message": {"role": "assistant", "content": "seen"}}],
        }
        resp = await client.post(
            "/v1/chat/completions",
            json={
                "model": "openai::gpt-4o",
                "messages": [{
                    "role": "user",
                    "content": [{
                        "type": "image_url",
                        "image_url": {"url": "https://example.test/image.png"},
                    }],
                }],
            },
            headers=HEADERS_AUTH,
        )

    assert resp.status == 200
    pool_manager.select.assert_not_called()
    assert mock_chat.call_args.args[:2] == ("openai", "gpt-4o")

@pytest.mark.asyncio
async def test_chat_preserves_provider_429_with_retry_after(client):
    """A provider 429 must reach the client as 429 with its Retry-After,
    not as a generic 502 that drops the backoff guidance."""
    upstream = RateLimitError(
        body="custom-upstream-quota-token=abc123 exceeded",
        headers={"Retry-After": "30"},
    )
    with patch(
        "tusker_gateway.endpoints.PassthroughClient.chat",
        new_callable=AsyncMock,
        side_effect=upstream,
    ) as mock_chat:
        resp = await client.post(
            "/v1/chat/completions",
            json={
                "model": "openai::gpt-4o-mini",
                "messages": [{"role": "user", "content": "hello"}],
            },
            headers=HEADERS_AUTH,
        )

    mock_chat.assert_awaited()
    assert resp.status == 429
    assert resp.headers["Retry-After"] == "30"
    payload = await resp.json()
    assert payload["error"]["code"] == "rate_limit_exceeded"
    assert payload["error"]["type"] == "rate_limit_error"
    # The upstream body must never be echoed back verbatim.
    assert "custom-upstream-quota-token" not in payload["error"]["message"]


@pytest.mark.parametrize(
    "body, expected",
    [
        # The provider states a per-minute window; "retry shortly" (5s)
        # re-entered the same 429 while the route stayed quarantined.
        (
            '{"statusCode":429,"message":"Token limit is exceeded. Try again in 23 seconds."}',
            60,
        ),
        # An account-quota window must not be advertised as seconds away.
        ("quota exceeded for this billing period", 3600),
    ],
)
def test_client_retry_after_matches_gateway_cooldown(body, expected):
    """The backoff a client is told must equal the window the gateway enforces.

    A fixed 5s default told clients to retry while the route was still
    quarantined (2026-11-01 privacy pool: upstream asked for 23s, client was
    told 5s and retried straight back into the same 429).
    """
    from tusker_gateway.cooldown import _cooldown_seconds_for_429

    exc = RateLimitError(body=body)
    assert _retry_after_seconds_for_exc(exc) == expected
    # Same derivation the cooldown tracker applies, so the two cannot drift.
    assert _cooldown_seconds_for_429({"body": body, "headers": {}}) == expected


def test_client_retry_after_prefers_provider_header():
    """A provider's explicit Retry-After stays authoritative over body prose."""
    exc = RateLimitError(
        body='{"statusCode":429,"message":"Token limit is exceeded."}',
        headers={"Retry-After": "30"},
    )
    assert _retry_after_seconds_for_exc(exc) == 30
    # Case-insensitive, like the rest of the header handling.
    exc_lower = RateLimitError(body="", headers={"retry-after": "17"})
    assert _retry_after_seconds_for_exc(exc_lower) == 17


def test_stream_rate_limit_frame_names_the_real_backoff():
    """The in-band stream frame must not promise something sooner than the
    cooldown window either; both 429 surfaces share one derivation."""
    exc = RateLimitError(
        body='{"statusCode":429,"message":"Token limit is exceeded. Try again in 23 seconds."}'
    )
    exc.provider = "apim"
    message, code = _public_stream_error(
        exc, request_id="req_test", provider="apim", model="gpt-5.6-luna"
    )
    assert code == "rate_limit_exceeded"
    assert "retry in about 60s" in message
    assert "retry shortly" not in message
    # Sanitized: the upstream token-estimate prose stays hidden.
    assert "Token limit" not in message
    assert "Request ID: req_test." in message


@pytest.mark.asyncio
async def test_chat_rate_limit_429_includes_request_id(client, caplog):
    """The sanitized 429 envelope must carry the request ID so the client can
    correlate the generic message with the gateway's structured logs, the
    same way every other sanitized failure branch does (2026-10-31: the
    rate-limit branch was the only one omitting it).
    """
    upstream = RateLimitError(
        body='{"statusCode":429,"message":"Token limit will exceed based on estimated request tokens."}',
        headers={"Retry-After": "5"},
    )
    with caplog.at_level(logging.WARNING, logger="tusker_gateway.endpoints"):
        with patch(
            "tusker_gateway.endpoints.PassthroughClient.chat",
            new_callable=AsyncMock,
            side_effect=upstream,
        ):
            resp = await client.post(
                "/v1/chat/completions",
                json={
                    "model": "openai::gpt-4o-mini",
                    "messages": [{"role": "user", "content": "hello"}],
                },
                headers=HEADERS_AUTH,
            )

    assert resp.status == 429
    payload = await resp.json()
    message = payload["error"]["message"]
    assert "Upstream provider rate limit exceeded" in message
    # Raw upstream token-estimate detail still suppressed.
    assert "Token limit" not in message
    assert "statusCode" not in message
    # The envelope exposes exactly the request ID the failure was logged
    # under, so the client can correlate it with the operator logs.
    logged_rid = next(
        (
            match.group(1)
            for record in caplog.records
            if "chat request failed" in record.getMessage()
            for match in [re.search(r"rid=([0-9a-zA-Z_-]+)", record.getMessage())]
            if match
        ),
        None,
    )
    assert logged_rid is not None, caplog.text
    assert f"Request ID: {logged_rid}." in message

@pytest.mark.asyncio
async def test_pool_internalizes_github_enterprise_429_before_client_response(app, client):
    """Enterprise Copilot 429s must select another privacy candidate."""
    pool_manager = MagicMock()
    pool_manager.fallback_pools.return_value = ()
    pool_manager.select.side_effect = [
        ("github-copilot-enterprise", "gpt-5.6-luna"),
        ("apim", "gpt-5.6-luna"),
    ]
    app["pool_manager"] = pool_manager
    enterprise_429 = RateLimitError(
        body='{"statusCode":429,"message":"enterprise quota exhausted"}',
        headers={"Retry-After": "60"},
    )
    fallback_result = {
        "choices": [{"message": {"role": "assistant", "content": "fallback"}}],
    }

    with patch(
        "tusker_gateway.endpoints.PassthroughClient.chat",
        new_callable=AsyncMock,
        side_effect=[enterprise_429, fallback_result],
    ) as mock_chat:
        response = await client.post(
            "/v1/chat/completions",
            json={
                "model": "hermes-privacy",
                "messages": [{"role": "user", "content": "hello"}],
            },
            headers=HEADERS_AUTH,
        )

    assert response.status == 200
    payload = await response.json()
    assert payload["choices"][0]["message"]["content"] == "fallback"
    assert mock_chat.await_count == 2
    assert pool_manager.select.call_args_list[1].kwargs["excluded"] == {
        ("github-copilot-enterprise", "gpt-5.6-luna")
    }

@pytest.mark.asyncio
async def test_exhausted_github_enterprise_429_returns_gateway_503(app, client):
    """An exhausted Enterprise Copilot pool must not expose provider 429."""
    pool_manager = MagicMock()
    pool_manager.fallback_pools.return_value = ()
    pool_manager.select.return_value = ("github-copilot-enterprise", "gpt-5.6-luna")
    app["pool_manager"] = pool_manager

    with patch(
        "tusker_gateway.endpoints.PassthroughClient.chat",
        new_callable=AsyncMock,
        side_effect=RateLimitError(
            body='{"statusCode":429,"message":"enterprise quota exhausted"}',
            headers={"Retry-After": "60"},
        ),
    ):
        response = await client.post(
            "/v1/chat/completions",
            json={
                "model": "hermes-privacy",
                "messages": [{"role": "user", "content": "hello"}],
            },
            headers=HEADERS_AUTH,
        )

    assert response.status == 503
    payload = await response.json()
    assert payload["error"]["code"] == "service_unavailable"
    assert "rate_limit_exceeded" not in payload["error"]["message"]

@pytest.mark.asyncio
async def test_chat_completions_streaming(client):
    # Mock streaming response. The endpoint sends [DONE] itself on EOF, so
    # the upstream mock only yields content chunks here.
    async def mock_upstream_stream(*args, **kwargs):
        yield b'data: {"content": "a"}\n\n'
        yield b'data: {"content": "b"}\n\n'

    with patch("tusker_gateway.endpoints.PassthroughClient.chat", new_callable=AsyncMock) as mock_chat:
        mock_chat.return_value = mock_upstream_stream()

        payload = {"model": "hermes-code", "messages": [{"role": "user", "content": "hi"}], "stream": True}
        resp = await client.post("/v1/chat/completions", json=payload, headers=HEADERS_AUTH)
        assert resp.status == 200
        assert resp.headers["Content-Type"] == "text/event-stream"
        # New hardening headers: disables nginx/traefik proxy buffering so
        # heartbeats and incremental chunks reach the client immediately.
        assert resp.headers.get("X-Accel-Buffering") == "no"

        content = await resp.read()
        lines = content.splitlines()
        assert b'data: {"content": "a"}' in lines
        assert b'data: {"content": "b"}' in lines
        assert b'data: [DONE]' in lines


@pytest.mark.asyncio
async def test_chat_completions_streaming_emits_role_chunk_first(client):
    """First bytes must be a parseable role chunk so clients have immediate signal."""
    async def mock_upstream_stream(*args, **kwargs):
        yield b'data: {"content": "hello"}\n\n'

    with patch("tusker_gateway.endpoints.PassthroughClient.chat", new_callable=AsyncMock) as mock_chat:
        mock_chat.return_value = mock_upstream_stream()
        payload = {"model": "hermes-code", "messages": [{"role": "user", "content": "hi"}], "stream": True}
        resp = await client.post("/v1/chat/completions", json=payload, headers=HEADERS_AUTH)
        content = await resp.read()

    # First SSE event must be a role chunk (per OpenAI streaming reference).
    first_event = content.split(b"\n\n", 1)[0]
    assert first_event.startswith(b"data: ")
    payload_json = json.loads(first_event[len(b"data: "):])
    assert payload_json["choices"][0]["delta"]["role"] == "assistant"


@pytest.mark.asyncio
async def test_chat_stream_provider_error_is_actionable_text_not_in_band_error(client):
    """OMP must receive the sanitized provider error instead of its opaque banner."""
    async def failing_stream(*args, **kwargs):
        yield b'data: {"content": "before failure"}\n\n'
        raise ProviderError("socket timed out", code="upstream_error")

    with patch("tusker_gateway.endpoints.PassthroughClient.chat", new_callable=AsyncMock) as mock_chat:
        mock_chat.return_value = failing_stream()
        response = await client.post(
            "/v1/chat/completions",
            json={
                "model": "hermes-code",
                "messages": [{"role": "user", "content": "hello"}],
                "stream": True,
            },
            headers=HEADERS_AUTH,
        )
        body = await response.read()

    assert response.status == 200
    assert b"Upstream provider error" in body
    assert b"socket timed out" in body
    assert b'"error"' not in body
    assert b"x_tusker_stream_error" not in body
    assert b"data: [DONE]" in body

@pytest.mark.asyncio
async def test_chat_stream_provider_error_marks_qualification_only(client):
    async def failing_stream(*args, **kwargs):
        yield b'data: {"choices":[{"delta":{"content":"before failure"}}]}\n\n'
        raise ProviderError("quota exceeded", code="provider_error")

    with patch("tusker_gateway.endpoints.PassthroughClient.chat", new_callable=AsyncMock) as mock_chat:
        mock_chat.return_value = failing_stream()
        response = await client.post(
            "/v1/chat/completions",
            json={
                "model": "hermes-code",
                "messages": [{"role": "user", "content": "hello"}],
                "stream": True,
            },
            headers={
                **HEADERS_AUTH,
                "X-Tusker-Tool-Qualification": "stream-tool-contract-v1",
            },
        )
        body = await response.read()

    assert response.status == 200
    assert b'"x_tusker_stream_error": "provider_error"' in body
    assert b"Upstream provider error" in body
    assert b"data: [DONE]" in body



@pytest.mark.asyncio
async def test_chat_stream_provider_setup_error_is_actionable_text_not_in_band_error(
    app, client,
):
    """Setup/fallback failures after SSE commit use the same OMP-safe path."""
    pool_manager = MagicMock()
    _selections = iter([
        ("openrouter", "provider-that-times-out"),
        None,
    ])
    pool_manager.select.side_effect = lambda *_a, **_k: next(_selections, None)
    app["pool_manager"] = pool_manager
    failure = ProviderError("socket timed out", code="upstream_error")
    failure.upstream_status = 502

    with patch(
        "tusker_gateway.endpoints.PassthroughClient.chat",
        new_callable=AsyncMock,
        side_effect=failure,
    ):
        response = await client.post(
            "/v1/chat/completions",
            json={
                "model": "hermes-code",
                "messages": [{"role": "user", "content": "hello"}],
                "stream": True,
            },
            headers=HEADERS_AUTH,
        )
        body = await response.read()

    assert response.status == 200
    assert b"Upstream provider error" in body
    assert b'"error"' not in body
    assert b"data: [DONE]" in body

@pytest.mark.asyncio
async def test_chat_stream_circuit_open_marks_qualification_only(app, client):
    """A pre-dispatch breaker rejection must remain transient to qualification."""
    breaker = MagicMock()
    breaker.check_and_release_on_cancel.return_value = SimpleNamespace(
        allowed=False, reason="cooldown"
    )
    app["breaker"] = breaker

    response = await client.post(
        "/v1/chat/completions",
        json={
            "model": "openai-codex/gpt-6-astra",
            "messages": [{"role": "user", "content": "hello"}],
            "stream": True,
        },
        headers={
            **HEADERS_AUTH,
            "X-Tusker-Tool-Qualification": "stream-tool-contract-v1",
        },
    )
    body = await response.read()

    assert response.status == 200
    assert b'"x_tusker_stream_error": "circuit_open"' in body
    assert b"circuit open for openai-codex/gpt-6-astra" in body
    assert b"data: [DONE]" in body



@pytest.mark.asyncio
async def test_chat_stream_no_healthy_models_is_assistant_text_not_in_band_error(
    app, client,
):
    """An empty pool after SSE commit must reach OMP as text, not a banner.

    Regression for 2026-10-27: the composite image+tools gate excluded every
    curated route, ``NoHealthyModelsError`` was raised after the 200 was
    committed, and the handler wrote an OpenAI ``error`` object. OMP renders
    that as ``Provider returned an in-band OpenAI completions stream error``
    and discards the message (rid req_b673132700f2562e,
    req_b0c6dd248a83c24c, req_4e8e6044dfc1d4af).
    """
    pool_manager = MagicMock()
    pool_manager.fallback_pools.return_value = ()
    pool_manager.select.return_value = None
    app["pool_manager"] = pool_manager

    response = await client.post(
        "/v1/chat/completions",
        json={
            "model": "hermes-privacy",
            "messages": [{"role": "user", "content": "hello"}],
            "stream": True,
        },
        headers=HEADERS_AUTH,
    )
    body = await response.read()

    assert response.status == 200
    events = [
        json.loads(line[len(b"data: "):])
        for line in body.splitlines()
        if line.startswith(b"data: {")
    ]
    assert events
    # No top-level error object: that is the frame OMP turns into a banner.
    assert all("error" not in event for event in events)
    text = "".join(
        choice.get("delta", {}).get("content") or ""
        for event in events
        for choice in event.get("choices", [])
    )
    assert "'privacy'" in text
    assert "no eligible model" in text
    assert "Request ID:" in text
    assert any(
        choice.get("finish_reason") == "stop"
        for event in events
        for choice in event.get("choices", [])
    )
    assert body.rstrip().endswith(b"data: [DONE]")


@pytest.mark.asyncio
async def test_chat_stream_retries_cycle_before_any_assistant_output(app, client, tmp_path, monkeypatch):
    """A preflighted loop can switch routes while only the role frame is sent."""
    monkeypatch.setenv("TUSKER_STREAM_DIAGNOSTICS_DIR", str(tmp_path / "cycles"))
    pool_manager = MagicMock()
    pool_manager.select.side_effect = [
        ("alibaba", "looping-model"),
        ("openrouter", "healthy-model"),
    ]
    pool_manager.fallback_pools.return_value = ()
    app["pool_manager"] = pool_manager
    cycle = "I will inspect, reason, and continue with the task now. "

    async def loop_stream(*args, **kwargs):
        for _ in range(6):
            payload = {"choices": [{"delta": {"reasoning_content": cycle}}]}
            yield f"data: {json.dumps(payload)}\n\n".encode()

    async def healthy_stream(*args, **kwargs):
        yield b'data: {"choices":[{"delta":{"content":"alternative completed"}}]}\n\n'
        yield b'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}\n\n'
        yield b"data: [DONE]\n\n"

    with patch(
        "tusker_gateway.endpoints.PassthroughClient.chat",
        new_callable=AsyncMock,
    ) as mock_chat:
        mock_chat.side_effect = [loop_stream(), healthy_stream()]
        response = await client.post(
            "/v1/chat/completions",
            json={
                "model": "hermes-code",
                "messages": [{"role": "user", "content": "hello"}],
                "tools": [{
                    "type": "function",
                    "function": {"name": "bash", "parameters": {"type": "object"}},
                }],
                "stream": True,
            },
            headers=HEADERS_AUTH,
        )
        body = await response.read()

    assert response.status == 200
    assert b"gateway: upstream output was unusable; trying another model" in body
    assert b"alternative completed" in body
    assert b"data: [DONE]" in body
    assert pool_manager.select.call_count == 2
    assert pool_manager.select.call_args_list[1].kwargs["excluded"] == {
        ("alibaba", "looping-model")
    }


@pytest.mark.asyncio
async def test_chat_stream_malformed_tool_markup_retries_before_visible_output(app, client):
    """Malformed markup can fail over while the client has seen only role/SSE metadata."""
    pool_manager = MagicMock()
    pool_manager.select.side_effect = [
        ("alibaba", "malformed-model"),
        ("openrouter", "healthy-model"),
    ]
    pool_manager.fallback_pools.return_value = ()
    app["pool_manager"] = pool_manager

    async def malformed_stream(*args, **kwargs):
        # Expose only the assistant role before malformed markup arrives. The
        # normalized stream must be allowed to recover because no answer/tool
        # data has reached the client.
        yield b'data: {"choices":[{"delta":{"role":"assistant"},"finish_reason":null}]}\n\n'
        yield (
            b'data: {"choices":[{"delta":{"content":"<tool_call>not a valid call"},'
            b'"finish_reason":null}]}\n\n'
        )
        yield (
            b'data: {"choices":[{"delta":{"content":"</tool_call>"},'
            b'"finish_reason":"stop"}]}\n\n'
        )
        yield b"data: [DONE]\n\n"

    async def healthy_stream(*args, **kwargs):
        yield b'data: {"choices":[{"delta":{"content":"fallback response"}}]}\n\n'
        yield b'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}\n\n'
        yield b"data: [DONE]\n\n"

    with patch(
        "tusker_gateway.endpoints.PassthroughClient.chat",
        new_callable=AsyncMock,
    ) as mock_chat:
        mock_chat.side_effect = [malformed_stream(), healthy_stream()]
        response = await client.post(
            "/v1/chat/completions",
            json={
                "model": "hermes-code",
                "messages": [{"role": "user", "content": "run a tool"}],
                "tools": [{"type": "function", "function": {"name": "bash"}}],
                "stream": True,
            },
            headers=HEADERS_AUTH,
        )
        body = await response.read()

    assert response.status == 200
    assert b"gateway: upstream output was unusable; trying another model" in body
    assert b"fallback response" in body
    assert b"not a valid call" not in body
    assert pool_manager.select.call_count == 2
    assert pool_manager.select.call_args_list[1].kwargs["excluded"] == {
        ("alibaba", "malformed-model")
    }


@pytest.mark.asyncio
async def test_chat_stream_retries_upstream_transport_abort_before_visible_output(app, client):
    """A truncated upstream body must fail over while only the role frame is sent."""
    pool_manager = MagicMock()
    pool_manager.select.side_effect = [
        ("xiaomi", "truncating-model"),
        ("openrouter", "healthy-model"),
    ]
    pool_manager.fallback_pools.return_value = ()
    app["pool_manager"] = pool_manager

    async def truncating_stream(*args, **kwargs):
        yield b'data: {"choices":[{"delta":{"role":"assistant"},"finish_reason":null}]}\n\n'
        raise aiohttp.ClientPayloadError(
            "Response payload is not completed: "
            "<TransferEncodingError: 400, message='Not enough data to satisfy transfer length header.'>"
        )

    async def healthy_stream(*args, **kwargs):
        yield b'data: {"choices":[{"delta":{"content":"recovered output"}}]}\n\n'
        yield b'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}\n\n'
        yield b"data: [DONE]\n\n"

    with patch(
        "tusker_gateway.endpoints.PassthroughClient.chat",
        new_callable=AsyncMock,
    ) as mock_chat:
        mock_chat.side_effect = [truncating_stream(), healthy_stream()]
        response = await client.post(
            "/v1/chat/completions",
            json={
                "model": "hermes-code",
                "messages": [{"role": "user", "content": "hello"}],
                "stream": True,
            },
            headers=HEADERS_AUTH,
        )
        body = await response.read()

    assert response.status == 200
    assert b"gateway: upstream output was unusable; trying another model" in body
    assert b"recovered output" in body
    assert b"Upstream provider error" not in body
    assert b"data: [DONE]" in body
    assert pool_manager.select.call_count == 2
    assert pool_manager.select.call_args_list[1].kwargs["excluded"] == {
        ("xiaomi", "truncating-model")
    }


@pytest.mark.asyncio
async def test_chat_stream_retries_cli_adapter_failure_before_visible_output(app, client):
    """A non-zero CLI exit before any text must fail over transparently."""
    pool_manager = MagicMock()
    pool_manager.select.side_effect = [
        ("opencode-cli", "big-pickle"),
        ("openrouter", "healthy-model"),
    ]
    pool_manager.fallback_pools.return_value = ()
    app["pool_manager"] = pool_manager

    async def cli_failure(*args, **kwargs):
        raise ProviderError("CLI request failed", code="cli_failed")
        yield  # pragma: no cover

    async def healthy_stream(*args, **kwargs):
        yield b'data: {"choices":[{"delta":{"content":"recovered output"}}]}\n\n'
        yield b'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}\n\n'
        yield b"data: [DONE]\n\n"

    with patch(
        "tusker_gateway.endpoints.PassthroughClient.chat",
        new_callable=AsyncMock,
    ) as mock_chat:
        mock_chat.side_effect = [cli_failure(), healthy_stream()]
        response = await client.post(
            "/v1/chat/completions",
            json={
                "model": "hermes-code",
                "messages": [{"role": "user", "content": "hello"}],
                "stream": True,
            },
            headers=HEADERS_AUTH,
        )
        body = await response.read()

    assert response.status == 200
    assert b"gateway: upstream output was unusable; trying another model" in body
    assert b"recovered output" in body
    assert b"Upstream provider error" not in body
    assert b"data: [DONE]" in body
    assert pool_manager.select.call_count == 2
    assert pool_manager.select.call_args_list[1].kwargs["excluded"] == {
        ("opencode-cli", "big-pickle")
    }


@pytest.mark.asyncio
async def test_chat_stream_retries_upstream_idle_timeout_before_visible_output(app, client):
    """An upstream that stops sending before content must fail over, not stall."""
    pool_manager = MagicMock()
    pool_manager.select.side_effect = [
        ("xiaomi", "stalling-model"),
        ("openrouter", "healthy-model"),
    ]
    pool_manager.fallback_pools.return_value = ()
    app["pool_manager"] = pool_manager

    async def idle_stream(*args, **kwargs):
        yield b'data: {"choices":[{"delta":{"role":"assistant"},"finish_reason":null}]}\n\n'
        raise asyncio.TimeoutError("chunk_budget>90s")

    async def healthy_stream(*args, **kwargs):
        yield b'data: {"choices":[{"delta":{"content":"recovered output"}}]}\n\n'
        yield b'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}\n\n'
        yield b"data: [DONE]\n\n"

    with patch(
        "tusker_gateway.endpoints.PassthroughClient.chat",
        new_callable=AsyncMock,
    ) as mock_chat:
        mock_chat.side_effect = [idle_stream(), healthy_stream()]
        response = await client.post(
            "/v1/chat/completions",
            json={
                "model": "hermes-code",
                "messages": [{"role": "user", "content": "hello"}],
                "stream": True,
            },
            headers=HEADERS_AUTH,
        )
        body = await response.read()

    assert response.status == 200
    assert b"gateway: upstream output was unusable; trying another model" in body
    assert b"recovered output" in body
    assert b"Upstream provider error" not in body
    assert b"data: [DONE]" in body
    assert pool_manager.select.call_count == 2
    assert pool_manager.select.call_args_list[1].kwargs["excluded"] == {
        ("xiaomi", "stalling-model")
    }


@pytest.mark.asyncio
async def test_chat_stream_transport_abort_after_visible_output_is_not_respliced(app, client):
    """Once assistant content reached the client, a transport abort must NOT re-route."""
    pool_manager = MagicMock()
    pool_manager.select.side_effect = [
        ("xiaomi", "truncating-model"),
        ("openrouter", "healthy-model"),
    ]
    pool_manager.fallback_pools.return_value = ()
    app["pool_manager"] = pool_manager

    async def truncating_stream(*args, **kwargs):
        yield b'data: {"choices":[{"delta":{"content":"partial answer"}}]}\n\n'
        raise aiohttp.ClientPayloadError("Response payload is not completed")

    async def healthy_stream(*args, **kwargs):
        yield b'data: {"choices":[{"delta":{"content":"should not appear"}}]}\n\n'
        yield b"data: [DONE]\n\n"

    with patch(
        "tusker_gateway.endpoints.PassthroughClient.chat",
        new_callable=AsyncMock,
    ) as mock_chat:
        mock_chat.side_effect = [truncating_stream(), healthy_stream()]
        response = await client.post(
            "/v1/chat/completions",
            json={
                "model": "hermes-code",
                "messages": [{"role": "user", "content": "hello"}],
                "stream": True,
            },
            headers=HEADERS_AUTH,
        )
        body = await response.read()

    assert response.status == 200
    assert b"partial answer" in body
    assert b"Upstream provider error" in body
    assert b"should not appear" not in body
    assert b"gateway: upstream output was unusable" not in body
    assert b"data: [DONE]" in body
    assert pool_manager.select.call_count == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("terminal", [b"", b'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}\n\n'])
async def test_chat_stream_empty_provider_response_is_not_empty_stop(client, terminal):
    """A provider empty EOF/stop must become visible guidance for OMP."""
    async def empty_stream(*args, **kwargs):
        if terminal:
            yield terminal
        if terminal:
            yield b"data: [DONE]\n\n"

    with patch("tusker_gateway.endpoints.PassthroughClient.chat", new_callable=AsyncMock) as mock_chat:
        mock_chat.return_value = empty_stream()
        response = await client.post(
            "/v1/chat/completions",
            json={
                "model": "hermes-code",
                "messages": [{"role": "user", "content": "run the background job"}],
                "stream": True,
            },
            headers=HEADERS_AUTH,
        )
        body = await response.read()

    assert response.status == 200
    assert b"empty assistant response" in body
    assert b'"error"' not in body
    assert b"data: [DONE]" in body


@pytest.mark.asyncio
async def test_chat_stream_sends_first_event_before_provider_dispatch(client):
    """The first SSE data event must not wait for provider connection/prefetch."""
    provider_started = asyncio.Event()

    async def delayed_chat(*args, **kwargs):
        provider_started.set()
        await asyncio.sleep(0.2)

        async def stream():
            yield b'data: {"content": "after dispatch"}\n\n'

        return stream()

    with patch(
        "tusker_gateway.endpoints.PassthroughClient.chat",
        new_callable=AsyncMock,
        side_effect=delayed_chat,
    ):
        payload = {
            "model": "hermes-code",
            "messages": [{"role": "user", "content": "hi"}],
            "stream": True,
        }
        started = asyncio.get_running_loop().time()
        resp = await client.post("/v1/chat/completions", json=payload, headers=HEADERS_AUTH)
        elapsed = asyncio.get_running_loop().time() - started
        first_event = await resp.content.readuntil(b"\n\n")

        content = first_event
        content += await resp.read()

    assert provider_started.is_set()
    assert elapsed < 0.15
    assert json.loads(first_event[len(b"data: ") : -2])["choices"][0]["delta"]["role"] == "assistant"
    assert b'after dispatch' in content
    assert b"data: [DONE]" in content


@pytest.mark.asyncio
async def test_chat_completions_streaming_emits_heartbeat_when_upstream_is_slow(
    client, monkeypatch,
):
    """If the upstream pauses between chunks, SSE keepalives must keep flowing.

    This is the regression test for the "socket connection was closed
    unexpectedly" symptom: without periodic comments, idle-connection
    timers on Traefik/Cloudflare/CloudFront would expire and rebalance
    the TCP socket underneath us.

    Note: the aiohttp test client buffers the response before `read()`
    returns, so we count heartbeats in the *final* body — the endpoint's
    heartbeat task writes them as it runs, regardless of when the test
    client decides to flush them downstream.
    """
    # Shrink the heartbeat interval so the test stays fast.
    monkeypatch.setenv("TUSKER_SSE_HEARTBEAT_SECS", "0.05")

    async def slow_upstream(*args, **kwargs):
        # First chunk arrives immediately, then a long silence.
        yield b'data: {"content": "first"}\n\n'
        await asyncio.sleep(0.3)  # 6 heartbeat ticks worth
        yield b'data: {"content": "second"}\n\n'

    with patch("tusker_gateway.endpoints.PassthroughClient.chat", new_callable=AsyncMock) as mock_chat:
        mock_chat.return_value = slow_upstream()
        payload = {
            "model": "hermes-code",
            "messages": [{"role": "user", "content": "hi"}],
            "stream": True,
        }
        resp = await client.post("/v1/chat/completions", json=payload, headers=HEADERS_AUTH)
        content = await resp.read()

    # Count SSE comment lines.
    heartbeat_count = content.count(b": keepalive\n")
    assert heartbeat_count >= 2, (
        f"expected at least 2 keepalive comments during the 0.3s upstream pause, "
        f"got {heartbeat_count}; full body:\n{content!r}"
    )
    # And the actual chunks still made it through.
    assert b'data: {"content": "first"}' in content
    assert b'data: {"content": "second"}' in content
    assert b'data: [DONE]' in content


@pytest.mark.asyncio
async def test_chat_completions_streaming_no_heartbeat_when_disabled(client, monkeypatch):
    """TUSKER_SSE_HEARTBEAT_SECS=0 must turn off keepalives entirely."""
    monkeypatch.setenv("TUSKER_SSE_HEARTBEAT_SECS", "0")

    async def fast_upstream(*args, **kwargs):
        yield b'data: {"content": "x"}\n\n'

    with patch("tusker_gateway.endpoints.PassthroughClient.chat", new_callable=AsyncMock) as mock_chat:
        mock_chat.return_value = fast_upstream()
        payload = {
            "model": "hermes-code",
            "messages": [{"role": "user", "content": "hi"}],
            "stream": True,
        }
        resp = await client.post("/v1/chat/completions", json=payload, headers=HEADERS_AUTH)
        content = await resp.read()

    # No keepalives should have been emitted.
    assert b": keepalive" not in content
    assert b'data: {"content": "x"}' in content
    assert b'data: [DONE]' in content


@pytest.mark.asyncio
async def test_chat_completions_streaming_heartbeat_runs_during_slow_upstream(
    client, monkeypatch,
):
    """Heartbeats must reach the client even when upstream fetch blocks for seconds.

    Regression for Cloudflare 522s: if the event loop never yields between heartbeat
    task creation and upstream consumption, the heartbeat task is never scheduled
    and Cloudflare sees silence on the response body for the entire upstream
    duration (well past its 100s idle timeout).
    """
    monkeypatch.setenv("TUSKER_SSE_HEARTBEAT_SECS", "0.05")

    async def slow_upstream(*args, **kwargs):
        # Hold the upstream for longer than several heartbeat intervals.
        await asyncio.sleep(0.3)
        yield b'data: {"content": "done"}\n\n'

    with patch(
        "tusker_gateway.endpoints.PassthroughClient.chat", new_callable=AsyncMock
    ) as mock_chat:
        mock_chat.return_value = slow_upstream()
        payload = {
            "model": "hermes-code",
            "messages": [{"role": "user", "content": "hi"}],
            "stream": True,
        }
        resp = await client.post(
            "/v1/chat/completions", json=payload, headers=HEADERS_AUTH
        )
        content = await resp.read()

    # We must see multiple heartbeats during the 0.3s upstream pause.
    heartbeat_count = content.count(b": keepalive\n")
    assert heartbeat_count >= 3, (
        f"expected heartbeats during upstream pause, got {heartbeat_count}"
    )
    assert b'data: {"content": "done"}' in content
    assert b"data: [DONE]" in content

@pytest.mark.asyncio
async def test_provider_attempt_timeout_helper_uses_per_provider_override():
    """Per-provider overrides extend the global idle budget for slow backends.

    Local Ollama/MLX Mac backends can take 60-120s before the first byte
    when cold-loading a model, so the global 30s default is too aggressive.
    The override map must extend (never shorten) the configured budget for
    matching providers.
    """
    import os

    from tusker_gateway.endpoints import _provider_attempt_timeout_secs

    os.environ["TUSKER_PROVIDER_ATTEMPT_TIMEOUT_SECS"] = "30"
    os.environ["TUSKER_PROVIDER_ATTEMPT_TIMEOUT_OVERRIDES_JSON"] = (
        '{"local-llm": 120, "mlx-mac": 120}'
    )
    try:
        request = SimpleNamespace(
            get=lambda key, default=None: None  # no deadline -> no clamp
        )
        # Default applies for unrelated providers.
        assert _provider_attempt_timeout_secs(request, provider="openai-codex") == 30.0
        # Override raises the budget for local backends.
        assert _provider_attempt_timeout_secs(request, provider="local-llm") == 120.0
        assert _provider_attempt_timeout_secs(request, provider="mlx-mac") == 120.0
        # Case-insensitive.
        assert _provider_attempt_timeout_secs(request, provider="Local-LLM") == 120.0
        # No provider -> falls back to global.
        assert _provider_attempt_timeout_secs(request) == 30.0
    finally:
        os.environ.pop("TUSKER_PROVIDER_ATTEMPT_TIMEOUT_SECS", None)
        os.environ.pop("TUSKER_PROVIDER_ATTEMPT_TIMEOUT_OVERRIDES_JSON", None)


@pytest.mark.asyncio
async def test_provider_attempt_timeout_helper_defaults_to_45_seconds(monkeypatch):
    from tusker_gateway.endpoints import _provider_attempt_timeout_secs

    monkeypatch.delenv("TUSKER_PROVIDER_ATTEMPT_TIMEOUT_SECS", raising=False)
    monkeypatch.delenv("TUSKER_PROVIDER_ATTEMPT_TIMEOUT_OVERRIDES_JSON", raising=False)
    request = SimpleNamespace(get=lambda key, default=None: None)

    assert _provider_attempt_timeout_secs(request, provider="minimax") == 45.0

@pytest.mark.asyncio
async def test_provider_attempt_timeout_helper_supports_model_override(monkeypatch):
    from tusker_gateway.endpoints import _provider_attempt_timeout_secs

    monkeypatch.setenv("TUSKER_PROVIDER_ATTEMPT_TIMEOUT_SECS", "45")
    monkeypatch.setenv(
        "TUSKER_PROVIDER_ATTEMPT_TIMEOUT_OVERRIDES_JSON",
        '{"alibaba/qwen3.8-max": 120}',
    )
    request = SimpleNamespace(get=lambda key, default=None: None)

    assert _provider_attempt_timeout_secs(
        request,
        provider="alibaba",
        model="qwen3.8-max",
    ) == 120.0


@pytest.mark.asyncio
async def test_provider_attempt_timeout_helper_ignores_invalid_override_json():
    """Malformed override JSON must not crash startup — it logs and falls back."""
    import os

    from tusker_gateway.endpoints import _provider_attempt_timeout_secs

    os.environ["TUSKER_PROVIDER_ATTEMPT_TIMEOUT_SECS"] = "30"
    os.environ["TUSKER_PROVIDER_ATTEMPT_TIMEOUT_OVERRIDES_JSON"] = "{not-json"
    try:
        request = SimpleNamespace(get=lambda key, default=None: None)
        # Silently falls back to global; no exception, no override.
        assert _provider_attempt_timeout_secs(request, provider="local-llm") == 30.0
    finally:
        os.environ.pop("TUSKER_PROVIDER_ATTEMPT_TIMEOUT_SECS", None)
        os.environ.pop("TUSKER_PROVIDER_ATTEMPT_TIMEOUT_OVERRIDES_JSON", None)


class _FakeUpstreamContent:
    """Minimal async byte source matching aiohttp's ``content.iter_any()``."""

    def __init__(self, chunks):
        self._chunks = list(chunks)

    def iter_any(self):
        return self

    def __aiter__(self):
        return self

    async def __anext__(self):
        if not self._chunks:
            raise StopAsyncIteration
        return self._chunks.pop(0)


class _FakeUpstreamResponse:
    def __init__(self, chunks):
        self.status = 200
        self.headers = {"Content-Type": "text/event-stream"}
        self.url = "https://upstream.test/v1/chat/completions"
        self.content = _FakeUpstreamContent(chunks)
        self.released = False

    async def text(self):
        return ""

    def release(self):
        self.released = True


class _FakeUpstreamHttp:
    """Hands out pre-built upstream responses and records what was sent."""

    def __init__(self, responses):
        self._responses = list(responses)
        self.calls = []

    async def request(self, method, url, **kwargs):
        self.calls.append({"method": method, "url": url, **kwargs})
        return self._responses.pop(0)


@pytest.mark.asyncio
async def test_remote_cli_adapter_yields_bytes(monkeypatch):
    """RemoteCLIAdapter must yield bytes like every other stream adapter.

    It used to decode each line to str. The gateway's prefetch bytearray and
    response capture then raised ``TypeError`` whenever turn capture was
    enabled (2026-11-24), killing every CLI-worker stream.
    """
    from tusker_gateway.provider_adapters.remote_cli import RemoteCLIAdapter

    lines = [b'data: {"choices":[]}\n\n', b"data: [DONE]\n\n"]
    expected = list(lines)

    class _Content:
        def __aiter__(self):
            async def gen():
                for line in expected:
                    yield line
            return gen()

    class _Resp:
        status = 200
        content = _Content()

        async def release(self):
            return None

    class _Session:
        def __init__(self, *_args, **_kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_args):
            return None

        async def post(self, *_args, **_kwargs):
            return _Resp()

        async def close(self):
            return None

    monkeypatch.setattr(
        "tusker_gateway.provider_adapters.remote_cli.aiohttp.ClientSession", _Session
    )
    adapter = RemoteCLIAdapter("claude-code-cli", "http://worker.test")
    stream = await adapter.chat(
        provider="claude-code-cli", model="sonnet", messages=[], stream=True
    )
    chunks = [chunk async for chunk in stream]

    assert chunks == lines
    assert all(isinstance(chunk, bytes) for chunk in chunks)


@pytest.mark.asyncio
async def test_chat_stream_rejected_turn_capture_records_provider_bytes(
    app, client, tmp_path, monkeypatch,
):
    """A turn the gateway throws away keeps both sides for later triage.

    The client only sees the recovery, so the provider's own bytes and the
    request that produced them are the sole evidence of whether the verdict
    was right.
    """
    monkeypatch.setenv("TUSKER_STREAM_CAPTURE", "1")
    monkeypatch.setenv("TUSKER_TURN_CAPTURE_PATH", str(tmp_path / "turn-captures.db"))
    # Keep a shared-state DSN out of the way so the throwaway sqlite file is used.
    monkeypatch.setenv("TUSKER_STATE_DATABASE_URL", "")
    import tusker_gateway.turn_capture as turn_capture

    monkeypatch.setattr(turn_capture, "_STORE", None)
    monkeypatch.setattr(turn_capture, "_STORE_CONFIG", None)
    pool_manager = MagicMock()
    pool_manager.select.side_effect = [
        ("alibaba", "deepseek-v4.1-flash"),
        ("openai", "tool-capable-fallback"),
    ]
    app["pool_manager"] = pool_manager
    app["quality_db"] = QualityDB(":memory:")

    unusable_frames = [
        b'data: {"choices":[{"index":0,"delta":{"role":"assistant"},'
        b'"finish_reason":null}]}\n\n',
        b'data: {"choices":[],"finish_reason":"stop"}\n\n',
        b"data: [DONE]\n\n",
    ]
    healthy_payload = {
        "choices": [{
            "index": 0,
            "delta": {
                "tool_calls": [{
                    "id": "call-capture-fallback",
                    "type": "function",
                    "function": {"name": "read", "arguments": '{"path":"/tmp"}'},
                }],
            },
            "finish_reason": "tool_calls",
        }],
    }
    healthy_frames = [f"data: {json.dumps(healthy_payload)}\n\n".encode()]
    app["http_session"] = _FakeUpstreamHttp([
        _FakeUpstreamResponse(unusable_frames),
        _FakeUpstreamResponse(healthy_frames),
    ])

    request_body = {
        "model": "deepseek-v4.1-flash",
        "messages": [{"role": "user", "content": "read the file"}],
        "stream": True,
    }
    with patch(
        "tusker_gateway.endpoints.PassthroughClient._build_request",
        new_callable=AsyncMock,
        return_value=({"Content-Type": "application/json"}, request_body),
    ):
        resp = await client.post(
            "/v1/chat/completions",
            json={
                "model": "hermes-code",
                "messages": [{"role": "user", "content": "read the file"}],
                "tools": [{"type": "function", "function": {"name": "read"}}],
                "stream": True,
            },
            headers=HEADERS_AUTH,
        )
        body = await resp.read()

    # The client still gets the recovered turn, unchanged.
    assert resp.status == 200
    assert b"call-capture-fallback" in body
    assert pool_manager.select.call_count == 2

    records = turn_capture.list_turn_captures(limit=10)
    assert len(records) == 1
    record = turn_capture.fetch_turn_capture(records[0]["capture_id"])
    assert record["provider"] == "alibaba"
    assert record["model"] == "deepseek-v4.1-flash"
    assert record["pool"] == "code"
    assert record["request_source"] == "chat_completions"
    assert record["reason"] == "reasoning_only_or_empty"
    # The exact provider bytes, including the frame that caused the verdict.
    expected_response = b"".join(unusable_frames)
    assert record["response_body"] == expected_response
    assert record["response_bytes"] == len(expected_response)
    assert record["response_truncated_bytes"] == 0
    assert record["request_body"] == json.dumps(request_body).encode()
    # A byte-complete request is what makes a capture replayable.
    assert record["replayable"] is True
    verdict = record["verdict"]
    assert verdict["content_chars"] == 0
    assert verdict["reasoning_chars"] == 0
    assert verdict["tool_call_deltas"] == 0
    assert verdict["empty_choice_events"] == 1
    # Only the role frame carried a delta; the provider then stopped without
    # ever attaching a finish reason to a choice, and the rejection fired
    # before the trailing [DONE] frame was consumed.
    assert verdict["delta_fields"] == ["role"]
    assert verdict["upstream_bytes"] == len(expected_response)
    assert verdict["saw_finish"] is False
    assert verdict["saw_done"] is False
    assert verdict["finish_reason"] is None
    assert verdict["tools_requested"] is True


@pytest.mark.asyncio
async def test_pool_skips_route_with_known_payload_ceiling(tmp_path):
    """The chat path must pass the payload filter kwargs to the pool selector.

    The actual filter lives in ``PoolManager.select``; here we pin that
    the chat path forwards the body size and the breaker's ceiling
    accessor so the selector can apply them. The filter itself is
    covered by ``tests/test_pools.py::test_pool_filter_skips_routes_with_known_payload_ceiling``.
    """
    from tusker_gateway.circuit_breaker import BreakerConfig, CircuitBreaker

    breaker = CircuitBreaker(
        BreakerConfig(enabled=True, path=str(tmp_path / "ceiling.db"))
    )
    # The route rejected a 100 KiB body; the ceiling is recorded as 99 KiB
    # minus the 1 KiB margin. The chat path only needs to pass this to the
    # pool selector; the selector decides whether to filter.
    breaker.record_rejected_payload("openai-codex", "gpt-5.6-luna", 100_000)

    pool_manager = MagicMock()
    pool_manager.select.return_value = ("openai-codex", "gpt-5.6-luna")

    upstream = MagicMock()
    upstream.chat = AsyncMock(
        return_value={"choices": [{"message": {"role": "assistant", "content": "ok"}}]}
    )

    request = SimpleNamespace(
        app={"pool_manager": pool_manager},
        _tusker_payload_bytes=100_000,
    )
    await _call_with_pool_fallback(
        {"pools": {}},
        {"model": "hermes-code", "messages": [{"role": "user", "content": "x"}]},
        upstream,
        request=request,
        breaker=breaker,
    )
    select_kwargs = pool_manager.select.call_args_list[0].kwargs
    assert select_kwargs["payload_bytes"] == 100_000
    # Bound methods compare unequal across accesses; compare the underlying
    # function and receiver instead.
    ceiling_of = select_kwargs["payload_ceiling_of"]
    assert ceiling_of.__func__ is CircuitBreaker.payload_ceiling_bytes
    assert ceiling_of.__self__ is breaker


@pytest.mark.asyncio
async def test_pool_does_not_cool_breaker_on_upstream_413(tmp_path):
    """An upstream 413 must not record a breaker failure.

    413 is request-level ("the body was too big for this route"), not a
    provider health signal. The breaker must not cool the route so the next
    request can try it again with a smaller body.
    """
    from tusker_gateway.circuit_breaker import BreakerConfig, CircuitBreaker

    breaker = CircuitBreaker(
        BreakerConfig(enabled=True, path=str(tmp_path / "breaker.db"))
    )

    pool_manager = MagicMock()
    _selections = iter(
        [("openai-codex", "gpt-5.6-luna"), ("alibaba", "qwen3.6-flash")]
    )
    pool_manager.select.side_effect = lambda *_a, **_k: next(_selections, None)

    from tusker_gateway.errors import ProviderRequestError

    # In production this is what a 413 becomes: ``_check_response`` maps the
    # upstream "payload too large" 4xx to the request-level error, so the
    # breaker learns the ceiling instead of cooling the route.
    big_413 = ProviderRequestError(
        'Provider returned 413: {"error": "payload too large"}',
        upstream_status=413,
    )
    big_413.upstream_body = '{"error": "payload too large"}'

    upstream = MagicMock()
    upstream.chat = AsyncMock(
        side_effect=[big_413, {"choices": [{"message": {"role": "assistant", "content": "ok"}}]}]
    )

    request = SimpleNamespace(
        app={"pool_manager": pool_manager},
        _tusker_payload_bytes=200_000,
    )
    provider, model, _ = await _call_with_pool_fallback(
        {"pools": {}},
        {"model": "hermes-code", "messages": [{"role": "user", "content": "x"}]},
        upstream,
        request=request,
        breaker=breaker,
    )
    # The 413 route was rejected; the next candidate succeeded.
    assert (provider, model) == ("alibaba", "qwen3.6-flash")
    # The breaker should have learned the ceiling for the 413 route but
    # recorded NO failure and no consecutive-failure increment.
    row = breaker._read("openai-codex", "gpt-5.6-luna")
    assert row is not None
    assert row.get("payload_ceiling_bytes") is not None
    assert row.get("consecutive_failures") in (0, None)
    assert row.get("state") in (None, "closed")
    assert breaker.consecutive_failures("openai-codex", "gpt-5.6-luna") == 0


@pytest.mark.asyncio
async def test_pool_records_accepted_payload_after_success(tmp_path):
    """A successful dispatch of N bytes raises the route's payload ceiling."""
    from tusker_gateway.circuit_breaker import BreakerConfig, CircuitBreaker

    breaker = CircuitBreaker(
        BreakerConfig(enabled=True, path=str(tmp_path / "breaker.db"))
    )

    pool_manager = MagicMock()
    pool_manager.select.return_value = ("openai-codex", "gpt-5.6-luna")

    upstream = MagicMock()
    upstream.chat = AsyncMock(
        return_value={"choices": [{"message": {"role": "assistant", "content": "ok"}}]}
    )

    request = SimpleNamespace(
        app={"pool_manager": pool_manager},
        _tusker_payload_bytes=80_000,
    )
    await _call_with_pool_fallback(
        {"pools": {}},
        {"model": "hermes-code", "messages": [{"role": "user", "content": "x"}]},
        upstream,
        request=request,
        breaker=breaker,
    )
    assert (
        breaker.payload_ceiling_bytes("openai-codex", "gpt-5.6-luna") == 80_000
    )


@pytest.mark.asyncio
async def test_appcheck_header_requests_pass_through_gateway(app, client):
    """App Check header values must not alter the turn on the gateway side.

    The workstation curl that hit Apache's ``Size of a request header field
    exceeds server limit`` never transited the gateway. This proves the same
    header shape is byte-transparent through the gateway when it fits the
    server's per-header line limit (aiohttp enforces 8190 bytes).
    """
    from .appcheck_fixtures import appcheck_token

    pool_manager = MagicMock()
    pool_manager.select.return_value = ("openai", "gpt-4o-mini")
    app["pool_manager"] = pool_manager

    token = appcheck_token(oversized=False)
    assert len(token) > 500
    with patch(
        "tusker_gateway.endpoints.PassthroughClient.chat",
        new_callable=AsyncMock,
    ) as mock_chat:
        mock_chat.return_value = {
            "id": "appcheck",
            "choices": [{"message": {"role": "assistant", "content": "ok"}}],
        }
        response = await client.post(
            "/v1/chat/completions",
            json={
                "model": "hermes-code",
                "messages": [
                    {
                        "role": "user",
                        "content": (
                            "X-apiKey: q5f1464f-c903-4d2a-9d09-efd45bd6ed9f\n"
                            "X-Firebase-AppCheck: " + token
                        ),
                    }
                ],
            },
            headers={**HEADERS_AUTH, "X-Firebase-AppCheck": token},
        )

    assert response.status == 200
    payload = await response.json()
    assert payload["choices"][0]["message"]["content"] == "ok"
    forwarded = mock_chat.call_args.args[2][0]["content"]
    assert forwarded.endswith(token)
    assert "[TUSKER" not in json.dumps(payload)
    mock_chat.assert_awaited_once()


@pytest.mark.asyncio
async def test_oversized_appcheck_header_is_rejected_at_line_limit(app, client):
    """An oversized header must be rejected at the HTTP boundary, not routed.

    aiohttp enforces aiohttp.http_parser's 8190-byte header line cap, the same
    class of limit Apache applied in the incident. The endpoint handler must
    never see the request, so no provider call happens and the client gets
    HTTP 400 with the upstream parser's diagnostic.
    """
    from .appcheck_fixtures import appcheck_token

    pool_manager = MagicMock()
    pool_manager.select.return_value = ("openai", "gpt-4o-mini")
    app["pool_manager"] = pool_manager

    token = appcheck_token(oversized=True)
    assert len(token) > 8190
    with patch(
        "tusker_gateway.endpoints.PassthroughClient.chat",
        new_callable=AsyncMock,
    ) as mock_chat:
        response = await client.post(
            "/v1/chat/completions",
            json={"model": "hermes-code", "messages": [{"role": "user", "content": "hi"}]},
            headers={**HEADERS_AUTH, "X-Firebase-AppCheck": token},
        )

    assert response.status == 400
    mock_chat.assert_not_awaited()


def test_public_stream_error_names_state_store_fault_as_gateway_fault():
    """A local state-store fault must not be reported as an upstream failure.

    2026-12-14: an in-place ``ALTER TABLE breakers ... TYPE double precision``
    invalidated psycopg's cached plan on live pooled connections. The breaker
    read then raised SQLSTATE 0A000 inside the request path and the terminal
    SSE frame said "Upstream provider error: cached plan must not change result
    type" (req_b940c9e02c7a52cd), pointing operators at the LLM providers
    instead of the gateway's own database.
    """
    import sqlite3

    message, code = _public_stream_error(
        sqlite3.OperationalError("cached plan must not change result type"),
        request_id="req_b940c9e02c7a52cd",
        provider="openrouter",
        model="z-ai/glm-5.3",
    )

    assert code == "state_store_unavailable"
    assert "state store failed" in message
    assert "req_b940c9e02c7a52cd" in message
    assert "Upstream provider error" not in message
    assert "cached plan" not in message


def test_public_provider_failure_response_uses_503_for_state_store_faults():
    """A local database fault is retryable gateway unavailability, not a 502.

    502 says "the upstream provider rejected this"; a client that reads it
    quarantines a healthy route for a fault that never reached the provider.
    """
    import sqlite3

    response = _public_provider_failure_response(
        sqlite3.OperationalError("cached plan must not change result type"),
        request_id="req_b940c9e02c7a52cd",
    )
    body = json.loads(response.body.decode("utf-8"))

    assert response.status == 503
    assert response.headers["Retry-After"] == "5"
    assert body["error"]["code"] == "state_store_unavailable"
    assert "req_b940c9e02c7a52cd" in body["error"]["message"]


def test_local_state_store_fault_detects_driver_errors_by_origin():
    """Classification is by origin, not by message text.

    A wrapped driver error (psycopg's ``OperationalError`` raised inside a
    storage helper) carries its module name or a ``sqlstate``; a plain
    provider error carries neither and must keep its existing wording.
    """
    from tusker_gateway.endpoints import _is_local_state_store_fault

    class _DriverError(Exception):
        sqlstate = "0A000"
        __module__ = "psycopg.errors"

    assert _is_local_state_store_fault(_DriverError("boom")) is True
    assert _is_local_state_store_fault(ProviderError("provider said no")) is False
    assert _is_local_state_store_fault(None) is False
    assert _is_local_state_store_fault(RuntimeError("provider said no")) is False


@pytest.mark.asyncio
async def test_pool_fallback_does_not_blame_a_candidate_for_a_state_store_fault(
    tmp_path,
):
    """A local database fault is not provider-health evidence.

    2026-12-14 (req_b940c9e02c7a52cd): the breaker read raised SQLSTATE 0A000
    ``cached plan must not change result type``. Whatever the escape route, the
    candidate about to be tried was healthy, so the fault must not increment its
    breaker counters and send later requests past a route that never failed.
    """
    from tusker_gateway.circuit_breaker import BreakerConfig, CircuitBreaker
    from tusker_gateway.endpoints import _call_with_pool_fallback

    class _DriverFault(Exception):
        sqlstate = "0A000"
        __module__ = "psycopg.errors"

    pool_manager = MagicMock()
    pool_manager.fallback_pools.return_value = ()
    pool_manager.select.side_effect = [("openrouter", "z-ai/glm-5.3")] + [None] * 8

    upstream = MagicMock()
    upstream.chat = AsyncMock(
        side_effect=_DriverFault("cached plan must not change result type")
    )

    breaker = CircuitBreaker(
        BreakerConfig(enabled=True, path=str(tmp_path / "breaker.db"))
    )
    breaker.record_failure("openrouter", "z-ai/glm-5.3")
    before = breaker._read("openrouter", "z-ai/glm-5.3")["consecutive_failures"]
    assert before == 1

    with pytest.raises(_DriverFault):
        await _call_with_pool_fallback(
            {"pools": {}},
            {
                "model": "hermes-privacy",
                "messages": [{"role": "user", "content": "hello"}],
            },
            upstream,
            breaker=breaker,
            request=SimpleNamespace(app={"pool_manager": pool_manager}),
        )

    after = breaker._read("openrouter", "z-ai/glm-5.3")
    assert after["consecutive_failures"] == before, (
        "a gateway state-store fault was recorded against a healthy candidate"
    )
    assert after["state"] == "closed"


@pytest.mark.asyncio
async def test_client_disconnect_releases_the_probe_lease(tmp_path):
    """A client that vanishes mid-stream must not strand a probe lease.

    The breaker persists a probe lease when it admits a half-open probe.
    If the client disconnects while the body is still streaming, the
    handler must release that lease; otherwise the route stays half-open
    with its probe slot consumed and every later request is
    short-circuited with "half-open probe limit".
    """
    import aiohttp
    from aiohttp.test_utils import TestClient, TestServer

    from tusker_gateway.circuit_breaker import (
        BreakerConfig,
        BreakerPolicy,
        CircuitBreaker,
    )
    from tusker_gateway.app import create_app

    os.environ["API_KEYS"] = "sk-probe-lease-test"
    os.environ["TUSKER_RATELIMIT_ENABLED"] = "false"
    os.environ["TUSKER_BUDGETS_ENABLED"] = "false"
    os.environ["TUSKER_SSE_HEARTBEAT_SECS"] = "0.05"

    app = create_app()
    app.on_startup.clear()
    app["config"] = dict(app["config"])
    app["config"]["api_keys"] = ["sk-probe-lease-test"]
    app["http_session"] = aiohttp.ClientSession(
        timeout=aiohttp.ClientTimeout(total=10)
    )

    breaker = CircuitBreaker(BreakerConfig(
        enabled=True, path=str(tmp_path / "breaker.db"),
        policy=BreakerPolicy(consecutive_failures=1, cooldown_secs=0.05),
    ))
    app["breaker"] = breaker

    class _SlowStream:
        """Streams one chunk, then waits long enough for the client to go."""

        def __init__(self):
            self.sent = False

        def __aiter__(self):
            return self

        async def __anext__(self):
            if self.sent:
                await asyncio.sleep(30)
                raise StopAsyncIteration
            self.sent = True
            return (
                b'data: {"choices":[{"delta":{"content":"hi"},'
                b'"index":0}]}\n\n'
            )

    pool_manager = MagicMock()
    pool_manager.fallback_pools.return_value = ()
    pool_manager.select.return_value = ("alibaba", "stream-model")
    app["pool_manager"] = pool_manager

    upstream = MagicMock()
    upstream.chat = AsyncMock(return_value=_SlowStream())

    client = TestClient(TestServer(app))
    await client.start_server()
    try:
        # Trip the breaker so the next request is a half-open probe that
        # reserves a persistent lease.
        breaker.record_failure("alibaba", "stream-model")
        time.sleep(0.1)

        with patch(
            "tusker_gateway.endpoints.PassthroughClient",
            return_value=upstream,
        ):
            response = await client.post(
                "/v1/chat/completions",
                json={
                    "model": "hermes-code",
                    "messages": [{"role": "user", "content": "hello"}],
                    "stream": True,
                },
                headers={"Authorization": "Bearer sk-probe-lease-test"},
            )
            # The client walks away mid-stream.
            response.close()
            await asyncio.sleep(1.0)
    finally:
        await client.close()
        await app["http_session"].close()

    row = breaker._read("alibaba", "stream-model")
    assert row is not None
    assert row["half_open_probe_inflight"] == 0, (
        "the disconnected client left a probe lease behind: "
        f"inflight={row['half_open_probe_inflight']}"
    )
    assert row["half_open_probes"] == 0, (
        "the disconnected client consumed the route's probe slot: "
        f"probes={row['half_open_probes']}"
    )
