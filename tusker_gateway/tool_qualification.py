"""Qualify auto-discovered models against the gateway tool-call contract.

The command is intentionally a separate, low-concurrency operation. It sends
one harmless fictional tool request per selected model through the gateway's
public boundary and stores only the behavioral result, never the response
body or any credential.

Usage::

    python -m tusker_gateway.tool_qualification --pool code
    tusker-gateway-qualify-tools --pool code --max-concurrency 1
"""
from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import uuid
import time
import aiohttp
from pathlib import Path
from typing import Any
from tusker_gateway.catalog import CatalogRegistry, advertised_output_modalities
from tusker_gateway.config import load_config
from tusker_gateway.cooldown import is_account_quota_exhausted as _is_account_quota_exhausted
from tusker_gateway.cooldown import is_permanently_failed
from tusker_gateway.model_capability import (
    MODEL_CAPABILITY_PROBE_VERSION,
    ModelCapabilityDB,
    default_model_capability_db_path,
)
from tusker_gateway.pools import PoolManager, is_general_chat_model
from tusker_gateway.tool_capability import (
    TOOL_CAPABILITY_PROBE_VERSION,
    ToolCapabilityDB,
    ToolCapabilityLevel,
    default_tool_capability_db_path,
)
logger = logging.getLogger(__name__)

COMPOSITE_CAPABILITY_PROBE_VERSION = "image-tool-contract-v3"
COMPOSITE_CAPABILITY = "input_image_tools"
_COMPOSITE_PROBE_RETRY_DELAY_SECS = 2.0
_COMPOSITE_PROBE_LOCK: asyncio.Lock | None = None
_COMPOSITE_PROBE_LOCK_LOOP: asyncio.AbstractEventLoop | None = None


def _composite_probe_lock() -> asyncio.Lock:
    """Return the process-wide single-flight lock for composite probing.

    Created lazily, and recreated when the running loop changes, so the lock
    is never left bound to a closed loop (the maintenance loop and a CLI
    invocation can otherwise share this module across ``asyncio.run`` calls).
    """
    global _COMPOSITE_PROBE_LOCK, _COMPOSITE_PROBE_LOCK_LOOP
    loop = asyncio.get_running_loop()
    if _COMPOSITE_PROBE_LOCK is None or _COMPOSITE_PROBE_LOCK_LOOP is not loop:
        _COMPOSITE_PROBE_LOCK = asyncio.Lock()
        _COMPOSITE_PROBE_LOCK_LOOP = loop
    return _COMPOSITE_PROBE_LOCK


def _composite_probe_was_rate_limited(result: dict[str, Any]) -> bool:
    """Return whether the gateway itself answered the probe with a 429."""
    return int(result.get("http_status") or 0) == 429 or str(
        result.get("failure_class") or ""
    ).strip().lower() == "rate_limited"


def _composite_probe_keeps_passing_evidence(
    existing: Any,
    result: dict[str, Any],
) -> bool:
    """Return whether a transient probe result must not replace passing evidence."""
    if existing is None:
        return False
    if str(getattr(existing, "status", "") or "").strip().lower() != "passed":
        return False
    if getattr(existing, "probe_version", None) != COMPOSITE_CAPABILITY_PROBE_VERSION:
        return False
    return str(result.get("status") or "").strip().lower() == "unavailable"

PROBE_TOOL_NAME = "tusker_capability_probe"
PROBE_PATH = "/tmp/tusker-tool-capability-probe"
IMAGE_PROBE_COLOR = "green"


def _composite_probe_max_tokens() -> int:
    """Output budget for one composite image+tools probe.

    Reasoning models can spend several thousand tokens on chain-of-thought
    before emitting the required tool call. A 2,048-token cap made
    ``synthetic/hf:Qwen/Qwen3.8-27B`` end with ``output_budget_exhausted``
    after 9,004 reasoning characters (req_918ddeb1f2b61523, 2026-11-22), so
    the probe recorded a false ``unavailable`` and held the route out of the
    privacy pool. The same probe passes at 8,192 and 16,384. Keep the default
    generous; operators can lower it with the env var if a provider bills
    heavily for qualification traffic.
    """
    try:
        value = int(float(os.environ.get("TUSKER_COMPOSITE_QUALIFICATION_MAX_TOKENS", "16384")))
    except (TypeError, ValueError):
        return 16384
    return max(1024, value)


def _behavioral_probe_max_tokens() -> int:
    """Output budget for one behavioral tool-contract probe.

    Inkling 2 Mini reasons before it emits the call. At the historical
    192-token cap it spent the whole budget on ``reasoning`` and finished
    with ``length`` and zero tool calls, so the probe recorded a false
    ``unavailable`` for a route that satisfies the contract at a larger
    budget (measured 2026-11-27: 0 calls at 192, a clean
    ``finish_reason: tool_calls`` once the budget covers the reasoning
    preamble). The same reasoning-model false negative is why
    ``_composite_probe_max_tokens`` already defaults high.
    """
    try:
        value = int(float(os.environ.get("TUSKER_TOOL_QUALIFICATION_MAX_TOKENS", "16384")))
    except (TypeError, ValueError):
        return 16384
    return max(1024, value)


PROBE_TOOL: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": PROBE_TOOL_NAME,
        "description": "Return a fixed harmless result. Never execute commands.",
        "parameters": {
            "type": "object",
            "properties": {"path": {"type": "string"}},
            "required": ["path"],
            "additionalProperties": False,
        },
    },
}

IMAGE_PROBE_TOOL: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": PROBE_TOOL_NAME,
        "description": "Return the harmless probe result and the color observed in the image.",
        "parameters": {
            "type": "object",
            "properties": {
                "path": {"type": "string"},
                "middle_stripe_color": {
                    "type": "string",
                    "enum": ["red", "green", "blue"],
                },
            },
            "required": ["path", "middle_stripe_color"],
            "additionalProperties": False,
        },
    },
}


def _probes_text_chat_output(manager: PoolManager, pair: tuple[str, str]) -> bool:
    """Return whether a pool candidate is worth a chat-shaped probe.

    Slug-based screening first, then the catalog row's advertised output
    modalities: TTS/transcription/image-only endpoints cannot satisfy a
    chat contract and probing them only records misleading failures.
    Models absent from the catalog keep the slug-based verdict.
    """
    provider, model = pair
    if not is_general_chat_model(provider, model):
        return False
    entries_for = getattr(manager.catalog_registry, "entries_for", None)
    if not callable(entries_for):
        return True
    try:
        entries = entries_for(provider) or []
    except Exception:
        return True
    for entry in entries:
        if entry.model == model:
            advertised = advertised_output_modalities(entry)
            return advertised is None or not (advertised - {"text"})
    return True


def _catalog_registry(
    config: dict[str, Any],
    *,
    http_client: aiohttp.ClientSession | None = None,
    credential_rotators: dict[str, Any] | None = None,
) -> CatalogRegistry:
    """Build and authenticate catalogs for every configured provider."""
    registry = CatalogRegistry.default(config.get("providers"))
    keys = config.get("provider_api_keys", {})
    if not isinstance(keys, dict):
        keys = {}
    for provider, client in registry._clients.items():
        client.set_api_key(keys.get(provider))

    # Codex and Copilot model catalogs use short-lived OAuth credentials. The
    # gateway process wires full rotators; the standalone qualification job
    # only needs a read-only token source for catalog enumeration. Refresh is
    # disabled: refreshing here would consume the shared single-use refresh
    # token and the rotated result could not be persisted (no auth_file, no
    # DB callback), permanently killing the credential for the gateway.
    #
    # In-process maintenance passes the gateway's LIVE rotators instead: those
    # refresh and persist via the DB CAS path, so catalog enumeration uses
    # the same tokens (and refresh semantics) as request routing. Building a
    # second read-only rotator in-process would enumerate with stale env
    # credentials and fail the provider catalog with HTTP 401 on every cycle.
    live = credential_rotators or {}
    credential_pools = config.get("credential_pools", {})
    if isinstance(credential_pools, dict):
        from tusker_gateway.passthrough import CodexTokenRotator

        for provider in (
            "openai-codex",
            "github-copilot",
            "github-copilot-enterprise",
        ):
            client = registry.get_client(provider)
            if client is None or keys.get(provider):
                continue
            existing = live.get(provider)
            if existing is not None and callable(getattr(existing, "get_token", None)):
                client.set_token_source(existing.get_token)
                continue
            credentials = credential_pools.get(provider)
            if not isinstance(credentials, list) or not credentials:
                continue
            rotator = CodexTokenRotator(
                credentials,
                http_client=http_client,
                provider=provider,
                refresh_enabled=False,
            )
            client.set_token_source(rotator.get_token)
    return registry


# Inline SSE error frames the chat stream writes onto an already-started HTTP
# 200 response, and the probe-only ``x_tusker_stream_error`` marker on a
# synthesized error chunk: a disabled or blacklisted route, an open circuit,
# a pre-dispatch gateway failure, a mid-stream provider failure, an approval
# stop, an empty stream, or a stream rejected by tool-call validation. None of
# these describe the model's tool-calling behavior, so a probe that sees one
# and captures no tool call must record transient availability, not a permanent
# capability failure that would exclude the model from the tool pool
# indefinitely.
_TRANSIENT_STREAM_ERROR_CODES = {
    "circuit_open": "circuit_open",
    "provider_route_disabled": "route_disabled",
    "provider_error": "provider_error",
    "upstream_error": "upstream_error",
    "service_unavailable": "service_unavailable",
    "rate_limit_error": "rate_limited",
    "rate_limit_exceeded": "rate_limited",
    "state_store_unavailable": "state_store_unavailable",
    "guardrail_blocked": "guardrail_blocked",
    "budget_exceeded": "budget_exceeded",
    "model_blacklisted": "route_blacklisted",
    "provider_empty_stream": "provider_empty_stream",
    "stream_validation_error": "stream_validation_error",
    "approval_required": "approval_required",
}


def _inline_error_code(event: dict[str, Any]) -> str | None:
    """Return the gateway error code carried by an inline SSE error frame.

    The chat stream wraps ``openai_error`` as ``{"error": {"error": {...}}}``;
    the single-nested ``{"error": {...}}`` shape is accepted too so a future
    change to the frame builder cannot silently re-introduce the mislabel.
    """
    outer = event.get("error")
    if not isinstance(outer, dict):
        return None
    inner = outer.get("error")
    candidate = inner if isinstance(inner, dict) else outer
    code = candidate.get("code")
    if isinstance(code, str) and code:
        return code
    return None


def _stream_error_result(
    *,
    provider: str,
    model: str,
    codes: list[str],
    latency_ms: float,
) -> dict[str, Any]:
    """Build a transient-availability record for an inline stream error."""
    code = codes[-1] if codes else ""
    return {
        "provider": provider,
        "model": model,
        "level": ToolCapabilityLevel.UNAVAILABLE,
        "status": "unavailable",
        "http_status": 200,
        "tool_call_count": 0,
        "structured_stream": False,
        "arguments_valid": False,
        "arguments_match": False,
        "finish_reason": None,
        "unexpected_text": False,
        "latency_ms": round(latency_ms, 1),
        "failure_class": _TRANSIENT_STREAM_ERROR_CODES.get(code, "stream_error"),
    }


def _parse_sse_line(
    line: str,
    calls: dict[int, dict[str, str]],
    text_parts: list[str],
    errors: list[str] | None = None,
) -> str | None:
    """Consume one SSE data line and return its terminal finish reason.

    When ``errors`` is supplied, the code from an inline gateway error frame is
    appended to it; such a frame carries no completion data, so parsing stops
    there.
    """
    if not line.startswith("data:"):
        return None
    data = line[5:].lstrip()
    if not data or data == "[DONE]":
        return None
    try:
        event = json.loads(data)
    except json.JSONDecodeError:
        return None
    if not isinstance(event, dict):
        return None

    if errors is not None:
        marker = event.get("x_tusker_stream_error")
        if isinstance(marker, str) and marker:
            errors.append(marker)
            return None
        code = _inline_error_code(event)
        if code is not None:
            errors.append(code)
            return None

    finish_reason: str | None = None
    for choice in event.get("choices") or []:
        if not isinstance(choice, dict):
            continue
        delta = choice.get("delta")
        if not isinstance(delta, dict):
            delta = {}
        content = delta.get("content")
        if isinstance(content, str):
            text_parts.append(content)
        tool_calls = delta.get("tool_calls")
        if isinstance(tool_calls, list):
            for item in tool_calls:
                if not isinstance(item, dict):
                    continue
                try:
                    index = int(item.get("index", 0))
                except (TypeError, ValueError):
                    index = 0
                call = calls.setdefault(index, {"name": "", "arguments": ""})
                function = item.get("function")
                if not isinstance(function, dict):
                    continue
                name = function.get("name")
                arguments = function.get("arguments")
                if isinstance(name, str):
                    call["name"] = name
                if isinstance(arguments, str):
                    call["arguments"] += arguments
        reason = choice.get("finish_reason")
        if reason is not None:
            finish_reason = str(reason)
    return finish_reason


def _classify_http_failure(
    status: int,
    body: str,
    headers: Any | None = None,
) -> tuple[ToolCapabilityLevel, str, str]:
    """Classify transport failures without retaining the upstream body."""
    lowered = body.lower()
    if status == 402 or any(
        marker in lowered
        for marker in ("payment required", "payment_required", "billing")
    ):
        return ToolCapabilityLevel.UNAVAILABLE, "unavailable", "quota"
    if status == 400 and any(
        marker in lowered for marker in ("tool", "function calling", "unsupported parameter")
    ):
        return ToolCapabilityLevel.UNSUPPORTED, "unsupported", "tool_request_rejected"
    if status in {401, 403} or any(
        marker in lowered for marker in ("unauthorized", "forbidden", "invalid api key")
    ):
        return ToolCapabilityLevel.AUTH_FAILED, "auth_failed", "auth"
    provider_failure = ""
    if headers is not None:
        try:
            provider_failure = str(
                headers.get("X-Tusker-Provider-Failure", "")
            ).strip().lower()
        except AttributeError:
            provider_failure = ""
    if provider_failure == "provider_quota" or _is_account_quota_exhausted(lowered):
        return ToolCapabilityLevel.UNAVAILABLE, "unavailable", "provider_quota"
    if provider_failure == "provider_auth":
        # The gateway preserves an upstream 401/403 through this
        # machine-readable header even when it sanitizes the status code.
        return ToolCapabilityLevel.AUTH_FAILED, "auth_failed", "auth"
    if status == 429 or any(
        marker in lowered for marker in ("rate limit", "rate-limited", "quota", "temporarily")
    ):
        return ToolCapabilityLevel.UNAVAILABLE, "unavailable", "rate_limited"
    if status >= 500:
        return ToolCapabilityLevel.UNAVAILABLE, "unavailable", "upstream_error"
    return ToolCapabilityLevel.UNAVAILABLE, "unavailable", "gateway_error"


def _result_from_stream(
    *,
    provider: str,
    model: str,
    status_code: int,
    latency_ms: float,
    calls: dict[int, dict[str, str]],
    text_parts: list[str],
    finish_reason: str | None,
    expected_arguments: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Convert a parsed response into a safe DB/report record."""
    call_count = len(calls)
    arguments_valid = False
    arguments_match = False
    function_name: str | None = None
    if call_count == 1:
        call = next(iter(calls.values()))
        function_name = call.get("name") or None
        try:
            arguments = json.loads(call.get("arguments", ""))
        except (TypeError, json.JSONDecodeError):
            arguments = None
        arguments_valid = isinstance(arguments, dict)
        expected = expected_arguments or {"path": PROBE_PATH}
        arguments_match = (
            function_name == PROBE_TOOL_NAME
            and arguments == expected
        )

    structured = call_count > 0
    # The structural half of the contract: exactly one call to the probe
    # tool, machine-parseable arguments, and a tool_calls terminal. This is
    # what "strict" means; the image-derived argument is a separate check.
    contract_shape_ok = (
        status_code == 200
        and call_count == 1
        and function_name == PROBE_TOOL_NAME
        and arguments_valid
        and finish_reason == "tool_calls"
    )
    has_prose = bool("".join(text_parts).strip())
    valid_tool_contract = contract_shape_ok and arguments_match
    strict = valid_tool_contract and not has_prose
    image_derived = bool(
        expected_arguments and "middle_stripe_color" in expected_arguments
    )
    if strict:
        level = ToolCapabilityLevel.STRICT_STRUCTURED_STREAM
        status = "passed"
        failure_class = None
    elif valid_tool_contract:
        # Text alongside a structured tool call is valid OpenAI chat output.
        # Keep the distinction from the strict no-prose result for diagnostics
        # without excluding the model from normal tool-bearing routing.
        level = ToolCapabilityLevel.STRUCTURED_STREAM
        status = "passed"
        failure_class = "unexpected_text"
    elif contract_shape_ok and image_derived and not arguments_match:
        # The model honoured the tool contract but reported a different
        # colour than the fixture shows. That is a wrong or invented
        # observation, not a malformed contract; naming it
        # ``non_strict_tool_contract`` misdescribed the evidence and made a
        # blind guess indistinguishable from two tool calls or a bad name.
        level = ToolCapabilityLevel.STRUCTURED_STREAM
        status = "failed"
        failure_class = "image_evidence_mismatch"
    elif structured:
        level = ToolCapabilityLevel.STRUCTURED_STREAM
        status = "failed"
        failure_class = "non_strict_tool_contract"
    else:
        level = ToolCapabilityLevel.UNSUPPORTED
        status = "failed"
        failure_class = "no_tool_call"

    return {
        "provider": provider,
        "model": model,
        "level": level,
        "status": status,
        "http_status": status_code,
        "tool_call_count": call_count,
        "structured_stream": structured,
        "arguments_valid": arguments_valid,
        "arguments_match": arguments_match,
        "finish_reason": finish_reason,
        "unexpected_text": bool("".join(text_parts).strip()),
        "latency_ms": round(latency_ms, 1),
        "failure_class": failure_class,
    }
def _classify_composite_http_failure(
    status: int,
    body: str,
    headers: Any | None = None,
) -> tuple[str, str]:
    """Classify image-plus-tool transport failures for generic evidence."""
    lowered = body.lower()
    if status == 400 and any(
        marker in lowered
        for marker in ("image", "vision", "modality", "content type", "tool", "function calling")
    ):
        return "unsupported", "composite_request_rejected"
    level, result_status, failure_class = _classify_http_failure(status, body, headers)
    if level == ToolCapabilityLevel.AUTH_FAILED:
        return "auth_failed", failure_class
    return result_status, failure_class


async def probe_image_tool_model(
    session: aiohttp.ClientSession,
    *,
    base_url: str,
    api_key: str,
    provider: str,
    model: str,
    timeout_secs: float = 45.0,
) -> dict[str, Any]:
    """Probe a model with an image-derived required tool call."""
    # Keep the decodable PNG and image message shape in the modality probe.
    # The tool argument must contain the color of the middle stripe. This
    # prevents a text-only model from passing merely because tool_choice forces
    # it to emit a syntactically valid call.
    from tusker_gateway.modality_qualification import _messages_for_modality

    payload = {
        "model": f"{provider}/{model}",
        "messages": [
            {
                "role": "system",
                "content": (
                    "Call tusker_capability_probe exactly once with path "
                    f"{PROBE_PATH} and middle_stripe_color set to the color "
                    "you observe in the middle stripe of the image. "
                    "Do not emit prose or call any other function."
                ),
            },
            {"role": "user", "content": _messages_for_modality("image")[0]["content"]},
        ],
        "tools": [IMAGE_PROBE_TOOL],
        "tool_choice": "required",
        "stream": True,
        "temperature": 0,
        "max_tokens": _composite_probe_max_tokens(),
    }
    result: dict[str, Any] = {
        "provider": provider,
        "model": model,
        "capability": COMPOSITE_CAPABILITY,
        "source": "composite_probe",
        "status": "unavailable",
        "http_status": None,
        "latency_ms": None,
        "failure_class": None,
    }
    started = time.monotonic()
    calls: dict[int, dict[str, str]] = {}
    text_parts: list[str] = []
    finish_reason: str | None = None
    stream_errors: list[str] = []
    url = f"{base_url.rstrip('/')}/v1/chat/completions"
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "Accept": "text/event-stream",
        "X-Tusker-Cache": "bypass",
        "X-Tusker-Tool-Qualification": COMPOSITE_CAPABILITY_PROBE_VERSION,
    }
    try:
        timeout = aiohttp.ClientTimeout(total=None, sock_read=timeout_secs)
        async with session.post(url, json=payload, headers=headers, timeout=timeout) as response:
            result["http_status"] = response.status
            if response.status != 200:
                body = (await response.read())[:4096].decode("utf-8", "replace")
                result["status"], result["failure_class"] = _classify_composite_http_failure(
                    response.status, body, response.headers
                )
                return _finish_composite_result(result, started)
            async for raw_line in response.content:
                reason = _parse_sse_line(
                    raw_line.decode("utf-8", "replace").strip(),
                    calls,
                    text_parts,
                    stream_errors,
                )
                if reason is not None:
                    finish_reason = reason
    except asyncio.TimeoutError:
        result["failure_class"] = "timeout"
        return _finish_composite_result(result, started)
    except (aiohttp.ClientError, OSError) as exc:
        result["failure_class"] = type(exc).__name__
        return _finish_composite_result(result, started)

    if not calls and stream_errors:
        result["status"] = "unavailable"
        result["failure_class"] = _stream_error_result(
            provider=provider,
            model=model,
            codes=stream_errors,
            latency_ms=(time.monotonic() - started) * 1000,
        )["failure_class"]
        return _finish_composite_result(result, started)
    parsed = _result_from_stream(
        provider=provider,
        model=model,
        status_code=200,
        latency_ms=(time.monotonic() - started) * 1000,
        calls=calls,
        text_parts=text_parts,
        finish_reason=finish_reason,
        expected_arguments={
            "path": PROBE_PATH,
            "middle_stripe_color": IMAGE_PROBE_COLOR,
        },
    )
    result.update(
        status="passed" if parsed["status"] == "passed" else "unsupported",
        failure_class=parsed.get("failure_class"),
    )
    return _finish_composite_result(result, started)


def _finish_composite_result(result: dict[str, Any], started: float) -> dict[str, Any]:
    result["latency_ms"] = round((time.monotonic() - started) * 1000, 1)
    return result



async def probe_model(
    session: aiohttp.ClientSession,
    *,
    base_url: str,
    api_key: str,
    provider: str,
    model: str,
) -> dict[str, Any]:
    """Send one streaming required-tool probe to a concrete model route."""
    payload = {
        "model": f"{provider}/{model}",
        "messages": [
            {
                "role": "system",
                "content": "You are being tested for strict tool-call compliance. Do not emit prose.",
            },
            {
                "role": "user",
                "content": (
                    f"Call {PROBE_TOOL_NAME} exactly once with path {PROBE_PATH}."
                ),
            },
        ],
        "tools": [PROBE_TOOL],
        "tool_choice": "required",
        "stream": True,
        "temperature": 0,
        "max_tokens": _behavioral_probe_max_tokens(),
    }
    # APIM's gpt-6-luna only accepts function tools when reasoning_effort is
    # none. Send a non-none value so the gateway's compatibility adapter is
    # exercised by qualification just as it is by normal client requests.
    if provider.lower() == "apim" and model.lower() == "gpt-6-luna":
        payload["reasoning_effort"] = "high"
    started = time.monotonic()
    calls: dict[int, dict[str, str]] = {}
    text_parts: list[str] = []
    finish_reason: str | None = None
    stream_errors: list[str] = []
    url = f"{base_url.rstrip('/')}/v1/chat/completions"
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "Accept": "text/event-stream",
        "X-Tusker-Cache": "bypass",
        "X-Tusker-Tool-Qualification": TOOL_CAPABILITY_PROBE_VERSION,
    }
    if provider == "opencode-go":
        headers["X-Opencode-Session"] = f"probe-{uuid.uuid4().hex[:8]}"
    for tool_choice_mode in ("required", "auto"):
        payload["tool_choice"] = tool_choice_mode
        calls = {}
        text_parts = []
        finish_reason = None
        stream_errors = []
        try:
            async with session.post(url, json=payload, headers=headers) as response:
                status_code = response.status
                if status_code != 200:
                    body = (await response.read()).decode("utf-8", "replace")[:4096]
                    # Some providers reject tool_choice=required but support tool
                    # calling with auto; retry once with auto before classifying.
                    if tool_choice_mode == "required" and status_code == 400:
                        logger.debug(
                            "tool probe required rejected for %s/%s; retrying with auto",
                            provider,
                            model,
                        )
                        continue
                    level, status, failure_class = _classify_http_failure(
                        status_code,
                        body,
                        response.headers,
                    )
                    return {
                        "provider": provider,
                        "model": model,
                        "level": level,
                        "status": status,
                        "http_status": status_code,
                        "tool_call_count": 0,
                        "structured_stream": False,
                        "arguments_valid": False,
                        "arguments_match": False,
                        "finish_reason": None,
                        "unexpected_text": False,
                        "latency_ms": round((time.monotonic() - started) * 1000, 1),
                        "failure_class": failure_class,
                    }
                async for raw_line in response.content:
                    reason = _parse_sse_line(
                        raw_line.decode("utf-8", "replace").strip(),
                        calls,
                        text_parts,
                        stream_errors,
                    )
                    if reason is not None:
                        finish_reason = reason
                    # Degeneration guard: some models loop text forever without
                    # emitting a tool call or terminal finish reason.
                    if not calls and len(text_parts) > 8:
                        joined = "".join(text_parts)
                        if len(joined) > 512:
                            tail = joined[-128:]
                            if joined.count(tail) >= 4:
                                stream_errors.append("stream_loop")
                                break
        except asyncio.TimeoutError:
            return {
                "provider": provider,
                "model": model,
                "level": ToolCapabilityLevel.UNAVAILABLE,
                "status": "unavailable",
                "http_status": None,
                "tool_call_count": 0,
                "structured_stream": False,
                "arguments_valid": False,
                "arguments_match": False,
                "finish_reason": None,
                "unexpected_text": False,
                "latency_ms": round((time.monotonic() - started) * 1000, 1),
                "failure_class": "timeout",
            }
        except (aiohttp.ClientError, OSError) as exc:
            logger.debug("qualification transport failure for %s/%s: %s", provider, model, exc)
            return {
                "provider": provider,
                "model": model,
                "level": ToolCapabilityLevel.UNAVAILABLE,
                "status": "unavailable",
                "http_status": None,
                "tool_call_count": 0,
                "structured_stream": False,
                "arguments_valid": False,
                "arguments_match": False,
                "finish_reason": None,
                "unexpected_text": False,
                "latency_ms": round((time.monotonic() - started) * 1000, 1),
                "failure_class": type(exc).__name__,
            }

        # An inline gateway error frame (disabled route, open circuit, mid-stream
        # provider failure) with no tool call is an availability condition, not a
        # capability verdict. Recording it as a permanent ``no_tool_call`` failure
        # would exclude the model from the tool pool even after the route recovers.
        if not calls and stream_errors:
            result = _stream_error_result(
                provider=provider,
                model=model,
                codes=stream_errors,
                latency_ms=(time.monotonic() - started) * 1000,
            )
        else:
            result = _result_from_stream(
                provider=provider,
                model=model,
                status_code=200,
                latency_ms=(time.monotonic() - started) * 1000,
                calls=calls,
                text_parts=text_parts,
                finish_reason=finish_reason,
            )
        # An inline gateway error is an availability result, not evidence that
        # required tool choice was rejected. Do not consume a one-shot mock or
        # issue a second upstream request after the gateway has already given a
        # definitive transient error frame.
        if result["status"] == "passed" or stream_errors or tool_choice_mode == "auto":
            return result
        logger.debug(
            "tool probe required did not pass for %s/%s (%s); retrying with auto",
            provider,
            model,
            result.get("failure_class"),
        )

    return _stream_error_result(
        provider=provider,
        model=model,
        codes=["required_tool_choice_rejected"],
        latency_ms=(time.monotonic() - started) * 1000,
    )


def _needs_probe(
    record: Any,
    *,
    force: bool,
    max_age_secs: float,
) -> bool:
    if force or record is None:
        return True
    if record.probe_version != TOOL_CAPABILITY_PROBE_VERSION:
        return True
    if record.level == ToolCapabilityLevel.UNAVAILABLE:
        try:
            retry_after = max(
                60.0,
                float(os.environ.get(
                    "TUSKER_TOOL_QUALIFICATION_UNAVAILABLE_RETRY_SECS",
                    "900",
                )),
            )
        except (TypeError, ValueError):
            retry_after = 900.0
        return (time.time() - record.checked_at) >= retry_after
    if record.level == ToolCapabilityLevel.AUTH_FAILED:
        try:
            retry_after = max(
                60.0,
                float(os.environ.get(
                    "TUSKER_TOOL_QUALIFICATION_AUTH_RETRY_SECS",
                    "604800",
                )),
            )
        except (TypeError, ValueError):
            retry_after = 604_800.0
        return (time.time() - record.checked_at) >= retry_after
    return (time.time() - record.checked_at) >= max_age_secs


def _route_is_quarantined(
    provider: str,
    model: str,
    cooldown_store: Any | None,
) -> bool:
    """Avoid sending maintenance probes into an active provider quarantine."""
    try:
        from tusker_gateway.cooldown import global_tracker

        if global_tracker().is_cooldown(provider, model):
            return True
    except Exception:
        logger.debug("in-memory cooldown check failed", exc_info=True)
    if cooldown_store is None:
        return False
    try:
        return bool(
            cooldown_store.is_active(provider, model)
            or cooldown_store.is_provider_active(provider)
        )
    except Exception:
        logger.debug("persistent cooldown check failed", exc_info=True)
        return False


def _record_durable_auth_failure(
    provider: str,
    model: str,
    cooldown_store: Any | None,
) -> None:
    """Mark a 401/403 route as durably failed after a qualification probe.

    Auth failures repeat identically on every retry: the credential either
    has access to the model or it does not. Recording the permanent-failure
    marker keeps future maintenance cycles from re-probing the route and
    keeps pool selection from routing real traffic into the same 403.
    """
    try:
        from tusker_gateway.cooldown import mark_permanently_failed

        mark_permanently_failed(provider, model)
    except Exception:
        logger.debug("in-memory permanent failure marker failed", exc_info=True)
    if cooldown_store is None:
        return
    try:
        cooldown_store.record_permanent_failure(provider, model)
    except Exception:
        logger.debug("persistent permanent failure marker failed", exc_info=True)


def _interleave_probe_candidates(
    pairs: list[tuple[str, str]],
    capability_db: ModelCapabilityDB,
    capability: str = COMPOSITE_CAPABILITY,
) -> list[tuple[str, str]]:
    """Order due routes so one provider cannot consume the whole bounded batch.

    The probe batch is bounded (``TUSKER_COMPOSITE_QUALIFICATION_LIMIT``), so
    ordering decides which routes are ever examined. A provider whose routes
    are all quota-blocked must not consume every slot: on 2026-11-01 the eight
    ``github-copilot-enterprise`` privacy routes all carried ``unavailable``
    evidence (a 3600s account quota cooldown), so each cycle re-probed those
    same eight and the twelve ``ollama-cloud`` routes - which had no composite
    evidence at all - were never reached.

    Routes with no record come first: they are the ones a missing record
    actually blocks. Every other due route follows, oldest evidence first
    within its provider. Both tiers are interleaved provider by provider, so
    a bounded batch still spans every provider instead of spending itself on
    the provider with the most stale records.

    ``capability`` selects which evidence column is consulted, so the same
    starvation guard applies to privacy-policy probes as to composite ones.
    """
    unprobed: dict[str, list[tuple[str, str]]] = {}
    stale: dict[str, list[tuple[float, tuple[str, str]]]] = {}
    for pair in pairs:
        record = capability_db.get(*pair, capability)
        if record is None:
            unprobed.setdefault(pair[0], []).append(pair)
        else:
            stale.setdefault(pair[0], []).append((float(record.checked_at), pair))

    def interleave(groups: dict[str, list[tuple[str, str]]]) -> list[tuple[str, str]]:
        ordered: list[tuple[str, str]] = []
        index = 0
        while True:
            added = False
            for provider in sorted(groups):
                bucket = groups[provider]
                if index < len(bucket):
                    ordered.append(bucket[index])
                    added = True
            if not added:
                break
            index += 1
        return ordered

    ordered_stale = {
        provider: [pair for _, pair in sorted(entries, key=lambda item: item[0])]
        for provider, entries in stale.items()
    }
    return interleave(unprobed) + interleave(ordered_stale)


async def run_image_tool_qualification(
    *,
    base_url: str = "http://127.0.0.1:8642",
    max_concurrency: int = 1,
    timeout_secs: float = 45.0,
    limit: int | None = None,
    model_pairs: set[tuple[str, str]] | None = None,
    pool_names: tuple[str, ...] | None = None,
    credential_rotators: dict[str, Any] | None = None,
    max_age_secs: float | None = None,
) -> list[dict[str, Any]]:
    """Run explicit or catalog-selected composite probes and persist evidence."""
    config = load_config()
    api_key = os.environ.get("API_KEYS", "").split(",", 1)[0].strip()
    if not api_key:
        raise RuntimeError("API_KEYS must contain the gateway caller key")
    quality_path = config.get("quality_db_path", "data/quality.db")
    cooldown_store = None
    if quality_path != ":memory:":
        from tusker_gateway.persistent_cooldown import PersistentCooldownStore

        cooldown_store = PersistentCooldownStore(Path(quality_path).parent / "cooldowns.db")
    capability_db = ModelCapabilityDB(
        config.get("model_capability_db_path") or default_model_capability_db_path(quality_path)
    )
    semaphore = asyncio.Semaphore(max(1, max_concurrency))
    timeout = aiohttp.ClientTimeout(total=None, sock_read=timeout_secs)
    async with aiohttp.ClientSession(timeout=timeout) as session:
        if model_pairs is None:
            manager = PoolManager(config)
            registry = _catalog_registry(
                config, http_client=session, credential_rotators=credential_rotators
            )
            await registry.refresh_all(session)
            manager.catalog_registry = registry
            manager.extend_pools_with_auto_catalog()
            selected_pools = pool_names or tuple(manager.models)
            model_pairs = {
                (spec.provider, spec.model)
                for pool_name in selected_pools
                for spec in manager.models.get(pool_name, ())
                if is_general_chat_model(spec.provider, spec.model) and not spec.heavyweight
            }
        pairs = sorted(
            {
                (str(provider).strip(), str(model).strip())
                for provider, model in model_pairs
                if str(provider).strip() and str(model).strip()
            }
        )
        # Never probe a route the gateway already quarantined: the probe
        # reaches the gateway through its public boundary, so an unknown
        # route would otherwise be re-tested against a dead upstream and
        # counted as another provider failure.
        skipped_permanent = 0
        unquarantined = []
        for pair in pairs:
            if is_permanently_failed(pair[0], pair[1]):
                skipped_permanent += 1
                continue
            if _route_is_quarantined(pair[0], pair[1], cooldown_store):
                continue
            unquarantined.append(pair)
        skipped_quarantine = len(pairs) - len(unquarantined) - skipped_permanent
        if skipped_quarantine:
            logger.info(
                "composite qualification skipped_quarantined=%d",
                skipped_quarantine,
            )
        if skipped_permanent:
            logger.info(
                "composite qualification skipped_permanent_failures=%d",
                skipped_permanent,
            )
        pairs = unquarantined
        if max_age_secs is not None:
            now = time.time()
            due = [
                pair
                for pair in pairs
                if (
                    (record := capability_db.get(*pair, COMPOSITE_CAPABILITY)) is None
                    or record.probe_version != COMPOSITE_CAPABILITY_PROBE_VERSION
                    or now - record.checked_at >= max_age_secs
                    or record.status == "unavailable"
                )
            ]
            pairs = _interleave_probe_candidates(due, capability_db)
        if limit is not None:
            pairs = pairs[: max(0, limit)]
        async def one(pair: tuple[str, str]) -> dict[str, Any] | None:
            async with semaphore:
                if _route_is_quarantined(pair[0], pair[1], cooldown_store):
                    return None
                result = await probe_image_tool_model(
                    session, base_url=base_url, api_key=api_key,
                    provider=pair[0], model=pair[1], timeout_secs=timeout_secs,
                )
                if _composite_probe_was_rate_limited(result):
                    # The probe reaches the gateway through its public
                    # boundary, so a burst can be answered by the gateway's
                    # own limiter. One paced retry turns that self-inflicted
                    # 429 into a real verdict instead of a false denial.
                    await asyncio.sleep(_COMPOSITE_PROBE_RETRY_DELAY_SECS)
                    result = await probe_image_tool_model(
                        session, base_url=base_url, api_key=api_key,
                        provider=pair[0], model=pair[1],
                        timeout_secs=timeout_secs,
                    )
                existing = capability_db.get(*pair, COMPOSITE_CAPABILITY)
                if _composite_probe_keeps_passing_evidence(existing, result):
                    # A transient failure (429/5xx/timeout) is not evidence
                    # about the image-plus-tool contract. Never let a probe
                    # cycle overwrite passing evidence with ``unavailable``:
                    # the pool filter would then exclude a route that was
                    # already proved to work.
                    logger.info(
                        "composite probe transient failure kept passing evidence "
                        "provider=%s model=%s failure_class=%s",
                        pair[0],
                        pair[1],
                        result.get("failure_class"),
                    )
                    return result
                capability_db.record(
                    provider=pair[0], model=pair[1], capability=COMPOSITE_CAPABILITY,
                    status=result["status"], source="composite_probe",
                    probe_version=COMPOSITE_CAPABILITY_PROBE_VERSION,
                    http_status=result.get("http_status"), latency_ms=result.get("latency_ms"),
                    failure_class=result.get("failure_class"),
                )
                if result.get("failure_class") == "auth":
                    _record_durable_auth_failure(pair[0], pair[1], cooldown_store)
                return result
        # Single-flight: overlapping cycles used to multiply one bounded
        # batch into a burst (43 probes in one second on 2026-10-27) that the
        # gateway's own rate limiter answered with 429 for every route.
        async with _composite_probe_lock():
            gathered = await asyncio.gather(*(one(pair) for pair in pairs))
            return [result for result in gathered if result is not None]


def composite_main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for explicit image-plus-tool qualification."""
    parser = argparse.ArgumentParser(description=probe_image_tool_model.__doc__)
    parser.add_argument("--model", action="append", required=True, metavar="PROVIDER/MODEL")
    parser.add_argument("--base-url", default="http://127.0.0.1:8642")
    parser.add_argument("--max-concurrency", type=int, default=1)
    parser.add_argument("--timeout-secs", type=float, default=45.0)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    pairs: set[tuple[str, str]] = set()
    for value in args.model:
        provider, separator, model = value.partition("/")
        if not separator or not provider.strip() or not model.strip():
            parser.error("--model must use PROVIDER/MODEL syntax")
        pairs.add((provider.strip(), model.strip()))
    results = asyncio.run(run_image_tool_qualification(
        base_url=args.base_url, max_concurrency=args.max_concurrency,
        timeout_secs=args.timeout_secs, limit=args.limit, model_pairs=pairs,
    ))
    if args.json:
        print(json.dumps(results, sort_keys=True))
    else:
        for result in results:
            print(f"{result['provider']}/{result['model']} status={result['status']} failure={result.get('failure_class') or '-'}")
    return 0


async def run_qualification(
    *,
    pool_name: str = "code",
    base_url: str = "http://127.0.0.1:8642",
    max_concurrency: int = 1,
    timeout_secs: float = 45.0,
    max_age_secs: float = 86_400.0,
    force: bool = False,
    limit: int | None = None,
    providers: set[str] | None = None,
    model_pairs: set[tuple[str, str]] | None = None,
    ignore_cooldowns: bool = False,
    credential_rotators: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Qualify selected static and auto-discovered chat models for one pool."""
    config = load_config()
    api_key = os.environ.get("API_KEYS", "").split(",", 1)[0].strip()
    if not api_key:
        raise RuntimeError("API_KEYS must contain the gateway caller key")
    quality_path = config.get("quality_db_path", "data/quality.db")
    capability_db = ToolCapabilityDB(
        config.get("tool_capability_db_path")
        or default_tool_capability_db_path(quality_path)
    )
    cooldown_store = None
    if not ignore_cooldowns and quality_path != ":memory:":
        from tusker_gateway.persistent_cooldown import PersistentCooldownStore

        cooldown_store = PersistentCooldownStore(
            Path(quality_path).parent / "cooldowns.db"
        )
    timeout = aiohttp.ClientTimeout(total=None, sock_read=timeout_secs)
    async with aiohttp.ClientSession(timeout=timeout) as session:
        registry = _catalog_registry(
            config, http_client=session, credential_rotators=credential_rotators
        )
        await registry.refresh_all(session)
        manager = PoolManager(config)
        manager.catalog_registry = registry
        manager.extend_pools_with_auto_catalog()
        pairs = sorted(
            pair
            for pair in (
                (spec.provider, spec.model)
                for spec in manager.models.get(pool_name, [])
            )
            if _probes_text_chat_output(manager, pair)
        )
        provider_filter = {
            str(provider).strip().lower().replace("_", "-")
            for provider in (providers or set())
            if str(provider).strip()
        }
        model_filter = {
            (
                str(provider).strip().lower().replace("_", "-"),
                str(model),
            )
            for provider, model in (model_pairs or set())
            if str(provider).strip() and str(model).strip()
        }
        if provider_filter:
            pairs = [pair for pair in pairs if pair[0] in provider_filter]
        if model_filter:
            pairs = [pair for pair in pairs if pair in model_filter]
        pairs = [
            pair for pair in pairs
            if _needs_probe(
                capability_db.get(*pair),
                force=force,
                max_age_secs=max_age_secs,
            )
        ]
        skipped_quarantine = 0
        skipped_permanent = 0
        if not ignore_cooldowns:
            from tusker_gateway.cooldown import is_permanently_failed

            unquarantined = []
            for pair in pairs:
                if is_permanently_failed(pair[0], pair[1]):
                    # Durable 401/403 exclusion: probing again sends the
                    # same credential to the same failing route.
                    skipped_permanent += 1
                    continue
                if _route_is_quarantined(pair[0], pair[1], cooldown_store):
                    skipped_quarantine += 1
                    continue
                unquarantined.append(pair)
            pairs = unquarantined
        if limit is not None:
            pairs = pairs[:limit]
        logger.info(
            "tool qualification pool=%s candidates=%d concurrency=%d providers=%s models=%s",
            pool_name,
            len(pairs),
            max_concurrency,
            ",".join(sorted(provider_filter)) or "all",
            len(model_filter) or "all",
        )
        if skipped_quarantine:
            logger.info(
                "tool qualification pool=%s skipped_quarantined=%d",
                pool_name,
                skipped_quarantine,
            )
        if skipped_permanent:
            logger.info(
                "tool qualification pool=%s skipped_permanent_failures=%d",
                pool_name,
                skipped_permanent,
            )

        semaphore = asyncio.Semaphore(max(1, max_concurrency))
        provider_quota_exhausted: set[str] = set()

        async def one(pair: tuple[str, str]) -> dict[str, Any] | None:
            async with semaphore:
                if pair[0] in provider_quota_exhausted:
                    return None
                # Re-check quarantine per probe (see structured runner):
                # the provider_quota guard only fires for that exact
                # failure class, while a plain 429 rate-limit verdict
                # still cools the provider via the tracker mirror.
                if not ignore_cooldowns and _route_is_quarantined(
                    pair[0], pair[1], cooldown_store
                ):
                    return None
                result = await probe_model(
                    session,
                    base_url=base_url,
                    api_key=api_key,
                    provider=pair[0],
                    model=pair[1],
                )
                capability_db.record(**result)
                if result.get("failure_class") == "auth":
                    _record_durable_auth_failure(pair[0], pair[1], cooldown_store)
                if result.get("failure_class") == "provider_quota":
                    provider_quota_exhausted.add(pair[0])
                return result

        gathered = await asyncio.gather(*(one(pair) for pair in pairs))
        skipped_provider_quota = len(gathered) - sum(
            result is not None for result in gathered
        )
        if skipped_provider_quota:
            logger.info(
                "tool qualification pool=%s skipped_provider_quota=%d",
                pool_name,
                skipped_provider_quota,
            )
        return [result for result in gathered if result is not None]


def _print_results(results: list[dict[str, Any]], *, pool_name: str) -> None:
    counts: dict[str, int] = {}
    for result in results:
        level = ToolCapabilityLevel(result["level"]).name.lower()
        counts[level] = counts.get(level, 0) + 1
        latency = result.get("latency_ms")
        latency_text = f"{latency:.0f}ms" if isinstance(latency, (int, float)) else "-"
        failure = result.get("failure_class") or "-"
        print(
            f"{result['provider']}/{result['model']}"
            f" status={result['status']} level={level}"
            f" http={result.get('http_status') or '-'} latency={latency_text}"
            f" failure={failure}"
        )
    print(f"pool={pool_name} tested={len(results)} levels={json.dumps(counts, sort_keys=True)}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--pool",
        default="code",
        help="pool whose static and auto-discovered chat models should be tested",
    )
    parser.add_argument(
        "--provider",
        dest="providers",
        action="append",
        help="limit probes to this provider; repeat for multiple providers",
    )
    parser.add_argument(
        "--model",
        dest="models",
        action="append",
        metavar="PROVIDER/MODEL",
        help="limit probes to an exact provider/model pair; repeat as needed",
    )
    parser.add_argument(
        "--base-url",
        default=os.environ.get("TUSKER_TOOL_QUALIFICATION_BASE_URL", "http://127.0.0.1:8642"),
    )
    parser.add_argument("--max-concurrency", type=int, default=1)
    parser.add_argument("--timeout-secs", type=float, default=45.0)
    parser.add_argument("--max-age-secs", type=float, default=86_400.0)
    parser.add_argument("--force", action="store_true", help="retest even a fresh record")
    parser.add_argument(
        "--ignore-cooldowns",
        action="store_true",
        help="probe quarantined routes explicitly (operator recovery test)",
    )
    parser.add_argument("--limit", type=int)
    parser.add_argument("--json", action="store_true", help="emit result records as JSON")
    args = parser.parse_args(argv)
    model_pairs: set[tuple[str, str]] = set()
    for value in args.models or []:
        provider, separator, model = value.partition("/")
        if not separator or not provider.strip() or not model.strip():
            parser.error(f"--model must use PROVIDER/MODEL syntax: {value!r}")
        model_pairs.add((provider.strip(), model.strip()))
    logging.basicConfig(
        level=os.environ.get("TUSKER_LOG_LEVEL", "INFO").upper(),
        format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
    )
    results = asyncio.run(
        run_qualification(
            pool_name=args.pool,
            base_url=args.base_url,
            max_concurrency=args.max_concurrency,
            timeout_secs=args.timeout_secs,
            max_age_secs=args.max_age_secs,
            force=args.force,
            limit=args.limit,
            providers=set(args.providers or []),
            model_pairs=model_pairs,
            ignore_cooldowns=args.ignore_cooldowns,
        )
    )
    if args.json:
        print(json.dumps(results, default=lambda value: value.name.lower() if isinstance(value, ToolCapabilityLevel) else str(value), sort_keys=True))
    else:
        _print_results(results, pool_name=args.pool)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
