"""Provider client and passthrough dispatch.

Handles the actual HTTP call to upstream providers, with token rotation
for Codex OAuth and cooldown tracking on failures.
"""

from __future__ import annotations

import asyncio
import contextvars
import hashlib
import inspect
import json
import logging
import os
import re
import time
import weakref
from pathlib import Path
from typing import Any, AsyncIterator, Callable

import aiohttp

from tusker_gateway.cooldown import (
    MODEL_SCOPED_COOLDOWN_PROVIDERS,
    _QUOTA_HINTS,
    global_tracker,
    is_model_unavailable_error,
)
from tusker_gateway.errors import (
    GatewayError,
    ProviderCapacityError,
    ProviderError,
    ProviderRequestError,
    RateLimitError,
)
from tusker_gateway.provider_usage import (
    CapacityLease,
    capacity_busy_cooldown_seconds,
    capacity_controller,
    capacity_cooldown_seconds,
    capacity_group_for_route,
    default_provider_usage_db_path,
    is_capacity_error,
    ProviderUsageDB,
)
from tusker_gateway.quality import QualityDB
from tusker_gateway.sse import split_sse_frame, sse_data_payload
from tusker_gateway.gemini_thought import default_cache as _gemini_cache
from tusker_gateway.tool_formats import tool_names

logger = logging.getLogger(__name__)

# Upstream statuses that describe a bad *request* rather than an unhealthy
# provider, for the chat path. 404 is deliberately absent: a 404 from a model
# endpoint means the model is gone, and the route must still be pruned by
# ``_mark_permanently_failed``. The media handlers use the broader
# ``cooldown.REQUEST_LEVEL_STATUSES``, which does include 404.
_CHAT_REQUEST_LEVEL_STATUSES = frozenset({400, 402, 413, 414, 415, 422})

_SENSITIVE_ERROR_VALUE_RE = re.compile(
    r"(?i)(\b(?:authorization|api[_ -]?key|access[_ -]?token|refresh[_ -]?token|token)\b\s*[:=]\s*)([\"']?)[^\s,\"'}]+",
)
# Cloudflare and similar WAF/CDN error pages don't belong in structured
# error messages; detect HTML-ish bodies or ``error code: 5xx`` markers
# so the safe-body helper can collapse them to a stable phrase.
_CLOUDFLARE_OR_HTML_ERROR_RE = re.compile(
    r"(?i)<!doctype html|<html[ >]|error code\s*:\s*5\d\d|cloudflare",
)


# Buffered upstream paths (Codex SSE is assembled into one dict before the
# caller sees anything) never touch the endpoint's per-chunk activity
# tracker, so the idle-based attempt budget degrades into a wall-clock cap.
# The endpoint binds a progress callback per attempt task; buffered parsers
# report each upstream event through it.
_upstream_progress: contextvars.ContextVar[Callable[[], None] | None] = contextvars.ContextVar(
    "tusker_upstream_progress", default=None
)


def bind_upstream_progress(callback: Callable[[], None] | None) -> None:
    """Bind *callback* as the upstream-progress hook for the current task."""
    _upstream_progress.set(callback)


def _note_upstream_progress() -> None:
    """Report upstream liveness to the attempt watchdog, if one is bound."""
    callback = _upstream_progress.get()
    if callback is not None:
        callback()


_OPENCODE_GO_PROVIDER = "opencode-go"
_OPENCODE_SESSION_PROVIDERS = frozenset({_OPENCODE_GO_PROVIDER})
_OPENCODE_SESSION_HEADER = "x-opencode-session"
_OPENCODE_REASONING_EFFORT_ALIASES = {
    # OpenAI-compatible clients sometimes use `minimal`/`maximal`, while
    # OpenCode Go accepts low/medium/high/xhigh/max/none/adaptive.
    "minimal": "low",
    "maximal": "max",
}

# Providers whose backends accept the `xhigh` reasoning level natively.
_XHIGH_CAPABLE_PROVIDERS = frozenset({"opencode-go", "openai-codex"})


def _normalize_reasoning_effort(value: Any, provider: str | None = None) -> Any:
    """Normalize client aliases accepted by OpenCode/Codex backends.

    ``xhigh`` is OpenAI/Codex-specific; most other upstreams reject it, and a
    live ``gemini-3.5-flash`` probe returned HTTP 400 ``Thinking level XHIGH
    is not supported for this model``. Downgrade those providers to ``high``
    so the request keeps a strong reasoning budget instead of failing.
    """
    if not isinstance(value, str):
        return value
    key = value.strip().lower()
    if key == "xhigh" and (provider or "").strip().lower() not in _XHIGH_CAPABLE_PROVIDERS:
        return "high"
    return _OPENCODE_REASONING_EFFORT_ALIASES.get(key, value)


# Providers whose chat template only accepts the classic roles. Ollama's
# Go templates raise ``System message must be at the beginning of the
# conversation`` (or an outright template exception) for ``developer``,
# so the role is folded into ``system`` before dispatch. Measured
# 2026-11-27: a developer-role turn returned HTTP 500 from mlx-mac while
# the same content as ``system`` returned 200.
_SYSTEM_ONLY_ROLE_PROVIDERS = frozenset(
    {
        "mlx-mac",
        "local-llm",
    }
)


def _fold_developer_role(messages: Any, provider: str | None) -> Any:
    """Rewrite ``developer`` messages to ``system`` for providers that reject it.

    OpenAI introduced ``developer`` as the replacement for ``system``;
    many OpenAI-compatible backends (notably Ollama's Go chat templates)
    still accept only ``system``. Folding keeps the instruction rather
    than dropping it.

    Ollama's Go chat template also requires exactly one ``system`` message
    at position 0: ``[user, developer]`` folds to ``[user, system]`` and
    dies with ``System message must be at the beginning``, and
    ``[system, system, user]`` is rejected too. Fold developer to system,
    merge all system content into a single leading ``system`` message (the
    first system/developer message's extra fields are retained), and keep
    every non-system message in place.
    """
    if (provider or "").strip().lower() not in _SYSTEM_ONLY_ROLE_PROVIDERS:
        return messages
    if not isinstance(messages, list):
        return messages
    system_parts: list[str] = []
    rest: list[Any] = []
    first_system: dict[str, Any] | None = None
    for message in messages:
        if not isinstance(message, dict):
            rest.append(message)
            continue
        role = str(message.get("role", "")).strip().lower()
        if role in {"developer", "system"}:
            system_parts.append(str(message.get("content", "")))
            if first_system is None:
                first_system = message
        else:
            rest.append(message)
    if not system_parts:
        return messages
    merged: dict[str, Any] = {"role": "system", "content": "\n".join(system_parts)}
    if first_system is not None:
        for key, value in first_system.items():
            if key not in {"role", "content"}:
                merged[key] = value
    return [merged] + rest
# Providers whose reasoning-model deployments reject the legacy
# ``max_tokens`` chat-completions parameter and require the modern
# ``max_completion_tokens`` name (Azure APIM / Azure OpenAI gpt-5.x).
_COMPLETION_TOKENS_PROVIDERS = frozenset({"apim"})
_APIM_LUNA_PREFIXES = ("gpt-6-luna", "gpt-5.6-luna")


def _adapt_apim_tool_reasoning(body: dict[str, Any], provider: str) -> None:
    """Apply APIM's gpt-6-luna chat-completions tool constraint.

    APIM serves the whole ``gpt-*-luna`` cheap tier from the gpt-6-luna
    family, and that family rejects function tools unless
    ``reasoning_effort`` is ``none`` — including requests that omit the
    field entirely (upstream 400: "Function tools with reasoning_effort
    are not supported for gpt-6-luna").  Function-tool requests therefore
    always carry ``reasoning_effort: "none"``; keep the client's setting
    for other routes/models and for requests without function tools.
    """
    model = str(body.get("model", "")).lower()
    if provider.lower() != "apim" or not model.startswith(("gpt-6-luna", "gpt-5.6-luna")):
        return
    tools = body.get("tools")
    has_function_tools = isinstance(tools, list) and any(
        isinstance(tool, dict) and tool.get("type") == "function" for tool in tools
    )
    if not has_function_tools:
        return
    effort = body.get("reasoning_effort")
    if effort is None or str(effort).lower() != "none":
        body["reasoning_effort"] = "none"


def _rename_max_tokens_for_provider(body: dict[str, Any], provider: str) -> None:
    """Rename ``max_tokens`` → ``max_completion_tokens`` for providers that
    reject the legacy name. Mutates ``body`` in place.

    The gateway's legacy-provider mapping (``_build_extra_body``) collapses
    ``max_completion_tokens`` → ``max_tokens`` before the request body is
    assembled, so this restores the modern name for providers that need it.
    """
    if provider.lower() in _COMPLETION_TOKENS_PROVIDERS:
        if "max_tokens" in body and "max_completion_tokens" not in body:
            body["max_completion_tokens"] = body.pop("max_tokens")

def _strip_apim_luna_temperature(body: dict[str, Any], provider: str) -> None:
    """Drop unsupported ``temperature`` from APIM Luna requests."""
    model = str(body.get("model", "")).lower()
    if provider.lower() == "apim" and model.startswith(_APIM_LUNA_PREFIXES):
        body.pop("temperature", None)


# Routes whose upstream is Meta's Model API, directly or through a host that
# forwards to it. Meta accepts only ``tool_choice: "auto"`` and rejects
# ``"none"``, ``"required"``, and named function choices with HTTP 400
# ("only `\"auto\"` is supported for `tool_choice`"). Kilo, Command Code,
# and OpenCode Go proxy these Muse slugs to that upstream.
_META_UPSTREAM_PROVIDERS = frozenset({"commandcode", "kilo", "opencode-go", "muse-subscription"})

# Muse Code subscription attestation: the subscription key is admitted on
# /v1/responses only. The genuine Muse Code CLI sends client markers
# (x-client-id: tbh:exec, x-tbh-* session headers, muse-build UA); replicate
# them so requests draw the flat subscription allowance instead of the
# ``client_attestation_denied`` error the bare chat path returns. Session
# ids are stable per conversation opening (same scheme as OpenCode).
_MUSE_SUBSCRIPTION_PROVIDER = "muse-subscription"
_MUSE_SUBSCRIPTION_USER_AGENT = "muse-build/1.5.5 (non-interactive; linux-x86_64)"


def _muse_subscription_headers(
    messages: list[dict[str, Any]],
    *,
    conversation_id: str | None = None,
) -> dict[str, str]:
    material = json.dumps(
        {"opening": _conversation_opening(messages)},
        ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str,
    )
    session_id = str(conversation_id or "").strip() or hashlib.sha256(
        material.encode("utf-8")
    ).hexdigest()[:32]
    if len(session_id) > 64:
        session_id = hashlib.sha256(session_id.encode("utf-8")).hexdigest()[:32]
    return {
        "x-client-id": "tbh:exec",
        "x-tbh-contributor-mode": "0",
        "x-tbh-session-id": session_id,
        "x-meta-ai-gateway-session-id": session_id,
        "x-tbh-thread-id": session_id,
        "x-tbh-root-session-id": session_id,
        "x-tbh-agent-role": "main",
        "User-Agent": _MUSE_SUBSCRIPTION_USER_AGENT,
    }


_META_UPSTREAM_MODEL_PREFIXES = ("meta/muse-", "muse-ember", "muse-spark", "muse-wonder")


def _meta_upstream_route(provider: str, model: str) -> bool:
    """Return whether the route's upstream implements Meta's tool contract."""
    p = provider.lower().strip()
    if p == "meta":
        return True
    if p not in _META_UPSTREAM_PROVIDERS:
        return False
    slug = model.lower().strip()
    return slug.startswith(_META_UPSTREAM_MODEL_PREFIXES)


def _normalize_meta_tool_choice(body: dict[str, Any], provider: str) -> None:
    """Adapt Meta's restricted ``tool_choice`` contract without weakening it.

    The gateway keeps enforcing the client's required/named constraint after
    the upstream stream is parsed, so downgrading the upstream request to
    ``auto`` does not weaken the contract the client asked for.
    """
    if not _meta_upstream_route(provider, str(body.get("model", ""))):
        return
    choice = body.get("tool_choice")
    if choice == "none":
        # Meta rejects ``none``. Omitting tools preserves the client's
        # no-tool-call request instead of allowing ``auto`` to call one.
        body.pop("tools", None)
        body.pop("tool_choice", None)
    elif choice == "required" or (
        isinstance(choice, dict) and choice.get("type") == "function"
    ):
        # Meta only accepts ``auto``. Endpoint-level validation still enforces
        # required/named semantics after the upstream stream is parsed.
        body["tool_choice"] = "auto"


def _sanitize_opencode_session_id(value: Any) -> str | None:
    """Return a safe, bounded OpenCode session header value."""
    if not isinstance(value, str):
        return None
    value = value.strip()
    if not value or len(value) > 256:
        return None
    if any(ord(char) < 0x20 or ord(char) == 0x7F for char in value):
        return None
    return value


def _messages_contain_image_input(messages: Any) -> bool:
    """Return whether a chat transcript contains an image input block."""
    if not isinstance(messages, list):
        return False
    for message in messages:
        if not isinstance(message, dict):
            continue
        content = message.get("content")
        if not isinstance(content, list):
            continue
        for block in content:
            if isinstance(block, dict) and str(block.get("type") or "").strip().lower() in {
                "image_url",
                "input_image",
            }:
                return True
    return False


def _conversation_opening(messages: Any) -> list[dict[str, Any]]:
    """Return the stable opening portion of a chat conversation.

    Chat Completions is stateless, so the gateway uses the initial system /
    developer context and first user message as the fallback conversation
    anchor. Later assistant/tool turns are deliberately excluded so the ID
    remains stable as the conversation grows.
    """
    if not isinstance(messages, list):
        return []
    opening: list[dict[str, Any]] = []
    for message in messages:
        if not isinstance(message, dict):
            break
        role = message.get("role")
        if role in {"system", "developer"}:
            opening.append({"role": role, "content": message.get("content")})
            continue
        if role == "user":
            opening.append({"role": role, "content": message.get("content")})
            break
        if opening:
            break
    if not opening and messages and isinstance(messages[0], dict):
        opening.append(
            {
                "role": messages[0].get("role"),
                "content": messages[0].get("content"),
            }
        )
    return opening


def _stable_opencode_session_id(
    messages: Any,
    *,
    caller_key: str | None = None,
) -> str:
    """Build a stable, non-secret fallback ID for one conversation."""
    caller_fingerprint = (
        hashlib.sha256(caller_key.encode("utf-8")).hexdigest()[:16] if caller_key else "anonymous"
    )
    material = json.dumps(
        {
            "caller": caller_fingerprint,
            "opening": _conversation_opening(messages),
        },
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    )
    return "tusker-" + hashlib.sha256(material.encode("utf-8")).hexdigest()[:32]


def _safe_upstream_body(body: str | None, *, limit: int = 500) -> str:
    """Return a bounded provider error body without echoing credentials.

    Cloudflare error pages (``<!DOCTYPE html>…``, ``error code: 502``)
    and similar WAF/CDN bodies are collapsed into a stable signal
    instead of being relayed into structured error messages.
    """
    if not body:
        return "<empty>"
    compact = " ".join(body.split())
    if _CLOUDFLARE_OR_HTML_ERROR_RE.search(compact):
        return "<upstream_error_page>"
    redacted = _SENSITIVE_ERROR_VALUE_RE.sub(r"\1<redacted>", compact)
    return redacted[:limit]


_STREAM_ERROR_HINTS = (
    "resourceexhausted",
    "upstream error",
    "worker local total request limit",
)
_UPSTREAM_PREFETCH_MAX_BYTES = 64 * 1024
_UPSTREAM_PREFETCH_MAX_EVENTS = 4


def _stream_status(value: Any) -> int | None:
    """Extract an HTTP-like status from a provider error payload."""
    if isinstance(value, bool):
        return None
    try:
        status = int(value)
    except (TypeError, ValueError):
        return None
    return status if 100 <= status <= 599 else None


def _try_extract_thought_signatures(frame: bytes) -> None:
    """Best-effort extraction of Gemini thought_signatures from an SSE frame.

    Runs for every frame of every Google-provider stream but is gated on a
    ``b\"thought_signature\"`` substring check so the common path (no
    signature in frame) is a single memcmp + short-circuit.
    """
    if b"thought_signature" not in frame:
        return
    import json as _json
    from tusker_gateway.gemini_thought import GeminiThoughtCache

    data_lines = [
        line[5:].lstrip()
        for line in frame.splitlines()
        if line.lower().startswith(b"data:")
    ]
    for line in data_lines:
        try:
            obj = _json.loads(line)
        except Exception:
            continue
        found = GeminiThoughtCache.extract_from_response(obj)
        if found:
            from tusker_gateway.gemini_thought import default_cache as _gc
            _gc().store_many(found)


def _stream_error_from_frame(
    frame: bytes,
    *,
    provider: str,
    model: str,
) -> ProviderError | None:
    """Turn an upstream SSE error envelope into a fallback-eligible error.

    Some OpenAI-compatible proxies return HTTP 200 and put an upstream 5xx
    inside the first SSE event. If that event is passed through, the gateway
    has already committed a 200 response to OMP and cannot select a fallback.
    """
    data_lines = [
        line[5:].lstrip() for line in frame.splitlines() if line.lower().startswith(b"data:")
    ]
    if not data_lines:
        return None
    payload = b"\n".join(data_lines).strip()
    if not payload or payload == b"[DONE]":
        return None
    try:
        parsed = json.loads(payload)
    except (json.JSONDecodeError, UnicodeDecodeError):
        return None
    if not isinstance(parsed, dict):
        return None

    error_present = parsed.get("error") is not None or parsed.get("errors") is not None
    error_obj = parsed.get("error")
    if error_obj is None:
        error_obj = parsed.get("errors")

    if isinstance(error_obj, list):
        error_obj = error_obj[0] if error_obj else None
    if isinstance(error_obj, dict):
        message = (
            error_obj.get("message")
            or error_obj.get("detail")
            or error_obj.get("type")
            or json.dumps(error_obj, ensure_ascii=False)
        )
        code = error_obj.get("code")
        # Some proxies spell the HTTP status "statusCode" (e.g. FastAPI-style
        # envelopes: {"error": {"statusCode": 429, ...}}). An unread variant
        # misclassifies as 502 and leaks the raw upstream body to the client
        # instead of taking the sanitized 429 path.
        status = (
            _stream_status(error_obj.get("status"))
            or _stream_status(error_obj.get("statusCode"))
            or _stream_status(code)
        )
    elif error_obj is not None:
        message = str(error_obj)
        code = parsed.get("code")
        status = (
            _stream_status(parsed.get("status"))
            or _stream_status(parsed.get("statusCode"))
            or _stream_status(code)
        )
    else:
        raw_lower = payload.lower()
        # Ordinary assistant content is never an error. Everything below is
        # only reached for payloads without a normal choices array.
        if isinstance(parsed.get("choices"), list):
            return None
        # A FastAPI-style proxy can report the failure at the TOP level
        # instead of nesting it under an ``error`` key:
        #   {"statusCode": 429, "message": "Token limit is exceeded. ..."}
        # That shape carries no hint word from ``_STREAM_ERROR_HINTS``, so an
        # unhandled variant treats the envelope as ordinary content: the
        # committed 200 stream never fails over, no cooldown is recorded for
        # the route, and the raw body is relayed to the client (2026-10-21,
        # req_50a994b481aa7fe3). Classify any 4xx/5xx top-level status as an
        # error envelope so the 429 becomes a RateLimitError downstream and
        # the stated retry window feeds the cooldown parser.
        top_status = _stream_status(parsed.get("statusCode")) or _stream_status(
            parsed.get("status")
        )
        if top_status is not None and top_status >= 400:
            message = (
                parsed.get("message")
                or parsed.get("detail")
                or payload.decode("utf-8", errors="replace")
            )
            code = parsed.get("code")
            status = top_status
        else:
            if not any(hint.encode() in raw_lower for hint in _STREAM_ERROR_HINTS):
                return None
            message = (
                parsed.get("message")
                or parsed.get("detail")
                or payload.decode("utf-8", errors="replace")
            )
            code = parsed.get("code")
            status = _stream_status(parsed.get("status")) or _stream_status(code)

    if not error_present and not message:
        return None
    if not isinstance(message, str):
        message = str(message)
    message = message[:500]
    if is_capacity_error(message) or is_capacity_error(payload.decode("utf-8", errors="replace")):
        group = capacity_group_for_route(provider, model, payload.decode("utf-8", errors="replace"))
        if group is not None:
            exc: ProviderError = ProviderCapacityError(group=group, detail=message)
        else:
            exc = ProviderError(
                message,
                code=str(code) if code is not None else "provider_error",
            )
    else:
        exc = ProviderError(message, code=str(code) if code is not None else "provider_error")
    exc.upstream_status = status or 502
    exc.upstream_body = payload.decode("utf-8", errors="replace")[:2000]
    logger.warning(
        "upstream SSE error envelope provider=%s model=%s status=%s body=%s",
        provider,
        model,
        exc.upstream_status,
        _safe_upstream_body(exc.upstream_body),
    )
    return exc


def _stream_frame_is_ready(frame: bytes) -> bool:
    """Return whether a non-error frame proves useful output has begun."""
    data_lines = [
        line[5:].lstrip() for line in frame.splitlines() if line.lower().startswith(b"data:")
    ]
    if not data_lines:
        return False
    payload = b"\n".join(data_lines).strip()
    if payload == b"[DONE]":
        return True
    try:
        parsed = json.loads(payload)
    except (json.JSONDecodeError, UnicodeDecodeError):
        return False
    if not isinstance(parsed, dict):
        return False
    choices = parsed.get("choices")
    if not isinstance(choices, list):
        return False
    for choice in choices:
        if not isinstance(choice, dict):
            continue
        if choice.get("finish_reason"):
            return True
        delta = choice.get("delta") or {}
        if isinstance(delta, dict) and any(
            delta.get(key)
            for key in (
                "content",
                "reasoning_content",
                "reasoning",
                "thinking",
                "analysis",
                "reasoning_details",
                "tool_calls",
                "function_call",
            )
        ):
            return True
    return False


def _stream_frame_is_terminal(frame: bytes) -> bool:
    payload = sse_data_payload(frame)
    if payload is None:
        return False
    if payload.strip() == b"[DONE]":
        return True
    try:
        parsed = json.loads(payload)
    except (json.JSONDecodeError, UnicodeDecodeError):
        return False
    if not isinstance(parsed, dict):
        return False
    # Only ``response.completed`` indicates a successful terminal. ``response.failed``/``response.incomplete`` are surfaced as ProviderError by ``_stream_events`` rather than treated as success here.
    if parsed.get("type") == "response.completed":
        return True
    choices = parsed.get("choices")
    return isinstance(choices, list) and any(
        isinstance(choice, dict) and choice.get("finish_reason") is not None for choice in choices
    )


def _stream_frame_is_failure(frame: bytes) -> str | None:
    """Return the terminal type when a provider streams ``response.failed``/``response.incomplete``.

    These frames must NOT be treated as a successful terminal event —
    they indicate the upstream refused or terminated mid-stream. Returning
    the type allows callers to raise a precise ``ProviderError`` and
    trigger cooldown/quality recording on the failure path.
    """
    payload = sse_data_payload(frame)
    if payload is None:
        return None
    try:
        parsed = json.loads(payload)
    except (json.JSONDecodeError, UnicodeDecodeError):
        return None
    if not isinstance(parsed, dict):
        return None
    event_type = parsed.get("type")
    return event_type if event_type in {"response.failed", "response.incomplete"} else None


def _is_rate_limit_failure(exc: BaseException) -> bool:
    """Whether an upstream error is a quota/rate-limit availability signal."""
    if isinstance(exc, RateLimitError):
        return True
    try:
        return int(getattr(exc, "upstream_status", None)) == 429
    except (TypeError, ValueError):
        return False


def _upstream_failure_cooldown_seconds(exc: BaseException) -> float | None:
    """Return a model cooldown for retryable or quota-gated stream failures."""
    status = getattr(exc, "upstream_status", None)
    try:
        status_code = int(status) if status is not None else None
    except (TypeError, ValueError):
        status_code = None
    body = str(getattr(exc, "upstream_body", None) or "").lower()
    # Only interpret quota markers on a non-5xx provider response. A 5xx
    # message may contain the word "capacity" while still being a transient
    # overload; those failures must keep the short retry cooldown.
    if status_code == 402 or (
        status_code is not None and status_code < 500 and any(hint in body for hint in _QUOTA_HINTS)
    ):
        try:
            return max(
                1.0,
                float(os.environ.get("TUSKER_RETRY_QUOTA_COOLDOWN", "3600")),
            )
        except (TypeError, ValueError):
            return 3600.0
    if status is not None:
        try:
            if not 500 <= int(status) < 600:
                return None
        except (TypeError, ValueError):
            return None
    elif not isinstance(exc, (asyncio.TimeoutError, aiohttp.ClientError)):
        return None
    try:
        return max(
            1.0,
            float(os.environ.get("TUSKER_UPSTREAM_FAILURE_COOLDOWN_SECS", "60")),
        )
    except ValueError:
        return 60.0


def _persist_cooldown(
    config: dict[str, Any],
    provider: str,
    model: str,
    seconds: float,
) -> None:
    """Persist a cooldown without making the provider path fail."""
    try:
        from pathlib import Path

        from tusker_gateway.persistent_cooldown import PersistentCooldownStore

        db_path = Path(config.get("quality_db_path", "data/quality.db")).parent / "cooldowns.db"
        PersistentCooldownStore(db_path=db_path).record(provider, model, seconds)
    except Exception:
        pass


def _persist_capacity_group_cooldown(
    config: dict[str, Any],
    group: str,
    seconds: float,
) -> None:
    """Persist a shared capacity quarantine without affecting the request."""
    try:
        from pathlib import Path

        from tusker_gateway.persistent_cooldown import PersistentCooldownStore

        db_path = Path(config.get("quality_db_path", "data/quality.db")).parent / "cooldowns.db"
        PersistentCooldownStore(db_path=db_path).record_group(group, seconds)
    except Exception:
        pass


def _persist_permanent_failure(
    config: dict[str, Any],
    provider: str,
    model: str,
) -> None:
    """Persist a permanent failure marker without making the provider path fail."""
    try:
        from pathlib import Path

        from tusker_gateway.persistent_cooldown import PersistentCooldownStore

        db_path = (
            Path(config.get("quality_db_path", "data/quality.db")).parent
            / "cooldowns.db"
        )
        PersistentCooldownStore(db_path=db_path).record_permanent_failure(provider, model)
    except Exception:
        pass

def _capacity_failure_group(
    provider: str,
    model: str,
    exc: BaseException,
) -> str | None:
    """Return a capacity group for an upstream, but not local, failure."""
    if getattr(exc, "capacity_rejected", False):
        return None
    detail = getattr(exc, "upstream_body", None) or str(exc)
    if not is_capacity_error(detail) and not getattr(exc, "capacity_group", None):
        return None
    return getattr(exc, "capacity_group", None) or capacity_group_for_route(provider, model, detail)


def _quarantine_capacity_failure(
    config: dict[str, Any],
    provider: str,
    model: str,
    exc: BaseException,
) -> str | None:
    """Quarantine all routes sharing a provider capacity pool."""
    group = _capacity_failure_group(provider, model, exc)
    if group is None:
        return None
    seconds = capacity_cooldown_seconds(getattr(exc, "upstream_body", None))
    tracker = global_tracker()
    tracker.cooldown_group(group, seconds)
    _persist_capacity_group_cooldown(config, group, seconds)
    logger.warning(
        "provider capacity quarantine group=%s seconds=%.0f provider=%s model=%s",
        group,
        seconds,
        provider,
        model,
    )
    return group



# Per-read timeout for upstream SSE streams. The `total` budget below is a
# per-chunk idle window, NOT a hard wall-clock cap. It resets on each chunk
# received, so a provider streaming content never hits it unless it goes
# silent.
#
# A flat value is a trap: this socket timer fires first and pre-empts the
# larger budgets configured for a provider, so the operator-visible
# "attempt timeout" never applies. Production evidence (2026-10-21,
# req_e1d8a9fe5ade8736): mlx-mac had a 240s attempt budget but died on a
# cold 240K-token prompt after 90s because this timer was still 90s. Every
# upstream read timer therefore derives from `_upstream_idle_secs` below.
_UPSTREAM_STREAM_SOCK_READ_SECS = float(
    os.environ.get("TUSKER_UPSTREAM_SOCK_READ_SECS", "90")
)


def _provider_attempt_timeout_overrides() -> dict[str, float]:
    """Load provider and provider/model idle-budget overrides.

    Owned here rather than in ``endpoints`` because the upstream socket and
    chunk timers must be raised to match the attempt budget; importing
    ``endpoints`` from ``passthrough`` would be a cycle (``endpoints`` imports
    this module).
    """
    raw = os.environ.get("TUSKER_PROVIDER_ATTEMPT_TIMEOUT_OVERRIDES_JSON", "").strip()
    if not raw:
        return {}
    try:
        data = json.loads(raw)
    except (TypeError, ValueError):
        logger.warning(
            "ignoring TUSKER_PROVIDER_ATTEMPT_TIMEOUT_OVERRIDES_JSON: invalid JSON"
        )
        return {}
    if not isinstance(data, dict):
        return {}
    parsed: dict[str, float] = {}
    for provider, value in data.items():
        try:
            seconds = float(value)
        except (TypeError, ValueError):
            continue
        if seconds > 0:
            parsed[str(provider).lower()] = seconds
    return parsed


def _attempt_idle_secs(provider: str | None, model: str | None = None) -> float | None:
    """Return the configured attempt idle budget for a provider/model."""
    if not provider:
        return None
    overrides = _provider_attempt_timeout_overrides()
    provider_key = provider.lower()
    model_key = f"{provider_key}/{model.lower()}" if model else None
    override = overrides.get(model_key) if model_key else None
    if override is None:
        override = overrides.get(provider_key)
    return override


def _upstream_idle_secs(provider: str | None, model: str | None = None) -> float:
    """Return the socket idle window for one upstream read.

    The socket timer must never be shorter than the attempt budget the
    operator configured for the route, or it fires first and reports a
    timeout the attempt budget was written to prevent. Per-provider stream
    overrides raise it further where a provider is known to go silent that
    long mid-generation.
    """
    seconds = _UPSTREAM_STREAM_SOCK_READ_SECS
    attempt = _attempt_idle_secs(provider, model)
    if attempt is not None:
        seconds = max(seconds, attempt)
    stream = _stream_total_budget_overrides().get((provider or "").lower())
    if stream is not None:
        seconds = max(seconds, stream)
    return seconds


def _stream_total_budget_overrides() -> dict[str, float]:
    raw = os.environ.get("TUSKER_PROVIDER_STREAM_TIMEOUT_OVERRIDES_JSON", "").strip()
    if not raw:
        return {}
    try:
        import json as _json
        data = _json.loads(raw)
        if isinstance(data, dict):
            return {str(k).lower(): float(v) for k, v in data.items()}
    except Exception:
        pass
    return {}


def _stream_total_budget(
    request: "aiohttp.web.Request | None" = None,
    provider: str | None = None,
) -> float:
    """Per-chunk idle window for SSE streams. Resets on each chunk received.

    Shares ``_upstream_idle_secs`` with the socket timer so a route's
    configured attempt budget is not pre-empted by a shorter read timer.
    Per-provider override map from
    ``TUSKER_PROVIDER_STREAM_TIMEOUT_OVERRIDES_JSON`` allows outliers
    (e.g. xiaomi/mimo large contexts) to extend beyond the default.
    """
    return _upstream_idle_secs(provider)


def _non_stream_total_secs(provider: str | None, model: str | None = None) -> float:
    """Return the wall-clock budget for one non-streaming upstream call.

    Non-streaming routes get no per-chunk reset, so their ``total`` timeout is
    the whole-completion deadline and MUST come from the route's configured
    attempt budget. A flat value is the same trap the idle timers avoid: it
    pre-empts a larger configured budget, so the operator-visible attempt
    timeout never applies. Production evidence (2026-10-21): non-stream
    ``local-llm/qwen3-vl:8b`` died at 120.4s despite the 240s budget in
    ``TUSKER_PROVIDER_ATTEMPT_TIMEOUT_OVERRIDES_JSON``.
    """
    seconds = _UPSTREAM_STREAM_SOCK_READ_SECS
    attempt = _attempt_idle_secs(provider, model)
    if attempt is not None:
        seconds = max(seconds, attempt)
    return seconds


# Build per-provider endpoints dict from the normalized registry in config.py
# Falls back to legacy hard-coded mapping if the registry is unavailable.
def _init_provider_endpoints() -> dict[str, dict[str, Any]]:
    try:
        from tusker_gateway.config import DEFAULT_PROVIDER_REGISTRY, expand_env_placeholders

        out: dict[str, dict[str, Any]] = {}
        for name, pc in DEFAULT_PROVIDER_REGISTRY.items():
            # Native transports are dispatched through provider_adapters and
            # must not be exposed as HTTP endpoints in this legacy map.
            if not str(pc.base_url).startswith(("http://", "https://")):
                continue
            entry: dict[str, Any] = {
                "base_url": expand_env_placeholders(pc.base_url) or pc.base_url,
                "chat_path": pc.chat_path,
                "auth_type": pc.auth_type or pc.kind,
            }
            if pc.model_header:
                entry["model_header"] = pc.model_header
            if pc.api_key_header:
                entry["api_key_header"] = pc.api_key_header
            out[name] = entry
        if out:
            return out
    except ImportError:
        pass
    return {
        "github-copilot": {
            "base_url": "https://api.githubcopilot.com",
            "chat_path": "/chat/completions",
            "auth_type": "oauth",
            "model_header": "x-github-gpt-model",
        },
        "github-copilot-enterprise": {
            "base_url": "https://copilot-api.sita.ghe.com",
            "chat_path": "/chat/completions",
            "auth_type": "oauth",
            "model_header": "x-github-gpt-model",
        },
        "openai-codex": {
            "base_url": "https://api.github.com/copilot",
            "chat_path": "/chat/completions",
            "auth_type": "oauth",
            "model_header": "x-openai-gpt-model",
        },
        "openai": {
            "base_url": "https://api.openai.com",
            "chat_path": "/v1/chat/completions",
            "auth_type": "bearer",
        },
        "openrouter": {
            "base_url": "https://openrouter.ai/api/v1",
            "chat_path": "/chat/completions",
            "auth_type": "bearer",
        },
        "groq": {
            "base_url": "https://api.groq.com/openai",
            "chat_path": "/v1/chat/completions",
            "auth_type": "bearer",
        },
        "local-llm": {
            "base_url": "http://localhost:11434",
            "chat_path": "/v1/chat/completions",
            "auth_type": "bearer",
        },
        "zai": {
            "base_url": "https://api.z.ai/api/paas",
            "chat_path": "/v4/chat/completions",
            "auth_type": "bearer",
        },
    }


PROVIDER_ENDPOINTS: dict[str, dict[str, Any]] = _init_provider_endpoints()


def _configured_endpoint(config: dict[str, Any], provider: str) -> dict[str, Any] | None:
    """Build an endpoint for a provider supplied through runtime config."""
    registry = config.get("providers")
    if not isinstance(registry, dict):
        return None
    provider_config = registry.get(provider.lower())
    if provider_config is None:
        return None
    if isinstance(provider_config, dict):
        base_url = provider_config.get("base_url")
        chat_path = provider_config.get("chat_path")
        auth_type = provider_config.get("auth_type", provider_config.get("kind", "bearer"))
        model_header = provider_config.get("model_header")
        api_key_header = provider_config.get("api_key_header")
    else:
        base_url = getattr(provider_config, "base_url", None)
        chat_path = getattr(provider_config, "chat_path", None)
        auth_type = getattr(
            provider_config,
            "auth_type",
            getattr(provider_config, "kind", "bearer"),
        )
        model_header = getattr(provider_config, "model_header", None)
        api_key_header = getattr(provider_config, "api_key_header", None)
    if not base_url or not chat_path:
        return None
    endpoint: dict[str, Any] = {
        "base_url": str(base_url).rstrip("/"),
        "chat_path": str(chat_path),
        "auth_type": str(auth_type or "bearer"),
    }
    if model_header:
        endpoint["model_header"] = str(model_header)
    if api_key_header:
        endpoint["api_key_header"] = str(api_key_header)
    return endpoint


# Provider names whose endpoints use OAuth or Codex-style token-based auth.
# Exposed for test assertions and downstream code that needs to know which
# providers require credential pools.
OAUTH_PROVIDERS: frozenset[str] = frozenset(
    name for name, ep in PROVIDER_ENDPOINTS.items() if ep.get("auth_type") in ("oauth", "codex")
)


def _creds_access_token(cred: dict[str, Any]) -> str | None:
    """Return the access token from a credential, handling both formats."""
    return cred.get("access_token") or cred.get("token")


def _creds_refresh_token(cred: dict[str, Any]) -> str | None:
    """Return the refresh token from a credential."""
    return cred.get("refresh_token")


def _creds_expires_at(cred: dict[str, Any]) -> float:
    """Return credential expiry as epoch seconds (handles expires_at & expires_at_ms)."""
    ms = cred.get("expires_at_ms")
    try:
        if ms:
            return float(ms) / 1000.0
        return float(cred.get("expires_at", 0) or 0)
    except (TypeError, ValueError):
        return 0.0


def _normalized_identity_value(value: Any) -> str:
    """Return a comparable credential-identity value, or "" when absent."""
    if value is None:
        return ""
    text = " ".join(str(value).split()).casefold()
    return text


# An OAuth-backed route with no usable credential must fail before the request
# is sent: a credential-less call can only come back 401, which the request path
# records and logs as an upstream auth failure - it reads as a broken credential
# even when the real cause is an empty or fully cooled-down pool, typically
# right after a restart before the credential pool has loaded. One line per
# window keeps a restart from producing a burst of identical warnings.
_OAUTH_NO_CREDENTIAL_LOG_WINDOW_SECS = 60.0
_OAUTH_NO_CREDENTIAL_LOG_MAX_KEYS = 256
_OAUTH_NO_CREDENTIAL_LOGGED_AT: dict[tuple[str, str], float] = {}
# Calls folded into the next emitted warning, per provider/model. A suppressed
# count is the difference between "one blip" and "184 attempts in twenty
# minutes", and the rate-limited line used to hide exactly that during the
# 2026-12-10 Codex outage.
_OAUTH_NO_CREDENTIAL_SUPPRESSED: dict[tuple[str, str], int] = {}


def _oauth_credentials_unavailable(
    provider: str,
    model: str,
    *,
    reason: str = "pool_empty_or_all_cooling",
    retry_after_secs: float | None = None,
    detail: str = "",
) -> ProviderError:
    """Return the error for an OAuth route whose credential pool is unusable.

    ``upstream_status`` is 503 (not the 401 the upstream would have returned):
    the gateway never reached upstream, and a 5xx stays a transient failure for
    cooldown purposes instead of cooling the model down for the long
    credential/permanent window.

    ``reason``/``detail`` name the actual state (empty pool, every seat
    quarantined, every seat needing re-enrollment) and how long the pool
    expects to stay that way. A single ``pool_empty_or_all_cooling`` bucket
    made an hour-long outage look like a startup race.
    """
    key = (provider, model)
    now = time.time()
    last = _OAUTH_NO_CREDENTIAL_LOGGED_AT.get(key, 0.0)
    if now - last >= _OAUTH_NO_CREDENTIAL_LOG_WINDOW_SECS:
        if len(_OAUTH_NO_CREDENTIAL_LOGGED_AT) >= _OAUTH_NO_CREDENTIAL_LOG_MAX_KEYS:
            _OAUTH_NO_CREDENTIAL_LOGGED_AT.clear()
            _OAUTH_NO_CREDENTIAL_SUPPRESSED.clear()
        suppressed = _OAUTH_NO_CREDENTIAL_SUPPRESSED.pop(key, 0)
        _OAUTH_NO_CREDENTIAL_LOGGED_AT[key] = now
        logger.warning(
            "oauth credential unavailable provider=%s model=%s reason=%s "
            "retry_after_s=%s suppressed=%d%s",
            provider,
            model,
            reason,
            f"{retry_after_secs:.0f}" if retry_after_secs is not None else "-",
            suppressed,
            f" detail={detail}" if detail else "",
        )
    else:
        _OAUTH_NO_CREDENTIAL_SUPPRESSED[key] = _OAUTH_NO_CREDENTIAL_SUPPRESSED.get(key, 0) + 1
    exc = ProviderError(
        f"no usable OAuth credential for {provider}/{model}",
        code="oauth_credential_unavailable",
    )
    exc.upstream_status = 503
    exc.upstream_body = "no usable OAuth credential"
    if retry_after_secs is not None and retry_after_secs > 0:
        # Tell a client to wait for the pool instead of retrying into it; the
        # 503 body alone reads as a gateway fault.
        exc.headers = {"Retry-After": str(max(1, int(retry_after_secs)))}
    return exc


class CodexTokenRotator:
    """Rotate OAuth tokens across one provider-specific credential pool.

    Supports Hermes-format credentials (access_token, refresh_token, expires_at_ms)
    and legacy format (token, refresh_token, expires_at).

    ``get_token()`` selects credentials round-robin, refreshing the selected
    credential when it is near expiry. OpenAI Codex uses ChatGPT OAuth, while
    Copilot uses GitHub's token exchange. Expired credentials are skipped after
    a failed refresh so they cannot be sent upstream as known-invalid bearer
    tokens.
    """

    _JWT_REFRESH_MARGIN_SECONDS = 120
    _DEFAULT_REFRESH_FAILURE_COOLDOWN_SECONDS = 60.0
    # OAuth error codes that mean the refresh token is permanently rejected
    # (already redeemed, revoked, or otherwise unusable). These never recover
    # by retrying the same refresh token, so we treat them as long-cooldown
    # rather than transient. Without this, the rotator keeps replaying the
    # dead token every 60s, starving the other healthy entries in the pool
    # and surfacing repeated 401s as transient OAuth noise.
    _PERMANENT_REFRESH_ERROR_CODES: frozenset[str] = frozenset(
        {"refresh_token_reused", "invalid_grant"}
    )
    # 24h default; the operator re-authenticates via the enrollment flow.
    _DEFAULT_PERMANENT_REFRESH_FAILURE_COOLDOWN_SECONDS = 86400.0
    # Backoff before retrying an empty-pool hydration from the store.
    _HYDRATION_RETRY_SECS = 60.0
    # When every seat in the pool is quarantined, one seat is probed per
    # interval instead of answering 503 until the longest cooldown expires.
    _DEFAULT_POOL_PROBE_INTERVAL_SECONDS = 120.0
    # Ceiling on how often a *long* quarantine is re-probed. A weekly quota
    # window (Codex answers ``resets_at`` ~3.8 days out) must not cost one
    # upstream 429 per probe interval: the seat cannot have recovered before
    # its own reset, so the probe exists only as a safety net against a
    # cooldown that was parsed or remembered wrongly.
    _DEFAULT_POOL_PROBE_MAX_INTERVAL_SECONDS = 3600.0

    def __init__(
        self,
        credentials: list[dict[str, Any]],
        *,
        auth_file: str | None = None,
        http_client: Any | None = None,
        provider: str = "openai-codex",
        persist_credentials: Any | None = None,
        load_credentials: Any | None = None,
        refresh_lock: Any | None = None,
        refresh_enabled: bool = True,
        secrets_authoritative: bool = False,
        model_exclusion_store: Any | None = None,
    ):
        self._creds: list[dict[str, Any]] = list(credentials)
        self._index = 0
        self._lock = asyncio.Lock()
        self._auth_file = auth_file
        self._http = http_client  # aiohttp.ClientSession for OAuth calls
        self._provider = str(provider or "openai-codex").lower()
        self._refresh_failed_until: dict[int, float] = {}
        # Why a seat is in ``_refresh_failed_until``: ``permanent`` means the
        # refresh token itself was rejected (only re-enrollment recovers it),
        # ``transient`` means the token endpoint was unavailable. The
        # distinction is what turns a 503 into an actionable operator page.
        self._refresh_failed_reason: dict[int, str] = {}
        # Earliest time a fully quarantined pool may spend one request probing
        # a seat. Without it a stale in-memory cooldown is an outage: nothing
        # else re-reads it, so the pool stays "empty" until a pod restart.
        # It is pushed out by the *length* of the quarantine (see
        # ``_probe_backoff_seconds``), not by a fixed interval, so a window
        # that resets in days is re-checked hourly rather than every two
        # minutes.
        self._pool_probe_at: float = 0.0
        # ``load_credentials(provider) -> list[dict] | None`` reads the stored
        # credential pool. With it, a rotator about to refresh first adopts a
        # credential another process already rotated, instead of replaying a
        # refresh token that was consumed upstream (refresh_token_reused).
        self._load_credentials = load_credentials
        # ``refresh_lock(key)`` is a cross-process context manager supplied by
        # the DB config store. It serializes adopt -> refresh -> persist across
        # gateway replicas so two pods cannot consume the same single-use
        # refresh token. None falls back to the in-process lock only.
        from tusker_gateway.oauth_refresh_lock import RefreshLock

        self._refresh_lock = RefreshLock(acquire=refresh_lock)
        # ``refresh_enabled=False`` marks a read-only rotator (standalone
        # qualification jobs): never call the OAuth token endpoint, so the
        # shared refresh tokens cannot be consumed by a process that cannot
        # persist the rotated result.
        self._refresh_enabled = bool(refresh_enabled)
        # Per-credential cooldowns keyed by token fingerprint. A single
        # exhausted-quota 429 on one credential must not lock out the
        # other healthy credentials in the same pool — ``get_token``
        # skips fingerprints whose cooldown is still active.
        self._credential_cooldowns: dict[str, float] = {}
        # Earliest time a failed empty-pool hydration may be retried; keeps a
        # genuinely empty store from turning every request into a DB read.
        self._hydration_retry_at: float = 0.0
        # Some OAuth providers expose models differently per account. Keep
        # unsupported model decisions scoped to a stable credential identity,
        # never to the provider/model route globally.
        self._model_exclusion_store = model_exclusion_store
        try:
            self._unsupported_models: set[tuple[str, str]] = (
                model_exclusion_store.credential_model_exclusions(self._provider)
                if model_exclusion_store is not None
                else set()
            )
        except Exception:
            logger.warning("credential model exclusions could not be loaded provider=%s", self._provider)
            self._unsupported_models = set()

        #   persist_credentials(provider, expected, replacement) -> bool CAS.
        #   Encrypted-DB persistence. auth.json is additionally kept in sync
        #   when ``auth_file`` is set (dual-write), so file-based consumers
        #   and operators always see the live tokens.
        self._persist_credentials = persist_credentials
        self._secrets_authoritative = bool(secrets_authoritative)
        self._canary_mode = bool(
            os.environ.get("TUSKER_CONFIG_CANARY", "").strip().lower() in {"1", "true", "yes", "on"}
        )
        self._initial_refresh_tokens: frozenset[str] = frozenset(
            str(c.get("refresh_token")) for c in self._creds if c.get("refresh_token")
        )
        self._log_pool_initialized()

    @staticmethod
    def _process_identity() -> str:
        """Return a stable identity for the current process (pod name preferred)."""
        for env_var in ("POD_NAME", "HOSTNAME"):
            value = os.environ.get(env_var, "").strip()
            if value:
                return value
        try:
            import socket as _socket
            return _socket.gethostname()
        except Exception:
            return "unknown"

    # Seat-level claims first. A ChatGPT *team* account gives every member
    # the same ``account_id``, so that field identifies the organization and
    # cannot on its own say "these two credentials are the same login".
    _SEAT_IDENTITY_FIELDS: tuple[str, ...] = (
        "account_user_id",
        "user_id",
        "email",
        "label",
    )

    @classmethod
    def _matches_identity(cls, a: dict[str, Any], b: dict[str, Any]) -> bool:
        """Return whether two credential dicts describe the same OAuth seat.

        Matching on ``account_id`` alone collapsed the three Codex seats of
        one team account into a single credential: the adoption path treated
        every seat as "the same account", copied the one unexpired seat's
        tokens over the other two, and left the pool holding three copies of
        one access token. One quota 429 then quarantined all three by token
        fingerprint and the pool reported ``pool_empty_or_all_cooling``
        (2026-10-31, ``openai-codex/gpt-5.6-luna``).

        The most specific field both records carry decides. ``account_id`` is
        consulted only when no seat-level field is comparable on both sides -
        the shape of a pool enrolled before seat claims were recorded - so
        those pools keep adopting as before.
        """
        for key in cls._SEAT_IDENTITY_FIELDS:
            av = _normalized_identity_value(a.get(key))
            bv = _normalized_identity_value(b.get(key))
            if not av or not bv:
                continue
            return av == bv
        account_a = _normalized_identity_value(a.get("account_id"))
        account_b = _normalized_identity_value(b.get("account_id"))
        if account_a and account_b:
            return account_a == account_b
        return str(a.get("refresh_token") or "") == str(b.get("refresh_token") or "")

    def _log_pool_initialized(self) -> None:
        """Log the rotator's initial state on construction."""
        refresh_fps = [
            self.fingerprint(c.get("refresh_token")) or "-"
            for c in self._creds
        ]
        access_fps = [
            self.fingerprint(_creds_access_token(c) or None) or "-"
            for c in self._creds
        ]
        targets: list[str] = []
        if self._persist_credentials is not None:
            targets.append("db")
        if self._auth_file:
            targets.append("file")
        logger.info(
            "oauth rotator initialized provider=%s credentials=%d refresh_enabled=%s "
            "persist=%s auth_file=%s pod=%s refresh_fps=%s access_fps=%s",
            self._provider,
            len(self._creds),
            self._refresh_enabled,
            "+".join(targets) or "none",
            "set" if self._auth_file else "unset",
            self._process_identity(),
            ",".join(refresh_fps),
            ",".join(access_fps),
        )

    async def _maybe_adopt_from_store(self, idx: int) -> bool:
        """Adopt a credential rotated by another process, return True on adopt.

        Only meaningful for providers whose refresh tokens rotate (Codex).
        Copilot's GitHub exchange uses long-lived PATs that are renewed
        out-of-band and rebuilt on the next config reload, so adopting
        would only paper over real config drift.
        """
        if self._load_credentials is None:
            return False
        if self._provider != "openai-codex":
            return False
        cred = self._creds[idx]
        try:
            stored_list = await asyncio.to_thread(self._load_credentials, self._provider)
        except Exception as exc:
            logger.warning(
                "oauth credential store reload failed provider=%s credential_index=%d error=%s",
                self._provider,
                idx + 1,
                type(exc).__name__,
            )
            return False
        if not stored_list:
            return False
        # Find the stored credential that describes the same account but
        # has been rotated past this in-memory copy.
        match: dict[str, Any] | None = None
        for stored in stored_list:
            if not isinstance(stored, dict):
                continue
            if not self._matches_identity(cred, stored):
                continue
            if str(stored.get("refresh_token") or "") == str(cred.get("refresh_token") or ""):
                return False
            if float(stored.get("expires_at_ms") or 0) <= float(cred.get("expires_at_ms") or 0):
                return False
            match = stored
            break
        if match is None:
            return False
        adopted = dict(match)
        # Preserve stable identity fields we already know about locally.
        for key in ("label", "account_id", "email"):
            if cred.get(key) and not adopted.get(key):
                adopted[key] = cred[key]
        self._creds[idx] = adopted
        if self._canary_mode:
            # The adopted refresh token belongs to the process that rotated it
            # too. Add it to the skip set so this canary never rotates it later
            # and invalidates the other holder (covers reloads too, where
            # ``_initial_refresh_tokens`` is re-baselined from the store).
            adopted_refresh = _creds_refresh_token(adopted)
            if adopted_refresh:
                self._initial_refresh_tokens = self._initial_refresh_tokens | {
                    str(adopted_refresh)
                }
        logger.info(
            "oauth credential adopted from store provider=%s credential_index=%d/%d "
            "old_refresh_fp=%s new_refresh_fp=%s expires_in_s=%.0f pod=%s",
            self._provider,
            idx + 1,
            len(self._creds),
            self.fingerprint(cred.get("refresh_token")),
            self.fingerprint(adopted.get("refresh_token")),
            max(0.0, _creds_expires_at(adopted) - time.time()),
            self._process_identity(),
        )
        return True

    @property
    def size(self) -> int:
        return len(self._creds)

    def reload(self, credentials: list[dict[str, Any]]) -> None:
        """Reload credentials without losing stable account cooldowns."""
        self._creds = list(credentials)
        self._index = min(self._index, max(len(self._creds) - 1, 0))
        self._refresh_failed_until.clear()
        self._refresh_failed_reason.clear()
        self._hydration_retry_at = 0.0
        self._pool_probe_at = 0.0
        self._credential_cooldowns = {
            key: expiry
            for key, expiry in self._credential_cooldowns.items()
            if key.startswith("identity:") and expiry > time.time()
        }
        # Keep exclusions across credential refresh/reload. Their identity is
        # derived from stable account metadata, not the short-lived access token.
        self._initial_refresh_tokens = frozenset(
            str(c.get("refresh_token")) for c in self._creds if c.get("refresh_token")
        )

    @staticmethod
    def _credential_label(cred: dict[str, Any], index: int) -> str:
        """Return a bounded, non-secret label for credential diagnostics."""
        for key in ("label", "account_id", "email"):
            value = cred.get(key)
            if value:
                return " ".join(str(value).split())[:80]
        return f"cred#{index + 1}"

    @staticmethod
    def fingerprint(token: str | None) -> str | None:
        """Return a stable 12-char fingerprint for a bearer token (or None)."""
        if not token:
            return None
        return hashlib.sha256(token.encode("utf-8")).hexdigest()[:12]

    def cooldown_credential(
        self,
        fingerprint: str | None,
        seconds: float,
        *,
        label: str = "",
        identity: str | None = None,
    ) -> None:
        """Quarantine one pool entry, including across access-token rotation."""
        if not fingerprint or seconds <= 0:
            return
        expiry = time.time() + float(seconds)
        self._credential_cooldowns[fingerprint] = expiry
        if identity:
            self._credential_cooldowns[f"identity:{identity}"] = expiry
        # A quarantine this fresh must not be probed by the same request that
        # just discovered it, and a multi-day one must not be re-probed on the
        # short-window cadence either.
        self._pool_probe_at = max(
            self._pool_probe_at,
            time.time() + self._probe_backoff_seconds(expiry - time.time()),
        )
        logger.info(
            "credential cooldown set provider=%s fingerprint=%s label=%s seconds=%.0f",
            self._provider,
            fingerprint,
            label or "?",
            float(seconds),
        )

    def _credential_cooldown_active(
        self, cred: dict[str, Any], token: str | None
    ) -> bool:
        """Return whether this pool entry is cooling down."""
        keys = [self.fingerprint(token)]
        identity = self._credential_identity(cred, token)
        if identity:
            keys.insert(0, f"identity:{identity}")
        now = time.time()
        active = False
        for key in keys:
            if not key:
                continue
            expiry = self._credential_cooldowns.get(key)
            if expiry is None:
                continue
            if expiry <= now:
                self._credential_cooldowns.pop(key, None)
                continue
            active = True
        return active

    def credential_available(self, fingerprint: str | None) -> bool:
        """Return True when the token fingerprint has no active cooldown."""
        if not fingerprint:
            return True
        expiry = self._credential_cooldowns.get(fingerprint)
        if expiry is None:
            return True
        if expiry <= time.time():
            self._credential_cooldowns.pop(fingerprint, None)
            return True
        return False

    def clear_credential_cooldown(self, label: str) -> bool:
        """Clear cooldown entries for one non-secret credential label."""
        target = str(label or "").strip()
        for index, cred in enumerate(self._creds):
            if self._credential_label(cred, index) != target:
                continue
            token = _creds_access_token(cred)
            identity = self._credential_identity(cred, token)
            keys = {self.fingerprint(token), f"identity:{identity}" if identity else None}
            for key in keys:
                if key:
                    self._credential_cooldowns.pop(key, None)
            # An operator reset must also clear the refresh-failure cooldown,
            # otherwise a seat skipped for a permanent OAuth error stays
            # unusable for up to 24h after the operator fixed it.
            self._refresh_failed_until.pop(index, None)
            self._refresh_failed_reason.pop(index, None)
            return True
        return False

    @classmethod
    def _pool_probe_interval_seconds(cls) -> float:
        try:
            return max(
                5.0,
                float(
                    os.environ.get(
                        "TUSKER_OAUTH_POOL_PROBE_INTERVAL_SECS",
                        str(cls._DEFAULT_POOL_PROBE_INTERVAL_SECONDS),
                    )
                ),
            )
        except (TypeError, ValueError):
            return cls._DEFAULT_POOL_PROBE_INTERVAL_SECONDS

    @classmethod
    def _pool_probe_max_interval_seconds(cls) -> float:
        try:
            return max(
                cls._pool_probe_interval_seconds(),
                float(
                    os.environ.get(
                        "TUSKER_OAUTH_POOL_PROBE_MAX_INTERVAL_SECS",
                        str(cls._DEFAULT_POOL_PROBE_MAX_INTERVAL_SECONDS),
                    )
                ),
            )
        except (TypeError, ValueError):
            return cls._DEFAULT_POOL_PROBE_MAX_INTERVAL_SECONDS

    def _probe_backoff_seconds(self, remaining: float) -> float:
        """How long to wait before probing a seat with ``remaining`` left.

        A short quarantine is re-probed at the normal cadence — that is the
        case the probe exists for, a window that cleared earlier than the
        gateway's guess. A long one is re-probed at most every
        ``remaining / 8``, capped at the max interval, so a real weekly
        quota costs a handful of upstream 429s instead of one every two
        minutes while still recovering a wrongly-parsed multi-day cooldown
        within an hour rather than never (2026-12-10: an hour of 503s that
        only a restart cleared).
        """
        base = self._pool_probe_interval_seconds()
        if remaining <= 0:
            return base
        return max(
            base,
            min(self._pool_probe_max_interval_seconds(), remaining / 8.0),
        )

    def _quarantine_state(
        self, idx: int, cred: dict[str, Any], token: str | None, now: float
    ) -> tuple[str, float] | None:
        """Return why this seat cannot serve right now, or None when it can.

        Mirrors the skips ``_select_token`` performs. Pure by design: it never
        evicts an expired cooldown or advances the probe clock, so the
        availability predicate and the diagnostics agree with the selector.
        """
        if not token:
            return ("credential_incomplete", now)
        identity = self._credential_identity(cred, token)
        for key in (f"identity:{identity}" if identity else None, self.fingerprint(token)):
            expiry = self._credential_cooldowns.get(key) if key else None
            if expiry is not None and expiry > now:
                return ("credential_cooling", expiry)
        if not self._is_expired(cred):
            return None
        if self._canary_skip_rotation(cred) or not self._refresh_enabled:
            return ("rotation_disabled", now)
        retry_at = self._refresh_failed_until.get(idx, 0.0)
        if retry_at > now:
            reason = (
                "refresh_token_rejected"
                if self._refresh_failed_reason.get(idx) == "permanent"
                else "refresh_cooling"
            )
            return (reason, retry_at)
        return ("credential_expired", now)

    def _probe_target(self, model: str | None, now: float) -> tuple[int, str, float] | None:
        """Return ``(index, reason, until)`` for the seat to probe next.

        A seat with a live bearer is probed by sending that bearer. A seat
        whose bearer already expired is only probeable while a refresh
        cooldown is what blocks it *and* a credential store is wired: the
        probe would re-run adoption, which is the only way a replaced or
        re-enrolled credential reaches this process. Replaying a live
        single-use refresh token just to test a quarantine is not done - that
        is how a seat gets consumed upstream (``refresh_token_reused``).
        """
        best: tuple[float, int, str] | None = None
        for idx, cred in enumerate(self._creds):
            token = _creds_access_token(cred)
            if not token:
                continue
            if model:
                identity = self._credential_identity(cred, token)
                if (identity, str(model).casefold()) in self._unsupported_models:
                    continue
            state = self._quarantine_state(idx, cred, token, now)
            if state is None:
                return None
            reason, until = state
            if self._is_expired(cred):
                if reason not in ("refresh_cooling", "refresh_token_rejected"):
                    continue
                if self._load_credentials is None:
                    # Nothing to adopt and nothing to send: fail fast.
                    continue
            candidate = (until, idx, reason)
            if best is None or candidate[:2] < best[:2]:
                best = candidate
        if best is None:
            return None
        until, idx, reason = best
        return (idx, reason, until)

    def _probe_ready(self, model: str | None, now: float) -> bool:
        """Return whether a probe may run now (interval elapsed, seat exists)."""
        return now >= self._pool_probe_at and self._probe_target(model, now) is not None

    def unavailable_reason(self, model: str | None = None) -> tuple[str, float | None, str]:
        """Explain why the pool cannot serve ``model``.

        Returns ``(reason, retry_after_secs, detail)`` for the 503 log. The
        reasons are disjoint so an operator can tell a cold start from a
        quota window from seats that need re-enrollment without reading code.
        """
        if not self._creds:
            return ("pool_empty", None, "credentials=0")
        now = time.time()
        states: list[tuple[str, str, float]] = []
        for idx, cred in enumerate(self._creds):
            token = _creds_access_token(cred)
            label = self._credential_label(cred, idx)
            if model and token:
                identity = self._credential_identity(cred, token)
                if (identity, str(model).casefold()) in self._unsupported_models:
                    states.append(("model_unsupported", label, now))
                    continue
            state = self._quarantine_state(idx, cred, token, now)
            if state is None:
                return (
                    "credential_usable",
                    None,
                    f"credentials={len(self._creds)}",
                )
            reason, until = state
            states.append((reason, label, until))
        detail = " ".join(
            f"{label}:{reason}({max(0.0, until - now):.0f}s)" for reason, label, until in states
        )
        reasons = {reason for reason, _label, _until in states}
        if reasons == {"model_unsupported"}:
            return ("all_credentials_model_unsupported", None, detail)
        if reasons == {"refresh_token_rejected"}:
            return ("all_credentials_need_reenrollment", None, detail)
        non_model_states = [(r, l, u) for r, l, u in states if r != "model_unsupported"]
        if non_model_states and all(r == "refresh_token_rejected" for r, _l, _u in non_model_states):
            # Some seats cannot serve this model at all; the rest need
            # re-enrollment. There is no time-based window to wait out.
            return ("all_credentials_need_reenrollment", None, detail)
        wait_states = non_model_states or states
        earliest = max(0.0, min(until for _r, _l, until in wait_states) - now)
        return (
            "all_credentials_cooling",
            earliest if earliest > 0 else None,
            detail,
        )

    def note_credential_success(self, token: str | None) -> None:
        """Clear a seat's quarantine once the upstream accepted its bearer.

        A cooldown is only a guess about the upstream's quota window; a
        successful call disproves it. Without this a seat stayed quarantined
        for the full window after it started working again, so a short quota
        blip became an outage that only a pod restart cleared (2026-12-10).
        """
        fingerprint = self.fingerprint(token)
        if not fingerprint:
            return
        for index, cred in enumerate(self._creds):
            if self.fingerprint(_creds_access_token(cred)) != fingerprint:
                continue
            identity = self._credential_identity(cred, token)
            cleared: list[str] = []
            for key in (fingerprint, f"identity:{identity}" if identity else None):
                if key and self._credential_cooldowns.pop(key, None) is not None:
                    cleared.append("quota")
            if self._refresh_failed_until.pop(index, None) is not None:
                cleared.append("refresh")
            self._refresh_failed_reason.pop(index, None)
            if cleared:
                logger.info(
                    "oauth credential recovered provider=%s credential_index=%d/%d "
                    "label=%s cleared=%s",
                    self._provider,
                    index + 1,
                    len(self._creds),
                    self._credential_label(cred, index),
                    ",".join(cleared),
                )
            return

    def hydrate_needed(self) -> bool:
        """Return whether this rotator is empty but has a store to read.

        A rotator built before the database snapshot is applied starts empty
        when the seats live only in the config store, and nothing re-reads it:
        ``_rebuild_rotators`` only runs on a config *generation* change, and a
        steady database never produces one. The empty-pool guard would then
        answer 503 for every Codex request for the life of the pod even though
        the store holds usable seats. Hydration is the recovery path.
        """
        if self._creds or self._load_credentials is None:
            return False
        if self._provider != "openai-codex":
            # Copilot authenticates from long-lived PATs that are renewed
            # out-of-band; hydrating them here would only mask config drift.
            return False
        return time.time() >= self._hydration_retry_at

    async def hydrate_from_store(self) -> bool:
        """Populate an empty pool from the credential store.

        Runs off the event loop and is attempted at most once per
        ``_HYDRATION_RETRY_SECS`` so a genuinely empty store cannot turn every
        request into a database read.
        """
        if self._creds:
            return True
        if self._load_credentials is None or self._provider != "openai-codex":
            return False
        if time.time() < self._hydration_retry_at:
            return False
        try:
            stored = await asyncio.to_thread(self._load_credentials, self._provider)
        except Exception as exc:
            self._hydration_retry_at = time.time() + self._HYDRATION_RETRY_SECS
            logger.warning(
                "oauth credential hydration failed provider=%s error=%s",
                self._provider,
                type(exc).__name__,
            )
            return False
        creds = [cred for cred in (stored or []) if isinstance(cred, dict)]
        if not creds:
            self._hydration_retry_at = time.time() + self._HYDRATION_RETRY_SECS
            return False
        self.reload(creds)
        logger.info(
            "oauth credential pool hydrated from store provider=%s credentials=%d",
            self._provider,
            len(creds),
        )
        return True

    def has_available_credential(self, model: str | None = None) -> bool:
        """Return whether some credential could serve ``model`` right now.

        Mirrors the skips ``get_token`` performs - empty pool, per-credential
        cooldown, model exclusion, and a dead access token that this process
        cannot refresh - without refreshing, mutating state, or advancing the
        round-robin cursor. Callers use it to fail fast instead of sending an
        unauthenticated request that can only come back 401.

        A fully quarantined pool is *available* while ``get_token`` may probe
        one seat: a quarantine is a guess about the upstream's quota window,
        and the alternative is a silent 503 until it expires.

        Synchronous by design: it never awaits, so under asyncio no other
        coroutine can interleave with the scan.
        """
        creds = self._creds
        if not creds:
            return False
        now = time.time()
        for idx, cred in enumerate(creds):
            token = _creds_access_token(cred)
            if not token:
                continue
            if model:
                identity = self._credential_identity(cred, token)
                if (identity, str(model).casefold()) in self._unsupported_models:
                    continue
            if self._credential_cooldown_active(cred, token):
                continue
            if self._is_expired(cred):
                # A dead access token is usable only while this process can
                # still recover it: either by refreshing under its own
                # authority, or by adopting a credential another process has
                # already rotated into the store. A permanent-refresh cooldown
                # only forbids the refresh round-trip, so it must not hide the
                # adoption path — that kept a pod reporting an empty pool for
                # 24h while the database held a live credential.
                if self._canary_skip_rotation(cred):
                    continue
                if not self._refresh_enabled:
                    continue
                if (
                    self._refresh_failed_until.get(idx, 0.0) > now
                    and self._load_credentials is None
                ):
                    continue
            return True
        # Every seat is quarantined. Report available while the pool may probe
        # one, so the request path spends one attempt learning whether the
        # quarantine is stale instead of answering 503 for as long as the
        # longest in-memory cooldown lasts - up to 24h for a rejected refresh
        # token, days for a weekly quota window, with no other way out.
        return self._probe_ready(model, now)

    @classmethod
    def _credential_identity(cls, cred: dict[str, Any], token: str | None = None) -> str:
        """Stable, non-secret identity for per-account model exclusions.

        Seat-level claims lead for the same reason they lead the adoption
        match: ``account_id`` is the *team* and every seat in it shares that
        value, so an entitlement failure recorded against it would exclude
        the model for every seat rather than the one that failed.
        """
        for key in (*cls._SEAT_IDENTITY_FIELDS, "account_id", "id"):
            value = cred.get(key)
            if value:
                raw = f"{key}:{_normalized_identity_value(value)}"
                return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]
        # Refresh tokens are more stable than short-lived access tokens.
        raw = str(cred.get("refresh_token") or token or _creds_access_token(cred) or "")
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24] if raw else ""

    def exclude_model_for_token(self, token: str | None, model: str) -> bool:
        """Exclude a model only for the credential that returned unsupported."""
        if not token or not model:
            return False
        fp = self.fingerprint(token)
        for cred in self._creds:
            if self.fingerprint(_creds_access_token(cred)) == fp:
                identity = self._credential_identity(cred, token)
                if identity:
                    self._unsupported_models.add((identity, str(model).casefold()))
                    if self._model_exclusion_store is not None:
                        try:
                            self._model_exclusion_store.record_credential_model_exclusion(
                                self._provider, identity, str(model).casefold()
                            )
                        except Exception:
                            logger.warning(
                                "credential model exclusion persistence failed provider=%s model=%s",
                                self._provider,
                                model,
                            )
                    logger.warning(
                        "oauth model excluded for credential provider=%s model=%s fingerprint=%s",
                        self._provider,
                        model,
                        fp,
                    )
                    return True
        return False

    def model_excluded_for_all_credentials(self, model: str) -> bool:
        if not model or not self._creds:
            return False
        return all(
            (
                identity := self._credential_identity(cred, _creds_access_token(cred))
            )
            and (identity, str(model).casefold()) in self._unsupported_models
            for cred in self._creds
        )

    async def get_token(self, model: str | None = None) -> str | None:
        """Return the next usable token in round-robin order.

        If the token is near expiry, attempts an automatic refresh. When every
        seat is quarantined the pool probes one instead of reporting an empty
        pool.
        """
        token = await self._select_token(model)
        if token is not None:
            return token
        return await self._select_token(model, probe=True)

    async def _select_token(self, model: str | None = None, *, probe: bool = False) -> str | None:
        """Select a token; ``probe`` may spend one attempt on a cooled seat.

        A fully quarantined pool used to answer ``503`` for as long as its
        longest in-memory cooldown lasted, and nothing ever re-probed it: the
        only exits were an operator reset or a pod restart. On 2026-12-10 that
        was 1h20m of ``pool_empty_or_all_cooling`` while all three seats held
        valid bearers and the store had them. The probe spends at most one
        request per ``TUSKER_OAUTH_POOL_PROBE_INTERVAL_SECS`` on the seat that
        becomes available soonest, so a stale quarantine costs one upstream
        call instead of an outage.
        """
        if not self._creds:
            return None
        async with self._lock:
            count = len(self._creds)
            start = self._index % count
            now = time.time()
            probe_idx: int | None = None
            if probe:
                target = self._probe_target(model, now)
                if target is None or now < self._pool_probe_at:
                    return None
                probe_idx, probe_reason, probe_until = target
                probe_backoff = self._probe_backoff_seconds(probe_until - now)
                self._pool_probe_at = now + probe_backoff
                logger.info(
                    "oauth pool probe provider=%s model=%s credential_index=%d/%d "
                    "label=%s reason=%s cooldown_remaining_s=%.0f next_probe_in_s=%.0f",
                    self._provider,
                    model,
                    probe_idx + 1,
                    count,
                    self._credential_label(self._creds[probe_idx], probe_idx),
                    probe_reason,
                    max(0.0, probe_until - now),
                    probe_backoff,
                )
            for offset in range(count):
                idx = (start + offset) % count
                if probe_idx is not None and idx != probe_idx:
                    continue
                cred = self._creds[idx]
                token = _creds_access_token(cred)
                label = self._credential_label(cred, idx)
                logger.debug(
                    "oauth rotator: provider=%s credential_index=%d/%d label=%s",
                    self._provider,
                    idx + 1,
                    count,
                    label,
                )
                if not token:
                    continue
                # Skip credentials on per-credential cooldown (quota 429).
                # ``credential_available`` evicts expired entries so the
                # dict does not grow unbounded over time.
                fp = self.fingerprint(token)
                identity = self._credential_identity(cred, token)
                if model and (identity, str(model).casefold()) in self._unsupported_models:
                    logger.info(
                        "oauth credential skipped provider=%s model=%s fingerprint=%s reason=model_unsupported_for_account",
                        self._provider,
                        model,
                        fp,
                    )
                    continue
                if (
                    self._credential_cooldown_active(cred, token)
                    and probe_idx is None
                ):
                    logger.debug(
                        "oauth rotator skip provider=%s credential_index=%d/%d "
                        "label=%s fingerprint=%s reason=credential_cooldown",
                        self._provider,
                        idx + 1,
                        count,
                        label,
                        fp,
                    )
                    continue
                # A probe of an expired seat must be allowed to run the
                # refresh/adoption round trip, which the cooldown normally
                # forbids: adoption is the only way a replaced credential
                # reaches this process.
                force_refresh = probe_idx is not None and idx == probe_idx

                canary_skip = self._canary_skip_rotation(cred)
                retry_at = self._refresh_failed_until.get(idx, 0.0)
                # Cross-process critical section: adoption, the OAuth round
                # trip and the CAS persist must be atomic across replicas,
                # or two pods consume the same single-use refresh token
                # (refresh_token_reused -> 24h permanent cooldown).
                lock_identity = (
                    _creds_refresh_token(cred)
                    or str(cred.get("account_user_id") or cred.get("account_id") or idx)
                )
                async with self._refresh_lock.guard(self._provider, str(lock_identity)):
                    if self._is_near_expiry(cred):
                        # Store adoption runs for every near-expiry entry, before
                        # any skip policy: it is the only way this process picks up
                        # a rotation another process already made, and the skip
                        # policies below only forbid the OAuth round-trip.
                        adopted_fresh = False
                        adopted = await self._maybe_adopt_from_store(idx)
                        if adopted:
                            cred = self._creds[idx]
                            token = _creds_access_token(cred)
                            if token and not self._is_expired(cred):
                                # Store already holds a newer credential — use it
                                # directly instead of the OAuth round-trip. Falling
                                # through to the refresh block below would burn the
                                # shared single-use refresh token even though the
                                # adopted access token is valid
                                # (refresh_token_reused).
                                self._refresh_failed_until.pop(idx, None)
                                adopted_fresh = True
                            else:
                                # Adoption gave us a row but its access token is
                                # already past expiry; fall through and let the
                                # refresh attempt below re-rotate it.
                                token = None

                        if canary_skip:
                            # Canary policy: never rotate a refresh token that
                            # production also holds. A still-valid access token
                            # remains usable; a dead one is skipped.
                            if not adopted_fresh and self._is_expired(cred):
                                logger.warning(
                                    "oauth refresh skipped by canary policy provider=%s "
                                    "credential_index=%d/%d refresh_token_held_by_prod=true",
                                    self._provider,
                                    idx + 1,
                                    count,
                                )
                                continue
                        elif not self._refresh_enabled:
                            if not adopted_fresh and self._is_expired(cred):
                                logger.warning(
                                    "oauth refresh disabled and access token expired "
                                    "provider=%s credential_index=%d/%d fingerprint=%s pod=%s",
                                    self._provider,
                                    idx + 1,
                                    count,
                                    self.fingerprint(cred.get("refresh_token")),
                                    self._process_identity(),
                                )
                                continue
                        elif not adopted_fresh and (retry_at <= now or force_refresh):
                            # A still-cooling entry (up to 24h after a permanent
                            # OAuth error) must not consume the shared refresh token
                            # again; it waits for adoption above to recover it.
                            # Refresh under our own authority: this process owns
                            # the rotated result and persists it.
                            pre_refresh = dict(cred)
                            logger.info(
                                "oauth refresh starting provider=%s credential_index=%d/%d "
                                "refresh_fp=%s access_expires_in_s=%.0f pod=%s",
                                self._provider,
                                idx + 1,
                                count,
                                self.fingerprint(pre_refresh.get("refresh_token")),
                                _creds_expires_at(pre_refresh) - time.time(),
                                self._process_identity(),
                            )
                            try:
                                refreshed = await self._refresh_one(cred)
                            except Exception as exc:
                                permanent = self._is_permanent_refresh_error(exc)
                                refresh_failed_at = time.time() + (
                                    self._permanent_refresh_cooldown_seconds()
                                    if permanent
                                    else self._refresh_failure_cooldown_seconds()
                                )
                                self._refresh_failed_until[idx] = refresh_failed_at
                                self._refresh_failed_reason[idx] = (
                                    "permanent" if permanent else "transient"
                                )
                                # Same rule as a quota quarantine: never probe
                                # a failure this request just recorded — and a
                                # 24h permanent rejection is not worth one
                                # refresh round trip every two minutes.
                                self._pool_probe_at = max(
                                    self._pool_probe_at,
                                    time.time()
                                    + self._probe_backoff_seconds(refresh_failed_at - time.time()),
                                )
                                self._log_refresh_failure(idx, exc)
                            else:
                                self._creds[idx] = refreshed
                                self._refresh_failed_until.pop(idx, None)
                                self._refresh_failed_reason.pop(idx, None)
                                targets_label = await self._persist(pre_refresh, refreshed)
                                token = _creds_access_token(refreshed)
                                committed = any(
                                    part.endswith("committed")
                                    for part in targets_label.split("+")
                                )
                                logger.info(
                                    "oauth refresh succeeded provider=%s credential_index=%d/%d "
                                    "expires_in_s=%.0f refresh_token_rotated=%s persistence=%s "
                                    "targets=%s refresh_fp=%s->%s pod=%s",
                                    self._provider,
                                    idx + 1,
                                    count,
                                    max(0.0, _creds_expires_at(refreshed) - time.time()),
                                    _creds_refresh_token(pre_refresh)
                                    != _creds_refresh_token(refreshed),
                                    "committed" if committed else "not_committed",
                                    targets_label,
                                    self.fingerprint(_creds_refresh_token(pre_refresh)),
                                    self.fingerprint(_creds_refresh_token(refreshed)),
                                    self._process_identity(),
                                )
                        if token and self._is_expired(cred):
                            # Never forward a dead bearer: the refresh was skipped
                            # by policy or cooldown and the store had nothing newer.
                            continue
                if self._is_expired(cred):
                    # Not near expiry yet expired (clock skew) and no recovery
                    # path applied: skip rather than send a known-dead token.
                    continue

                if token:
                    # Reserve the next slot before releasing the lock. This
                    # makes concurrent requests consume distinct credentials
                    # without relying on request completion order.
                    self._index = (idx + 1) % count
                    logger.info(
                        "oauth credential selected provider=%s credential_index=%d/%d "
                        "label=%s rotation=%s",
                        self._provider,
                        idx + 1,
                        count,
                        label,
                        "pool_probe" if probe_idx is not None else "round_robin",
                    )
                    return token
            return None

    async def advance(self) -> None:
        """Skip the next scheduled credential in the pool."""
        if len(self._creds) > 1:
            async with self._lock:
                self._index = (self._index + 1) % len(self._creds)

    async def invalidate_access_token(self, token: str | None) -> bool:
        """Force-refresh an access token rejected by the upstream.

        Access-token expiry claims are not sufficient to detect revocation:
        Codex can return 401 for an access token whose local expiry is still
        hours away. Mark only the rejected credential as expired so the next
        rotation slot refreshes it, without disturbing the other accounts.
        """
        fingerprint = self.fingerprint(token)
        if not fingerprint:
            return False
        async with self._lock:
            for index, cred in enumerate(self._creds):
                if self.fingerprint(_creds_access_token(cred)) != fingerprint:
                    continue
                cred["expires_at_ms"] = 1
                self._refresh_failed_until.pop(index, None)
                self._refresh_failed_reason.pop(index, None)
                logger.info(
                    "oauth access token invalidated provider=%s credential_index=%d/%d fingerprint=%s reason=upstream_401",
                    self._provider,
                    index + 1,
                    len(self._creds),
                    fingerprint,
                )
                return True
        return False

    async def refresh_if_needed(self, cred: dict[str, Any]) -> dict[str, Any]:
        """Check token expiry and refresh if needed."""
        if self._is_near_expiry(cred):
            try:
                return await self._refresh_one(cred)
            except Exception as exc:
                self._log_refresh_failure(-1, exc)
                return cred
        return cred

    async def _refresh_one(self, cred: dict[str, Any]) -> dict[str, Any]:
        """Refresh one credential using its provider's OAuth authority."""
        refresh = _creds_refresh_token(cred)
        if not refresh:
            from tusker_gateway.codex_oauth import CodexOAuthError

            raise CodexOAuthError(
                "OAuth refresh token is missing",
                code="missing_refresh_token",
            )

        if self._provider == "openai-codex":
            from tusker_gateway.codex_oauth import codex_token_profile, refresh_codex_token

            data, expires_at = await refresh_codex_token(refresh, http=self._http)
            token = data["access_token"]
            cred["access_token"] = token
            rotated_refresh = data.get("refresh_token")
            if isinstance(rotated_refresh, str) and rotated_refresh:
                cred["refresh_token"] = rotated_refresh
            id_token = data.get("id_token")
            if isinstance(id_token, str) and id_token:
                cred["id_token"] = id_token
            cred["expires_at_ms"] = int(expires_at * 1000)
            profile = codex_token_profile(token, id_token if isinstance(id_token, str) else None)
            if profile.get("account_id"):
                cred["account_id"] = profile["account_id"]
            if profile.get("email"):
                cred["email"] = profile["email"]
            cred["last_refresh"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
            return cred

        from tusker_gateway.copilot_exchange import exchange_copilot_token

        # Use the credential's host (GHE) if set
        base_url = None
        host = cred.get("host")
        if host and host not in ("github.com",):
            base_url = f"https://{host}/copilot"

        token, expires_at = await exchange_copilot_token(
            refresh,
            base_url=base_url,
            http=self._http,
        )
        cred["access_token"] = token
        cred["expires_at_ms"] = int(expires_at * 1000)
        cred["last_refresh"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        return cred

    @classmethod
    def _refresh_failure_cooldown_seconds(cls) -> float:
        try:
            return max(
                1.0,
                float(
                    os.environ.get(
                        "TUSKER_OAUTH_REFRESH_FAILURE_COOLDOWN_SECS",
                        str(cls._DEFAULT_REFRESH_FAILURE_COOLDOWN_SECONDS),
                    )
                ),
            )
        except (TypeError, ValueError):
            return cls._DEFAULT_REFRESH_FAILURE_COOLDOWN_SECONDS

    @classmethod
    def _is_permanent_refresh_error(cls, exc: BaseException) -> bool:
        """Return whether ``exc`` is a permanently-rejected OAuth refresh."""
        from tusker_gateway.codex_oauth import CodexOAuthError

        if isinstance(exc, CodexOAuthError):
            return (exc.code or "") in cls._PERMANENT_REFRESH_ERROR_CODES
        return False

    @classmethod
    def _permanent_refresh_cooldown_seconds(cls) -> float:
        """Cooldown applied to permanently-rejected credentials (default 24h)."""
        try:
            return max(
                1.0,
                float(
                    os.environ.get(
                        "TUSKER_OAUTH_PERMANENT_FAILURE_COOLDOWN_SECS",
                        str(cls._DEFAULT_PERMANENT_REFRESH_FAILURE_COOLDOWN_SECONDS),
                    )
                ),
            )
        except (TypeError, ValueError):
            return cls._DEFAULT_PERMANENT_REFRESH_FAILURE_COOLDOWN_SECONDS

    def _log_refresh_failure(self, index: int, exc: BaseException) -> None:
        """Log OAuth failure metadata without logging token-bearing details."""
        cred = self._creds[index] if 0 <= index < len(self._creds) else None
        access_age_s = (
            time.time() - _creds_expires_at(cred) if cred and _creds_expires_at(cred) else None
        )
        logger.warning(
            "oauth refresh failed provider=%s credential_index=%s status=%s code=%s "
            "retryable=%s refresh_fp=%s access_age_s=%s pod=%s",
            self._provider,
            index + 1 if index >= 0 else index,
            getattr(exc, "status", None),
            getattr(exc, "code", None),
            getattr(exc, "retryable", None),
            self.fingerprint(_creds_refresh_token(cred) if cred else None),
            f"{access_age_s:.0f}" if access_age_s is not None else "-",
            self._process_identity(),
        )


    @classmethod
    def _is_near_expiry(cls, cred: dict[str, Any]) -> bool:
        expires_at = _creds_expires_at(cred)
        return bool(expires_at and time.time() >= expires_at - cls._JWT_REFRESH_MARGIN_SECONDS)

    @staticmethod
    def _is_expired(cred: dict[str, Any]) -> bool:
        expires_at = _creds_expires_at(cred)
        return bool(expires_at and time.time() >= expires_at)

    async def _persist(self, expected: dict[str, Any], replacement: dict[str, Any]) -> str:
        """Persist a refreshed credential to every configured target.

        Dual-write: the encrypted DB (CAS) and the legacy auth.json file are
        independent targets. Each outcome is logged and reported; a failure
        on one target never blocks the other. In DB-authoritative mode
        ``auth_file`` is None, so only the DB target applies.

        Returns a "+-joined" outcome label, for example
        ``db_committed+file_committed``.
        """
        outcomes: list[str] = []
        persist = self._persist_credentials
        if persist is not None:
            expected_snap = dict(expected)
            replacement_snap = dict(replacement)
            provider = self._provider
            try:
                committed = await asyncio.to_thread(
                    persist, provider, expected_snap, replacement_snap
                )
            except Exception:
                logger.exception(
                    "oauth credential DB persistence failed provider=%s outcome=exception pod=%s",
                    provider,
                    self._process_identity(),
                )
                outcomes.append("db_error")
            else:
                outcomes.append("db_committed" if committed else "db_conflict_or_missing")
                if not committed:
                    logger.error(
                        "oauth credential CAS did not commit provider=%s "
                        "outcome=conflict_or_missing refresh_fp=%s pod=%s",
                        provider,
                        self.fingerprint(_creds_refresh_token(expected)),
                        self._process_identity(),
                    )
        if self._auth_file:
            try:
                from tusker_gateway.copilot_enroll import save_provider_auth_pool

                await asyncio.to_thread(
                    save_provider_auth_pool,
                    self._provider,
                    self._creds,
                    self._auth_file,
                )
                outcomes.append("file_committed")
            except Exception:
                logger.exception(
                    "oauth credential auth.json persistence failed provider=%s pod=%s",
                    self._provider,
                    self._process_identity(),
                )
                outcomes.append("file_error")
        if not outcomes:
            outcomes.append("memory_only")
        return "+".join(outcomes)

    def _canary_skip_rotation(self, cred: dict[str, Any]) -> bool:
        """Return True when canary policy forbids rotating this credential.

        With ``TUSKER_CONFIG_CANARY=true``, a refresh token identical to a
        production copy (captured at rotator construction) must not be
        rotated: production also holds it and a rotation would invalidate
        the production credential. Valid, unexpired access tokens remain
        usable without rotation.
        """
        if not self._canary_mode:
            return False
        refresh = _creds_refresh_token(cred)
        return bool(refresh and refresh in self._initial_refresh_tokens)


def _is_messages_endpoint_shape_error(body: str | None) -> bool:
    """True when an upstream requires Anthropic /messages shape for this model."""
    if not body:
        return False
    lowered = body.lower()
    return "must be called via" in lowered and "/messages" in lowered


def _is_commandcode_messages_model(provider: str, model: str) -> bool:
    """CommandCode Claude-family models require the Anthropic messages API."""
    if provider.lower() != "commandcode":
        return False
    name = (model or "").lower().split("/")[-1]
    return name.startswith("claude-") or "fable" in name


def _openai_chat_to_anthropic_body(body: dict[str, Any]) -> dict[str, Any]:
    """Convert an OpenAI chat-completions body to an Anthropic messages body."""
    from tusker_gateway.tool_formats import openai_messages_to_anthropic, openai_to_anthropic_tools

    messages = body.get("messages") or []
    system_parts: list[str] = []
    non_system: list[dict[str, Any]] = []
    for message in messages:
        if not isinstance(message, dict):
            continue
        role = message.get("role")
        if role in ("system", "developer"):
            content = message.get("content")
            if isinstance(content, str) and content:
                system_parts.append(content)
            elif isinstance(content, list):
                for part in content:
                    if isinstance(part, dict) and part.get("type") == "text":
                        text = part.get("text")
                        if isinstance(text, str) and text:
                            system_parts.append(text)
            continue
        non_system.append(message)

    out: dict[str, Any] = {
        "model": body.get("model"),
        "messages": openai_messages_to_anthropic(non_system),
        "max_tokens": body.get("max_tokens") or body.get("max_completion_tokens") or 4096,
    }
    if system_parts:
        out["system"] = "\n\n".join(system_parts)
    for key in ("temperature", "top_p", "top_k", "stop", "metadata"):
        if body.get(key) is not None:
            out[key] = body[key]
    if body.get("stream"):
        out["stream"] = True
    tools = body.get("tools")
    if tools:
        out["tools"] = openai_to_anthropic_tools(tools)
        tool_choice = body.get("tool_choice")
        if tool_choice == "auto":
            out["tool_choice"] = {"type": "auto"}
        elif tool_choice in ("required", "any"):
            out["tool_choice"] = {"type": "any"}
        elif tool_choice == "none":
            out.pop("tools", None)
        elif isinstance(tool_choice, dict):
            fn = (tool_choice.get("function") or {}).get("name")
            if fn:
                out["tool_choice"] = {"type": "tool", "name": fn}
    return out


def _anthropic_response_to_openai_chat(result: dict[str, Any], model: str) -> dict[str, Any]:
    """Convert an Anthropic messages response to an OpenAI chat completion."""
    content_blocks = result.get("content") or []
    text_parts: list[str] = []
    tool_calls: list[dict[str, Any]] = []
    for block in content_blocks:
        if not isinstance(block, dict):
            continue
        btype = block.get("type")
        if btype == "text":
            text_parts.append(block.get("text") or "")
        elif btype == "tool_use":
            tool_calls.append(
                {
                    "id": str(block.get("id") or f"call_{int(time.time()*1000)}"),
                    "type": "function",
                    "function": {
                        "name": str(block.get("name") or ""),
                        "arguments": json.dumps(block.get("input") or {}, ensure_ascii=False),
                    },
                }
            )
    message: dict[str, Any] = {"role": "assistant", "content": "".join(text_parts) or None}
    if tool_calls:
        message["tool_calls"] = tool_calls
        if message["content"] is None:
            message["content"] = None
    stop = result.get("stop_reason")
    finish = "tool_calls" if tool_calls else ("length" if stop == "max_tokens" else "stop")
    usage = result.get("usage") or {}
    prompt = int(usage.get("input_tokens", 0) or 0)
    completion = int(usage.get("output_tokens", 0) or 0)
    return {
        "id": result.get("id") or f"chatcmpl-{int(time.time() * 1000)}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": model,
        "choices": [{"index": 0, "message": message, "finish_reason": finish}],
        "usage": {
            "prompt_tokens": prompt,
            "completion_tokens": completion,
            "total_tokens": prompt + completion,
        },
    }


def _chat_content_to_responses(content: Any) -> str | list[dict[str, Any]]:
    """Convert OpenAI chat content into Responses API input content."""
    if isinstance(content, str):
        return content
    if content is None:
        return ""
    if not isinstance(content, list):
        raise ProviderError("Message content must be a string or content array")

    converted: list[dict[str, Any]] = []
    for index, block in enumerate(content):
        if not isinstance(block, dict):
            raise ProviderError(f"Message content block {index} must be an object")
        block_type = block.get("type")
        if block_type in {"text", "input_text"}:
            text = block.get("text")
            if not isinstance(text, str):
                raise ProviderError(f"Message text block {index} must contain a string text field")
            converted.append({"type": "input_text", "text": text})
        elif block_type in {"image_url", "input_image"}:
            image_url = block.get("image_url")
            if isinstance(image_url, dict):
                url = image_url.get("url")
                detail = image_url.get("detail")
            else:
                url = image_url
                detail = block.get("detail")
            if not isinstance(url, str) or not url:
                raise ProviderError(
                    f"Message image block {index} must contain a non-empty image_url"
                )
            image_block: dict[str, Any] = {"type": "input_image", "image_url": url}
            if detail is not None:
                image_block["detail"] = detail
            converted.append(image_block)
        else:
            raise ProviderError(f"Unsupported message content block type: {block_type}")
    return converted


def _responses_tool_output(content: Any) -> str:
    """Serialize a Chat Completions tool result for Responses ``output``."""
    if isinstance(content, str):
        return content
    if content is None:
        return ""
    try:
        return json.dumps(content, ensure_ascii=False)
    except (TypeError, ValueError):
        return str(content)


def _chat_messages_to_responses(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Translate a Chat Completions transcript into Responses input items.

    Chat Completions represents a tool turn as an assistant message containing
    ``tool_calls`` followed by one ``role=tool`` message per call.  The
    Responses API represents the same turn as ``function_call`` and
    ``function_call_output`` items.  Dropping either side makes every follow-up
    request look like the model's tool call was never executed, which causes
    agent clients to repeat the same tools indefinitely.
    """
    from tusker_gateway.tool_formats import normalize_tool_calls

    input_data: list[dict[str, Any]] = []
    for index, msg in enumerate(messages):
        if not isinstance(msg, dict):
            raise ProviderError(f"Message {index} must be an object")
        role = msg.get("role")

        if role == "tool":
            call_id = str(msg.get("tool_call_id") or msg.get("call_id") or "").strip()
            if not call_id:
                # There is no safe Responses representation for an orphaned
                # tool result. Failing explicitly prevents a malformed
                # transcript from looking like a valid request with missing
                # history.
                raise ProviderError(f"Message {index} is a tool result without tool_call_id")
            output_item: dict[str, Any] = {
                "type": "function_call_output",
                "call_id": call_id,
                "output": _responses_tool_output(msg.get("content")),
            }
            if msg.get("is_error") is True:
                # Responses supports a status on function-call output items;
                # retaining it prevents a failed tool execution from being
                # replayed upstream as if it succeeded.
                output_item["status"] = "failed"
            input_data.append(output_item)
            continue

        if role not in {"system", "developer", "user", "assistant"}:
            raise ProviderError(f"Message {index} has unsupported role: {role!r}")

        content = _chat_content_to_responses(msg.get("content"))
        input_role = "developer" if role == "developer" else role

        if input_role == "assistant":
            # An assistant tool-call message commonly has empty/null content;
            # do not manufacture a redundant empty assistant item before the
            # function_call items.
            if content not in ("", [], None):
                input_data.append({"role": input_role, "content": content})

            raw_calls = msg.get("tool_calls")
            if raw_calls is None and msg.get("function_call") is not None:
                raw_calls = [msg["function_call"]]
            for call in normalize_tool_calls(raw_calls):
                function = call["function"]
                input_data.append(
                    {
                        "type": "function_call",
                        "call_id": call["id"],
                        "name": function["name"],
                        "arguments": function["arguments"],
                    }
                )
            continue

        if isinstance(content, str):
            content = [{"type": "input_text", "text": content}]
        input_data.append({"role": input_role, "content": content})

    return input_data


def _responses_text(content: str | list[dict[str, Any]]) -> str:
    if isinstance(content, str):
        return content
    return "\n".join(block["text"] for block in content if block.get("type") == "input_text")


def _responses_tool_choice(tool_choice: Any) -> Any:
    """Translate a Chat Completions tool choice to Responses API shape."""
    if not isinstance(tool_choice, dict):
        return tool_choice
    function = tool_choice.get("function")
    if (
        tool_choice.get("type") == "function"
        and isinstance(function, dict)
        and isinstance(function.get("name"), str)
        and function["name"]
    ):
        return {"type": "function", "name": function["name"]}
    return tool_choice


def _chat_response_format_to_codex_text(value: Any) -> dict[str, Any] | None:
    """Translate Chat Completions ``response_format`` to Responses ``text``.

    The Codex backend is a Responses API endpoint. It rejects the Chat
    Completions ``response_format`` field, while Hindsight and other OpenAI
    clients legitimately send it for structured output. Responses carries
    the equivalent contract under ``text.format``.
    """
    if not isinstance(value, dict):
        raise ProviderError("response_format must be an object")
    kind = value.get("type")
    if kind == "text":
        return None
    if kind == "json_object":
        return {"type": "json_object"}
    if kind == "json_schema":
        schema_value = value.get("json_schema")
        if not isinstance(schema_value, dict):
            raise ProviderError("response_format.json_schema must be an object")
        schema = schema_value.get("schema")
        if not isinstance(schema, dict):
            raise ProviderError("response_format.json_schema.schema must be an object")
        name = schema_value.get("name") or "response"
        if not isinstance(name, str) or not name.strip():
            raise ProviderError("response_format.json_schema.name must be a non-empty string")
        strict = schema_value.get("strict")
        return {
            "type": "json_schema",
            "name": name.strip(),
            "schema": schema,
            "strict": bool(strict) if strict is not None else False,
        }
    raise ProviderError(f"Unsupported response_format type for Codex: {kind!r}")


async def _stream_with_model_alias(
    upstream_model: str,
    alias: str,
    wrapped: AsyncIterator[bytes],
    *,
    match_any: bool = False,
) -> AsyncIterator[bytes]:
    """Rewrite only model metadata, buffering fragmented SSE events.

    By default only chunks whose ``model`` equals ``upstream_model`` are
    rewritten, preserving provider-specific alias translation. When
    ``match_any`` is true, every chunk carrying a string model is rewritten
    to ``alias`` - used for gateway-owned pool routes where the upstream
    model id is implementation detail.
    """
    buffer = b""
    try:
        async for chunk in wrapped:
            buffer += chunk
            while True:
                frame, remainder = split_sse_frame(buffer)
                if frame is None:
                    break
                buffer = remainder
                payload = sse_data_payload(frame)
                try:
                    data = json.loads(payload) if payload else None
                except (ValueError, UnicodeDecodeError):
                    data = None
                if (
                    isinstance(data, dict)
                    and isinstance(data.get("model"), str)
                    and (match_any or data.get("model") == upstream_model)
                ):
                    data["model"] = alias
                    fields = [
                        line
                        for line in frame.splitlines()
                        if not line.startswith(b"data:")
                    ]
                    fields.append(
                        b"data: " + json.dumps(data, ensure_ascii=False).encode()
                    )
                    frame = b"\n".join(fields)
                yield frame + b"\n\n"
        if buffer:
            yield buffer
    finally:
        await _close_wrapped_stream(wrapped)


async def _close_wrapped_stream(wrapped: AsyncIterator[bytes]) -> None:
    """Close a wrapped stream, tolerating objects without ``aclose``."""
    close = getattr(wrapped, "aclose", None)
    if close is not None:
        try:
            await close()
        except Exception:
            logger.debug("failed to close wrapped provider stream", exc_info=True)


class _LeaseGuardedStream:
    """Async iterator that releases a capacity lease on every close path."""

    def __init__(
        self,
        wrapped: AsyncIterator[bytes],
        lease: "CapacityLease | None",
    ) -> None:
        self._wrapped = wrapped
        self._lease = lease
        self._finalizer = _arm_lease_finalizer(lease, self)

    def __aiter__(self) -> "_LeaseGuardedStream":
        return self

    async def __anext__(self) -> bytes:
        try:
            return await self._wrapped.__anext__()
        except StopAsyncIteration:
            self._release()
            raise
        except BaseException:
            self._release()
            raise

    async def aclose(self) -> None:
        self._release()
        await _close_wrapped_stream(self._wrapped)

    def _release(self) -> None:
        self._finalizer.detach()
        if self._lease is not None:
            self._lease.release()


def _lease_released_stream(
    wrapped: AsyncIterator[bytes],
    lease: "CapacityLease | None",
) -> AsyncIterator[bytes]:
    """Return a provider stream that releases its capacity lease when it ends.

    Process-backed providers hold a CLI child process for the whole stream, so
    the in-flight slot must survive until the last frame is delivered or the
    consumer closes the stream. The guard also releases immediately when an
    unstarted stream is explicitly closed; its finalizer covers a stream that
    is simply discarded.
    """
    return _LeaseGuardedStream(wrapped, lease)


def _arm_lease_finalizer(
    lease: "CapacityLease | None",
    generator: AsyncIterator[bytes],
) -> "weakref.finalize | _NullFinalizer":
    """Arm a GC fallback that releases ``lease`` if ``generator`` is dropped."""
    if lease is None:
        return _NullFinalizer()
    try:
        return weakref.finalize(generator, lease.release)
    except TypeError:
        # Not weak-referenceable; the iterator's explicit close is the only
        # path available beyond its own provider cleanup.
        return _NullFinalizer()


class _NullFinalizer:
    """No-op stand-in used when there is no lease to guard."""

    def detach(self) -> bool:
        return False


def _guard_stream_lease(
    stream: AsyncIterator[bytes],
    lease: "CapacityLease | None",
) -> AsyncIterator[bytes]:
    """Wrap a stream so explicit close releases its capacity lease eagerly."""
    return _LeaseGuardedStream(stream, lease)


class PassthroughClient:
    """HTTP client for provider passthrough requests."""

    def __init__(
        self,
        config: dict[str, Any],
        quality_db: QualityDB,
        http_client: aiohttp.ClientSession,
        catalog_registry: Any | None = None,
        credential_rotators: dict[str, CodexTokenRotator] | None = None,
        conversation_id: str | None = None,
        caller_fingerprint: str | None = None,
    ):
        self._config = config
        self._quality = quality_db
        self._http = http_client
        self._catalog_registry = catalog_registry
        self._conversation_id = conversation_id
        self._caller_fingerprint = caller_fingerprint
        self._usage = ProviderUsageDB(
            default_provider_usage_db_path(config.get("quality_db_path", "data/quality.db"))
        )
        secrets_authoritative = bool(config.get("config_db_credentials_authoritative"))
        auth_file = config.get("auth_file")
        if not auth_file:
            import os

            auth_file = os.getenv("TUSKER_AUTH_FILE")
        if not auth_file:
            from pathlib import Path

            auth_file = str(Path.home() / ".hermes" / "auth.json")
        codex_creds = config.get("codex_credentials", [])
        if not codex_creds and not secrets_authoritative:
            # Legacy fallback: hydrate from the shared Hermes auth file.
            # In DB-authoritative credential mode the store snapshot is the
            # only credential source — never resurrect deleted keys from the
            # disk file.
            try:
                from tusker_gateway.copilot_enroll import load_auth_file

                codex_creds = load_auth_file(auth_file)
            except Exception:
                codex_creds = []
        # DB-authoritative credentials must never resurrect deleted keys from
        # the disk file, and must never write refreshed tokens back over it.
        if secrets_authoritative:
            auth_file = None
        persist_callback = config.get("_persist_credentials")
        if persist_callback is not None and not callable(persist_callback):
            persist_callback = None
        load_callback = config.get("_load_oauth_credentials")
        if load_callback is not None and not callable(load_callback):
            load_callback = None
        # process-wide. Reuse the rotators assembled during app startup when
        # available; otherwise retain the standalone/test fallback below.
        self._credential_rotators: dict[str, CodexTokenRotator] = {}
        configured_pools = config.get("credential_pools")
        self._credential_pools_configured = isinstance(configured_pools, dict)
        if isinstance(credential_rotators, dict):
            self._credential_rotators = credential_rotators
            self._codex_rotator = self._credential_rotators.get("openai-codex")
            if self._codex_rotator is None:
                self._codex_rotator = CodexTokenRotator(
                    codex_creds,
                    auth_file=auth_file,
                    http_client=http_client,
                    provider="openai-codex",
                    persist_credentials=persist_callback,
                    load_credentials=load_callback,
                    secrets_authoritative=secrets_authoritative,
                )
                self._credential_rotators["openai-codex"] = self._codex_rotator
            return

        if isinstance(configured_pools, dict):
            for provider_name, credentials in configured_pools.items():
                if not isinstance(credentials, list):
                    continue
                provider_key = str(provider_name).lower()
                # Environment-provided provider pools are authoritative and
                # should not be written back over the shared auth.json file.
                # Codex keeps persistence because its legacy pool is stored
                # there and the rotator refreshes it in place.
                pool_auth_file = auth_file if provider_key == "openai-codex" else None
                self._credential_rotators[provider_key] = CodexTokenRotator(
                    [credential for credential in credentials if isinstance(credential, dict)],
                    auth_file=pool_auth_file,
                    http_client=http_client,
                    provider=provider_key,
                    persist_credentials=persist_callback,
                    load_credentials=load_callback,
                    secrets_authoritative=secrets_authoritative,
                )

        self._codex_rotator = self._credential_rotators.get("openai-codex")
        if self._codex_rotator is None:
            self._codex_rotator = CodexTokenRotator(
                codex_creds,
                auth_file=auth_file,
                http_client=http_client,
                provider="openai-codex",
                persist_credentials=persist_callback,
                load_credentials=load_callback,
                secrets_authoritative=secrets_authoritative,
            )


    def _alias_for_upstream(self, provider: str, upstream_model: str) -> str | None:
        """Return the client-facing alias for a given upstream model, if one exists."""
        try:
            from tusker_gateway.config import _load_providers

            registry = _load_providers()
            pc = registry.get(provider)
            if pc and pc.model_aliases:
                for alias, upstream in pc.model_aliases.items():
                    if upstream == upstream_model:
                        return alias
        except Exception:
            pass
        return None

    def _record_usage(
        self,
        provider: str,
        model: str,
        *,
        success: bool,
        capacity_rejected: bool = False,
        result: dict[str, Any] | None = None,
        group: str | None = None,
        conversation_id: str | None = None,
        caller_fingerprint: str | None = None,
    ) -> None:
        """Persist bounded provider usage counters; never affect a request."""
        try:
            usage = result.get("usage") if isinstance(result, dict) else None
            usage = usage if isinstance(usage, dict) else {}
            prompt_tokens = int(usage.get("prompt_tokens") or usage.get("input_tokens") or 0)
            completion_tokens = int(
                usage.get("completion_tokens") or usage.get("output_tokens") or 0
            )
            self._usage.record(
                provider=provider,
                model=model,
                group=group or capacity_group_for_route(provider, model),
                success=success,
                capacity_rejected=capacity_rejected,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                session_id=conversation_id or self._conversation_id,
                caller_fingerprint=caller_fingerprint or self._caller_fingerprint,
            )
        except Exception:
            logger.debug(
                "provider usage record failed provider=%s model=%s",
                provider,
                model,
                exc_info=True,
            )

    async def _reserve_capacity(
        self,
        provider: str,
        model: str,
    ) -> tuple[str | None, CapacityLease | None]:
        """Reserve a local slot for this request.

        Groups with a configured queue depth wait in arrival order for a slot;
        every other group keeps the original fail-fast behaviour. The wait is
        bounded inside the controller, so a saturated backend that never frees
        a slot still yields to the next pool candidate.
        """
        group = capacity_group_for_route(provider, model)
        if group is None:
            return None, None
        tracker = global_tracker()
        if tracker.is_group_cooldown(group):
            error = ProviderCapacityError(
                group=group,
                capacity_rejected=True,
            )
            self._record_usage(
                provider,
                model,
                success=False,
                capacity_rejected=True,
                group=group,
            )
            await self._record_quality(provider, model, False, 0.0)
            raise error
        queue_started = time.monotonic()
        lease = await capacity_controller().acquire_queued(group)
        if lease is None:
            # This is a local admission decision, not an upstream request.
            # Quarantine the group briefly so pool fallback moves directly to
            # another provider instead of trying every sibling Nvidia model.
            busy_window = capacity_busy_cooldown_seconds()
            tracker.cooldown_group(group, busy_window)
            # The caller paid the whole queue wait for nothing. Feed that to
            # the quality score so a route that keeps saturating sinks below
            # healthy candidates instead of being retried first every time.
            await self._record_quality(
                provider,
                model,
                False,
                (time.monotonic() - queue_started) * 1000,
            )
            error = ProviderCapacityError(
                group=group,
                capacity_rejected=True,
            )
            self._record_usage(
                provider,
                model,
                success=False,
                capacity_rejected=True,
                group=group,
            )
            raise error
        return group, lease

    @staticmethod
    def _release_capacity(lease: CapacityLease | None) -> None:
        if lease is not None:
            lease.release()

    def _rotator_for(self, provider: str) -> CodexTokenRotator | None:
        """Return the provider-specific credential rotator when configured."""
        provider_key = provider.lower()
        rotators = getattr(self, "_credential_rotators", {})
        if provider_key in rotators:
            return rotators[provider_key]
        # Once the caller supplies a pool map, an absent provider is an
        # intentional empty pool. Falling back to Codex here would recreate
        # the cross-provider credential leak this map is meant to prevent.
        if getattr(self, "_credential_pools_configured", False):
            return None
        return getattr(self, "_codex_rotator", None)

    async def _record_stream_failure(
        self,
        provider: str,
        model: str,
        exc: BaseException,
        started: float,
    ) -> None:
        """Record a stream setup failure and cool down the bad candidate.

        A rate-limit response is an availability signal about the provider
        account, not evidence about the model, so it is recorded in the usage
        ledger and the cooldown tracker only. Every other failure still
        lowers the learned quality score.
        """
        latency_ms = (time.monotonic() - started) * 1000
        if not _is_rate_limit_failure(exc):
            await self._record_quality(provider, model, False, latency_ms)
        body = getattr(exc, "upstream_body", None) or str(exc)
        capacity_group = _quarantine_capacity_failure(self._config, provider, model, exc)
        self._record_usage(
            provider,
            model,
            success=False,
            group=capacity_group,
        )

        status = getattr(exc, "upstream_status", None)
        if status in (404, 410) or (
            status == 400
            and is_model_unavailable_error(str(getattr(exc, "upstream_body", "") or ""))
        ):
            from tusker_gateway.cooldown import mark_permanently_failed

            mark_permanently_failed(provider, model)
            _persist_permanent_failure(self._config, provider, model)

        seconds = _upstream_failure_cooldown_seconds(exc)
        if seconds is not None:
            tracker = global_tracker()
            tracker.cooldown(provider, model, seconds)
            _persist_cooldown(self._config, provider, model, seconds)
            if tracker.record_failure(provider):
                provider_seconds = 300.0
                # A model-scoped provider publishes per-model limits, so one
                # model's quota exhaustion must not quarantine its siblings
                # (e.g. Command Code's free routes while one paid route is
                # cooled). Only a provider-wide sentinel keeps the whole
                # provider out.
                if provider.lower() not in MODEL_SCOPED_COOLDOWN_PROVIDERS:
                    tracker.cooldown(provider, "", provider_seconds)
                    _persist_cooldown(self._config, provider, "", provider_seconds)

        logger.warning(
            "provider stream setup failed provider=%s model=%s status=%s cooldown=%s body=%s",
            provider,
            model,
            getattr(exc, "upstream_status", None),
            f"{seconds:.0f}s" if seconds is not None else "none",
            _safe_upstream_body(body),
        )

    async def chat(
        self,
        provider: str,
        model: str,
        messages: list[dict[str, Any]],
        *,
        stream: bool = False,
        api_key: str | None = None,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: Any | None = None,
        extra_headers: dict[str, str] | None = None,
        extra_body: dict[str, Any] | None = None,
        conversation_id: str | None = None,
        caller_fingerprint: str | None = None,
        upstream_gateway: str | None = None,
        rtk_compress: bool = True,
        metrics_registry: Any | None = None,
        request_id: str | None = None,
        pool: str | None = None,
    ) -> dict[str, Any] | AsyncIterator[bytes]:
        """Make a passthrough chat completions call to the provider."""
        logger.info("passthrough %s/%s stream=%s", provider, model, stream)

        # Optional RTK compression: trims verbose tool_result content (git
        # diffs, ls dumps, test runner output) before dispatch. Default ON
        # when the global RTK flag is set; pass rtk_compress=False to skip.
        if rtk_compress and messages:
            from tusker_gateway.rtk import compress_tool_results, is_enabled as rtk_enabled

            if rtk_enabled():
                messages = compress_tool_results(messages, metrics=metrics_registry)

        # Process-backed providers use the same OpenAI response contract as
        # HTTP transports. Keeping this dispatch at the client boundary means
        # every result still passes through endpoint-level validation/audit.
        # Each request runs a CLI child process inside this container, so it is
        # admitted through the shared capacity controller: an uncapped burst of
        # concurrent clients exhausts the pod memory limit and the kernel
        # OOM-kills the gateway, taking every other pool down with it.
        from tusker_gateway.provider_adapters import provider_adapters
        from tusker_gateway.stream_diagnostics import remember_upstream_request

        adapter = provider_adapters.get(provider)
        if adapter is not None:
            # Process adapters build their own provider prompt, so record the
            # logical request the gateway was asked to serve.
            remember_upstream_request(
                request_id=request_id,
                provider=provider,
                model=model,
                pool=pool,
                stream=stream,
                source="process_adapter_reconstructed",
                payload=json.dumps(
                    {
                        "provider": provider,
                        "model": model,
                        "stream": stream,
                        "tools": tools,
                        "messages": messages,
                    },
                    ensure_ascii=False,
                ).encode("utf-8"),
            )
            _, capacity_lease = await self._reserve_capacity(provider, model)
            try:
                result = await adapter.chat(
                    provider=provider,
                    model=model,
                    messages=messages,
                    stream=stream,
                    tools=tools,
                    tool_choice=tool_choice,
                )
            except BaseException:
                self._release_capacity(capacity_lease)
                raise
            if hasattr(result, "__aiter__"):
                return _lease_released_stream(result, capacity_lease)
            self._release_capacity(capacity_lease)
            return result

        # Resolve the endpoint up front so the dispatch can decide between
        # the standard chat-completions passthrough and the openai-codex
        # Responses API adapter.
        if upstream_gateway:
            endpoint = {
                "base_url": upstream_gateway.rstrip("/"),
                "chat_path": "/v1/chat/completions",
                "auth_type": "bearer",
            }
        else:
            # Runtime config overrides (from PROVIDER_REGISTRY_JSON) take
            # precedence over the built-in DEFAULT_PROVIDER_REGISTRY.
            endpoint = _configured_endpoint(self._config, provider)
            if endpoint is None:
                endpoint = PROVIDER_ENDPOINTS.get(provider)
            if not endpoint:
                raise ProviderError(f"Unknown provider: {provider}")

        # Determine whether this model must go through the Responses API
        # adapter (rather than the plain chat-completions passthrough).
        #
        # Precedence:
        #   1. The endpoint's chat_path is already "/responses"
        #      (openai-codex, or a test patch pointing a provider at
        #      the Responses adapter).
        #   2. The catalog says the model's supported_endpoints include
        #      "/responses". GitHub Copilot serves its GPT-5.x codex-
        #      family models (gpt-5.6-luna, gpt-5.5, ...) via the
        #      Responses API even though the provider's default chat
        #      path is /chat/completions; the catalog is the source of
        #      truth for which endpoint a model accepts.
        use_responses = endpoint.get("chat_path", "").endswith("/responses")
        # Command Code lists /responses for most models, but its ZDR header is
        # only applied on the chat-completions path (_build_request) and the
        # Codex adapter mislabels responses; keep it on /chat/completions.
        if (
            not use_responses
            and self._catalog_registry is not None
            and provider.lower() != "commandcode"
        ):
            entries = self._catalog_registry.entries_for(provider)
            if entries:
                for entry in entries:
                    if entry.model == model and "/responses" in entry.raw.get(
                        "supported_endpoints", []
                    ):
                        use_responses = True
                        # Copilot models expose "/responses" but not
                        # "/chat/completions"; override the path so the
                        # base_url is preserved and the adapter posts to
                        # the Responses endpoint.
                        endpoint = {
                            **endpoint,
                            "chat_path": "/responses",
                        }
                        break

        if use_responses:
            return await self._chat_codex(
                provider,
                model,
                messages,
                stream=stream,
                api_key=api_key,
                tools=tools,
                tool_choice=tool_choice,
                extra_headers=extra_headers,
                pool=pool,
                extra_body=extra_body,
                endpoint=endpoint,
                request_id=request_id,
            )

        if _is_commandcode_messages_model(provider, model):
            return await self._chat_commandcode_anthropic_messages(
                provider=provider,
                model=model,
                messages=messages,
                stream=stream,
                api_key=api_key,
                tools=tools,
                tool_choice=tool_choice,
                extra_headers=extra_headers,
                extra_body=extra_body,
                endpoint=endpoint,
                request_id=request_id,
                pool=pool,
            )

        base_url = endpoint["base_url"]
        path = endpoint["chat_path"]
        url = f"{base_url}{path}"
        provider_config = (self._config.get("providers") or {}).get(provider)
        aliases = (
            provider_config.get("model_aliases", {})
            if isinstance(provider_config, dict)
            else getattr(provider_config, "model_aliases", {})
        )
        upstream_model = model if upstream_gateway else aliases.get(model, model)
        headers, body = await self._build_request(
            provider,
            upstream_model,
            messages,
            stream=stream,
            api_key=(self._config["api_keys"][0] if upstream_gateway else api_key),
            tools=tools,
            tool_choice=tool_choice,
            extra_headers=extra_headers,
            extra_body=extra_body,
            conversation_id=conversation_id,
            pool=pool,
            endpoint=endpoint,
        )

        # Exactly what aiohttp serializes for ``json=body``; held only until the
        # turn resolves so a rejected turn can be audited byte-for-byte.
        remember_upstream_request(
            request_id=request_id,
            provider=provider,
            model=model,
            pool=pool,
            stream=stream,
            source="chat_completions",
            payload=json.dumps(body).encode("utf-8"),
        )

        capacity_group, capacity_lease = await self._reserve_capacity(provider, model)
        start = time.monotonic()
        if stream:
            try:
                resp = await self._http.request(
                    "POST",
                    url,
                    headers=headers,
                    json=body,
                    timeout=aiohttp.ClientTimeout(
                        # No hard wall-clock cap. The per-chunk idle window
                        # (sock_read) below is the only upstream timeout for
                        # streams — a provider streaming content never hits
                        # it unless it goes silent. It derives from the
                        # route's configured attempt budget so it cannot
                        # pre-empt it (see `_upstream_idle_secs`).
                        total=None,
                        # Cap the *gap* between SSE bytes. If the provider goes
                        # silent for this long, aiohttp raises a clean
                        # asyncio.TimeoutError instead of letting the socket
                        # hang. Per-chunk reset applies naturally since
                        # sock_read is an idle timeout.
                        sock_read=_upstream_idle_secs(provider, model),
                    ),
                )
            except Exception as exc:
                self._release_capacity(capacity_lease)
                await self._record_stream_failure(provider, model, exc, start)
                raise
            try:
                await self._check_response(
                    resp, provider=provider, model=model, request_id=request_id, pool=pool
                )
                prefetched_chunks, upstream_iterator = await self._prefetch_stream(
                    resp,
                    provider=provider,
                    model=model,
                )
            except RateLimitError as exc:
                from tusker_gateway.cooldown import _cooldown_seconds_for_429

                tracker = global_tracker()
                body_text = exc.body or "429 rate limit"
                seconds = _cooldown_seconds_for_429(
                    {"body": body_text, "headers": dict(resp.headers)}
                )
                logger.warning("429 from %s/%s, cooldown=%.0fs", provider, model, seconds)
                tracker.cooldown(provider, model, seconds)
                self._record_usage(
                    provider,
                    model,
                    success=False,
                    group=capacity_group,
                )
                self._release_capacity(capacity_lease)
                resp.release()
                try:
                    from tusker_gateway.persistent_cooldown import PersistentCooldownStore
                    from pathlib import Path

                    db_path = (
                        Path(self._config.get("quality_db_path", "data/quality.db")).parent
                        / "cooldowns.db"
                    )
                    store = PersistentCooldownStore(db_path=db_path)
                    store.record(provider, model, seconds)
                except Exception:
                    pass
                raise
            except Exception as exc:
                await self._record_stream_failure(provider, model, exc, start)
                self._release_capacity(capacity_lease)
                resp.release()
                raise
            stream_iter = self._stream_events(
                resp,
                provider=provider,
                model=model,
                initial_chunks=prefetched_chunks,
                stream_iterator=upstream_iterator,
                capacity_lease=capacity_lease,
                capacity_group=capacity_group,
                started=start,
                chunk_budget_secs=_stream_total_budget(provider=provider),
            )
            stream_iter = _guard_stream_lease(stream_iter, capacity_lease)
            if upstream_model != model:
                return _stream_with_model_alias(upstream_model, model, stream_iter)
            return stream_iter
        try:
            async with self._http.request(
                "POST",
                url,
                headers=headers,
                json=body,
                # Non-streaming routes wait for the whole completion, so the
                # wall-clock total is the only upstream timeout. It must come
                # from the route's configured attempt budget: a flat 120s
                # pre-empted the 240s budget local-llm/mlx-mac carry for cold
                # model loads (2026-10-21, local-llm/qwen3-vl:8b died at
                # 120.4s while the same request took ~1s warm upstream).
                timeout=aiohttp.ClientTimeout(
                    total=_non_stream_total_secs(provider, model)
                ),
            ) as resp:
                await self._check_response(
                    resp,
                    provider=provider,
                    model=model,
                    request_id=request_id,
                    pool=pool,
                    request_payload=json.dumps(body).encode("utf-8"),
                )
                result = await resp.json()
                if provider.lower() == "google":
                    # Store the native tool_call shape before generic response
                    # normalization, which otherwise may discard provider
                    # extensions such as ``extra_content.google``.
                    _gemini_cache().extract_and_store(result)
                from tusker_gateway.tool_formats import normalize_response_tool_calls

                result = normalize_response_tool_calls(
                    result,
                    source=f"{provider}/{model}",
                    allowed_tool_names=tool_names(tools),
                )
                if provider.lower() == "google":
                    # The normalized object still carries provider extensions;
                    # retain this second scan for adapters that add calls.
                    _gemini_cache().extract_and_store(result)
                self._record_usage(
                    provider,
                    model,
                    success=True,
                    result=result,
                    group=capacity_group,
                )
                latency_ms = (time.monotonic() - start) * 1000
                await self._record_quality(provider, model, True, latency_ms)
                logger.debug("quality recorded %s/%s success=True", provider, model)
                global_tracker().clear_failures(provider)
                if model != upstream_model and result.get("model") == upstream_model:
                    result["model"] = model
                return result
        except RateLimitError as exc:
            from tusker_gateway.cooldown import _cooldown_seconds_for_429

            tracker = global_tracker()
            body_text = exc.body or "429 rate limit"
            seconds = _cooldown_seconds_for_429({"body": body_text, "headers": exc.headers})
            logger.warning("429 from %s/%s, cooldown=%.0fs", provider, model, seconds)
            tracker.cooldown(provider, model, seconds)
            self._record_usage(
                provider,
                model,
                success=False,
                group=capacity_group,
            )
            try:
                from tusker_gateway.persistent_cooldown import PersistentCooldownStore
                from pathlib import Path

                db_path = (
                    Path(self._config.get("quality_db_path", "data/quality.db")).parent
                    / "cooldowns.db"
                )
                store = PersistentCooldownStore(db_path=db_path)
                store.record(provider, model, seconds)
            except Exception:
                pass
            raise
        except Exception as exc:
            latency_ms = (time.monotonic() - start) * 1000
            if not _is_rate_limit_failure(exc):
                await self._record_quality(provider, model, False, latency_ms)
            _quarantine_capacity_failure(self._config, provider, model, exc)
            self._record_usage(
                provider,
                model,
                success=False,
                group=capacity_group,
            )
            logger.debug("quality recorded %s/%s success=False", provider, model)
            tracker = global_tracker()
            if tracker.record_failure(provider):
                # A model-scoped provider publishes per-model limits, so one
                # model's quota exhaustion must not quarantine its siblings.
                if provider.lower() not in MODEL_SCOPED_COOLDOWN_PROVIDERS:
                    tracker.cooldown(provider, "", 300.0)  # Provider-level cooldown
                    try:
                        from tusker_gateway.persistent_cooldown import PersistentCooldownStore
                        from pathlib import Path

                        db_path = (
                            Path(self._config.get("quality_db_path", "data/quality.db")).parent
                            / "cooldowns.db"
                        )
                        store = PersistentCooldownStore(db_path=db_path)
                        store.record_provider(provider, 300.0)
                    except Exception:
                        pass

            # Model unavailable: exclude from rotation until explicitly cleared.
            status_code = getattr(exc, "upstream_status", None)
            if status_code in (404, 410) or (
                status_code == 400
                and is_model_unavailable_error(str(getattr(exc, "upstream_body", "") or ""))
            ):
                from tusker_gateway.cooldown import mark_permanently_failed

                mark_permanently_failed(provider, model)
                _persist_permanent_failure(self._config, provider, model)
            logger.warning("provider error %s/%s: %s", provider, model, exc)
            if isinstance(exc, ProviderError):
                raise
            raise ProviderError(str(exc)) from exc
        finally:
            self._release_capacity(capacity_lease)

    async def _prefetch_stream(
        self,
        resp: aiohttp.ClientResponse,
        *,
        provider: str,
        model: str,
    ) -> tuple[list[bytes], AsyncIterator[bytes]]:
        """Read enough of an upstream stream to catch an immediate error.

        The consumed bytes and the same iterator are returned so successful
        streams are byte-for-byte preserved. The bounded prefetch prevents a
        malformed provider response without SSE separators from buffering an
        unbounded amount of data.
        """
        upstream_iterator = resp.content.iter_any().__aiter__()
        prefetched: list[bytes] = []
        pending = bytearray()
        reached_eof = False
        prefetched_bytes = 0
        event_count = 0

        # Role-only and metadata events are common before the first token.
        # Keep reading through those events so a proxy cannot hide an
        # immediate provider error behind an otherwise successful HTTP 200.
        while (
            event_count < _UPSTREAM_PREFETCH_MAX_EVENTS
            and prefetched_bytes < _UPSTREAM_PREFETCH_MAX_BYTES
        ):
            frame, remainder = split_sse_frame(pending)
            while frame is None and prefetched_bytes < _UPSTREAM_PREFETCH_MAX_BYTES:
                try:
                    chunk = await upstream_iterator.__anext__()
                except StopAsyncIteration:
                    reached_eof = True
                    break
                if not chunk:
                    continue
                # RemoteCLIAdapter yields decoded str lines; HTTP adapters
                # yield bytes. The prefetch buffer is a bytearray, so a str
                # chunk would raise "expected iterable of integers" and kill
                # every CLI-worker stream when turn capture is on.
                if isinstance(chunk, str):
                    chunk = chunk.encode("utf-8", errors="replace")
                prefetched.append(chunk)
                prefetched_bytes += len(chunk)
                pending.extend(chunk)
                frame, remainder = split_sse_frame(pending)

            if frame is None:
                if reached_eof or prefetched_bytes >= _UPSTREAM_PREFETCH_MAX_BYTES:
                    frame = bytes(pending)
                    pending.clear()
                    error = _stream_error_from_frame(
                        frame,
                        provider=provider,
                        model=model,
                    )
                    if error is not None:
                        raise error
                break

            pending = bytearray(remainder)
            event_count += 1
            error = _stream_error_from_frame(
                frame,
                provider=provider,
                model=model,
            )
            if error is not None:
                raise error
            if _stream_frame_is_ready(frame):
                break

        return prefetched, upstream_iterator

    async def _chat_commandcode_anthropic_messages(
        self,
        *,
        provider: str,
        model: str,
        messages: list[dict[str, Any]],
        stream: bool,
        api_key: str | None,
        tools: list[dict[str, Any]] | None,
        tool_choice: Any,
        extra_headers: dict[str, str] | None,
        extra_body: dict[str, Any] | None,
        endpoint: dict[str, Any],
        request_id: str | None,
        pool: str | None,
    ):
        """Route CommandCode Claude models through the Anthropic messages API."""
        from tusker_gateway.stream_diagnostics import remember_upstream_request

        base_url = endpoint["base_url"]
        url = f"{base_url}/messages"
        provider_config = (self._config.get("providers") or {}).get(provider)
        aliases = (
            provider_config.get("model_aliases", {})
            if isinstance(provider_config, dict)
            else getattr(provider_config, "model_aliases", {})
        )
        upstream_model = aliases.get(model, model)
        body: dict[str, Any] = {
            "model": upstream_model,
            "messages": list(messages or []),
            "stream": False,  # use non-stream and synthesize if needed
        }
        if tools:
            body["tools"] = tools
        if tool_choice is not None:
            body["tool_choice"] = tool_choice
        if extra_body:
            body.update(extra_body)
        body = _openai_chat_to_anthropic_body(body)

        headers = {"Content-Type": "application/json", "anthropic-version": "2023-06-01"}
        key = api_key or (self._config.get("provider_api_keys") or {}).get(provider)
        if key:
            headers["Authorization"] = f"Bearer {key}"
        if extra_headers:
            headers.update(extra_headers)

        remember_upstream_request(
            request_id=request_id,
            provider=provider,
            model=model,
            pool=pool,
            stream=stream,
            source="chat_completions",
            payload=json.dumps(body).encode("utf-8"),
        )

        timeout = aiohttp.ClientTimeout(total=_non_stream_total_secs(provider, model))
        async with self._http.request("POST", url, headers=headers, json=body, timeout=timeout) as resp:
            await self._check_response(
                resp,
                provider=provider,
                model=model,
                request_id=request_id,
                pool=pool,
                request_payload=json.dumps(body).encode("utf-8"),
            )
            result = _anthropic_response_to_openai_chat(await resp.json(), model)

        from tusker_gateway.tool_formats import normalize_response_tool_calls

        result = normalize_response_tool_calls(
            result,
            source=f"{provider}/{model}",
            allowed_tool_names=tool_names(tools),
        )

        if not stream:
            return result

        async def _synthetic():
            choice = (result.get("choices") or [{}])[0]
            message = choice.get("message") or {}
            content = message.get("content")
            tool_calls = message.get("tool_calls")
            base = {
                "id": result.get("id"),
                "object": "chat.completion.chunk",
                "created": result.get("created"),
                "model": result.get("model"),
            }
            yield f"data: {json.dumps({**base, 'choices':[{'index':0,'delta':{'role':'assistant'},'finish_reason':None}]}, ensure_ascii=False)}\n\n".encode()
            if isinstance(content, str) and content:
                yield f"data: {json.dumps({**base, 'choices':[{'index':0,'delta':{'content':content},'finish_reason':None}]}, ensure_ascii=False)}\n\n".encode()
            if isinstance(tool_calls, list):
                for i, tc in enumerate(tool_calls):
                    fn = (tc.get("function") or {})
                    delta_tc = {"index": i, "id": tc.get("id"), "type": "function", "function": {"name": fn.get("name", ""), "arguments": fn.get("arguments", "")}}
                    yield f"data: {json.dumps({**base, 'choices':[{'index':0,'delta':{'tool_calls':[delta_tc]},'finish_reason':None}]}, ensure_ascii=False)}\n\n".encode()
            finish = choice.get("finish_reason") or "stop"
            yield f"data: {json.dumps({**base, 'choices':[{'index':0,'delta':{},'finish_reason':finish}]}, ensure_ascii=False)}\n\n".encode()
            yield b"data: [DONE]\n\n"

        return _synthetic()

    async def _build_request(
        self,
        provider: str,
        model: str,
        messages: list[dict[str, Any]],
        *,
        stream: bool,
        api_key: str | None,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: Any | None = None,
        extra_headers: dict[str, str] | None,
        extra_body: dict[str, Any] | None,
        conversation_id: str | None = None,
        pool: str | None = None,
        endpoint: dict[str, Any],
    ) -> tuple[dict[str, str], dict[str, Any]]:
        from tusker_gateway.auth_strategies import get_auth_strategy
        from tusker_gateway.models import ProviderConfig
        from tusker_gateway.tool_formats import normalize_tools

        endpoint_model = ProviderConfig.from_raw(endpoint)
        strategy = get_auth_strategy(
            endpoint_model.auth_type,
            self._rotator_for(provider),
        )
        headers: dict[str, str] = {
            "Content-Type": "application/json",
            **(extra_headers or {}),
        }
        headers.update(
            await strategy.headers(self._config, provider, model, api_key, endpoint_model)
        )
        if provider.lower() == "commandcode" and pool == "privacy":
            headers["x-cmd-zdr"] = "1"
        if provider.lower() == _MUSE_SUBSCRIPTION_PROVIDER:
            headers.update(
                _muse_subscription_headers(messages, conversation_id=conversation_id)
            )
        if provider.lower() in {
            "github-copilot",
            "github-copilot-enterprise",
        } and _messages_contain_image_input(messages):
            # The model slug is not a reliable vision signal (for example,
            # provider aliases and newly-added multimodal models often have
            # text-looking names). Tell Copilot from the actual request
            # content so image recognition is negotiated correctly.
            headers["Copilot-Vision-Request"] = "true"
        if provider.lower() in _OPENCODE_SESSION_PROVIDERS:
            explicit_header = next(
                (
                    value
                    for key, value in headers.items()
                    if key.lower() == _OPENCODE_SESSION_HEADER
                ),
                None,
            )
            session_id = (
                _sanitize_opencode_session_id(explicit_header)
                or _sanitize_opencode_session_id(conversation_id)
                or _stable_opencode_session_id(messages)
            )
            # Normalize the spelling and remove a differently-cased duplicate
            # supplied by a caller so aiohttp emits exactly one header.
            for key in tuple(headers):
                if key != _OPENCODE_SESSION_HEADER and key.lower() == _OPENCODE_SESSION_HEADER:
                    del headers[key]
            headers[_OPENCODE_SESSION_HEADER] = session_id
        body: dict[str, Any] = {
            "model": model,
            "messages": _fold_developer_role(messages, provider),
            "stream": stream,
        }
        if tools:
            body["tools"] = normalize_tools(tools)
            if tool_choice is not None:
                body["tool_choice"] = tool_choice
        if extra_body:
            body.update(extra_body)
        if provider.lower() == "google":
            # Gemini's OpenAI compatibility endpoint rejects the `store` field
            # even when explicitly disabled; drop it so valid requests succeed.
            body.pop("store", None)
            # Re-inject thought_signatures clients stripped from assistant
            # tool_calls. Gemini requires them on follow-up turns.
            _gemini_cache().inject_into_messages(body.get("messages") or [])
        # Normalize reasoning_effort for every provider: map aliases and
        # downgrade `xhigh` for backends that do not accept it (mlx-mac,
        # apim, alibaba, ...), which otherwise reject the request with
        # "invalid reasoning value: 'xhigh'".
        effort = body.get("reasoning_effort")
        if isinstance(effort, str):
            body["reasoning_effort"] = _normalize_reasoning_effort(effort, provider)
        from tusker_gateway.protocol_compat import adapt_upstream_chat
        from tusker_gateway.protocol_runtime import verified_features_for_endpoint
        adapt_upstream_chat(
            body, provider, model,
            verified_features=verified_features_for_endpoint(provider, model, endpoint),
        )
        _adapt_apim_tool_reasoning(body, provider)
        _rename_max_tokens_for_provider(body, provider)
        _strip_apim_luna_temperature(body, provider)
        _normalize_meta_tool_choice(body, provider)
        return headers, body

    async def _chat_codex(
        self,
        provider: str,
        model: str,
        messages: list[dict[str, Any]],
        *,
        stream: bool,
        api_key: str | None,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: Any | None = None,
        extra_headers: dict[str, str] | None = None,
        extra_body: dict[str, Any] | None = None,
        endpoint: dict[str, Any] | None = None,
        request_id: str | None = None,
        pool: str | None = None,
    ) -> dict[str, Any] | AsyncIterator[bytes]:
        from tusker_gateway.auth_strategies import (
            CodexAuthenticator,
            OAuthAuthenticator,
            get_auth_strategy,
        )
        from tusker_gateway.models import ProviderConfig
        from tusker_gateway.tool_formats import normalize_tools
        from tusker_gateway.stream_diagnostics import remember_upstream_request

        endpoint_raw = endpoint or PROVIDER_ENDPOINTS["openai-codex"]
        endpoint_model = ProviderConfig.from_raw(endpoint_raw)
        rotator = self._rotator_for(provider)
        # Honor the patched endpoint's auth_type (test-only override path).
        # Default to "codex" so production keeps its dedicated auth strategy.
        auth_type = endpoint_raw.get("auth_type") or endpoint_model.auth_type or "codex"
        if auth_type == "codex":
            strategy = get_auth_strategy("codex", rotator)
        elif auth_type == "oauth":
            strategy = get_auth_strategy("oauth", rotator)
        elif auth_type == "api_key":
            strategy = get_auth_strategy("api_key", getattr(self, "_codex_rotator", None))
        else:
            strategy = get_auth_strategy("bearer", getattr(self, "_codex_rotator", None))
        # CodexAuthenticator and OAuthAuthenticator prefer a static provider key
        # over the rotator, and the bearer/api_key strategies never consult it:
        # an empty pool is only fatal when the rotator is the credential source.
        rotator_is_credential_source = (
            rotator is not None
            and isinstance(strategy, (CodexAuthenticator, OAuthAuthenticator))
            and not self._config.get("provider_api_keys", {}).get(provider.lower())
        )
        # headers are built inside the retry loop below so each attempt can
        # pick a fresh credential from the rotator when the previous one
        # gets quarantined by a per-user quota 429.
        input_data = _chat_messages_to_responses(messages)
        # Codex backend requires stream=true; force it here regardless of
        # what the caller asked for (the response parser handles SSE).
        body: dict[str, Any] = {
            "model": model,
            "input": input_data,
            "stream": True,
            "store": False,
        }
        # Pull the first system/developer message into `instructions` if present.
        # Multimodal system content keeps its image in `input`; only text is
        # duplicated into instructions.
        if messages and messages[0].get("role") in {"system", "developer"}:
            sys_content = _chat_content_to_responses(messages[0].get("content"))
            sys_text = _responses_text(sys_content).strip()
            if sys_text:
                body["instructions"] = sys_text
        # Default reasoning effort: medium. Codex backend uses native chain-
        # of-thought; without this the backend may default to a non-thinking
        # variant or reject the request entirely.
        body["reasoning"] = {"effort": "medium", "summary": "auto"}
        if tools:
            response_tools: list[dict[str, Any]] = []
            for tool in normalize_tools(tools):
                function = tool["function"]
                response_tool: dict[str, Any] = {
                    "type": "function",
                    "name": function["name"],
                    "description": function.get("description", ""),
                    "parameters": function.get(
                        "parameters",
                        {"type": "object", "properties": {}},
                    ),
                }
                if "strict" in function:
                    response_tool["strict"] = function["strict"]
                response_tools.append(response_tool)
            body["tools"] = response_tools
            body["tool_choice"] = (
                _responses_tool_choice(tool_choice) if tool_choice is not None else "auto"
            )
            # Meta upstreams accept only ``auto``; required/named downgrade
            # to ``auto`` here and are re-validated against the returned
            # stream upstream.
            if _meta_upstream_route(provider, model):
                if body.get("tool_choice") == "none":
                    body.pop("tools", None)
                    body.pop("tool_choice", None)
                elif body.get("tool_choice") != "auto":
                    body["tool_choice"] = "auto"
            body["parallel_tool_calls"] = True
        if extra_body:
            # Forward everything from extra_body upstream except the
            # chat-completions-only params the Codex Responses API rejects.
            # The Codex backend for some privacy-pool models
            # (gpt-5.4-mini, gpt-5.6-luna) rejects max-tokens and
            # stream_options; it applies its own defaults when omitted,
            # so silently dropping is safer than guessing.
            mapped = dict(extra_body)
            for k in (
                "max_tokens",
                "max_completion_tokens",
                "max_output_tokens",
                # The Codex Responses backend rejects chat-completions
                # sampling controls instead of ignoring them. Responses uses
                # its model defaults for these fields.
                "temperature",
                "top_p",
                "presence_penalty",
                "frequency_penalty",
                "stop",
                "seed",
                "n",
                "logprobs",
                "top_logprobs",
                # Codex Responses streams usage via `response.completed`
                # events rather than chat-completions' stream_options;
                # some Codex model deployments reject the latter as an
                # unknown parameter.
                "stream_options",
            ):
                mapped.pop(k, None)
            # The Chat Completions response_format field maps to the
            # Responses API's text.format object. Leaving it at top level
            # makes Codex reject otherwise valid structured-output calls.
            response_format = mapped.pop("response_format", None)
            if response_format is not None:
                codex_format = _chat_response_format_to_codex_text(response_format)
                if codex_format is not None:
                    text_config = body.get("text")
                    text_config = dict(text_config) if isinstance(text_config, dict) else {}
                    text_config["format"] = codex_format
                    body["text"] = text_config
            # The Codex Responses API accepts reasoning as a nested object
            # ({effort, summary}) — not the flat chat-completions
            # `reasoning_effort` top-level field. Fold the client's value
            # into the nested object so the request isn't rejected with
            # "Unsupported parameter: reasoning_effort".
            reffort = mapped.pop("reasoning_effort", None)
            if reffort is not None:
                if not isinstance(body.get("reasoning"), dict):
                    body["reasoning"] = {}
                body["reasoning"]["effort"] = _normalize_reasoning_effort(reffort, provider)
            reasoning_override = mapped.pop("reasoning", None)
            if isinstance(reasoning_override, dict):
                if not isinstance(body.get("reasoning"), dict):
                    body["reasoning"] = {}
                body["reasoning"].update(reasoning_override)
            elif reasoning_override is not None:
                mapped["reasoning"] = reasoning_override
            body.update(mapped)
            # Callers may already provide a Responses-shaped reasoning object
            # through extra_body. Normalize that form too; otherwise a
            # nested ``effort: minimal`` would bypass the flat-field fix.
            reasoning = body.get("reasoning")
            if isinstance(reasoning, dict):
                reasoning.setdefault("summary", "auto")
                if "effort" in reasoning:
                    reasoning["effort"] = _normalize_reasoning_effort(reasoning["effort"], provider)
        url = f"{endpoint_raw['base_url']}{endpoint_raw['chat_path']}"
        # Exactly what aiohttp serializes for ``json=body``; held only until the
        # turn resolves so a rejected turn can be audited byte-for-byte. The
        # Responses adapter builds its own body, so it must be recorded here.
        remember_upstream_request(
            request_id=request_id,
            provider=provider,
            model=model,
            pool=pool,
            stream=stream,
            source="responses_api",
            payload=json.dumps(body).encode("utf-8"),
        )
        # Retry loop: per-credential quota exhaustion and account-specific
        # model entitlement errors quarantine only that credential, then try
        # the next account. Generic throttling and unrelated errors re-raise.
        # At most ``rotator.size`` attempts prevents infinite loops.
        # An empty pool with a wired store may simply never have been read:
        # hydrate before the availability scan, or the guard below answers 503
        # for the life of the pod while the database holds usable seats.
        if rotator is not None and rotator.hydrate_needed():
            await rotator.hydrate_from_store()
        max_attempts = max(rotator.size, 1) if rotator else 1
        last_exc: RateLimitError | None = None
        for attempt in range(max_attempts):
            # A pool with no usable credential can only answer 401 upstream, so
            # fail before sending: the request path would otherwise log an
            # upstream auth failure for what is really an empty or cooling-down
            # pool. The all-models-excluded case is left to the check below,
            # which reports it with the more specific error.
            if (
                rotator_is_credential_source
                and last_exc is not None
                and not rotator.has_available_credential(model)
            ):
                # This pool already answered 429 for this route. Keep that
                # verdict - and its Retry-After - instead of downgrading it to
                # a 503 that reads as a gateway fault: the client can back off
                # on a 429, but retries a 503 straight back into the window.
                raise last_exc
            if (
                rotator_is_credential_source
                and not rotator.model_excluded_for_all_credentials(model)
                and not rotator.has_available_credential(model)
            ):
                reason, retry_after, detail = rotator.unavailable_reason(model)
                raise _oauth_credentials_unavailable(
                    provider,
                    model,
                    reason=reason,
                    retry_after_secs=retry_after,
                    detail=detail,
                )
            # Rebuild headers so the strategy picks the next credential
            # from the rotator (the previous attempt's credential may be
            # quarantined by the time we get here).
            headers = {
                "Content-Type": "application/json",
                **(extra_headers or {}),
                **await strategy.headers(self._config, provider, model, api_key, endpoint_model),
            }
            if (
                rotator_is_credential_source
                and not headers.get("Authorization")
            ):
                # ``has_available_credential`` admits an expired entry when a
                # store is wired, because adoption may recover it. When adoption
                # finds nothing newer, ``get_token`` returns None and the header
                # build produces an unauthenticated request. Fail here instead
                # of spending the attempt on an upstream 401.
                reason, retry_after, detail = rotator.unavailable_reason(model)
                raise _oauth_credentials_unavailable(
                    provider,
                    model,
                    reason=reason,
                    retry_after_secs=retry_after,
                    detail=detail,
                )
            if rotator is not None and rotator.model_excluded_for_all_credentials(model):
                unsupported = ProviderRequestError(
                    f"Codex model {model!r} is unsupported by all configured OAuth accounts",
                    code="unsupported_model_for_credentials",
                    upstream_status=400,
                )
                unsupported.upstream_body = (
                    "model is not supported by any configured Codex ChatGPT account"
                )
                raise unsupported
            if provider.lower() in {
                "github-copilot",
                "github-copilot-enterprise",
            } and _messages_contain_image_input(messages):
                headers["Copilot-Vision-Request"] = "true"
            if provider.lower() == _MUSE_SUBSCRIPTION_PROVIDER:
                headers.update(_muse_subscription_headers(messages))
            start = time.monotonic()
            resp = await self._http.request(
                "POST",
                url,
                headers=headers,
                json=body,
                # Same rule as the non-stream chat path: the wall-clock total
                # derives from the configured attempt budget rather than a
                # flat 120s that pre-empts local cold loads.
                timeout=aiohttp.ClientTimeout(
                    total=_non_stream_total_secs(provider, model)
                ),
            )
            try:
                await self._check_response(
                    resp,
                    provider=provider,
                    model=model,
                    request_id=request_id,
                    pool=pool,
                    request_payload=json.dumps(body).encode("utf-8"),
                )
            except RateLimitError as exc:
                resp.release()
                from tusker_gateway.cooldown import _cooldown_seconds_for_429

                tracker = global_tracker()
                body_text = exc.body or "429"
                seconds = _cooldown_seconds_for_429(
                    {"body": body_text, "headers": getattr(exc, "headers", {})}
                )
                # Codex pool entries are independent team seats/accounts. Any
                # 429 returned while using one bearer belongs to that entry;
                # never quarantine the shared provider/model route.
                auth_value = str(headers.get("Authorization") or "")
                used_token = auth_value[7:] if auth_value.lower().startswith("bearer ") else ""
                used_fp = CodexTokenRotator.fingerprint(used_token)
                account_scoped_429 = (
                    provider.lower() == "openai-codex"
                    and rotator is not None
                    and bool(used_fp)
                )
                if account_scoped_429:
                    used_label = ""
                    identity = ""
                    for c in rotator._creds:
                        if CodexTokenRotator.fingerprint(_creds_access_token(c)) == used_fp:
                            used_label = rotator._credential_label(c, 0)
                            identity = rotator._credential_identity(c, used_token)
                            break
                    rotator.cooldown_credential(
                        used_fp, seconds, label=used_label, identity=identity
                    )
                    self._record_usage(
                        provider,
                        model,
                        success=False,
                    )
                    last_exc = exc
                    logger.warning(
                        "codex quota 429 provider=%s model=%s credential=%s "
                        "attempt=%d/%d cooldown=%.0fs",
                        provider,
                        model,
                        used_label or used_fp or "?",
                        attempt + 1,
                        max_attempts,
                        seconds,
                    )
                    if attempt + 1 < max_attempts:
                        continue
                    raise
                # Generic 429 (not per-user quota): model-level cooldown.
                tracker.cooldown(provider, model, seconds)
                try:
                    from tusker_gateway.persistent_cooldown import PersistentCooldownStore

                    db_path = (
                        Path(self._config.get("quality_db_path", "data/quality.db")).parent
                        / "cooldowns.db"
                    )
                    PersistentCooldownStore(db_path=db_path).record(provider, model, seconds)
                except Exception:
                    pass
                raise
            except Exception as exc:
                # Use the body/status attached by _check_response (raised above)
                # instead of re-reading the response — aiohttp's resp.text() may
                # have already been consumed. Auth failures (401/403) are ERROR
                # level since a credential/model is broken and needs attention.
                status = getattr(exc, "upstream_status", None)
                body_text = _safe_upstream_body(getattr(exc, "upstream_body", None))
                if status in (401, 403):
                    logger.error(
                        "codex auth error model=%s stream=%s status=%d body=%s",
                        model,
                        stream,
                        status or 0,
                        body_text[:300],
                    )
                elif status is not None:
                    logger.warning(
                        "codex error model=%s stream=%s status=%d body=%s",
                        model,
                        stream,
                        status,
                        body_text[:300],
                    )
                else:
                    logger.error(
                        "codex error model=%s stream=%s body=%s",
                        model,
                        stream,
                        body_text[:300],
                    )
                resp.release()
                # This Codex 400 is not a malformed request: ChatGPT OAuth
                # accounts can have different model entitlements. Exclude
                # the model only for the credential that produced this exact
                # entitlement error, then retry another credential if present.
                unsupported_codex_account_model = (
                    provider.lower() == "openai-codex"
                    and status == 400
                    and "model is not supported when using codex with a chatgpt account"
                    in body_text.lower()
                )
                if unsupported_codex_account_model and rotator is not None:
                    auth_value = str(headers.get("Authorization") or "")
                    used_token = (
                        auth_value[7:]
                        if auth_value.lower().startswith("bearer ")
                        else None
                    )
                    excluded = rotator.exclude_model_for_token(used_token, model)
                    if excluded and attempt + 1 < max_attempts:
                        continue
                # A revoked Codex access token can still carry a future local
                # expiry. Force-refresh the credential that produced this
                # 401 before trying the next account; otherwise rotation
                # keeps sending stale bearer tokens until their JWT expiry.
                if status == 401 and rotator is not None:
                    auth_value = str(headers.get("Authorization") or "")
                    used_token = (
                        auth_value[7:]
                        if auth_value.lower().startswith("bearer ")
                        else None
                    )
                    await rotator.invalidate_access_token(used_token)
                    if attempt + 1 < max_attempts:
                        continue
                # get_token() already reserved the next credential before this
                # request was sent, so advancing here would skip a credential.
                raise
            result = await self._parse_codex_sse_async(resp)
            from tusker_gateway.tool_formats import normalize_response_tool_calls

            result = normalize_response_tool_calls(
                result,
                source=f"{provider}/{model}",
            )
            latency_ms = (time.monotonic() - start) * 1000
            await self._record_quality(provider, model, True, latency_ms)
            self._record_usage(
                provider,
                model,
                success=True,
                result=result,
            )
            # A successful call disproves any quota quarantine still held for
            # the seat that served it; leaving it armed keeps a recovered seat
            # out of rotation for the rest of a window that has already reset.
            if rotator is not None:
                auth_value = str(headers.get("Authorization") or "")
                if auth_value.lower().startswith("bearer "):
                    rotator.note_credential_success(auth_value[7:])
            return result
        # All attempts exhausted (every credential returned quota 429).
        if last_exc is not None:
            raise last_exc
        raise ProviderError("All codex credentials exhausted")

    async def _parse_codex_sse_async(self, resp: aiohttp.ClientResponse) -> dict[str, Any]:
        """Iterate a Codex SSE response and assemble an OpenAI-compatible dict."""
        content_parts: list[str] = []
        tool_calls: dict[str, dict[str, Any]] = {}
        tool_order: list[str] = []
        # Responses API argument events are keyed by ``item_id`` rather than
        # ``call_id``. Keep both identifiers so the parser does not turn a
        # valid function call into ``arguments: ""`` before the endpoint's
        # schema validator sees it.
        item_to_call: dict[str, str] = {}
        usage_obj: dict[str, Any] | None = None

        def ensure_function_call(item: dict[str, Any]) -> str:
            """Create/find a function call and merge metadata from an event."""
            item_id = str(item.get("id") or "").strip()
            call_id = str(item.get("call_id") or "").strip()
            call_key = item_to_call.get(item_id) if item_id else None
            if call_key is None and call_id in tool_calls:
                call_key = call_id
            if call_key is None:
                call_key = call_id or item_id or f"call_{len(tool_order) + 1}"
            if item_id:
                item_to_call[item_id] = call_key
            if call_key not in tool_calls:
                tool_calls[call_key] = {
                    "id": call_id or item_id or call_key,
                    "type": "function",
                    "function": {"name": "", "arguments": ""},
                }
                tool_order.append(call_key)
            call = tool_calls[call_key]
            if call_id:
                call["id"] = call_id
            if item.get("name"):
                call["function"]["name"] = str(item["name"])
            arguments = item.get("arguments")
            if isinstance(arguments, str) and arguments:
                call["function"]["arguments"] = arguments
            return call_key

        def call_key_for_event(event: dict[str, Any]) -> str:
            """Resolve a function-call event's item/call identifier."""
            item_id = str(event.get("item_id") or "").strip()
            call_id = str(event.get("call_id") or "").strip()
            if item_id and item_id in item_to_call:
                return item_to_call[item_id]
            if call_id and call_id in tool_calls:
                return call_id
            return ensure_function_call({"id": item_id, "call_id": call_id})

        async for raw_line in resp.content:
            _note_upstream_progress()
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line.startswith("data: "):
                continue
            try:
                evt = json.loads(line[len("data: ") :])
            except json.JSONDecodeError:
                continue
            etype = evt.get("type", "")
            if etype == "response.output_text.delta":
                delta = evt.get("delta")
                if isinstance(delta, str) and delta:
                    content_parts.append(delta)
            elif etype == "response.output_text.done":
                # A few Responses implementations omit delta events and send
                # the complete text only in the terminal output_text.done
                # event. Do not lose that answer, but avoid duplicating it
                # when deltas were already received.
                text = evt.get("text")
                if isinstance(text, str) and not content_parts:
                    content_parts.append(text)
            elif etype == "response.output_item.added":
                item = evt.get("item") or {}
                if item.get("type") == "function_call":
                    ensure_function_call(item)
            elif etype == "response.function_call_arguments.delta":
                call_key = call_key_for_event(evt)
                delta = evt.get("delta")
                if isinstance(delta, str):
                    tool_calls[call_key]["function"]["arguments"] += delta
            elif etype == "response.function_call_arguments.done":
                # ``arguments`` is the authoritative complete value. It may
                # be present even when no delta events were emitted.
                call_key = call_key_for_event(evt)
                arguments = evt.get("arguments")
                if isinstance(arguments, str):
                    tool_calls[call_key]["function"]["arguments"] = arguments
            elif etype == "response.output_item.done":
                item = evt.get("item") or {}
                if item.get("type") == "function_call":
                    ensure_function_call(item)
                elif item.get("type") == "message" and not content_parts:
                    # Some backends deliver the completed message only on the
                    # output item, not as output_text deltas.
                    for content in item.get("content") or []:
                        if not isinstance(content, dict):
                            continue
                        if content.get("type") in {"output_text", "text"}:
                            text = content.get("text")
                            if isinstance(text, str):
                                content_parts.append(text)
            elif etype == "response.content_part.done":
                part = evt.get("part") or {}
                if not content_parts and part.get("type") in {"output_text", "text"}:
                    text = part.get("text")
                    if isinstance(text, str):
                        content_parts.append(text)
            elif etype in {"response.completed", "response.incomplete"}:
                response = evt.get("response") or {}
                usage_obj = response.get("usage")
                # Some Responses deployments include the final output items
                # only on the terminal response event. Use them as a final
                # metadata / argument fallback. `response.incomplete` can
                # still carry usable output (or tool calls) before the model
                # hit a limit.
                for item in response.get("output") or []:
                    if not isinstance(item, dict):
                        continue
                    if item.get("type") == "function_call":
                        ensure_function_call(item)
                    elif item.get("type") == "message" and not content_parts:
                        for content in item.get("content") or []:
                            if not isinstance(content, dict):
                                continue
                            if content.get("type") in {"output_text", "text"}:
                                text = content.get("text")
                                if isinstance(text, str):
                                    content_parts.append(text)
            elif etype == "response.failed":
                err = evt.get("error") or {}
                raise ProviderError(
                    f"Codex response failed: {err.get('code', 'unknown')} {err.get('message', '')[:200]}"
                )
        message: dict[str, Any] = {"role": "assistant", "content": "".join(content_parts)}
        if tool_order:
            message["tool_calls"] = [tool_calls[cid] for cid in tool_order]
        return {
            "id": f"chatcmpl-codex-{int(time.time() * 1000)}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": "openai-codex",
            "choices": [
                {
                    "index": 0,
                    "message": message,
                    "finish_reason": "tool_calls" if tool_order else "stop",
                }
            ],
            "usage": usage_obj or {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
        }

    @staticmethod
    async def _check_response(
        resp: aiohttp.ClientResponse,
        *,
        provider: str | None = None,
        model: str | None = None,
        request_id: str | None = None,
        pool: str | None = None,
        request_payload: bytes | None = None,
    ) -> None:
        if provider and model:
            try:
                from tusker_gateway import context_limits

                context_limits.learn_from_response_headers(provider, model, resp.headers)
            except Exception:
                logger.debug("context window header learning failed", exc_info=True)
        if resp.status == 200:
            return
        body = await resp.text()
        if provider and model:
            try:
                from tusker_gateway import context_limits

                context_limits.learn_from_error(provider, model, body)
            except Exception:
                logger.debug("context window error learning failed", exc_info=True)
        logger.warning(
            "provider response error provider=%s model=%s status=%d body=%s",
            provider or "unknown",
            model or "unknown",
            resp.status,
            _safe_upstream_body(body),
        )
        # Capture the request bytes behind a non-2xx rejection so the next
        # `invalid_request_error` from a local upstream (e.g. mlx-mac Ollama)
        # leaves evidence in the state DB instead of just a truncated log
        # line. Gated on TUSKER_STREAM_CAPTURE (same switch as stream
        # rejections); privacy/excluded pools still withhold prompt bytes,
        # and a degraded write never affects the client outcome.
        if request_id:
            try:
                from tusker_gateway.stream_diagnostics import (
                    store_unusable_stream_capture,
                    stream_capture_enabled as _stream_capture_enabled,
                )
                if _stream_capture_enabled():
                    store_unusable_stream_capture(
                        request_id=request_id,
                        provider=provider or "unknown",
                        model=model or "unknown",
                        reason=f"http_{resp.status}",
                        response=body.encode("utf-8", errors="replace"),
                        verdict={"non_stream": True, "status": resp.status},
                        pool=pool,
                        request_payload=request_payload,
                    )
            except Exception:
                logger.debug("non-stream capture failed", exc_info=True)
        if is_capacity_error(body):
            group = capacity_group_for_route(provider or "", model or "", body)
            if group is not None:
                capacity_error = ProviderCapacityError(
                    group=group,
                    detail=_safe_upstream_body(body, limit=500),
                )
                capacity_error.upstream_status = resp.status
                capacity_error.upstream_body = body
                raise capacity_error
        if resp.status == 429:
            raise RateLimitError(body=body, headers=dict(resp.headers))
        if resp.status == 401:
            exc = ProviderError("Provider authentication failed", code="auth_error")
        elif resp.status == 403:
            exc = ProviderError("Provider access forbidden", code="forbidden")
        elif resp.status in _CHAT_REQUEST_LEVEL_STATUSES:
            # 4xx responses from the upstream are request-level failures,
            # not provider health failures: the upstream rejected *this
            # request*, not the provider itself. Report them to the client
            # as a client error instead of quarantining the model pool.
            #
            # Quota-shaped bodies ("quota exceeded", "monthly limit", etc.)
            # describe account-level limits, not bad requests. Keep those as
            # provider errors so they keep the long provider cooldown.
            #
            # ``body`` is text here (it comes from ``resp.text()``), so the
            # hint match is a plain substring test.
            body_text = (body or "").lower()
            if any(hint in body_text for hint in _QUOTA_HINTS):
                exc = ProviderError(f"Provider returned {resp.status}: {body[:200]}")
            else:
                exc = ProviderRequestError(
                    f"Provider returned {resp.status}: {body[:200]}"
                )
        elif resp.status >= 500:
            exc = ProviderError(
                f"Provider returned {resp.status}: {body[:200]}", code="provider_error"
            )
        else:
            exc = ProviderError(
                f"Provider returned {resp.status}: {body[:200]}", code="provider_error"
            )
        # Carry the upstream status/body so the circuit-breaker failure path
        # can derive a sensible cooldown for permanent (401/403/404) failures.
        exc.upstream_status = resp.status
        exc.upstream_body = body
        raise exc

    async def _stream_events(
        self,
        resp: aiohttp.ClientResponse,
        *,
        provider: str | None = None,
        model: str | None = None,
        initial_chunks: list[bytes] | None = None,
        stream_iterator: AsyncIterator[bytes] | None = None,
        capacity_lease: CapacityLease | None = None,
        capacity_group: str | None = None,
        started: float | None = None,
        chunk_budget_secs: float | None = None,
    ) -> AsyncIterator[bytes]:
        """Pump an upstream SSE response byte-for-byte to the gateway caller.

        `aiohttp.ClientConnectionError` historically meant "the gateway's
        caller (aiohttp client connecting to us) went away", so it was
        silent. With this gateway now sitting behind Traefik+Cloudflare and
        the upstream provider behind their own stack, *upstream-side*
        disconnects also surface as connection errors. We log both cases
        at INFO level with the upstream URL + status (when available) so
        operators can correlate with what the caller saw (Bun's opaque
        "socket connection was closed unexpectedly" on the OMP side, or a
        502 from the load balancer).
        """
        upstream = getattr(resp, "url", None)
        upstream_str = str(upstream) if upstream is not None else (provider or "?")
        status = getattr(resp, "status", None)
        telemetry_buffer = b""
        saw_terminal = False

        def observe(chunk: bytes) -> None:
            nonlocal telemetry_buffer, saw_terminal
            telemetry_buffer += chunk
            if len(telemetry_buffer) > _UPSTREAM_PREFETCH_MAX_BYTES:
                raise ProviderError(
                    "Provider stream frame exceeds the gateway limit",
                    code="upstream_stream_invalid",
                )
            while True:
                frame, remainder = split_sse_frame(telemetry_buffer)
                if frame is None:
                    break
                telemetry_buffer = remainder
                error_type = _stream_frame_is_failure(frame)
                if error_type is not None:
                    failure = ProviderError(
                        f"Provider streamed terminal {error_type}",
                        code="upstream_stream_invalid",
                    )
                    failure.upstream_status = 502
                    raise failure
                # Detect mid-stream error envelopes (HTTP 200 with a synthetic
                # error payload). Once the upstream has committed 200, we can
                # only abandon this candidate if no useful chunks have been
                # yielded yet. observe() runs before yield in this loop, so
                # raising here means the caller never sees the bad frame.
                envelope_error = _stream_error_from_frame(
                    frame,
                    provider=provider or "?",
                    model=model or "?",
                )
                if envelope_error is not None:
                    status = getattr(envelope_error, "upstream_status", None)
                    if status == 429:
                        rate_error = RateLimitError(
                            envelope_error.message,
                            code=envelope_error.code,
                            body=getattr(envelope_error, "upstream_body", None)
                            or "",
                        )
                        rate_error.upstream_status = 429
                        raise rate_error
                    raise envelope_error
                if _stream_frame_is_terminal(frame):
                    saw_terminal = True
                if provider and provider.lower() == "google":
                    _try_extract_thought_signatures(frame)
        try:
            for chunk in initial_chunks or []:
                observe(chunk)
                yield chunk
            iterator = stream_iterator or resp.content.iter_any()
            if chunk_budget_secs and chunk_budget_secs > 0:
                # Enforce a per-chunk idle budget that resets on every chunk
                # received. Providers streaming content never hit it; silent
                # upstreams get a clean asyncio.TimeoutError instead of a
                # hard wall-clock kill mid-generation.
                async def _next_chunk() -> bytes:
                    return await iterator.__anext__()
                while True:
                    try:
                        chunk = await asyncio.wait_for(
                            _next_chunk(), timeout=chunk_budget_secs
                        )
                    except StopAsyncIteration:
                        break
                    observe(chunk)
                    yield chunk
            else:
                async for chunk in iterator:
                    observe(chunk)
                    yield chunk
            if not saw_terminal:
                incomplete = ProviderError(
                    "Provider stream ended without a terminal event",
                    code="upstream_stream_incomplete",
                )
                incomplete.upstream_status = 502
                raise incomplete
        except aiohttp.ServerDisconnectedError as exc:
            logger.info(
                "upstream server disconnected mid-stream provider=%s model=%s "
                "url=%s status=%s err=%s",
                provider,
                model,
                upstream_str,
                status,
                exc,
            )
            if provider and model:
                await self._record_stream_failure(provider, model, exc, started or time.monotonic())
            raise
        except aiohttp.ClientConnectionError as exc:
            logger.info(
                "upstream connection error mid-stream provider=%s model=%s url=%s status=%s err=%s",
                provider,
                model,
                upstream_str,
                status,
                exc,
            )
            if provider and model:
                await self._record_stream_failure(provider, model, exc, started or time.monotonic())
            raise
        except asyncio.TimeoutError:
            # The chunk budget and the socket window now share one value, so
            # either can fire; naming a single source would misattribute it.
            timeout_source = f"upstream_idle>{_upstream_idle_secs(provider, model):.0f}s"
            logger.warning(
                "upstream SSE read timeout (%s idle) provider=%s model=%s url=%s status=%s",
                timeout_source,
                provider,
                model,
                upstream_str,
                status,
            )
            if provider and model:
                await self._record_stream_failure(
                    provider, model, TimeoutError(), started or time.monotonic()
                )
            raise
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "upstream SSE read failed provider=%s model=%s url=%s status=%s err=%s",
                provider,
                model,
                upstream_str,
                status,
                exc,
                exc_info=True,
            )
            if provider and model:
                await self._record_stream_failure(provider, model, exc, started or time.monotonic())
            raise
        else:
            if provider and model:
                latency_ms = (time.monotonic() - (started or time.monotonic())) * 1000
                await self._record_quality(provider, model, True, latency_ms)
                self._record_usage(provider, model, success=True, group=capacity_group)
                global_tracker().clear_failures(provider)
        finally:
            resp.release()
            self._release_capacity(capacity_lease)

    async def _record_quality(
        self, provider: str, model: str, success: bool, latency_ms: float
    ) -> None:
        try:
            record = getattr(self._quality, "record", None)
            if record is not None:
                if inspect.iscoroutinefunction(record):
                    await record(provider, model, success, latency_ms)
                else:
                    await asyncio.to_thread(record, provider, model, success, latency_ms)
        except Exception:
            pass  # Quality DB is best-effort
