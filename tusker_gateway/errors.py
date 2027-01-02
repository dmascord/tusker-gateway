"""Error types and OpenAI-compatible error responses."""
from __future__ import annotations

import os
from typing import Any


class GatewayError(Exception):
    """Base error with an HTTP status and OpenAI error shape."""

    status: int = 500
    error_type: str = "server_error"

    def __init__(self, message: str, *, code: str | None = None):
        super().__init__(message)
        self.message = message
        self.code = code


class AuthenticationError(GatewayError):
    status = 401
    error_type = "invalid_request_error"

    def __init__(self, message: str = "Invalid API key", *, code: str | None = "invalid_api_key"):
        super().__init__(message, code=code)


class AuthorizationError(GatewayError):
    status = 403
    error_type = "permission_error"

    def __init__(self, message: str = "Forbidden", *, code: str | None = "forbidden"):
        super().__init__(message, code=code)


class BadRequestError(GatewayError):
    status = 400
    error_type = "invalid_request_error"


class PayloadTooLargeError(GatewayError):
    """The request body exceeds a wire-level limit.

    Raised at the gateway edge when the client body exceeds aiohttp's
    ``client_max_size`` (10 MiB by default), and by the media handlers when
    an upstream rejects a body as too large. The request was malformed, not
    the provider; callers must not cool down or trip the breaker for it.
    """

    status = 413
    error_type = "invalid_request_error"

    def __init__(
        self,
        message: str = "Request body is too large",
        *,
        code: str | None = "payload_too_large",
    ):
        super().__init__(message, code=code)




class HighImpactApprovalRequiredError(GatewayError):
    """A proposed consequential tool action needs explicit user approval."""

    status = 428
    error_type = "invalid_request_error"

    def __init__(self, *, provider: str, model: str, action: str) -> None:
        super().__init__(
            f"Explicit user approval is required before high-impact tool action: {action}",
            code="approval_required",
        )
        self.provider = provider
        self.model = model
        self.action = action



class NoHealthyModelsError(BadRequestError):
    """A pool has no currently eligible upstream candidate.

    This is usually a transient availability condition caused by provider or
    model cooldowns, request capabilities, or breaker state. Keep it as a
    ``BadRequestError`` subclass so existing handler plumbing catches it, but
    report it as a retryable service condition rather than a client error.
    """

    status = 503
    error_type = "server_error"

    def __init__(
        self,
        *,
        pool: str | None = None,
        detail: str | None = None,
        retry_after_secs: int | None = None,
    ) -> None:
        message = detail or (
            "No healthy upstream model is currently available; retry shortly."
        )
        super().__init__(
            message,
            code="no_healthy_models",
        )
        self.pool = pool
        if retry_after_secs is None:
            try:
                retry_after_secs = max(
                    1,
                    int(float(os.environ.get("TUSKER_PROVIDER_RETRY_AFTER_SECS", "5"))),
                )
            except (TypeError, ValueError):
                retry_after_secs = 5
        self.headers = {"Retry-After": str(max(1, int(retry_after_secs)))}


class ContextWindowExceededError(BadRequestError):
    """No otherwise-eligible pool route can fit the estimated request context.

    The stable OpenAI-compatible error code is also recognized by agent
    clients such as OMP as a context overflow, triggering their normal
    session compaction and retry flow.
    """

    status = 400
    error_type = "invalid_request_error"

    def __init__(
        self,
        *,
        pool: str,
        required_context_tokens: int,
        max_context_window: int,
    ) -> None:
        self.pool = pool
        self.required_context_tokens = max(0, int(required_context_tokens))
        self.max_context_window = max(0, int(max_context_window))
        super().__init__(
            "context_length_exceeded: estimated request context requires "
            f"{self.required_context_tokens} tokens, but the largest currently "
            f"eligible upstream context window in pool '{pool}' is "
            f"{self.max_context_window} tokens. Compact the conversation and retry.",
            code="context_length_exceeded",
        )


class ProviderRouteDisabledError(BadRequestError):
    """An explicitly requested provider route is disabled by operator policy."""

    def __init__(self, provider: str) -> None:
        normalized = str(provider or "").strip().lower().replace("_", "-")
        super().__init__(
            f"Provider route '{normalized}' is currently disabled; choose another model.",
            code="provider_route_disabled",
        )
        self.provider = normalized


class NotFoundError(GatewayError):
    status = 404
    error_type = "invalid_request_error"


class ProviderError(GatewayError):
    """An upstream provider failure. status maps to a client-safe code."""

    status = 502
    error_type = "provider_error"


class ProviderRequestError(ProviderError):
    """The upstream rejected this request, not the provider's health.

    Request-level 4xx responses (bad tool arguments, unsupported parameters)
    are the caller's problem. Relay the verdict as a 400 with a
    gateway-authored code instead of a 502 provider_error, which would both
    mislead the client and charge the candidate as a provider failure.
    ``upstream_status``/``upstream_body`` stay attached so cooldown and
    quarantine logic can classify the error via ``is_request_level_error``.
    """

    status = 400
    error_type = "provider_request_error"

    def __init__(
        self,
        message: str,
        *,
        code: str = "provider_request_error",
        upstream_status: int = 400,
    ):
        super().__init__(message, code=code)
        self.upstream_status = upstream_status
        self.upstream_body = message


class ProviderFailoverError(ProviderError):
    """Every eligible pool candidate failed during one request.

    A failover can burn through several candidates for different reasons
    (upstream resets, capacity, quota, idle timeouts). Raising only the last
    candidate's error is misleading: a client that saw two connection resets
    and a capacity rejection is told the request "exceeded its per-attempt
    timeout". This error carries a compact, client-safe summary of every
    candidate failure so the terminal verdict reflects the whole failover.

    ``failures`` is a list of ``{"provider", "model", "class"}`` dicts where
    ``class`` is a gateway-authored code or exception class name - never a
    raw upstream body, so the rendered message is safe to relay to clients.
    """

    _FRIENDLY_LABELS = {
        "provider_timeout": "timeout",
        "TimeoutError": "timeout",
        "asyncio.TimeoutError": "timeout",
        "provider_capacity": "capacity unavailable",
        "ProviderCapacityError": "capacity unavailable",
        "rate_limit_exceeded": "rate limited",
        "RateLimitError": "rate limited",
        "ClientOSError": "connection reset",
        "ClientConnectionError": "connection reset",
        "ClientConnectorError": "connection reset",
        "ServerDisconnectedError": "connection reset",
        "ConnectionResetError": "connection reset",
        "ClientPayloadError": "connection reset",
    }

    def __init__(self, failures: list[dict[str, Any]]) -> None:
        self.failures = list(failures)
        counts: dict[str, int] = {}
        for item in self.failures:
            raw = str(item.get("class") or "provider_error")
            label = self._FRIENDLY_LABELS.get(raw, raw)
            counts[label] = counts.get(label, 0) + 1
        summary = ", ".join(
            f"{label} x{count}" if count > 1 else label
            for label, count in counts.items()
        )
        message = f"All {len(self.failures)} eligible provider candidates failed: {summary}"
        super().__init__(message, code="all_candidates_failed")
        # Gateway-authored, so safe to render in the stream error frame; the
        # operator-facing log and access log both carry this same summary.
        self.upstream_status = 502
        self.upstream_body = message


class ProviderModelRetiredError(ProviderError):
    """The upstream deterministically rejected the model itself.

    Deprecated or delisted models answer identically on every request
    (e.g. the OpenCode CLI refusing with "Invalid model reference"). Carrying
    upstream status 410 lets the permanent-failure marker prune the route
    from pool rotation instead of every caller paying a 502 round trip;
    the client-visible status stays 502 so pool retry semantics are
    unchanged.
    """

    def __init__(self, message: str, *, code: str = "model_retired"):
        super().__init__(message, code=code)
        self.upstream_status = 410
        self.upstream_body = "model retired or deprecated upstream"


class ToolPolicyDeniedError(ProviderError):
    """A provider proposed a tool action forbidden by deterministic policy."""

    def __init__(
        self,
        *,
        provider: str,
        model: str,
        rule: str,
        newly_blacklisted: bool = False,
    ) -> None:
        # Deliberately generic: do not expose the matched rule/path to the
        # upstream/model-facing retry context.
        super().__init__(
            "operation_not_permitted",
            code="tool_policy_denied",
        )
        self.provider = provider
        self.model = model
        self.rule = rule
        self.newly_blacklisted = newly_blacklisted
        self.upstream_status = 502
        self.upstream_body = "operation_not_permitted"


class ClaudeAuthRequiredError(ProviderError):
    """Claude Code needs an operator-managed login in the gateway runtime."""

    status = 503
    error_type = "server_error"

    def __init__(self) -> None:
        super().__init__(
            "Claude Code is not authenticated in the gateway runtime. Ask a gateway "
            "administrator to run `k8s/claude-code-login.sh`, then retry. Do not send "
            "tokens or login codes in chat.",
            code="claude_auth_required",
        )



class ProviderAuthError(ProviderError):
    """The upstream rejected the gateway's credential.

    A process-backed CLI reports auth failures as an ``error`` event on
    stdout, so a dead key otherwise classified as a generic provider failure
    and rode the transient escalation ladder, re-probing a credential that
    cannot recover. Carrying upstream status 401 gives it the permanent-error
    cooldown (``TUSKER_RETRY_PERMANENT_COOLDOWN``, default 3600s) instead; the
    client-visible status stays 502 so pool retry semantics are unchanged.
    """

    def __init__(self, message: str, *, code: str = "provider_auth_failed") -> None:
        super().__init__(message, code=code)
        self.upstream_status = 401
        self.upstream_body = message



class ProviderStreamLoopError(ProviderError):
    """An upstream stream repeated reasoning/content and was terminated."""

    def __init__(
        self,
        *,
        provider: str,
        model: str,
        cycle_chars: int,
        repeats: int,
    ) -> None:
        self.provider = provider
        self.model = model
        self.cycle_chars = cycle_chars
        self.repeats = repeats
        super().__init__(
            "upstream model emitted a repeated stream cycle; trying another "
            "candidate",
            code="provider_stream_loop",
        )


class ProviderStreamClosedError(ProviderError):
    """The upstream stream closed before producing a complete assistant turn.

    Distinct from a client disconnect: the bytes stop arriving from the
    provider, not from the OMP reader. Once the HTTP 200 has been
    committed the gateway cannot fall over, so it surfaces a vLLM/OpenRouter
    shape ``data: {"error": {...}}`` event so the client sees a verdict
    before its own read timeout.
    """

    def __init__(self, *, provider: str, model: str, detail: str) -> None:
        self.provider = provider
        self.model = model
        self.upstream_status = 499
        self.upstream_body = detail
        super().__init__(
            "upstream stream closed before finish; partial content emitted",
            code="stream_closed_prematurely",
        )

class ProviderEmptyStreamError(ProviderError):
    """An upstream completed without content, a tool call, or useful output."""

    def __init__(self, *, provider: str, model: str) -> None:
        self.provider = provider
        self.model = model
        super().__init__(
            "upstream provider returned an empty assistant stream",
            code="provider_empty_stream",
        )


class ProviderCapacityError(ProviderError):
    """A provider worker-pool capacity failure handled by pool fallback."""

    status = 503
    error_type = "server_error"

    def __init__(
        self,
        *,
        group: str,
        detail: str | None = None,
        capacity_rejected: bool = False,
    ) -> None:
        # ``detail`` is retained for redacted operational logs. Endpoint
        # handlers must use the generic public message below instead.
        super().__init__(
            detail or "Upstream provider capacity is temporarily unavailable",
            code="provider_capacity",
        )
        self.capacity_group = group
        self.capacity_rejected = capacity_rejected
        self.upstream_status = 503
        self.upstream_body = detail or "provider capacity unavailable"


class MalformedToolCallError(ProviderError):
    """An upstream model emitted tool markup that could not be parsed safely."""

    def __init__(
        self,
        *,
        marker_types: tuple[str, ...] = (),
    ) -> None:
        markers = ",".join(marker_types) or "unknown"
        super().__init__(
            "Provider emitted malformed tool-call markup",
            code="malformed_tool_call",
        )
        # These attributes let the normal provider-fallback path cool down and
        # exclude the candidate without exposing model output to the caller.
        self.upstream_status = 502
        self.upstream_body = f"malformed tool-call markup: {markers}"
        self.marker_types = marker_types


class InvalidToolCallArgumentsError(ProviderError):
    """An upstream tool call did not satisfy the requested tool schema."""

    def __init__(
        self,
        *,
        tool_name: str,
        reason: str,
        missing: tuple[str, ...] = (),
        argument_chars: int = 0,
    ) -> None:
        super().__init__(
            "Provider emitted invalid tool-call arguments",
            code="invalid_tool_call_arguments",
        )
        # Keep operational details bounded and free of argument values. Tool
        # arguments can contain paths, prompts, credentials, or source code.
        missing_text = ",".join(missing) or "none"
        self.upstream_status = 502
        self.upstream_body = (
            f"invalid tool-call arguments: tool={tool_name}; reason={reason}; "
            f"missing={missing_text}; argument_chars={max(0, argument_chars)}"
        )
        self.tool_name = tool_name
        self.reason = reason
        self.missing = missing
        self.argument_chars = max(0, argument_chars)


class RequiredToolCallError(ProviderError):
    """An upstream model ended without honoring ``tool_choice=required``."""

    def __init__(self) -> None:
        super().__init__(
            "Provider did not produce a required tool call",
            code="required_tool_call_missing",
        )
        self.upstream_status = 502
        self.upstream_body = "required tool call missing"


class ToolCallContractError(ProviderError):
    """An upstream model violated the request's declared tool contract."""

    def __init__(
        self,
        *,
        reason: str,
        actual_tool: str | None = None,
        expected_tool: str | None = None,
    ) -> None:
        super().__init__(
            "Provider emitted a tool call that violates the request contract",
            code="tool_call_contract_violation",
        )
        actual = (actual_tool or "none")[:100]
        expected = (expected_tool or "none")[:100]
        self.upstream_status = 502
        self.upstream_body = (
            f"tool-call contract violation: reason={reason}; "
            f"actual={actual}; expected={expected}"
        )
        self.reason = reason
        self.actual_tool = actual_tool
        self.expected_tool = expected_tool


class UnusableToolResponseError(ProviderError):
    """An upstream model produced no client-visible answer for a tool turn."""

    def __init__(
        self,
        *,
        reason: str,
        reasoning_chars: int = 0,
        empty_response: bool = False,
    ) -> None:
        super().__init__(
            "Provider returned no usable assistant response",
            code="unusable_tool_response",
        )
        self.upstream_status = 502
        self.upstream_body = (
            f"unusable tool response: {reason}; reasoning_chars={max(0, reasoning_chars)}"
        )
        self.reason = reason
        self.reasoning_chars = max(0, reasoning_chars)
        # True when the turn carried neither reasoning nor visible content, so
        # the upstream produced nothing at all. That is route-level evidence and
        # may be quarantined; a reasoning-only turn is not.
        self.empty_response = empty_response


class RateLimitError(GatewayError):
    """A rate-limit / cooldown hit on a provider pool."""

    status = 429
    error_type = "rate_limit_exceeded"

    def __init__(self, message: str = "Rate limited", *, code: str | None = "rate_limit_exceeded", body: str | None = None, headers: dict[str, str] | None = None):
        super().__init__(message, code=code)
        self.body = body
        self.headers = headers or {}

def openai_error(message: str, *, code: str | None, error_type: str) -> dict[str, Any]:
    """Build an OpenAI-style error response body."""
    err: dict[str, Any] = {"type": error_type, "message": message}
    if code:
        err["code"] = code
    return {"error": err}


def http_json_response(status: int, body: dict[str, Any]) -> dict[str, Any]:
    """Helper to build an aiohttp json response from an error."""
    return {"status": status, "body": body}
