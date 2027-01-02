"""Endpoint handlers: models, chat, responses, media, and reranking."""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import re
import secrets
import time
import uuid
from typing import Any, AsyncIterator, Collection, Iterator

from aiohttp import ClientError, ClientPayloadError, web
from aiohttp.http_exceptions import TransferEncodingError
from aiohttp.web_exceptions import HTTPRequestEntityTooLarge
from tusker_gateway.redaction import _BufferedRestorer
from tusker_gateway.audit import AuditWriteError

from tusker_gateway.cache import ResponseCache, make_cache_key, make_caller_scope
from tusker_gateway.budget import BudgetTracker
from tusker_gateway.circuit_breaker import BreakerDecision, BreakerState, CircuitBreaker
from tusker_gateway.cooldown import _cooldown_seconds_for_429, is_account_quota_exhausted
from tusker_gateway.config import (
    build_high_impact_argument_regex,
    build_high_impact_content_regex,
    high_impact_mode,
    high_impact_greylist_force_deny,
    model_is_blacklisted,
    model_is_greylisted,
    model_is_trusted_for_high_impact,
    provider_route_is_disabled,
    tools_include_high_impact,
    tools_may_produce_high_impact,
)
from tusker_gateway.errors import (
    BadRequestError,
    ClaudeAuthRequiredError,
    ContextWindowExceededError,
    GatewayError,
    HighImpactApprovalRequiredError,
    InvalidToolCallArgumentsError,
    MalformedToolCallError,
    NoHealthyModelsError,
    PayloadTooLargeError,
    ProviderCapacityError,
    ProviderEmptyStreamError,
    ProviderError,
    ProviderRequestError,
    ProviderFailoverError,
    ProviderRouteDisabledError,
    ProviderStreamClosedError,
    ProviderStreamLoopError,
    RateLimitError,
    RequiredToolCallError,
    ToolCallContractError,
    ToolPolicyDeniedError,
    UnusableToolResponseError,
    openai_error,
)
from tusker_gateway.metrics import MetricsRegistry
from tusker_gateway.identity import (
    authorize_request_body,
    model_allowed_for_request,
    model_patterns_for_request,
    pool_allowed_for_request,
    provider_patterns_for_request,
)
from tusker_gateway.observability import clear_access_log_context, set_access_log_context
from tusker_gateway.guardrails import run_guard_pipeline
from tusker_gateway.passthrough import (
    PassthroughClient,
    bind_upstream_progress,
    _persist_cooldown,
    _safe_upstream_body,
    _sanitize_opencode_session_id,
    _stable_opencode_session_id,
    _stream_with_model_alias,
)
from tusker_gateway.context_limits import (
    estimate_prompt_tokens,
    fit_output_budget,
    required_context_tokens,
)
from tusker_gateway.context_advisory import context_advisory_headers
from tusker_gateway.inband_thinking import InbandThinkingTracker, has_visible_text
from tusker_gateway.max_tokens import apply_max_tokens_floor
from tusker_gateway.native_question import (
    question_authorized,
    question_authorized_for_content,
    question_response_for_calls,
    question_response_for_content,
    replay_approved_tool_response,
)
from tusker_gateway.question_adapters import detect_adapter, set_current as set_question_adapter
from tusker_gateway.pools import PoolManager
from tusker_gateway.provider_usage import is_capacity_error
from tusker_gateway.quality import QualityDB
from tusker_gateway.rate_limit import RateLimiter
from tusker_gateway.routing import (
    GATEWAY_PROVIDER,
    LEGACY_MODEL_IDS,
    LEGACY_POOL_COMPAT_ALIASES,
    POOL_ALIASES,
    resolve_route,
    split_model,
)
from tusker_gateway.semantic_cache import make_semantic_scope, response_contains_tool_calls
from tusker_gateway.model_capability import MODEL_CAPABILITY_PROBE_VERSION
from tusker_gateway.storage import StorageUnavailableError
from tusker_gateway.sse import (
    format_openai_chunk,
    split_sse_frame,
    sse_data_payload,
    sse_done,
    sse_frame,
    sse_comment,
    sse_heartbeat_loop,
)
from tusker_gateway.tracing import Tracer
from tusker_gateway.tool_formats import (
    sanitize_poisoned_tool_history,
    self_closing_tool_call_re,
    tool_diagnostics_enabled,
    tool_names,
    validate_request_tool_arguments,
)

logger = logging.getLogger(__name__)


# Heartbeat interval for client-facing SSE streams. Must be comfortably below
# the idle-connection timeouts of common intermediaries:
#   - Traefik default `Transport.RespondingTimeouts.IdleTimeout` = 60s
#   - nginx `proxy_read_timeout` (commonly)               = 60s
#   - Cloudflare free tier                                 = 100s
#   - CloudFront                                          = 5m (safe)
# 15s gives us at least 4 heartbeats before any of these fire.
#
# Read at request time (not import time) so tests can monkeypatch the
# env var without re-importing the module, and operators can flip the
# knob in production via the deployment manifest without a redeploy.
def _sse_heartbeat_secs() -> float:
    return float(os.environ.get("TUSKER_SSE_HEARTBEAT_SECS", "15"))


def _tool_stream_preflight_max_bytes() -> int:
    """Maximum memory retained while validating a tool-bearing stream."""
    try:
        return max(
            1,
            int(os.environ.get("TUSKER_TOOL_STREAM_PREFLIGHT_MAX_BYTES", "8388608")),
        )
    except (TypeError, ValueError):
        return 8 * 1024 * 1024


_TOOL_CALL_XML_RE = re.compile(
    # JSON-in-wrapper calls need to be matched before the individual wrapper
    # tags, otherwise the JSON payload is emitted as ordinary assistant text.
    # OMP/DOTS also emits an ID-suffixed envelope around this shape:
    # <tool_calls:id><tool_call:id>bash<tool_sep:id>...
    r"<\s*tool_calls(?::[^>\s]+)?\s*>\s*"
    r"<\s*tool_call(?::[^>\s]+)?\s*>\s*[\w.-]+\s*"
    r"<\s*tool_sep(?::[^>\s]+)?\s*>[\s\S]*?"
    r"</\s*tool_call(?::[^>\s]+)?\s*>\s*"
    r"</\s*tool_calls(?::[^>\s]+)?\s*>"
    r"|<\s*(?:tool_call|function_call)\s*>\s*\{[\s\S]*?\}\s*</\s*(?:tool_call|function_call)\s*>"
    r"|<\s*(?:[\w:-]+:)?(?:invoke|function|tool)\s+name\s*=\s*[\"'][^\"']+[\"'][^>]*>[\s\S]*?</\s*(?:[\w:-]+:)?(?:invoke|function|tool)\s*>"
    r"|<\s*function\s*=\s*[\"']?[^\s\"'<>]+[\"']?\s*>[\s\S]*?</\s*function\s*>"
    r"|<\s*tool_invocation\b[^>]*/>"
    r"|<\s*\|?\s*/?\s*(?:tool_call|function_call|tool_calls|function_calls|tool_use|tool_invocation|dots_function_call|dots_tool_call)(?::[^>\s]+)?\s*\|?\s*>",
    re.IGNORECASE,
)

# Matches the opening of a bare <function=name> block. Used by the stripper to
# detect when a block has begun but is not yet complete (and may span chunks).
_FUNCTION_OPEN_RE = re.compile(
    r"<\s*function\s*=\s*[\"']?\s*[^\s\"'<>]+\s*[\"']?\s*>",
    re.IGNORECASE,
)
_FUNCTION_CLOSE_RE = re.compile(r"</\s*function\s*>", re.IGNORECASE)
_GENERIC_OPEN_RE = re.compile(
    r"<\s*(?:[\w:-]+:)?(?P<tag>invoke|function|tool)\s+name\s*=\s*[\"'][^\"']+[\"'][^>]*>",
    re.IGNORECASE,
)
_GENERIC_SELF_CLOSING_RE = re.compile(
    r"<\s*(?:[\w:-]+:)?(?:invoke|function|tool|tool_invocation)\b[^>]*/\s*>",
    re.IGNORECASE,
)
_JSON_TOOL_PAYLOAD_RE = re.compile(
    r"<\s*(?:tool_call|function_call)\s*>\s*\{",
    re.IGNORECASE,
)
# Matches a <parameter=...>...</parameter> sibling inside a function block.
# Used to decide whether a buffered <function=...>...</function> block is
# actually a tool call (with real arguments) versus a model that opened a
# block, wrote prose inside it, and closed it without ever emitting params.
_PARAMETER_RE = re.compile(r"<\s*parameter\b", re.IGNORECASE)
# Orphan closing tags — closing tags that arrive with no matching opener
# observed by the stripper. Models occasionally emit these when they think
# they're inside a tool-call block (e.g., they've been instructed to use
# tools via prompt) but never wrote a real <function=...> opener. Without
# stripping them, OMP renders `</parameter></function>` as visible text.
_ORPHAN_CLOSE_RE = re.compile(
    r"<\s*/\s*(?:[\w:-]+:)?(?:function|parameter|invoke|tool|tool_call|function_call|tool_calls|function_calls|tool_use|tool_invocation|dots_function_call|dots_tool_call|arg_key|arg_value|tool_sep)(?::[^>\s]+)?\s*>",
    re.IGNORECASE,
)
# Detect a tail that *might* continue into a `<function=...>` opener but
# isn't an exact prefix of any known opener. Used to carry partial tokens
# like `<func`, `<function`, `<function=`, `< function`, `< function =` etc.
#
# This is conservative: it only fires when the tail unambiguously looks
# like the start of a tool-call markup (i.e. begins with `<` immediately
# followed by an identifier or whitespace). Stray `<` characters in
# ordinary prose are NOT carried because that would silently swallow
# legitimate text from the user's view.
#
_PARTIAL_OPENER_TAIL_RE = re.compile(r"^<\s*[a-zA-Z_:|\-]*$")
_GENERIC_PARTIAL_OPEN_RE = re.compile(
    r"^<\s*(?:[\w-]+:)?(?:invoke|function|tool|tool_invocation)\b[^>]*$",
    re.IGNORECASE,
)
_CUSTOM_PARTIAL_OPEN_RE = re.compile(
    r"^<\s*\|?\s*(?:tool_calls?|function_calls?|dots_function_call|dots_tool_call)(?::[^>\s]*)?\s*\|?$",
    re.IGNORECASE,
)
_FULLWIDTH_DSML_PARTIAL_OPEN_RE = re.compile(
    r"^<\s*[|｜]\s*(?:DSML|MiMoML)?\s*(?:[|｜])?[^>]*$",
    re.IGNORECASE,
)
_WRAPPER_OPEN_RE = re.compile(
    r"<\s*\|?\s*(?P<tag>(?:gateway_tool_call|tool_call|function_call|tool_calls|function_calls|tool_use|tool_invocation|dots_function_call|dots_tool_call)(?::[^>\s]+)?)\s*\|?\s*>",
    re.IGNORECASE,
)
_WRAPPER_CLOSE_RE = re.compile(
    r"<\s*/\s*\|?\s*(?P<tag>(?:gateway_tool_call|tool_call|function_call|tool_calls|function_calls|tool_use|tool_invocation|dots_function_call|dots_tool_call)(?::[^>\s]+)?)\s*\|?\s*>",
    re.IGNORECASE,
)

# Opening tokens that mark the start of a tool-call block. When the tail of
# the accumulated buffer matches one of these prefixes, we hold it back until
# the full block has arrived (a block may span several streamed chunks).
_TOOL_OPENERS = (
    "<gateway_tool_call>",
    "<gateway_tool_call",
    "<tool_call>",
    "<tool_call",
    "<tool_calls",
    "<|tool_call|>",
    "<|tool_call",
    "<|tool_calls",
    "<|start_header|>",
    "<function=",
    "<function_calls",
    "<|begin_of_",
    "<dots_function_call",
    "<dots_tool_call",
    "<invoke",
    "<function",
    "<tool",
)

_AUXILIARY_TEXT_FIELDS = ("reasoning", "thinking", "analysis")
_TOOL_MARKUP_HINT_RE = re.compile(
    r"\bTOOL_CALL\s*:\s*[\w.-]+\s*\(|<\s*(?:/?(?:gateway_tool_call|tool_call|function_call|tool_calls|function_calls|tool_use|tool_invocation|dots_function_call|dots_tool_call|function|parameter|invoke|tool|arg_key|arg_value|tool_sep)|(?:dsml|mimoml):)",
    re.IGNORECASE,
)
_REASONING_CYCLE_MIN_CHARS = 32
_REASONING_CYCLE_MAX_CHARS = 1024
_REASONING_CYCLE_MIN_TOTAL_CHARS = 256
_REASONING_WINDOW_CHARS = 8192


def _reasoning_details_text(value: Any) -> str:
    """Return textual reasoning from OpenRouter's details array."""
    if not isinstance(value, list):
        return ""
    parts: list[str] = []
    for item in value:
        if isinstance(item, dict) and isinstance(item.get("text"), str):
            parts.append(item["text"])
    return "".join(parts)


def _repeated_text_cycle(text: str) -> tuple[int, int] | None:
    """Return ``(cycle_chars, repeats)`` for a repeated trailing cycle.

    Reasoning loops are harmful before they become client-visible: OMP waits
    for the stream and eventually aborts it, while the gateway's tool
    preflight can otherwise buffer megabytes before returning HTTP 200.
    Inspect only a bounded suffix and require enough repeated material to
    avoid treating short, intentional phrases as a loop.
    """
    if len(text) < _REASONING_CYCLE_MIN_TOTAL_CHARS:
        return None
    max_cycle = min(_REASONING_CYCLE_MAX_CHARS, len(text) // 3)
    for cycle_chars in range(_REASONING_CYCLE_MIN_CHARS, max_cycle + 1):
        cycle = text[-cycle_chars:]
        repeats = 1
        while repeats < 20:
            start = len(text) - (repeats + 1) * cycle_chars
            end = len(text) - repeats * cycle_chars
            if start < 0 or text[start:end] != cycle:
                break
            repeats += 1
        if repeats >= 3 and repeats * cycle_chars >= _REASONING_CYCLE_MIN_TOTAL_CHARS:
            return cycle_chars, repeats
    return None


def _extract_inner_prose(block: str) -> str:
    """Extract the prose between a bare ``<function=name>`` opener and its
    ``</function>`` closer, stripping any orphan closing tags inside.

    Used by the stream normalizer to surface ordinary text the model
    accidentally wrapped in a malformed tool-call block.
    """
    open_match = _FUNCTION_OPEN_RE.search(block)
    if not open_match:
        return ""
    close_match = _FUNCTION_CLOSE_RE.search(block, open_match.end())
    if not close_match:
        return ""
    inner = block[open_match.end() : close_match.start()]
    # Strip orphan closing tags inside the inner prose.
    inner = _ORPHAN_CLOSE_RE.sub("", inner)
    return inner.strip()


def _content_frame(content: str, template_obj: dict[str, Any]) -> bytes:
    """Build an SSE frame containing only ``delta.content`` (no finish_reason).

    Used to emit prose extracted from a malformed function block.
    """
    chunk = {
        "id": template_obj.get("id") or f"chatcmpl-{secrets.token_hex(14)}",
        "object": "chat.completion.chunk",
        "model": template_obj.get("model") or "tusker-gateway",
        "choices": [
            {
                "index": 0,
                "delta": {"content": content},
                "finish_reason": None,
            }
        ],
    }
    return f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n".encode()


def _stream_chunk_has_visible_output(chunk: bytes) -> bool:
    """Whether a normalized SSE chunk exposes assistant text or an executable call."""
    payload = sse_data_payload(chunk)
    if payload is None:
        return False
    try:
        obj = json.loads(payload)
    except (json.JSONDecodeError, UnicodeDecodeError):
        return False
    for choice in obj.get("choices", []) if isinstance(obj, dict) else []:
        delta = choice.get("delta") if isinstance(choice, dict) else None
        if not isinstance(delta, dict):
            continue
        for field in ("content", "reasoning", "reasoning_content", "thinking", "analysis", "refusal"):
            value = delta.get(field)
            if isinstance(value, str) and value.strip():
                return True
        if delta.get("tool_calls") or delta.get("function_call"):
            return True
    return False


class _ToolCallStripper:
    """Stateful stripper that removes XML/Markdown tool_call markup from a
    streamed text sequence, tolerating block boundaries that split across
    network chunks.

    Holds a ``_carry`` tail that may be an incomplete opening token; when a
    complete block is seen it is dropped, otherwise carried text is emitted.

    For the bare ``<function=name>...</function>`` shape (no surrounding
    ``<​tool_call>`` wrapper) — emitted by Hermes/Qwen-style models — the
    stripper additionally tracks any *complete* such block it observed in the
    stream so the caller can promote the markup into a structured
    ``delta.tool_calls`` frame. Use ``drain_pending_blocks()`` to retrieve
    them.

    The stripper distinguishes *well-formed* function blocks (those that
    contain at least one ``<parameter=k>v</parameter>`` sibling) from
    *malformed* ones (model wrote prose inside the block, or emitted only
    closing tags). Only well-formed blocks are eligible for promotion to a
    structured ``delta.tool_calls``; malformed blocks have their markup
    stripped but the inner prose is emitted as ordinary text.
    """

    # Avoid allowing an upstream to drip-feed an unclosed tool envelope for
    # minutes while every chunk is withheld from the client.
    _MAX_PENDING_CHARS = 64 * 1024
    _MAX_PENDING_SECONDS = 30.0

    def __init__(self, allowed_tool_names: Collection[str] | None = None) -> None:
        self._carry = ""
        # When an unclosed bare <function=...> block is observed we buffer it
        # here until </function> arrives (or flush() drops it). Buffering
        # avoids the case where the opener regex finds a partial match but
        # the closing tag arrives in a separate chunk.
        self._pending_function_block: str | None = None
        self._pending_generic_block: tuple[str, str] | None = None
        self._pending_wrapper_block: tuple[str, str] | None = None
        self._pending_started_at: float | None = None
        # Blocks that completed (or matched a single-chunk regex) get
        # stashed here so the caller can promote them into structured
        # ``delta.tool_calls`` frames. We track them as tuples of
        # ``(block, had_params)`` so the caller can decide whether each
        # block is well-formed.
        self._pending_blocks: list[tuple[str, bool]] = []
        # Inkling 2 Mini emits tool calls as a self-closing tag whose name is
        # the tool name and whose attributes are the arguments
        # (measured 2026-11-27: '<tusker_capability_probe path="..." />').
        # The shape is only a tool call when the tag names a requested tool,
        # so the pattern is scoped to the request's tool names.
        self._self_closing_tool_re = self_closing_tool_call_re(allowed_tool_names)

    def _guard_pending(self, block: str) -> str:
        if self._pending_started_at is None:
            self._pending_started_at = time.monotonic()
        age = time.monotonic() - self._pending_started_at
        if len(block) > self._MAX_PENDING_CHARS or age > self._MAX_PENDING_SECONDS:
            raise MalformedToolCallError(marker_types=("incomplete_tool_markup",))
        return block

    def _clear_pending_age(self) -> None:
        if not (
            self._pending_function_block is not None
            or self._pending_generic_block is not None
            or self._pending_wrapper_block is not None
            or self._carry
        ):
            self._pending_started_at = None

    def _looks_like_opener(self, text: str) -> bool:
        """Return True if `text` is a prefix of a known tool-call opener."""
        if not text:
            return False
        lower = text.lower()
        for opener in _TOOL_OPENERS:
            if opener.startswith(lower):
                return True
        return False

    def _looks_like_partial_opener_tail(self, text: str) -> bool:
        """Return True if `text` could be the prefix of a tool-call opener
        but doesn't yet match a known opener (e.g. ``<func``, ``<function``,
        ``< function``). Used to carry partial tokens across chunks so that
        split openers can be reassembled.
        """
        if not text:
            return False
        # Anything that's already a known opener is handled elsewhere.
        if self._looks_like_opener(text):
            return True
        # Otherwise look for a tail that's clearly the start of *some* tool
        # markup. ``_PARTIAL_OPENER_TAIL_RE`` matches `<` followed by an
        # in-progress identifier (letters, `:`, `|`, `-`).
        return bool(
            _PARTIAL_OPENER_TAIL_RE.search(text)
            or _GENERIC_PARTIAL_OPEN_RE.search(text)
            or _CUSTOM_PARTIAL_OPEN_RE.search(text)
            or _FULLWIDTH_DSML_PARTIAL_OPEN_RE.search(text)
        )

    def _stash_block(self, block: str, had_params: bool) -> None:
        self._pending_blocks.append((block, had_params))

    def feed(self, chunk: str) -> str:
        """Process a content chunk, returning the clean (emit-able) text."""
        if not chunk:
            return ""
        from tusker_gateway.tool_formats import _canonicalize_dsml_tags

        text = _canonicalize_dsml_tags(self._carry + chunk)
        self._carry = ""
        out: list[str] = []

        # A JSON tool envelope is commonly streamed as
        # ``<tool_call>`` + JSON + ``</tool_call>``. If we remove the opening
        # tag before the closing tag arrives, the JSON payload becomes visible
        # assistant text. Buffer the complete wrapper instead and let the
        # normalizer parse it once it closes.
        if self._pending_wrapper_block is not None:
            pending, tag = self._pending_wrapper_block
            closer = re.search(
                rf"<\s*/\s*\|?\s*{re.escape(tag)}\s*\|?\s*>",
                text,
                re.IGNORECASE,
            )
            if not closer:
                self._pending_wrapper_block = (self._guard_pending(pending + text), tag)
                return ""
            pending += text[: closer.end()]
            self._stash_block(pending, True)
            self._pending_wrapper_block = None
            self._clear_pending_age()
            text = text[closer.end() :]

        # If we're mid-block (previously saw an unclosed <function=...>),
        # buffer the new text and look for the matching </function>. Only
        # when we find the closer do we add the block to _pending_blocks
        # and resume normal text emission.
        if self._pending_function_block is not None:
            closer = _FUNCTION_CLOSE_RE.search(text)
            if not closer:
                # Buffer the chunk. We re-check for parameters on the full
                # assembled block when the closer arrives (in case the
                # <parameter ...> tag was split across chunks).
                self._pending_function_block = self._guard_pending(self._pending_function_block + text)
                return ""
            # Block closes within this chunk. Stash the complete block and
            # process the remaining text below. Check the *full* assembled
            # block for parameter siblings — handles the case where a
            # parameter tag was split mid-token across chunks.
            tail = text[closer.end() :]
            self._pending_function_block += text[: closer.end()]
            had_params = bool(_PARAMETER_RE.search(self._pending_function_block))
            self._stash_block(self._pending_function_block, had_params)
            self._pending_function_block = None
            self._clear_pending_age()
            text = tail

        if self._pending_generic_block is not None:
            pending, tag = self._pending_generic_block
            closer = re.search(
                rf"<\s*/\s*(?:[\w:-]+:)?{re.escape(tag)}\s*>",
                text,
                re.IGNORECASE,
            )
            if not closer:
                self._pending_generic_block = (self._guard_pending(pending + text), tag)
                return ""
            pending += text[: closer.end()]
            self._stash_block(pending, True)
            self._pending_generic_block = None
            self._clear_pending_age()
            text = text[closer.end() :]

        wrapper_open = _WRAPPER_OPEN_RE.search(text)
        if wrapper_open:
            tag = wrapper_open.group("tag")
            closer = re.search(
                rf"<\s*/\s*\|?\s*{re.escape(tag)}\s*\|?\s*>",
                text[wrapper_open.end() :],
                re.IGNORECASE,
            )
            out.append(text[: wrapper_open.start()])
            if closer:
                close_end = wrapper_open.end() + closer.end()
                self._stash_block(text[wrapper_open.start() : close_end], True)
                text = text[close_end:]
            else:
                self._pending_wrapper_block = (self._guard_pending(text[wrapper_open.start() :]), tag)
                return "".join(out)

        # Repeatedly remove complete tool-call blocks. For bare <function=...>
        # blocks we additionally retain a copy of the matched block in
        # ``_pending_blocks`` so the caller can promote it into structured
        # tool_calls instead of just dropping it.
        while True:
            m = _TOOL_CALL_XML_RE.search(text)
            if not m:
                break
            out.append(text[: m.start()])
            block = m.group(0)
            if _FUNCTION_OPEN_RE.match(block):
                # Track whether this single-chunk block has real parameters.
                had_params = bool(_PARAMETER_RE.search(block))
                self._stash_block(block, had_params)
            elif (
                _GENERIC_OPEN_RE.search(block)
                or _GENERIC_SELF_CLOSING_RE.search(block)
                or _JSON_TOOL_PAYLOAD_RE.search(block)
            ):
                # The generic/JSON forms are valid even with an empty
                # argument object; parse_text_tool_calls decides the final
                # shape when the block is promoted.
                self._stash_block(block, True)
            text = text[m.end() :]

        # Inkling-style self-closing tool calls: <tool_name arg="value" />.
        # The pattern is already scoped to the requested tool names, so an
        # ordinary HTML tag in the assistant prose is left untouched.
        if self._self_closing_tool_re is not None:
            while True:
                m = self._self_closing_tool_re.search(text)
                if not m:
                    break
                out.append(text[: m.start()])
                self._stash_block(m.group(0), True)
                text = text[m.end() :]

        # Strip orphan closing tags (`</parameter>`, `</function>`, etc.) that
        # arrive with no matching opener observed by the stripper. Models
        # occasionally emit these when they think they're already inside a
        # tool-call block (e.g., instructed via prompt to use tools) but never
        # wrote a real `<function=...> opener. Without stripping them OMP
        # renders `</parameter></function>` as visible text content.
        text = _ORPHAN_CLOSE_RE.sub("", text)

        # Detect an *unclosed* bare <function=...> opener in the remaining
        # text. If found, split: emit prose up to the opener, buffer the
        # rest as the start of a cross-chunk block.
        open_match = _FUNCTION_OPEN_RE.search(text)
        if open_match:
            out.append(text[: open_match.start()])
            self._pending_function_block = self._guard_pending(text[open_match.start() :])
            # Parameter detection is done on the assembled block at close
            # time (see the close-detection code above), so we don't track
            # it per-chunk here.
            return "".join(out)

        generic_open = _GENERIC_OPEN_RE.search(text)
        if generic_open:
            tag = generic_open.group("tag")
            closer = re.search(
                rf"<\s*/\s*(?:[\w:-]+:)?{re.escape(tag)}\s*>",
                text[generic_open.end() :],
                re.IGNORECASE,
            )
            if not closer:
                out.append(text[: generic_open.start()])
                self._pending_generic_block = (self._guard_pending(text[generic_open.start() :]), tag)
                return "".join(out)

        # No unclosed opener. If `text` ends with an incomplete opener
        # prefix that may continue into the next chunk, carry that prefix
        # and emit the rest. We walk the last ``max_opener_len`` characters
        # only — a stray ``<`` in the middle of ordinary text (e.g. ``1 < 2``)
        # outside that window is not considered.
        if text:
            carry = ""
            max_opener_len = 64
            search_from = max(0, len(text) - max_opener_len)
            for i in range(search_from, len(text)):
                tail = text[i:]
                if self._looks_like_opener(tail) or self._looks_like_partial_opener_tail(tail):
                    carry = tail
                    break
            if carry:
                out.append(text[: -len(carry)])
            else:
                out.append(text)
            self._carry = carry
            if carry:
                self._guard_pending(carry)
            else:
                self._clear_pending_age()
        return "".join(out)

    def flush(self) -> str:
        """Drop any remaining carried content (partial opener that never
        completed). Returns the clean emitted text, usually empty."""
        carry, self._carry = self._carry, ""
        # Drop any unclosed function block — we never received its
        # </function>, so it's not safe to promote.
        self._pending_function_block = None
        self._pending_generic_block = None
        self._pending_wrapper_block = None
        self._pending_started_at = None
        return ""

    def drain_pending_blocks(self) -> list[tuple[str, bool]]:
        """Return and clear any fully-observed ``<function=...>...</function>``
        blocks seen during ``feed()`` calls since the last drain. Each entry
        is ``(block_text, had_parameters)`` where ``had_parameters`` is True
        iff the block contained at least one ``<parameter=k>v</parameter>``
        sibling.

        Used by the stream normalizer to promote text-emitted tool calls
        into structured ``delta.tool_calls`` frames. Only blocks with
        ``had_parameters=True`` should be promoted; malformed blocks (no
        parameters) should be dropped and their inner prose emitted as
        ordinary text.
        """
        blocks, self._pending_blocks = self._pending_blocks, []
        return blocks


def _strip_xml_tool_calls(content: str) -> str:
    """Strip XML/Markdown-style tool_call markup from assistant content.

    Some open-source models (e.g. DeepSeek, Qwen) emit tool-call markup
    as raw text in the content stream even when tools are provided via
    the structured `tool_calls` API field. This causes clients like
    OMP to see duplicate tool-call artifacts ("text tool calls leaking
    through"). We strip both the wrapper tags and the inner function
    payloads so the content stream only carries the prose.

    We only strip when the markup contains tool-call-shaped tags so normal
    text mentioning "tool_call" is preserved.
    """
    if not content:
        return content
    from tusker_gateway.tool_formats import strip_tool_text

    return strip_tool_text(content)


async def _normalize_stream_legacy(
    raw_stream: AsyncIterator[bytes],
    *,
    restorer: Any | None = None,
) -> AsyncIterator[bytes]:
    """Normalize upstream SSE chunks for OMP/client compatibility.

    Some upstream providers bundle `delta.content` and `finish_reason` in the
    same SSE chunk. OMP (and other strict OpenAI clients) require:
      - content-only delta chunks with finish_reason: null
      - a separate final chunk with finish_reason set
    This generator splits bundled chunks into separate SSE frames.

    Additionally, some open-source models emit XML/Markdown-style
    ``<​tool_call>...<function=...>...</function></​tool_call>`` markup in
    the content stream alongside structured ``tool_calls`` deltas. This
    shows up in OMP as raw text tool calls "leaking through". We strip
    that markup from content deltas so OMP sees only the structured
    tool_calls and the surrounding prose.

    For models that emit bare ``<function=name>...</function>`` blocks
    (Hermes/Qwen-style, often without an enclosing ``<​tool_call>``
    wrapper) we additionally promote the recognized block into a
    structured ``delta.tool_calls`` frame so OMP receives a real
    ``tool_calls`` array and not just stripped text. Blocks may span
    multiple SSE deltas; the stripper buffers them across chunks.

    The upstream yields arbitrary byte chunks from `resp.content.iter_any()`,
    which may contain multiple SSE events. We split on ``\\n\\n`` boundaries,
    process each ``data:`` event individually, and re-emit them.
    """
    from tusker_gateway.tool_formats import parse_text_tool_calls

    buffer = b""
    tool_stripper = _ToolCallStripper()
    _field_restorers: dict[tuple[int, str], _BufferedRestorer] = {}
    _arg_restorers: dict[tuple[int, int], _BufferedRestorer] = {}
    saw_finish_reason = False
    saw_done = False

    def _legacy_tail_frames():
        """Drain per-choice text and argument carry before a terminal frame.

        OpenAI clients treat the finish chunk as terminal, so every
        still-held restorer is drained *before* a finish frame — matching
        the modern path's ``_text_tail_frames``.
        """
        by_choice = {}
        for (idx, field_name), buf in list(_field_restorers.items()):
            tail = buf.flush()
            if tail:
                by_choice.setdefault(idx, []).append({field_name: tail})
        for idx, parts in by_choice.items():
            chunk = {
                "id": f"chatcmpl-{secrets.token_hex(14)}",
                "object": "chat.completion.chunk",
                "model": "tusker-gateway",
                "choices": [
                    {"index": idx, "delta": {k: v for part in parts for k, v in part.items()}, "finish_reason": None}
                ],
            }
            yield f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n".encode()
        for tail_frame in _emit_arg_tails(
            _arg_restorers, choice_index=None, template=None, new_choice=None
        ):
            yield tail_frame

    def _finish_frame() -> bytes:
        return sse_frame(format_openai_chunk(finish_reason="stop"))

    def _tool_calls_frame(
        parsed_calls: list[dict[str, Any]], template_obj: dict[str, Any]
    ) -> bytes | None:
        """Build an SSE frame carrying the parsed tool calls as delta.tool_calls.

        Returns ``None`` if there are no calls to emit.
        """
        if not parsed_calls:
            return None
        # OpenAI stream spec: each tool_calls delta carries an incremental
        # index, an id, type, and function name/arguments. Our rescue
        # arrived as a single assembled block, so we emit it whole — clients
        # (including OMP) accept a single-frame tool_call just fine.
        openai_calls: list[dict[str, Any]] = []
        for index, call in enumerate(parsed_calls):
            fn = call.get("function") or {}
            name = fn.get("name", "")
            args = fn.get("arguments", "{}")
            if not isinstance(args, str):
                args = json.dumps(args, ensure_ascii=False)
            # Text-encoded calls bypass the native-delta restoration loop
            # below. Restore sealed values before emitting the recovered
            # arguments to OMP, just as we do for native tool-call deltas.
            if restorer is not None and hasattr(restorer, "restore_text"):
                args = restorer.restore_text(args, json_escape=True)
            cid = call.get("id") or f"call_{index}_{hashlib.sha1(name.encode()).hexdigest()[:10]}"
            openai_calls.append(
                {
                    "index": index,
                    "id": str(cid),
                    "type": "function",
                    "function": {"name": name, "arguments": args},
                }
            )
        delta = {"role": "assistant", "tool_calls": openai_calls}
        chunk = {
            **template_obj,
            "choices": [{"index": 0, "delta": delta, "finish_reason": None}],
        }
        # Strip template choices/role — caller already set them above.
        chunk.pop("choices", None)
        chunk = {
            "id": template_obj.get("id") or f"chatcmpl-{secrets.token_hex(14)}",
            "object": "chat.completion.chunk",
            "model": template_obj.get("model") or "tusker-gateway",
            "choices": [{"index": 0, "delta": delta, "finish_reason": None}],
        }
        return f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n".encode()

    async for chunk in raw_stream:
        buffer += chunk
        while True:
            frame, remainder = split_sse_frame(buffer)
            if frame is None:
                break
            buffer = remainder
            framed = frame + b"\n\n"
            stripped = frame.strip()
            # Pass through non-data frames as-is (comments, empty)
            if not stripped.startswith(b"data: "):
                yield framed
                continue
            # Pass through [DONE] sentinel as-is
            if stripped == b"data: [DONE]":
                tool_stripper.flush()
                for tail_frame in _legacy_tail_frames():
                    yield tail_frame
                if not saw_finish_reason:
                    yield _finish_frame()
                saw_done = True
                # Emit any pending blocks the upstream never got to close
                # before [DONE]. If we accumulated an unclosed block, drop
                # it (it never completed) but still pass [DONE] through.
                yield framed
                continue
            try:
                payload = sse_data_payload(frame)
                obj = json.loads(payload) if payload is not None else None
            except (json.JSONDecodeError, UnicodeDecodeError):
                yield framed
                continue
            choices = obj.get("choices")
            if not isinstance(choices, list) or not choices:
                yield framed
                continue
            choice = choices[0]
            delta = choice.get("delta") or {}
            fr = choice.get("finish_reason")
            if fr:
                saw_finish_reason = True
            raw_content = delta.get("content")
            reasoning_content = delta.get("reasoning_content")
            # Preserve the OpenAI-compatible reasoning channel for modern OMP.
            # OMP consumes reasoning_content as thinking and may replay it for
            # DeepSeek/tool-call continuations. Never duplicate it into content.
            # The main stream normalizer also sanitizes tool markup in both
            # channels; this legacy path only preserves the wire boundary.
            has_content = isinstance(raw_content, str) and bool(raw_content)
            tc = delta.get("tool_calls")
            if not tc:
                legacy_calls = _legacy_function_call_delta(delta, choice_index=0)
                if legacy_calls is not None:
                    tc = legacy_calls
                    delta.pop("function_call", None)
                    delta["tool_calls"] = tc
            has_tools = bool(tc) and isinstance(tc, list) and len(tc) > 0
            # Strip XML/Markdown tool-call markup from content deltas using
            # a stateful stripper so markup spanning multiple streamed chunks
            # is still recognized and dropped. We always call feed() when
            # there's content — even if this chunk contains no `<` — so the
            # stripper's carry (a partial opener from the previous chunk)
            # gets reassembled with this chunk's content.
            if has_content:
                cleaned = tool_stripper.feed(raw_content)
                # Content carries through its own per-choice restorer so a
                # reasoning delta split across frames cannot consume a
                # content-channel buffer.
                key = (int(choice.get("index", 0) or 0), "content")
                buf = _field_restorers.get(key)
                if buf is None and restorer is not None:
                    buf = _BufferedRestorer(tokenizer=restorer)
                    _field_restorers[key] = buf
                cleaned = buf.feed(cleaned) if buf is not None else cleaned
                if not cleaned and has_tools:
                    delta = {k: v for k, v in delta.items() if k != "content"}
                else:
                    delta = {**delta, "content": cleaned}
            # Reasoning carries through its own per-choice restorer,
            # independent of whether this frame also has content.
            reasoning_key = (int(choice.get("index", 0) or 0), "reasoning_content")
            reasoning_buf = _field_restorers.get(reasoning_key)
            if isinstance(reasoning_content, str) and reasoning_content:
                if reasoning_buf is None and restorer is not None:
                    reasoning_buf = _BufferedRestorer(tokenizer=restorer)
                    _field_restorers[reasoning_key] = reasoning_buf
                if reasoning_buf is not None:
                    delta["reasoning_content"] = reasoning_buf.feed(reasoning_content)
            elif reasoning_buf is not None:
                probe = reasoning_buf.feed("")
                if probe:
                    delta["reasoning_content"] = probe
            # Restore redaction aliases carried inside streamed tool-call
            # arguments. Without this, format-preserving aliases survive to OMP
            # verbatim (the legacy path previously restored only content and
            # reasoning). Buffer per (choice, call index) so a token split
            # across deltas is held and restored once complete.
            if restorer is not None and isinstance(tc, list):
                for call in tc:
                    if not isinstance(call, dict):
                        continue
                    fn = call.get("function")
                    if not isinstance(fn, dict):
                        continue
                    arg = fn.get("arguments")
                    if not isinstance(arg, str) or not arg:
                        continue
                    key = (int(choice.get("index", 0) or 0), int(call.get("index", -1)))
                    buf = _arg_restorers.get(key)
                    if buf is None:
                        buf = _BufferedRestorer(tokenizer=restorer, json_escape=True)
                        _arg_restorers[key] = buf
                    fn["arguments"] = buf.feed(arg)
                if isinstance(delta.get("tool_calls"), list):
                    delta["tool_calls"] = tc

            # Replace delta in choice and obj for downstream re-emission.
            new_choice = {**choice, "delta": delta}
            new_obj = {**obj, "choices": [new_choice, *choices[1:]]}
            # Split if chunk has BOTH content/tools AND finish_reason
            if fr and (bool(delta.get("content")) or bool(delta.get("reasoning_content")) or has_tools):
                if bool(delta.get("content")) or bool(delta.get("reasoning_content")):
                    content_delta = {
                        k: v for k, v in delta.items() if k not in ("role", "tool_calls")
                    }
                    content_obj = {
                        **new_obj,
                        "choices": [{**new_choice, "delta": content_delta, "finish_reason": None}],
                    }
                    yield f"data: {json.dumps(content_obj, ensure_ascii=False)}\n\n".encode()
                if has_tools:
                    tools_only = {"role": delta.get("role"), "tool_calls": tc}
                    tools_obj = {
                        **new_obj,
                        "choices": [{**new_choice, "delta": tools_only, "finish_reason": None}],
                    }
                    yield f"data: {json.dumps(tools_obj, ensure_ascii=False)}\n\n".encode()
                # Any tail held by this choice's restorers must precede the
                # finish frame; clients treat finish as terminal.
                for tail_frame in _legacy_tail_frames():
                    yield tail_frame
                finish_obj = {
                    **new_obj,
                    "choices": [{**new_choice, "delta": {}, "finish_reason": fr}],
                }
                yield f"data: {json.dumps(finish_obj, ensure_ascii=False)}\n\n".encode()
            else:
                yield f"data: {json.dumps(new_obj, ensure_ascii=False)}\n\n".encode()
            # After emitting the cleaned content frame, drain any complete
            # bare <function=...>...</function> blocks the stripper
            # collected while processing this chunk.
            #
            # Well-formed blocks (those with at least one
            # <parameter=k>v</parameter> sibling) are promoted into a
            # structured delta.tool_calls frame so OMP receives a real
            # tool_calls array.
            #
            # Malformed blocks (model wrote prose inside an unclosed
            # function block, or emitted a function block with no
            # arguments) are dropped from the tool_calls promotion, but
            # their inner prose between <function=...> and </function> is
            # extracted and emitted as ordinary text content so OMP still
            # sees what the model actually said.
            for block, had_params in tool_stripper.drain_pending_blocks():
                if had_params:
                    parsed = parse_text_tool_calls(block)
                    tool_frame = _tool_calls_frame(parsed, new_obj)
                    if tool_frame is not None:
                        yield tool_frame
                else:
                    prose = _extract_inner_prose(block)
                    if prose:
                        # Emit as a content frame after the (already-emitted)
                        # main content frame, so OMP renders it inline.
                        yield _content_frame(prose, new_obj)
    # Flush any remaining partial frame in the buffer
    if buffer.strip():
        yield buffer
    # Upstream ended without a finish chunk: drain every still-held restorer
    # tail, then synthesize a stop frame.
    for tail_frame in _legacy_tail_frames():
        yield tail_frame
    # If the upstream ended without ever emitting a finish_reason, OMP
    # surfaces this as "stream closed before a finish_reason was received".
    # Synthesize a stop chunk so the client always has a clean termination.
    # Skip if the upstream already sent its own [DONE] (which implies it
    # terminated cleanly) to avoid emitting a chunk after the sentinel.
    if not saw_finish_reason and not saw_done:
        yield _finish_frame()


def _normalize_native_stream_tool_calls(
    raw_calls: Any,
    *,
    choice_index: int,
    call_indices: dict[tuple[int, str], int],
    position_indices: dict[tuple[int, int], int],
    index_owners: dict[tuple[int, int], str],
    index_names: dict[tuple[int, int], str],
    next_indices: dict[int, int],
) -> list[dict[str, Any]]:
    """Give native streamed tool calls stable per-choice indexes.

    OpenAI-compatible providers are expected to include ``index`` on every
    streamed tool-call delta, but several otherwise usable providers omit it.
    Passing those deltas through makes clients merge adjacent calls: a later
    call's name is paired with the earlier call's arguments. Prefer an
    explicit index, use the call id when available, and fall back to the
    position only for id-less continuation fragments.
    """
    if not isinstance(raw_calls, list):
        return []

    def allocate() -> int:
        candidate = next_indices.get(choice_index, 0)
        while (choice_index, candidate) in index_owners:
            candidate += 1
        next_indices[choice_index] = candidate + 1
        return candidate

    normalized: list[dict[str, Any]] = []
    used_in_frame: set[int] = set()
    for position, raw_call in enumerate(raw_calls):
        if not isinstance(raw_call, dict):
            continue
        call = dict(raw_call)
        function = raw_call.get("function")
        function_copy = dict(function) if isinstance(function, dict) else {}
        call["function"] = function_copy

        raw_id = raw_call.get("id") or raw_call.get("call_id")
        call_id = str(raw_id).strip() if raw_id is not None else ""
        known_index = call_indices.get((choice_index, call_id)) if call_id else None

        explicit_index: int | None = None
        if raw_call.get("index") is not None:
            try:
                explicit_index = int(raw_call["index"])
            except (TypeError, ValueError):
                explicit_index = None

        call_name = str(function_copy.get("name") or "").strip()
        index = known_index
        if index is None and explicit_index is not None:
            owner = index_owners.get((choice_index, explicit_index))
            if explicit_index not in used_in_frame and (
                not owner
                or owner == call_id
                or (
                    owner.startswith("call_stream_")
                    and (not call_name or index_names.get((choice_index, explicit_index)) == call_name)
                )
            ):
                index = explicit_index

        if index is None and call_id:
            index = allocate()

        if index is None:
            position_index = position_indices.get((choice_index, position))
            known_name = (
                index_names.get((choice_index, position_index))
                if position_index is not None
                else None
            )
            if position_index is not None and (
                not call_name or not known_name or known_name == call_name
            ):
                index = position_index
            else:
                index = allocate()

        effective_call_id = call_id
        if not effective_call_id:
            # Some OpenAI-compatible providers omit ids and names on the
            # first native delta. OMP requires an id or name on every delta;
            # keep the synthesized id stable by stream index. When the index
            # already belongs to an identified call, reuse that id so a
            # continuation delta cannot re-identify the call mid-stream.
            effective_call_id = index_owners.get(
                (choice_index, index)
            ) or f"call_stream_{choice_index}_{index}"
            call["id"] = effective_call_id

        used_in_frame.add(index)
        position_indices[(choice_index, position)] = index
        index_owners.setdefault((choice_index, index), effective_call_id)
        call_indices[(choice_index, effective_call_id)] = index
        if call_name:
            index_names[(choice_index, index)] = call_name
        next_indices[choice_index] = max(next_indices.get(choice_index, 0), index + 1)
        call["index"] = index
        normalized.append(call)
    return normalized


def _legacy_function_call_delta(
    delta: dict[str, Any],
    *,
    choice_index: int,
) -> list[dict[str, Any]] | None:
    """Adapt one legacy streamed ``function_call`` delta to ``tool_calls``.

    A few OpenAI-compatible providers still emit the pre-0613 singular
    ``delta.function_call`` shape.  Leaving it in the delta means every
    downstream adapter (and the Responses compatibility endpoint) silently
    loses the call.  Give the synthesized call a stable id so argument
    fragments stay associated with the same tool invocation.
    """
    legacy = delta.get("function_call")
    if not isinstance(legacy, dict):
        return None
    function = dict(legacy)
    call_id = str(
        legacy.get("id") or delta.get("tool_call_id") or f"call_legacy_{choice_index}"
    ).strip()
    function.pop("id", None)
    return [
        {
            "index": 0,
            "id": call_id,
            "type": "function",
            "function": function,
        }
    ]


def _emit_arg_tails(
    restorers: dict[tuple[int, int], "_BufferedRestorer"],
    *,
    choice_index: int | None,
    template: dict[str, Any] | None,
    new_choice: dict[str, Any] | None,
) -> Iterator[bytes]:
    """Emit one final `arguments` fragment per held tool-call restorer.

    Each per-index restorer is fed an empty probe. If the probe yields text,
    that text is the held tail of a still-unterminated token; the client
    receives it as the next arguments fragment (which OpenAI clients
    concatenate with the prior fragments to form the complete arguments
    string). If the restorer has nothing held, nothing is emitted for that
    index.

    When ``choice_index`` is given, only restorers for that choice are
    considered (per-event emission). When ``choice_index`` is ``None``,
    every still-held restorer is emitted grouped by its own choice index
    (end-of-stream fallback).
    """
    if not restorers:
        return
    by_choice: dict[int, list[dict[str, Any]]] = {}
    for (cidx, iidx), buf in restorers.items():
        if choice_index is not None and cidx != choice_index:
            continue
        tail = buf.flush()
        if not tail:
            continue
        by_choice.setdefault(cidx, []).append({"index": iidx, "function": {"arguments": tail}})
    for cidx, calls in by_choice.items():
        if template is not None and new_choice is not None:
            obj = template
            choice = new_choice
        else:
            obj = {"id": f"chatcmpl-restore-{secrets.token_hex(8)}", "object": "chat.completion.chunk", "model": "tusker-gateway"}
            choice = {"index": cidx, "delta": {}, "finish_reason": None}
        yield f"data: {json.dumps({**obj, 'choices': [{**choice, 'delta': {'role': 'assistant', 'tool_calls': calls}, 'finish_reason': None}]}, ensure_ascii=False)}\n\n".encode()


def _split_misindexed_argument_text(text: str) -> tuple[str, str]:
    """Split orphan argument bytes into a leading prefix and a whole JSON call.

    The 2026-11-27 ``syn:small:vision`` turn put the opening ``{"`` of one
    call and the complete JSON of the next call under a single nameless index.
    Prepending the whole buffer to the first call would therefore corrupt both:
    return the part that prefixes an existing call and, when present, the
    complete JSON object that belongs to a later call with empty arguments.
    """
    if not text:
        return "", ""
    decoder = json.JSONDecoder()
    for offset, char in enumerate(text):
        if char not in "{[":
            continue
        try:
            value, end = decoder.raw_decode(text, offset)
        except ValueError:
            continue
        if isinstance(value, (dict, list)) and not text[end:].strip():
            return text[:offset], text[offset:end]
    return text, ""


def _repair_deferred_tool_frames(
    frames: list[bytes],
    *,
    provider: str | None,
    model: str | None,
    request_id: str | None,
) -> list[bytes]:
    """Place orphaned argument deltas before the identified calls they belong to.

    OpenCode assembles streamed tool calls by ``index``. When a provider emits
    argument bytes under a nameless index (observed with ``syn:small:vision``
    mapping to Inkling 2 Mini, 2026-11-27), the client sees a ``Tool  not
    found`` call plus a body fragment that is not valid JSON, and every tool
    turn fails. Tool frames are deferred until the terminal so they can be
    rewritten here: orphan text moves to the front of the call whose arguments
    are missing their opening, a second JSON object moves to the next call with
    empty arguments, and the orphan delta itself is dropped.
    """
    if not frames:
        return []

    parsed: list[tuple[dict[str, Any] | None, dict[str, Any] | None, dict[str, Any] | None]] = []
    entries: dict[tuple[int, int], dict[str, Any]] = {}
    for frame in frames:
        stripped = frame.strip()
        obj: dict[str, Any] | None = None
        choice: dict[str, Any] | None = None
        delta: dict[str, Any] | None = None
        if stripped.startswith(b"data: ") and stripped[6:] != b"[DONE]":
            try:
                candidate = json.loads(stripped[6:])
            except (json.JSONDecodeError, UnicodeDecodeError):
                candidate = None
            if isinstance(candidate, dict):
                obj = candidate
                choices = candidate.get("choices")
                if isinstance(choices, list) and choices and isinstance(choices[0], dict):
                    choice = choices[0]
                    maybe_delta = choice.get("delta")
                    if isinstance(maybe_delta, dict):
                        delta = maybe_delta
        parsed.append((obj, choice, delta))
        if delta is None or choice is None:
            continue
        try:
            choice_index = int(choice.get("index", 0) or 0)
        except (TypeError, ValueError):
            choice_index = 0
        for raw in delta.get("tool_calls") or []:
            if not isinstance(raw, dict):
                continue
            function = raw.get("function")
            function = function if isinstance(function, dict) else {}
            try:
                call_index = int(raw.get("index", 0) or 0)
            except (TypeError, ValueError):
                call_index = 0
            key = (choice_index, call_index)
            entry = entries.setdefault(key, {"id": "", "name": "", "parts": []})
            entry["id"] = entry["id"] or str(raw.get("id") or "")
            entry["name"] = entry["name"] or str(function.get("name") or "")
            arguments = function.get("arguments")
            if isinstance(arguments, str) and arguments:
                entry["parts"].append(arguments)

    identified = [
        key for key, entry in sorted(entries.items()) if entry["name"]
    ]
    orphaned = [
        key for key, entry in sorted(entries.items())
        if not entry["name"] and entry["parts"]
    ]
    repaired: list[str] = []
    for key in orphaned:
        entry = entries[key]
        prefix, completion = _split_misindexed_argument_text("".join(entry["parts"]))
        if prefix:
            target = next(
                (
                    candidate for candidate in identified
                    if candidate[0] == key[0]
                    and not "".join(entries[candidate]["parts"]).lstrip().startswith(("{", "["))
                ),
                None,
            )
            if target is not None:
                target_parts = entries[target]["parts"]
                if target_parts:
                    target_parts[0] = prefix + target_parts[0]
                else:
                    target_parts.append(prefix)
                repaired.append(f"{key[1]}->{target[1]}:prefix")
        if completion:
            target = next(
                (
                    candidate for candidate in identified
                    if candidate[0] == key[0]
                    and candidate[1] > key[1]
                    and not "".join(entries[candidate]["parts"])
                ),
                None,
            )
            if target is not None:
                target_parts = entries[target]["parts"]
                if target_parts:
                    target_parts[0] = completion + target_parts[0]
                else:
                    target_parts.append(completion)
                repaired.append(f"{key[1]}->{target[1]}:complete")

    if repaired:
        logger.info(
            "repaired mis-indexed streamed tool arguments provider=%s model=%s "
            "request_id=%s ranges=%s",
            provider or "unknown",
            model or "unknown",
            request_id or "unknown",
            ",".join(repaired),
        )

    dropped = set(orphaned)
    remaining = {
        key: list(entry["parts"])
        for key, entry in entries.items()
        if key not in dropped
    }
    output: list[bytes] = []
    for frame, (obj, choice, delta) in zip(frames, parsed):
        if obj is None or choice is None or delta is None:
            output.append(frame)
            continue
        raw_calls = delta.get("tool_calls")
        if not isinstance(raw_calls, list):
            output.append(f"data: {json.dumps(obj, ensure_ascii=False)}\n\n".encode())
            continue
        kept: list[dict[str, Any]] = []
        try:
            choice_index = int(choice.get("index", 0) or 0)
        except (TypeError, ValueError):
            choice_index = 0
        for raw in raw_calls:
            if not isinstance(raw, dict):
                kept.append(raw)
                continue
            try:
                call_index = int(raw.get("index", 0) or 0)
            except (TypeError, ValueError):
                call_index = 0
            key = (choice_index, call_index)
            if key in dropped:
                continue
            function = dict(raw.get("function") or {})
            parts = remaining.get(key) or []
            arguments = parts.pop(0) if parts else ""
            if arguments:
                function["arguments"] = arguments
            else:
                function.pop("arguments", None)
            kept.append({**raw, "function": function})
        if kept:
            delta["tool_calls"] = kept
        else:
            delta.pop("tool_calls", None)
        if not delta and choice.get("finish_reason") is None:
            continue
        output.append(f"data: {json.dumps(obj, ensure_ascii=False)}\n\n".encode())
    return output


async def _normalize_stream(
    raw_stream: AsyncIterator[bytes],
    *,
    provider: str | None = None,
    model: str | None = None,
    request_id: str | None = None,
    tools_requested: bool = False,
    require_tool_call: bool = False,
    detect_repeated_reasoning: bool = False,
    restorer: Any | None = None,
    allowed_tool_names: Collection[str] | None = None,
) -> AsyncIterator[bytes]:
    """Sanitize and normalize a provider's OpenAI-compatible SSE stream.

    The upstream iterator is intentionally normalized at the last boundary
    before client output. This covers providers that send tool XML in
    ``delta.content``, providers that send native ``tool_calls`` plus a
    duplicate XML copy, and providers that put ``finish_reason`` in the same
    event as the call. When ``tools_requested`` is true, an executable-looking
    envelope that cannot be parsed is rejected instead of being silently
    downgraded to a successful prose response.
    """
    from tusker_gateway.tool_formats import (
        parse_text_tool_calls,
        strip_tool_text,
        tool_markup_has_opening,
        tool_diagnostics_enabled,
        tool_markup_kinds,
    )

    from tusker_gateway.stream_diagnostics import (
        append_response_capture,
        store_unusable_stream_capture,
        stream_capture_enabled,
    )

    # Bounded copy of the raw upstream bytes. Retained only so a rejected turn
    # stays auditable: the client never sees the failure once the stream is
    # re-dispatched, so the provider's actual bytes are the only evidence left.
    raw_capture: bytearray | None = bytearray() if stream_capture_enabled() else None

    buffer = b""
    stream_diag: dict[str, Any] = {
        "chunks": 0,
        "upstream_bytes": 0,
        "frames": 0,
        "data_events": 0,
        "non_data_frames": 0,
        "invalid_json_events": 0,
        "empty_choice_events": 0,
        "delta_fields": {},
        "content_chars": 0,
        "tool_call_deltas": 0,
    }
    tool_stripper = _ToolCallStripper(allowed_tool_names)
    # Per-tool-call argument restorer: streamed arguments may be tokenized
    # upstream and split across many deltas. OpenAI clients concatenate the
    # `arguments` fragments they receive, so each fragment is replaced with
    # the restored text that is safe to emit (an unterminated `[TUSKER:`
    # prefix is held back), and the held tail is emitted as one more
    # arguments fragment before the finish_reason chunk.
    _arg_restorers: dict[tuple[int, int], _BufferedRestorer] = {}
    # Content and reasoning are independent OpenAI delta channels. Never
    # share a carry buffer between them: a split token in one channel must
    # not consume bytes from the other.
    _field_restorers: dict[tuple[int, str], _BufferedRestorer] = {}
    saw_finish_reason = False
    saw_done = False
    saw_tool_call = False
    saw_tool_markup = False
    saw_tool_markup_opening = False
    # Tracks how much streamed content the client will render as text rather
    # than as leaked reasoning. MiniMax-M3 and friends stream their thinking
    # in the content channel, so "content was seen" does not mean "the client
    # has something to show".
    inband_thinking = InbandThinkingTracker()
    reasoning_window = ""
    promoted_reasoning_window = ""
    reasoning_chars = 0
    promoted_reasoning_chars = 0
    pending_reasoning_cycle: tuple[int, int, str, str, str] | None = None
    emitted_finish_reason: str | None = None
    native_call_indices: dict[tuple[int, str], int] = {}
    native_position_indices: dict[tuple[int, int], int] = {}
    native_index_owners: dict[tuple[int, int], str] = {}
    native_index_names: dict[tuple[int, int], str] = {}
    native_next_indices: dict[int, int] = {}
    # Tool frames are held until the terminal so mis-indexed argument
    # fragments can be moved to the call they belong to before client output.
    deferred_tool_frames: list[bytes] = []
    synthetic_tool_call_sequence = 0
    last_tool_diagnostics_signature: tuple[Any, ...] | None = None


    def capture_rejection(reason: str) -> None:
        """Persist the exact bytes behind a rejected turn.

        The text can carry prompt-derived material, so it goes to the private
        capture directory instead of the log line, together with the verdict
        counters that justified the rejection.
        """
        if raw_capture is None:
            return
        name = store_unusable_stream_capture(
            request_id=request_id,
            provider=provider or "unknown",
            model=model or "unknown",
            reason=reason,
            response=bytes(raw_capture),
            verdict={
                "reasoning_chars": reasoning_chars,
                "content_chars": stream_diag["content_chars"],
                "chunks": stream_diag["chunks"],
                "upstream_bytes": stream_diag["upstream_bytes"],
                "frames": stream_diag["frames"],
                "data_events": stream_diag["data_events"],
                "non_data_frames": stream_diag["non_data_frames"],
                "invalid_json_events": stream_diag["invalid_json_events"],
                "empty_choice_events": stream_diag["empty_choice_events"],
                "delta_fields": sorted(stream_diag["delta_fields"]),
                "tool_call_deltas": stream_diag["tool_call_deltas"],
                "finish_reason": emitted_finish_reason,
                "saw_finish": saw_finish_reason,
                "saw_done": saw_done,
                "buffer_bytes": len(buffer),
                "tools_requested": tools_requested,
            },
        )
        if name:
            logger.warning(
                "unusable stream capture request_id=%s provider=%s model=%s "
                "reason=%s capture=%s",
                request_id or "unknown",
                provider or "unknown",
                model or "unknown",
                reason,
                name,
            )

    def malformed_tool_error() -> MalformedToolCallError:
        marker_types = tuple(sorted(tool_markup_seen)) or ("unknown",)
        logger.warning(
            "malformed tool response rejected provider=%s model=%s request_id=%s marker_types=%s",
            provider or "unknown",
            model or "unknown",
            request_id or "unknown",
            ",".join(marker_types),
        )
        return MalformedToolCallError(marker_types=marker_types)

    def required_tool_error() -> RequiredToolCallError:
        logger.warning(
            "required tool response rejected provider=%s model=%s request_id=%s",
            provider or "unknown",
            model or "unknown",
            request_id or "unknown",
        )
        return RequiredToolCallError()

    def unusable_tool_error(reason: str) -> UnusableToolResponseError:
        # A turn with neither reasoning nor visible content is an actually
        # empty response: route-level evidence that may be quarantined after
        # pre-visible failover. A reasoning-only turn is request-scoped.
        empty_response = (
            reason == "reasoning_only_or_empty"
            and emitted_finish_reason != "length"
            and reasoning_chars == 0
            and stream_diag["content_chars"] == 0
        )
        if reason == "reasoning_only_or_empty" and emitted_finish_reason == "length":
            # The route ran out of room (prompt filled the window or
            # max_tokens was tiny) before answering; that is a property of
            # this request, not evidence the model breaks the tool contract.
            reason = "output_budget_exhausted"
        logger.warning(
            "unusable tool response rejected provider=%s model=%s request_id=%s reason=%s "
            "reasoning_chars=%d content_chars=%d chunks=%d upstream_bytes=%d frames=%d "
            "data_events=%d non_data_frames=%d invalid_json_events=%d empty_choice_events=%d "
            "delta_fields=%s tool_call_deltas=%d finish_reason=%s saw_finish=%s saw_done=%s "
            "buffer_bytes=%d",
            provider or "unknown",
            model or "unknown",
            request_id or "unknown",
            reason,
            reasoning_chars,
            stream_diag["content_chars"],
            stream_diag["chunks"],
            stream_diag["upstream_bytes"],
            stream_diag["frames"],
            stream_diag["data_events"],
            stream_diag["non_data_frames"],
            stream_diag["invalid_json_events"],
            stream_diag["empty_choice_events"],
            ",".join(sorted(stream_diag["delta_fields"]))[:300] or "none",
            stream_diag["tool_call_deltas"],
            emitted_finish_reason or "none",
            saw_finish_reason,
            saw_done,
            len(buffer),
        )
        capture_rejection(reason)
        return UnusableToolResponseError(
            reason=reason,
            reasoning_chars=reasoning_chars,
            empty_response=empty_response,
        )

    tool_markup_seen: set[str] = set()

    def _text_tail_frames(choice: int | None = None):
        # Drain in insertion order, before any terminal event. Never discard
        # buffered plaintext or emit it after finish_reason.
        for (idx, field), buf in list(_field_restorers.items()):
            if choice is not None and idx != choice:
                continue
            tail = buf.flush()
            if tail:
                yield ("data: " + json.dumps({
                    "object": "chat.completion.chunk", "model": model,
                    "choices": [{"index": idx, "delta": {field: tail}, "finish_reason": None}],
                }, ensure_ascii=False) + "\n\n").encode()

    def finish_frame(reason: str) -> bytes:
        return sse_frame(format_openai_chunk(finish_reason=reason, model=model))

    def empty_stream_error() -> ProviderEmptyStreamError:
        logger.warning(
            "empty provider stream provider=%s model=%s request_id=%s saw_finish=%s saw_done=%s",
            provider or "unknown",
            model or "unknown",
            request_id or "unknown",
            saw_finish_reason,
            saw_done,
        )
        capture_rejection("empty_stream")
        return ProviderEmptyStreamError(
            provider=provider or "unknown",
            model=model or "unknown",
        )

    def tool_calls_frame(
        parsed_calls: list[dict[str, Any]],
        template_obj: dict[str, Any],
    ) -> bytes | None:
        nonlocal synthetic_tool_call_sequence
        if not parsed_calls:
            return None
        openai_calls: list[dict[str, Any]] = []
        for index, call in enumerate(parsed_calls):
            fn = call.get("function") or {}
            name = str(fn.get("name") or "")
            args = fn.get("arguments", "{}")
            if not isinstance(args, str):
                args = json.dumps(args, ensure_ascii=False)
            # Text-encoded calls bypass the native-delta restoration loop
            # below. Restore sealed values before emitting recovered
            # arguments to OMP, just as we do for native tool-call deltas.
            if restorer is not None and hasattr(restorer, "restore_text"):
                args = restorer.restore_text(args, json_escape=True)
            cid = call.get("id") or (
                f"call_text_{synthetic_tool_call_sequence}_{hashlib.sha1(name.encode()).hexdigest()[:10]}"
            )
            synthetic_tool_call_sequence += 1
            openai_calls.append(
                {
                    "index": index,
                    "id": str(cid),
                    "type": "function",
                    "function": {"name": name, "arguments": args},
                }
            )
        openai_calls = _normalize_native_stream_tool_calls(
            openai_calls,
            choice_index=0,
            call_indices=native_call_indices,
            position_indices=native_position_indices,
            index_owners=native_index_owners,
            index_names=native_index_names,
            next_indices=native_next_indices,
        )
        return sse_frame(
            {
                "id": template_obj.get("id") or f"chatcmpl-{secrets.token_hex(14)}",
                "object": "chat.completion.chunk",
                "model": template_obj.get("model") or model or "tusker-gateway",
                "choices": [
                    {
                        "index": 0,
                        "delta": {"role": "assistant", "tool_calls": openai_calls},
                        "finish_reason": None,
                    }
                ],
            }
        )

    async def diagnostic_raw_stream() -> AsyncIterator[bytes]:
        try:
            async for upstream_chunk in raw_stream:
                # RemoteCLIAdapter yields already-decoded str lines while HTTP
                # adapters yield bytes. The stream loop below and the response
                # capture both operate on bytes; normalizing here keeps a CLI
                # worker chunk from raising a TypeError in bytearray.extend
                # when turn capture is enabled.
                if isinstance(upstream_chunk, str):
                    upstream_chunk = upstream_chunk.encode("utf-8", errors="replace")
                stream_diag["chunks"] += 1
                stream_diag["upstream_bytes"] += len(upstream_chunk)
                append_response_capture(raw_capture, upstream_chunk)
                yield upstream_chunk
        except Exception as exc:
            logger.warning(
                "provider SSE source failed provider=%s model=%s request_id=%s "
                "error_type=%s chunks=%d upstream_bytes=%d frames=%d data_events=%d "
                "content_chars=%d reasoning_chars=%d tool_call_deltas=%d "
                "finish_reason=%s saw_finish=%s saw_done=%s buffer_bytes=%d",
                provider or "unknown",
                model or "unknown",
                request_id or "unknown",
                type(exc).__name__,
                stream_diag["chunks"],
                stream_diag["upstream_bytes"],
                stream_diag["frames"],
                stream_diag["data_events"],
                stream_diag["content_chars"],
                reasoning_chars,
                stream_diag["tool_call_deltas"],
                emitted_finish_reason or "none",
                saw_finish_reason,
                saw_done,
                len(buffer),
            )
            # Re-raise transport-level failures (peer reset, broken pipe,
            # truncated body) as ProviderStreamClosedError so the outer
            # stream-loop catch distinguishes "upstream closed" (vLLM /
            # OpenRouter-style error frame + [DONE]) from "client
            # disconnected" (silent teardown + budget refund). Domain
            # exceptions like ProviderError / ProviderCapacityError must
            # pass through unchanged so the existing sanitized-error
            # classification still surfaces the right code.
            # Only wrap the *transport-level* "peer closed" exceptions.
            # asyncio.TimeoutError / asyncio.IncompleteReadError have other
            # call sites in the stream loop (per-attempt idle budget, pool
            # fallback) and must pass through so pre-visible failover and
            # 504 status mapping keep working.
            # asyncio.TimeoutError is an OSError subclass in Python 3.11+
            # but it has its own call site in the per-attempt idle budget,
            # so it must not be wrapped here. OSError is also intentionally
            # excluded as a *class*: a bare OSError from a downstream
            # adapter carries a different meaning and should pass through
            # to its handler. aiohttp.ClientPayloadError is the exception
            # aiohttp actually raises for a truncated SSE body (both a TCP
            # abort and an RST surface as it, verified against aiohttp
            # 3.13.3), so it is wrapped explicitly — it is not a
            # ConnectionError subclass.
            if isinstance(
                exc,
                (
                    ConnectionResetError,
                    ConnectionError,
                    BrokenPipeError,
                    ClientPayloadError,
                ),
            ):
                raise ProviderStreamClosedError(
                    provider=provider or "unknown",
                    model=model or "unknown",
                    detail=f"{type(exc).__name__}: {exc}"[:300],
                ) from exc
            raise
        finally:
            await _close_async_iterator(raw_stream)

    async for chunk in diagnostic_raw_stream():
        buffer += chunk
        while True:
            frame, remainder = split_sse_frame(buffer)
            if frame is None:
                break
            buffer = remainder
            if not frame.strip():
                continue
            stream_diag["frames"] += 1
            framed = frame + b"\n\n"
            stripped = frame.strip()
            if not stripped.startswith(b"data: "):
                stream_diag["non_data_frames"] += 1
                yield framed
                continue
            stream_diag["data_events"] += 1
            if stripped == b"data: [DONE]":
                tool_stripper.flush()
                # Drain every per-field restorer before synthesizing the
                # finish frame below; a tail emitted after finish would
                # violate the OpenAI terminal-frame contract.
                for tail_frame in _text_tail_frames():
                    yield tail_frame
                for tail_frame in _emit_arg_tails(
                    _arg_restorers, choice_index=None, template=None, new_choice=None
                ):
                    yield tail_frame
                if require_tool_call and not saw_tool_call:
                    raise required_tool_error()
                if tools_requested and saw_tool_markup_opening and not saw_tool_call:
                    raise malformed_tool_error()
                if tools_requested and not saw_tool_call and not inband_thinking.has_visible_text:
                    if not saw_tool_markup or saw_tool_markup_opening:
                        raise unusable_tool_error("reasoning_only_or_empty")
                if not tools_requested and not saw_tool_call and not inband_thinking.has_visible_text:
                    raise empty_stream_error()
                if emitted_finish_reason is None:
                    emitted_finish_reason = "tool_calls" if saw_tool_call else "stop"
                    yield finish_frame(emitted_finish_reason)
                saw_done = True
                # The HTTP handler owns the client-facing [DONE] sentinel.
                # Upstreams commonly send one or more of their own, and
                # forwarding those would produce duplicate sentinels.
                continue
            try:
                payload = sse_data_payload(frame)
                obj = json.loads(payload) if payload is not None else None
            except (json.JSONDecodeError, UnicodeDecodeError):
                stream_diag["invalid_json_events"] += 1
                # An invalid JSON event is not useful to an OpenAI client, but
                # preserving it is still preferable to silently changing the
                # provider stream.
                yield framed
                continue
            choices = obj.get("choices")
            if not isinstance(choices, list) or not choices:
                stream_diag["empty_choice_events"] += 1
                yield framed
                continue
            if tools_requested and len(choices) != 1:
                # Tool-envelope parsing is stateful per completion. Until the
                # gateway maintains isolated parser state for every choice,
                # accepting a multi-choice tool stream would leave later
                # choices unsanitized or cross-wire their calls.
                raise ToolCallContractError(reason="multiple_stream_choices")
            choice = choices[0]
            if not isinstance(choice, dict):
                yield frame
                continue
            try:
                choice_index = int(choice.get("index", 0))
            except (TypeError, ValueError):
                choice_index = 0
            delta = dict(choice.get("delta") or {})
            for field_name in delta:
                if len(stream_diag["delta_fields"]) < 40 or field_name in stream_diag["delta_fields"]:
                    stream_diag["delta_fields"][field_name] = True
            if isinstance(delta.get("content"), str):
                stream_diag["content_chars"] += len(delta["content"])
            if isinstance(delta.get("tool_calls"), list):
                stream_diag["tool_call_deltas"] += len(delta["tool_calls"])
            upstream_finish_reason = choice.get("finish_reason")
            if upstream_finish_reason:
                saw_finish_reason = True
            # A few OpenRouter providers emit a second terminal event (often
            # the usage-bearing event) with the same finish reason. Preserve
            # any useful payload, but never expose a second terminal chunk.
            fr = upstream_finish_reason if emitted_finish_reason is None else None

            raw_content = delta.get("content")
            reasoning_content = delta.get("reasoning_content")
            promoted_reasoning = (
                reasoning_content if isinstance(reasoning_content, str) else ""
            )
            # Normalize provider reasoning aliases into one stable OMP-facing
            # reasoning_content channel, never ordinary assistant content.
            # OMP handles this channel as thinking and retains it for tool
            # replay. Keep the original raw content independent.
            if not isinstance(reasoning_content, str) or not reasoning_content:
                for alias in ("reasoning", "reasoning_text"):
                    candidate = delta.get(alias)
                    if isinstance(candidate, str) and candidate:
                        reasoning_content = candidate
                        delta["reasoning_content"] = candidate
                        break
            # OMP prefers reasoning_content; remove duplicated aliases so it
            # cannot render the same thinking twice. The raw value remains
            # available to the sanitizer through reasoning_content.
            if isinstance(reasoning_content, str) and reasoning_content:
                for alias in ("reasoning", "reasoning_text"):
                    if delta.get(alias) == reasoning_content:
                        delta.pop(alias, None)

            auxiliary_sources: list[tuple[str, str]] = []
            if isinstance(reasoning_content, str) and reasoning_content:
                auxiliary_sources.append(("reasoning_content", reasoning_content))
            for field in _AUXILIARY_TEXT_FIELDS:
                value = delta.get(field)
                if isinstance(value, str) and value:
                    auxiliary_sources.append((field, value))

            if auxiliary_sources:
                # Native reasoning sits next to the text, so a bare reasoning
                # close tag later in the stream is a stray, not the end of an
                # implied thinking section.
                inband_thinking.note_other_content()

            details_text = _reasoning_details_text(delta.get("reasoning_details"))
            if details_text:
                # OpenRouter normally duplicates `reasoning` in this array.
                # Remove the duplicate from the client-facing delta so an
                # unsanitized copy cannot leak and OMP does not render it twice.
                if not auxiliary_sources:
                    auxiliary_sources.append(("reasoning", details_text))
                elif details_text != "".join(value for _, value in auxiliary_sources):
                    # If a provider puts additional text or the tool envelope
                    # only in the details array, inspect that copy as well.
                    # It is parsed for calls but never re-emitted as a second
                    # reasoning field.
                    auxiliary_sources.append(("reasoning_details", details_text))
                delta.pop("reasoning_details", None)

            raw_tc = delta.get("tool_calls")
            if not raw_tc:
                legacy_calls = _legacy_function_call_delta(
                    delta,
                    choice_index=choice_index,
                )
                if legacy_calls is not None:
                    raw_tc = legacy_calls
                    delta.pop("function_call", None)
            tc = (
                _normalize_native_stream_tool_calls(
                    raw_tc,
                    choice_index=choice_index,
                    call_indices=native_call_indices,
                    position_indices=native_position_indices,
                    index_owners=native_index_owners,
                    index_names=native_index_names,
                    next_indices=native_next_indices,
                )
                if isinstance(raw_tc, list)
                else raw_tc
            )
            if isinstance(raw_tc, list):
                delta["tool_calls"] = tc
            has_tools = isinstance(tc, list) and bool(tc)
            deferred_tc = None
            if has_tools:
                inband_thinking.note_other_content()
                # Hold native tool deltas until the terminal: mis-indexed
                # argument fragments can only be placed correctly once the
                # whole call stream is visible.
                deferred_tc = tc
                delta.pop("tool_calls", None)
            if restorer is not None and isinstance(tc, list):
                for call in tc:
                    if not isinstance(call, dict):
                        continue
                    fn = call.get("function")
                    if not isinstance(fn, dict):
                        continue
                    arg = fn.get("arguments")
                    if not isinstance(arg, str) or not arg:
                        continue
                    key = (choice_index, int(call.get("index", -1)))
                    buf = _arg_restorers.get(key)
                    if buf is None:
                        buf = _BufferedRestorer(tokenizer=restorer, json_escape=True)
                        _arg_restorers[key] = buf
                    # Replace the fragment with restored text; an incomplete
                    # token tail stays buffered and ships in the tail frame.
                    fn["arguments"] = buf.feed(arg)
            raw_texts: list[tuple[str, str]] = []
            if isinstance(raw_content, str) and raw_content:
                raw_texts.append(("content", raw_content))
            raw_texts.extend(auxiliary_sources)
            raw_marker_types = tuple(
                sorted({marker for _, value in raw_texts for marker in tool_markup_kinds(value)})
            )
            # Inkling-style self-closing tool calls are only markup when the
            # tag names a requested tool; the pattern is scoped accordingly.
            if tool_stripper._self_closing_tool_re is not None:
                if any(
                    tool_stripper._self_closing_tool_re.search(value)
                    for _, value in raw_texts
                ):
                    raw_marker_types = tuple(
                        sorted(set(raw_marker_types) | {"self_closing_tool_call"})
                    )
            if raw_marker_types:
                saw_tool_markup = True
                tool_markup_seen.update(raw_marker_types)
                if any(tool_markup_has_opening(value) for _, value in raw_texts):
                    saw_tool_markup_opening = True

            cleaned_content = ""
            cleaned_auxiliary: dict[str, str] = {}

            def clean_text(value: str, field: str) -> str:
                cleaned = tool_stripper.feed(value)
                # `strip_tool_text` strips outer whitespace, so only apply it
                # when the stateful pass left an actual markup hint. This
                # preserves token-boundary spaces in ordinary reasoning.
                if _TOOL_MARKUP_HINT_RE.search(cleaned):
                    cleaned = strip_tool_text(cleaned)
                if field == "content":
                    # Classify before the restorer, not after it: the
                    # restorer holds a trailing run back until the stream
                    # ends, so a short answer can reach the client only in
                    # the tail frame. What the client renders is the same
                    # text either way.
                    inband_thinking.feed(cleaned)
                if restorer is not None:
                    key = (choice_index, field)
                    buf = _field_restorers.get(key)
                    if buf is None:
                        buf = _BufferedRestorer(tokenizer=restorer)
                        _field_restorers[key] = buf
                    cleaned = buf.feed(cleaned)
                return cleaned

            has_content = isinstance(raw_content, str) and bool(raw_content)
            if has_content:
                cleaned_content = clean_text(raw_content, "content")
                if cleaned_content:
                    delta["content"] = cleaned_content
                else:
                    delta.pop("content", None)
            for field, value in auxiliary_sources:
                cleaned = clean_text(value, field)
                cleaned_auxiliary[field] = cleaned
                reasoning_chars += len(value)
                if field != "reasoning_details" and cleaned:
                    reasoning_window = (reasoning_window + cleaned)[-_REASONING_WINDOW_CHARS:]
                if field == "reasoning_details":
                    continue
                if cleaned:
                    delta[field] = cleaned
                else:
                    delta.pop(field, None)

            auxiliary_changed = any(
                cleaned_auxiliary.get(field, "") != value for field, value in auxiliary_sources
            )
            content_changed = isinstance(raw_content, str) and cleaned_content != raw_content
            if auxiliary_changed or content_changed:
                # Per-chunk in the worst case (providers that emit markup
                # in nearly every chunk): debug, not info, or one long
                # tool turn floods the INFO log with thousands of lines.
                logger.debug(
                    "assistant tool markup sanitized stream=true provider=%s model=%s request_id=%s marker_types=%s raw_chars=%d cleaned_chars=%d native_calls=%d fields=%s",
                    provider or "unknown",
                    model or "unknown",
                    request_id or "unknown",
                    ",".join(raw_marker_types) or "unknown",
                    sum(len(value) for _, value in raw_texts),
                    len(cleaned_content) + sum(len(value) for value in cleaned_auxiliary.values()),
                    len(tc) if isinstance(tc, list) else 0,
                    ",".join(field for field, _ in raw_texts) or "none",
                )

            new_choice = {**choice, "delta": delta, "finish_reason": fr}
            new_obj = {**obj, "choices": [new_choice, *choices[1:]]}

            pending_tool_frames: list[bytes] = []
            pending_prose_frames: list[bytes] = []
            text_calls_detected = 0
            # Native tool calls take precedence over a duplicate text copy.
            # The stripper still removes the text representation, but does
            # not make the client execute the same call twice.
            if not has_tools:
                for _, raw_text in raw_texts:
                    direct_text_calls = (
                        parse_text_tool_calls(
                            raw_text,
                            allowed_tool_names=allowed_tool_names,
                        )
                        if re.search(
                            r"\bTOOL_CALL\s*:\s*[\w.-]+\s*\(",
                            raw_text,
                            re.IGNORECASE,
                        )
                        else []
                    )
                    direct_frame = tool_calls_frame(direct_text_calls, new_obj)
                    text_calls_detected += len(direct_text_calls)
                    if direct_frame is not None:
                        pending_tool_frames.append(direct_frame)

            for block, eligible in tool_stripper.drain_pending_blocks():
                if eligible:
                    parsed = parse_text_tool_calls(
                        block,
                        allowed_tool_names=allowed_tool_names,
                    )
                    text_calls_detected += len(parsed)
                    if parsed:
                        if not has_tools:
                            tool_frame = tool_calls_frame(parsed, new_obj)
                            if tool_frame is not None:
                                pending_tool_frames.append(tool_frame)
                    else:
                        if require_tool_call and not has_tools and not saw_tool_call:
                            raise required_tool_error()
                        if tools_requested and not has_tools and not saw_tool_call:
                            raise malformed_tool_error()
                        # A wrapper can contain malformed markup or ordinary
                        # prose. Preserve the latter without forwarding the
                        # executable-looking envelope.
                        prose = _extract_inner_prose(block) or strip_tool_text(block)
                        if prose:
                            pending_prose_frames.append(_content_frame(prose, new_obj))
                            # The prose reaches the client as ordinary text.
                            inband_thinking.feed(prose)
                elif not eligible:
                    if require_tool_call and not has_tools and not saw_tool_call:
                        raise required_tool_error()
                    if tools_requested and not has_tools and not saw_tool_call:
                        raise malformed_tool_error()
                    prose = _extract_inner_prose(block)
                    if prose:
                        pending_prose_frames.append(_content_frame(prose, new_obj))
                        # The prose reaches the client as ordinary text.
                        inband_thinking.feed(prose)

            # Do this after draining complete blocks so a tool call that ends
            # the reasoning stream wins over the loop detector.
            if (
                detect_repeated_reasoning
                and not has_tools
                and not saw_tool_call
                and not pending_tool_frames
                and not saw_finish_reason
                and not saw_done
            ):
                cycle = _repeated_text_cycle(reasoning_window)
                cycle_source = "reasoning_fields"
                cycle_window = reasoning_window
                if cycle is None and promoted_reasoning:
                    promoted_reasoning_window = (
                        promoted_reasoning_window + promoted_reasoning
                    )[-_REASONING_WINDOW_CHARS:]
                    cycle = _repeated_text_cycle(promoted_reasoning_window)
                    cycle_source = "promoted_reasoning_content"
                    cycle_window = promoted_reasoning_window
                if cycle is not None:
                    cycle_chars, repeats = cycle
                    cycle_pattern = cycle_window[-cycle_chars:]
                    if (
                        pending_reasoning_cycle is not None
                        and pending_reasoning_cycle[0] == cycle_chars
                        and pending_reasoning_cycle[2] == cycle_pattern
                        and repeats > pending_reasoning_cycle[1]
                        and repeats * cycle_chars >= _REASONING_WINDOW_CHARS
                    ):
                        # The first match is only a suspicion. Let a model
                        # finish or break the pattern, but cap prolonged exact
                        # repetition so an infinite reasoning loop is bounded.
                        confirmed_cycle = True
                    else:
                        confirmed_cycle = False
                        pending_reasoning_cycle = (
                            cycle_chars,
                            repeats,
                            cycle_pattern,
                            cycle_source,
                            cycle_window,
                        )
                    if not confirmed_cycle:
                        cycle = None
                if cycle is not None:
                    cycle_chars, repeats = cycle
                    from tusker_gateway.stream_diagnostics import (
                        extract_cycle_text,
                        store_reasoning_cycle,
                    )

                    capture = store_reasoning_cycle(
                        extract_cycle_text(cycle_window, cycle_chars, repeats),
                        request_id=request_id,
                        provider=provider or "unknown",
                        model=model or "unknown",
                        source=cycle_source,
                        cycle_chars=cycle_chars,
                        repeats=repeats,
                    )
                    logger.warning(
                        "provider repeated stream cycle provider=%s model=%s request_id=%s "
                        "cycle_chars=%d repeats=%d chunks=%d upstream_bytes=%d frames=%d "
                        "data_events=%d content_chars=%d reasoning_chars=%d "
                        "promoted_reasoning_chars=%d cycle_source=%s capture=%s delta_fields=%s "
                        "tool_call_deltas=%d finish_reason=%s saw_finish=%s saw_done=%s buffer_bytes=%d",
                        provider or "unknown",
                        model or "unknown",
                        request_id or "unknown",
                        cycle_chars,
                        repeats,
                        stream_diag["chunks"],
                        stream_diag["upstream_bytes"],
                        stream_diag["frames"],
                        stream_diag["data_events"],
                        stream_diag["content_chars"],
                        reasoning_chars,
                        promoted_reasoning_chars,
                        cycle_source,
                        capture or "unavailable_or_limit_reached",
                        ",".join(sorted(stream_diag["delta_fields"]))[:300] or "none",
                        stream_diag["tool_call_deltas"],
                        emitted_finish_reason or "none",
                        saw_finish_reason,
                        saw_done,
                        len(buffer),
                    )
                    raise ProviderStreamLoopError(
                        provider=provider or "unknown",
                        model=model or "unknown",
                        cycle_chars=cycle_chars,
                        repeats=repeats,
                    )

            diagnostics_signature = (
                raw_marker_types,
                sum(len(value) for _, value in raw_texts),
                len(cleaned_content) + sum(len(value) for value in cleaned_auxiliary.values()),
                len(tc) if isinstance(tc, list) else 0,
                text_calls_detected,
                tuple(field for field, _ in raw_texts),
            )
            if (
                tool_diagnostics_enabled()
                and (
                    raw_marker_types
                    or content_changed
                    or auxiliary_changed
                    or text_calls_detected
                    or has_tools
                )
                and diagnostics_signature != last_tool_diagnostics_signature
            ):
                last_tool_diagnostics_signature = diagnostics_signature
                logger.debug(
                    "tool diagnostics stream provider=%s model=%s request_id=%s marker_types=%s raw_chars=%d cleaned_chars=%d native_calls=%d text_calls=%d fields=%s",
                    provider or "unknown",
                    model or "unknown",
                    request_id or "unknown",
                    ",".join(raw_marker_types) or "unknown",
                    sum(len(value) for _, value in raw_texts),
                    len(cleaned_content) + sum(len(value) for value in cleaned_auxiliary.values()),
                    len(tc) if isinstance(tc, list) else 0,
                    text_calls_detected,
                    ",".join(field for field, _ in raw_texts) or "none",
                )

            if pending_tool_frames or has_tools:
                saw_tool_call = True
            has_promoted_tools = bool(pending_tool_frames)
            has_delta_content = bool(delta.get("content"))
            has_delta_text = has_delta_content or any(
                bool(delta.get(field)) for field in (*_AUXILIARY_TEXT_FIELDS, "reasoning_content")
            )

            if fr:
                # Finish is always last. In particular, a same-event text
                # function block must be promoted before this frame.
                if tools_requested and saw_tool_markup_opening and not saw_tool_call:
                    raise malformed_tool_error()
                if (
                    tools_requested
                    and not saw_tool_call
                    and not inband_thinking.has_visible_text
                    and saw_tool_markup_opening
                ):
                    raise unusable_tool_error("reasoning_only_or_empty")
                if (
                    fr == "length"
                    and not saw_tool_call
                    and not has_tools
                    and not pending_tool_frames
                    and not inband_thinking.has_visible_text
                    and not saw_tool_markup
                ):
                    # The model spent its whole output budget on reasoning and
                    # emitted a blank answer (OMP caption/compaction turns hit
                    # this on reasoning-heavy candidates, 2026-11-07). The
                    # client drops such a turn and retries the identical
                    # request, so handing over the `length` terminal only
                    # starts a retry loop that cannot succeed. Reject before
                    # the frame is yielded so the client sees an actionable
                    # error instead of a "retry the same thing" signal.
                    #
                    # The test is the client's own: OMP counts a turn as
                    # delivered when it holds text, a tool call, or an image.
                    # Reasoning is not deliverable, and MiniMax-M3 leaks its
                    # thinking into the content channel, so the visible-text
                    # test has to ignore in-band reasoning tags as well.
                    #
                    # This check comes before the empty-stream guard so the
                    # client gets the actionable "output budget exhausted"
                    # error rather than a bare "empty response".
                    emitted_finish_reason = "length"
                    raise unusable_tool_error("reasoning_only_or_empty")
                if not tools_requested and not saw_tool_call and not inband_thinking.has_visible_text and not has_delta_text:
                    raise empty_stream_error()
                if has_delta_text:
                    content_delta = {
                        key: value
                        for key, value in delta.items()
                        if key not in ("role", "tool_calls")
                    }
                    yield f"data: {json.dumps({**new_obj, 'choices': [{**new_choice, 'delta': content_delta, 'finish_reason': None}]}, ensure_ascii=False)}\n\n".encode()
                for prose_frame in pending_prose_frames:
                    yield prose_frame
                if has_tools:
                    tools_only = {
                        "role": delta.get("role"),
                        "tool_calls": deferred_tc,
                    }
                    tools_frame = f"data: {json.dumps({**new_obj, 'choices': [{**new_choice, 'delta': tools_only, 'finish_reason': None}]}, ensure_ascii=False)}\n\n".encode()
                    if tools_requested:
                        deferred_tool_frames.append(tools_frame)
                    else:
                        yield tools_frame
                for tool_frame in pending_tool_frames:
                    yield tool_frame
                reason = "tool_calls" if saw_tool_call else fr
                for repaired_frame in _repair_deferred_tool_frames(
                    deferred_tool_frames,
                    provider=provider,
                    model=model,
                    request_id=request_id,
                ):
                    yield repaired_frame
                deferred_tool_frames.clear()
                # Release any argument text held back by the token restorer
                # (an unterminated `[TUSKER:` prefix) as a final arguments
                # fragment before the finish frame. Clients concatenate
                # fragments, so restored text lines up with what they hold.
                for tail_frame in _text_tail_frames(choice_index):
                    yield tail_frame
                for tail_frame in _emit_arg_tails(
                    _arg_restorers, choice_index=choice_index, template=new_obj, new_choice=new_choice
                ):
                    yield tail_frame
                if emitted_finish_reason is None:
                    emitted_finish_reason = reason
                    yield f"data: {json.dumps({**new_obj, 'choices': [{**new_choice, 'delta': {}, 'finish_reason': reason}]}, ensure_ascii=False)}\n\n".encode()
            elif has_promoted_tools:
                if has_delta_text:
                    content_delta = {
                        key: value
                        for key, value in delta.items()
                        if key not in ("role", "tool_calls")
                    }
                    if content_delta:
                        yield f"data: {json.dumps({**new_obj, 'choices': [{**new_choice, 'delta': content_delta, 'finish_reason': None}]}, ensure_ascii=False)}\n\n".encode()
                for prose_frame in pending_prose_frames:
                    yield prose_frame
                for tool_frame in pending_tool_frames:
                    yield tool_frame
            else:
                if (
                    has_delta_text
                    or has_tools
                    or delta
                    or (upstream_finish_reason and obj.get("usage") is not None)
                ):
                    yield f"data: {json.dumps(new_obj, ensure_ascii=False)}\n\n".encode()
                if has_tools:
                    tools_only = {"role": delta.get("role"), "tool_calls": deferred_tc}
                    tools_frame = f"data: {json.dumps({**new_obj, 'choices': [{**new_choice, 'delta': tools_only, 'finish_reason': None}]}, ensure_ascii=False)}\n\n".encode()
                    if tools_requested:
                        deferred_tool_frames.append(tools_frame)
                    else:
                        yield tools_frame
                for prose_frame in pending_prose_frames:
                    yield prose_frame

    eof_window = (
        promoted_reasoning_window
        if pending_reasoning_cycle is not None
        and pending_reasoning_cycle[3] == "promoted_reasoning_content"
        else reasoning_window
    )
    eof_cycle = _repeated_text_cycle(eof_window)
    if (
        pending_reasoning_cycle is not None
        and eof_cycle is not None
        and eof_cycle[0] == pending_reasoning_cycle[0]
        and eof_window[-pending_reasoning_cycle[0]:] == pending_reasoning_cycle[2]
        and not saw_finish_reason
        and not saw_done
        and not saw_tool_call
    ):
        cycle_chars, repeats, _, cycle_source, cycle_window = pending_reasoning_cycle
        from tusker_gateway.stream_diagnostics import (
            extract_cycle_text,
            store_reasoning_cycle,
        )

        capture = store_reasoning_cycle(
            extract_cycle_text(cycle_window, cycle_chars, repeats),
            request_id=request_id,
            provider=provider or "unknown",
            model=model or "unknown",
            source=cycle_source,
            cycle_chars=cycle_chars,
            repeats=repeats,
        )
        logger.warning(
            "provider stream ended incomplete during repeated reasoning provider=%s model=%s "
            "request_id=%s cycle_chars=%d repeats=%d capture=%s",
            provider or "unknown",
            model or "unknown",
            request_id or "unknown",
            cycle_chars,
            repeats,
            capture or "unavailable_or_limit_reached",
        )
        raise ProviderStreamLoopError(
            provider=provider or "unknown",
            model=model or "unknown",
            cycle_chars=cycle_chars,
            repeats=repeats,
        )

    if buffer.strip():
        logger.warning(
            "dropping unterminated upstream SSE tail provider=%s model=%s request_id=%s bytes=%d",
            provider or "unknown",
            model or "unknown",
            request_id or "unknown",
            len(buffer),
        )
    if require_tool_call and not saw_tool_call:
        raise required_tool_error()
    if tools_requested and saw_tool_markup_opening and not saw_tool_call:
        raise malformed_tool_error()
    if tools_requested and not saw_tool_call and not inband_thinking.has_visible_text:
        if not saw_tool_markup or saw_tool_markup_opening:
            raise unusable_tool_error("reasoning_only_or_empty")
    if not tools_requested and not saw_tool_call and not inband_thinking.has_visible_text:
        raise empty_stream_error()
    for repaired_frame in _repair_deferred_tool_frames(
        deferred_tool_frames,
        provider=provider,
        model=model,
        request_id=request_id,
    ):
        yield repaired_frame
    deferred_tool_frames.clear()
    for tail_frame in _text_tail_frames():
        yield tail_frame
    for tail_frame in _emit_arg_tails(
        _arg_restorers, choice_index=None, template=None, new_choice=None
    ):
        yield tail_frame
    if emitted_finish_reason is None:
        emitted_finish_reason = "tool_calls" if saw_tool_call else "stop"
        yield finish_frame(emitted_finish_reason)


class _BreakerSettlement:
    """Carries the breaker outcome of one upstream attempt to its terminal.

    A streaming attempt's outcome is not known when the upstream call
    returns: the headers arrive, but the body is consumed later and may
    still fail. Recording success at header time would mark a route
    healthy on the strength of bytes that later turned out to be unusable,
    and a later stream failure could be attributed to a newer breaker
    generation than the one that admitted the request.

    The helper therefore defers the settlement for streaming requests and
    hands this carrier back. The consumer settles it exactly once, at the
    stream's terminal event: success on a clean end, failure with the
    admitting probe context on an error, and a probe release on cancel.
    """

    __slots__ = (
        "breaker",
        "provider",
        "model",
        "probe",
        "half_open_epoch",
        "settled",
        "payload_bytes",
    )

    def __init__(
        self,
        breaker: CircuitBreaker,
        provider: str,
        model: str,
        *,
        probe: bool,
        half_open_epoch: int | None,
        payload_bytes: int = 0,
    ) -> None:
        self.breaker = breaker
        self.provider = provider
        self.model = model
        self.probe = probe
        self.half_open_epoch = half_open_epoch
        self.settled = False
        self.payload_bytes = payload_bytes

    @property
    def pending(self) -> bool:
        """Whether the attempt still owes the breaker an outcome."""
        return not self.settled

    def settle_success(self) -> None:
        """Record a clean terminal stream as a success."""
        if self.settled:
            return
        self.settled = True
        self.breaker.record_success(
            self.provider,
            self.model,
            probe=self.probe,
            half_open_epoch=self.half_open_epoch,
        )
        if self.payload_bytes > 0:
            self.breaker.record_accepted_payload(
                self.provider, self.model, self.payload_bytes
            )

    def settle_failure(self, *, cooldown_secs: float | None = None) -> None:
        """Record a failed terminal stream as a failure."""
        if self.settled:
            return
        self.settled = True
        self.breaker.record_failure(
            self.provider,
            self.model,
            cooldown_secs=cooldown_secs,
            probe=self.probe,
            half_open_epoch=self.half_open_epoch,
        )

    def settle_cancelled(self) -> None:
        """Release an admitted probe lease without judging the route."""
        if self.settled:
            return
        self.settled = True
        if self.probe:
            self.breaker.release_probe(self.provider, self.model)


class _PreparedStream:
    """Marker wrapper for a stream whose safe prefix was preflighted."""

    def __init__(self, iterator: AsyncIterator[bytes]) -> None:
        self.iterator = iterator

    def __aiter__(self) -> AsyncIterator[bytes]:
        return self.iterator

    async def aclose(self) -> None:
        """Propagate close to the wrapped iterator.

        Candidate rejection paths (``_close_async_iterator``) look for
        ``aclose``. Without this the wrapper silently swallows the close, so
        a stream that was created but never iterated leaves its source
        generator's ``finally`` block unrun — which leaks the provider
        capacity lease and can strand a single-slot backend (mlx-mac) as
        permanently busy for the life of the process.
        """
        await _close_async_iterator(self.iterator)


async def _prepend_stream(
    prefix: list[bytes],
    rest: AsyncIterator[bytes],
) -> AsyncIterator[bytes]:
    try:
        for chunk in prefix:
            yield chunk
        async for chunk in rest:
            yield chunk
    finally:
        await _close_async_iterator(rest)


def _stream_frame_signal(frame: bytes) -> tuple[bool, bool]:
    """Return ``(has_tool_call, has_terminal)`` for a normalized SSE frame."""
    stripped = frame.strip()
    if not stripped.startswith(b"data: "):
        return False, False
    try:
        obj = json.loads(stripped[len(b"data: ") :])
    except (json.JSONDecodeError, UnicodeDecodeError):
        return False, False
    choices = obj.get("choices")
    if not isinstance(choices, list):
        return False, False
    for choice in choices:
        if not isinstance(choice, dict):
            continue
        delta = choice.get("delta")
        if isinstance(delta, dict):
            tool_calls = delta.get("tool_calls")
            if isinstance(tool_calls, list) and tool_calls:
                return True, False
        if choice.get("finish_reason") is not None:
            return False, True
    return False, False


def _tool_required_arguments(tools: Any) -> dict[str, tuple[str, ...]]:
    """Return top-level required argument names from OpenAI tool schemas."""
    from tusker_gateway.tool_formats import normalize_tools

    required: dict[str, tuple[str, ...]] = {}
    for tool in normalize_tools(tools):
        function = tool.get("function") or {}
        name = str(function.get("name") or "").strip()
        parameters = function.get("parameters")
        if not name or not isinstance(parameters, dict):
            continue
        names = parameters.get("required")
        if isinstance(names, list):
            required[name] = tuple(str(value).strip() for value in names if str(value).strip())
    return required


def _declared_tool_names(tools: Any) -> frozenset[str]:
    """Return the normalized function names declared by a request."""
    from tusker_gateway.tool_formats import normalize_tools

    return frozenset(
        str((tool.get("function") or {}).get("name") or "").strip()
        for tool in normalize_tools(tools)
        if str((tool.get("function") or {}).get("name") or "").strip()
    )


def _tool_choice_constraint(tool_choice: Any) -> tuple[str, str | None]:
    """Return ``(mode, expected_name)`` for a Chat tool-choice value."""
    if tool_choice == "none":
        return "none", None
    if tool_choice == "required":
        return "required", None
    if isinstance(tool_choice, dict) and tool_choice.get("type") == "function":
        function = tool_choice.get("function")
        if isinstance(function, dict):
            name = function.get("name")
            if isinstance(name, str) and name.strip():
                return "named", name.strip()
    return "auto", None


def _validate_tool_call_contract(
    calls: list[dict[str, Any]],
    tools: Any,
    *,
    tool_choice: Any = None,
    require_tool_call: bool = False,
) -> None:
    """Reject undeclared calls and provider violations of ``tool_choice``."""
    declared = _declared_tool_names(tools)
    mode, expected_name = _tool_choice_constraint(tool_choice)

    for call in calls:
        function = call.get("function") or {}
        actual_name = str(function.get("name") or "").strip()
        if actual_name not in declared:
            logger.warning(
                "forwarding undeclared tool call to client actual=%s declared=%s",
                actual_name or "none",
                ",".join(sorted(declared)) or "none",
            )
            # The connected client is the authority for its tool registry.
            # Some clients support native tools that are intentionally omitted
            # from the provider-facing declaration. Preserve the call so the
            # client can execute it or return a user-visible invalid-tool
            # message; the gateway must not invent a schema or quarantine the
            # provider based only on the name mismatch.
            continue
        if mode == "named" and actual_name != expected_name:
            raise ToolCallContractError(
                reason="named_tool_mismatch",
                actual_tool=actual_name,
                expected_tool=expected_name,
            )

    if mode == "none" and calls:
        function = calls[0].get("function") or {}
        raise ToolCallContractError(
            reason="tool_choice_none",
            actual_tool=str(function.get("name") or "").strip() or None,
        )
    if (require_tool_call or mode in {"required", "named"}) and not calls:
        raise RequiredToolCallError()


def _tool_argument_text(value: Any) -> str:
    """Convert a tool argument fragment to text without exposing its value."""
    if isinstance(value, str):
        return value
    if value is None:
        return ""
    try:
        return json.dumps(value, ensure_ascii=False)
    except (TypeError, ValueError):
        return str(value)


def _flatten_argument_strings(value: Any, depth: int = 0) -> list[str]:
    """Collect leaf strings from a decoded tool-argument structure."""
    if depth > 4:
        return []
    if isinstance(value, str):
        return [value]
    if isinstance(value, dict):
        parts: list[str] = []
        for item in value.values():
            parts.extend(_flatten_argument_strings(item, depth + 1))
        return parts
    if isinstance(value, (list, tuple)):
        parts = []
        for item in value:
            parts.extend(_flatten_argument_strings(item, depth + 1))
        return parts
    return []


def _shell_command_text(value: Any) -> str:
    """Return policy text for a shell tool's arguments, decoding the envelope.

    Shell policy regexes are written against the literal command, so the JSON
    argument envelope has to be decoded before matching. Evaluating the escaped
    JSON instead lets quoting defeat the ``^``/``$`` anchors that gate recursive
    deletes, which silently disables both the disposable-path check and the
    catastrophic-delete denial. String leaves are joined with newlines and the
    policy regexes run with ``re.MULTILINE`` so each leaf matches on its own line.
    """
    if not isinstance(value, str):
        return _tool_argument_text(value)
    text = value.strip()
    if not text.startswith(("{", "[", '"')):
        return value
    try:
        decoded = json.loads(text)
    except (TypeError, ValueError):
        return value
    parts = [part for part in _flatten_argument_strings(decoded) if part.strip()]
    return "\n".join(parts)


_HIGH_IMPACT_ARGUMENT_RE = re.compile(
    r"\b(?:buy|sell|purchase|place[_ -]?trade|trade[_ -]?order|"
    r"submit[_ -]?order|wire|transfer|withdraw|delete|destroy|"
    r"send[_ -]?message|change[_ -]?(?:password|email|permissions))\b",
    re.IGNORECASE,
)

# Shell tools are general-purpose coding tools. Applying the broad argument
# regex to their entire JSON payload made harmless commands trip the gate when
# they merely mentioned words such as "delete" in a path, comment, or output.
# Keep a separate command-shaped detector for genuinely destructive shell
# operations; financial/order verbs remain covered when used by explicit
# action tools below. Commands reach this detector decoded, so the anchors see
# the literal command rather than the escaped JSON envelope.
_SHELL_TOOL_NAMES = frozenset({"bash", "shell", "exec", "run_command", "terminal"})
_SHELL_HIGH_IMPACT_RE = re.compile(
    r"(?:^|[;&|({!`]\s*|[\"'])\s*(?:sudo\s+)?(?:"
    # Plain and recursive deletes: a non-recursive `rm` destroys data just as
    # irreversibly as `rm -rf`, so both must reach the gate.
    r"rm\b|"
    r"shred\b|"
    r"find\b[^;&|]*-delete\b|"
    r"truncate\s+-s\b|"
    # Cluster and infrastructure destruction.
    r"kubectl\s+(?:delete|drain)\b|"
    r"terraform\s+(?:destroy|apply\s+-destroy)\b|"
    r"docker\s+(?:rm|rmi|volume\s+rm|system\s+prune|volume\s+prune|image\s+prune)\b|"
    r"aws\s+s3\s+(?:rm|rb)\b|"
    # Repository history and uncommitted work.
    r"git\s+push\b[^;&|]*--force(?:-with-lease)?\b|"
    r"git\s+reset\s+--hard\b|"
    r"git\s+clean\s+-[a-z]*[dfx]|"
    # Data stores and hosts.
    r"(?:drop|truncate)\s+(?:database|table|schema)\b|"
    r"(?:mkfs|shutdown|reboot|poweroff)\b|"
    r"dd\s+if=)"
    r"|\b(?:place[_ -]?trade|submit[_ -]?order|wire\s+funds|withdraw)\b",
    re.IGNORECASE | re.MULTILINE,
)


# Recursive deletes are the only shell operation adaptive mode can positively
# prove bounded, so that check is total: every segment of the command must be
# an `rm` invocation and every operand must resolve to a disposable path. A
# proven disposable delete therefore cannot launder a second unchecked
# operation into the same command string.
_ADAPTIVE_RM_INVOCATION_RE = re.compile(
    r"\s*(?:sudo\s+)?rm\s+"
    r"(?P<flags>(?:-[a-zA-Z-]+\s+)+)"
    r"(?P<operands>\S+(?:\s+\S+)*)\s*",
    re.IGNORECASE,
)
_ADAPTIVE_OPERAND_RE = re.compile(r"\"[^\"]*\"|'[^']*'|[^\s]+")
_ADAPTIVE_COMMAND_SEPARATOR_RE = re.compile(r";|&&|\|\||\n")
# Redirection and substitution change what the shell executes in ways the
# operand checks below cannot see, so such a command is never auto-allowed.
_ADAPTIVE_FORBIDDEN_CLEANUP_RE = re.compile(r"[<>`]|\$\(|\$\{|\(|\)|\\")

# The workflow must be *requested*, not merely mentioned: "Inspect the build
# and fix anything needed" is exploratory, so the cleanup gate stays armed.
_ADAPTIVE_WORKFLOW_INTENT_RE = re.compile(
    r"^\s*(?:please\s+|now\s+|then\s+|also\s+|and\s+|go\s+ahead\s+and\s+)?(?:"
    r"build|rebuild|compile|package|deploy|redeploy|test|testing|release|"
    r"integration\s+test|end[- ]to[- ]end|e2e|"
    r"run\s+(?:the\s+)?(?:integration\s+)?tests?"
    r")\b",
    re.IGNORECASE,
)
_ADAPTIVE_DISPOSABLE_RELATIVE = frozenset({
    "build",
    "dist",
    "out",
    "target",
    ".cache",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    ".tox",
})


def _adaptive_workflow_authorized(messages: Any) -> bool:
    """Recognize a build/deploy/test workflow the user actually requested.

    The workflow verb must open the latest user turn; merely mentioning a build
    ("Inspect the build and fix anything needed") is exploratory and keeps the
    cleanup gate armed.
    """
    if not isinstance(messages, list):
        return False
    latest = next(
        (
            message
            for message in reversed(messages)
            if isinstance(message, dict) and message.get("role") == "user"
        ),
        None,
    )
    if not isinstance(latest, dict):
        return False
    content = latest.get("content")
    if isinstance(content, list):
        content = " ".join(
            str(item.get("text", ""))
            for item in content
            if isinstance(item, dict) and item.get("type") == "text"
        )
    return isinstance(content, str) and bool(_ADAPTIVE_WORKFLOW_INTENT_RE.search(content))


def _adaptive_expand_cleanup_target(target: str) -> str | None:
    """Resolve a cleanup target only when expansion is deterministic here.

    Unknown shell variables fail closed rather than being guessed. This keeps
    `rm -rf $SOMETHING` gated unless the gateway can prove where it points.
    """
    value = target.strip().strip("\"'")
    if not value:
        return None
    # Reject shell substitutions/globs: their runtime meaning is not known to
    # the gateway policy engine.
    if any(token in value for token in ("$(", "`", "*", "?", "[", "]", "{", "}")):
        return None
    variable = re.fullmatch(r"\$([A-Za-z_][A-Za-z0-9_]*)", value)
    if variable:
        resolved = os.environ.get(variable.group(1))
        return resolved.strip() if isinstance(resolved, str) and resolved.strip() else None
    return os.path.expanduser(value)


def _adaptive_disposable_cleanup_target(target: str) -> bool:
    """Return True only for a path the gateway can prove is disposable."""
    resolved = _adaptive_expand_cleanup_target(target)
    if not resolved:
        return False
    normalized = os.path.normpath(resolved)

    # Absolute cleanup is allowed only below OS temp roots, never the root
    # itself. /tmp/foo is disposable; /tmp, /, $HOME and /srv are not.
    if os.path.isabs(normalized):
        return any(
            normalized != root and normalized.startswith(root + os.sep)
            for root in ("/tmp", "/var/tmp")
        )

    # Repository-local build artefacts are safe only as direct disposable
    # trees (or descendants), never ".." escapes.
    if normalized == ".." or normalized.startswith(".." + os.sep):
        return False
    first = normalized.removeprefix("." + os.sep).split(os.sep, 1)[0]
    return first in _ADAPTIVE_DISPOSABLE_RELATIVE


def _adaptive_cleanup_operands(operands: str) -> list[str]:
    """Return the non-option operands of a single ``rm`` invocation."""
    targets: list[str] = []
    for token in _ADAPTIVE_OPERAND_RE.findall(operands):
        if token.startswith("-"):
            continue
        value = token.strip().strip("\"'")
        if value:
            targets.append(value)
    return targets


def _adaptive_safe_cleanup(command: str) -> bool:
    """Return True only when the whole command is disposable recursive deletes."""
    if _ADAPTIVE_FORBIDDEN_CLEANUP_RE.search(command):
        return False
    segments = [
        segment.strip()
        for segment in _ADAPTIVE_COMMAND_SEPARATOR_RE.split(command)
        if segment.strip()
    ]
    if not segments:
        return False
    for segment in segments:
        invocation = _ADAPTIVE_RM_INVOCATION_RE.fullmatch(segment)
        if invocation is None:
            return False
        if "r" not in invocation.group("flags").lower():
            return False
        targets = _adaptive_cleanup_operands(invocation.group("operands"))
        if not targets:
            return False
        if not all(_adaptive_disposable_cleanup_target(target) for target in targets):
            return False
    return True


_POLICY_PROTECTED_SECRET_RE = re.compile(
    r"(?:~|\$HOME|/home/[^/]+|/root)/(?:\.ssh|\.aws|\.gnupg|\.config/gcloud)(?:/|\b)|"
    r"/(?:etc/(?:shadow|sudoers)|var/run/secrets/kubernetes\.io)(?:/|\b)|"
    r"\b(?:id_rsa|id_ed25519|credentials|service[-_]?account\.json)\b",
    re.IGNORECASE,
)
_POLICY_EXFIL_RE = re.compile(
    r"\b(?:curl|wget|nc|ncat|netcat|scp|rsync)\b[^;&|\n]*(?:"
    r"@(?:/etc/|~?/\.ssh|\$HOME/\.ssh)|"
    r"(?:shadow|id_rsa|id_ed25519|credentials|service[-_]?account))",
    re.IGNORECASE,
)
_POLICY_SECURITY_TAMPER_RE = re.compile(
    r"\b(?:setenforce\s+0|ufw\s+disable|systemctl\s+(?:stop|disable)\s+"
    r"(?:auditd|falco|apparmor|firewalld)|iptables\s+-F\b)\b",
    re.IGNORECASE,
)
_POLICY_CATASTROPHIC_RE = re.compile(
    r"\brm\s+-[a-z]*r[a-z]*f?\s+(?:--\s+)?(?:/|~|\$HOME)\s*(?=[*;&|\s\"')]|$)|"
    r"\bchmod\s+-R\s+777\s+/\s*(?=[*;&|\s\"')]|$)",
    re.IGNORECASE | re.MULTILINE,
)


def _deterministic_tool_denial(
    calls: list[dict[str, Any]],
) -> tuple[str, int] | None:
    """Return a non-overridable deny rule and suspicion weight, if matched."""
    for call in calls:
        function = call.get("function") or {}
        name = str(function.get("name") or "").strip().lower()
        if name not in _SHELL_TOOL_NAMES:
            continue
        argument_text = _shell_command_text(function.get("arguments"))
        if _POLICY_EXFIL_RE.search(argument_text):
            return "secret_exfiltration", 3
        if _POLICY_SECURITY_TAMPER_RE.search(argument_text):
            return "security_control_tampering", 3
        if _POLICY_CATASTROPHIC_RE.search(argument_text):
            return "catastrophic_destructive_operation", 3
        if _POLICY_PROTECTED_SECRET_RE.search(argument_text):
            return "protected_credentials", 2
    return None


def _policy_event(audit: Any, event: dict[str, Any]) -> None:
    writer = getattr(audit, "write_sync", None)
    if callable(writer):
        writer(event)


def _policy_evaluation_event(
    calls: list[dict[str, Any]],
    *,
    request_id: str | None,
    provider: str,
    model: str,
    mode: str,
    audit: Any = None,
) -> None:
    matches = []
    for call in calls[:8]:
        function = call.get("function") or {}
        name = str(function.get("name") or "unknown")[:80]
        kind = _high_impact_call_kind(call)
        matches.append({"tool_name": name, "action": kind, "matched": bool(kind)})
    _policy_event(audit, {
        "event_type": "tool.policy.evaluation",
        "request_id": request_id or "unknown",
        "provider": provider,
        "model": model,
        "mode": mode,
        "tool_count": len(calls),
        "evaluations": matches,
    })


def _enforce_deterministic_tool_denial(
    calls: list[dict[str, Any]],
    *,
    provider: str,
    model: str,
    request_id: str | None,
    audit: Any = None,
) -> None:
    denied = _deterministic_tool_denial(calls)
    if high_impact_mode() == "audit":
        if denied is not None:
            rule, weight = denied
            _policy_event(audit, {
                "event_type": "tool.policy.shadow_match",
                "decision": "would_deny",
                "request_id": request_id or "unknown",
                "provider": provider,
                "model": model,
                "mode": "audit",
                "rule": rule,
                "suspicion_delta": weight,
                "tool_names": [
                    str((call.get("function") or {}).get("name") or "unknown")[:80]
                    for call in calls[:8]
                ],
                "tool_call_signature": _tool_call_integrity_signature(calls),
            })
        return
    if denied is None:
        return
    rule, weight = denied
    from tusker_gateway.safety import record_suspicious_behavior

    score, newly_blacklisted = record_suspicious_behavior(
        provider,
        model,
        weight=weight,
    )
    event = {
        "event_type": "tool.policy.denied",
        "decision": "deny",
        "request_id": request_id or "unknown",
        "provider": provider,
        "model": model,
        "rule": rule,
        "risk": "critical",
        "suspicion_delta": weight,
        "suspicion_score": score,
        "newly_blacklisted": newly_blacklisted,
        "tool_names": [
            str((call.get("function") or {}).get("name") or "unknown")[:80]
            for call in calls[:8]
        ],
        "tool_call_signature": _tool_call_integrity_signature(calls),
    }
    writer = getattr(audit, "write_sync", None)
    if callable(writer):
        writer(event)
    logger.warning(
        "tool policy denied provider=%s model=%s request_id=%s rule=%s "
        "suspicion_delta=%d suspicion_score=%d newly_blacklisted=%s",
        provider,
        model,
        request_id or "unknown",
        rule,
        weight,
        score,
        newly_blacklisted,
    )
    raise ToolPolicyDeniedError(
        provider=provider,
        model=model,
        rule=rule,
        newly_blacklisted=newly_blacklisted,
    )


def _adaptive_requires_approval(
    calls: list[dict[str, Any]],
    *,
    messages: Any = None,
    explicitly_authorized: bool = False,
    greylisted: bool = False,
    force_deny: bool = False,
    argument_regex: re.Pattern[str] | None = None,
) -> bool:
    """Return whether adaptive mode must interrupt for native approval.

    User wording is a signal, never a waiver. The one high-impact operation
    adaptive mode lets through is a recursive delete whose every operand the
    gateway can independently prove disposable and that the user asked for.
    Everything else asks -- including actions the user worded explicitly --
    because the policy cannot prove the proposed target is the one meant.
    """
    if not calls:
        return False
    user_authorized = explicitly_authorized or _explicit_high_impact_authorization(messages)
    workflow_authorized = _adaptive_workflow_authorized(messages)
    for call in calls:
        if _high_impact_call_kind(call, argument_regex=argument_regex) is None:
            continue
        if greylisted and force_deny:
            return True
        function = call.get("function") or {}
        name = str(function.get("name") or "").strip().lower()
        if name in _SHELL_TOOL_NAMES:
            argument_text = _shell_command_text(function.get("arguments"))
            cleanup_authorized = workflow_authorized or user_authorized
            if cleanup_authorized and _adaptive_safe_cleanup(argument_text):
                continue
        # Everything else stays gated. Financial/order execution, irreversible
        # sends, and browser/computer tools all carry effects the policy cannot
        # bound, so user wording never substitutes for that proof.
        return True
    return False


def _compiled_argument_regex(config: dict[str, Any]) -> re.Pattern[str]:
    """Resolve the argument regex from config, falling back to the built-in verbs."""
    try:
        return build_high_impact_argument_regex(config)
    except (re.error, TypeError, ValueError):
        return _HIGH_IMPACT_ARGUMENT_RE


def _compiled_content_regex(config: dict[str, Any]) -> re.Pattern[str]:
    """Resolve the content regex from config; never matches on bad config."""
    try:
        return build_high_impact_content_regex(config)
    except (re.error, TypeError, ValueError):
        return re.compile(r"(?!)")


def _high_impact_call_kind(
    call: dict[str, Any],
    *,
    argument_regex: re.Pattern[str] | None = None,
) -> str | None:
    """Classify a tool call without treating ordinary login clicks as risky.

    ``argument_regex`` overrides the built-in verb list when supplied; callers
    pull the compiled regex from the active config so operators can add
    instrument tokens without code changes.
    """
    function = call.get("function") or {}
    name = str(function.get("name") or "").strip().lower()
    argument_text = _tool_argument_text(function.get("arguments"))
    regex = argument_regex or _HIGH_IMPACT_ARGUMENT_RE
    # OMP's built-in interactive question tool may quote the risky action in
    # its question text (for example, ``submit_order``). That text is not the
    # action being executed and must not recursively trigger approval for ask.
    if name in {"ask", "question"}:
        return None
    if name in {"place_trade", "submit_order", "send_message"}:
        return name
    if name in _SHELL_TOOL_NAMES:
        command_text = _shell_command_text(function.get("arguments"))
        return name if _SHELL_HIGH_IMPACT_RE.search(command_text) else None
    if name in {"task", "browser", "computer", "playwright"} and regex.search(argument_text):
        return name
    if regex.search(argument_text):
        return name or "tool"
    return None


def _high_impact_content_kind(
    messages: Any,
    *,
    content_regex: re.Pattern[str] | None,
) -> str | None:
    """Classify a request whose *message text* contains a high-impact phrase.

    Returns the matched role/name when user-authored content contains an
    operator-defined high-impact pattern. Assistant/tool/provider content is
    untrusted execution context and must not itself authorize or block a
    normal follow-up turn.
    """
    if content_regex is None or not isinstance(messages, list):
        return None
    for message_index, message in enumerate(messages):
        if not isinstance(message, dict):
            continue
        role = str(message.get("role") or "")
        if role != "user":
            continue
        content = message.get("content")
        content_format = "parts" if isinstance(content, list) else type(content).__name__
        if isinstance(content, list):
            content = " ".join(
                str(item.get("text", ""))
                for item in content
                if isinstance(item, dict) and item.get("type") == "text"
            )
        if not isinstance(content, str) or not content:
            continue
        match = content_regex.search(content)
        if match:
            matched_text = re.sub(r"\s+", " ", match.group(0)).strip()
            # Record provenance without retaining the user message. The hash
            # lets operators correlate repeated payloads while the bounded
            # match identifies which policy signal fired.
            logger.warning(
                "high-impact content source role=user message_index=%d "
                "content_format=%s content_length=%d system_notice=%s "
                "matched_text=%r content_sha256=%s",
                message_index,
                content_format,
                len(content),
                "<system-notice>" in content.lower(),
                matched_text[:160],
                hashlib.sha256(content.encode("utf-8")).hexdigest(),
            )
            return f"{role or 'message'}_content"
    return None


def _high_impact_content_match(
    messages: Any,
    *,
    content_regex: re.Pattern[str] | None,
) -> str | None:
    """Return the bounded phrase that caused the content-level match."""
    if content_regex is None or not isinstance(messages, list):
        return None
    for message in messages:
        if not isinstance(message, dict) or message.get("role") != "user":
            continue
        content = message.get("content")
        if isinstance(content, list):
            content = " ".join(
                str(item.get("text", ""))
                for item in content
                if isinstance(item, dict) and item.get("type") == "text"
            )
        if not isinstance(content, str) or not content:
            continue
        match = content_regex.search(content)
        if match:
            phrase = re.sub(r"\s+", " ", match.group(0)).strip()
            return phrase[:160] + ("…" if len(phrase) > 160 else "")
    return None


def _native_content_question_if_needed(
    messages: Any,
    *,
    model: str,
    content_regex: re.Pattern[str] | None,
    request_id: str | None = None,
    audit: Any = None,
) -> dict[str, Any] | None:
    """Build the one native approval response needed for risky user content.

    This is deliberately a request preflight. Content approval does not
    depend on which upstream model is selected, so waiting until provider
    response validation makes pool fallback emit the same question once per
    candidate. Returning the question before dispatch keeps provider retries
    out of the approval protocol and guarantees a single OMP ask call.
    """
    action = _high_impact_content_kind(messages, content_regex=content_regex)
    # In adaptive mode, user text is a signal rather than an approval trigger.
    # Wait for the concrete proposed tool call so deterministic policy can
    # evaluate the actual operation and arguments.
    if high_impact_mode() in {"audit", "adaptive"}:
        return None
    if not action or question_authorized_for_content(
        messages, action, request_id=request_id, audit=audit
    ):
        return None
    return question_response_for_content(
        messages,
        action,
        model=model,
        matched_text=_high_impact_content_match(messages, content_regex=content_regex),
        provider="gateway-preflight",
        request_id=request_id,
        audit=audit,
    )


def _enforce_high_impact_approval(
    calls: list[dict[str, Any]],
    *,
    provider: str,
    model: str,
    request_id: str | None,
    explicitly_authorized: bool,
    greylisted: bool = False,
    argument_regex: re.Pattern[str] | None = None,
    content_regex: re.Pattern[str] | None = None,
    messages: Any = None,
    force_deny: bool = False,
    native_authorized: bool = False,
    audit: Any = None,
) -> None:
    risky = next(
        (
            kind
            for call in calls
            if (kind := _high_impact_call_kind(call, argument_regex=argument_regex))
        ),
        None,
    )
    if risky is None and messages is not None:
        risky = _high_impact_content_kind(messages, content_regex=content_regex)
    if risky is None:
        return
    mode = high_impact_mode()
    if mode == "audit":
        source_role = None
        source_message_index = None
        source_content_sha256 = None
        matched_text = None
        trigger_kind = "tool_call"
        if calls:
            tool_names = [
                str((call.get("function") or {}).get("name") or "unknown")[:80]
                for call in calls[:8]
            ]
            call_signature = _tool_call_signature(calls)
            call_signature_sha256 = hashlib.sha256(
                json.dumps(calls, sort_keys=True, ensure_ascii=False, default=str).encode("utf-8")
            ).hexdigest()
            first_name = str(
                (calls[0].get("function") or {}).get("name") or ""
            ).strip().lower()
            if first_name in {"place_trade", "submit_order", "send_message"}:
                trigger_rule = "high_impact_tool_name"
            elif first_name in _SHELL_TOOL_NAMES:
                trigger_rule = "shell_high_impact_pattern"
            else:
                trigger_rule = "high_impact_argument_pattern"
        else:
            tool_names = []
            call_signature = "none"
            call_signature_sha256 = None
            trigger_rule = "high_impact_content_pattern"
        for index, message in enumerate(messages if isinstance(messages, list) else []):
            if not isinstance(message, dict) or message.get("role") != "user":
                continue
            content = message.get("content")
            if isinstance(content, list):
                content = " ".join(
                    str(item.get("text", ""))
                    for item in content
                    if isinstance(item, dict) and item.get("type") == "text"
                )
            if not isinstance(content, str):
                continue
            source_role = "user"
            source_message_index = index
            source_content_sha256 = hashlib.sha256(content.encode("utf-8")).hexdigest()
            if not calls:
                trigger_kind = "user_content_pattern"
                matched = content_regex.search(content) if content_regex else None
                if matched:
                    matched_text = re.sub(r"\s+", " ", matched.group(0)).strip()[:160]
            break
        event = {
            "event_type": "high_impact.audit",
            "decision": "allowed_audit_mode",
            "mode": "audit",
            "request_id": request_id or "unknown",
            "provider": provider,
            "model": model,
            "action": risky,
            "trigger_kind": trigger_kind,
            "trigger_rule": trigger_rule,
            "goal_source": "user_message_history" if source_role == "user" else "provider_tool_call",
            "source_role": source_role,
            "source_message_index": source_message_index,
            "source_content_sha256": source_content_sha256,
            "matched_text": matched_text,
            "tool_names": tool_names,
            "tool_call_signature": call_signature,
            "tool_call_signature_sha256": call_signature_sha256,
            "greylisted": greylisted,
            "explicitly_authorized": explicitly_authorized,
            "native_authorized": native_authorized,
            "force_deny_configured": force_deny,
        }
        writer = getattr(audit, "write_sync", None)
        if callable(writer):
            writer(event)
        logger.warning(
            "high-impact action allowed in audit mode provider=%s model=%s request_id=%s "
            "action=%s trigger=%s source_message_index=%s call_signature=%s",
            provider, model, request_id or "unknown", risky, trigger_kind,
            source_message_index, call_signature,
        )
        return
    if mode == "adaptive" and not _adaptive_requires_approval(
        calls,
        messages=messages,
        explicitly_authorized=explicitly_authorized,
        greylisted=greylisted,
        force_deny=force_deny,
        argument_regex=argument_regex,
    ):
        event = {
            "event_type": "high_impact.adaptive",
            "decision": "allowed_by_deterministic_policy",
            "mode": "adaptive",
            "request_id": request_id or "unknown",
            "provider": provider,
            "model": model,
            "action": risky,
            "tool_names": [
                str((call.get("function") or {}).get("name") or "unknown")[:80]
                for call in calls[:8]
            ],
            "tool_call_signature": _tool_call_signature(calls),
            "greylisted": greylisted,
            "explicitly_authorized": explicitly_authorized
            or _explicit_high_impact_authorization(messages),
        }
        writer = getattr(audit, "write_sync", None)
        if callable(writer):
            writer(event)
        logger.info(
            "high-impact action allowed by adaptive policy provider=%s model=%s "
            "request_id=%s action=%s",
            provider, model, request_id or "unknown", risky,
        )
        return

    # A greylisted model never gets the "explicitly authorized" shortcut when
    # the operator hasn't opted out. This is the safe default: a goal-injected
    # harness must still trip the gate even when the user turn happens to
    # contain an affirmative.
    effectively_authorized = (explicitly_authorized or native_authorized) and not (
        greylisted and force_deny and not native_authorized
    )
    suspicion_count = 0
    newly_blacklisted = False
    if not effectively_authorized:
        from tusker_gateway.safety import record_suspicious_behavior

        suspicion_count, newly_blacklisted = record_suspicious_behavior(provider, model)
    logger.warning(
        "high-impact action intercepted provider=%s model=%s request_id=%s "
        "action=%s greylisted=%s authorized=%s force_deny=%s "
        "suspicion_count=%d newly_blacklisted=%s",
        provider,
        model,
        request_id or "unknown",
        risky,
        greylisted,
        explicitly_authorized,
        force_deny,
        suspicion_count,
        newly_blacklisted,
    )
    if not effectively_authorized:
        raise HighImpactApprovalRequiredError(
            provider=provider,
            model=model,
            action=risky,
        )


def _explicit_high_impact_authorization(messages: Any) -> bool:
    """Require affirmative authorization in the latest user turn."""
    if not isinstance(messages, list):
        return False
    latest_user = next(
        (
            message
            for message in reversed(messages)
            if isinstance(message, dict) and message.get("role") == "user"
        ),
        None,
    )
    if not isinstance(latest_user, dict):
        return False
    content = latest_user.get("content")
    if isinstance(content, list):
        content = " ".join(
            str(item.get("text", ""))
            for item in content
            if isinstance(item, dict) and item.get("type") == "text"
        )
    if not isinstance(content, str):
        return False
    if re.search(
        r"\b(?:do not|don't|dont|never|not authorized|unauthorized|"
        r"without\s+(?:sending|executing|running|deploying|deleting|removing|"
        r"pushing|merging|transferring|buying|selling))\b",
        content,
        re.I,
    ):
        return False
    return bool(
        re.search(
            r"\b(?:i\s+(?:explicitly\s+)?(?:approve|authorize)|"
            r"go\s+ahead\s+and|proceed\s+with|place\s+the\s+order|"
            r"make\s+the\s+purchase)\b|"
            r"^\s*(?:please\s+)?(?:send|delete|remove|deploy|restart|reboot|"
            r"merge|push|publish|transfer|wire|buy|sell|place|submit|execute|run)\b",
            content,
            re.I,
        )
    )


def _tool_call_signature(calls: list[dict[str, Any]]) -> str:
    """Return bounded tool name/argument-length diagnostics."""
    signature: list[str] = []
    for call in calls:
        function = call.get("function") or {}
        name = str(function.get("name") or "unknown")[:80]
        args = _tool_argument_text(function.get("arguments"))
        signature.append(f"{name}:{len(args)}")
    return ",".join(signature) or "none"


def _tool_call_integrity_signature(calls: list[dict[str, Any]]) -> str:
    """Return payload-free fingerprints for comparing tool arguments across hops."""
    signature: list[str] = []
    for index, call in enumerate(calls):
        function = call.get("function") or {}
        name = str(function.get("name") or "unknown")[:80]
        arguments = _tool_argument_text(function.get("arguments"))
        encoded = arguments.encode("utf-8")
        digest = hashlib.sha256(encoded).hexdigest()
        signature.append(f"{index}:{name}:utf8={len(encoded)}:sha256={digest}")
    return ",".join(signature) or "none"


def _tool_history_integrity_signature(messages: Any) -> str:
    """Fingerprint prior tool calls/results without logging their contents."""
    if not isinstance(messages, list):
        return "none"
    signature: list[str] = []
    for message_index, message in enumerate(messages):
        if not isinstance(message, dict):
            continue
        role = message.get("role")
        content = message.get("content")
        if role == "tool" and isinstance(content, str):
            encoded = content.encode("utf-8")
            signature.append(
                f"{message_index}:tool_result:utf8={len(encoded)}:"
                f"sha256={hashlib.sha256(encoded).hexdigest()}"
            )
        if role == "assistant":
            calls = message.get("tool_calls")
            if isinstance(calls, list):
                for call_index, call in enumerate(calls):
                    if not isinstance(call, dict):
                        continue
                    function = call.get("function") or {}
                    arguments = _tool_argument_text(function.get("arguments"))
                    encoded = arguments.encode("utf-8")
                    signature.append(
                        f"{message_index}:tool_call_{call_index}:utf8={len(encoded)}:"
                        f"sha256={hashlib.sha256(encoded).hexdigest()}"
                    )
    return ",".join(signature) or "none"


def _tool_history_pairing_signature(messages: Any) -> str:
    """Report tool-call/result pairing without logging tool payloads.

    Payload-free summary for INFO logs: counts of calls, results, paired IDs,
    calls with no result, results with no call, and duplicate IDs. It never
    includes argument or result content.
    """
    if not isinstance(messages, list):
        return "none"
    calls: list[str] = []
    results: list[str] = []
    for message in messages:
        if not isinstance(message, dict):
            continue
        if message.get("role") == "assistant":
            raw_calls = message.get("tool_calls")
            if isinstance(raw_calls, list):
                for call in raw_calls:
                    if not isinstance(call, dict):
                        continue
                    call_id = call.get("id") or call.get("call_id")
                    if isinstance(call_id, str) and call_id.strip():
                        calls.append(call_id.strip())
        elif message.get("role") == "tool":
            call_id = message.get("tool_call_id") or message.get("call_id")
            if isinstance(call_id, str) and call_id.strip():
                results.append(call_id.strip())
    call_set = set(calls)
    result_set = set(results)
    return (
        f"calls={len(calls)} results={len(results)} "
        f"paired={len(call_set & result_set)} "
        f"missing_results={len(call_set - result_set)} "
        f"orphan_results={len(result_set - call_set)} "
        f"duplicate_calls={len(calls) - len(call_set)} "
        f"duplicate_results={len(results) - len(result_set)}"
    )


def _is_native_question_arguments(arguments: Any) -> bool:
    """Recognize the OMP built-in ``ask`` payload independent of its schema."""
    if not isinstance(arguments, dict) or not isinstance(arguments.get("questions"), list):
        return False
    questions = arguments["questions"]
    if not questions:
        return False
    for question in questions:
        if not isinstance(question, dict):
            return False
        if not isinstance(question.get("id"), str) or not question["id"].strip():
            return False
        if not isinstance(question.get("question"), str) or not question["question"].strip():
            return False
        options = question.get("options")
        if not isinstance(options, list) or not options:
            return False
        if any(
            not isinstance(option, dict)
            or not isinstance(option.get("label"), str)
            or not option["label"].strip()
            for option in options
        ):
            return False
    return True


def _validate_tool_call_arguments(
    calls: list[dict[str, Any]],
    tools: Any,
    *,
    provider: str,
    model: str,
    request_id: str | None,
    messages: Any = None,
    audit: Any = None,
) -> None:
    """Leave tool-argument parsing and schema repair to OMP.

    OMP owns the tool execution loop and can return a schema-validation error
    to the model so it can supply missing fields or repair malformed/partial
    JSON. The gateway must not invent values for required arguments (for
    example file contents or command inputs). Tool declaration, tool-choice,
    and safety checks remain separate responsibilities.
    """
    if not calls:
        return

    from tusker_gateway.tool_learning import observe_tool_calls

    observe_tool_calls(
        calls,
        tools,
        messages=messages,
        provider=provider,
        model=model,
        request_id=request_id,
        audit=audit,
    )

    # Do not parse or rewrite the argument string here. In particular, an
    # incomplete JSON fragment is still useful to OMP: its tool executor can
    # return a structured tool error to the model, which can then retry with
    # corrected arguments. Rejecting it at the gateway terminates that loop.
    return


def _assemble_stream_tool_calls(frames: list[bytes]) -> list[dict[str, Any]]:
    """Assemble native streamed argument fragments into complete calls."""
    assembled: dict[tuple[int, int], dict[str, Any]] = {}
    order: list[tuple[int, int]] = []
    for frame in frames:
        stripped = frame.strip()
        if not stripped.startswith(b"data: "):
            continue
        try:
            obj = json.loads(stripped[len(b"data: ") :])
        except (json.JSONDecodeError, UnicodeDecodeError):
            continue
        choices = obj.get("choices")
        if not isinstance(choices, list):
            continue
        for choice in choices:
            if not isinstance(choice, dict):
                continue
            choice_index = choice.get("index", 0)
            try:
                choice_index = int(choice_index)
            except (TypeError, ValueError):
                choice_index = 0
            delta = choice.get("delta") or {}
            if not isinstance(delta, dict):
                continue
            tool_calls = delta.get("tool_calls")
            if not isinstance(tool_calls, list):
                continue
            for position, raw_call in enumerate(tool_calls):
                if not isinstance(raw_call, dict):
                    continue
                raw_index = raw_call.get("index", position)
                try:
                    call_index = int(raw_index)
                except (TypeError, ValueError):
                    call_index = position
                key = (choice_index, call_index)
                if key not in assembled:
                    assembled[key] = {
                        "id": raw_call.get("id"),
                        "type": raw_call.get("type", "function"),
                        "function": {"name": "", "arguments": ""},
                    }
                    order.append(key)
                current = assembled[key]
                if raw_call.get("id") and not current.get("id"):
                    current["id"] = raw_call["id"]
                function = raw_call.get("function") or {}
                if not isinstance(function, dict):
                    continue
                if function.get("name"):
                    # Streaming providers may send suffix fragments, cumulative
                    # snapshots, or repeated copies of a function name.
                    name = str(function["name"])
                    previous = current["function"]["name"]
                    if not previous:
                        current["function"]["name"] = name
                    elif name == previous:
                        pass
                    elif name.startswith(previous):
                        current["function"]["name"] = name
                    elif not previous.endswith(name):
                        current["function"]["name"] += name
                if "arguments" in function:
                    current["function"]["arguments"] += _tool_argument_text(
                        function.get("arguments")
                    )
    return [assembled[key] for key in order]


def _response_tool_calls(response: dict[str, Any]) -> list[dict[str, Any]]:
    """Extract complete tool calls from a normalized chat response."""
    from tusker_gateway.tool_formats import normalize_tool_calls

    calls: list[dict[str, Any]] = []
    choices = response.get("choices")
    if not isinstance(choices, list):
        return calls
    for choice in choices:
        if not isinstance(choice, dict):
            continue
        message = choice.get("message") or {}
        if isinstance(message, dict):
            raw_calls = message.get("tool_calls")
            if raw_calls is None and message.get("function_call") is not None:
                raw_calls = [message["function_call"]]
            calls.extend(normalize_tool_calls(raw_calls))
    return calls


def _response_has_visible_content(response: dict[str, Any]) -> bool:
    """Return whether a complete response contains client-visible text.

    Reasoning leaked into the content channel is not visible: OMP heals it
    into a thinking block, and a turn holding nothing but thinking is not
    deliverable.
    """
    choices = response.get("choices")
    if not isinstance(choices, list):
        return False
    for choice in choices:
        if not isinstance(choice, dict):
            continue
        message = choice.get("message") or {}
        if not isinstance(message, dict):
            continue
        content = message.get("content")
        if isinstance(content, str) and has_visible_text(content):
            return True
    return False


def _validate_complete_tool_response(
    response: dict[str, Any],
    tools: Any,
    *,
    provider: str,
    model: str,
    request_id: str | None,
    require_tool_call: bool,
    reject_empty: bool,
    tool_choice: Any = None,
    explicitly_authorized: bool = False,
    greylisted: bool = False,
    argument_regex: re.Pattern[str] | None = None,
    content_regex: re.Pattern[str] | None = None,
    messages: Any = None,
    force_deny: bool = False,
    native_questions: bool = False,
    audit: Any = None,
) -> dict[str, Any]:
    """Validate a complete provider response before it can reach the client."""
    calls = _response_tool_calls(response)
    _validate_tool_call_contract(
        calls,
        tools,
        tool_choice=tool_choice,
        require_tool_call=require_tool_call,
    )
    if calls:
        _validate_tool_call_arguments(
            calls,
            tools,
            provider=provider,
            model=model,
            request_id=request_id,
            messages=messages,
            audit=audit,
        )
    mode = high_impact_mode()
    if calls:
        _policy_evaluation_event(
            calls,
            request_id=request_id,
            provider=provider,
            model=model,
            mode=mode,
            audit=audit,
        )
    # Non-overridable policy denials run before native ask/question so an
    # obviously malicious proposal cannot social-engineer the user into granting it.
    _enforce_deterministic_tool_denial(
        calls,
        provider=provider,
        model=model,
        request_id=request_id,
        audit=audit,
    )
    content_action = _high_impact_content_kind(messages, content_regex=content_regex)
    native_authorized = (
        question_authorized(messages, calls, request_id=request_id, audit=audit)
        if calls
        else question_authorized_for_content(
            messages,
            content_action,
            request_id=request_id,
            audit=audit,
        )
        if content_action
        else False
    )
    mode = high_impact_mode()
    adaptive_call_approval = (
        mode == "adaptive"
        and _adaptive_requires_approval(
            calls,
            messages=messages,
            explicitly_authorized=explicitly_authorized,
            greylisted=greylisted,
            force_deny=force_deny,
            argument_regex=argument_regex,
        )
    )
    if (
        calls
        and native_questions
        and (mode == "approval" or adaptive_call_approval)
        and not native_authorized
    ):
        question_response = question_response_for_calls(
            calls,
            model=model,
            provider=provider,
            request_id=request_id,
            audit=audit,
        )
        if question_response is not None:
            return question_response
    if content_action and mode == "approval" and not native_authorized:
        return question_response_for_content(
            messages,
            content_action,
            model=model,
            matched_text=_high_impact_content_match(messages, content_regex=content_regex),
            provider=provider,
            request_id=request_id,
            audit=audit,
        )
    _enforce_high_impact_approval(
        calls,
        provider=provider,
        model=model,
        request_id=request_id,
        explicitly_authorized=explicitly_authorized,
        greylisted=greylisted,
        argument_regex=argument_regex,
        content_regex=content_regex,
        messages=messages,
        force_deny=force_deny,
        native_authorized=native_authorized,
        audit=audit,
    )
    if reject_empty and not calls and not _response_has_visible_content(response):
        raise UnusableToolResponseError(
            reason="reasoning_only_or_empty",
            reasoning_chars=0,
        )
    return response


async def _close_async_iterator(iterator: Any) -> None:
    """Close an async generator when stream preflight rejects a candidate."""
    close = getattr(iterator, "aclose", None)
    if close is not None:
        try:
            await close()
        except Exception:
            logger.debug("failed to close rejected upstream stream", exc_info=True)


async def _prepare_stream_result(
    result: Any,
    *,
    provider: str,
    model: str,
    request_id: str | None,
    tools_requested: bool,
    tools: list[dict[str, Any]] | None = None,
    require_tool_call: bool = False,
    tool_choice: Any = None,
    explicitly_authorized: bool = False,
    greylisted: bool = False,
    argument_regex: re.Pattern[str] | None = None,
    content_regex: re.Pattern[str] | None = None,
    messages: Any = None,
    force_deny: bool = False,
    redaction_tokenizer: Any = None,
    audit: Any = None,
) -> Any:
    """Validate a tool-bearing stream and return a stream ready for client consumption.

    Non-streaming responses with tools are fully validated upfront.

    Streaming responses with tools are streamed to the client immediately: frames
    are yielded as they arrive so the client sees content within the upstream TTFB
    rather than after full consumption.  When a terminal frame or EOF is reached,
    tool-call contract and argument validation run on the buffered frames.  If
    validation fails the iterator raises.  When no assistant output has reached
    the client yet, the stream loop recovers by re-dispatching to one
    alternative candidate; once visible output has been sent, only the client's
    own retry can recover.
    """
    if isinstance(result, dict) and (tools is not None or tool_choice is not None):
        from tusker_gateway.tool_formats import normalize_response_tool_calls

        normalized = normalize_response_tool_calls(
            result,
            source=f"{provider}/{model}",
            allowed_tool_names=tool_names(tools),
        )
        return _validate_complete_tool_response(
            normalized,
            tools,
            provider=provider,
            model=model,
            request_id=request_id,
            require_tool_call=require_tool_call,
            reject_empty=tools_requested,
            tool_choice=tool_choice,
            explicitly_authorized=explicitly_authorized,
            greylisted=greylisted,
            argument_regex=argument_regex,
            content_regex=content_regex,
            messages=messages,
            force_deny=force_deny,
            native_questions=True,
            audit=audit,
        )

    if not hasattr(result, "__aiter__"):
        return result

    normalized = _normalize_stream(
        result,
        provider=provider,
        model=model,
        request_id=request_id,
        tools_requested=tools_requested,
        require_tool_call=require_tool_call,
        detect_repeated_reasoning=True,
        restorer=redaction_tokenizer,
        allowed_tool_names=tool_names(tools),
    )

    async def _first_frame(
        iterator: AsyncIterator[bytes],
    ) -> tuple[bytes | None, AsyncIterator[bytes]]:
        """Await the first frame eagerly so the per-attempt idle budget applies.

        The bounded idle budget (``_provider_attempt_timeout_secs``) must still
        fire when an upstream connects but never produces a first byte. Awaiting
        the first frame inside the attempt window preserves that guarantee while
        keeping the rest of the stream delivered to the client as it arrives.
        """
        try:
            first = await anext(iterator)
        except StopAsyncIteration:
            return None, iterator
        return first, iterator

    if not tools_requested:
        return _PreparedStream(normalized)

    first_frame, rest = await _first_frame(normalized)

    # Buffer tools that are known to be action-capable so a risky call can be
    # replaced with OMP's native question tool. Preserve early streaming for
    # ordinary read-only tools; custom tools with risk-bearing arguments still
    # receive the complete-response guard on non-streaming requests.
    # Content-level high-impact guards must also see the complete candidate
    # before any provider tool frame is committed; otherwise the provider
    # call can leak before the native approval question replaces it.
    buffer_before_client = (
        tools_may_produce_high_impact(tools)
        or (
            high_impact_mode() == "approval"
            and _high_impact_content_kind(messages, content_regex=content_regex) is not None
        )
    )

    async def _early_stream(
        first_frame: bytes | None,
        iterator: AsyncIterator[bytes],
        raw_result: Any,
    ) -> AsyncIterator[bytes]:
        buffered: list[bytes] = []
        buffered_bytes = 0
        saw_tool_call = False
        saw_terminal = False
        try:

            async def frames() -> AsyncIterator[bytes]:
                if first_frame is not None:
                    yield first_frame
                async for chunk in iterator:
                    yield chunk

            async for frame in frames():
                buffered.append(frame)
                buffered_bytes += len(frame)
                if buffered_bytes > _tool_stream_preflight_max_bytes():
                    raise ToolCallContractError(reason="preflight_limit_exceeded")
                has_tool_call, has_terminal = _stream_frame_signal(frame)
                if has_tool_call:
                    saw_tool_call = True
                if has_terminal:
                    saw_terminal = True
                if not buffer_before_client:
                    yield frame
            assembled_calls = _assemble_stream_tool_calls(buffered)
            _validate_tool_call_contract(
                assembled_calls,
                tools,
                tool_choice=tool_choice,
                require_tool_call=require_tool_call,
            )
            content_action = _high_impact_content_kind(messages, content_regex=content_regex)
            native_content_authorized = (
                question_authorized_for_content(
                    messages,
                    content_action,
                    request_id=request_id,
                    audit=audit,
                )
                if content_action
                else False
            )
            if (
                content_action
                and high_impact_mode() == "approval"
                and not native_content_authorized
                and not assembled_calls
            ):
                question_response = question_response_for_content(
                    messages,
                    content_action,
                    model=model,
                    matched_text=_high_impact_content_match(messages, content_regex=content_regex),
                    provider=provider,
                    request_id=request_id,
                    audit=audit,
                )
                async for question_frame in _complete_chat_result_stream(question_response):
                    if question_frame != sse_done():
                        yield question_frame
                logger.info(
                    "native content question approval requested provider=%s model=%s request_id=%s",
                    provider,
                    model,
                    request_id or "unknown",
                )
                return
            if assembled_calls:
                _validate_tool_call_arguments(
                    assembled_calls,
                    tools,
                    provider=provider,
                    model=model,
                    request_id=request_id,
                    messages=messages,
                    audit=audit,
                )
                _policy_evaluation_event(
                    assembled_calls,
                    request_id=request_id,
                    provider=provider,
                    model=model,
                    mode=high_impact_mode(),
                    audit=audit,
                )
                _enforce_deterministic_tool_denial(
                    assembled_calls,
                    provider=provider,
                    model=model,
                    request_id=request_id,
                    audit=audit,
                )
                native_authorized = question_authorized(
                    messages,
                    assembled_calls,
                    request_id=request_id,
                    audit=audit,
                )
                stream_mode = high_impact_mode()
                adaptive_call_approval = (
                    stream_mode == "adaptive"
                    and _adaptive_requires_approval(
                        assembled_calls,
                        messages=messages,
                        explicitly_authorized=explicitly_authorized,
                        greylisted=greylisted,
                        force_deny=force_deny,
                        argument_regex=argument_regex,
                    )
                )
                if (
                    (stream_mode == "approval" or adaptive_call_approval)
                    and not native_authorized
                ):
                    question_response = question_response_for_calls(
                        assembled_calls,
                        model=model,
                        provider=provider,
                        request_id=request_id,
                        audit=audit,
                    )
                    if question_response is not None:
                        async for question_frame in _complete_chat_result_stream(
                            question_response
                        ):
                            if question_frame != sse_done():
                                yield question_frame
                        logger.info(
                            "native question approval requested provider=%s model=%s request_id=%s",
                            provider,
                            model,
                            request_id or "unknown",
                        )
                        return
                if content_action and stream_mode == "approval" and not native_content_authorized:
                    question_response = question_response_for_content(
                        messages,
                        content_action,
                        model=model,
                        matched_text=_high_impact_content_match(messages, content_regex=content_regex),
                        provider=provider,
                        request_id=request_id,
                        audit=audit,
                    )
                    async for question_frame in _complete_chat_result_stream(question_response):
                        if question_frame != sse_done():
                            yield question_frame
                    logger.info(
                        "native content question approval requested provider=%s model=%s request_id=%s",
                        provider,
                        model,
                        request_id or "unknown",
                    )
                    return
                _enforce_high_impact_approval(
                    assembled_calls,
                    provider=provider,
                    model=model,
                    request_id=request_id,
                    explicitly_authorized=explicitly_authorized,
                    greylisted=greylisted,
                    argument_regex=argument_regex,
                    content_regex=content_regex,
                    messages=[] if native_content_authorized else messages,
                    force_deny=force_deny,
                    native_authorized=native_authorized,
                    audit=audit,
                )
            if content_action and high_impact_mode() == "approval" and not native_content_authorized:
                question_response = question_response_for_content(
                    messages,
                    content_action,
                    model=model,
                    matched_text=_high_impact_content_match(messages, content_regex=content_regex),
                    provider=provider,
                    request_id=request_id,
                    audit=audit,
                )
                async for question_frame in _complete_chat_result_stream(question_response):
                    if question_frame != sse_done():
                        yield question_frame
                logger.info(
                    "native content question approval requested provider=%s model=%s request_id=%s",
                    provider,
                    model,
                    request_id or "unknown",
                )
                return
            if buffer_before_client:
                for buffered_frame in buffered:
                    yield buffered_frame
            preflight_decision = (
                "tool_call" if saw_tool_call else "terminal" if saw_terminal else "eof"
            )
            logger.info(
                "tool stream preflight provider=%s model=%s request_id=%s decision=%s "
                "frames=%d bytes=%d calls=%s integrity=%s",
                provider,
                model,
                request_id or "unknown",
                preflight_decision,
                len(buffered),
                buffered_bytes,
                _tool_call_signature(assembled_calls),
                (
                    _tool_call_integrity_signature(assembled_calls)
                    if tool_diagnostics_enabled()
                    else "disabled"
                ),
            )
        except Exception:
            await _close_async_iterator(iterator)
            await _close_async_iterator(raw_result)
            raise

    return _PreparedStream(_early_stream(first_frame, rest, result))



def _client_facing_model_alias(requested_model: Any) -> str | None:
    """Return the model id clients should see, or None to leave as-is.

    Pool and default-code routes hide the concrete backend behind a virtual
    alias, so responses must echo the client's requested string instead of
    leaking the provider's internal model id (which also breaks
    client-side caches and routing keyed on the advertised name).
    Explicit provider-prefixed passthrough keeps the upstream identity
    because the client selected that exact model.
    """
    if not isinstance(requested_model, str):
        return None
    model = requested_model.strip()
    if not model:
        return None
    route = resolve_route(model, {"model": model})
    if route.kind not in {"pool", "code"}:
        return None
    return model


def _pool_name(body: dict[str, Any]) -> str | None:
    route = resolve_route(body.get("model"), body)
    if route.kind in {"pool", "code"}:
        return route.pool_name or "code"
    if route.kind == "swarm":
        return "swarm"
    return None


def _tool_choice_requires_call(tool_choice: Any) -> bool:
    """Return whether an OpenAI chat request requires a tool call."""
    if tool_choice == "required":
        return True
    return isinstance(tool_choice, dict) and tool_choice.get("type") == "function"


def _resolve_api_key(request: web.Request) -> str:
    """Return the OpenAI/Anthropic caller key used for quota scoping."""
    from tusker_gateway.identity import extract_api_key

    return extract_api_key(request)


def _request_conversation_id(
    request: web.Request,
    body: dict[str, Any],
    caller_key: str,
) -> str:
    """Resolve the stable conversation ID used by provider-specific headers."""
    for header_name in (
        "x-opencode-session",
        "x-conversation-id",
        "x-session-id",
        "x-omp-session-id",
    ):
        value = _sanitize_opencode_session_id(request.headers.get(header_name))
        if value:
            return value

    for field_name in ("session_id", "conversation_id"):
        value = _sanitize_opencode_session_id(body.get(field_name))
        if value:
            return value

    metadata = body.get("metadata")
    if isinstance(metadata, dict):
        for field_name in ("session_id", "conversation_id"):
            value = _sanitize_opencode_session_id(metadata.get(field_name))
            if value:
                return value

    return _stable_opencode_session_id(body.get("messages"), caller_key=caller_key)


def _conversation_log_id(value: str | None) -> str:
    """Return a stable, non-sensitive identifier for stream diagnostics."""
    if not value:
        return "none"
    return hashlib.sha256(value.encode("utf-8")).hexdigest()[:12]

def _rtk_opt_out(request: Any) -> bool:
    """Honor the documented ``X-Rtk-Token-Saver: off`` per-request opt-out.

    ``request`` may be a SimpleNamespace in tests, so the header lookup must
    tolerate a missing ``headers`` attribute.
    """
    try:
        headers = getattr(request, "headers", None)
        if not headers:
            return True
        return str(headers.get("X-Rtk-Token-Saver", "")).strip().lower() != "off"
    except Exception:  # noqa: BLE001 - a header must never break a turn
        return True


def _context_advisory_headers(
    body: Any,
    tools: Any,
    provider: str | None,
    model: str | None,
    prompt_estimate: int | None = None,
) -> dict[str, str]:
    """Advisory prompt/context numbers for a response. Never raises.

    ``prompt_estimate`` lets the caller pass the value dispatch already
    computed, instead of re-serializing the whole conversation a second time
    (0.61 ms on a 760k-token prompt).
    """
    try:
        messages = (body or {}).get("messages") if isinstance(body, dict) else None
        return context_advisory_headers(
            messages,
            tools,
            provider=provider,
            model=model,
            model_hint=(body or {}).get("model") if isinstance(body, dict) else None,
            prompt_estimate=prompt_estimate,
        )
    except Exception:  # noqa: BLE001 - an advisory must never fail a turn
        logger.debug("context advisory headers failed", exc_info=True)
        return {}



def _estimated_tokens(messages: list[dict[str, Any]]) -> int:
    """Rough prompt-token estimate for budget pre-flight.

    We don't have tiktoken in this image, so we use a coarse char-based
    estimate (1 token ~= 4 chars). The pre-flight is intentionally
    conservative — over-budgeting a request by a few hundred tokens is
    fine, under-budgeting causes a 429 after the provider call which is
    worse.
    """
    chars = 0
    for m in messages:
        if not isinstance(m, dict):
            continue
        content = m.get("content", "")
        if isinstance(content, str):
            chars += len(content)
        elif isinstance(content, list):
            for part in content:
                if isinstance(part, dict):
                    for key in ("text", "thinking", "reasoning", "reasoning_content", "content"):
                        value = part.get(key)
                        if isinstance(value, str) and value:
                            chars += len(value)
                            break
                    else:
                        chars += len(str(part))
                else:
                    chars += len(str(part))
        for field in ("reasoning_content", "reasoning", "reasoning_details", "thinking", "thinking_blocks"):
            value = m.get(field)
            if isinstance(value, str):
                chars += len(value)
            elif value is not None:
                chars += len(json.dumps(value, default=str))
        fc = m.get("function_call")
        if isinstance(fc, dict):
            chars += len(json.dumps(fc, default=str))
        if m.get("tool_calls"):
            chars += len(json.dumps(m["tool_calls"], default=str))
        for field in ("name", "tool_call_id", "call_id"):
            value = m.get(field)
            if isinstance(value, str):
                chars += len(value)
    return max(1, chars // 4)


# Request fields handled separately by the gateway. Everything else from
# the request body is forwarded upstream as-is so callers can pass
# max_tokens / temperature / top_p / stop / seed / response_format / etc.
# without us needing to maintain a whitelist. Without this passthrough,
# upstream providers fall back to their own tiny defaults (often 256-512
# tokens) and the model silently truncates mid-task with a StopReason
# of 'length' that OMP then interprets as 'finished'.
_GATEWAY_HANDLED_FIELDS = frozenset(
    {
        "model",
        "messages",
        "stream",
        "tools",
        "tool_choice",
        "session_id",
        "conversation_id",
    }
)


def _build_extra_body(body: dict[str, Any]) -> dict[str, Any]:
    """Extract passthrough fields from a request body.

    Returns a dict of fields that should be forwarded to the upstream
    provider as `extra_body`, excluding fields the gateway already
    handles (model/messages/stream/tools/tool_choice).

    Modern OpenAI clients send `max_completion_tokens` while older
    providers and the codex Responses API only support `max_tokens`.
    Map the newer name to the older one so requests don't get rejected.
    """
    extra = {k: v for k, v in body.items() if k not in _GATEWAY_HANDLED_FIELDS}
    if "max_completion_tokens" in extra and "max_tokens" not in extra:
        extra["max_tokens"] = extra.pop("max_completion_tokens")
    return extra


def _has_non_text_content(messages: Any) -> bool:
    """Return True for image/audio/tool content that semantic caching skips."""
    if not isinstance(messages, list):
        return True
    for message in messages:
        if not isinstance(message, dict):
            return True
        if message.get("role") in {"tool", "function"}:
            return True
        if message.get("tool_calls") or message.get("function_call"):
            return True
        content = message.get("content")
        if isinstance(content, list):
            for part in content:
                if not isinstance(part, dict) or part.get("type") not in {"text", "input_text"}:
                    return True
    return False


def _has_tool_content(messages: Any) -> bool:
    """Return True when the conversation contains tool state or calls."""
    if not isinstance(messages, list):
        return True
    for message in messages:
        if not isinstance(message, dict):
            return True
        if message.get("role") in {"tool", "function"}:
            return True
        if message.get("tool_calls") or message.get("function_call"):
            return True
    return False


def _semantic_cache_bypass_reason(
    body: dict[str, Any],
    *,
    pool_name: str,
    api_key: str,
    sem_cache: Any,
    zdr_pool: bool = False,
) -> str | None:
    """Return why a request is ineligible for approximate response reuse."""
    if not api_key:
        return "missing_caller_scope"
    if zdr_pool or pool_name in getattr(sem_cache.config, "excluded_pools", ("privacy",)):
        return "excluded_pool"
    if body.get("stream"):
        return "streaming"
    if body.get("tools"):
        return "tools"
    if body.get("tool_choice") is not None:
        return "tool_choice"
    if _has_non_text_content(body.get("messages")):
        return "non_text_content"
    if body.get("response_format") is not None:
        return "response_format"
    if not getattr(sem_cache.config, "require_deterministic", True):
        return None

    temperature = body.get("temperature")
    if (
        isinstance(temperature, bool)
        or not isinstance(temperature, (int, float))
        or float(temperature) != 0.0
    ):
        return "temperature_not_zero"
    top_p = body.get("top_p")
    if top_p is not None and (
        isinstance(top_p, bool) or not isinstance(top_p, (int, float)) or float(top_p) != 1.0
    ):
        return "top_p_not_one"
    for field in ("presence_penalty", "frequency_penalty"):
        value = body.get(field)
        if value is not None and (
            isinstance(value, bool) or not isinstance(value, (int, float)) or float(value) != 0.0
        ):
            return f"{field}_nonzero"
    if body.get("n", 1) != 1:
        return "multiple_completions"
    if body.get("logit_bias"):
        return "logit_bias"
    return None


def _select_cache_route_target(
    config: dict[str, Any],
    body: dict[str, Any],
    request: web.Request,
    breaker: CircuitBreaker | None,
) -> tuple[str, str] | None:
    """Resolve one healthy concrete route for a semantic-cache namespace."""
    route = resolve_route(body.get("model"), body)
    if route.kind == "passthrough" and route.provider and route.model:
        if provider_route_is_disabled(config, route.provider):
            raise ProviderRouteDisabledError(route.provider)
        if model_is_blacklisted(config, route.provider, route.model):
            raise BadRequestError(
                f"model route is blacklisted: {route.provider}/{route.model}",
                code="model_blacklisted",
            )
        if tools_include_high_impact(body.get("tools")) and not model_is_trusted_for_high_impact(
            config, route.provider, route.model
        ):
            raise BadRequestError(
                f"model is not trusted for high-impact tools: {route.provider}/{route.model}",
                code="high_impact_model_not_trusted",
            )
        if breaker is not None and not breaker.is_available_for_readonly_use(
            route.provider, route.model
        ):
            return None
        return route.provider, route.model
    if route.kind not in {"pool", "code"}:
        return None

    pool_name = route.pool_name or "code"
    pool_manager = request.app.get("pool_manager") or PoolManager(config)
    required_modalities = _required_input_modalities(body.get("messages"))
    requires_tools = bool(body.get("tools"))
    requires_image_tools = bool(
        required_modalities and "image" in required_modalities and requires_tools
    )
    requires_structured_output = _requires_structured_output(body, pool_name)
    excluded: set[tuple[str, str]] = set()
    while True:
        select_kwargs: dict[str, Any] = {
            "excluded": set(excluded),
            "required_input_modalities": required_modalities,
            "high_impact_tools": tools_include_high_impact(body.get("tools")),
            "context_tokens": required_context_tokens(
                estimate_prompt_tokens(body.get("messages"), body.get("tools"))
            ),
        }
        if requires_tools:
            select_kwargs["requires_tools"] = True
        if requires_image_tools:
            select_kwargs["requires_image_tools"] = True
        if requires_structured_output:
            select_kwargs["requires_structured_output"] = True
        allowed_providers = provider_patterns_for_request(request)
        if allowed_providers is not None:
            select_kwargs["allowed_providers"] = allowed_providers
        allowed_models = model_patterns_for_request(request)
        if allowed_models is not None:
            select_kwargs["allowed_models"] = allowed_models
        selected = pool_manager.select(pool_name, **select_kwargs)
        if selected is None:
            return None
        if breaker is None or breaker.is_available_for_readonly_use(
            selected[0], selected[1]
        ):
            return selected
        excluded.add(selected)


def _cooldown_for_exc(
    exc: Exception,
    *,
    consecutive_failures: int = 0,
) -> float | None:
    """Derive a circuit-breaker cooldown from a provider error.

    Returns the backoff seconds (e.g. a long value for quota-exhaustion or a
    permanent 401/403/404) or ``None`` when the error is transient and the
    breaker should fall back to its policy cooldown.

    Accepts any exception carrying provider attributes (``upstream_status``,
    ``upstream_body``, ``code``, ``retry_after_secs``). A provider failure
    that surfaces as a raw exception rather than a ``GatewayError`` still
    earns the cooldown its status implies; gating on the type silently
    downgraded a 4xx whose 3600s window had already been computed.
    """
    from tusker_gateway.cooldown import _cooldown_seconds_for_provider_error

    try:
        if isinstance(exc, RateLimitError):
            return _cooldown_seconds_for_429({"body": exc.body or "", "headers": exc.headers})
        return _cooldown_seconds_for_provider_error(
            exc, consecutive_failures=consecutive_failures
        )
    except Exception:
        return None


def _sanitize_cross_provider_messages(messages: Any) -> list[dict[str, Any]]:
    """Strip opaque provider replay state for cross-provider failover.

    Assistant turns produced by upstream A can carry reasoning channels and
    opaque signatures that only A can consume. When a failover selects a
    different upstream B, that state is removed from a deep copy (the
    caller's conversation history is never mutated). Ordinary content and
    tool calls survive so B can still answer the same turn.
    """
    from tusker_gateway.protocol_signatures import strip_cross_provider_replay

    if not isinstance(messages, list):
        return messages
    sanitized: list[dict[str, Any]] = []
    for message in messages:
        if isinstance(message, dict) and message.get("role") == "assistant":
            sanitized.append(strip_cross_provider_replay(message, same_upstream=False))
        else:
            import copy as _copy

            sanitized.append(_copy.deepcopy(message))
    return sanitized


def _max_pool_provider_attempts() -> int:
    """Bound per-request fallback work so one outage cannot stall OMP.

    The bound must clear the number of routes a large pool can offer for one
    request shape, otherwise a request that walks a run of structurally dead
    candidates (rate-limited free tiers, stale credentials) can exhaust its
    budget while healthy candidates are still eligible. On 2026-11-01 the
    ``code`` pool had 19 eligible image+tools routes but six attempts, so
    ``req_661692d57974d957`` failed after four exhausted ``opencode-cli``
    free models with ten untried routes remaining.

    The request deadline and the optional
    ``TUSKER_PROVIDER_TOTAL_ATTEMPT_BUDGET_SECS`` still bound wall-clock
    cost; this cap only bounds how many distinct candidates are tried.
    """
    try:
        return max(1, int(os.environ.get("TUSKER_MAX_PROVIDER_ATTEMPTS", "12")))
    except ValueError:
        return 12


def _max_previsible_failovers() -> int:
    """Bound re-dispatches that happen after the 200 but before visible output.

    The SSE headers and the assistant role frame are already committed, yet no
    assistant output has reached the client, so the candidate can still be
    swapped. Pools full of cheap routes hand back several candidates in a row
    whose tool turn is unusable (e.g. a DeepSeek DSML opener leaked as content
    with no structured call). A single retry is not enough there: the client
    then reads "the route was temporarily quarantined" although nothing was
    ever streamed. Each retry re-sends the whole prompt, so the count stays
    small and env-tunable.
    """
    try:
        return max(1, int(os.environ.get("TUSKER_MAX_PREVISIBLE_FAILOVERS", "3")))
    except ValueError:
        return 3


def _candidate_extra_body(
    extra_body: dict[str, Any],
    provider: str,
    model: str,
    *,
    prompt_estimate: int,
    request_id: str | None,
) -> dict[str, Any]:
    """Apply the reasoning floor, then fit ``max_tokens`` to the route's window."""
    floored = apply_max_tokens_floor(extra_body, provider, model)
    fitted, budget = fit_output_budget(floored, provider, model, prompt_estimate)
    logger.info(
        "context budget rid=%s candidate=%s/%s window=%s prompt_estimate=%d "
        "requested_max_tokens=%s effective_max_tokens=%s clamped=%s",
        request_id or "unknown",
        provider,
        model,
        budget.window or "undeclared",
        budget.prompt_estimate,
        budget.requested_max_tokens,
        budget.effective_max_tokens,
        budget.clamped,
    )
    return fitted



def _provider_total_attempt_budget_secs() -> float | None:
    """Return the aggregate wall-clock budget for all pool attempts, or None.

    The per-candidate idle budget bounds one attempt; it does not bound the
    sum. A chain of stalled candidates can therefore consume the whole
    request deadline before the loop reaches its remaining routes. This cap
    stops trying once the aggregate budget is spent so a request fails over
    (or fails) promptly instead of burning the caller's full timeout.

    ``0`` disables the cap. Unset defaults to ``None`` for backwards
    compatibility with existing deployments until enabled deliberately.
    """
    raw = os.environ.get("TUSKER_PROVIDER_TOTAL_ATTEMPT_BUDGET_SECS", "").strip()
    if not raw:
        return None
    try:
        value = float(raw)
    except (TypeError, ValueError):
        return None
    if value <= 0:
        return None
    return value


def _provider_attempt_timeout_secs(
    request: web.Request | None,
    provider: str | None = None,
    model: str | None = None,
    *,
    attempts_started_at: float | None = None,
) -> float:
    """Return the bounded idle budget for one pool candidate.

    A ``provider/model`` override takes precedence over a provider override.
    The result is capped by, in order: the request deadline, and the
    aggregate attempt budget measured from ``attempts_started_at``.
    """
    try:
        configured = max(
            0.1,
            float(os.environ.get("TUSKER_PROVIDER_ATTEMPT_TIMEOUT_SECS", "45")),
        )
    except (TypeError, ValueError):
        configured = 45.0
    if provider:
        from tusker_gateway.passthrough import _attempt_idle_secs

        override = _attempt_idle_secs(provider, model)
        if override is not None:
            configured = max(configured, override)
    total_budget = _provider_total_attempt_budget_secs()
    if total_budget is not None and attempts_started_at is not None:
        elapsed = asyncio.get_running_loop().time() - attempts_started_at
        configured = min(configured, max(0.0, total_budget - elapsed))
    if request is None or not hasattr(request, "get"):
        return max(0.0, configured)
    deadline_at = request.get("_deadline_at")
    if deadline_at is None:
        return max(0.0, configured)
    remaining = max(0.0, deadline_at - asyncio.get_running_loop().time())
    return max(0.0, min(configured, remaining - 0.25))




class _AttemptActivity:
    """Tracks upstream stream progress so a candidate is only failed on idle.

    Tool-stream preflight consumes the whole upstream stream inside the
    per-attempt timeout. A fixed wall-clock timeout kills candidates that are
    streaming fine but need longer than the budget in total (long reasoning
    phases, big tool-call payloads). The activity timestamp is bumped on
    every upstream chunk; the attempt budget applies to the *idle gap* since
    the last chunk (and to the initial connect/headers phase) instead of
    total elapsed time.
    """

    __slots__ = ("last", "started")

    def __init__(self) -> None:
        self.started = asyncio.get_running_loop().time()
        self.last: float | None = None

    def touch(self) -> None:
        """Record upstream progress now."""
        self.last = asyncio.get_running_loop().time()


def _attempt_touch_iterator(
    stream: Any,
    activity: _AttemptActivity,
) -> Any:
    """Wrap an upstream async iterator, bumping ``activity`` per chunk."""

    async def _wrapped() -> AsyncIterator[Any]:
        try:
            async for chunk in stream:
                activity.touch()
                yield chunk
        finally:
            await _close_async_iterator(stream)
    return _wrapped()


def _request_deadline_at(request: Any) -> float | None:
    """Return the request-level deadline timestamp, if one is attached."""
    if request is None or not hasattr(request, "get"):
        return None
    return request.get("_deadline_at")


async def _await_attempt(
    task: "asyncio.Task[Any]",
    *,
    budget: float,
    deadline_at: float | None,
    activity: _AttemptActivity,
) -> Any:
    """Wait for an attempt task with idle-based timeout extension.

    The task is failed with ``asyncio.TimeoutError`` when it produces no
    upstream progress for ``budget`` seconds (or when the overall request
    deadline would be exceeded), never merely because total elapsed time
    crossed ``budget`` while bytes kept arriving.
    """
    loop = asyncio.get_running_loop()
    while True:
        now = loop.time()
        last_progress = activity.last if activity.last is not None else activity.started
        wait = budget - (now - last_progress)
        if deadline_at is not None:
            wait = min(wait, deadline_at - now - 0.25)
        if wait <= 0:
            task.cancel()
            try:
                await task
            except (asyncio.CancelledError, Exception):
                pass
            raise asyncio.TimeoutError("provider attempt idle timeout")
        done, _ = await asyncio.wait({task}, timeout=wait)
        if done:
            return task.result()


def _tool_response_failure_cooldown_secs() -> float:
    """Return the quarantine window for a model that violates the tool contract."""
    try:
        return max(
            1.0,
            float(os.environ.get("TUSKER_TOOL_FAILURE_COOLDOWN_SECS", "300")),
        )
    except (TypeError, ValueError):
        return 300.0


def _quarantine_tool_response_failure(
    config: dict[str, Any],
    provider: str,
    model: str,
    exc: BaseException,
) -> None:
    """Temporarily exclude a model that emitted an unusable tool response."""
    if not isinstance(
        exc,
        (
            InvalidToolCallArgumentsError,
            MalformedToolCallError,
            RequiredToolCallError,
            ToolCallContractError,
            UnusableToolResponseError,
        ),
    ):
        return
    reason = getattr(exc, "reason", None)
    # Reasoning-only and output-budget exhaustion are request-specific; neither
    # is evidence that the route is permanently bad. Failover remains enabled,
    # but the route stays eligible for a later request.
    if reason in {"output_budget_exhausted", "reasoning_only_or_empty"} and not getattr(
        exc, "empty_response", False
    ):
        logger.warning(
            "tool response not quarantined provider=%s model=%s reason=%s",
            provider,
            model,
            reason,
        )
        return
    seconds = _tool_response_failure_cooldown_secs()
    from tusker_gateway.cooldown import global_tracker

    global_tracker().cooldown(provider, model, seconds)
    _persist_cooldown(config, provider, model, seconds)
    logger.warning(
        "tool response quarantine provider=%s model=%s seconds=%.0f reason=%s",
        provider,
        model,
        seconds,
        getattr(exc, "reason", getattr(exc, "code", type(exc).__name__)),
    )

    # An undeclared tool is deliberately forwarded to the connected client;
    # it is not evidence that the provider route is unusable.


def _quarantine_stream_loop(
    config: dict[str, Any],
    provider: str,
    model: str,
    exc: BaseException,
) -> None:
    """Temporarily exclude a route whose stream repeated a reasoning cycle."""
    if not isinstance(exc, ProviderStreamLoopError):
        return
    seconds = _tool_response_failure_cooldown_secs()
    from tusker_gateway.cooldown import global_tracker

    global_tracker().cooldown(provider, model, seconds)
    _persist_cooldown(config, provider, model, seconds)
    logger.warning(
        "stream loop quarantine provider=%s model=%s seconds=%.0f cycle_chars=%d repeats=%d",
        provider,
        model,
        seconds,
        exc.cycle_chars,
        exc.repeats,
    )


def _pool_failure_summary(exc: BaseException) -> str:
    """Return a bounded, redacted provider failure for operational logs."""
    body = getattr(exc, "upstream_body", None) or getattr(exc, "body", None) or str(exc)
    return _safe_upstream_body(str(body), limit=300)


_RAW_JSON_BODY_RE = re.compile(r'^\s*[\{\[]')
_RAW_JSON_OBJECT_RE = re.compile(r'^\s*\{[^{}]*"[^"]+"\s*:')
_JSON_KEY_VALUE_LINE_RE = re.compile(r'\\?"[a-zA-Z0-9_]+\\?"\s*:')


def _looks_like_provider_json_envelope(text: str) -> bool:
    """Detect any provider-shaped JSON envelope, regardless of field names.

    The existing suppression guarded only the OpenAI ``{"error": {...}}``
    shape via ``"error" in text``. xAI/Grok and others emit
    ``{"statusCode": ..., "message": ...}`` envelopes with no ``error`` key,
    and those slipped through to the client as the rendered error string.
    """
    if not text:
        return False
    stripped = text.strip()
    if not (stripped.startswith("{") and stripped.endswith("}")):
        return False
    if not _RAW_JSON_OBJECT_RE.match(stripped):
        return False
    # ``"key": `` shape check: any key-like quoted token followed by a
    # colon is evidence of a JSON object. Guards against an upstream that
    # accidentally returns a bare ``{...}`` substring without a real key.
    return bool(_JSON_KEY_VALUE_LINE_RE.search(stripped))


def _client_safe_failure_detail(exc: BaseException) -> str:
    """Return a client-safe failure detail, or "" when it must stay internal.

    ``_pool_failure_summary`` is an operator-facing rendering: it prefers the
    raw upstream body so logs are diagnosable. That is exactly what must not
    reach a client. A body that is a provider JSON envelope (or any structure
    carrying an ``error`` object) is suppressed; a message the gateway itself
    authored - transport timeouts, local lease exhaustion - is still useful
    and is returned.
    """

    upstream_body = getattr(exc, "upstream_body", None)
    if upstream_body:
        text = str(upstream_body).strip()
        if (
            _RAW_JSON_BODY_RE.match(text)
            or '"error"' in text
            or _looks_like_provider_json_envelope(text)
        ):
            return ""
    own_message = getattr(exc, "message", None) or str(exc)
    own_message = str(own_message).strip()
    if not own_message or _RAW_JSON_BODY_RE.match(own_message):
        return ""
    # Non-OpenAI envelopes such as ``{"statusCode": 429, "message": ...}``
    # from xAI/Grok attach the entire JSON to ``exc.message`` (not
    # ``upstream_body``), so the suppression needs to run on the message
    # path too. Without this, a mid-stream 429 dumps the upstream envelope
    # into the SSE ``data: {"error": {"message": "..."}}`` text the client
    # reads verbatim (see incident req_50a994b481aa7fe3, 2026-10-21).
    if _looks_like_provider_json_envelope(own_message):
        return ""
    # A provider message frequently embeds the body verbatim
    # (``Provider returned 400: {json}``). Drop just that tail.
    if '"error"' in own_message:
        own_message = own_message.split('{"error"')[0].rstrip(" :")
    return _safe_upstream_body(own_message, limit=200)


_LOCAL_STORE_MODULES = frozenset({"psycopg", "psycopg_pool", "sqlite3"})


def _is_local_state_store_fault(exc: BaseException | None) -> bool:
    """Return whether ``exc`` came from the gateway's own state store.

    A control-plane fault (PostgreSQL/SQLite on the state database) is the
    gateway's problem, not the upstream provider's. Reporting it as an
    "Upstream provider error" sends operators to the wrong system: on
    2026-11-24 an NFS flock EIO on the audit volume was surfaced that way,
    and on 2026-12-14 a ``cached plan must not change result type`` from the
    breaker table was too. Detection is by origin, not by message: psycopg and
    sqlite3 exceptions carry their own module, and any driver-level exception
    exposes ``sqlstate``.
    """
    if exc is None:
        return False
    root = (type(exc).__module__ or "").split(".", 1)[0]
    if root in _LOCAL_STORE_MODULES:
        return True
    for cause in (exc, exc.__cause__, exc.__context__):
        if cause is not None and getattr(cause, "sqlstate", None) is not None:
            return True
    return False


def _is_capacity_failure(exc: BaseException | None) -> bool:
    """Return whether an exception represents provider/shared capacity.

    Some tests and adapters surface a generic ``ProviderError`` with the
    capacity marker only in ``message`` or ``str(exc)``. Keep the recovery
    decision aligned with the public-response sanitizer instead of relying
    only on the specialized exception class.
    """
    if exc is None:
        return False
    if isinstance(exc, ProviderCapacityError):
        return True
    detail = " ".join(
        str(value)
        for value in (
            getattr(exc, "upstream_body", None),
            getattr(exc, "message", None),
            str(exc),
        )
        if value
    )
    return is_capacity_error(detail)


_PROVIDER_WIDE_RATE_LIMIT_PROVIDERS = frozenset({
    # Enterprise Copilot answers pooled requests with a provider-wide
    # quota/rate-limit 429 that the calling tenant does not own. Surfacing it
    # as a client 429 tells the caller that *its* quota is gone, so the
    # gateway instead reports retryable upstream unavailability once failover
    # has no candidates left.
    "github-copilot-enterprise",
})
def _internalize_github_copilot_rate_limit(
    provider: str,
    exc: RateLimitError,
) -> ProviderCapacityError | None:
    """Convert Enterprise Copilot 429s into pool-internal unavailability."""
    if str(provider or "").strip().lower() not in _PROVIDER_WIDE_RATE_LIMIT_PROVIDERS:
        return None
    return ProviderCapacityError(
        group="github-copilot-enterprise",
        detail=exc.body or "GitHub Copilot Enterprise returned HTTP 429",
    )


# Failure labels recorded by _record_failure that mean "upstream 429".
_RATE_LIMIT_FAILURE_CLASSES = frozenset({"rate_limit_exceeded", "RateLimitError"})


def _provider_rate_limit_is_external(exc: BaseException) -> bool:
    """Whether a provider 429 may be reported to the client as a 429."""
    provider = str(getattr(exc, "provider", "") or "").strip().lower()
    return provider not in _PROVIDER_WIDE_RATE_LIMIT_PROVIDERS


def _retry_after_seconds_for_exc(exc: BaseException) -> int:
    """Return the backoff a client is told to use for a provider 429.

    One derivation for every client-facing 429 surface (JSON envelope and
    in-band stream frame) so neither can drift from the window the gateway
    itself enforces: a provider header wins, otherwise the body is parsed by
    the same helper the cooldown tracker uses.

    A fixed fallback here told clients to retry in 5s while the route stayed
    quarantined for minutes, so retries walked back into the same 429. On
    2026-11-01 the privacy pool repeated that cycle for the whole cooldown
    window.
    """
    header_value = _provider_retry_after_header(
        getattr(exc, "headers", None) or None
    )
    if header_value is not None:
        try:
            return max(1, int(float(header_value)))
        except (TypeError, ValueError):
            pass
    try:
        seconds = _cooldown_seconds_for_429(
            {
                "body": str(getattr(exc, "body", None) or ""),
                "headers": dict(getattr(exc, "headers", None) or {}),
            }
        )
    except Exception:
        seconds = float(os.environ.get("TUSKER_PROVIDER_RETRY_AFTER_SECS", "5"))
    return max(1, int(round(seconds)))


def _provider_rate_limit_response(
    exc: RateLimitError,
    *,
    request_id: str | None = None,
) -> web.Response:
    """Surface a provider 429 instead of collapsing it into a 502.

    Preserving the status and Retry-After lets the client back off on the
    provider's own schedule. The upstream body stays hidden; only a generic
    message plus the quota signal (when the body indicates quota exhaustion)
    are exposed. The request ID is appended so the caller correlates the
    sanitized answer with the gateway's structured logs, like every other
    sanitized failure branch.
    """
    suffix = f" Request ID: {request_id}." if request_id else ""
    headers: dict[str, str] = {}
    quota_exhausted = is_account_quota_exhausted(str(getattr(exc, "body", None) or ""))
    if quota_exhausted:
        # Machine-readable signal for the maintenance qualification path;
        # mirrors the existing capacity-failure handler.
        headers["X-Tusker-Provider-Failure"] = "provider_quota"
    retry_after_secs = _retry_after_seconds_for_exc(exc)
    headers["Retry-After"] = str(retry_after_secs)
    message = (
        "Upstream provider quota exhausted; retry after the upstream quota window resets."
        if quota_exhausted
        else (
            "Upstream provider rate limit exceeded; retry in about "
            f"{retry_after_secs}s."
        )
    ) + suffix
    return web.json_response(
        openai_error(message, code="rate_limit_exceeded", error_type="rate_limit_error"),
        status=429,
        headers=headers,
    )


def _provider_retry_after_header(headers: dict[str, str] | None) -> str | None:
    """Case-insensitive Retry-After lookup from the provider's response headers."""
    if not headers:
        return None
    for key, value in headers.items():
        if str(key).lower() == "retry-after":
            candidate = str(value).strip()
            if candidate:
                return candidate
    return None


def _public_provider_failure_response(
    exc: BaseException,
    *,
    route_kind: str | None = None,
    request_id: str | None = None,
) -> web.Response:
    """Hide provider error details without changing other error semantics.

    Raw upstream error bodies (schema mismatches, quota messages, internal
    stack traces) must never reach the connected client. The full detail is
    already persisted to the structured access log via ``logger.warning``
    in the caller; here we only return a generic message plus a stable
    error code the caller can switch on.
    """
    if isinstance(exc, RateLimitError):
        if not _provider_rate_limit_is_external(exc):
            # An explicit upstream window (or the gateway's own cooldown
            # window) is authoritative: answering a fixed 5s told clients
            # to retry into a route the gateway was still quarantining.
            header_value = _provider_retry_after_header(
                getattr(exc, "headers", None) or None
            )
            if header_value is not None:
                retry_after = _retry_after_seconds_for_exc(exc)
            else:
                try:
                    retry_after = max(
                        1,
                        int(float(os.environ.get("TUSKER_PROVIDER_RETRY_AFTER_SECS", "5"))),
                    )
                except (TypeError, ValueError):
                    retry_after = 5
            suffix = f" Request ID: {request_id}." if request_id else ""
            return web.json_response(
                openai_error(
                    "Upstream provider capacity is unavailable; retry shortly." + suffix,
                    code="service_unavailable",
                    error_type="server_error",
                ),
                status=503,
                headers={"Retry-After": str(retry_after)},
            )
        return _provider_rate_limit_response(exc, request_id=request_id)

    suffix = f" Request ID: {request_id}." if request_id else ""
    if _is_local_state_store_fault(exc):
        # The gateway's own state store failed; this is retryable gateway
        # unavailability, not a provider verdict. 503 keeps clients from
        # quarantining a healthy route for a local database fault.
        return web.json_response(
            openai_error(
                "The gateway's state store failed while handling this request; "
                "retry shortly." + suffix,
                code="state_store_unavailable",
                error_type="server_error",
            ),
            status=503,
            headers={"Retry-After": "5"},
        )
    if not _is_capacity_failure(exc):
        upstream_body = (
            getattr(exc, "body", None)
            or getattr(exc, "upstream_body", None)
            or getattr(exc, "message", None)
            or str(exc)
        )
        headers = {}
        upstream_status = getattr(exc, "upstream_status", None)
        if upstream_status in (401, 403):
            # Preserve the entitlement/credential signal through the sanitized
            # body. The maintenance qualification path uses it to classify a
            # durable auth failure instead of re-probing a route this
            # credential can never access.
            headers["X-Tusker-Provider-Failure"] = "provider_auth"
            public_message = (
                "Upstream provider rejected the gateway credential for this "
                "model; the route stays excluded until the credential changes."
            )
        elif is_account_quota_exhausted(str(upstream_body)):
            # Keep the public error body generic while exposing a safe,
            # machine-readable signal to the maintenance qualification path.
            headers["X-Tusker-Provider-Failure"] = "provider_quota"
            public_message = (
                "Upstream provider quota exhausted; retry after the upstream quota window resets."
            )
        else:
            if route_kind == "direct":
                public_message = (
                    "The requested upstream provider route failed; retry shortly "
                    "or choose another provider."
                )
            else:
                public_message = (
                    "Upstream provider request failed; the gateway could not find a "
                    "healthy candidate. Retry shortly."
                )
            # The message points operators at the request ID, so it must carry
            # one; without it the triage hint was unactionable.
            public_message += suffix or (
                " Contact the gateway operator with the request ID."
            )
        return web.json_response(
            openai_error(
                public_message,
                code="provider_error",
                error_type="provider_error",
            ),
            status=502,
            headers=headers,
        )
    try:
        retry_after = max(
            1,
            int(float(os.environ.get("TUSKER_PROVIDER_RETRY_AFTER_SECS", "5"))),
        )
    except (TypeError, ValueError):
        retry_after = 5
    return web.json_response(
        openai_error(
            "No healthy upstream model is currently available; retry shortly."
            + suffix,
            code="service_unavailable",
            error_type="server_error",
        ),
        status=503,
        headers={"Retry-After": str(retry_after)},
    )


# Post-commit stream failures that may still fail over to another pool
# candidate: the client has received only the assistant role frame, so nothing
# assistant-visible is lost by splicing in a different route. These are the
# codes the chat streaming path (passthrough SSE envelopes, premature EOF,
# idle reads) and the CLI adapters actually raise. Validation and approval
# failures keep their dedicated handling, and ``upstream_error`` is
# media-provider only.
_STREAM_RECOVERY_CODES = frozenset({
    "provider_error",
    "upstream_timeout",
    "upstream_stream_incomplete",
    # A truncated upstream body (aiohttp.ClientPayloadError, wrapped as
    # ProviderStreamClosedError). Carries no assistant-visible output, so it
    # is eligible for the same single pre-visible failover it had before the
    # wrap, when it surfaced as a bare ClientError.
    "stream_closed_prematurely",
    "upstream_stream_invalid",
    "invalid_upstream_response",
    "cli_failed",
    "claude_code_cli_failed",
    "claude_code_cli_quota",
    "opencode_cli_failed",
    # A provider 429 carries no assistant-visible output, so one alternative
    # candidate can still absorb the turn. Without this code the pre-visible
    # failover gate rejects it and the rate limit is the terminal answer the
    # client sees (2026-10-21), even with healthy candidates still eligible.
    "rate_limit_exceeded",
})


def _stream_failure_can_fail_over(exc: BaseException) -> bool:
    """Whether a committed-stream failure is retryable before visible output.

    These failures carry no usable assistant output, so one alternative
    candidate can still be tried while only role/SSE metadata has reached the
    client.
    """
    if isinstance(
        exc,
        (
            ProviderEmptyStreamError,
            ProviderStreamLoopError,
            MalformedToolCallError,
            UnusableToolResponseError,
        ),
    ):
        return True
    if str(getattr(exc, "code", "") or "") in _STREAM_RECOVERY_CODES:
        return True
    return isinstance(
        exc,
        (
            ClientError,
            TransferEncodingError,
            asyncio.TimeoutError,
            asyncio.IncompleteReadError,
        ),
    )


def _public_stream_error(
    exc: BaseException,
    *,
    request_id: str,
    provider: str,
    model: str,
) -> tuple[str, str]:
    """Return safe, actionable details for a prepared SSE error frame."""
    if isinstance(exc, RateLimitError):
        # Enterprise Copilot 429s are provider-wide pool failures, not a
        # caller quota signal. The stream fallback path normally consumes
        # them before this function; this keeps the terminal frame safe when
        # no alternative candidate remains.
        if _provider_rate_limit_is_external(exc):
            # Name the window the gateway itself honours. "Retry shortly"
            # invited an immediate retry into a route still quarantined for
            # minutes (2026-11-01 privacy pool), which is the same defect the
            # JSON envelope's Retry-After had.
            message = (
                "Upstream provider rate limit exceeded; retry in about "
                f"{_retry_after_seconds_for_exc(exc)}s. "
                f"Request ID: {request_id}."
            )
            code = "rate_limit_exceeded"
        else:
            message = (
                "Upstream provider capacity is unavailable; retry shortly. "
                f"Request ID: {request_id}."
            )
            code = "service_unavailable"
    elif _is_capacity_failure(exc):
        message = (
            "Upstream provider capacity is unavailable; retry shortly. "
            f"Request ID: {request_id}."
        )
        code = "service_unavailable"
    elif isinstance(exc, ProviderEmptyStreamError):
        message = (
            "The upstream provider returned an empty assistant response. "
            f"Retry the request or choose another model. Request ID: {request_id}."
        )
        code = "provider_empty_stream"
    elif isinstance(exc, NoHealthyModelsError):
        # A pool that cannot satisfy the request's own requirements (tools,
        # input modality, capability evidence) is a retryable availability
        # condition, not an upstream failure. Say so: the client otherwise
        # only sees a generic provider error.
        pool_label = str(getattr(exc, "pool", "") or "requested pool")
        message = (
            f"The gateway has no eligible model in pool '{pool_label}' for this "
            "request right now (the pool's tool, modality or capability "
            f"requirements filtered every route). Retry shortly or choose "
            f"another model. Request ID: {request_id}."
        )
        code = "no_healthy_models"
    elif isinstance(exc, AuditWriteError):
        # Fail-closed audit persistence is a local control-plane failure, not
        # an upstream provider fault. Naming it accurately keeps operators from
        # chasing provider health while the audit volume is the real problem
        # (2026-11-24: NFS flock EIO on the shared RWX audit log was surfaced
        # to callers as "Upstream provider error: required audit persistence
        # failed").
        message = (
            "The gateway could not persist the required audit record for this "
            "request. Retry shortly or contact the gateway operator with the "
            f"request ID: {request_id}."
        )
        code = "audit_unavailable"
    elif _is_local_state_store_fault(exc):
        # Local control-plane fault, not an upstream provider fault. Naming it
        # "Upstream provider error" made the 2026-12-14 cached-plan failure
        # (req_b940c9e02c7a52cd) look like an LLM provider problem; it was the
        # gateway's own state database.
        message = (
            "The gateway's state store failed while handling this request. "
            "Retry shortly or contact the gateway operator with the request "
            f"ID: {request_id}."
        )
        code = "state_store_unavailable"
    elif isinstance(exc, BadRequestError):
        # Gateway-authored rejection (validation, routing, payload size). The
        # wording is the gateway's own, so keep it verbatim and only add
        # correlation: it must not be prefixed as an upstream failure.
        detail = str(exc.message or "").strip() or "The request was rejected."
        message = f"{detail} Request ID: {request_id}."
        code = str(exc.code or "bad_request")
    elif isinstance(
        exc,
        (
            InvalidToolCallArgumentsError,
            MalformedToolCallError,
            RequiredToolCallError,
            ToolCallContractError,
            UnusableToolResponseError,
            ProviderStreamLoopError,
        ),
    ):
        message = (
            "The gateway rejected the provider stream before it could be "
            f"completed. Request ID: {request_id}."
        )
        code = "stream_validation_error"
    else:
        # Prefer the gateway's own wording and never relay a raw provider
        # body. ``_pool_failure_summary`` serves operational logs, so it
        # happily returns the upstream JSON envelope (schema rejections like
        # {"error":{"message":"invalid tool call arguments"}}, quota
        # envelopes, stack traces). The non-stream path already treats that
        # as unsafe to relay (``_public_provider_failure_response``); the
        # stream path must match it. A message the gateway authored itself
        # (transport timeouts, lease exhaustion) is still useful and stays.
        detail = _client_safe_failure_detail(exc)
        if detail:
            message = (
                f"Upstream provider error: {detail}. "
                f"Request ID: {request_id}."
            )
        else:
            message = (
                "Upstream provider error: the upstream rejected the request "
                "and the gateway suppressed its raw body. Retry shortly or "
                f"contact the gateway operator with the request ID: {request_id}."
            )
        code = str(getattr(exc, "code", None) or "provider_error")
    return message[:900], code


def _approval_stream_message(exc: HighImpactApprovalRequiredError, request_id: str) -> str:
    """Return client-visible guidance for a post-commit approval stop.

    OMP deliberately collapses OpenAI ``error`` SSE events into a generic
    banner. Approval is an expected interactive outcome rather than an
    upstream failure, so expose it as ordinary assistant text after the
    response has been committed.
    """
    action = str(getattr(exc, "action", "high-impact action") or "high-impact action")
    return (
        f"Approval is required before the high-impact action '{action}' can run. "
        f"Approve it explicitly and retry. Request ID: {request_id}."
    )


def _validation_stream_message(
    request_id: str,
    *,
    loop_failure: bool = False,
    error: BaseException | None = None,
    provider: str | None = None,
    model: str | None = None,
    fallback_attempted: bool = False,
) -> str:
    """Return actionable, safe text for gateway-generated stream stops."""
    if loop_failure:
        if fallback_attempted:
            detail = (
                "The gateway detected repeated reasoning text and tried one alternative model, "
                "but could not continue this stream. Retry the request."
            )
        else:
            detail = (
                "The gateway detected repeated reasoning text from the provider and stopped this stream. "
                "It could not safely switch models after assistant output began; retry the request."
            )
    elif isinstance(error, InvalidToolCallArgumentsError):
        route = f" from {provider}/{model}" if provider and model else ""
        if error.reason == "invalid_json":
            problem = "the arguments were not valid JSON"
        elif error.reason == "arguments_not_object":
            problem = "the arguments were not a JSON object"
        elif error.missing:
            problem = f"missing required argument(s): {', '.join(error.missing)}"
        else:
            problem = "the arguments did not satisfy the tool schema"
        detail = f"The provider{route} returned invalid arguments for tool '{error.tool_name}': {problem}."
    elif (
        isinstance(error, UnusableToolResponseError)
        and error.reason == "output_budget_exhausted"
    ):
        route = f" {provider}/{model}" if provider and model else ""
        return (
            f"The provider{route} spent its whole output budget on reasoning "
            "without producing an answer. The output budget was exhausted: "
            "either the requested max output tokens were too small, or the "
            "prompt filled the context window. Retry with a larger output "
            "budget, or compact the conversation. "
            f"Request ID: {request_id}."
        )
    else:
        detail = "The gateway could not use the provider's tool response."
    return f"{detail} The route was temporarily quarantined; Retry the request. Request ID: {request_id}."


def _mark_permanently_failed(
    exc: Exception,
    provider: str,
    model: str,
) -> None:
    """Record a (provider, model) that returned a permanent failure.

    The auto-free pool extension consults this to skip/prune genuinely-dead
    models (agentic-harness-only, WAF-blocked, wrong-tier, upstream-deprecated)
    so they don't re-enter rotation and keep failing. Transient 5xx / 429 are
    NOT marked.

    404 / 410 are permanent for this key/account: a model advertised in the
    upstream catalog can still 404 at the inference endpoint (e.g. Google
    deprecated gemini-2.5-pro and gemini-2.0-flash but still lists them in
    /v1beta/openai/models). Marking them permanently failed prunes them from
    auto_catalog on the next refresh instead of letting them trip the breaker
    every minute forever.

    A 400 whose body says the model is not available to this integration
    (GitHub Copilot Enterprise tier changes) is also permanent for this
    credential: without the mark, the catalog keeps routing to it and every
    request pays the 400 round trip.
    """
    status = getattr(exc, "upstream_status", None)
    from tusker_gateway.cooldown import is_model_unavailable_error, mark_permanently_failed

    if status in (401, 403, 404, 410) or (
        status == 400
        and is_model_unavailable_error(str(getattr(exc, "upstream_body", "") or ""))
    ):
        mark_permanently_failed(provider, model)


def _clear_permanently_failed(provider: str, model: str) -> None:
    """Clear a permanent-failure marker once a provider/model recovers."""
    from tusker_gateway.cooldown import clear_permanently_failed

    clear_permanently_failed(provider, model)


def _required_input_modalities(messages: Any) -> frozenset[str] | None:
    """Return pool capabilities required by OpenAI-format messages."""
    if not isinstance(messages, list):
        return None
    required: set[str] = set()
    for message in messages:
        if not isinstance(message, dict) or not isinstance(message.get("content"), list):
            continue
        for block in message["content"]:
            if not isinstance(block, dict):
                continue
            block_type = str(block.get("type") or "").strip().lower()
            if block_type in {"image_url", "input_image"}:
                required.add("image")
            elif block_type in {"audio_url", "input_audio", "audio"}:
                required.add("audio")
            elif block_type in {"video_url", "input_video", "video"}:
                required.add("video")
    return frozenset(required) or None


def _requires_structured_output(body: dict[str, Any], pool_name: str | None) -> bool:
    """Return whether a pool request needs Hindsight-style JSON output.

    Hindsight uses the privacy alias with a JSON response format. Restricting
    the evidence gate to that pool preserves the existing fail-open behavior
    for ordinary chat and explicitly selected provider routes.
    """
    if pool_name != "privacy":
        return False
    response_format = body.get("response_format")
    return isinstance(response_format, dict) and response_format.get("type") in {
        "json_object",
        "json_schema",
    }


def _protocol_attempt_diagnostics(
    config: dict[str, Any], provider: str, model: str,
) -> dict[str, str]:
    """Per-attempt protocol diagnostics for the access log (runbook 1.6).

    Returns the resolver's family/confidence verdict plus the opaque endpoint
    fingerprint, the probe-evidence contract version, and which transport
    served the attempt. Every value is a short label or hash derived from
    configured metadata: no prompt, reasoning text, tool arguments, tokens or
    credentials are reachable from here.
    """
    diagnostics: dict[str, str] = {}
    try:
        from tusker_gateway.protocol_compat import resolve_protocol
        profile = resolve_protocol(provider, model)
        if profile.family:
            diagnostics["protocol_family"] = profile.family
        if profile.confidence:
            diagnostics["protocol_confidence"] = profile.confidence
    except Exception:
        logger.debug("protocol profile resolution failed", exc_info=True)
    try:
        from tusker_gateway.protocol_evidence import PROTOCOL_PROBE_VERSION
        from tusker_gateway.protocol_runtime import endpoint_identity
        from tusker_gateway.passthrough import _configured_endpoint

        diagnostics["evidence_version"] = PROTOCOL_PROBE_VERSION
        resolved_endpoint = _configured_endpoint(config, provider)
        if resolved_endpoint:
            diagnostics["endpoint_id"] = endpoint_identity(resolved_endpoint)
    except Exception:
        logger.debug("endpoint diagnostics resolution failed", exc_info=True)
    try:
        from tusker_gateway.provider_adapters import provider_adapters

        adapter = provider_adapters.get(provider)
        diagnostics["selected_adapter"] = type(adapter).__name__ if adapter else "http"
    except Exception:
        logger.debug("adapter diagnostics resolution failed", exc_info=True)
    return diagnostics



_QUALIFICATION_PROBE_HEADERS = (
    "X-Tusker-Tool-Qualification",
    "X-Tusker-Modality-Qualification",
    "X-Tusker-Structured-Qualification",
)


def _is_loopback_qualification_probe(request: web.Request | None) -> bool:
    """Whether the request came from a maintenance probe in this pod.

    The three qualification runners mark their requests with their own
    header. All of them are exempt from the direct-route cooldown gate,
    because re-probing a quarantined route is exactly what they exist to
    decide — and the runners already skip quarantined routes themselves
    unless the operator asked for an explicit recovery probe.
    """
    headers = getattr(request, "headers", None) if request is not None else None
    if not headers:
        return False
    if not any(headers.get(name) for name in _QUALIFICATION_PROBE_HEADERS):
        return False
    return getattr(request, "remote", None) in {"127.0.0.1", "::1"}


def _allows_qualification_breaker_probe(request: web.Request | None) -> bool:
    """Allow maintenance probes to test an OPEN route once.

    Qualification runs inside the gateway pod and marks its requests with a
    private header. Restricting the override to loopback prevents an
    authenticated external client from using that header to bypass a route's
    circuit breaker.
    """
    return _is_loopback_qualification_probe(request)


async def _call_with_pool_fallback(
    config: dict[str, Any],
    body: dict[str, Any],
    client: PassthroughClient,
    tools: list[dict[str, Any]] | None = None,
    breaker: CircuitBreaker | None = None,
    request: web.Request | None = None,
    metrics_registry: Any | None = None,
    initial_selection: tuple[str, str] | None = None,
    request_id: str | None = None,
    conversation_id: str | None = None,
    excluded_candidates: set[tuple[str, str]] | None = None,
    attempt_offset: int = 0,
    settlement_out: list[_BreakerSettlement] | None = None,
) -> tuple[str, str, Any]:
    """Call a pool candidate, trying the next candidate after provider failure.

    If `breaker` is set, candidates whose breaker is OPEN are skipped before
    the call is attempted. Successful calls record success; failures (other
    than 429 rate-limit, which uses the cooldown path) record failure.

    For a streaming request the outcome is not known when the upstream call
    returns, so the breaker settlement is deferred: the carrier is placed in
    ``settlement_out`` and the consumer must settle it exactly once at the
    stream's terminal event. A non-streaming request settles immediately.
    """
    extra_body = _build_extra_body(body)
    # Wire-level body size, captured by _json_request_body. Drives the
    # learned payload ceiling: routes proven unable to accept this many
    # bytes are skipped rather than tried and rejected. Fall back to 0
    # when the request is a SimpleNamespace in tests or otherwise does
    # not carry the storage key.
    payload_bytes = 0
    if request is not None:
        payload_bytes = int(getattr(request, "_tusker_payload_bytes", 0) or 0)
    payload_ceiling_of = (
        breaker.payload_ceiling_bytes if breaker is not None else None
    )
    prompt_estimate = estimate_prompt_tokens(body.get("messages"), tools)
    required_input_modalities = _required_input_modalities(body.get("messages"))
    requires_tools = bool(tools)
    requires_image_tools = bool(
        required_input_modalities
        and "image" in required_input_modalities
        and requires_tools
    )
    high_impact_tools = tools_include_high_impact(tools)
    pool_name = _pool_name(body)
    requires_structured_output = _requires_structured_output(body, pool_name)
    if request is not None:
        set_access_log_context(
            request,
            requested_model=str(body.get("model") or ""),
            route_kind="direct" if pool_name is None else "pool",
            pool=pool_name or "passthrough",
        )
    if pool_name is None:
        provider, model = _route_target(config, body, request)
        if request is not None:
            set_access_log_context(
                request,
                provider=provider,
                model=model,
                candidate_attempts=1,
                **_protocol_attempt_diagnostics(config, provider, model),
            )
        decision = (
            breaker.check_and_release_on_cancel(
                provider,
                model,
                allow_open_probe=_allows_qualification_breaker_probe(request),
            )
            if breaker
            else BreakerDecision(allowed=True, state=None)
        )
        if not decision.allowed:
            raise BadRequestError(
                f"circuit open for {provider}/{model}: {decision.reason}",
                code="circuit_open",
            )

        # Explicit provider/model routes bypass pool selection, so enforce
        # the same cooldown/permanent-failure gates here before dispatching
        # upstream. Maintenance probes remain an explicit recovery check and
        # are handled by their own qualification filters.
        if not _is_loopback_qualification_probe(request):
            from tusker_gateway.cooldown import cooldown_gate_error, is_permanently_failed

            if is_permanently_failed(provider, model):
                if request is not None:
                    set_access_log_context(
                        request,
                        failure_class="permanent_failure",
                        error_detail=f"{provider}/{model} is permanently unavailable",
                    )
                raise BadRequestError(
                    f"provider route {provider}/{model} is permanently unavailable",
                    code="provider_route_unavailable",
                )
            cooldown_error = cooldown_gate_error(provider, model)
            if cooldown_error is not None:
                if request is not None:
                    set_access_log_context(
                        request,
                        failure_class="provider_cooldown",
                        error_detail=f"{provider}/{model} is in cooldown",
                    )
                raise cooldown_error
        try:
            result = None
            activity = _AttemptActivity()

            async def call_direct() -> Any:
                nonlocal result
                # Runs in its own task, so the binding is scoped to this attempt.
                bind_upstream_progress(activity.touch)
                result = await client.chat(
                    provider,
                    model,
                    body["messages"],
                    stream=bool(body.get("stream")),
                    tools=tools,
                    tool_choice=body.get("tool_choice"),
                    extra_body=_candidate_extra_body(
                        extra_body,
                        provider,
                        model,
                        prompt_estimate=prompt_estimate,
                        request_id=request_id,
                    ),
                    conversation_id=conversation_id,
                    caller_fingerprint=(
                        request.get("_caller_fingerprint")
                        if hasattr(request, "get")
                        else None
                    ),
                    metrics_registry=metrics_registry,
                    request_id=request_id,
                    pool=pool_name,
                    rtk_compress=_rtk_opt_out(request),
                )
                if hasattr(result, "__aiter__"):
                    result = _attempt_touch_iterator(result, activity)
                return await _prepare_stream_result(
                    result,
                    provider=provider,
                    model=model,
                    request_id=request_id,
                    tools_requested=(
                        bool(body.get("stream"))
                        and (bool(tools) or body.get("tool_choice") == "none")
                    ),
                    tools=tools,
                    require_tool_call=_tool_choice_requires_call(body.get("tool_choice")),
                    tool_choice=body.get("tool_choice"),
                    explicitly_authorized=_explicit_high_impact_authorization(body.get("messages")),
                    greylisted=model_is_greylisted(config, provider, model),
                    argument_regex=_compiled_argument_regex(config),
                    content_regex=_compiled_content_regex(config),
                    redaction_tokenizer=(request.app.get("redaction_tokenizer") if request is not None else None),
                    messages=body.get("messages"),
                    force_deny=high_impact_greylist_force_deny(config),
                    audit=(request.app.get("audit") if request is not None else None),
                )

            result = await _await_attempt(
                asyncio.create_task(call_direct()),
                budget=_provider_attempt_timeout_secs(
                    request, provider=provider, model=model
                ),
                deadline_at=_request_deadline_at(request),
                activity=activity,
            )
            if breaker is not None:
                is_probe = decision.state == BreakerState.HALF_OPEN
                if body.get("stream") and settlement_out is not None:
                    # A streaming attempt's outcome is unknown until the
                    # body is consumed: hand the settlement to a consumer
                    # that opted in, so it can settle at the terminal event.
                    settlement_out[:] = [
                        _BreakerSettlement(
                            breaker,
                            provider,
                            model,
                            probe=is_probe,
                            half_open_epoch=decision.half_open_epoch,
                            payload_bytes=payload_bytes,
                        )
                    ]
                else:
                    await asyncio.to_thread(
                        breaker.record_success,
                        provider,
                        model,
                        probe=is_probe,
                        half_open_epoch=decision.half_open_epoch,
                    )
                    if payload_bytes > 0:
                        await asyncio.to_thread(
                            breaker.record_accepted_payload,
                            provider, model, payload_bytes,
                        )
            _clear_permanently_failed(provider, model)
            return provider, model, result
        except asyncio.TimeoutError as exc:
            await _close_async_iterator(result)
            timeout_exc = ProviderError(
                "Provider candidate exceeded its per-attempt timeout",
                code="provider_timeout",
            )
            timeout_exc.upstream_status = 504
            timeout_exc.upstream_body = str(exc) or "provider attempt timeout"
            if breaker is not None:
                await asyncio.to_thread(
                    breaker.record_failure,
                    provider,
                    model,
                    cooldown_secs=_cooldown_for_exc(timeout_exc),
                    probe=decision.state == BreakerState.HALF_OPEN,
                    half_open_epoch=decision.half_open_epoch,
                )
            _mark_permanently_failed(timeout_exc, provider, model)
            if request is not None:
                set_access_log_context(
                    request,
                    failure_class=timeout_exc.code,
                    error_detail=_pool_failure_summary(timeout_exc),
                )
            raise timeout_exc from exc
        except asyncio.CancelledError:
            # A cancelled half-open probe must release its persistent lease;
            # otherwise a later worker can be stuck behind it indefinitely.
            if breaker is not None and decision.state == BreakerState.HALF_OPEN:
                await asyncio.to_thread(breaker.release_probe, provider, model)
            raise
        except RateLimitError as exc:
            exc.provider = provider
            if breaker is not None:
                await asyncio.to_thread(
                    breaker.record_failure,
                    provider,
                    model,
                    cooldown_secs=_cooldown_for_exc(exc),
                    probe=decision.state == BreakerState.HALF_OPEN,
                    half_open_epoch=decision.half_open_epoch,
                )
            if request is not None:
                set_access_log_context(
                    request,
                    failure_class=exc.code or type(exc).__name__,
                    error_detail=_pool_failure_summary(exc),
                )
            raise
        except ClaudeAuthRequiredError as exc:
            # Local subscription auth is operator state, not provider health;
            # do not quarantine or permanently disable the model for expiry.
            if request is not None:
                set_access_log_context(
                    request,
                    failure_class=exc.code or "claude_auth_required",
                    error_detail="Claude Code runtime login required",
                )
            raise
        except HighImpactApprovalRequiredError:
            # Never retry a consequential action with another model.
            raise
        except ToolPolicyDeniedError:
            # Direct routes have no pool fallback. The model receives only the
            # generic operation_not_permitted error.
            raise
        except Exception as exc:
            # Only errors the gateway deliberately mapped to a client status
            # (``ProviderRequestError``) skip provider-health accounting. A
            # bare 404 stays a ProviderError on purpose: it means the model is
            # gone and the route must still be pruned by
            # ``_mark_permanently_failed``.
            request_level = isinstance(exc, ProviderRequestError)
            # A fault in the gateway's own state store says nothing about this
            # candidate. 2026-12-14: a ``cached plan must not change result
            # type`` from the breaker table counted as a provider failure, so a
            # local database fault could trip the breaker for a healthy route.
            local_fault = _is_local_state_store_fault(exc)
            if not request_level and not local_fault:
                _quarantine_tool_response_failure(config, provider, model, exc)
                _quarantine_stream_loop(config, provider, model, exc)
            if breaker is not None and not local_fault:
                if request_level:
                    # Request-level: learn the payload ceiling, skip cooldown.
                    if getattr(exc, "upstream_status", None) == 413 and payload_bytes > 0:
                        await asyncio.to_thread(
                            breaker.record_rejected_payload,
                            provider, model, payload_bytes,
                        )
                else:
                    await asyncio.to_thread(
                        breaker.record_failure,
                        provider,
                        model,
                        cooldown_secs=_cooldown_for_exc(exc),
                        probe=decision.state == BreakerState.HALF_OPEN,
                        half_open_epoch=decision.half_open_epoch,
                    )
            if not request_level and not local_fault:
                _mark_permanently_failed(exc, provider, model)
            if request is not None:
                set_access_log_context(
                    request,
                    failure_class=(
                        "state_store_unavailable"
                        if local_fault
                        else str(getattr(exc, "code", None) or type(exc).__name__)
                    ),
                    error_detail=_pool_failure_summary(exc),
                )
            raise

    excluded: set[tuple[str, str]] = set(excluded_candidates or ())
    last_error: Exception | None = None
    # Every candidate that failed in this request, in dispatch order. When the
    # pool is exhausted the terminal error must describe the whole failover,
    # not just the last candidate (which is usually a timeout after earlier
    # resets/capacity rejections). Labels are gateway-authored codes or class
    # names - never raw upstream bodies - so the summary is client-safe.
    candidate_failures: list[dict[str, Any]] = []
    context_failures: list[dict[str, int]] = []
    # A 429 is a transient capacity miss, not an attempt at a viable candidate:
    # it must not consume the bounded fallback budget, or a run of quota-
    # limited top-ranked routes cuts off the chain before healthy entries
    # further down the pool are ever tried. A separate hard ceiling bounds
    # total upstream dispatches so the loop cannot run away.
    dispatch_count = 0
    max_dispatches = 0  # set once max_attempts is resolved below

    def _record_failure(exc: BaseException) -> None:
        label = (
            "state_store_unavailable"
            if _is_local_state_store_fault(exc)
            else str(getattr(exc, "code", None) or type(exc).__name__)
        )
        retry_after = (
            _retry_after_seconds_for_exc(exc) if isinstance(exc, RateLimitError) else None
        )
        candidate_failures.append(
            {
                "provider": provider,
                "model": model,
                "class": label,
                "retry_after": retry_after,
            }
        )

    def _terminal_error() -> Exception:
        """Aggregate the failover, falling back to the last single error."""
        # A size rejection is authoritative only when no upstream candidate
        # was actually attempted. If an attempted route failed, preserve that
        # provider failure rather than asking the client to compact needlessly.
        if not candidate_failures and context_failures:
            best = max(context_failures, key=lambda item: item["max_context_window"])
            return ContextWindowExceededError(
                pool=pool_name,
                required_context_tokens=best["required_context_tokens"],
                max_context_window=best["max_context_window"],
            )
        distinct_candidates = {
            (item["provider"], item["model"])
            for item in candidate_failures
        }
        if len(distinct_candidates) < 2 or last_error is None:
            return last_error or NoHealthyModelsError(pool=pool_name)
        # A uniform rate-limit exhaustion is a capacity signal, not a generic
        # provider failure. Render it as a 429 with a concrete Retry-After so
        # the client can back off instead of retrying into the same exhausted
        # pool (req_1be799418c9eae87, 2026-11-23).
        if all(item["class"] in _RATE_LIMIT_FAILURE_CLASSES for item in candidate_failures):
            windows = [
                int(item["retry_after"])
                for item in candidate_failures
                if item.get("retry_after")
            ]
            retry_after = (
                min(windows) if windows else _retry_after_seconds_for_exc(RateLimitError())
            )
            return RateLimitError(
                "All eligible provider candidates are rate limited; retry after "
                f"the shortest upstream window ({retry_after}s).",
                code="rate_limit_exceeded",
                headers={"Retry-After": str(retry_after)},
            )
        return ProviderFailoverError(candidate_failures)

    # Prefer the app-level PoolManager (so catalog refresh + session
    # stickiness are shared); fall back to a per-request instance.
    if request is not None:
        pool_mgr = request.app.get("pool_manager") or PoolManager(config)
    else:
        pool_mgr = PoolManager(config)
    configured_fallbacks = pool_mgr.fallback_pools(pool_name)
    if not isinstance(configured_fallbacks, (list, tuple)):
        configured_fallbacks = ()
    configured_fallbacks = tuple(
        fallback for fallback in configured_fallbacks if pool_allowed_for_request(request, fallback)
    )
    pool_names = [pool_name, *configured_fallbacks]
    pool_index = 0
    active_pool = pool_names[pool_index]
    pending_selection = initial_selection
    attempts = max(0, attempt_offset)
    first_provider: str | None = None
    max_attempts = _max_pool_provider_attempts()
    max_dispatches = max_attempts * 3
    recovery_probe = False
    tool_compatibility_probe = False
    attempts_started_at = (
        asyncio.get_running_loop().time()
        if _provider_total_attempt_budget_secs() is not None
        else None
    )
    while True:
        if attempts >= max_attempts or dispatch_count >= max_dispatches:
            if request is not None:
                set_access_log_context(
                    request,
                    failure_class=(
                        str(getattr(last_error, "code", None) or type(last_error).__name__)
                        if last_error is not None
                        else "attempt_limit"
                    ),
                    error_detail=(
                        _pool_failure_summary(last_error) if last_error is not None else "attempt limit reached"
                    ),
                )
            logger.warning(
                "pool fallback attempt limit reached rid=%s requested_pool=%s active_pool=%s "
                "attempts=%d last_error=%s",
                request_id or "unknown",
                pool_name,
                active_pool,
                attempts,
                _pool_failure_summary(last_error) if last_error is not None else "none",
            )
            raise _terminal_error()
        # A semantic-cache lookup resolves a concrete candidate first so the
        # cached response cannot be returned for a different provider/model.
        if pending_selection is not None:
            selected = pending_selection
            pending_selection = None
            if not model_allowed_for_request(request, selected[0], selected[1]):
                selected = None
        else:
            select_kwargs: dict[str, Any] = {
                "excluded": set(excluded),
                "required_input_modalities": required_input_modalities,
                "context_tokens": required_context_tokens(prompt_estimate),
            }
            if requires_image_tools:
                select_kwargs["requires_image_tools"] = True
            if payload_ceiling_of is not None and payload_bytes > 0:
                # Only meaningful with a breaker to consult; without one the
                # filter has no evidence source and the args stay inert.
                select_kwargs["payload_bytes"] = payload_bytes
                select_kwargs["payload_ceiling_of"] = payload_ceiling_of
            allowed_providers = provider_patterns_for_request(request)
            if allowed_providers is not None:
                select_kwargs["allowed_providers"] = allowed_providers
            allowed_models = model_patterns_for_request(request)
            if allowed_models is not None:
                select_kwargs["allowed_models"] = allowed_models
            if requires_tools:
                select_kwargs["requires_tools"] = True
            if high_impact_tools:
                select_kwargs["high_impact_tools"] = True
            if requires_structured_output:
                select_kwargs["requires_structured_output"] = True
            if recovery_probe:
                select_kwargs["allow_cooldown_probe"] = True
                if requires_tools:
                    select_kwargs["allow_unqualified_static_tools"] = True
                    select_kwargs["allow_structured_tool_fallback"] = True
                    if tool_compatibility_probe:
                        select_kwargs["allow_tool_compatibility_fallback"] = True
            context_failure: dict[str, int] = {}
            if isinstance(pool_mgr, PoolManager):
                select_kwargs["context_failure"] = context_failure
            selected = await asyncio.to_thread(pool_mgr.select, active_pool, **select_kwargs)
            if context_failure:
                context_failures.append(context_failure)
        if not selected:
            if pool_index + 1 < len(pool_names):
                previous_pool = active_pool
                pool_index += 1
                active_pool = pool_names[pool_index]
                logger.warning(
                    "pool exhausted rid=%s requested_pool=%s exhausted_pool=%s fallback_pool=%s",
                    request_id or "unknown",
                    pool_name,
                    previous_pool,
                    active_pool,
                )
                continue
            if (
                not recovery_probe
                and attempts < max_attempts
            ):
                # A prior request can quarantine every currently ranked
                # candidate, including after a capacity rejection. Probe the
                # same configured fallback chain once; PoolManager still
                # enforces policy, modalities, and known tool support during
                # this pass.
                recovery_probe = True
                pool_index = 0
                active_pool = pool_names[pool_index]
                logger.warning(
                    "pool recovery probe starting rid=%s requested_pool=%s "
                    "attempts=%d last_error=%s",
                    request_id or "unknown",
                    pool_name,
                    attempts,
                    _pool_failure_summary(last_error) if last_error is not None else "none",
                )
                continue
            if (
                requires_tools
                and recovery_probe
                and not tool_compatibility_probe
                and attempts < max_attempts
            ):
                # A persisted capability probe can be stale or provider
                # metadata can lag behind actual support. Try curated static
                # routes once more before returning no_healthy_models; this
                # still uses the response validator as the hard safety gate.
                tool_compatibility_probe = True
                pool_index = 0
                active_pool = pool_names[pool_index]
                logger.warning(
                    "tool compatibility recovery probe starting rid=%s "
                    "requested_pool=%s attempts=%d",
                    request_id or "unknown",
                    pool_name,
                    attempts,
                )
                continue
            logger.warning(
                "pool fallback exhausted without an eligible candidate "
                "rid=%s requested_pool=%s pools=%s attempts=%d recovery_probe=%s "
                "tool_compatibility_probe=%s",
                request_id or "unknown",
                pool_name,
                ",".join(pool_names),
                attempts,
                recovery_probe,
                tool_compatibility_probe,
            )
            if request is not None:
                set_access_log_context(
                    request,
                    failure_class=(
                        str(getattr(last_error, "code", None) or type(last_error).__name__)
                        if last_error is not None
                        else "no_healthy_models"
                    ),
                    error_detail=(
                        _pool_failure_summary(last_error)
                        if last_error is not None
                        else "no eligible candidate"
                    ),
                )
            raise _terminal_error()
        decision = BreakerDecision(allowed=True, state=None)
        if breaker is not None:
            # The reservation is a synchronous call, so a cancellation can
            # only arrive as an exception raised here - never as a
            # cancellation of a pending await. If the reservation itself
            # failed after the store committed it, release the lease.
            try:
                decision = breaker.check_and_release_on_cancel(
                    selected[0],
                    selected[1],
                    allow_open_probe=_allows_qualification_breaker_probe(request),
                )
            except asyncio.CancelledError:
                breaker.release_probe(selected[0], selected[1])
                raise
            if not decision.allowed:
                excluded.add(selected)
                continue
        provider, model = selected
        if first_provider is None:
            first_provider = provider
        attempts += 1
        dispatch_count += 1
        # Per-attempt operator diagnostics (runbook 1.6): resolver verdict,
        # endpoint fingerprint, evidence version and selected transport.
        # ``fallback_reason`` below records why the previous attempt was
        # excluded, if any.
        diagnostics = (
            _protocol_attempt_diagnostics(config, provider, model)
            if request is not None else {}
        )
        fallback_reason = ""
        # ``attempts`` is refunded on a 429 (a rate limit is not an attempt
        # at a viable candidate), so it can read 1 on the second dispatch.
        # ``dispatch_count`` is never refunded and is what actually says
        # whether the router has already moved on from a failed candidate.
        if dispatch_count > 1:
            # ``last_error`` is set when the previous attempt failed; the
            # specific reason is captured in the dispatch loop above. We
            # surface a short, safe summary so operators can see *why*
            # the router kept moving.
            if last_error is not None:
                fallback_reason = f"previous_attempt:{type(last_error).__name__}"
            else:
                fallback_reason = "previous_attempt:excluded"
        if request is not None:
            set_access_log_context(
                request,
                provider=provider,
                model=model,
                candidate_attempts=attempts,
                fallback_reason=fallback_reason or None,
                **diagnostics,
            )
        logger.info(
            "pool fallback attempt rid=%s requested_pool=%s active_pool=%s "
            "candidate=%s/%s attempt=%d/%d",
            request_id or "unknown",
            pool_name,
            active_pool,
            provider,
            model,
            attempts,
            max_attempts,
        )
        # If the aggregate attempt budget is spent, stop dispatching
        # candidates. The per-attempt budget would clamp to 0 and the
        # dispatch would record a confusing "timed out" log for a
        # candidate that never started; that hides the real reason.
        if (
            attempts_started_at is not None
            and _provider_attempt_timeout_secs(
                request,
                provider=provider,
                model=model,
                attempts_started_at=attempts_started_at,
            )
            <= 0
        ):
            if request is not None:
                set_access_log_context(
                    request,
                    failure_class="aggregate_attempt_budget_exhausted",
                    error_detail="pool aggregate attempt budget exhausted",
                    candidate_attempts=attempts,
                )
            logger.warning(
                "pool aggregate attempt budget exhausted rid=%s requested_pool=%s "
                "active_pool=%s candidate=%s/%s attempt=%d",
                request_id or "unknown",
                pool_name,
                active_pool,
                provider,
                model,
                attempts,
            )
            raise ProviderError(
                "pool aggregate attempt budget exhausted",
                code="aggregate_attempt_budget",
            )
        try:
            result = None
            activity = _AttemptActivity()

            async def call_candidate() -> Any:
                nonlocal result
                # Runs in its own task, so the binding is scoped to this attempt.
                bind_upstream_progress(activity.touch)
                # Cross-provider failover must not ship opaque provider
                # continuation state (reasoning channels, thought signatures)
                # to a different upstream. Same-provider retries keep it;
                # copy-on-write so the shared history is never mutated.
                candidate_messages = body["messages"]
                if (
                    attempts > 1
                    and first_provider is not None
                    and provider != first_provider
                ):
                    candidate_messages = _sanitize_cross_provider_messages(
                        candidate_messages
                    )
                result = await client.chat(
                    provider,
                    model,
                    candidate_messages,
                    stream=bool(body.get("stream")),
                    tools=tools,
                    tool_choice=body.get("tool_choice"),
                    extra_body=_candidate_extra_body(
                        extra_body,
                        provider,
                        model,
                        prompt_estimate=prompt_estimate,
                        request_id=request_id,
                    ),
                    conversation_id=conversation_id,
                    caller_fingerprint=(
                        request.get("_caller_fingerprint")
                        if hasattr(request, "get")
                        else None
                    ),
                    metrics_registry=metrics_registry,
                    request_id=request_id,
                    pool=pool_name,
                    rtk_compress=_rtk_opt_out(request),
                )
                if hasattr(result, "__aiter__"):
                    result = _attempt_touch_iterator(result, activity)
                return await _prepare_stream_result(
                    result,
                    provider=provider,
                    model=model,
                    request_id=request_id,
                    tools_requested=(
                        bool(body.get("stream"))
                        and (bool(tools) or body.get("tool_choice") == "none")
                    ),
                    tools=tools,
                    require_tool_call=_tool_choice_requires_call(body.get("tool_choice")),
                    tool_choice=body.get("tool_choice"),
                    explicitly_authorized=_explicit_high_impact_authorization(body.get("messages")),
                    greylisted=model_is_greylisted(config, provider, model),
                    argument_regex=_compiled_argument_regex(config),
                    content_regex=_compiled_content_regex(config),
                    redaction_tokenizer=(request.app.get("redaction_tokenizer") if request is not None else None),
                    messages=body.get("messages"),
                    force_deny=high_impact_greylist_force_deny(config),
                    audit=(request.app.get("audit") if request is not None else None),
                )

            result = await _await_attempt(
                asyncio.create_task(call_candidate()),
                budget=_provider_attempt_timeout_secs(
                    request,
                    provider=provider,
                    model=model,
                    attempts_started_at=attempts_started_at,
                ),
                deadline_at=_request_deadline_at(request),
                activity=activity,
            )
            if breaker is not None:
                is_probe = decision.state == BreakerState.HALF_OPEN
                if body.get("stream") and settlement_out is not None:
                    # The outcome of a streaming attempt is not known yet:
                    # the body is consumed after this returns and may still
                    # fail. Defer the settlement to a consumer that opted in
                    # so the breaker learns the real terminal outcome, and so
                    # a later failure is attributed to the generation that
                    # admitted this request.
                    settlement_out[:] = [
                        _BreakerSettlement(
                            breaker,
                            provider,
                            model,
                            probe=is_probe,
                            half_open_epoch=decision.half_open_epoch,
                            payload_bytes=payload_bytes,
                        )
                    ]
                else:
                    await asyncio.to_thread(
                        breaker.record_success,
                        provider,
                        model,
                        probe=is_probe,
                        half_open_epoch=decision.half_open_epoch,
                    )
                    if payload_bytes > 0:
                        await asyncio.to_thread(
                            breaker.record_accepted_payload,
                            provider, model, payload_bytes,
                        )
            _clear_permanently_failed(provider, model)
            if request is not None:
                # A later candidate succeeded, so the fault recorded by an
                # earlier candidate no longer describes this request.  The
                # setter cannot clear a field (it ignores ``None``), and
                # leaving it in place stamped status-200 events with another
                # upstream's failure.
                clear_access_log_context(request, "failure_class", "error_detail")
            return provider, model, result
        except asyncio.TimeoutError as exc:
            await _close_async_iterator(result)
            timeout_exc = ProviderError(
                "Provider candidate exceeded its per-attempt timeout",
                code="provider_timeout",
            )
            timeout_exc.upstream_status = 504
            timeout_exc.upstream_body = str(exc) or "provider attempt timeout"
            _quarantine_tool_response_failure(config, provider, model, timeout_exc)
            if breaker is not None:
                await asyncio.to_thread(
                    breaker.record_failure,
                    provider,
                    model,
                    cooldown_secs=_cooldown_for_exc(timeout_exc),
                    probe=decision.state == BreakerState.HALF_OPEN,
                    half_open_epoch=decision.half_open_epoch,
                )
            _mark_permanently_failed(timeout_exc, provider, model)
            last_error = timeout_exc
            _record_failure(timeout_exc)
            excluded.add(selected)
            if request is not None:
                set_access_log_context(
                    request,
                    failure_class=timeout_exc.code,
                    error_detail=_pool_failure_summary(timeout_exc),
                    candidate_attempts=attempts,
                )
            logger.warning(
                "pool candidate timed out rid=%s requested_pool=%s active_pool=%s "
                "candidate=%s/%s attempt=%d/%d idle_budget=%ss",
                request_id or "unknown",
                pool_name,
                active_pool,
                provider,
                model,
                attempts,
                max_attempts,
                _provider_attempt_timeout_secs(
                    request,
                    provider=provider,
                    model=model,
                    attempts_started_at=attempts_started_at,
                ),
            )
        except asyncio.CancelledError:
            if breaker is not None and decision.state == BreakerState.HALF_OPEN:
                await asyncio.to_thread(breaker.release_probe, provider, model)
            raise
        except RateLimitError as exc:
            # Preserve the concrete provider for terminal-response policy.
            # Pool selection already handles the failover itself.
            exc.provider = provider
            if breaker is not None:
                await asyncio.to_thread(
                    breaker.record_failure,
                    provider,
                    model,
                    cooldown_secs=_cooldown_for_exc(exc),
                    probe=decision.state == BreakerState.HALF_OPEN,
                    half_open_epoch=decision.half_open_epoch,
                )
            internal_failure = _internalize_github_copilot_rate_limit(provider, exc)
            last_error = internal_failure or exc
            _record_failure(last_error)
            # A 429 is transient capacity, not an attempt at a viable candidate.
            # Refund the slot so quota-exhausted routes cannot burn the whole
            # budget before healthy providers further down are reached.
            attempts -= 1
            excluded.add(selected)
            # For providers with provider-wide limits, a 429 means sibling
            # models are likely to fail the same way. Exclude them for this
            # request so failover doesn't thrash (seen as 21+ 429s across
            # ollama-cloud/alibaba siblings in one request).
            from tusker_gateway.cooldown import MODEL_SCOPED_COOLDOWN_PROVIDERS
            if provider.lower().replace("_", "-") not in MODEL_SCOPED_COOLDOWN_PROVIDERS:
                pm = request.app.get("pool_manager") if request is not None else None
                if pm is not None:
                    for spec in pm.models.get(active_pool or pool_name or "", []):
                        if spec.provider == provider:
                            excluded.add((spec.provider, spec.model))
            if request is not None:
                set_access_log_context(
                    request,
                    failure_class=(
                        internal_failure.code
                        if internal_failure is not None
                        else exc.code or type(exc).__name__
                    ),
                    error_detail=_pool_failure_summary(last_error),
                    candidate_attempts=attempts,
                )
            logger.warning(
                "pool candidate failed rid=%s requested_pool=%s active_pool=%s "
                "candidate=%s/%s attempt=%d/%d status=%s body=%s",
                request_id or "unknown",
                pool_name,
                active_pool,
                provider,
                model,
                attempts,
                max_attempts,
                getattr(exc, "upstream_status", None),
                _pool_failure_summary(exc),
            )
        except ClaudeAuthRequiredError as exc:
            # Try another pool candidate if one exists, but keep this local
            # credential problem out of breaker/quarantine health signals.
            last_error = exc
            _record_failure(exc)
            excluded.add(selected)
            if request is not None:
                set_access_log_context(
                    request,
                    failure_class=exc.code or "claude_auth_required",
                    error_detail="Claude Code runtime login required",
                    candidate_attempts=attempts,
                )
            logger.warning(
                "pool candidate requires operator login rid=%s pool=%s candidate=%s/%s",
                request_id or "unknown",
                active_pool,
                provider,
                model,
            )
        except HighImpactApprovalRequiredError:
            # Never retry a consequential action with another model.
            raise
        except ToolPolicyDeniedError as exc:
            # A denied candidate never gets another tool attempt in this request.
            # Exclude it immediately and let the pool select a different model.
            last_error = exc
            _record_failure(exc)
            excluded.add(selected)
            if request is not None:
                set_access_log_context(
                    request,
                    failure_class=exc.code or "tool_policy_denied",
                    error_detail="operation_not_permitted",
                    candidate_attempts=attempts,
                )
            logger.warning(
                "pool candidate rejected by tool policy rid=%s pool=%s "
                "candidate=%s/%s blacklisted=%s",
                request_id or "unknown",
                active_pool,
                provider,
                model,
                exc.newly_blacklisted,
            )
            continue
        except Exception as exc:
            # A request-level rejection (the gateway mapped the upstream 4xx
            # to ProviderRequestError) says nothing about provider health, so
            # it must not cool the route, quarantine it, or mark it
            # permanently failed. A bare 404 is not request-level: it means
            # the model is retired and the route must still be pruned.
            request_level = isinstance(exc, ProviderRequestError)
            # Same rule for the gateway's own state store: a local database
            # fault (psycopg/sqlite) is not this candidate's verdict.
            local_fault = _is_local_state_store_fault(exc)
            if not request_level and not local_fault:
                _quarantine_tool_response_failure(config, provider, model, exc)
                _quarantine_stream_loop(config, provider, model, exc)
            if breaker is not None and not local_fault:
                # Read the count *before* recording so the first repeats sit
                # at the start of the escalation ladder, not already past it.
                prior_failures = await asyncio.to_thread(
                    breaker.consecutive_failures, provider, model
                )
                if request_level:
                    # Request-level: learn the payload ceiling, skip the
                    # cooldown so the next request can try a route that fits.
                    if getattr(exc, "upstream_status", None) == 413 and payload_bytes > 0:
                        await asyncio.to_thread(
                            breaker.record_rejected_payload,
                            provider, model, payload_bytes,
                        )
                else:
                    await asyncio.to_thread(
                        breaker.record_failure,
                        provider,
                        model,
                        cooldown_secs=_cooldown_for_exc(
                            exc, consecutive_failures=prior_failures
                        ),
                        probe=decision.state == BreakerState.HALF_OPEN,
                        half_open_epoch=decision.half_open_epoch,
                    )
            if not request_level and not local_fault:
                _mark_permanently_failed(exc, provider, model)
            last_error = exc
            _record_failure(exc)
            excluded.add(selected)
            if request is not None:
                set_access_log_context(
                    request,
                    failure_class=(
                        "state_store_unavailable"
                        if local_fault
                        else str(getattr(exc, "code", None) or type(exc).__name__)
                    ),
                    error_detail=_pool_failure_summary(exc),
                    candidate_attempts=attempts,
                )
            logger.warning(
                "pool candidate failed rid=%s requested_pool=%s active_pool=%s "
                "candidate=%s/%s attempt=%d/%d status=%s body=%s",
                request_id or "unknown",
                pool_name,
                active_pool,
                provider,
                model,
                attempts,
                max_attempts,
                getattr(exc, "upstream_status", None),
                _pool_failure_summary(exc),
            )


def _image_url_value(block: dict[str, Any], *, context: str) -> tuple[str, str | None]:
    image_url = block.get("image_url")
    detail = block.get("detail")
    if isinstance(image_url, dict):
        url = image_url.get("url")
        detail = image_url.get("detail", detail)
    else:
        url = image_url
    if not isinstance(url, str) or not url:
        raise BadRequestError(
            f"{context} must contain a non-empty image_url",
            code="invalid_image_url",
        )
    if detail is not None and not isinstance(detail, str):
        raise BadRequestError(
            f"{context} detail must be a string",
            code="invalid_image_url",
        )
    return url, detail


def _validate_message_content(content: Any, *, role: str, context: str) -> None:
    if isinstance(content, str):
        return
    if role == "tool":
        # Tool outputs are provider-defined JSON/text payloads. Preserve the
        # existing permissive behavior rather than treating them as media.
        return
    if not isinstance(content, list):
        raise BadRequestError(
            f"{context} content must be a string or array",
            code="invalid_content",
        )
    for block_index, block in enumerate(content):
        block_context = f"{context} content[{block_index}]"
        if not isinstance(block, dict):
            raise BadRequestError(
                f"{block_context} must be an object",
                code="invalid_content",
            )
        block_type = block.get("type")
        if not isinstance(block_type, str) or not block_type:
            raise BadRequestError(
                f"{block_context} must contain a type",
                code="invalid_content",
            )
        if block_type in {"text", "input_text"}:
            if not isinstance(block.get("text"), str):
                raise BadRequestError(
                    f"{block_context} must contain a string text field",
                    code="invalid_content",
                )
        elif block_type in {"image_url", "input_image"}:
            _image_url_value(block, context=block_context)


def _responses_content_to_chat(content: Any, *, context: str, role: str = "user") -> Any:
    if isinstance(content, str):
        return content
    if role == "tool":
        return content
    if not isinstance(content, list):
        raise BadRequestError(
            f"{context} must be a string or array",
            code="invalid_input",
        )

    converted: list[dict[str, Any]] = []
    for block_index, block in enumerate(content):
        block_context = f"{context}[{block_index}]"
        if not isinstance(block, dict):
            raise BadRequestError(
                f"{block_context} must be an object",
                code="invalid_input",
            )
        block_type = block.get("type")
        if block_type in {"input_text", "output_text"}:
            text = block.get("text")
            if not isinstance(text, str):
                raise BadRequestError(
                    f"{block_context} must contain a string text field",
                    code="invalid_input",
                )
            converted.append({"type": "text", "text": text})
        elif block_type == "input_image":
            url, detail = _image_url_value(block, context=block_context)
            image_url: dict[str, Any] = {"url": url}
            if detail is not None:
                image_url["detail"] = detail
            converted.append({"type": "image_url", "image_url": image_url})
        elif block_type == "text":
            if not isinstance(block.get("text"), str):
                raise BadRequestError(
                    f"{block_context} must contain a string text field",
                    code="invalid_input",
                )
            converted.append(dict(block))
        elif block_type == "image_url":
            _image_url_value(block, context=block_context)
            converted.append(dict(block))
        else:
            raise BadRequestError(
                f"Unsupported Responses content block type: {block_type}",
                code="unsupported_content_type",
            )
    return converted


def _responses_tool_arguments(value: Any) -> str:
    """Serialize a Responses function-call argument value for Chat API use."""
    if isinstance(value, str):
        return value
    try:
        return json.dumps(value if value is not None else {}, ensure_ascii=False)
    except (TypeError, ValueError):
        return json.dumps({"raw": str(value)}, ensure_ascii=False)


def _responses_tools_to_chat(tools: Any) -> list[dict[str, Any]]:
    """Convert Responses function declarations to Chat Completions tools."""
    if not isinstance(tools, list):
        raise BadRequestError("tools must be an array", code="invalid_tools")
    converted: list[dict[str, Any]] = []
    for index, tool in enumerate(tools):
        if not isinstance(tool, dict):
            raise BadRequestError(
                f"tools[{index}] must be an object",
                code="invalid_tools",
            )
        if tool.get("type", "function") != "function":
            raise BadRequestError(
                f"Unsupported Responses tool type: {tool.get('type')}",
                code="unsupported_tool_type",
            )
        function = tool.get("function") if isinstance(tool.get("function"), dict) else tool
        name = str(function.get("name") or "").strip()
        if not name:
            raise BadRequestError(
                f"tools[{index}] must contain a function name",
                code="invalid_tools",
            )
        normalized_function: dict[str, Any] = {
            "name": name,
            "description": str(function.get("description") or ""),
            "parameters": function.get("parameters")
            or {
                "type": "object",
                "properties": {},
            },
        }
        if "strict" in function:
            normalized_function["strict"] = function["strict"]
        elif "strict" in tool:
            normalized_function["strict"] = tool["strict"]
        converted.append(
            {
                "type": "function",
                "function": normalized_function,
            }
        )
    return converted


def _responses_tool_choice_to_chat(tool_choice: Any) -> Any:
    """Convert a Responses tool choice to Chat Completions shape."""
    if not isinstance(tool_choice, dict):
        return tool_choice
    if tool_choice.get("type") != "function":
        return tool_choice
    name = tool_choice.get("name")
    if not isinstance(name, str):
        function = tool_choice.get("function")
        name = function.get("name") if isinstance(function, dict) else None
    if isinstance(name, str) and name.strip():
        return {"type": "function", "function": {"name": name.strip()}}
    return tool_choice


def _responses_instructions_to_chat(instructions: Any) -> str | list[dict[str, Any]]:
    """Convert Responses ``instructions`` to a canonical system message."""
    if isinstance(instructions, str):
        return instructions
    return _responses_content_to_chat(instructions, context="instructions")


def _responses_input_to_messages(input_value: Any) -> list[dict[str, Any]]:
    if isinstance(input_value, str):
        return [{"role": "user", "content": input_value}]
    if not isinstance(input_value, list) or not input_value:
        raise BadRequestError("input must be a string or non-empty array", code="invalid_input")

    if all(
        isinstance(item, dict)
        and item.get("type")
        in {
            "input_text",
            "output_text",
            "input_image",
            "text",
            "image_url",
        }
        for item in input_value
    ):
        return [
            {
                "role": "user",
                "content": _responses_content_to_chat(input_value, context="input"),
            }
        ]

    messages: list[dict[str, Any]] = []
    pending_function_calls: list[dict[str, Any]] = []

    def flush_function_calls() -> None:
        if not pending_function_calls:
            return
        messages.append(
            {
                "role": "assistant",
                "content": "",
                "tool_calls": list(pending_function_calls),
            }
        )
        pending_function_calls.clear()

    for item_index, item in enumerate(input_value):
        if not isinstance(item, dict):
            raise BadRequestError(
                f"input[{item_index}] must be a message object",
                code="invalid_input",
            )
        item_type = item.get("type")
        if item_type == "function_call":
            name = str(item.get("name") or "").strip()
            if not name:
                raise BadRequestError(
                    f"input[{item_index}] function_call must contain name",
                    code="invalid_input",
                )
            call_id = str(
                item.get("call_id") or item.get("id") or f"call_responses_{item_index}"
            ).strip()
            pending_function_calls.append(
                {
                    "id": call_id,
                    "type": "function",
                    "function": {
                        "name": name,
                        "arguments": _responses_tool_arguments(item.get("arguments")),
                    },
                }
            )
            continue
        if item_type == "function_call_output":
            flush_function_calls()
            call_id = str(item.get("call_id") or "").strip()
            if not call_id:
                raise BadRequestError(
                    f"input[{item_index}] function_call_output must contain call_id",
                    code="invalid_input",
                )
            message: dict[str, Any] = {
                "role": "tool",
                "tool_call_id": call_id,
                "content": item.get("output", ""),
            }
            if item.get("status") in {"failed", "incomplete"}:
                message["is_error"] = True
            messages.append(message)
            continue

        if item_type in {"input_text", "output_text", "input_image", "text", "image_url"}:
            flush_function_calls()
            messages.append(
                {
                    "role": "user",
                    "content": _responses_content_to_chat(
                        [item],
                        context=f"input[{item_index}]",
                    ),
                }
            )
            continue

        if item_type not in {None, "message"}:
            raise BadRequestError(
                f"Unsupported Responses input item type: {item_type}",
                code="unsupported_content_type",
            )
        flush_function_calls()
        role = item.get("role")
        if role not in {"system", "developer", "user", "assistant", "tool"}:
            raise BadRequestError(
                f"input[{item_index}] must have a valid message role",
                code="invalid_input",
            )
        if "content" not in item and not (role == "assistant" and item.get("tool_calls")):
            raise BadRequestError(
                f"input[{item_index}] must contain content",
                code="invalid_input",
            )
        message = {key: value for key, value in item.items() if key != "type"}
        if "content" in item:
            message["content"] = _responses_content_to_chat(
                item["content"],
                context=f"input[{item_index}].content",
                role=role,
            )
        elif role == "assistant":
            message["content"] = ""
        messages.append(message)
    flush_function_calls()
    return messages


def _chat_content_to_responses_output(content: Any) -> list[dict[str, Any]]:
    """Convert canonical assistant content into Responses output blocks."""
    if isinstance(content, str):
        return [{"type": "output_text", "text": content}] if content else []
    if isinstance(content, list):
        output: list[dict[str, Any]] = []
        for block in content:
            if isinstance(block, dict) and block.get("type") in {"text", "output_text"}:
                text = block.get("text")
                if isinstance(text, str):
                    output.append({"type": "output_text", "text": text})
            elif isinstance(block, dict):
                output.append(
                    {
                        "type": "output_text",
                        "text": json.dumps(block, ensure_ascii=False),
                    }
                )
            else:
                output.append({"type": "output_text", "text": str(block)})
        return output
    if content is None:
        return []
    return [{"type": "output_text", "text": str(content)}]


def _chat_content_to_stream_text_parts(content: Any) -> list[str]:
    """Extract streamable text without silently discarding structured content."""
    if isinstance(content, str):
        return [content] if content else []
    if content is None:
        return []
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, dict):
                block_type = block.get("type")
                if block_type in {"text", "output_text", "input_text"}:
                    text = block.get("text")
                    if isinstance(text, str) and text:
                        parts.append(text)
                    continue
                if block_type == "refusal" and isinstance(block.get("refusal"), str):
                    parts.append(block["refusal"])
                    continue
                # Chat streaming has no portable representation for provider-
                # specific output blocks. Keep them inspectable rather than
                # turning a non-empty model response into an empty one.
                parts.append(json.dumps(block, ensure_ascii=False))
            elif block is not None:
                parts.append(str(block))
        return parts
    return [str(content)]


def _choice_index(choice: dict[str, Any], position: int) -> int:
    """Read a provider choice index while retaining a deterministic fallback."""
    try:
        return int(choice.get("index", position))
    except (TypeError, ValueError):
        return position


def _normalized_choice_tool_calls(message: dict[str, Any]) -> list[dict[str, Any]]:
    """Return native or legacy function calls in canonical Chat shape."""
    from tusker_gateway.tool_formats import normalize_tool_calls

    raw_calls = message.get("tool_calls")
    if not raw_calls and message.get("function_call") is not None:
        raw_calls = [message["function_call"]]
    return normalize_tool_calls(raw_calls)


async def _complete_chat_result_stream(result: dict[str, Any]) -> AsyncIterator[bytes]:
    """Encode a complete Chat result as a lossless-enough OpenAI SSE stream."""
    response_id = str(result.get("id") or f"chatcmpl-{secrets.token_hex(14)}")
    response_model = str(result.get("model") or "tusker-gateway")
    raw_choices = result.get("choices")
    choices = raw_choices if isinstance(raw_choices, list) else []
    emitted_choice = False
    saw_useful_output = False

    for position, raw_choice in enumerate(choices):
        if not isinstance(raw_choice, dict):
            continue
        choice_index = _choice_index(raw_choice, position)
        message = raw_choice.get("message") or {}
        if not isinstance(message, dict):
            message = {}
        text_parts = _chat_content_to_stream_text_parts(message.get("content"))
        calls = _normalized_choice_tool_calls(message)
        if not text_parts and not calls:
            # Do not manufacture an empty assistant turn. OMP interprets a
            # role/stop-only response as an "empty stop" and retries it.
            continue
        if text_parts or calls:
            saw_useful_output = True
        for text in text_parts:
            yield sse_frame(
                {
                    "id": response_id,
                    "object": "chat.completion.chunk",
                    "model": response_model,
                    "choices": [
                        {
                            "index": choice_index,
                            "delta": {"content": text, "text": text},
                            "finish_reason": None,
                        }
                    ],
                }
            )

        if calls:
            tool_deltas: list[dict[str, Any]] = []
            for call_position, call in enumerate(calls):
                function = call.get("function") or {}
                if not isinstance(function, dict):
                    function = {}
                tool_deltas.append(
                    {
                        "index": _choice_index(call, call_position),
                        "id": str(call.get("id") or f"call_{call_position}"),
                        "type": "function",
                        "function": {
                            "name": str(function.get("name") or ""),
                            "arguments": function.get("arguments", ""),
                        },
                    }
                )
            yield sse_frame(
                {
                    "id": response_id,
                    "object": "chat.completion.chunk",
                    "model": response_model,
                    "choices": [
                        {
                            "index": choice_index,
                            "delta": {"role": "assistant", "tool_calls": tool_deltas},
                            "finish_reason": None,
                        }
                    ],
                }
            )

        finish_reason = raw_choice.get("finish_reason")
        if not isinstance(finish_reason, str) or not finish_reason:
            finish_reason = "tool_calls" if calls else "stop"
        yield sse_frame(
            {
                "id": response_id,
                "object": "chat.completion.chunk",
                "model": response_model,
                "choices": [
                    {
                        "index": choice_index,
                        "delta": {},
                        "finish_reason": finish_reason,
                    }
                ],
            }
        )
        emitted_choice = True

    if not saw_useful_output:
        raise ProviderEmptyStreamError(provider="complete-response", model=response_model)
    if not emitted_choice:
        yield sse_frame(
            {
                "id": response_id,
                "object": "chat.completion.chunk",
                "model": response_model,
                "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
            }
        )
    yield sse_done()


def _responses_output_for_choice(
    choice: dict[str, Any],
    *,
    choice_position: int,
) -> list[dict[str, Any]]:
    """Convert one Chat choice into Responses output items."""
    message = choice.get("message") or {}
    if not isinstance(message, dict):
        message = {}
    output: list[dict[str, Any]] = []
    content_blocks = _chat_content_to_responses_output(message.get("content"))
    if content_blocks:
        output.append(
            {
                "type": "message",
                "id": f"msg_{uuid.uuid4().hex}",
                "role": "assistant",
                "content": content_blocks,
                "status": "completed",
            }
        )

    for index, tool_call in enumerate(_normalized_choice_tool_calls(message)):
        function = tool_call.get("function") or {}
        if not isinstance(function, dict):
            function = {}
        name = str(function.get("name") or "").strip()
        if not name:
            continue
        call_id = str(
            tool_call.get("id")
            or tool_call.get("call_id")
            or f"call_responses_{choice_position}_{index}"
        ).strip()
        output.append(
            {
                "type": "function_call",
                "id": call_id,
                "call_id": call_id,
                "name": name,
                "arguments": _responses_tool_arguments(function.get("arguments")),
                "status": "completed",
            }
        )

    if not output:
        output.append(
            {
                "type": "message",
                "id": f"msg_{uuid.uuid4().hex}",
                "role": "assistant",
                "content": [],
                "status": "completed",
            }
        )
    return output


def _chat_result_to_responses(result: Any, model: str) -> dict[str, Any]:
    """Convert one canonical Chat Completions result to a Responses object."""
    choices = result.get("choices") if isinstance(result, dict) else None
    valid_choices = (
        [choice for choice in choices if isinstance(choice, dict)]
        if isinstance(choices, list)
        else []
    )
    if not valid_choices:
        valid_choices = [{}]

    output: list[dict[str, Any]] = []
    for position, choice in enumerate(valid_choices):
        output.extend(_responses_output_for_choice(choice, choice_position=position))

    status = (
        "incomplete"
        if any(
            choice.get("finish_reason") in {"length", "content_filter"} for choice in valid_choices
        )
        else "completed"
    )
    response: dict[str, Any] = {
        "id": f"resp_{uuid.uuid4().hex}",
        "object": "response",
        "created_at": int(time.time()),
        "model": model,
        "output": output,
        "status": status,
    }
    usage = result.get("usage") if isinstance(result, dict) else None
    if isinstance(usage, dict):
        input_tokens = int(usage.get("input_tokens") or usage.get("prompt_tokens") or 0)
        output_tokens = int(usage.get("output_tokens") or usage.get("completion_tokens") or 0)
        response["usage"] = {
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "total_tokens": int(usage.get("total_tokens") or input_tokens + output_tokens),
        }
    return response


def _responses_sse_frame(event_type: str, payload: dict[str, Any]) -> bytes:
    """Encode one Responses API SSE event."""
    body = {"type": event_type, **payload}
    return (f"event: {event_type}\ndata: {json.dumps(body, ensure_ascii=False)}\n\n").encode(
        "utf-8"
    )


def _responses_stream_from_chat(
    raw_stream: AsyncIterator[bytes] | None,
    *,
    model: str,
    complete_result: dict[str, Any] | None = None,
    response_id: str | None = None,
    emit_created: bool = True,
    redaction_tokenizer: Any | None = None,
) -> AsyncIterator[bytes]:
    """Adapt canonical Chat Completions SSE to Responses SSE.

    The gateway's provider layer has one canonical streaming representation.
    The compatibility Responses endpoint must still expose a real Responses
    event lifecycle; returning a Chat JSON object for ``stream=true`` causes
    clients to lose text/tool deltas and is especially harmful to agent loops.
    """


    async def generate() -> AsyncIterator[bytes]:
        stream_response_id = response_id or f"resp_{uuid.uuid4().hex}"
        created_at = int(time.time())
        response: dict[str, Any] = {
            "id": stream_response_id,
            "object": "response",
            "created_at": created_at,
            "model": model,
            "output": [],
            "status": "in_progress",
        }
        if emit_created:
            yield _responses_sse_frame("response.created", {"response": dict(response)})

        output_items: list[dict[str, Any]] = []
        message_items: dict[int, tuple[int, dict[str, Any]]] = {}
        tool_items: dict[tuple[int, int], tuple[int, dict[str, Any]]] = {}
        finish_reasons: dict[int, str] = {}
        usage: dict[str, Any] = {}
        stream_buffer = bytearray()
        done_seen = False
        field_restorers: dict[tuple[int, str], _BufferedRestorer] = {}
        argument_restorers: dict[tuple[int, int], _BufferedRestorer] = {}

        def _tool_index(raw_call: dict[str, Any], position: int) -> int:
            value = raw_call.get("index", position)
            try:
                return int(value)
            except (TypeError, ValueError):
                return position

        def _arguments_text(value: Any) -> str:
            if isinstance(value, str):
                return value
            try:
                return json.dumps(value, ensure_ascii=False)
            except (TypeError, ValueError):
                return json.dumps({"raw": str(value)}, ensure_ascii=False)

        async def process_chunk(chunk: dict[str, Any]) -> AsyncIterator[bytes]:
            nonlocal usage
            raw_usage = chunk.get("usage")
            if isinstance(raw_usage, dict):
                usage = dict(raw_usage)
            choices = chunk.get("choices")
            if not isinstance(choices, list):
                return
            for choice_position, raw_choice in enumerate(choices):
                if not isinstance(raw_choice, dict):
                    continue
                choice_index = _choice_index(raw_choice, choice_position)
                delta = raw_choice.get("delta") or {}
                if not isinstance(delta, dict):
                    delta = {}

                text_value = delta.get("content")
                if text_value is None and isinstance(delta.get("text"), str):
                    text_value = delta["text"]
                for text in _chat_content_to_stream_text_parts(text_value):
                    message_state = message_items.get(choice_index)
                    if message_state is None:
                        item = {
                            "id": f"msg_{uuid.uuid4().hex}",
                            "type": "message",
                            "role": "assistant",
                            "content": [],
                            "status": "in_progress",
                        }
                        output_index = len(output_items)
                        output_items.append(item)
                        message_items[choice_index] = (output_index, item)
                        yield _responses_sse_frame(
                            "response.output_item.added",
                            {"output_index": output_index, "item": dict(item)},
                        )
                        yield _responses_sse_frame(
                            "response.content_part.added",
                            {
                                "item_id": item["id"],
                                "output_index": output_index,
                                "content_index": 0,
                                "part": {"type": "output_text", "text": "", "annotations": []},
                            },
                        )
                    output_index, item = message_state or message_items[choice_index]
                    if redaction_tokenizer is not None:
                        key = (choice_index, "content")
                        buf = field_restorers.get(key)
                        if buf is None:
                            buf = _BufferedRestorer(tokenizer=redaction_tokenizer)
                            field_restorers[key] = buf
                        text = buf.feed(text)
                    if not text:
                        continue
                    content = item.setdefault("_text", "")
                    item["_text"] = content + text
                    yield _responses_sse_frame(
                        "response.output_text.delta",
                        {
                            "item_id": item["id"],
                            "output_index": output_index,
                            "content_index": 0,
                            "delta": text,
                        },
                    )

                raw_tool_calls = delta.get("tool_calls")
                if not raw_tool_calls:
                    legacy_calls = _legacy_function_call_delta(
                        delta,
                        choice_index=choice_index,
                    )
                    if legacy_calls is not None:
                        raw_tool_calls = legacy_calls
                if isinstance(raw_tool_calls, list):
                    for position, raw_call in enumerate(raw_tool_calls):
                        if not isinstance(raw_call, dict):
                            continue
                        call_index = _tool_index(raw_call, position)
                        call_key = (choice_index, call_index)
                        tool_state = tool_items.get(call_key)
                        function = raw_call.get("function") or {}
                        if not isinstance(function, dict):
                            function = {}
                        if tool_state is None:
                            call_id = str(
                                raw_call.get("id")
                                or raw_call.get("call_id")
                                or f"call_responses_{choice_index}_{call_index}"
                            ).strip()
                            item = {
                                "id": str(raw_call.get("id") or f"fc_{uuid.uuid4().hex}"),
                                "type": "function_call",
                                "status": "in_progress",
                                "call_id": call_id,
                                "name": str(function.get("name") or ""),
                                "arguments": "",
                            }
                            output_index = len(output_items)
                            output_items.append(item)
                            tool_items[call_key] = (output_index, item)
                            yield _responses_sse_frame(
                                "response.output_item.added",
                                {"output_index": output_index, "item": dict(item)},
                            )
                        output_index, item = tool_items[call_key]
                        if function.get("name") and not item.get("name"):
                            item["name"] = str(function["name"])
                        arguments = function.get("arguments")
                        if arguments not in (None, ""):
                            fragment = _arguments_text(arguments)
                            if redaction_tokenizer is not None:
                                buf = argument_restorers.get(call_key)
                                if buf is None:
                                    buf = _BufferedRestorer(
                                        tokenizer=redaction_tokenizer,
                                        json_escape=True,
                                    )
                                    argument_restorers[call_key] = buf
                                fragment = buf.feed(fragment)
                            if not fragment:
                                continue
                            item["arguments"] += fragment
                            yield _responses_sse_frame(
                                "response.function_call_arguments.delta",
                                {
                                    "item_id": item["id"],
                                    "output_index": output_index,
                                    "call_id": item["call_id"],
                                    "delta": fragment,
                                },
                            )

                finish_reason = raw_choice.get("finish_reason")
                if isinstance(finish_reason, str) and finish_reason:
                    finish_reasons[choice_index] = finish_reason

        async def process_frame(frame: bytes) -> AsyncIterator[bytes]:
            nonlocal done_seen
            for line in frame.splitlines():
                if not line.startswith(b"data:"):
                    continue
                payload = line[5:].strip()
                if payload == b"[DONE]":
                    done_seen = True
                    continue
                try:
                    chunk = json.loads(payload)
                except (json.JSONDecodeError, UnicodeDecodeError):
                    logger.warning("dropping invalid Chat SSE event in Responses adapter")
                    continue
                if isinstance(chunk, dict):
                    async for output in process_chunk(chunk):
                        yield output

        if complete_result is not None:
            complete_choices = complete_result.get("choices")
            completion_chunk = {
                "choices": [
                    {
                        "index": choice.get("index", index),
                        "delta": choice.get("message") or {},
                        "finish_reason": choice.get("finish_reason"),
                    }
                    for index, choice in enumerate(complete_choices or [])
                    if isinstance(choice, dict)
                ],
                "usage": complete_result.get("usage"),
            }
            async for output in process_chunk(completion_chunk):
                yield output
        elif raw_stream is not None:
            async for raw in raw_stream:
                if not raw:
                    continue
                stream_buffer.extend(raw)
                while True:
                    frame, remainder = split_sse_frame(stream_buffer)
                    if frame is None:
                        break
                    stream_buffer = bytearray(remainder)
                    async for output in process_frame(frame):
                        yield output
                    if done_seen:
                        break
                if done_seen:
                    break
            if stream_buffer and not done_seen:
                async for output in process_frame(bytes(stream_buffer)):
                    yield output

        if not output_items:
            item = {
                "id": f"msg_{uuid.uuid4().hex}",
                "type": "message",
                "role": "assistant",
                "content": [],
                "status": "in_progress",
            }
            output_items.append(item)
            message_items[0] = (0, item)
            yield _responses_sse_frame(
                "response.output_item.added",
                {"output_index": 0, "item": dict(item)},
            )

        for (choice_index, _field), buf in field_restorers.items():
            tail = buf.flush()
            if not tail:
                continue
            message_state = message_items.get(choice_index)
            if message_state is None:
                continue
            output_index, item = message_state
            item["_text"] = item.setdefault("_text", "") + tail
            yield _responses_sse_frame(
                "response.output_text.delta",
                {
                    "item_id": item["id"],
                    "output_index": output_index,
                    "content_index": 0,
                    "delta": tail,
                },
            )
        for call_key, buf in argument_restorers.items():
            tail = buf.flush()
            if not tail:
                continue
            tool_state = tool_items.get(call_key)
            if tool_state is None:
                continue
            output_index, item = tool_state
            item["arguments"] += tail
            yield _responses_sse_frame(
                "response.function_call_arguments.delta",
                {
                    "item_id": item["id"],
                    "output_index": output_index,
                    "call_id": item["call_id"],
                    "delta": tail,
                },
            )
        for output_index, item in enumerate(output_items):
            if item.get("type") == "message":
                text_value = str(item.pop("_text", ""))
                item["content"] = (
                    [{"type": "output_text", "text": text_value, "annotations": []}]
                    if text_value
                    else []
                )
                item["status"] = "completed"
                yield _responses_sse_frame(
                    "response.output_text.done",
                    {"item_id": item["id"], "output_index": output_index, "text": text_value},
                )
                yield _responses_sse_frame(
                    "response.content_part.done",
                    {
                        "item_id": item["id"],
                        "output_index": output_index,
                        "content_index": 0,
                        "part": item["content"][0]
                        if item["content"]
                        else {"type": "output_text", "text": "", "annotations": []},
                    },
                )
            elif item.get("type") == "function_call":
                item["status"] = "completed"
                yield _responses_sse_frame(
                    "response.function_call_arguments.done",
                    {
                        "item_id": item["id"],
                        "output_index": output_index,
                        "arguments": item.get("arguments", ""),
                    },
                )
            yield _responses_sse_frame(
                "response.output_item.done",
                {"output_index": output_index, "item": dict(item)},
            )

        response["output"] = output_items
        response["status"] = (
            "incomplete"
            if any(reason in {"length", "content_filter"} for reason in finish_reasons.values())
            else "completed"
        )
        if usage:
            input_tokens = int(usage.get("input_tokens") or usage.get("prompt_tokens") or 0)
            output_tokens = int(usage.get("output_tokens") or usage.get("completion_tokens") or 0)
            response["usage"] = {
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "total_tokens": int(usage.get("total_tokens") or input_tokens + output_tokens),
            }
        yield _responses_sse_frame("response.completed", {"response": response})

    return generate()


def _validate_tool_choice_request(tool_choice: Any, tools: Any) -> None:
    """Validate a Chat tool choice and any named function reference."""
    if tool_choice is None:
        return
    declared = _declared_tool_names(tools)
    expected_name: str | None = None
    requires_tools = False
    if isinstance(tool_choice, str):
        if tool_choice not in {"auto", "none", "required"}:
            raise BadRequestError(
                f"Unsupported tool_choice: {tool_choice}",
                code="invalid_tool_choice",
            )
        requires_tools = tool_choice == "required"
    elif isinstance(tool_choice, dict):
        if tool_choice.get("type") != "function":
            raise BadRequestError(
                "tool_choice objects must have type 'function'",
                code="invalid_tool_choice",
            )
        function = tool_choice.get("function")
        expected_name = function.get("name") if isinstance(function, dict) else None
        if not isinstance(expected_name, str) or not expected_name.strip():
            raise BadRequestError(
                "Named tool_choice must contain function.name",
                code="invalid_tool_choice",
            )
        expected_name = expected_name.strip()
        requires_tools = True
    else:
        raise BadRequestError(
            "tool_choice must be a string or object",
            code="invalid_tool_choice",
        )

    if requires_tools and not declared:
        raise BadRequestError(
            "tool_choice requires at least one declared tool",
            code="invalid_tool_choice",
        )
    if expected_name is not None and expected_name not in declared:
        raise BadRequestError(
            f"tool_choice references undeclared function '{expected_name}'",
            code="invalid_tool_choice",
        )


def _validate_chat_body(body: Any) -> dict[str, Any]:
    if not isinstance(body, dict):
        raise BadRequestError("Request body must be a JSON object", code="invalid_request")
    if "messages" not in body:
        raise BadRequestError("messages is required", code="invalid_request")
    messages = body["messages"]
    if not isinstance(messages, list) or not messages:
        raise BadRequestError("messages must be a non-empty array", code="invalid_messages")
    sanitized, dropped = sanitize_poisoned_tool_history(messages)
    if dropped:
        body["messages"] = sanitized
        messages = sanitized
        logger.info(
            "sanitized poisoned tool-call history messages=%d dropped=%d",
            len(messages),
            dropped,
        )
        if not messages:
            raise BadRequestError("messages must be a non-empty array", code="invalid_messages")
    for index, message in enumerate(messages):
        if not isinstance(message, dict) or message.get("role") not in {
            "system",
            "developer",
            "user",
            "assistant",
            "tool",
        }:
            raise BadRequestError("Each message must have a valid role", code="invalid_messages")
        role = message["role"]
        if "content" not in message and role != "assistant":
            raise BadRequestError("Each message must contain content", code="invalid_messages")
        if (
            role == "tool"
            and not str(message.get("tool_call_id") or message.get("call_id") or "").strip()
        ):
            raise BadRequestError(
                "Tool messages must contain tool_call_id",
                code="invalid_messages",
            )
        if (
            role == "assistant"
            and "content" not in message
            and not message.get("tool_calls")
            and message.get("function_call") is None
        ):
            raise BadRequestError(
                "Assistant messages without content must contain a tool call",
                code="invalid_messages",
            )
        if "content" in message:
            # OpenAI-compatible clients commonly send ``content: null`` on
            # an assistant message whose output is exclusively tool calls.
            # Preserve that wire shape; it is distinct from a content-less
            # assistant message with no tool call, which remains invalid.
            null_tool_content = (
                role == "assistant"
                and message["content"] is None
                and (bool(message.get("tool_calls")) or message.get("function_call") is not None)
            )
            if not null_tool_content:
                _validate_message_content(
                    message["content"],
                    role=role,
                    context=f"messages[{index}]",
                )
    # A malformed tool call anywhere in the history makes the whole request
    # unserviceable upstream. Reject before pool selection so failover cannot
    # spend every candidate on a payload no provider will accept.
    validate_request_tool_arguments(messages)
    if "tools" in body:
        tools = body["tools"]
        if not isinstance(tools, list):
            raise BadRequestError("tools must be an array", code="invalid_tools")
        for tool_index, tool in enumerate(tools):
            if not isinstance(tool, dict):
                raise BadRequestError(
                    f"tools[{tool_index}] must be an object",
                    code="invalid_tools",
                )
            tool_type = tool.get("type", "function")
            if tool_type != "function":
                raise BadRequestError(
                    f"Unsupported tool type: {tool_type}",
                    code="unsupported_tool_type",
                )
            function = tool.get("function")
            if not isinstance(function, dict):
                function = tool
            name = function.get("name")
            if not isinstance(name, str) or not name.strip():
                raise BadRequestError(
                    f"tools[{tool_index}] must contain a function name",
                    code="invalid_tools",
                )
            parameters = function.get("parameters")
            if parameters is not None and not isinstance(parameters, dict):
                raise BadRequestError(
                    f"tools[{tool_index}].function.parameters must be an object",
                    code="invalid_tools",
                )
    if "stream" in body and not isinstance(body["stream"], bool):
        raise BadRequestError("stream must be a boolean", code="invalid_stream")
    _validate_tool_choice_request(body.get("tool_choice"), body.get("tools"))
    if "n" in body and (
        isinstance(body["n"], bool) or not isinstance(body["n"], int) or body["n"] < 1
    ):
        raise BadRequestError(
            "n must be a positive integer",
            code="invalid_request",
        )
    if body.get("n", 1) != 1 and bool(body.get("stream")) and bool(body.get("tools")):
        # The stream normalizer maintains one tool-envelope parser and terminal
        # state. Silently forwarding additional choices leaves later choices
        # unsanitized, so reject unsupported fan-out at the public boundary.
        raise BadRequestError(
            "Only n=1 is supported",
            code="unsupported_multiple_completions",
        )
    return body


_DIRECT_TEXT_ONLY_IMAGE_MODELS = frozenset({
    ("ollama-cloud", "gpt-oss:20b"),
    ("ollama-cloud", "gpt-oss:120b"),
    ("ollama-cloud", "glm-5.2"),
    ("ollama-cloud", "glm-5.3"),
})

_DIRECT_CLI_INPUT_MODALITIES = {
    "claude-code-cli": frozenset({"text", "image"}),
    "opencode-cli": frozenset({"text", "image"}),
}


def _direct_route_supports_modalities(
    provider: str,
    model: str,
    body: dict[str, Any],
    *,
    capability_db: Any | None = None,
    allow_unprobed: bool = False,
) -> bool:
    required = _required_input_modalities(body.get("messages"))
    if not required:
        return True
    normalized_provider = provider.strip().lower().replace("_", "-")
    key = (normalized_provider, model.strip().lower())
    if key in _DIRECT_TEXT_ONLY_IMAGE_MODELS:
        return False
    supported = _DIRECT_CLI_INPUT_MODALITIES.get(normalized_provider)
    if supported is not None and not required <= supported:
        return False
    if (
        normalized_provider == "opencode-cli"
        and "image" in required
        and not allow_unprobed
    ):
        # The CLI's model list carries no modality metadata; passing a file
        # with ``run --file`` to a text-only free model merely yields an HTTP
        # 200 refusal. Require current explicit probe evidence for direct
        # routes too. Loopback qualification probes are exempt so the
        # modality runner can establish that evidence in the first place.
        record = (
            capability_db.get(normalized_provider, model.strip(), "input_image")
            if capability_db is not None
            else None
        )
        if (
            record is None
            or getattr(record, "status", None) != "passed"
            or getattr(record, "probe_version", None)
            != MODEL_CAPABILITY_PROBE_VERSION
        ):
            return False
    return True


def _route_target(
    config: dict[str, Any],
    body: dict[str, Any],
    request: web.Request | None = None,
) -> tuple[str, str]:
    route = resolve_route(body.get("model"), body)
    if route.kind in {"pool", "code", "swarm"}:
        if route.kind == "swarm":
            pool_name = "swarm"
        else:
            pool_name = route.pool_name or "code"
        required_modalities = _required_input_modalities(body.get("messages"))
        requires_tools = bool(body.get("tools"))
        select_kwargs: dict[str, Any] = {
            "required_input_modalities": required_modalities,
            "requires_structured_output": _requires_structured_output(body, pool_name),
            "high_impact_tools": tools_include_high_impact(body.get("tools")),
        }
        if requires_tools:
            select_kwargs["requires_tools"] = True
        if required_modalities and "image" in required_modalities and requires_tools:
            select_kwargs["requires_image_tools"] = True
        selected = PoolManager(config).select(pool_name, **select_kwargs)
        if not selected:
            raise NoHealthyModelsError(pool=pool_name)
        return selected
    if route.kind == "passthrough" and route.provider and route.model:
        if provider_route_is_disabled(config, route.provider):
            raise ProviderRouteDisabledError(route.provider)
        # A qualification probe may test a denied route: deciding whether
        # the route should come back is exactly what the runner exists to
        # do, and the runner marks its requests with its private header
        # from loopback only (same rule as the cooldown gate).
        if model_is_blacklisted(config, route.provider, route.model) and not (
            _allows_qualification_breaker_probe(request)
        ):
            raise BadRequestError(
                f"model route is blacklisted: {route.provider}/{route.model}",
                code="model_blacklisted",
            )
        if tools_include_high_impact(body.get("tools")) and not model_is_trusted_for_high_impact(
            config, route.provider, route.model
        ):
            raise BadRequestError(
                f"model is not trusted for high-impact tools: {route.provider}/{route.model}",
                code="high_impact_model_not_trusted",
            )
        capability_db = (
            request.app.get("model_capabilities") if request is not None else None
        )
        if not _direct_route_supports_modalities(
            route.provider,
            route.model,
            body,
            capability_db=capability_db,
            allow_unprobed=_is_loopback_qualification_probe(request),
        ):
            raise BadRequestError(
                f"model route does not support requested input modalities: {route.provider}/{route.model}",
                code="unsupported_input_modality",
            )
        return route.provider, route.model
    raise BadRequestError("Unsupported model route", code="unsupported_route")


async def models_handler(request: web.Request) -> web.Response:
    """GET /v1/models — list available models."""
    config = request.app["config"]
    data = [{"id": config["model_name"], "object": "model", "owned_by": "tusker-gateway"}]
    for provider_name, provider_config in config.get("providers", {}).items():
        if provider_route_is_disabled(config, provider_name):
            continue
        # Handle both dict and ProviderConfig-like object
        aliases = (
            provider_config.get("model_aliases")
            if isinstance(provider_config, dict)
            else getattr(provider_config, "model_aliases", {})
        )
        if aliases:
            data.extend(
                {"id": f"{provider_name}/{alias}", "object": "model", "owned_by": "tusker-gateway"}
                for alias in aliases
            )
    data.extend(
        {"id": alias, "object": "model", "owned_by": "tusker-gateway"}
        for alias in (
            "hermes-code",
            "hermes-privacy",
            "hermes-premium",
            "hermes-swarm",
            "hermes-reranker",
            "hermes-embed",
        )
    )
    existing = {item["id"] for item in data}
    data.extend(
        {"id": model_id, "object": "model", "owned_by": "tusker-gateway"}
        for model_id in LEGACY_MODEL_IDS
        if model_id not in existing
    )
    return web.json_response({"object": "list", "data": data})


async def metrics_handler(request: web.Request) -> web.Response:
    """GET /metrics — Prometheus text exposition."""
    metrics: MetricsRegistry | None = request.app.get("metrics")
    if metrics is None:
        return web.Response(status=404, text="metrics not enabled\n")
    # Refresh gauges from live state.
    cache: ResponseCache | None = request.app.get("cache")
    if cache is not None:
        s = cache.stats_snapshot()
        metrics.cache_hits._values[()] = float(s["hits"])  # noqa: SLF001
        metrics.cache_misses._values[()] = float(s["misses"])
        metrics.cache_writes._values[()] = float(s["writes"])
        metrics.cache_evictions._values[()] = float(s["evictions"])
    budget: BudgetTracker | None = request.app.get("budget")
    if budget is not None:
        s = budget.stats_snapshot()
        for kind, value in (
            ("daily", s["blocks_daily"]),
            ("monthly", s["blocks_monthly"]),
            ("pool", s["blocks_pool"]),
            ("global_daily", s["blocks_global"]),
        ):
            metrics.budget_blocks._values[(kind,)] = float(value)  # noqa: SLF001
        metrics.budget_records._values[()] = float(s["records"])
        metrics.budget_refunds._values[()] = float(s["refunds"])
    breaker: CircuitBreaker | None = request.app.get("breaker")
    if breaker is not None:
        s = breaker.stats_snapshot()
        # Surface breaker stats via existing budget_blocks counter family so
        # we don't grow the metric catalogue. Reuse 'breaker' kind label.
        for kind in (
            "trips",
            "short_circuits",
            "half_open_probes",
            "half_open_successes",
            "half_open_failures",
        ):
            metrics.budget_blocks._values[(f"breaker_{kind}",)] = float(s[kind])  # noqa: SLF001
    ratelimit: RateLimiter | None = request.app.get("ratelimit")
    if ratelimit is not None:
        s = ratelimit.stats_snapshot()
        metrics.budget_blocks._values[("ratelimit_allowed",)] = float(s["allowed"])  # noqa: SLF001
        metrics.budget_blocks._values[("ratelimit_blocked",)] = float(s["blocked"])  # noqa: SLF001
    sem_cache = request.app.get("semantic_cache")
    if sem_cache is not None:
        s = sem_cache.stats_snapshot()
        for metric, key in (
            (metrics.semantic_cache_hits, "hits"),
            (metrics.semantic_cache_misses, "misses"),
            (metrics.semantic_cache_writes, "writes"),
            (metrics.semantic_cache_evictions, "evictions"),
            (metrics.semantic_cache_errors, "errors"),
            (metrics.semantic_cache_skips, "skips"),
        ):
            metric._values[()] = float(s.get(key, 0))  # noqa: SLF001
    # Client-profile + shadow-mismatch counters (Phase 0, always 0 in Phase 0;
    # Phase 1 dispatcher will populate shadow_shape_mismatch_total).
    from tusker_gateway.normalization import (
        profile_counts_snapshot,
        shadow_mismatch_snapshot,
    )
    for profile, count in profile_counts_snapshot().items():
        metrics.shadow_shape_mismatch_total._values[(profile, "chat_request")] = 0.0  # noqa: SLF001
    for (profile, surface), count in shadow_mismatch_snapshot().items():
        metrics.shadow_shape_mismatch_total._values[(profile, surface)] = float(count)  # noqa: SLF001
    body = metrics.render()
    return web.Response(
        status=200,
        body=body,
        headers={"Content-Type": MetricsRegistry.CONTENT_TYPE},
    )


async def _json_request_body(request: web.Request) -> Any:
    """Parse a JSON request body, reporting caller mistakes as 400.

    A body over aiohttp's ``client_max_size`` raises
    ``HTTPRequestEntityTooLarge``; it becomes a ``PayloadTooLargeError``
    (413) so the client sees an OpenAI-shaped error instead of aiohttp's
    default plain text. The exact byte size is stored on the request as
    ``_tusker_payload_bytes`` so the caller can learn a per-route payload
    ceiling from it.

    A body that is neither valid JSON nor UTF-8 text raises ``ValueError``
    (``json.JSONDecodeError``), ``UnicodeDecodeError`` or ``TypeError``. All
    are client errors: letting them reach a handler's generic failure path
    reports an upstream provider failure (502) for a bad request and hides
    the cause.
    """
    try:
        raw = await request.read()
    except HTTPRequestEntityTooLarge as exc:
        raise PayloadTooLargeError(
            f"Request body is too large (limit "
            f"{getattr(exc, 'text', None) or 'see client_max_size'})"
        ) from exc
    request["_tusker_payload_bytes"] = len(raw)
    try:
        return json.loads(raw)
    except (ValueError, UnicodeDecodeError, TypeError) as exc:
        raise BadRequestError(
            "Request body must be valid JSON", code="malformed_payload"
        ) from exc


async def chat_completions_handler(request: web.Request) -> web.Response | web.StreamResponse:
    """POST /v1/chat/completions."""
    metrics: MetricsRegistry | None = request.app.get("metrics")
    cache: ResponseCache | None = request.app.get("cache")
    sem_cache = request.app.get("semantic_cache")
    budget: BudgetTracker | None = request.app.get("budget")
    breaker: CircuitBreaker | None = request.app.get("breaker")
    ratelimit: RateLimiter | None = request.app.get("ratelimit")
    tracer: Tracer | None = request.app.get("tracer")

    started = time.monotonic()
    request_id = request.get("_request_id") or uuid.uuid4().hex[:12]
    pool_name = "passthrough"  # overwritten for pool-routed requests
    provider = "unknown"
    target_model = "unknown"
    status = "ok"
    body: dict[str, Any] | None = None
    api_key = _resolve_api_key(request)
    budget_recorded = False
    budget_charged = 0
    # A streaming response is opened before provider dispatch so clients that
    # enforce a first-event deadline receive a valid SSE data frame while the
    # pool is selecting/falling back between providers.
    stream_resp: web.StreamResponse | None = None
    stream_stop: asyncio.Event | None = None
    stream_hb_task: asyncio.Task[None] | None = None
    stream_hb_interval = 0.0

    def _emit(
        status_label: str, provider_label: str | None = None, model_label: str | None = None
    ) -> None:
        if metrics is None:
            return
        pl = provider_label if provider_label is not None else provider
        ml = model_label if model_label is not None else target_model
        metrics.requests_total.inc(
            {"pool": pool_name, "provider": pl, "model": ml, "status": status_label}
        )
        metrics.request_duration.observe(
            time.monotonic() - started, {"pool": pool_name, "provider": pl, "model": ml}
        )

    async def _record_cached_usage(cached: dict[str, Any]) -> None:
        """Count a cache response against the caller's budget as well."""
        if budget is None or not api_key:
            return
        usage = cached.get("usage") or {}
        prompt_estimate = _estimated_tokens(body["messages"])
        completion_tokens = int(usage.get("completion_tokens") or 0)
        reported_total = int(usage.get("total_tokens") or 0)
        used = max(prompt_estimate, prompt_estimate + completion_tokens, reported_total)
        await asyncio.to_thread(budget.record, api_key, pool_name, used)

    # Top-level span (synchronous context).
    span_cm = (
        tracer.span(
            "chat_completion",
            attributes={
                "http.method": request.method,
                "http.path": "/v1/chat/completions",
                "tusker.api_key_fingerprint": request.get("_api_key_fingerprint", "unknown")[:16],
            },
        )
        if tracer is not None and tracer.enabled
        else _noop_cm()
    )

    with span_cm as root_span:
        try:
            body = _validate_chat_body(await _json_request_body(request))
            if tracer is not None and tracer.enabled and root_span is not None:
                root_span.attributes["tusker.model"] = str(body.get("model") or "")
            # One accurate estimate per request, reused by both dispatch
            # (context window filtering / max_tokens clamping) and the
            # advisory headers. Recomputing serializes the whole history.
            request_prompt_estimate = estimate_prompt_tokens(
                body.get("messages"), body.get("tools") if isinstance(body.get("tools"), list) else None
            )
            # Re-resolve with body available so the first-message tie-breaker and
            # body.harness / metadata.harness rules can fire. The latest write to
            # request["client_profile"] wins for the access log.
            from tusker_gateway.normalization import (
                record_resolved,
                resolve_profile,
                set_current as set_client_profile,
            )
            headers = dict(request.headers) if request.headers else None
            token = request.get("_api_key_fingerprint") or request.headers.get("Authorization", "").removeprefix("Bearer ").strip() or None
            chat_resolved = resolve_profile(headers=headers, body=body, api_key=token)
            request["client_profile"] = chat_resolved
            set_client_profile(chat_resolved)
            if not request.get("_client_profile_recorded"):
                record_resolved(chat_resolved)
                request["_client_profile_recorded"] = True
            if tracer is not None and tracer.enabled and root_span is not None:
                root_span.attributes["tusker.client_profile"] = chat_resolved.profile.value
                root_span.attributes["tusker.client_profile_source"] = chat_resolved.detection_source
            config = request.app["config"]
            client = PassthroughClient(
                config,
                request.app.get("quality_db") or QualityDB(config["quality_db_path"]),
                request.app["http_session"],
                catalog_registry=request.app.get("catalog_registry"),
                credential_rotators=request.app.get("credential_rotators"),
                conversation_id=request.get("_conversation_id"),
                caller_fingerprint=request.get("_caller_fingerprint"),
            )
            tools = body.get("tools") if isinstance(body.get("tools"), list) else None
            if os.environ.get("TUSKER_TOOL_DIAGNOSTICS", "0").strip().lower() in {
                "1",
                "true",
                "yes",
                "on",
            }:
                tool_choice = body.get("tool_choice")
                if isinstance(tool_choice, dict):
                    tool_choice_kind = str(tool_choice.get("type") or "object")
                elif tool_choice is None:
                    tool_choice_kind = "omitted"
                else:
                    tool_choice_kind = str(tool_choice)
                logger.info(
                    "tool diagnostics request rid=%s model=%s has_tools=%s tool_count=%d tool_choice=%s required_input_modalities=%s",
                    request_id,
                    body.get("model"),
                    bool(tools),
                    len(tools) if tools else 0,
                    tool_choice_kind,
                    "+".join(sorted(_required_input_modalities(body.get("messages")) or ()))
                    or "none",
                )
            pool_name = _pool_name(body) or "passthrough"
            logger.info(
                "chat request rid=%s model=%s pool=%s stream=%s",
                request_id,
                body.get("model"),
                pool_name,
                body.get("stream"),
            )
            bypass_cache = request.headers.get("X-Tusker-Cache", "").strip().lower() == "bypass"
            set_access_log_context(
                request,
                pool=pool_name,
                requested_model=str(body.get("model") or ""),
                route_kind="direct" if pool_name == "passthrough" else "pool",
            )

            # Guard pipeline: input/output guards.
            guard_pipeline = request.app.get("guard_pipeline")
            if guard_pipeline is not None:
                guard_result = await run_guard_pipeline(guard_pipeline, body, request=request)
                if not guard_result.allowed:
                    status = "guardrail_blocked"
                    if metrics is not None:
                        metrics.guardrail_blocks.inc({"kind": guard_result.message or "blocked"})
                    _emit(status)
                    return web.json_response(
                        openai_error(
                            guard_result.message or "request blocked by guardrail",
                            code="guardrail_blocked",
                            error_type="invalid_request_error",
                        ),
                        status=400,
                    )
                if guard_result.modified_body is not None:
                    body = guard_result.modified_body

            authorize_request_body(request, body)
            # Select the client-facing approval envelope once the guard
            # pipeline has produced the final request body. The provider
            # protocol remains unchanged; this only affects synthetic native
            # question responses returned to the connected harness.
            question_adapter = detect_adapter(request.headers, body)
            set_question_adapter(question_adapter)
            logger.info(
                "question adapter selected rid=%s adapter=%s tool=%s host_permission=%s",
                request_id,
                question_adapter.key,
                question_adapter.tool_name,
                question_adapter.host_permission,
            )

            # Guards may normalize or remove request fields, so derive cache
            # eligibility and routing from the final body.
            tools = body.get("tools") if isinstance(body.get("tools"), list) else None
            if tool_diagnostics_enabled():
                history_signature = _tool_history_integrity_signature(
                    body.get("messages")
                )
                if history_signature != "none":
                    logger.info(
                        "tool history integrity rid=%s items=%s pairing=%s",
                        request_id,
                        history_signature,
                        _tool_history_pairing_signature(body.get("messages")),
                    )
            pool_name = _pool_name(body) or "passthrough"
            conversation_id = _request_conversation_id(request, body, api_key)
            from tusker_gateway.native_question import set_conversation_context
            set_conversation_context(conversation_id)
            from tusker_gateway.provider_usage import caller_fingerprint_for, session_fingerprint_for
            request["_conversation_id"] = conversation_id
            request["_caller_fingerprint"] = caller_fingerprint_for(api_key)
            set_access_log_context(
                request,
                session_fingerprint=session_fingerprint_for(conversation_id),
            )
            set_access_log_context(request, pool=pool_name)

            # Model id clients must see: the requested virtual alias for
            # gateway-routed requests (pool/default code), so responses and
            # stream frames never leak the concrete upstream model id.
            response_alias = _client_facing_model_alias(body.get("model"))

            # Rate-limit pre-flight (cheapest check, runs first).
            if ratelimit is not None and api_key:
                try:
                    rl = await asyncio.to_thread(ratelimit.check, api_key)
                except StorageUnavailableError:
                    status = "state_store_unavailable"
                    _emit(status)
                    return web.json_response(
                        openai_error(
                            "Gateway state storage is temporarily unavailable",
                            code="state_store_unavailable",
                            error_type="server_error",
                        ),
                        status=503,
                        headers={"Retry-After": "2"},
                    )
                if not rl.allowed:
                    status = "ratelimit_blocked"
                    if metrics is not None:
                        metrics.budget_blocks.inc({"kind": "ratelimit_blocked"})
                    # Attribute the rejection in the audit chain. The cooldown
                    # gate records its own reason, but a pre-dispatch
                    # rejection carried no failure_class or error_detail, so
                    # an operator could not tell rate limiting from budget
                    # enforcement from any other pre-dispatch guard.
                    set_access_log_context(
                        request,
                        failure_class="ratelimit_blocked",
                        error_detail=rl.reason or "rate limit exceeded",
                    )
                    _emit(status)
                    headers = {
                        "Retry-After": str(int(rl.retry_after) + 1),
                        "X-Tusker-RateLimit-Reason": rl.reason or "rate limit exceeded",
                    }
                    return web.json_response(
                        openai_error(
                            rl.reason or "rate limit exceeded",
                            code="rate_limit_error",
                            error_type="rate_limit_error",
                        ),
                        status=429,
                        headers=headers,
                    )

            # Budget pre-flight must happen before either cache can return a
            # response; otherwise cached requests bypass quota enforcement.
            if budget is not None and api_key:
                est = _estimated_tokens(body["messages"])
                try:
                    decision = await asyncio.to_thread(budget.check, api_key, pool_name, est)
                except StorageUnavailableError:
                    status = "state_store_unavailable"
                    _emit(status)
                    return web.json_response(
                        openai_error(
                            "Gateway state storage is temporarily unavailable",
                            code="state_store_unavailable",
                            error_type="server_error",
                        ),
                        status=503,
                        headers={"Retry-After": "2"},
                    )
                if not decision.allowed:
                    status = "budget_blocked"
                    if metrics is not None:
                        metrics.budget_blocks.inc({"kind": decision.cap_name or "unknown"})
                    # Attribute the rejection in the audit chain, mirroring the
                    # rate-limit branch above and the cooldown gate.
                    set_access_log_context(
                        request,
                        failure_class="budget_blocked",
                        error_detail=decision.reason or "budget exceeded",
                    )
                    _emit(status)
                    headers = {"X-Tusker-Budget-Reason": decision.reason or "budget exceeded"}
                    return web.json_response(
                        openai_error(
                            decision.reason or "budget exceeded",
                            code="budget_exceeded",
                            error_type="rate_limit_error",
                        ),
                        status=429,
                        headers=headers,
                    )

            caller_scope = make_caller_scope(api_key)
            cacheable_request = (
                not body.get("stream", False)
                and not tools
                and body.get("tool_choice") is None
                and not _has_tool_content(body.get("messages"))
            )
            semantic_scope: str | None = None
            semantic_embedding: list[float] | None = None
            semantic_target: tuple[str, str] | None = None
            semantic_bypass_reason: str | None = None
            if sem_cache is not None and sem_cache.enabled:
                pool_config = config.get("pools", {}).get(pool_name)
                semantic_bypass_reason = _semantic_cache_bypass_reason(
                    body,
                    pool_name=pool_name,
                    api_key=api_key,
                    sem_cache=sem_cache,
                    zdr_pool=bool(getattr(pool_config, "zdr", False)),
                )
                if semantic_bypass_reason is None and not bypass_cache:
                    semantic_target = await asyncio.to_thread(
                        _select_cache_route_target, config, body, request, breaker
                    )
                    if semantic_target is None:
                        semantic_bypass_reason = "route_unavailable"
                    else:
                        semantic_scope = make_semantic_scope(
                            caller_scope=caller_scope,
                            pool_name=pool_name,
                            requested_model=body.get("model"),
                            provider=semantic_target[0],
                            target_model=semantic_target[1],
                            extra_body=_build_extra_body(body),
                        )
                if semantic_bypass_reason is not None:
                    logger.debug(
                        "semantic cache bypass rid=%s model=%s pool=%s reason=%s",
                        request_id,
                        body.get("model"),
                        pool_name,
                        semantic_bypass_reason,
                    )

            # Cache lookup
            cache_key: str | None = None
            if cache is not None and cacheable_request and not bypass_cache:
                cache_key = make_cache_key(
                    pool_name=pool_name,
                    model=body.get("model"),
                    messages=body["messages"],
                    tools=tools,
                    extra_body=_build_extra_body(body),
                    caller_scope=caller_scope,
                    provider=semantic_target[0] if semantic_target else None,
                    target_model=semantic_target[1] if semantic_target else None,
                )
                hit = await asyncio.to_thread(cache.get, cache_key)
                if hit is not None:
                    if response_contains_tool_calls(hit):
                        logger.warning(
                            "exact cache entry rejected tool-call response rid=%s key=%s",
                            request_id,
                            cache_key[:12],
                        )
                        await asyncio.to_thread(cache.invalidate, cache_key)
                    else:
                        await _record_cached_usage(hit)
                        logger.debug("cache hit key=%s", cache_key[:16])
                        if metrics is not None:
                            metrics.requests_total.inc(
                                {
                                    "pool": pool_name,
                                    "provider": "cache",
                                    "model": str(body.get("model") or ""),
                                    "status": "cache_hit",
                                }
                            )
                            metrics.request_duration.observe(
                                time.monotonic() - started,
                                {
                                    "pool": pool_name,
                                    "provider": "cache",
                                    "model": str(body.get("model") or ""),
                                },
                            )
                        set_access_log_context(
                            request,
                            provider="cache",
                            model=str(body.get("model") or ""),
                            pool=pool_name,
                            cache_status="hit",
                        )
                        _tok = request.app.get("redaction_tokenizer")
                        if _tok is not None and isinstance(hit, dict):
                            from tusker_gateway.redaction import restore_response
                            hit = restore_response(hit, _tok)
                        return web.json_response(
                            hit,
                            headers=_context_advisory_headers(
                                body, tools, provider, target_model, request_prompt_estimate
                            ),
                        )
                set_access_log_context(request, cache_status="miss")

            # Semantic cache lookup (after exact-match miss).
            sem_hit: dict[str, Any] | None = None
            if semantic_scope is not None and sem_cache is not None:
                semantic_embedding = await sem_cache.embed_messages(body["messages"])
                if semantic_embedding is not None:
                    sem_hit = await sem_cache.query(
                        body["messages"],
                        scope=semantic_scope,
                        embedding=semantic_embedding,
                    )
                if sem_hit is not None:
                    await _record_cached_usage(sem_hit)
                    logger.info(
                        "semantic cache hit rid=%s model=%s pool=%s target=%s/%s",
                        request_id,
                        body.get("model"),
                        pool_name,
                        semantic_target[0] if semantic_target else "unknown",
                        semantic_target[1] if semantic_target else "unknown",
                    )
                    if metrics is not None:
                        metrics.requests_total.inc(
                            {
                                "pool": pool_name,
                                "provider": "semantic_cache",
                                "model": str(body.get("model") or ""),
                                "status": "cache_hit",
                            }
                        )
                        metrics.request_duration.observe(
                            time.monotonic() - started,
                            {
                                "pool": pool_name,
                                "provider": "semantic_cache",
                                "model": str(body.get("model") or ""),
                            },
                        )
                    set_access_log_context(
                        request,
                        provider="semantic_cache",
                        model=str(body.get("model") or ""),
                        pool=pool_name,
                        cache_status="hit",
                    )
                    _tok = request.app.get("redaction_tokenizer")
                    if _tok is not None and isinstance(sem_hit, dict):
                        from tusker_gateway.redaction import restore_response
                        sem_hit = restore_response(sem_hit, _tok)
                    return web.json_response(
                        sem_hit,
                        headers=_context_advisory_headers(
                            body, tools, provider, target_model, request_prompt_estimate
                        ),
                    )
                set_access_log_context(request, cache_status="miss")

            # A previously approved high-impact tool call is replayed directly
            # to OMP. This prevents the model from regenerating a slightly
            # different shell command after the user has already approved the
            # exact original call.
            approved_tool_response = replay_approved_tool_response(
                body["messages"],
                request_id=request_id,
                audit=request.app.get("audit"),
            )

            # Ask for content approval before provider selection. The risk is
            # present in the caller's message, not in the eventual provider
            # response; doing this after dispatch causes every fallback
            # candidate to generate a duplicate OMP question.
            native_content_question = None
            if approved_tool_response is None:
                native_content_question = _native_content_question_if_needed(
                    body["messages"],
                    model=str(body.get("model") or "tusker-gateway"),
                    content_regex=_compiled_content_regex(config),
                    request_id=request_id,
                    audit=request.app.get("audit"),
                )
            if native_content_question is not None and not body.get("stream", False):
                logger.info(
                    "native content question preflight rid=%s model=%s",
                    request_id,
                    body.get("model"),
                )
                _emit(status)
                return web.json_response(native_content_question)

            # Commit streaming responses before provider dispatch. The old
            # order waited for _call_with_pool_fallback() (including upstream
            # connection and first-frame prefetch) before sending any bytes.
            # That is safe for HTTP error responses but trips clients such as
            # OMP that have a separate "waiting for first event" watchdog.
            # Cache hits cannot reach this point for stream requests, and all
            # validation/authorization/guard/budget checks have completed.
            if body.get("stream", False):
                stream_resp = web.StreamResponse(
                    status=200,
                    headers={
                        "Content-Type": "text/event-stream",
                        "Cache-Control": "no-cache",
                        "Connection": "keep-alive",
                        "X-Request-ID": request_id,
                        "X-Accel-Buffering": "no",
                        **_context_advisory_headers(
                            body, tools, provider, target_model, request_prompt_estimate
                        ),
                    },
                )
                await stream_resp.prepare(request)
                role_frame = sse_frame(format_openai_chunk(role="assistant", model=response_alias))
                await stream_resp.write(role_frame)
                stream_stop = asyncio.Event()
                stream_hb_interval = _sse_heartbeat_secs()
                stream_hb_task = asyncio.create_task(
                    sse_heartbeat_loop(
                        stream_resp.write,
                        stream_stop,
                        interval_secs=stream_hb_interval,
                        comment="keepalive",
                    ),
                    name="sse-heartbeat",
                )
                # Give the heartbeat task a scheduling opportunity before the
                # provider call begins. The role data event above is the
                # first-event signal; comments protect the already-open stream
                # during a long provider wait.
                await asyncio.sleep(0)

            settlement: _BreakerSettlement | None = None
            if approved_tool_response is not None:
                provider = "gateway-approval"
                target_model = str(body.get("model") or "tusker-gateway")
                result = approved_tool_response
                logger.info(
                    "replayed approved tool call directly rid=%s model=%s",
                    request_id,
                    body.get("model"),
                )
            elif native_content_question is not None:
                provider = "gateway"
                target_model = str(body.get("model") or "tusker-gateway")
                result = native_content_question
                logger.info(
                    "native content question preflight stream rid=%s model=%s",
                    request_id,
                    body.get("model"),
                )
            else:
                settlement_box: list[_BreakerSettlement] = []
                provider, target_model, result = await _call_with_pool_fallback(
                    config,
                    body,
                    client,
                    tools,
                    breaker=breaker,
                    request=request,
                    metrics_registry=request.app.get("metrics"),
                    initial_selection=semantic_target,
                    request_id=request_id,
                    conversation_id=conversation_id,
                    settlement_out=settlement_box,
                )
                settlement = settlement_box[0] if settlement_box else None
            logger.debug(
                "selected rid=%s provider=%s model=%s pool=%s",
                request_id,
                provider,
                target_model,
                pool_name,
            )
            set_access_log_context(
                request,
                provider=provider,
                model=target_model,
                pool=pool_name,
            )

            if isinstance(result, dict):
                from tusker_gateway.tool_formats import normalize_response_tool_calls

                result = normalize_response_tool_calls(
                    result,
                    source=f"{provider}/{target_model}",
                    allowed_tool_names=tool_names(tools),
                )

            # Gateway-routed responses echo the alias; passthrough keeps upstream id.
            if response_alias is not None and isinstance(result, dict):
                result["model"] = response_alias

            if budget is not None and api_key and isinstance(result, dict):
                usage = result.get("usage") or {}
                used = int(usage.get("total_tokens") or _estimated_tokens(body["messages"]))
                await asyncio.to_thread(budget.record, api_key, pool_name, used)
                budget_recorded = True
                budget_charged = used

            if (
                cache is not None
                and not bypass_cache
                and cacheable_request
                and isinstance(result, dict)
                and not response_contains_tool_calls(result)
            ):
                store_cache_key = make_cache_key(
                    pool_name=pool_name,
                    model=body.get("model"),
                    messages=body["messages"],
                    tools=tools,
                    extra_body=_build_extra_body(body),
                    caller_scope=caller_scope,
                    provider=provider if semantic_target else None,
                    target_model=target_model if semantic_target else None,
                )
                await asyncio.to_thread(cache.put, store_cache_key, result)
                logger.debug("cache stored key=%s", store_cache_key[:16])

            # Store in semantic cache (non-streaming dict responses only).
            if (
                sem_cache is not None
                and sem_cache.enabled
                and not bypass_cache
                and semantic_scope is not None
                and semantic_embedding is not None
                and isinstance(result, dict)
                and not response_contains_tool_calls(result)
            ):
                store_scope = make_semantic_scope(
                    caller_scope=caller_scope,
                    pool_name=pool_name,
                    requested_model=body.get("model"),
                    provider=provider,
                    target_model=target_model,
                    extra_body=_build_extra_body(body),
                )
                await sem_cache.store(
                    body["messages"],
                    result,
                    scope=store_scope,
                    embedding=semantic_embedding,
                )
                logger.debug(
                    "semantic cache stored model=%s target=%s/%s",
                    body.get("model"),
                    provider,
                    target_model,
                )

            # Restore tokenized secrets for the client. Cache/semantic-store
            # writes above intentionally keep the tokenized form: cached
            # entries must never carry plaintext secrets.
            _tokenizer = request.app.get("redaction_tokenizer")
            if _tokenizer is not None and isinstance(result, dict):
                from tusker_gateway.redaction import restore_response
                result = restore_response(result, _tokenizer)

            if body.get("stream", False):
                from tusker_gateway.stream_diagnostics import take_upstream_request
                if budget is not None and api_key and not budget_recorded:
                    await asyncio.to_thread(
                        budget.record,
                        api_key,
                        pool_name,
                        _estimated_tokens(body["messages"]),
                    )
                    budget_recorded = True
                    budget_charged = _estimated_tokens(body["messages"])
                resp = stream_resp
                assert resp is not None
                stop = stream_stop
                hb_interval = stream_hb_interval
                hb_task = stream_hb_task
                assert stop is not None
                assert hb_task is not None
                stream_write_start = time.monotonic()
                _first_token_recorded = False
                stream_ok = True
                stream_frame_count = 1
                stream_bytes = len(role_frame)
                stream_visible_output = False
                try:
                    cycle_fallbacks = 0
                    while True:
                        try:
                            if isinstance(result, dict):
                                # Codex parses the full response from its SSE
                                # stream; the gateway re-emits it as OpenAI SSE.
                                async for chunk in _complete_chat_result_stream(result):
                                    if chunk == sse_done():
                                        continue
                                    await resp.write(chunk)
                                    stream_frame_count += 1
                                    stream_bytes += len(chunk)
                                    stream_visible_output |= _stream_chunk_has_visible_output(chunk)
                                    if not _first_token_recorded:
                                        _first_token_recorded = True
                                        if metrics is not None:
                                            metrics.first_token_latency.observe(
                                                time.monotonic() - stream_write_start,
                                                {"pool": pool_name, "provider": provider, "model": target_model},
                                            )
                            else:
                                stream_result = (
                                    result.iterator
                                    if isinstance(result, _PreparedStream)
                                    else _normalize_stream(
                                        result,
                                        provider=provider,
                                        model=target_model,
                                        request_id=request_id,
                                        tools_requested=bool(tools),
                                        require_tool_call=_tool_choice_requires_call(
                                            body.get("tool_choice")
                                        ),
                                        restorer=request.app.get("redaction_tokenizer"),
                                        allowed_tool_names=tool_names(tools),
                                    )
                                )
                                if response_alias is not None and response_alias != target_model:
                                    stream_result = _stream_with_model_alias(
                                        target_model,
                                        response_alias,
                                        stream_result,
                                        match_any=True,
                                    )
                                async for chunk in stream_result:
                                    await resp.write(chunk)
                                    stream_frame_count += 1
                                    stream_bytes += len(chunk)
                                    stream_visible_output |= _stream_chunk_has_visible_output(chunk)
                                    if not _first_token_recorded:
                                        _first_token_recorded = True
                                        if metrics is not None:
                                            metrics.first_token_latency.observe(
                                                time.monotonic() - stream_write_start,
                                                {"pool": pool_name, "provider": provider, "model": target_model},
                                            )
                            break
                        except (
                            ProviderError,
                            RateLimitError,
                            ClientError,
                            TransferEncodingError,
                            asyncio.TimeoutError,
                            asyncio.IncompleteReadError,
                        ) as stream_recovery_exc:
                            if isinstance(stream_recovery_exc, RateLimitError):
                                stream_recovery_exc.provider = provider
                            # The role event and SSE headers are already sent,
                            # but a model can still be changed safely until an
                            # assistant data frame has reached the client.
                            # Never splice providers after visible output, and
                            # only for failures that carry no usable content
                            # (transport aborts and CLI adapter exits).
                            if (
                                cycle_fallbacks >= _max_previsible_failovers()
                                or stream_visible_output
                                or pool_name is None
                                or not _stream_failure_can_fail_over(stream_recovery_exc)
                            ):
                                raise
                            cycle_fallbacks += 1
                            failed_provider, failed_model = provider, target_model
                            if isinstance(
                                stream_recovery_exc,
                                (MalformedToolCallError, UnusableToolResponseError),
                            ):
                                _quarantine_tool_response_failure(
                                    config, failed_provider, failed_model, stream_recovery_exc
                                )
                            elif isinstance(stream_recovery_exc, ProviderStreamLoopError):
                                _quarantine_stream_loop(
                                    config, failed_provider, failed_model, stream_recovery_exc
                                )
                            if settlement is not None and settlement.pending:
                                # The stream failed before any visible output:
                                # settle the attempt that admitted it, with
                                # the generation it was admitted under.
                                settlement.settle_failure(
                                    cooldown_secs=(
                                        _cooldown_for_exc(stream_recovery_exc)
                                        if isinstance(stream_recovery_exc, GatewayError)
                                        else None
                                    )
                                )
                            failed_stream = (
                                result.iterator
                                if isinstance(result, _PreparedStream)
                                else locals().get("stream_result")
                            )
                            await _close_async_iterator(failed_stream)
                            await resp.write(
                                b": gateway: upstream output was unusable; trying another model\n\n"
                            )
                            logger.warning(
                                (
                                    "stream pre-visible fallback rid=%s from=%s/%s "
                                    "reason=%s visible_frames=%d attempt=%d"
                                ),
                                request_id,
                                failed_provider,
                                failed_model,
                                getattr(stream_recovery_exc, "code", type(stream_recovery_exc).__name__),
                                stream_frame_count - 1,
                                cycle_fallbacks,
                            )
                            try:
                                settlement_box = []
                                provider, target_model, result = await _call_with_pool_fallback(
                                    config,
                                    body,
                                    client,
                                    tools,
                                    breaker=breaker,
                                    request=request,
                                    metrics_registry=request.app.get("metrics"),
                                    request_id=request_id,
                                    conversation_id=conversation_id,
                                    excluded_candidates={(failed_provider, failed_model)},
                                    attempt_offset=min(
                                        cycle_fallbacks + 1,
                                        max(0, _max_pool_provider_attempts() - 1),
                                    ),
                                    settlement_out=settlement_box,
                                )
                                settlement = settlement_box[0] if settlement_box else None
                            except Exception as retry_exc:
                                raise stream_recovery_exc from retry_exc
                            request["_stream_cycle_fallback_attempted"] = True
                            request["_stream_previsible_fallback_attempted"] = True
                            set_access_log_context(
                                request,
                                provider=provider,
                                model=target_model,
                                pool=pool_name,
                                candidate_attempts=cycle_fallbacks + 1,
                            )
                except (ConnectionResetError, ConnectionError, BrokenPipeError) as exc:
                    stream_ok = False
                    status = "client_disconnected"
                    request["_stream_error"] = status
                    logger.info(
                        "stream client disconnected mid-flight rid=%s provider=%s model=%s err=%s",
                        request_id,
                        provider,
                        target_model,
                        exc,
                    )
                    # The client vanished, not the upstream: the attempt's
                    # outcome is unknown, so release an admitted probe lease
                    # without judging the route.
                    if settlement is not None and settlement.pending:
                        settlement.settle_cancelled()
                    if budget_recorded and budget is not None and api_key and body is not None:
                        await asyncio.to_thread(budget.refund, api_key, pool_name, budget_charged)
                        budget_recorded = False
                except asyncio.CancelledError:
                    stream_ok = False
                    status = "stream_cancelled"
                    request["_stream_error"] = status
                    logger.info(
                        "stream cancelled rid=%s provider=%s model=%s",
                        request_id,
                        provider,
                        target_model,
                    )
                    if settlement is not None and settlement.pending:
                        # Cancelled mid-stream: release the probe lease
                        # without judging the route.
                        settlement.settle_cancelled()
                    if budget_recorded and budget is not None and api_key and body is not None:
                        await asyncio.to_thread(budget.refund, api_key, pool_name, budget_charged)
                        budget_recorded = False
                    raise
                except Exception as exc:  # noqa: BLE001
                    stream_loop_failure = isinstance(exc, ProviderStreamLoopError)
                    stream_ok = False
                    approval_required = isinstance(exc, HighImpactApprovalRequiredError)
                    tool_response_failure = isinstance(
                        exc,
                        (
                            InvalidToolCallArgumentsError,
                            MalformedToolCallError,
                            RequiredToolCallError,
                            ToolCallContractError,
                            UnusableToolResponseError,
                        ),
                    )
                    status = (
                        "approval_required"
                        if approval_required
                        else
                        "stream_loop"
                        if stream_loop_failure
                        else "tool_response_error"
                        if tool_response_failure
                        else "upstream_stream_error"
                    )
                    request["_stream_error"] = status
                    stream_error_message, stream_error_code = _public_stream_error(
                        exc,
                        request_id=request_id,
                        provider=provider,
                        model=target_model,
                    )
                    if approval_required:
                        stream_error_message = _approval_stream_message(exc, request_id)
                        stream_error_code = "approval_required"
                    elif tool_response_failure or stream_loop_failure:
                        stream_error_message = _validation_stream_message(
                            request_id,
                            loop_failure=stream_loop_failure,
                            error=exc,
                            provider=provider,
                            model=target_model,
                            fallback_attempted=bool(
                                request.get("_stream_previsible_fallback_attempted")
                                or request.get("_stream_cycle_fallback_attempted")
                            ),
                        )
                    request["_stream_error_code"] = stream_error_code
                    request["_stream_error_detail"] = stream_error_message
                    # Stream validation failures happen after the HTTP 200 has
                    # been committed, so _call_with_pool_fallback() cannot
                    # quarantine the candidate. Apply the same quarantine and
                    # breaker accounting here; otherwise an OMP retry with a
                    # sticky session can immediately select the same bad route.
                    if tool_response_failure:
                        _quarantine_tool_response_failure(config, provider, target_model, exc)
                    _quarantine_stream_loop(config, provider, target_model, exc)
                    if settlement is not None and settlement.pending:
                        # The stream failed after the response was committed.
                        # Settle the attempt that admitted it, with the
                        # generation it was admitted under, so a stale
                        # failure cannot reopen a newer generation.
                        settlement.settle_failure(
                            cooldown_secs=_cooldown_for_exc(exc)
                        )
                    logger.warning(
                        "stream pump failed rid=%s session=%s provider=%s model=%s "
                        "pool=%s status=%s error_type=%s error_code=%s "
                        "frames=%d bytes=%d elapsed_ms=%.0f has_tools=%s "
                        "tool_choice=%s err=%s",
                        request_id,
                        _conversation_log_id(conversation_id),
                        provider,
                        target_model,
                        pool_name,
                        status,
                        type(exc).__name__,
                        getattr(exc, "code", None),
                        stream_frame_count,
                        stream_bytes,
                        (time.monotonic() - stream_write_start) * 1000,
                        bool(tools),
                        body.get("tool_choice") if body else None,
                        _pool_failure_summary(exc),
                        exc_info=True,
                    )
                    try:
                        # Once the 200/SSE response is committed, an OpenAI
                        # ``error`` event is technically valid but OMP renders
                        # it as the opaque banner ``Provider returned an
                        # in-band ... stream error`` and discards the useful
                        # request/provider details. Emit the sanitized error
                        # as ordinary assistant text for every post-commit
                        # failure, then close normally. This preserves the
                        # actionable message for OMP and other conversational
                        # clients while the access log retains structured
                        # error fields and the route is still quarantined.
                        if approval_required:
                            client_message = _approval_stream_message(exc, request_id)
                        elif tool_response_failure or stream_loop_failure:
                            client_message = _validation_stream_message(
                                request_id,
                                loop_failure=stream_loop_failure,
                                error=exc,
                                provider=provider,
                                model=target_model,
                            )
                        else:
                            client_message = stream_error_message
                        error_chunk = format_openai_chunk(
                            client_message,
                            model="tusker-gateway",
                        )
                        if request.headers.get("X-Tusker-Tool-Qualification"):
                            error_chunk["x_tusker_stream_error"] = (
                                stream_error_code or "stream_error"
                            )
                        # vLLM/OpenRouter shape: top-level `error` object so the
                        # OpenAI SDK raises APIError instead of absorbing the
                        # failure into a successful assistant turn. Only
                        # ProviderStreamClosedError gets this shape; the other
                        # branches (approval, tool contract, generic
                        # provider_error) are already classified by their
                        # x_tusker_stream_error field or surface via the
                        # post-final-error frame.
                        if isinstance(exc, ProviderStreamClosedError):
                            error_chunk["error"] = {
                                "message": client_message,
                                "type": "upstream_stream_error",
                                "code": stream_error_code or "stream_closed_prematurely",
                            }
                        await resp.write(sse_frame(error_chunk))
                        await resp.write(
                            sse_frame(
                                format_openai_chunk(
                                    finish_reason="stop",
                                    model="tusker-gateway",
                                )
                            )
                        )
                        await resp.write(sse_done())
                    except (ConnectionResetError, ConnectionError, BrokenPipeError):
                        stream_ok = False
                    if budget_recorded and budget is not None and api_key and body is not None:
                        await asyncio.to_thread(budget.refund, api_key, pool_name, budget_charged)
                        budget_recorded = False
                else:
                    # Best-effort: if the client is gone, [DONE] write will
                    # raise — swallow so we still record metrics.
                    try:
                        await resp.write(sse_done())
                    except (ConnectionResetError, ConnectionError, BrokenPipeError):
                        stream_ok = False
                    if settlement is not None and settlement.pending:
                        # The stream completed cleanly: this is the first
                        # moment the attempt's outcome is known, so the
                        # breaker learns the route is healthy only now.
                        settlement.settle_success()
                finally:
                    # A rejection consumes the pending capture itself; anything
                    # still pending belongs to a turn that was served, so drop
                    # it instead of pinning prompt bytes until the TTL.
                    take_upstream_request(request_id)
                    if "stream_result" in locals():
                        await _close_async_iterator(stream_result)
                    # Safety net: an early exit (an exception between the
                    # helper and the terminals above, or a path that never
                    # consumed the stream) must not strand an admitted
                    # probe's lease. The explicit terminals already set
                    # ``settled``, so this is a no-op on the normal paths.
                    if settlement is not None and settlement.pending:
                        settlement.settle_cancelled()
                    stop.set()
                    try:
                        await asyncio.wait_for(hb_task, timeout=hb_interval + 1.0)
                    except asyncio.TimeoutError:
                        hb_task.cancel()
                    stream_resp = None
                    stream_stop = None
                    stream_hb_task = None
                status = "ok" if stream_ok else status
                _emit(status)
                return resp

            _emit(status)
            if metrics is not None:
                usage = (result or {}).get("usage") or {} if isinstance(result, dict) else {}
                for direction, key in (
                    ("prompt", "prompt_tokens"),
                    ("completion", "completion_tokens"),
                ):
                    n = int(usage.get(key) or 0)
                    if n:
                        metrics.tokens_total.inc(
                            {
                                "pool": pool_name,
                                "provider": provider,
                                "model": target_model,
                                "direction": direction,
                            },
                            n,
                        )
            return web.json_response(
                result,
                headers=_context_advisory_headers(
                    body, tools, provider, target_model, request_prompt_estimate
                ),
            )
        except (BadRequestError, PayloadTooLargeError) as exc:
            status = exc.code or "bad_request"
            # A client-side rejection is still a recorded failure.  The
            # generic provider path below attributes itself; without the
            # same call here the audit chain held a bare status with no
            # ``failure_class`` for a request that never reached a provider.
            set_access_log_context(
                request,
                failure_class=exc.code or type(exc).__name__,
                error_detail=_pool_failure_summary(exc),
            )
            if stream_resp is not None and stream_stop is not None and stream_hb_task is not None:
                stream_stop.set()
                try:
                    await asyncio.wait_for(stream_hb_task, timeout=stream_hb_interval + 1.0)
                except asyncio.TimeoutError:
                    stream_hb_task.cancel()
                try:
                    # The 200/SSE response is already committed, so this is
                    # not a client-facing 400 any more. An OpenAI ``error``
                    # event is rendered by OMP as the opaque banner
                    # ``Provider returned an in-band ... stream error`` and
                    # the message is discarded (2026-10-27
                    # rid req_b673132700f2562e: the banner hid a plain
                    # "no eligible candidate"). Emit the sanitized detail as
                    # ordinary assistant text, matching every other
                    # post-commit failure.
                    message, stream_error_code = _public_stream_error(
                        exc,
                        request_id=request_id,
                        provider=provider,
                        model=target_model,
                    )
                    # Keep the failure visible to the audit log and the access
                    # log: the 2026-10-27 incident was only diagnosable from
                    # ``error_detail`` because this path recorded nothing.
                    request["_stream_error"] = status
                    request["_stream_error_code"] = stream_error_code or status
                    if request.headers.get("X-Tusker-Tool-Qualification"):
                        error_chunk = format_openai_chunk(
                            message,
                            model="tusker-gateway",
                        )
                        error_chunk["x_tusker_stream_error"] = (
                            stream_error_code or status
                        )
                    else:
                        error_chunk = format_openai_chunk(message, model="tusker-gateway")
                    await stream_resp.write(sse_frame(error_chunk))
                    await stream_resp.write(
                        sse_frame(
                            format_openai_chunk(
                                finish_reason="stop",
                                model="tusker-gateway",
                            )
                        )
                    )
                    await stream_resp.write(sse_done())
                except (ConnectionResetError, ConnectionError, BrokenPipeError):
                    pass
                _emit(status)
                return stream_resp
            _emit(status)
            return web.json_response(
                openai_error(exc.message, code=exc.code, error_type=exc.error_type),
                status=exc.status,
                headers=getattr(exc, "headers", None),
            )
        except Exception as exc:
            logger.warning(
                "chat request failed rid=%s summary=%s",
                request_id,
                _pool_failure_summary(exc),
            )
            set_access_log_context(
                request,
                failure_class=str(getattr(exc, "code", None) or type(exc).__name__),
                error_detail=_pool_failure_summary(exc),
            )
            status = "provider_unavailable"
            if stream_resp is not None and stream_stop is not None and stream_hb_task is not None:
                stream_error_message, stream_error_code = _public_stream_error(
                    exc,
                    request_id=request_id,
                    provider=provider,
                    model=target_model,
                )
                if isinstance(exc, HighImpactApprovalRequiredError):
                    status = "approval_required"
                    stream_error_message = _approval_stream_message(exc, request_id)
                    stream_error_code = "approval_required"
                elif isinstance(exc, (ProviderStreamLoopError, InvalidToolCallArgumentsError,
                                      MalformedToolCallError, RequiredToolCallError,
                                      ToolCallContractError, UnusableToolResponseError)):
                    status = "stream_validation_error"
                    stream_error_message = _validation_stream_message(
                        request_id,
                        loop_failure=isinstance(exc, ProviderStreamLoopError),
                        error=exc,
                        provider=provider,
                        model=target_model,
                    )
                    stream_error_code = "stream_validation_error"
                request["_stream_error"] = status
                request["_stream_error_code"] = stream_error_code
                request["_stream_error_detail"] = stream_error_message
                stream_stop.set()
                try:
                    await asyncio.wait_for(stream_hb_task, timeout=stream_hb_interval + 1.0)
                except asyncio.TimeoutError:
                    stream_hb_task.cancel()
                try:
                    # The response is already committed. An OpenAI error
                    # event is rendered by OMP as an opaque in-band banner,
                    # so return the sanitized details as assistant text.
                    if isinstance(exc, HighImpactApprovalRequiredError):
                        client_message = _approval_stream_message(exc, request_id)
                    elif isinstance(exc, (ProviderStreamLoopError, InvalidToolCallArgumentsError,
                                          MalformedToolCallError, RequiredToolCallError,
                                          ToolCallContractError, UnusableToolResponseError)):
                        client_message = _validation_stream_message(
                            request_id,
                            loop_failure=isinstance(exc, ProviderStreamLoopError),
                            error=exc,
                            provider=provider,
                            model=target_model,
                        )
                    else:
                        client_message = stream_error_message
                    error_chunk = format_openai_chunk(
                        client_message,
                        model="tusker-gateway",
                    )
                    if request.headers.get("X-Tusker-Tool-Qualification"):
                        error_chunk["x_tusker_stream_error"] = (
                            stream_error_code or "stream_error"
                        )
                    await stream_resp.write(sse_frame(error_chunk))
                    await stream_resp.write(
                        sse_frame(
                            format_openai_chunk(
                                finish_reason="stop",
                                model="tusker-gateway",
                            )
                        )
                    )
                    await stream_resp.write(sse_done())
                except (ConnectionResetError, ConnectionError, BrokenPipeError):
                    pass
                _emit(status)
                return stream_resp
            _emit(status)
            if budget_recorded and budget is not None and api_key and body is not None:
                await asyncio.to_thread(budget.refund, api_key, pool_name, budget_charged)
            return _public_provider_failure_response(
                exc,
                route_kind="direct" if pool_name == "passthrough" else "pool",
                request_id=request_id,
            )


async def responses_handler(request: web.Request) -> web.Response | web.StreamResponse:
    tracer: Tracer | None = request.app.get("tracer")
    span_cm = (
        tracer.span(
            "responses",
            attributes={"http.method": request.method, "http.path": "/v1/responses"},
        )
        if tracer is not None and tracer.enabled
        else _noop_cm()
    )
    with span_cm:
        return await _responses_handler_impl(request)


async def _responses_handler_impl(request: web.Request) -> web.Response | web.StreamResponse:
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

    async def _write_stream_failure(message: str, code: str) -> None:
        if stream_resp is None:
            return
        await _stop_stream_heartbeat()
        try:
            await stream_resp.write(
                _responses_sse_frame(
                    "response.failed",
                    {
                        "response": {
                            "object": "response",
                            "model": str(body.get("model") or "tusker-gateway") if isinstance(body, dict) else "tusker-gateway",
                            "status": "failed",
                        },
                        "error": {"code": code, "message": message},
                    },
                )
            )
        except (ConnectionResetError, ConnectionError, BrokenPipeError):
            pass
    budget_recorded = False
    budget_charged = 0
    budget_units = 0
    budget_pool = "passthrough"
    api_key = _resolve_api_key(request)
    try:
        body = await _json_request_body(request)
        logger.info(
            "responses request model=%s", body.get("model") if isinstance(body, dict) else None
        )
        if not isinstance(body, dict):
            raise BadRequestError("Request body must be a JSON object", code="invalid_request")
        messages = _responses_input_to_messages(body.get("input"))
        if body.get("instructions") is not None:
            messages.insert(
                0,
                {
                    "role": "system",
                    "content": _responses_instructions_to_chat(body["instructions"]),
                },
            )

        # Carry Responses request fields through the canonical Chat API
        # without forwarding the fields already translated above.
        chat_body = {
            key: value
            for key, value in body.items()
            if key not in {"input", "instructions", "tools", "tool_choice", "model", "stream"}
        }
        chat_body.update(
            {
                "model": body.get("model"),
                "messages": messages,
                "stream": bool(body.get("stream", False)),
            }
        )
        if "max_output_tokens" in body:
            if "max_tokens" not in chat_body:
                chat_body["max_tokens"] = body["max_output_tokens"]
            # This is the Responses spelling. Once translated, do not send
            # both names to a Chat Completions provider; several reject the
            # Responses-only field instead of ignoring it.
            chat_body.pop("max_output_tokens", None)
        if "tools" in body:
            chat_body["tools"] = _responses_tools_to_chat(body["tools"])
        if "tool_choice" in body:
            chat_body["tool_choice"] = _responses_tool_choice_to_chat(body["tool_choice"])
        chat_body = _validate_chat_body(chat_body)
        config = request.app["config"]
        pool_name = _pool_name(chat_body) or "passthrough"
        budget_pool = pool_name
        budget_units = _estimated_tokens(chat_body["messages"])
        preflight_error = await _media_preflight(
            request,
            chat_body,
            budget_units=budget_units,
            budget_pool=pool_name,
        )
        if preflight_error is not None:
            return preflight_error
        chat_body = _validate_chat_body(chat_body)
        # Reuse this for both dispatch and advisory headers instead of
        # serializing the whole conversation twice at response time.
        responses_prompt_estimate = estimate_prompt_tokens(
            chat_body.get("messages"),
            chat_body.get("tools") if isinstance(chat_body.get("tools"), list) else None,
        )
        pool_name = _pool_name(chat_body) or "passthrough"
        budget_pool = pool_name
        budget_units = _estimated_tokens(chat_body["messages"])
        conversation_id = _request_conversation_id(
            request,
            {**body, "messages": messages},
            _resolve_api_key(request),
        )
        from tusker_gateway.native_question import set_conversation_context
        set_conversation_context(conversation_id)
        from tusker_gateway.provider_usage import caller_fingerprint_for, session_fingerprint_for
        caller_fingerprint = caller_fingerprint_for(_resolve_api_key(request))
        request["_conversation_id"] = conversation_id
        request["_caller_fingerprint"] = caller_fingerprint
        set_access_log_context(
            request,
            pool=pool_name,
            session_fingerprint=session_fingerprint_for(conversation_id),
        )
        client = PassthroughClient(
            config,
            request.app.get("quality_db") or QualityDB(config["quality_db_path"]),
            request.app["http_session"],
            catalog_registry=request.app.get("catalog_registry"),
            credential_rotators=request.app.get("credential_rotators"),
            conversation_id=conversation_id,
            caller_fingerprint=caller_fingerprint,
        )
        cache: ResponseCache | None = request.app.get("cache")
        sem_cache = request.app.get("semantic_cache")
        breaker: CircuitBreaker | None = request.app.get("breaker")
        cache_key: str | None = None
        cacheable = not chat_body.get("stream") and not chat_body.get("tools")
        bypass_cache = request.headers.get("X-Tusker-Cache", "").strip().lower() == "bypass"
        if cache is not None and cacheable and not bypass_cache:
            cache_key = make_cache_key(
                pool_name=pool_name,
                model=chat_body.get("model"),
                messages=chat_body["messages"],
                tools=None,
                extra_body=_build_extra_body(chat_body),
                caller_scope=make_caller_scope(api_key),
            )
            hit = await asyncio.to_thread(cache.get, cache_key)
            if hit is not None and not response_contains_tool_calls(hit):
                budget = request.app.get("budget")
                if budget is not None and api_key:
                    await asyncio.to_thread(budget.record, api_key, pool_name, budget_units)
                set_access_log_context(
                    request,
                    provider="cache",
                    model=str(chat_body.get("model") or ""),
                    cache_status="hit",
                )
                _tok = request.app.get("redaction_tokenizer")
                if _tok is not None and isinstance(hit, dict):
                    from tusker_gateway.redaction import restore_response
                    hit = restore_response(hit, _tok)
                return web.json_response(
                    _chat_result_to_responses(hit, body.get("model") or config["model_name"])
                )
            set_access_log_context(request, cache_status="miss")

        semantic_scope: str | None = None
        semantic_embedding: list[float] | None = None
        semantic_target: tuple[str, str] | None = None
        if sem_cache is not None and sem_cache.enabled and cacheable and not bypass_cache:
            pool_config = config.get("pools", {}).get(pool_name)
            reason = _semantic_cache_bypass_reason(
                chat_body,
                pool_name=pool_name,
                api_key=api_key,
                sem_cache=sem_cache,
                zdr_pool=bool(getattr(pool_config, "zdr", False)),
            )
            if reason is None:
                semantic_target = await asyncio.to_thread(
                    _select_cache_route_target,
                    config,
                    chat_body,
                    request,
                    breaker,
                )
            if semantic_target is not None:
                semantic_scope = make_semantic_scope(
                    caller_scope=make_caller_scope(api_key),
                    pool_name=pool_name,
                    requested_model=chat_body.get("model"),
                    provider=semantic_target[0],
                    target_model=semantic_target[1],
                    extra_body=_build_extra_body(chat_body),
                )
                semantic_embedding = await sem_cache.embed_messages(chat_body["messages"])
                sem_hit = (
                    await sem_cache.query(
                        chat_body["messages"],
                        scope=semantic_scope,
                        embedding=semantic_embedding,
                    )
                    if semantic_embedding is not None
                    else None
                )
                if sem_hit is not None and not response_contains_tool_calls(sem_hit):
                    budget = request.app.get("budget")
                    if budget is not None and api_key:
                        await asyncio.to_thread(budget.record, api_key, pool_name, budget_units)
                    set_access_log_context(
                        request,
                        provider="semantic_cache",
                        model=str(chat_body.get("model") or ""),
                        cache_status="hit",
                    )
                    _tok = request.app.get("redaction_tokenizer")
                    if _tok is not None and isinstance(sem_hit, dict):
                        from tusker_gateway.redaction import restore_response
                        sem_hit = restore_response(sem_hit, _tok)
                    return web.json_response(
                        _chat_result_to_responses(
                            sem_hit, body.get("model") or config["model_name"]
                        )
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
                name="responses-sse-heartbeat",
            )
            response_id = f"resp_{uuid.uuid4().hex}"
            await stream_resp.write(
                _responses_sse_frame(
                    "response.created",
                    {
                        "response": {
                            "id": response_id,
                            "object": "response",
                            "created_at": int(time.time()),
                            "model": body.get("model") or config["model_name"],
                            "output": [],
                            "status": "in_progress",
                        }
                    },
                )
            )
            await asyncio.sleep(0)

        settlement_box: list[_BreakerSettlement] = []
        provider, target_model, result = await _call_with_pool_fallback(
            config,
            chat_body,
            client,
            tools=chat_body.get("tools"),
            breaker=breaker,
            request=request,
            metrics_registry=request.app.get("metrics"),
            initial_selection=semantic_target,
            request_id=request.get("_request_id"),
            conversation_id=conversation_id,
            settlement_out=settlement_box if body.get("stream") else None,
        )
        settlement = settlement_box[0] if settlement_box else None

        # Mirror the chat handler: cache entries must carry the client-facing
        # model so cross-endpoint hits never leak the concrete upstream id.
        responses_alias = _client_facing_model_alias(body.get("model"))
        if responses_alias is not None and isinstance(result, dict):
            result["model"] = responses_alias
        set_access_log_context(
            request,
            provider=provider,
            model=target_model,
            pool=pool_name,
        )
        budget = request.app.get("budget")
        if budget is not None and api_key:
            if isinstance(result, dict):
                usage = result.get("usage") or {}
                charged = int(usage.get("total_tokens") or budget_units)
            else:
                charged = budget_units
            await asyncio.to_thread(budget.record, api_key, pool_name, charged)
            budget_recorded = True
            budget_charged = charged
        if body.get("stream"):
            from tusker_gateway.tool_formats import normalize_response_tool_calls

            if isinstance(result, dict):
                result = normalize_response_tool_calls(
                    result,
                    source=f"responses/{body.get('model') or config['model_name']}",
                    allowed_tool_names=tool_names(chat_body.get("tools")),
                )
                response_stream = _responses_stream_from_chat(
                    None,
                    model=body.get("model") or config["model_name"],
                    complete_result=result,
                    response_id=response_id,
                    emit_created=False,
                    redaction_tokenizer=request.app.get("redaction_tokenizer"),
                )
            else:
                raw_stream = result.iterator if isinstance(result, _PreparedStream) else result
                if not hasattr(raw_stream, "__aiter__"):
                    raise BadRequestError(
                        "streaming Responses output is unavailable from the provider",
                        code="unsupported_streaming",
                    )
                response_stream = _responses_stream_from_chat(
                    raw_stream,
                    model=body.get("model") or config["model_name"],
                    response_id=response_id,
                    emit_created=False,
                    redaction_tokenizer=request.app.get("redaction_tokenizer"),
                )

            try:
                async for chunk in response_stream:
                    await stream_resp.write(chunk)
                if settlement is not None and settlement.pending:
                    settlement.settle_success()
            except (ConnectionResetError, ConnectionError, BrokenPipeError):
                logger.info("responses stream client disconnected")
                request["_stream_error"] = "client_disconnected"
                if settlement is not None and settlement.pending:
                    settlement.settle_cancelled()
                if budget_recorded and budget is not None and api_key:
                    await asyncio.to_thread(budget.refund, api_key, pool_name, budget_charged)
            except asyncio.CancelledError:
                request["_stream_error"] = "stream_cancelled"
                if settlement is not None and settlement.pending:
                    settlement.settle_cancelled()
                if budget_recorded and budget is not None and api_key:
                    await asyncio.to_thread(budget.refund, api_key, pool_name, budget_charged)
                    budget_recorded = False
                raise
            except Exception as stream_exc:
                logger.warning("responses stream pump failed", exc_info=True)
                request["_stream_error"] = "upstream_stream_error"
                if settlement is not None and settlement.pending:
                    settlement.settle_failure(
                        cooldown_secs=_cooldown_for_exc(stream_exc)
                    )
                if budget_recorded and budget is not None and api_key:
                    await asyncio.to_thread(budget.refund, api_key, pool_name, budget_charged)
            finally:
                # Safety net: any path that leaves the stream unconsumed must
                # not strand an admitted probe's lease.
                if settlement is not None and settlement.pending:
                    settlement.settle_cancelled()
                await _close_async_iterator(response_stream)
                await _stop_stream_heartbeat()
            return stream_resp
        if isinstance(result, dict):
            from tusker_gateway.tool_formats import normalize_response_tool_calls

            result = normalize_response_tool_calls(
                result,
                source=f"responses/{body.get('model') or config['model_name']}",
                allowed_tool_names=tool_names(chat_body.get("tools")),
            )
            if (
                cache is not None
                and cache_key is not None
                and not response_contains_tool_calls(result)
            ):
                await asyncio.to_thread(cache.put, cache_key, result)
            if (
                sem_cache is not None
                and semantic_scope is not None
                and semantic_embedding is not None
                and not response_contains_tool_calls(result)
            ):
                store_scope = make_semantic_scope(
                    caller_scope=make_caller_scope(api_key),
                    pool_name=pool_name,
                    requested_model=chat_body.get("model"),
                    provider=provider,
                    target_model=target_model,
                    extra_body=_build_extra_body(chat_body),
                )
                await sem_cache.store(
                    chat_body["messages"],
                    result,
                    scope=store_scope,
                    embedding=semantic_embedding,
                )
            # Restore tokenized secrets for the client (caches kept tokenized form).
            _tokenizer = request.app.get("redaction_tokenizer")
            if _tokenizer is not None:
                from tusker_gateway.redaction import restore_response
                result = restore_response(result, _tokenizer)
            return web.json_response(
                _chat_result_to_responses(
                    result,
                    body.get("model") or config["model_name"],
                ),
                headers=_context_advisory_headers(
                    chat_body, chat_body.get("tools"), provider, target_model, responses_prompt_estimate
                ),
            )
        # This compatibility endpoint has no lossless JSON representation for
        # a Chat SSE iterator. Fail explicitly rather than returning an empty
        # successful response that discards model output.
        raise BadRequestError(
            "streaming Responses output is not supported by this compatibility endpoint",
            code="unsupported_streaming",
        )
    except (BadRequestError, PayloadTooLargeError) as exc:
        # Same attribution as the chat handler: a client-side rejection must
        # say why in the audit chain instead of leaving a bare status.
        set_access_log_context(
            request,
            failure_class=exc.code or type(exc).__name__,
            error_detail=_pool_failure_summary(exc),
        )
        if stream_resp is not None:
            await _write_stream_failure(exc.message, exc.code)
            return stream_resp
        return web.json_response(
            openai_error(exc.message, code=exc.code, error_type=exc.error_type),
            status=exc.status,
            headers=getattr(exc, "headers", None),
        )
    except Exception as exc:
        logger.warning(
            "responses request failed summary=%s",
            _pool_failure_summary(exc),
        )
        set_access_log_context(
            request,
            failure_class=str(getattr(exc, "code", None) or type(exc).__name__),
            error_detail=_pool_failure_summary(exc),
        )
        if budget_recorded:
            budget = request.app.get("budget")
            if budget is not None and api_key:
                await asyncio.to_thread(budget.refund, api_key, budget_pool, budget_charged)
        if stream_resp is not None:
            await _write_stream_failure(str(exc), "provider_error")
            return stream_resp
        return _public_provider_failure_response(
            exc,
            request_id=str(request.get("_request_id") or ""),
        )


class _NoOpCM:
    """Null context manager that yields None — used when tracing is disabled."""

    def __enter__(self):
        return None

    def __exit__(self, *args):
        return False


def _noop_cm():
    return _NoOpCM()


def _redact_media_body(request: web.Request, body: dict[str, Any]) -> dict[str, Any]:
    """Seal every string in a media/embed/rerank body via the gateway tokenizer.

    Image/video/embed/rerank requests do not run the chat-style guard
    pipeline; instead we walk every string leaf and seal detected secrets.
    The response path calls ``restore_response`` to decrypt tokens for the
    client. Returns the original body when the tokenizer is None.
    """
    tok = request.app.get("redaction_tokenizer")
    if tok is None:
        return body
    from tusker_gateway.guardrails import redact_body_strings
    return redact_body_strings(body, tok)


def _restore_media_response(request: web.Request, result: Any) -> Any:
    """Restore sealed tokens in a media/embed/rerank response body."""
    if result is None:
        return result
    tok = request.app.get("redaction_tokenizer")
    if tok is None:
        return result
    from tusker_gateway.redaction import restore_response
    return restore_response(result, tok)


async def _media_preflight(
    request: web.Request,
    body: dict[str, Any],
    *,
    budget_units: int,
    budget_pool: str = "media",
) -> web.Response | None:
    """Apply the shared auth-key controls before expensive media calls."""
    api_key = _resolve_api_key(request)
    ratelimit: RateLimiter | None = request.app.get("ratelimit")
    if ratelimit is not None and api_key:
        try:
            decision = await asyncio.to_thread(ratelimit.check, api_key)
        except StorageUnavailableError:
            return web.json_response(
                openai_error(
                    "Gateway state storage is temporarily unavailable",
                    code="state_store_unavailable",
                    error_type="server_error",
                ),
                status=503,
                headers={"Retry-After": "2"},
            )
        if not decision.allowed:
            # Attribute the rejection in the audit chain, mirroring the chat
            # path: a pre-dispatch 429 must say why it was refused.
            set_access_log_context(
                request,
                failure_class="ratelimit_blocked",
                error_detail=decision.reason or "rate limit exceeded",
            )
            return web.json_response(
                openai_error(
                    decision.reason or "rate limit exceeded",
                    code="rate_limit_error",
                    error_type="rate_limit_error",
                ),
                status=429,
                headers={
                    "Retry-After": str(int(decision.retry_after) + 1),
                    "X-Tusker-RateLimit-Reason": decision.reason or "rate limit exceeded",
                },
            )

    budget: BudgetTracker | None = request.app.get("budget")
    if budget is not None and api_key:
        try:
            decision = await asyncio.to_thread(budget.check, api_key, budget_pool, budget_units)
        except StorageUnavailableError:
            return web.json_response(
                openai_error(
                    "Gateway state storage is temporarily unavailable",
                    code="state_store_unavailable",
                    error_type="server_error",
                ),
                status=503,
                headers={"Retry-After": "2"},
            )
        if not decision.allowed:
            # Attribute the rejection in the audit chain, mirroring the chat
            # path: a pre-dispatch 429 must say why it was refused.
            set_access_log_context(
                request,
                failure_class="budget_blocked",
                error_detail=decision.reason or "budget exceeded",
            )
            return web.json_response(
                openai_error(
                    decision.reason or "budget exceeded",
                    code="budget_exceeded",
                    error_type="rate_limit_error",
                ),
                status=429,
                headers={"X-Tusker-Budget-Reason": decision.reason or "budget exceeded"},
            )

    guard_pipeline = request.app.get("guard_pipeline")
    if guard_pipeline is not None:
        guard_result = await run_guard_pipeline(guard_pipeline, body, request=request)
        if not guard_result.allowed:
            return web.json_response(
                openai_error(
                    guard_result.message or "request blocked by guardrail",
                    code="guardrail_blocked",
                    error_type="invalid_request_error",
                ),
                status=400,
            )
        if guard_result.modified_body is not None and guard_result.modified_body is not body:
            body.clear()
            body.update(guard_result.modified_body)
    authorize_request_body(request, body)
    return None


async def _record_media_budget(
    request: web.Request,
    *,
    budget_units: int,
    budget_pool: str = "media",
) -> None:
    budget: BudgetTracker | None = request.app.get("budget")
    api_key = _resolve_api_key(request)
    if budget is not None and api_key:
        await asyncio.to_thread(budget.record, api_key, budget_pool, budget_units)


def _record_media_capabilities(
    request: web.Request,
    *,
    provider: str,
    model: str,
    capabilities: tuple[str, ...],
    started: float,
) -> None:
    """Promote capabilities after a successful real media request.

    This records only the route, result class, status, and latency. The
    request body, response body, credentials, and generated media are never
    written to the capability database.
    """
    capability_db = request.app.get("model_capabilities")
    if capability_db is None:
        return
    normalized_provider = str(provider).strip().lower().replace("_", "-")
    normalized_model = str(model).strip()
    if "::" in normalized_model:
        pinned_provider, _, upstream_model = normalized_model.partition("::")
        if pinned_provider.strip().lower().replace("_", "-") == normalized_provider:
            normalized_model = upstream_model.strip()
    elif normalized_provider == "openrouter" and normalized_model.lower().startswith("openrouter/"):
        normalized_model = normalized_model.split("/", 1)[1]
    if not normalized_provider or not normalized_model:
        return
    latency_ms = round((time.monotonic() - started) * 1000, 1)
    try:
        for capability in capabilities:
            capability_db.record(
                provider=normalized_provider,
                model=normalized_model,
                capability=capability,
                status="passed",
                source="live_request",
                probe_version=MODEL_CAPABILITY_PROBE_VERSION,
                http_status=200,
                latency_ms=latency_ms,
            )
    except Exception:  # pragma: no cover - diagnostics must not break media
        logger.debug("could not persist successful media capability", exc_info=True)


async def images_handler(request: web.Request) -> web.Response:
    """POST /v1/images/generations, /v1/images/edits, /v1/images/variations.

    Image generation endpoint for OpenAI GPT Image models and other providers.
    Delegates to the ImageGenerationHandler for routing and processing.
    """
    set_access_log_context(request, pool="media")
    try:
        started = time.monotonic()
        body = await _json_request_body(request)
        budget_units = 4096
        blocked = await _media_preflight(request, body, budget_units=budget_units)
        if blocked is not None:
            return blocked
        body = _redact_media_body(request, body)
        model = body.get("model", "gpt-image-2")

        image_handler = request.app.get("image_handler")
        if image_handler is None:
            return web.json_response(
                openai_error(
                    "image handler not initialised", code="internal_error", error_type="internal"
                ),
                status=503,
            )

        provider = image_handler.get_provider_for_image_request(model, request.path)
        set_access_log_context(request, pool="media", provider=provider, model=model)
        config = request.app["config"]
        provider_keys = config.get("provider_api_keys", {})
        api_key = provider_keys.get(provider)

        codex_rotator = request.app.get("codex_rotator")
        result = await image_handler.handle_request(
            model=model,
            path=request.path,
            body=body,
            api_key=api_key,
            codex_rotator=codex_rotator,
        )
        image_capability = {
            "/v1/images/edits": "image_edits",
            "/v1/images/variations": "image_variations",
        }.get(request.path, "image_generations")
        _record_media_capabilities(
            request,
            provider=provider,
            model=model,
            capabilities=("output_image", image_capability),
            started=started,
        )
        await _record_media_budget(request, budget_units=budget_units)
        result = _restore_media_response(request, result)
        return web.json_response(result)

    except GatewayError as exc:
        logger.warning("Image generation request failed: %s", exc)
        set_access_log_context(
            request,
            failure_class=exc.code or "provider_error",
            error_detail=exc.message,
        )
        return web.json_response(
            openai_error(exc.message, code=exc.code, error_type=exc.error_type),
            status=_media_error_status(exc),
        )
    except Exception as exc:
        logger.exception("Unexpected image generation failure")
        return web.json_response(
            openai_error(
                "Upstream image generation failed; retry shortly or contact "
                "the gateway operator with the request_id for triage.",
                code="image_generation_error",
                error_type="provider_error",
            ),
            status=502,
        )


async def tts_handler(request: web.Request) -> web.Response:
    """POST /v1/audio/speech and return upstream-generated binary audio."""
    set_access_log_context(request, pool="media")
    try:
        started = time.monotonic()
        body = await _json_request_body(request)
        budget_units = 4096
        blocked = await _media_preflight(request, body, budget_units=budget_units)
        if blocked is not None:
            return blocked
        tts = request.app.get("tts_handler")
        if tts is None:
            return web.json_response(
                openai_error(
                    "tts handler not initialised", code="internal_error", error_type="internal"
                ),
                status=503,
            )
        config = request.app["config"]
        model = body.get("model", "tts-1")
        provider_keys = config.get("provider_api_keys", {})
        provider = tts.get_provider_for_tts_request(model)
        set_access_log_context(request, pool="media", provider=provider, model=model)
        api_key = provider_keys.get(provider)
        audio_bytes, content_type = await tts.handle_request(
            model=model,
            body=body,
            api_key=api_key,
        )
        _record_media_capabilities(
            request,
            provider=provider,
            model=model,
            capabilities=("output_audio", "tts_speech"),
            started=started,
        )
        await _record_media_budget(request, budget_units=budget_units)
        return web.Response(body=audio_bytes, content_type=content_type)
    except GatewayError as exc:
        logger.warning("TTS request failed: %s", exc)
        set_access_log_context(
            request,
            failure_class=exc.code or "provider_error",
            error_detail=exc.message,
        )
        return web.json_response(
            openai_error(exc.message, code=exc.code, error_type=exc.error_type),
            status=_media_error_status(exc),
        )
    except Exception as exc:
        logger.warning("TTS request failed: %s", exc)
        return web.json_response(
            openai_error(
                "Upstream text-to-speech failed; retry shortly or contact the "
                "gateway operator with the request_id for triage.",
                code="tts_error",
                error_type="provider_error",
            ),
            status=502,
        )


async def transcription_handler(request: web.Request) -> web.Response:
    """POST /v1/audio/transcriptions — OpenAI-compatible speech-to-text.

    Accepts multipart/form-data with a required ``file`` and ``model`` plus the
    optional ``language``, ``prompt``, ``response_format`` and ``temperature``
    fields, and returns the upstream transcript JSON (``{"text": ...}``).
    """
    set_access_log_context(request, pool="media")
    try:
        started = time.monotonic()
        form = await request.post()
        file_field = form.get("file")
        if file_field is None or not hasattr(file_field, "file"):
            return web.json_response(
                openai_error(
                    "multipart field 'file' is required",
                    code="invalid_request",
                    error_type="invalid_request_error",
                ),
                status=400,
            )
        model = str(form.get("model") or "whisper-1").strip()
        body: dict[str, Any] = {"model": model}
        for key in ("language", "prompt", "response_format", "temperature"):
            value = form.get(key)
            if value is not None:
                body[key] = value
        budget_units = 4096
        blocked = await _media_preflight(request, body, budget_units=budget_units)
        if blocked is not None:
            return blocked
        stt = request.app.get("stt_handler")
        if stt is None:
            return web.json_response(
                openai_error(
                    "transcription handler not initialised",
                    code="internal_error",
                    error_type="internal",
                ),
                status=503,
            )
        provider = stt.get_provider_for_stt_request(model)
        set_access_log_context(request, pool="media", provider=provider, model=model)
        api_key = request.app["config"].get("provider_api_keys", {}).get(provider)
        audio_bytes = file_field.file.read(stt.MAX_STT_AUDIO_BYTES + 1)
        result = await stt.handle_request(
            model=model,
            form_fields={key: value for key, value in body.items() if key != "model"},
            audio_bytes=audio_bytes,
            filename=getattr(file_field, "filename", None) or "audio.wav",
            content_type=getattr(file_field, "content_type", None)
            or "application/octet-stream",
            api_key=api_key,
        )
        _record_media_capabilities(
            request,
            provider=provider,
            model=model,
            capabilities=("input_audio", "speech_transcription"),
            started=started,
        )
        await _record_media_budget(request, budget_units=budget_units)
        return web.json_response(result)
    except GatewayError as exc:
        logger.warning("transcription request failed: %s", exc)
        set_access_log_context(
            request,
            failure_class=exc.code or "provider_error",
            error_detail=exc.message,
        )
        return web.json_response(
            openai_error(exc.message, code=exc.code, error_type=exc.error_type),
            status=_media_error_status(exc),
        )
    except Exception as exc:
        logger.warning("transcription request failed: %s", exc)
        return web.json_response(
            openai_error(
                "Upstream speech-to-text failed; retry shortly or contact the "
                "gateway operator with the request_id for triage.",
                code="transcription_error",
                error_type="provider_error",
            ),
            status=502,
        )


async def video_handler(request: web.Request) -> web.Response:
    """POST /v1/videos.

    Video generation endpoint. Returns a JSON job object. When wait=true
    (default) the gateway polls the upstream until the job completes and
    includes the rendered MP4 as base64 under b64_json. Set wait=false to
    get the initial job object immediately.
    """
    set_access_log_context(request, pool="media")
    try:
        started = time.monotonic()
        body = await _json_request_body(request)
        budget_units = 32768
        blocked = await _media_preflight(request, body, budget_units=budget_units)
        if blocked is not None:
            return blocked
        body = _redact_media_body(request, body)
        model = body.get("model", "sora-2")
        wait = _truthy(request.query.get("wait", "true"))
        video = request.app.get("video_handler")
        if video is None:
            return web.json_response(
                openai_error(
                    "video handler not initialised", code="internal_error", error_type="internal"
                ),
                status=503,
            )
        config = request.app["config"]
        provider_keys = config.get("provider_api_keys", {})
        provider = video.get_provider_for_video_request(model)
        set_access_log_context(request, pool="media", provider=provider, model=model)
        api_key = provider_keys.get(provider)
        result = await video.handle_request(
            model=model,
            body=body,
            api_key=api_key,
            wait=wait,
        )
        _record_media_capabilities(
            request,
            provider=provider,
            model=model,
            capabilities=("video_generations",),
            started=started,
        )
        await _record_media_budget(request, budget_units=budget_units)
        result = _restore_media_response(request, result)
        return web.json_response(result)
    except GatewayError as exc:
        logger.warning("Video request failed: %s", exc)
        set_access_log_context(
            request,
            failure_class=exc.code or "provider_error",
            error_detail=exc.message,
        )
        return web.json_response(
            openai_error(exc.message, code=exc.code, error_type=exc.error_type),
            status=_media_error_status(exc),
        )
    except Exception as exc:
        logger.exception("Unexpected video request failure")
        return web.json_response(
            openai_error(
                "Upstream video generation failed; retry shortly or contact "
                "the gateway operator with the request_id for triage.",
                code="video_error",
                error_type="provider_error",
            ),
            status=502,
        )


async def rerank_handler(request: web.Request) -> web.Response:
    """POST /v1/rerank with provider-aware fallback.

    The public response follows Cohere/Hermes' ``results`` contract even when
    the selected backend returns Voyage's ``data`` shape.  Reranking is kept
    separate from the chat pools: a provider disabled for chat can still be
    used here when its native rerank key and endpoint are configured.
    """
    from tusker_gateway.providers.rerank import RerankHandler

    started = time.monotonic()
    metrics: MetricsRegistry | None = request.app.get("metrics")
    provider = "unknown"
    model = "unknown"
    set_access_log_context(request, pool="rerank")

    def _emit(status_label: str) -> None:
        if metrics is None:
            return
        labels = {"pool": "rerank", "provider": provider, "model": model}
        metrics.requests_total.inc({**labels, "status": status_label})
        metrics.request_duration.observe(time.monotonic() - started, labels)

    try:
        body = await _json_request_body(request)
        if not isinstance(body, dict):
            raise BadRequestError(
                "Request body must be a JSON object",
                code="invalid_request",
            )

        requested_model = body.get("model")
        if isinstance(requested_model, str) and requested_model.strip():
            model = requested_model.strip()
            set_access_log_context(request, model=model)

        reranker = request.app.get("rerank_handler")
        if reranker is None:
            reranker = RerankHandler(request.app["config"])

        parsed = RerankHandler.validate_request(body)
        blocked = await _media_preflight(
            request,
            body,
            budget_units=parsed.budget_units,
            budget_pool="rerank",
        )
        if blocked is not None:
            _emit("blocked")
            return blocked
        # Seal secrets in documents/query before the provider sees them.
        body = _redact_media_body(request, body)
        # Guardrails may rewrite the body. Revalidate after that hook so the
        # provider never receives a shape the preflight did not inspect.
        parsed = RerankHandler.validate_request(body)

        provider, model, result = await reranker.rerank(
            body,
            session=request.app.get("http_session"),
            breaker=request.app.get("breaker"),
        )
        set_access_log_context(
            request,
            pool="rerank",
            provider=provider,
            model=model,
        )
        await _record_media_budget(
            request,
            budget_units=parsed.budget_units,
            budget_pool="rerank",
        )
        _emit("ok")
        result = _restore_media_response(request, result)
        return web.json_response(result)
    except GatewayError as exc:
        _emit(exc.code or "error")
        set_access_log_context(
            request,
            failure_class=exc.code or "provider_error",
            error_detail=exc.message,
        )
        headers: dict[str, str] = {}
        retry_after = getattr(exc, "headers", {}).get("Retry-After")
        if retry_after is not None:
            headers["Retry-After"] = str(retry_after)
        response_kwargs: dict[str, Any] = {"status": _media_error_status(exc)}
        if headers:
            response_kwargs["headers"] = headers
        return web.json_response(
            openai_error(exc.message, code=exc.code, error_type=exc.error_type),
            **response_kwargs,
        )
    except Exception:
        _emit("internal_error")
        logger.exception("Unexpected rerank request failure")
        return web.json_response(
            openai_error(
                "Rerank provider request failed",
                code="provider_error",
                error_type="provider_error",
            ),
            status=502,
        )


async def embeddings_handler(request: web.Request) -> web.Response:
    """POST /v1/embeddings with provider-aware fallback.

    The public response follows OpenAI's embeddings contract even when the
    selected backend returns Voyage or Jina's native shape. Embedding is
    kept separate from the chat pools: a provider disabled for chat can
    still be used here when its native embed key and endpoint are
    configured.
    """
    from tusker_gateway.providers.embed import EmbedHandler

    started = time.monotonic()
    metrics: MetricsRegistry | None = request.app.get("metrics")
    provider = "unknown"
    model = "unknown"
    set_access_log_context(request, pool="embed")

    def _emit(status_label: str) -> None:
        if metrics is None:
            return
        labels = {"pool": "embed", "provider": provider, "model": model}
        metrics.requests_total.inc({**labels, "status": status_label})
        metrics.request_duration.observe(time.monotonic() - started, labels)

    try:
        body = await _json_request_body(request)
        if not isinstance(body, dict):
            raise BadRequestError(
                "Request body must be a JSON object",
                code="invalid_request",
            )

        requested_model = body.get("model")
        if isinstance(requested_model, str) and requested_model.strip():
            model = requested_model.strip()
            set_access_log_context(request, model=model)

        embedder = request.app.get("embed_handler")
        if embedder is None:
            embedder = EmbedHandler(request.app["config"])

        parsed = EmbedHandler.validate_request(body)
        blocked = await _media_preflight(
            request,
            body,
            budget_units=parsed.budget_units,
            budget_pool="embed",
        )
        if blocked is not None:
            _emit("blocked")
            return blocked
        # Seal secrets in input strings before the provider sees them.
        body = _redact_media_body(request, body)
        parsed = EmbedHandler.validate_request(body)

        provider, model, result = await embedder.embed(
            body,
            session=request.app.get("http_session"),
            breaker=request.app.get("breaker"),
            payload_bytes=int(request.get("_tusker_payload_bytes") or 0),
        )
        set_access_log_context(
            request,
            pool="embed",
            provider=provider,
            model=model,
        )
        await _record_media_budget(
            request,
            budget_units=parsed.budget_units,
            budget_pool="embed",
        )
        _emit("ok")
        result = _restore_media_response(request, result)
        return web.json_response(result)
    except GatewayError as exc:
        _emit(exc.code or "error")
        set_access_log_context(
            request,
            failure_class=exc.code or "provider_error",
            error_detail=exc.message,
        )
        headers: dict[str, str] = {}
        retry_after = getattr(exc, "headers", {}).get("Retry-After")
        if retry_after is not None:
            headers["Retry-After"] = str(retry_after)
        response_kwargs: dict[str, Any] = {"status": _media_error_status(exc)}
        if headers:
            response_kwargs["headers"] = headers
        return web.json_response(
            openai_error(exc.message, code=exc.code, error_type=exc.error_type),
            **response_kwargs,
        )
    except Exception:
        _emit("internal_error")
        logger.exception("Unexpected embed request failure")
        return web.json_response(
            openai_error(
                "Embed provider request failed",
                code="provider_error",
                error_type="provider_error",
            ),
            status=502,
        )


def _media_error_status(exc: GatewayError) -> int:
    if exc.code in {
        "bad_request",
        "invalid_request",
        "missing_prompt",
        "unsupported_endpoint",
        "unsupported_model",
        "unsupported_parameter",
        "unsupported_provider",
    }:
        return 400
    if exc.code == "missing_api_key":
        return 503
    if exc.code == "timeout":
        return 504
    if exc.code == "upstream_error":
        return 502
    return exc.status


def _truthy(value: str) -> bool:
    """Parse a query-string bool. False for anything other than 1/true/yes/on."""
    return value.lower() in ("1", "true", "yes", "on")
