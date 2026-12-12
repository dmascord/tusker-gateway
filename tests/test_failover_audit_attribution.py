"""A successful failover must not inherit the failed candidate's fault.

``set_access_log_context`` deliberately ignores ``None`` so a partial update
cannot erase useful context.  The side effect is that once a failed candidate
has written ``failure_class`` / ``error_detail``, no later call can clear
them, and the pool's success path never tried: the audit chain then recorded
a status-200 event stamped with a *different* upstream's failure.  That
misattribution is what made provider-health and the audit chain disagree
(openrouter at 0% success while the audit held no openrouter failure at all).

The same loop refunds an attempt slot on a 429, which also dropped the
``fallback_reason`` that explains why the router moved on.
"""

from __future__ import annotations

from unittest.mock import AsyncMock

import pytest
from aiohttp.test_utils import make_mocked_request

from tusker_gateway.observability import (
    clear_access_log_context,
    get_access_log_context,
    set_access_log_context,
)


def _context(request) -> dict:
    return dict(get_access_log_context(request))


class TestClearAccessLogContext:
    def test_clears_only_the_named_fields(self):
        request = make_mocked_request("POST", "/v1/chat/completions")
        set_access_log_context(
            request,
            provider="alpha",
            model="m1",
            failure_class="rate_limit_exceeded",
            error_detail="upstream 429",
            candidate_attempts=2,
        )

        clear_access_log_context(request, "failure_class", "error_detail")

        context = _context(request)
        assert "failure_class" not in context
        assert "error_detail" not in context
        # Routing context that is still true survives the clear.
        assert context["provider"] == "alpha"
        assert context["model"] == "m1"
        assert context["candidate_attempts"] == 2

    def test_is_a_no_op_when_nothing_was_recorded(self):
        request = make_mocked_request("POST", "/v1/chat/completions")
        clear_access_log_context(request, "failure_class")
        assert _context(request) == {}

    def test_ignores_unknown_field_names(self):
        """Same allowlist discipline as ``set_access_log_context``."""
        request = make_mocked_request("POST", "/v1/chat/completions")
        set_access_log_context(request, provider="alpha", failure_class="x")
        clear_access_log_context(request, "not_a_field", "provider")

        context = _context(request)
        assert "not_a_field" not in context
        # ``provider`` is a known field, so it can be cleared explicitly.
        assert "provider" not in context
        assert context["failure_class"] == "x"

    def test_none_still_cannot_clear_a_field(self):
        """The existing partial-update contract is unchanged."""
        request = make_mocked_request("POST", "/v1/chat/completions")
        set_access_log_context(request, failure_class="provider_error")
        set_access_log_context(request, failure_class=None)

        assert _context(request)["failure_class"] == "provider_error"


def _pool_harness(monkeypatch, first_error: BaseException):
    """Drive ``_call_with_pool_fallback`` with two candidates.

    ``alpha`` fails with *first_error*, ``beta`` answers.  Returns the
    request object so the caller can inspect the access-log context.
    """
    import tusker_gateway.endpoints as endpoints

    class _FakeClient:
        async def chat(self, provider, model, messages, **kwargs):
            if provider == "alpha":
                raise first_error
            return {
                "choices": [{
                    "finish_reason": "stop",
                    "message": {"role": "assistant", "content": "done"},
                }]
            }

    config = {
        "api_keys": ["sk-test"],
        "providers": {},
        "models": {},
        "quality_db_path": "/tmp/x.db",
        "max_tokens": 100,
    }
    body = {
        "model": "pool-a",
        "messages": [{"role": "user", "content": "hi"}],
        "stream": False,
    }

    monkeypatch.setattr(endpoints, "PassthroughClient", _FakeClient, raising=False)
    monkeypatch.setattr(
        endpoints, "_provider_attempt_timeout_secs",
        lambda request, **k: 5.0, raising=False,
    )
    monkeypatch.setattr(
        endpoints, "_prepare_stream_result",
        AsyncMock(return_value={"ok": True}), raising=False,
    )
    monkeypatch.setattr(endpoints, "_build_extra_body", lambda body: {}, raising=False)
    monkeypatch.setattr(
        endpoints, "_candidate_extra_body", lambda *a, **k: {}, raising=False,
    )
    monkeypatch.setattr(
        endpoints, "estimate_prompt_tokens", lambda *a, **k: 10, raising=False,
    )
    monkeypatch.setattr(
        endpoints, "_required_input_modalities",
        lambda messages: frozenset(), raising=False,
    )
    monkeypatch.setattr(endpoints, "_pool_name", lambda body: "pool-a", raising=False)
    monkeypatch.setattr(
        endpoints, "_requires_structured_output",
        lambda body, pool: False, raising=False,
    )
    monkeypatch.setattr(
        endpoints, "tools_include_high_impact", lambda tools: False, raising=False,
    )
    monkeypatch.setattr(
        endpoints, "_max_pool_provider_attempts", lambda: 6, raising=False,
    )

    class _FakePoolManager:
        def __init__(self, config):
            pass

        def fallback_pools(self, pool_name):
            return ()

        def select(self, pool_name, **kwargs):
            excluded = kwargs.get("excluded") or set()
            if ("alpha", "m1") not in excluded:
                return ("alpha", "m1")
            return ("beta", "m2")

    monkeypatch.setattr(endpoints, "PoolManager", _FakePoolManager, raising=False)

    # ``app={}`` (not the default mock) so ``request.app.get("pool_manager")``
    # is None and the harness's ``PoolManager`` is the one under test.
    request = make_mocked_request("POST", "/v1/chat/completions", app={})
    return endpoints, config, body, request


@pytest.mark.asyncio
async def test_successful_failover_drops_the_failed_candidates_fields(monkeypatch):
    """A 200 served by the second candidate carries no first-candidate fault."""
    from tusker_gateway.errors import ProviderError

    endpoints, config, body, request = _pool_harness(
        monkeypatch, ProviderError("alpha down", code="provider_error")
    )

    provider, model, _result = await endpoints._call_with_pool_fallback(
        config, body, endpoints.PassthroughClient(), request=request,
    )

    assert (provider, model) == ("beta", "m2")
    context = _context(request)
    assert "failure_class" not in context, context
    assert "error_detail" not in context, context
    # Why the router moved on is still recorded.
    assert context["fallback_reason"] == "previous_attempt:ProviderError", context


@pytest.mark.asyncio
async def test_rate_limit_refund_does_not_lose_the_fallback_reason(monkeypatch):
    """A refunded 429 slot must not hide that a candidate was already tried."""
    from tusker_gateway.errors import RateLimitError

    endpoints, config, body, request = _pool_harness(
        monkeypatch, RateLimitError("alpha limited", code="rate_limit_exceeded")
    )

    provider, model, _result = await endpoints._call_with_pool_fallback(
        config, body, endpoints.PassthroughClient(), request=request,
    )

    assert (provider, model) == ("beta", "m2")
    context = _context(request)
    assert context["fallback_reason"] == "previous_attempt:RateLimitError", context
    assert "failure_class" not in context, context
    assert "error_detail" not in context, context
