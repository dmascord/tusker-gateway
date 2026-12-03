"""Upstream 4xx verdicts must keep their client error semantics.

A provider rejecting the *request* (bad tool arguments, unsupported
parameter) is a client error, not a provider health failure. Mapping it to
``ProviderError`` produced a 502, charged the candidate as a failure and
cooled the route, so a single bad payload burned the whole pool. By contrast
a quota-shaped 400 (``status=400`` with a usage-limit body) describes the
account and must keep the long provider cooldown.
"""

from __future__ import annotations

import asyncio

import pytest

from tusker_gateway.cooldown import is_request_level_error
from tusker_gateway.errors import ProviderError, ProviderRequestError
from tusker_gateway.passthrough import PassthroughClient


class _Response:
    def __init__(self, status: int, body: str) -> None:
        self.status = status
        self._body = body
        self.headers: dict[str, str] = {}

    async def text(self) -> str:
        return self._body


def _check(status: int, body: str) -> Exception:
    with pytest.raises(Exception) as exc_info:
        asyncio.run(
            PassthroughClient._check_response(
                _Response(status, body),
                provider="example",
                model="m",
            )
        )
    return exc_info.value


def test_request_level_400_becomes_client_error_not_provider_failure():
    """A bad-argument 400 is a 400-class error, not a 502 provider failure."""
    exc = _check(400, '{"error":{"message":"invalid tool call arguments"}}')

    assert isinstance(exc, ProviderRequestError)
    assert exc.status == 400
    assert exc.upstream_status == 400
    assert exc.error_type == "provider_request_error"
    assert is_request_level_error(exc)
    # ProviderRequestError extends ProviderError but represents a client error
    # (status 400), not a provider failure.
    assert exc.status != 502


def test_quota_shaped_400_stays_a_provider_error_with_cooldown():
    """A 400 carrying a quota body must keep the long provider cooldown."""
    exc = _check(
        400,
        '{"error":{"message":"Your token-plan 1-month quota has been exhausted."}}',
    )

    assert isinstance(exc, ProviderError)
    assert not isinstance(exc, ProviderRequestError)
    assert not is_request_level_error(exc)
    assert exc.upstream_status == 400


def test_other_request_level_statuses_are_client_errors():
    """402/413/414/415/422 are request-level too when they carry no quota hint."""
    for status in (402, 413, 414, 415, 422):
        exc = _check(status, "{}")
        assert isinstance(exc, ProviderRequestError), (status, type(exc))
        assert exc.status == 400, status
        assert exc.upstream_status == status, status


def test_404_stays_a_provider_error_for_route_pruning():
    """404 means the model is gone; it must keep pruning the route.

    A 404 from a model endpoint is how a retired or delisted model is
    reported, and routing depends on that marking the route permanently
    failed. Treating it as a client error would re-dispatch a dead model
    forever.
    """
    exc = _check(404, '{"error":{"message":"Model unavailable"}}')

    assert isinstance(exc, ProviderError)
    assert not isinstance(exc, ProviderRequestError)
    assert exc.upstream_status == 404


def test_500_stays_provider_error():
    """A genuine upstream failure is still a 502 provider error."""
    exc = _check(500, "upstream exploded")

    assert isinstance(exc, ProviderError)
    assert not isinstance(exc, ProviderRequestError)


def test_request_level_error_is_classified_without_an_exception_instance():
    """The classifier is driven by upstream_status/body, not exception type.

    Media handlers and the chat failover share this predicate. A
    quota-shaped body must never be treated as request-level no matter which
    exception carries it.
    """

    class _Bare:
        upstream_status = 422
        upstream_body = '{"detail":"unsupported parameter"}'

    assert is_request_level_error(_Bare())

    class _Quota:
        upstream_status = 422
        upstream_body = '{"error":{"message":"usage limit reached"}}'

    assert not is_request_level_error(_Quota())


def test_404_is_not_request_level_for_route_pruning():
    """A 404 must keep pruning the route, not skip provider-health accounting.

    ``is_request_level_error`` drives media cooldowns; the chat failover gates
    on the ``ProviderRequestError`` type instead. Both must agree that a bare
    404 is evidence about the route: it means the model is retired or
    delisted, so ``mark_permanently_failed`` has to run.
    """
    exc = _check(404, '{"error":{"message":"Model unavailable"}}')

    assert isinstance(exc, ProviderError)
    assert not isinstance(exc, ProviderRequestError)
    # The shared predicate must not call a bare 404 request-level, or a
    # media failure would skip the route's cooldown/pruning accounting.
    assert not is_request_level_error(exc)


def test_chat_and_media_share_the_same_request_level_set():
    """The chat status set and the shared predicate agree on membership."""
    from tusker_gateway.cooldown import REQUEST_LEVEL_STATUSES
    from tusker_gateway.passthrough import _CHAT_REQUEST_LEVEL_STATUSES

    assert 404 not in REQUEST_LEVEL_STATUSES
    assert 404 not in _CHAT_REQUEST_LEVEL_STATUSES
    assert _CHAT_REQUEST_LEVEL_STATUSES <= REQUEST_LEVEL_STATUSES | {400, 402}
