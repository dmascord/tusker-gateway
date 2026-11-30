"""Media handlers must attribute their refusals in the audit chain.

The chat path records ``failure_class`` and ``error_detail`` for a refusal,
but the media handlers (rerank, embeddings, images, TTS, transcription,
video) built their error response without touching the access-log context.
A 503 from an unavailable media provider therefore appeared in the audit
chain as a bare status with no provider, no reason and no attempt detail --
indistinguishable from any other gateway error.

These tests drive the real routes with a provider stub that fails, and
assert the audit event says why.
"""

from __future__ import annotations

import json

import pytest
import pytest_asyncio
from aiohttp.test_utils import TestClient, TestServer

from tusker_gateway.audit import AuditConfig, AuditLogger, attach_audit_middleware
from tusker_gateway.errors import ProviderError

API_KEY = "sk-secret-dev"
MEDIA_ROUTES = [
    ("/v1/rerank", {"query": "q", "documents": ["d"]}),
    ("/v1/embeddings", {"input": "hello"}),
]


def _records(path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


@pytest_asyncio.fixture
async def media_client(app, tmp_path):
    """The shared test app plus an audit chain we can read back."""
    audit_path = tmp_path / "audit.jsonl"
    audit = AuditLogger(
        AuditConfig(path=str(audit_path), hmac_key="test", fsync=False)
    )
    app["audit"] = audit
    attach_audit_middleware(app, audit)
    # The shared test app does not register the embeddings route.
    from tusker_gateway.endpoints import embeddings_handler
    app.router.add_post("/v1/embeddings", embeddings_handler)
    client = TestClient(TestServer(app))
    await client.start_server()
    try:
        yield client, audit_path
    finally:
        await client.close()


class _FailingReranker:
    """A rerank backend whose provider is unavailable."""

    async def rerank(self, body, **kwargs):
        raise ProviderError("jina rerank is cooling down")


class _FailingEmbedder:
    async def embed(self, body, **kwargs):
        raise ProviderError("jina embeddings is cooling down")


@pytest.mark.asyncio
async def test_rerank_failure_records_its_reason_in_the_audit_chain(media_client):
    """A rerank provider failure must say what failed and why."""
    client, audit_path = media_client
    client.server.app["rerank_handler"] = _FailingReranker()

    resp = await client.post(
        "/v1/rerank",
        json={"query": "q", "documents": ["d"]},
        headers={"Authorization": f"Bearer {API_KEY}"},
    )
    assert resp.status >= 400, resp.status

    events = [
        record for record in _records(audit_path)
        if record.get("path") == "/v1/rerank"
    ]
    assert events, "no audit event was recorded for the rerank request"
    record = events[-1]
    assert record.get("failure_class"), record
    assert record.get("error_detail"), record


@pytest.mark.asyncio
async def test_embeddings_failure_records_its_reason_in_the_audit_chain(media_client):
    """An embeddings provider failure must say what failed and why."""
    client, audit_path = media_client
    client.server.app["embed_handler"] = _FailingEmbedder()

    resp = await client.post(
        "/v1/embeddings",
        json={"input": "hello"},
        headers={"Authorization": f"Bearer {API_KEY}"},
    )
    assert resp.status >= 400, (resp.status, await resp.text())

    events = [
        record for record in _records(audit_path)
        if record.get("path") == "/v1/embeddings"
    ]
    assert events, "no audit event was recorded for the embeddings request"
    record = events[-1]
    assert record.get("failure_class"), record
    assert record.get("error_detail"), record


@pytest.mark.asyncio
async def test_media_failures_are_not_anonymous_503s(media_client):
    """The exact regression: a media 503 must not be a bare status."""
    client, audit_path = media_client
    client.server.app["rerank_handler"] = _FailingReranker()

    resp = await client.post(
        "/v1/rerank",
        json={"query": "q", "documents": ["d"]},
        headers={"Authorization": f"Bearer {API_KEY}"},
    )
    events = [
        record for record in _records(audit_path)
        if record.get("path") == "/v1/rerank"
    ]
    record = events[-1]
    # Before the fix these were all absent, leaving an unattributable 503.
    assert record.get("failure_class") not in (None, ""), record
    assert record.get("error_detail") not in (None, ""), record
