"""Handler-level proof: tool arguments must stay valid JSON after guards.

A replayed assistant tool call carries ``function.arguments`` as a JSON
string. The guard's secret redaction seals emails inside that string. A
format-preserving email alias begins with ``u@``; on 2026-11-30 a 548K-token
code-pool turn reached providers with ``messages[228].tool_calls[0]
.function.arguments`` failing ``Invalid \\uXXXX escape``, and burned all 24
candidates (req_6fff2aa9fa234a69).

This test drives the real chat handler with a valid client payload whose
replayed tool call contains an email after a newline, and inspects the exact
body handed to the provider. Nothing may corrupt the arguments so that the
provider cannot parse them.
"""

from __future__ import annotations

import json
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from tusker_gateway.guardrails import (
    init_guard_pipeline,
    load_guardrails_config_from_env,
)
from tusker_gateway.redaction import Tokenizer, RedactionRuleSet
from tusker_gateway.identity import IdentityStore, load_identity_config_from_env

from .conftest import HEADERS_AUTH

# A genuine email address. It must NOT be alias-shaped: an existing
# "...redact.invalid" alias is skipped by the redactor, which would make this
# test vacuous.
EMAIL = "alice@example.com"


def _production_guard():
    """Mirror the deployment's redaction settings in k8s/deployment.yaml."""
    tokenizer = Tokenizer(
        key=bytes(range(64)),
        rules=RedactionRuleSet(
            redact_emails=True,
            redact_credit_cards=True,
            redact_api_keys=True,
            format_preserving_aliases=True,
            format_preserving_app_check=True,
        ),
    )
    cfg = load_guardrails_config_from_env(
        {
            "TUSKER_GUARDRAILS_ENABLED": "true",
            # The redaction key must be present: without it init_guard_pipeline
            # skips SecretRedactionGuard entirely (fail-open) and this test
            # would pass vacuously.
            "TUSKER_REDACTION_KEY": "A" * 64,
            "TUSKER_REDACTION_ENABLED": "true",
            "TUSKER_REDACTION_EMAIL": "true",
            "TUSKER_REDACTION_CREDIT_CARD": "false",
            "TUSKER_REDACTION_API_KEYS": "false",
            "TUSKER_REDACTION_FORMAT_PRESERVING": "true",
            "TUSKER_REDACTION_FORMAT_PRESERVING_APPCHECK": "true",
        }
    )
    pipeline = init_guard_pipeline(cfg)
    # Replace the guard pipeline's redaction tokenizer with our deterministic
    # key so assertions are stable; the rules match production exactly.
    for guard in pipeline.guards:
        if hasattr(guard, "tokenizer"):
            guard.tokenizer = tokenizer
    assert any(
        type(guard).__name__ == "SecretRedactionGuard" for guard in pipeline.guards
    ), "production guard must include the secret redactor"
    return pipeline


@pytest.mark.asyncio
async def test_replayed_tool_arguments_stay_parseable_after_handler_guards(
    app, client
):
    """The provider must receive arguments the provider can parse."""
    app["guard_pipeline"] = _production_guard()
    app["config"]["guardrails_enabled"] = True

    pool = MagicMock()
    pool.select.return_value = ("openai-codex", "gpt-5.6-luna")
    app["pool_manager"] = pool

    # Valid client payload: a replayed assistant tool call whose arguments
    # contain a genuine email after a newline.
    args = json.dumps(
        {
            "path": "tests/x.py",
            "content": "line 1\n" + EMAIL + "\nline 3",
        }
    )
    assert json.loads(args)["content"] == "line 1\n" + EMAIL + "\nline 3"

    payload = {
        "model": "hermes-code",
        "messages": [
            {"role": "user", "content": "continue"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "call-1",
                        "type": "function",
                        "function": {"name": "write", "arguments": args},
                    }
                ],
            },
            {
                "role": "tool",
                "tool_call_id": "call-1",
                "content": "done",
            },
        ],
    }

    captured: dict = {}

    async def _fake_chat(provider, model, body, **kwargs):
        captured["provider"] = provider
        captured["body"] = body
        captured["type"] = type(body).__name__
        return {
            "id": "mock-id",
            "choices": [
                {"message": {"role": "assistant", "content": "ok"}}
            ],
        }

    with patch(
        "tusker_gateway.endpoints.PassthroughClient.chat",
        new_callable=AsyncMock,
        side_effect=_fake_chat,
    ):
        resp = await client.post(
            "/v1/chat/completions", json=payload, headers=HEADERS_AUTH
        )

    assert resp.status == 200, await resp.text()
    assert "body" in captured, "provider was never called"

    # PassthroughClient receives the message list itself.
    outbound_messages = captured["body"]
    assert isinstance(outbound_messages, list), type(outbound_messages)
    outbound_args = outbound_messages[1]["tool_calls"][0]["function"]["arguments"]
    # This is the provider's view. It must remain valid JSON.
    parsed = json.loads(outbound_args)
    assert isinstance(parsed, dict)
    assert parsed["path"] == "tests/x.py"
    # The email is sealed into an alias, but the surrounding string and its
    # escaped newline must survive intact.
    assert EMAIL not in parsed["content"]
    assert parsed["content"].startswith("line 1\n")
    assert parsed["content"].endswith("\nline 3")
