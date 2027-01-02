"""Tests for the XML/Markdown tool-call stripper in endpoints.py."""
from __future__ import annotations

import json
import logging
from unittest.mock import AsyncMock, patch

import pytest
from .conftest import HEADERS_AUTH

from tusker_gateway.endpoints import _ToolCallStripper, _strip_xml_tool_calls


def test_gateway_tool_call_json_envelope_is_recovered():
    from tusker_gateway.tool_formats import parse_text_tool_calls, strip_tool_text

    call = {
        "id": "call_echoed",
        "type": "function",
        "function": {"name": "bash", "arguments": '{"command":"printf hi"}'},
    }
    text = "<gateway_tool_call>" + json.dumps(call) + "</gateway_tool_call>"

    assert parse_text_tool_calls(text) == [call]
    assert strip_tool_text(text) == ""


@pytest.mark.parametrize("drop_wrapper", [False, True])
@pytest.mark.asyncio
async def test_stream_normalizer_recovers_gateway_tool_call_json(drop_wrapper):
    from tusker_gateway.endpoints import _normalize_stream
    from tusker_gateway.redaction import RedactionRuleSet, Tokenizer

    email = "probe.user@example.com"
    tokenizer = Tokenizer(key=b"0123456789abcdef0123456789abcdef", rules=RedactionRuleSet())
    sealed_email = tokenizer.tokenize_text(email)
    if drop_wrapper:
        sealed_email = sealed_email[len("[TUSKER:email:"):-1]
    call = {
        "id": "call_echoed",
        "type": "function",
        "function": {
            "name": "bash",
            "arguments": json.dumps({"command": "printf " + sealed_email}),
        },
    }
    text = "<gateway_tool_call>" + json.dumps(call) + "</gateway_tool_call>"

    async def upstream():
        yield f'data: {json.dumps({"choices": [{"delta": {"content": text}}]})}\n\n'.encode()
        yield b'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}\n\n'
        yield b"data: [DONE]\n\n"

    frames = [
        frame async for frame in _normalize_stream(
            upstream(), provider="claude-code-cli", model="sonnet", tools_requested=True,
            restorer=tokenizer,
        )
    ]
    body = [
        json.loads(frame.removeprefix(b"data: ").strip())
        for frame in frames if frame.startswith(b"data: ") and frame.strip() != b"data: [DONE]"
    ]
    calls = [
        call
        for event in body
        for choice in event.get("choices", [])
        for call in (choice.get("delta", {}).get("tool_calls") or [])
    ]
    assert len(calls) == 1
    assert calls[0]["id"] == "call_echoed"
    assert calls[0]["function"]["name"] == "bash"
    assert email in calls[0]["function"]["arguments"]
    assert "[TUSKER:" not in calls[0]["function"]["arguments"]
    assert "gateway_tool_call" not in b"".join(frames).decode()


@pytest.mark.asyncio
async def test_stream_normalizer_promotes_fullwidth_dsml_calls():
    """Fullwidth DSML must not leak into OMP as assistant text."""
    from tusker_gateway.endpoints import _normalize_stream

    text = (
        '<｜DSML｜ calls>\n'
        '<｜DSML｜ invoke name="edit">\n'
        '<｜DSML｜ parameter name="i" string="true">reason</｜DSML｜ parameter>\n'
        '<｜DSML｜ parameter name="input" string="true">body</｜DSML｜ parameter>\n'
        '</｜DSML｜ invoke>\n'
        '<｜DSML｜ invoke name="bash">\n'
        '<｜DSML｜ parameter name="command" string="true">pwd</｜DSML｜ parameter>\n'
        '</｜DSML｜ invoke>\n'
        '</｜DSML｜ calls>'
    )

    async def upstream():
        split_at = text.index('<｜DSML｜ invoke') + len('<｜DSML｜ inv')
        for part in (text[:split_at], text[split_at:]):
            yield f'data: {json.dumps({"choices": [{"delta": {"content": part}}]})}\n\n'.encode()
        yield b'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}\n\n'
        yield b"data: [DONE]\n\n"

    frames = []
    async for frame in _normalize_stream(
        upstream(),
        provider="xiaomi",
        model="mimo-v2.5",
        tools_requested=True,
    ):
        frames.append(frame)

    body = b"".join(frames)
    assert b"DSML" not in body
    assert "<｜".encode() not in body
    calls = [
        call
        for frame in frames
        if frame.startswith(b"data: ") and frame.strip() != b"data: [DONE]"
        for choice in json.loads(frame.removeprefix(b"data: ").strip()).get("choices", [])
        for call in (choice.get("delta", {}) or {}).get("tool_calls", [])
    ]
    assert [call["function"]["name"] for call in calls] == ["edit", "bash"]


@pytest.mark.asyncio
async def test_stream_diagnostics_deduplicates_identical_native_frames(
    monkeypatch, caplog,
):
    """Repeated native-tool SSE fragments must not flood the log.

    The per-chunk diagnostics now log at DEBUG (one long tool turn could
    emit thousands of INFO lines); the signature dedup still applies.
    """
    from tusker_gateway.endpoints import _normalize_stream

    monkeypatch.setenv("TUSKER_TOOL_DIAGNOSTICS", "true")
    payload = {
        "choices": [{
            "index": 0,
            "delta": {
                "tool_calls": [{
                    "id": "call-1",
                    "index": 0,
                    "type": "function",
                    "function": {"name": "read", "arguments": ""},
                }],
            },
            "finish_reason": None,
        }],
    }

    async def stream():
        encoded = f"data: {json.dumps(payload)}\n\n".encode()
        yield encoded
        yield encoded
        yield b'data: {"choices":[{"delta":{},"finish_reason":"tool_calls"}]}\n\n'
        yield b"data: [DONE]\n\n"

    with caplog.at_level(logging.DEBUG, logger="tusker_gateway.endpoints"):
        async for _ in _normalize_stream(stream(), provider="test", model="m"):
            pass

    diagnostics = [
        record for record in caplog.records
        if record.getMessage().startswith("tool diagnostics stream")
    ]
    assert len(diagnostics) == 1


def test_stripper_complete_block_in_single_chunk():
    s = _ToolCallStripper()
    out = s.feed(
        "hello <tool_call>\n<function=bash>\n<parameter=command>ls</parameter>\n</function>\n</tool_call> world"
    )
    assert "tool_call" not in out
    assert "hello" in out and "world" in out


def test_stripper_block_split_across_chunks():
    s = _ToolCallStripper()
    # First chunk has only partial markup. Second chunk finishes it.
    out1 = s.feed("start <tool_c")
    out2 = s.feed(
        "all>\n<function=bash>\n<parameter=command>ls</parameter>\n</function>\n</tool_call> end"
    )
    combined = out1 + out2
    assert "tool_call" not in combined
    assert "<function" not in combined
    assert "start" in combined
    assert "end" in combined


def test_stripper_preserves_normal_prose_with_word_tool_call():
    s = _ToolCallStripper()
    # Plain text containing the *word* "tool_call" should be preserved.
    out = s.feed("the tool_call protocol is used for function execution")
    assert out == "the tool_call protocol is used for function execution"


def test_stripper_only_function_inline_block():
    s = _ToolCallStripper()
    out = s.feed("before <function=name>foo</function> after")
    assert out == "before  after"


def test_stripper_multiple_tool_call_blocks():
    s = _ToolCallStripper()
    out = s.feed(
        "a<tool_call><function=f1>x</function></tool_call>b<tool_call><function=f2>y</function></tool_call>c"
    )
    assert "tool_call" not in out
    assert "function" not in out
    assert "abc" == out


def test_strip_xml_tool_calls_helper_handles_plain_text():
    # The helper should leave plain text untouched.
    assert _strip_xml_tool_calls("hello world") == "hello world"
    assert _strip_xml_tool_calls("") == ""


def test_strip_xml_tool_calls_helper_strips_full_block():
    src = "pre <tool_call>\n<function=f>\n</function>\n</tool_call> post"
    out = _strip_xml_tool_calls(src)
    assert "tool_call" not in out
    assert "<function" not in out
    assert "pre" in out and "post" in out


@pytest.mark.asyncio
async def test_stream_normalizer_assigns_indexes_to_native_calls_without_indexes():
    """Adjacent native calls must not be cross-wired by OMP's assembler."""
    from tusker_gateway.endpoints import _assemble_stream_tool_calls, _normalize_stream

    def make_frame(call):
        payload = {
            "choices": [{
                "index": 0,
                "delta": {"tool_calls": [call]},
                "finish_reason": None,
            }],
        }
        return f"data: {json.dumps(payload)}\n\n".encode()

    async def native_stream():
        yield make_frame({
            "id": "read-call",
            "type": "function",
            "function": {"name": "read", "arguments": json.dumps({"path": "/tmp"})},
        })
        yield make_frame({
            "id": "todo-call",
            "type": "function",
            "function": {"name": "todo", "arguments": json.dumps({"op": "init"})},
        })
        yield b'data: {"choices":[{"delta":{},"finish_reason":"tool_calls"}]}\n\n'
        yield b"data: [DONE]\n\n"

    frames = [
        frame
        async for frame in _normalize_stream(native_stream(), provider="test", model="test")
    ]
    calls = []
    for frame in frames:
        if not frame.startswith(b"data: {"):
            continue
        payload = json.loads(frame[len(b"data: "):])
        for choice in payload.get("choices", []):
            calls.extend((choice.get("delta") or {}).get("tool_calls") or [])

    assert [(call["index"], call["id"]) for call in calls] == [
        (0, "read-call"),
        (1, "todo-call"),
    ]
    assembled = _assemble_stream_tool_calls(frames)
    assert [(call["id"], call["function"]["name"]) for call in assembled] == [
        ("read-call", "read"),
        ("todo-call", "todo"),
    ]
    assert [json.loads(call["function"]["arguments"]) for call in assembled] == [
        {"path": "/tmp"},
        {"op": "init"},
    ]


def test_assemble_stream_tool_calls_handles_fragmented_and_cumulative_names():
    """Provider name deltas may be suffixes or repeated cumulative snapshots."""
    from tusker_gateway.endpoints import _assemble_stream_tool_calls

    def frame(name):
        payload = {
            "choices": [{
                "index": 0,
                "delta": {
                    "tool_calls": [{
                        "index": 0,
                        "id": "call-fragmented-name",
                        "function": {"name": name},
                    }],
                },
            }],
        }
        return f"data: {json.dumps(payload)}\n\n".encode()

    frames = [frame("re"), frame("read"), frame("read"), frame("er")]

    calls = _assemble_stream_tool_calls(frames)

    assert calls[0]["function"]["name"] == "reader"


@pytest.mark.asyncio
async def test_stream_normalizer_synthesizes_id_for_idless_native_deltas():
    """Every native delta must satisfy OpenCode's id-or-name contract."""
    from tusker_gateway.endpoints import _assemble_stream_tool_calls, _normalize_stream

    def make_frame(function):
        payload = {
            "choices": [{
                "index": 0,
                "delta": {"tool_calls": [{"type": "function", "function": function}]},
                "finish_reason": None,
            }],
        }
        return f"data: {json.dumps(payload)}\n\n".encode()

    async def native_stream():
        yield make_frame({"arguments": '{"path":"/tmp"}'})
        yield b'data: {"choices":[{"index":0,"delta":{},"finish_reason":"tool_calls"}]}\n\n'
        yield b"data: [DONE]\n\n"

    frames = [
        frame
        async for frame in _normalize_stream(native_stream(), provider="test", model="test")
    ]
    calls = []
    for frame in frames:
        if not frame.startswith(b"data: {"):
            continue
        payload = json.loads(frame[len(b"data: "):])
        for choice in payload.get("choices", []):
            calls.extend((choice.get("delta") or {}).get("tool_calls") or [])

    assert calls[0]["id"] == "call_stream_0_0"
    assert calls[0]["index"] == 0
    assert _assemble_stream_tool_calls(frames)[0]["id"] == "call_stream_0_0"

@pytest.mark.asyncio
async def test_stream_normalizer_keeps_separate_rescued_calls_to_same_function():
    """Text rescue must not merge two independent same-name invocations."""
    from tusker_gateway.endpoints import _assemble_stream_tool_calls, _normalize_stream

    def frame(content):
        payload = {
            "choices": [{
                "index": 0,
                "delta": {"content": content},
                "finish_reason": None,
            }],
        }
        return f"data: {json.dumps(payload)}\n\n".encode()

    async def text_stream():
        yield frame('TOOL_CALL: bash({"command":"one"})')
        yield frame('TOOL_CALL: bash({"command":"two"})')
        yield b'data: {"choices":[{"index":0,"delta":{},"finish_reason":"tool_calls"}]}\n\n'
        yield b"data: [DONE]\n\n"

    frames = [
        item
        async for item in _normalize_stream(
            text_stream(),
            provider="test",
            model="test",
            tools_requested=True,
        )
    ]
    calls = _assemble_stream_tool_calls(frames)

    assert len(calls) == 2
    assert calls[0]["id"] != calls[1]["id"]
    assert [json.loads(call["function"]["arguments"]) for call in calls] == [
        {"command": "one"},
        {"command": "two"},
    ]


@pytest.mark.asyncio
async def test_tool_stream_rejects_multiple_provider_choices():
    from tusker_gateway.endpoints import _normalize_stream
    from tusker_gateway.errors import ToolCallContractError

    async def multiple_choices():
        payload = {
            "choices": [
                {"index": 0, "delta": {"content": "first"}, "finish_reason": None},
                {"index": 1, "delta": {"content": "second"}, "finish_reason": None},
            ],
        }
        yield f"data: {json.dumps(payload)}\n\n".encode()

    with pytest.raises(ToolCallContractError, match="violates the request contract"):
        _ = [
            item
            async for item in _normalize_stream(
                multiple_choices(),
                provider="test",
                model="test",
                tools_requested=True,
            )
        ]


@pytest.mark.asyncio
async def test_stream_normalizer_strips_inline_tool_call_text(client):
    """The streaming endpoint must strip XML tool calls from content deltas."""
    # Simulate a model that emits raw text tool_call markup in the content.
    leaked = (
        "Let me check the logs.\n\n"
        "<tool_call>\n"
        "<function=bash>\n"
        "<parameter=command>ssh wildduck cat /etc/fail2ban/filter.d/haraka-rcpt-probe-v3.conf</parameter>\n"
        "<parameter=timeout>10</parameter>\n"
        "</function>\n"
        "</tool_call>\n\n"
        "That should help.\n"
    )

    async def leaked_stream(*args, **kwargs):
        # One chunk with content; another with the leaked tool-call text.
        yield (
            b'data: {"choices":[{"index":0,"delta":{"role":"assistant",'
            b'"content":"Let me check the logs.\\n\\n"},"finish_reason":null}]}\n\n'
        )
        yield (
            b'data: {"choices":[{"index":0,"delta":{'
            b'"content":"<tool_call>\\n<function=bash>\\n<parameter=command>ssh wildduck...</parameter>\\n<parameter=timeout>10</parameter>\\n</function>\\n</tool_call>\\n\\nThat should help.\\n"},'
            b'"finish_reason":"stop"}]}\n\n'
        )

    with patch("tusker_gateway.endpoints.PassthroughClient.chat", new_callable=AsyncMock) as mock_chat:
        mock_chat.return_value = leaked_stream()
        resp = await client.post(
            "/v1/chat/completions",
            json={
                "model": "hermes-code",
                "messages": [{"role": "user", "content": "check fail2ban"}],
                "stream": True,
            },
            headers=HEADERS_AUTH,
        )
        assert resp.status == 200
        body = await resp.read()

    # The streamed content must NOT contain the leaked tool_call markup.
    text = body.decode("utf-8", errors="replace")
    # There may be multiple JSON frames; concatenate their delta.content.
    import json as _json
    leaked_present = False
    prose_present = False
    for line in text.splitlines():
        if not line.startswith("data: ") or line.strip() == "data: [DONE]":
            continue
        try:
            obj = _json.loads(line[len("data: "):])
        except Exception:
            continue
        for ch in obj.get("choices", []):
            content = ch.get("delta", {}).get("content") or ""
            if "tool_call" in content or "<function" in content:
                leaked_present = True
            if "Let me check the logs" in content:
                prose_present = True

    assert not leaked_present, f"tool_call markup leaked into stream: {text!r}"
    assert prose_present, f"expected prose to survive: {text!r}"
    assert b"data: [DONE]" in body


@pytest.mark.asyncio
async def test_stream_normalizer_preserves_reasoning_channel(client):
    """Reasoning models must keep a separate OMP-visible reasoning channel.

    Upstream reasoning models (qwen, deepseek, glm, ...) emit their thinking
    in `reasoning_content` while leaving `content` null. Modern OMP consumes
    the reasoning channel as thinking and ends turns on finish_reason, so
    duplicating reasoning into content would render thinking as visible
    answer text. The normalizer must forward the reasoning channel verbatim,
    keep content separate, and still deliver a complete terminating stream.
    """
    async def reasoning_stream(*args, **kwargs):
        yield (
            b'data: {"choices":[{"index":0,"delta":{"role":"assistant",'
            b'"content":null,"reasoning_content":"Let me think about this"}}]}\n\n'
        )
        yield (
            b'data: {"choices":[{"index":0,"delta":{'
            b'"content":null,"reasoning_content":" for a moment."},"finish_reason":"stop"}]}\n\n'
        )

    with patch("tusker_gateway.endpoints.PassthroughClient.chat", new_callable=AsyncMock) as mock_chat:
        mock_chat.return_value = reasoning_stream()
        resp = await client.post(
            "/v1/chat/completions",
            json={
                "model": "hermes-code",
                "messages": [{"role": "user", "content": "say hi"}],
                "stream": True,
            },
            headers=HEADERS_AUTH,
        )
        assert resp.status == 200
        body = await resp.read()

    text = body.decode("utf-8", errors="replace")
    # Reasoning must arrive on the dedicated channel...
    assert '"reasoning_content": "Let me think about this"' in text
    assert '"reasoning_content": " for a moment."' in text
    # ...and must never be duplicated into visible content.
    assert '"content": "Let me think about this"' not in text
    assert '"content": " for a moment."' not in text
    # The reasoning-only turn still terminates normally for OMP: a terminal
    # frame with finish_reason and the [DONE] sentinel.
    assert b'"finish_reason":"stop"' in body or b'"finish_reason": "stop"' in body
    assert b"data: [DONE]" in body


@pytest.mark.asyncio
async def test_stream_normalizer_promotes_tool_markup_from_reasoning_field(client):
    """OpenRouter's ``reasoning`` field must not bypass tool normalization."""
    import json as _json

    async def reasoning_tool_stream(*args, **kwargs):
        for part in (
            "<dots_function_call>\n",
            '<invoke name="bash">\n'
            '<parameter name="command">ls</parameter>\n'
            '</invoke>\n</dots_function_call>',
        ):
            payload = {
                "choices": [{
                    "index": 0,
                    "delta": {
                        "role": "assistant",
                        "content": "",
                        "reasoning": part,
                        "reasoning_details": [{"type": "reasoning.text", "text": part}],
                    },
                    "finish_reason": None,
                }],
            }
            yield f"data: {_json.dumps(payload)}\n\n".encode()
        yield b'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}\n\n'
        yield b"data: [DONE]\n\n"

    tools = [{
        "type": "function",
        "function": {
            "name": "bash",
            "parameters": {
                "type": "object",
                "properties": {"command": {"type": "string"}},
                "required": ["command"],
            },
        },
    }]
    with patch("tusker_gateway.endpoints.PassthroughClient.chat", new_callable=AsyncMock) as mock_chat:
        mock_chat.return_value = reasoning_tool_stream()
        resp = await client.post(
            "/v1/chat/completions",
            json={
                "model": "hermes-code",
                "messages": [{"role": "user", "content": "list files"}],
                "tools": tools,
                "stream": True,
            },
            headers=HEADERS_AUTH,
        )
        assert resp.status == 200
        body = await resp.read()

    text = body.decode("utf-8", errors="replace")
    assert "dots_function_call" not in text
    assert "<invoke" not in text
    assert "<parameter" not in text
    frames = [
        _json.loads(line[len("data: "):])
        for line in text.splitlines()
        if line.startswith("data: ") and line.strip() != "data: [DONE]"
    ]
    calls = [
        call
        for frame in frames
        for choice in frame.get("choices", [])
        for call in (choice.get("delta", {}) or {}).get("tool_calls", [])
    ]
    assert calls
    assert calls[0]["function"]["name"] == "bash"
    assert _json.loads(calls[0]["function"]["arguments"]) == {"command": "ls"}
    assert [
        choice.get("finish_reason")
        for frame in frames
        for choice in frame.get("choices", [])
        if choice.get("finish_reason")
    ] == ["tool_calls"]


@pytest.mark.asyncio
async def test_stream_normalizer_rejects_unparseable_reasoning_tool_markup():
    """An incomplete reasoning envelope must be eligible for pool fallback."""
    import json as _json
    from tusker_gateway.errors import MalformedToolCallError
    from tusker_gateway.endpoints import _normalize_stream

    async def malformed_stream():
        for value in ("<dots_function_call>\n", '<invoke name="bash">\nnot closed'):
            payload = {"choices": [{"delta": {"reasoning": value}}]}
            yield f"data: {_json.dumps(payload)}\n\n".encode()
        yield b'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}\n\n'
        yield b"data: [DONE]\n\n"

    with pytest.raises(MalformedToolCallError):
        async for _ in _normalize_stream(
            malformed_stream(),
            provider="openrouter",
            model="dots-studio/dots-3-note-preview:free",
            tools_requested=True,
        ):
            pass


@pytest.mark.asyncio
async def test_stream_normalizer_rejects_repeated_reasoning_cycle():
    """A reasoning loop must be rejected before it can occupy the stream."""
    import json as _json

    from tusker_gateway.errors import UnusableToolResponseError
    from tusker_gateway.endpoints import _normalize_stream

    cycle = "Repeated reasoning cycle: choose a tool, inspect context, and continue planning. "

    async def repeated_stream():
        payload = {"choices": [{"delta": {"reasoning": cycle * 5}}]}
        yield f"data: {_json.dumps(payload)}\n\n".encode()

    with pytest.raises(UnusableToolResponseError):
        async for _ in _normalize_stream(
            repeated_stream(),
            provider="openrouter",
            model="dots-studio/dots-3-note-preview:free",
            tools_requested=True,
        ):
            pass


@pytest.mark.asyncio
async def test_stream_normalizer_rejects_repeated_reasoning_cycle_without_tools(tmp_path, monkeypatch):
    """Ordinary OMP streams must also stop pathological reasoning loops."""
    import json as _json

    from tusker_gateway.errors import ProviderStreamLoopError
    from tusker_gateway.endpoints import _normalize_stream
    monkeypatch.setenv("TUSKER_STREAM_DIAGNOSTICS_DIR", str(tmp_path / "cycles"))

    cycle = "Planning the next step: inspect the repository and continue. "

    async def repeated_stream():
        for _ in range(15):
            payload = {"choices": [{"delta": {"reasoning_content": cycle}}]}
            yield f"data: {_json.dumps(payload)}\n\n".encode()

    with pytest.raises(ProviderStreamLoopError) as error:
        async for _ in _normalize_stream(
            repeated_stream(),
            provider="test-provider",
            model="looping-model",
            detect_repeated_reasoning=True,
        ):
            pass

    assert error.value.provider == "test-provider"
    assert error.value.model == "looping-model"


@pytest.mark.asyncio
async def test_stream_normalizer_allows_repeated_reasoning_that_completes():
    """A repeated phrase is only provisional if the model later finishes."""
    import json as _json

    from tusker_gateway.endpoints import _normalize_stream

    cycle = "Planning the next step: inspect the repository and continue. "

    async def completing_stream():
        for _ in range(15):
            yield f'data: {_json.dumps({"choices": [{"delta": {"reasoning_content": cycle}}]})}\n\n'.encode()
        yield f'data: {_json.dumps({"choices": [{"delta": {"content": "The task is complete."}}]})}\n\n'.encode()
        yield f'data: {_json.dumps({"choices": [{"delta": {}, "finish_reason": "stop"}]})}\n\n'.encode()
        yield b"data: [DONE]\n\n"

    output = b"".join([
        frame async for frame in _normalize_stream(
            completing_stream(),
            provider="test-provider",
            model="completing-model",
            detect_repeated_reasoning=True,
        )
    ])
    assert b"The task is complete." in output


@pytest.mark.asyncio
async def test_stream_normalizer_emits_tool_calls_for_bare_function_blocks(client):
    """Models that emit bare <function=name>...</function> (no <​tool_call> wrapper)
    across multiple SSE deltas must not leak the XML into content and must
    emit a structured delta.tool_calls frame so OMP picks it up.

    Regression for the OMP-reported bug where raw
        <function=bash>
        <parameter=command>...</parameter>
        <parameter=timeout>15</parameter>
        </function>
    appeared in the streamed `content` field and no `tool_calls` was ever
    surfaced, so OMP rendered the markup as visible text and never invoked
    the tool.
    """
    # Each chunk is one SSE event's worth of delta.content from the upstream.
    async def leaked_stream(*args, **kwargs):
        yield (
            b'data: {"choices":[{"index":0,"delta":{"role":"assistant",'
            b'"content":"I will run that.\\n\\n"},"finish_reason":null}]}\n\n'
        )
        yield (
            b'data: {"choices":[{"index":0,"delta":{'
            b'"content":"<function=bash>"},"finish_reason":null}]}\n\n'
        )
        yield (
            b'data: {"choices":[{"index":0,"delta":{'
            b'"content":"\\n<parameter=command>ssh wildduck cat /etc/sender.toml</parameter>"},'
            b'"finish_reason":null}]}\n\n'
        )
        yield (
            b'data: {"choices":[{"index":0,"delta":{'
            b'"content":"\\n<parameter=timeout>15</parameter>"},'
            b'"finish_reason":null}]}\n\n'
        )
        yield (
            b'data: {"choices":[{"index":0,"delta":{'
            b'"content":"\\n</function>"},"finish_reason":null}]}\n\n'
        )
        yield (
            b'data: {"choices":[{"index":0,"delta":{},'
            b'"finish_reason":"stop"}]}\n\n'
        )
        yield b'data: [DONE]\n\n'

    with patch("tusker_gateway.endpoints.PassthroughClient.chat", new_callable=AsyncMock) as mock_chat:
        mock_chat.return_value = leaked_stream()
        resp = await client.post(
            "/v1/chat/completions",
            json={
                "model": "hermes-code",
                "messages": [{"role": "user", "content": "check sender config"}],
                "stream": True,
            },
            headers=HEADERS_AUTH,
        )
        assert resp.status == 200
        body = await resp.read()

    text = body.decode("utf-8", errors="replace")
    import json as _json

    leaked_present = False
    prose_present = False
    tool_calls_seen: list[dict] = []
    for line in text.splitlines():
        if not line.startswith("data: ") or line.strip() == "data: [DONE]":
            continue
        try:
            obj = _json.loads(line[len("data: "):])
        except Exception:
            continue
        for ch in obj.get("choices", []):
            delta = ch.get("delta", {}) or {}
            content = delta.get("content") or ""
            if "<function" in content or "tool_call" in content or "<parameter=" in content:
                leaked_present = True
            if "I will run that" in content:
                prose_present = True
            tc = delta.get("tool_calls")
            if isinstance(tc, list):
                for item in tc:
                    if isinstance(item, dict):
                        tool_calls_seen.append(item)

    # (1) Markup must NOT leak into the streamed content.
    assert not leaked_present, f"tool-call XML leaked into stream: {text!r}"
    # (2) Prose around the tool-call block must survive.
    assert prose_present, f"prose around tool call missing from stream: {text!r}"
    # (3) A structured tool_calls delta must be emitted with the parsed name + args.
    assert tool_calls_seen, f"no delta.tool_calls emitted: {text!r}"
    fn = tool_calls_seen[0].get("function") or {}
    assert fn.get("name") == "bash", f"unexpected tool name: {tool_calls_seen!r}"
    args_raw = fn.get("arguments")
    if isinstance(args_raw, str):
        args = _json.loads(args_raw)
    elif isinstance(args_raw, dict):
        args = args_raw
    else:
        args = {}
    assert args.get("command") == "ssh wildduck cat /etc/sender.toml"
    assert str(args.get("timeout")) == "15"


def test_stripper_handles_bare_function_block_split_across_many_chunks():
    """The bare <function=name>...</function> shape (no <​tool_call> wrapper) must
    be stripped even when its opener, every <parameter=...> line, and the
    closing </function> arrive in separate stream chunks."""
    s = _ToolCallStripper()
    chunks = [
        "I will run that.\n\n",
        "<function=bash>",
        "\n<parameter=command>ssh wildduck cat /etc/sender.toml</parameter>",
        "\n<parameter=timeout>15</parameter>",
        "\n</function>",
    ]
    combined = "".join(s.feed(c) for c in chunks) + s.flush()
    assert "<function" not in combined, f"function block leaked: {combined!r}"
    assert "<parameter=" not in combined, f"parameter block leaked: {combined!r}"
    assert "I will run that" in combined


def test_stripper_strips_orphan_closing_tags():
    """Regression: models that emit closing tags (`</parameter>`, `</function>`)
    with no matching opener observed by the stripper must still have those
    tags stripped, otherwise OMP renders them as visible text content.

    Reproduces the OMP-reported bug where the model emitted "thinking aloud"
    prose about how to test an API followed by an orphan `</parameter>\\n</function>`
    that should never have been visible in the first place.
    """
    s = _ToolCallStripper()
    text = (
        "We need to decide next action. Since we haven't yet confirmed "
        "whether NVIDIA API works, we need to continue.\n\n"
        "We'll send POST request without Authorization header:\n\n"
        "curl -i -X POST \"https://integrate.api.nvidia.com/v1/chat/completions\"\n"
        "-H \"Content-Type: application/json\"\n"
        "-d '{\"model\":\"meta/llama-3.1-8b-instruct\"}'\n"
        "</parameter>\n"
        "</function>"
    )
    out = s.feed(text)
    assert "</parameter>" not in out, f"</parameter> leaked: {out!r}"
    assert "</function>" not in out, f"</function> leaked: {out!r}"
    # Surrounding prose is preserved.
    assert "curl -i -X POST" in out
    assert "We need to decide next action" in out


def test_tool_markup_opening_distinguishes_orphan_closers():
    from tusker_gateway.tool_formats import tool_markup_has_opening

    assert not tool_markup_has_opening("</tool_call>\n<|/tool_call|>")
    assert tool_markup_has_opening("<tool_call>")
    assert tool_markup_has_opening('<invoke name="bash">')


@pytest.mark.asyncio
async def test_stream_normalizer_tolerates_only_orphan_tool_closers():
    """Abandoned closing tags must not quarantine an otherwise usable route."""
    import json as _json
    from tusker_gateway.endpoints import _normalize_stream

    async def orphan_stream():
        for value in ("</tool_call>\n", "<|/tool_call|>"):
            payload = {"choices": [{"delta": {"content": value}}]}
            yield f"data: {_json.dumps(payload)}\n\n".encode()
        yield b'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}\n\n'
        yield b"data: [DONE]\n\n"

    frames = []
    async for frame in _normalize_stream(
        orphan_stream(),
        provider="xiaomi",
        model="mimo-v2.5",
        tools_requested=True,
    ):
        frames.append(frame)

    body = b"".join(frames)
    assert b"</tool_call>" not in body
    assert b"<|/tool_call|>" not in body
    assert b'"finish_reason": "stop"' in body


def test_stripper_handles_generic_invoke_block_split_across_chunks():
    s = _ToolCallStripper()
    assert s.feed('<invoke name="bash">') == ""
    assert s.feed('<parameter name="command">ls</parameter>') == ""
    assert s.feed('</invoke> after') == " after"
    blocks = s.drain_pending_blocks()
    assert len(blocks) == 1
    assert blocks[0][1] is True


def test_stripper_handles_generic_opener_split_inside_attribute():
    s = _ToolCallStripper()
    assert s.feed('before <invoke name="') == "before "
    assert s.feed('bash">') == ""
    assert s.feed('<parameter name="command">ls</parameter>') == ""
    assert s.feed('</invoke> after') == " after"
    blocks = s.drain_pending_blocks()
    assert len(blocks) == 1
    assert blocks[0][0].startswith('<invoke name="bash">')


def test_stripper_buffers_json_wrapper_until_closing_tag():
    s = _ToolCallStripper()
    assert s.feed('before <tool_call>{"name":"bash","args":') == "before "
    assert s.feed('{}') == ""
    assert s.feed('}</tool_call> after') == " after"
    blocks = s.drain_pending_blocks()
    assert len(blocks) == 1
    assert '<tool_call>{"name":"bash","args":{}}</tool_call>' in blocks[0][0]


@pytest.mark.asyncio
async def test_stream_normalizer_strips_orphan_closing_tags(client):
    """Streaming integration for orphan closing tags: the streamed delta.content
    must not contain `</parameter>` or `</function>` when the upstream emits
    prose + orphan closer tags without ever producing a `<function=...>` opener.
    """
    async def leaked_stream(*args, **kwargs):
        yield (
            b'data: {"choices":[{"index":0,"delta":{"role":"assistant",'
            b'"content":"We need to decide next action...\\n\\n"}}]}\n\n'
        )
        yield (
            b'data: {"choices":[{"index":0,"delta":{'
            b'"content":"curl -i -X POST https://integrate.api.nvidia.com/v1/chat/completions"}}]}\n\n'
        )
        yield (
            b'data: {"choices":[{"index":0,"delta":{'
            b'"content":"</parameter>\\n</function>"}}]}\n\n'
        )
        yield (
            b'data: {"choices":[{"index":0,"delta":{},'
            b'"finish_reason":"stop"}]}\n\n'
        )
        yield b'data: [DONE]\n\n'

    with patch("tusker_gateway.endpoints.PassthroughClient.chat", new_callable=AsyncMock) as mock_chat:
        mock_chat.return_value = leaked_stream()
        resp = await client.post(
            "/v1/chat/completions",
            json={
                "model": "hermes-code",
                "messages": [{"role": "user", "content": "test nvidia"}],
                "stream": True,
            },
            headers=HEADERS_AUTH,
        )
        assert resp.status == 200
        body = await resp.read()

    text = body.decode("utf-8", errors="replace")
    assert "</parameter>" not in text, f"orphan </parameter> leaked: {text!r}"
    assert "</function>" not in text, f"orphan </function> leaked: {text!r}"
    # Prose around the orphan tags survives intact.
    assert "We need to decide next action" in text
    assert "curl -i -X POST" in text


def test_stripper_drops_empty_args_block_as_malformed():
    """A buffered <function=bash>...</function> block with no
    <parameter=k>v</parameter> siblings (model wrote prose inside the
    block) is recognised as malformed: the inner prose is preserved
    and no fake empty-args tool_call is emitted.
    """
    import asyncio
    import json

    from tusker_gateway.endpoints import _normalize_stream

    async def stream():
        for piece in [
            b'data: {"choices":[{"delta":{"role":"assistant","content":"<function=bash>\\nWe need to decide next action.\\ncurl -X POST ...\\n</parameter>\\n</function>"}}]}\n\n',
            b'data: {"choices":[{"delta":{},"finish_reason":"stop"}}]}\n\n',
            b'data: [DONE]\n\n',
        ]:
            yield piece

    async def run():
        seen_text = ""
        seen_tool_calls = []
        async for frame in _normalize_stream(stream()):
            s = frame.strip()
            if not s.startswith(b"data: ") or s == b"data: [DONE]":
                continue
            try:
                obj = json.loads(s[len(b"data: "):])
            except json.JSONDecodeError:
                continue
            for ch in obj.get("choices", []):
                d = ch.get("delta", {}) or {}
                if d.get("content"):
                    seen_text += d["content"]
                if d.get("tool_calls"):
                    seen_tool_calls.extend(d["tool_calls"])

        # Prose inside the malformed block is preserved.
        assert "We need to decide next action" in seen_text
        assert "curl -X POST" in seen_text
        # No fake empty-args tool call was promoted.
        assert seen_tool_calls == [], f"unexpected tool_calls: {seen_tool_calls!r}"

    asyncio.run(run())


def test_stripper_bounds_unclosed_tool_markup_buffer():
    from tusker_gateway.errors import MalformedToolCallError
    from tusker_gateway.endpoints import _ToolCallStripper

    stripper = _ToolCallStripper()
    assert stripper.feed("<tool_call>") == ""
    with pytest.raises(MalformedToolCallError):
        stripper.feed("x" * stripper._MAX_PENDING_CHARS)


def test_stripper_bounds_time_spent_buffering_tool_markup():
    import time

    from tusker_gateway.errors import MalformedToolCallError
    from tusker_gateway.endpoints import _ToolCallStripper

    stripper = _ToolCallStripper()
    assert stripper.feed("<tool_call>") == ""
    stripper._pending_started_at = time.monotonic() - stripper._MAX_PENDING_SECONDS - 1
    with pytest.raises(MalformedToolCallError):
        stripper.feed("still incomplete")


@pytest.mark.asyncio
async def test_stream_normalizer_deduplicates_native_call_and_finishes_as_tool_call():
    """A native call plus XML text in one event must be emitted once."""
    import json

    async def stream():
        payload = {
            "choices": [{
                "index": 0,
                "delta": {
                    "role": "assistant",
                    "content": (
                        "I will run that. "
                        "<function=bash><parameter=command>ls</parameter></function>"
                    ),
                    "tool_calls": [{
                        "id": "native-1",
                        "type": "function",
                        "function": {"name": "bash", "arguments": '{"command":"ls"}'},
                    }],
                },
                "finish_reason": "stop",
            }],
        }
        yield f"data: {json.dumps(payload)}\n\n".encode()
        yield b"data: [DONE]\n\n"

    from tusker_gateway.endpoints import _normalize_stream

    frames = []
    async for raw in _normalize_stream(stream(), provider="test", model="m"):
        text = raw.strip()
        if not text.startswith(b"data: ") or text == b"data: [DONE]":
            continue
        frames.append(json.loads(text[len(b"data: "):]))

    tool_deltas = []
    content = []
    finish_reasons = []
    for frame in frames:
        for choice in frame.get("choices", []):
            delta = choice.get("delta", {}) or {}
            if delta.get("content"):
                content.append(delta["content"])
            if delta.get("tool_calls"):
                tool_deltas.extend(delta["tool_calls"])
            if choice.get("finish_reason"):
                finish_reasons.append(choice["finish_reason"])

    assert "<function" not in "".join(content)
    assert len(tool_deltas) == 1
    assert tool_deltas[0]["id"] == "native-1"
    assert finish_reasons == ["tool_calls"]


@pytest.mark.asyncio
async def test_stream_normalizer_deduplicates_provider_terminal_frames():
    """Provider duplicate finish/DONE events must not confuse OMP."""
    import json

    async def stream():
        yield b'data: {"choices":[{"delta":{"content":"hello"}}]}\n\n'
        yield b'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}\n\n'
        # OpenRouter can emit a second usage-bearing terminal event and
        # another sentinel after the normal terminal event.
        yield b'data: {"choices":[{"delta":{},"finish_reason":"stop"}],"usage":{"total_tokens":1}}\n\n'
        yield b"data: [DONE]\n\n"
        yield b"data: [DONE]\n\n"

    from tusker_gateway.endpoints import _normalize_stream

    frames = []
    async for raw in _normalize_stream(stream(), provider="test", model="m"):
        stripped = raw.strip()
        if not stripped.startswith(b"data: "):
            continue
        if stripped == b"data: [DONE]":
            frames.append("done")
            continue
        frames.append(json.loads(stripped[len(b"data: "):]))

    finish_reasons = [
        choice.get("finish_reason")
        for frame in frames
        if isinstance(frame, dict)
        for choice in frame.get("choices", [])
        if choice.get("finish_reason")
    ]
    assert finish_reasons == ["stop"]
    assert "done" not in frames


@pytest.mark.asyncio
async def test_stream_normalizer_buffers_split_json_tool_wrapper():
    """A JSON wrapper must not emit its payload before the closing tag."""
    import json

    async def stream():
        for content in (
            'before <tool_call>{"name":"bash","args":',
            "{}",
            '}</tool_call> after',
        ):
            payload = {"choices": [{"delta": {"content": content}}]}
            yield f"data: {json.dumps(payload)}\n\n".encode()
        yield b'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}\n\n'
        yield b"data: [DONE]\n\n"

    from tusker_gateway.endpoints import _normalize_stream

    content_parts = []
    tool_calls = []
    async for raw in _normalize_stream(stream(), provider="test", model="m"):
        line = raw.strip()
        if not line.startswith(b"data: ") or line == b"data: [DONE]":
            continue
        obj = json.loads(line[len(b"data: "):])
        for choice in obj.get("choices", []):
            delta = choice.get("delta", {}) or {}
            if delta.get("content"):
                content_parts.append(delta["content"])
            if delta.get("tool_calls"):
                tool_calls.extend(delta["tool_calls"])

    assert "<tool_call>" not in "".join(content_parts)
    assert "before" in "".join(content_parts)
    assert "after" in "".join(content_parts)
    assert tool_calls[0]["function"]["name"] == "bash"


@pytest.mark.asyncio
async def test_stream_normalizer_handles_id_suffixed_omp_dots_tool_wrapper():
    """OMP/DOTS wrapper markup is buffered and promoted exactly once."""
    import json

    async def stream():
        for content in (
            "before <tool_calls:abc123><tool_call:abc123>bash<tool_sep:abc123>",
            "<arg_key:abc123>command</arg_key:abc123>"
            "<arg_value:abc123>ls -la</arg_value:abc123>",
            "</tool_call:abc123></tool_calls:abc123> after",
        ):
            payload = {"choices": [{"delta": {"content": content}}]}
            yield f"data: {json.dumps(payload)}\n\n".encode()
        yield b'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}\n\n'
        yield b"data: [DONE]\n\n"

    from tusker_gateway.endpoints import _normalize_stream

    content_parts = []
    tool_calls = []
    finish_reasons = []
    async for raw in _normalize_stream(stream(), provider="test", model="m"):
        line = raw.strip()
        if not line.startswith(b"data: ") or line == b"data: [DONE]":
            continue
        obj = json.loads(line[len(b"data: "):])
        for choice in obj.get("choices", []):
            delta = choice.get("delta", {}) or {}
            if delta.get("content"):
                content_parts.append(delta["content"])
            if delta.get("tool_calls"):
                tool_calls.extend(delta["tool_calls"])
            if choice.get("finish_reason"):
                finish_reasons.append(choice["finish_reason"])

    assert "<tool_call" not in "".join(content_parts)
    assert "before" in "".join(content_parts)
    assert "after" in "".join(content_parts)
    assert len(tool_calls) == 1
    assert tool_calls[0]["function"]["name"] == "bash"
    assert json.loads(tool_calls[0]["function"]["arguments"]) == {"command": "ls -la"}
    assert finish_reasons == ["tool_calls"]


@pytest.mark.asyncio
async def test_stream_normalizer_emits_tool_calls_when_opener_split(client):
    """If the <function=bash> opener arrives split across two SSE fragments
    (``<functi`` + ``on=bash>``), the stripper must reassemble it, buffer
    the body, and promote it to a structured delta.tool_calls frame on
    close.
    """
    async def split_opener_stream(*args, **kwargs):
        yield (
            b'data: {"choices":[{"index":0,"delta":{"role":"assistant",'
            b'"content":"I will run that.\\n\\n"},"finish_reason":null}]}\n\n'
        )
        # Opener split across two deltas.
        yield (
            b'data: {"choices":[{"index":0,"delta":{'
            b'"content":"<functi"},"finish_reason":null}]}\n\n'
        )
        yield (
            b'data: {"choices":[{"index":0,"delta":{'
            b'"content":"on=bash>"},"finish_reason":null}]}\n\n'
        )
        yield (
            b'data: {"choices":[{"index":0,"delta":{'
            b'"content":"\\n<parameter=command>ls</parameter>\\n</function>"},'
            b'"finish_reason":null}]}\n\n'
        )
        yield (
            b'data: {"choices":[{"index":0,"delta":{},'
            b'"finish_reason":"stop"}]}\n\n'
        )
        yield b'data: [DONE]\n\n'

    with patch("tusker_gateway.endpoints.PassthroughClient.chat", new_callable=AsyncMock) as mock_chat:
        mock_chat.return_value = split_opener_stream()
        resp = await client.post(
            "/v1/chat/completions",
            json={
                "model": "hermes-code",
                "messages": [{"role": "user", "content": "ls please"}],
                "stream": True,
            },
            headers=HEADERS_AUTH,
        )
        assert resp.status == 200
        body = await resp.read()

    text = body.decode("utf-8", errors="replace")
    import json as _json
    tool_calls = []
    for line in text.splitlines():
        if not line.startswith("data: ") or line.strip() == "data: [DONE]":
            continue
        try:
            obj = _json.loads(line[len("data: "):])
            for ch in obj.get("choices", []):
                tc = ch.get("delta", {}).get("tool_calls")
                if isinstance(tc, list):
                    tool_calls.extend(tc)
        except Exception:
            continue

    assert tool_calls, f"no tool_calls emitted for split-opener shape: {text!r}"
    fn = tool_calls[0]["function"]
    assert fn["name"] == "bash"
    args = _json.loads(fn["arguments"]) if isinstance(fn["arguments"], str) else fn["arguments"]
    assert args.get("command") == "ls"


@pytest.mark.asyncio
async def test_stream_normalizer_emits_tool_calls_when_param_tag_split(client):
    """If a ``<parameter=command>`` tag is split across two SSE fragments
    (``<par`` + ``ameter=command>``), the stripper must reassemble it and
    still promote the block to a structured delta.tool_calls frame with
    the parsed command argument.
    """
    async def split_param_stream(*args, **kwargs):
        yield (
            b'data: {"choices":[{"index":0,"delta":{"role":"assistant",'
            b'"content":"<function=bash>\\n<par"},"finish_reason":null}]}\n\n'
        )
        yield (
            b'data: {"choices":[{"index":0,"delta":{'
            b'"content":"ameter=command>ls\\n</parameter>\\n</function>"},'
            b'"finish_reason":null}]}\n\n'
        )
        yield (
            b'data: {"choices":[{"index":0,"delta":{},'
            b'"finish_reason":"stop"}]}\n\n'
        )
        yield b'data: [DONE]\n\n'

    with patch("tusker_gateway.endpoints.PassthroughClient.chat", new_callable=AsyncMock) as mock_chat:
        mock_chat.return_value = split_param_stream()
        resp = await client.post(
            "/v1/chat/completions",
            json={
                "model": "hermes-code",
                "messages": [{"role": "user", "content": "ls"}],
                "stream": True,
            },
            headers=HEADERS_AUTH,
        )
        assert resp.status == 200
        body = await resp.read()

    text = body.decode("utf-8", errors="replace")
    import json as _json
    tool_calls = []
    for line in text.splitlines():
        if not line.startswith("data: ") or line.strip() == "data: [DONE]":
            continue
        try:
            obj = _json.loads(line[len("data: "):])
            for ch in obj.get("choices", []):
                tc = ch.get("delta", {}).get("tool_calls")
                if isinstance(tc, list):
                    tool_calls.extend(tc)
        except Exception:
            continue

    assert tool_calls, f"no tool_calls emitted for split-param shape: {text!r}"
    fn = tool_calls[0]["function"]
    assert fn["name"] == "bash"
    args = _json.loads(fn["arguments"]) if isinstance(fn["arguments"], str) else fn["arguments"]
    assert args.get("command") == "ls"


@pytest.mark.asyncio
async def test_stream_normalizer_injects_finish_when_upstream_omits_it(client):
    """If the upstream stream ends without a finish_reason chunk, the gateway
    must synthesize one so OMP doesn't report
    'stream closed before a finish_reason was received'.
    """
    async def no_finish_stream(*args, **kwargs):
        # Upstream emits content but never sends finish_reason — simulates
        # a provider that drops the connection after content.
        yield (
            b'data: {"choices":[{"index":0,"delta":{"role":"assistant",'
            b'"content":"Hello world"}}]}\n\n'
        )
        # Stream ends here — no finish_reason chunk, no [DONE].

    with patch("tusker_gateway.endpoints.PassthroughClient.chat", new_callable=AsyncMock) as mock_chat:
        mock_chat.return_value = no_finish_stream()
        resp = await client.post(
            "/v1/chat/completions",
            json={
                "model": "hermes-code",
                "messages": [{"role": "user", "content": "say hi"}],
                "stream": True,
            },
            headers=HEADERS_AUTH,
        )
        assert resp.status == 200
        body = await resp.read()

    text = body.decode("utf-8", errors="replace")
    # Content must be present.
    assert '"content": "Hello world"' in text
    # A finish_reason: "stop" chunk must be present even though the
    # upstream never sent one.
    assert '"finish_reason": "stop"' in text
    # [DONE] sentinel must still be present.
    assert b"data: [DONE]" in body


@pytest.mark.asyncio
async def test_stream_normalizer_discards_final_unterminated_data_event(caplog):
    """EOF does not complete an SSE event; only a blank line dispatches it."""
    from tusker_gateway.endpoints import _normalize_stream

    async def source():
        yield (
            b'data: {"choices":[{"index":0,"delta":{"content":"complete"},'
            b'"finish_reason":"stop"}]}\n\n'
        )
        yield (
            b'data: {"choices":[{"index":0,"delta":{"content":"truncated"},'
            b'"finish_reason":null}]}'
        )

    frames = [frame async for frame in _normalize_stream(source(), provider="test", model="m")]
    body = b"".join(frames)

    assert b'"content": "complete"' in body
    assert b'"content": "truncated"' not in body
    assert b'"finish_reason": "stop"' in body
    assert any("dropping unterminated upstream SSE tail" in r.getMessage() for r in caplog.records)


@pytest.mark.asyncio
async def test_stream_normalizer_discards_unterminated_done_sentinel(caplog):
    """Even [DONE] must be terminated as an SSE event before it is accepted."""
    from tusker_gateway.endpoints import _normalize_stream

    async def source():
        yield b'data: {"choices":[{"index":0,"delta":{"content":"complete"},"finish_reason":"stop"}]}\n\n'
        yield b"data: [DONE]"

    body = b"".join([frame async for frame in _normalize_stream(source(), provider="test", model="m")])

    assert b'"content": "complete"' in body
    assert b'"finish_reason": "stop"' in body
    assert any("dropping unterminated upstream SSE tail" in r.getMessage() for r in caplog.records)


@pytest.mark.asyncio
async def test_stream_normalizer_preserves_opening_id_on_idless_continuation():
    """A provider that opens a tool call with an id and then sends further
    deltas with no id must keep the opening id on every subsequent delta.

    Before the fix to ``_normalize_native_stream_tool_calls``, the
    continuation delta received a fresh synthesized id (``call_stream_0_N``)
    because the wrap only checked the *current* delta's id field. A
    downstream eventsource client assembling by (choice, index) would then
    see one call with two ids and reject the stream as malformed.
    """
    from tusker_gateway.endpoints import _assemble_stream_tool_calls, _normalize_stream

    def make_frame(call):
        payload = {
            "choices": [{
                "index": 0,
                "delta": {"tool_calls": [call]},
                "finish_reason": None,
            }],
        }
        return f"data: {json.dumps(payload)}\n\n".encode()

    async def native_stream():
        # Opening delta carries id and the first half of the arguments.
        yield make_frame({
            "index": 0,
            "id": "call_split_a",
            "type": "function",
            "function": {"name": "bash", "arguments": '{"command":"'},
        })
        # Continuation delta: same index, no id, no name, the rest of the args.
        yield make_frame({
            "index": 0,
            "function": {"arguments": 'ls"}'},
        })
        yield b'data: {"choices":[{"delta":{},"finish_reason":"tool_calls"}]}\n\n'
        yield b"data: [DONE]\n\n"

    frames = [
        frame
        async for frame in _normalize_stream(native_stream(), provider="test", model="test")
    ]
    ids_seen = []
    for frame in frames:
        if not frame.startswith(b"data: {"):
            continue
        payload = json.loads(frame[len(b"data: "):])
        for choice in payload.get("choices", []):
            for call in (choice.get("delta") or {}).get("tool_calls") or []:
                ids_seen.append(call.get("id"))

    # Every delta of the same call must carry the opening id, never a
    # synthesized ``call_stream_*`` substitution.
    assert all(i == "call_split_a" for i in ids_seen), ids_seen

    assembled = _assemble_stream_tool_calls(frames)
    assert [call["id"] for call in assembled] == ["call_split_a"]
    assert json.loads(assembled[0]["function"]["arguments"]) == {"command": "ls"}
