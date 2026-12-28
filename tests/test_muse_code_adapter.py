from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest

from tusker_gateway.errors import BadRequestError, ProviderError
from tusker_gateway.provider_adapters.muse_code import (
    MuseCodeCLIAdapter,
    _ALLOWED_MODELS,
    _error_kind,
)


class _FakeProcess:
    def __init__(self, stdout: bytes = b"", stderr: bytes = b"", returncode: int = 0):
        self._stdout = stdout
        self._stderr = stderr
        self.returncode = returncode
        self.pid = 43210

    async def communicate(self, _input: bytes | None = None):
        return self._stdout, self._stderr

    async def wait(self):
        return self.returncode


def _events(*payloads: dict[str, Any]) -> bytes:
    return b"".join(json.dumps(p).encode() + b"\n" for p in payloads)


def _tool(name: str = "ping"):
    return {"type": "function", "function": {
        "name": name,
        "description": "Ping the caller.",
        "parameters": {"type": "object", "properties": {"value": {"type": "integer"}}},
    }}


def test_unsupported_model_is_rejected():
    with pytest.raises(BadRequestError):
        asyncio.run(MuseCodeCLIAdapter().chat(
            provider="muse-code-cli", model="muse-ember-9.9",
            messages=[{"role": "user", "content": "hi"}],
        ))


def test_missing_executable_is_a_provider_error():
    with patch("tusker_gateway.provider_adapters.muse_code.shutil.which", return_value=None):
        with pytest.raises(ProviderError) as excinfo:
            asyncio.run(MuseCodeCLIAdapter().chat(
                provider="muse-code-cli", model="muse-ember-1.1",
                messages=[{"role": "user", "content": "hi"}],
            ))
    assert excinfo.value.code == "muse_code_cli_unavailable"


def test_allowed_models_cover_the_expected_slugs():
    assert _ALLOWED_MODELS == {
        "muse-ember-1.1", "muse-spark-1.3", "muse-wonder-1.0", "muse-spark-1.2",
    }


def test_error_kind_classifies_quota_and_auth():
    assert _error_kind("you have hit your usage limit") == "muse_code_quota_exhausted"
    assert _error_kind("not logged in") == "muse_code_auth_required"
    assert _error_kind("something else entirely") is None


def test_text_completion_collects_deltas_and_usage():
    stdout = _events(
        {"payload_type": "run.output.delta", "payload": {"text": "hello "}},
        {"payload_type": "run.output.delta", "payload": {"text": "world"}},
        {"payload_type": "run.usage", "payload": {"models": [
            {"input_tokens": 10, "output_tokens": 4},
        ]}},
        {"payload_type": "run.terminal.completed", "payload": {"text": "hello world"}},
    )
    with patch("tusker_gateway.provider_adapters.muse_code.shutil.which", return_value="/usr/bin/muse"), \
         patch("tusker_gateway.provider_adapters.muse_code.asyncio.create_subprocess_exec",
               return_value=_FakeProcess(stdout=stdout)) as spawn:
        result = asyncio.run(MuseCodeCLIAdapter().chat(
            provider="muse-code-cli", model="muse-ember-1.1",
            messages=[{"role": "user", "content": "hi"}],
        ))
    assert result["choices"][0]["message"]["content"] == "hello world"
    assert result["usage"] == {"prompt_tokens": 10, "completion_tokens": 4, "total_tokens": 14}
    command = spawn.call_args[0]
    assert "--json" in command and "--preset" in command
    assert command[command.index("--model") + 1] == "muse-ember-1.1"


def test_image_blocks_are_passed_to_the_cli_as_files():
    """Image parts become ``--image`` files the Muse CLI can attach."""
    png = ("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQ"
           "AAAABJRU5ErkJggg==")
    stdout = _events({"payload_type": "run.terminal.completed", "payload": {"text": "Salmon"}})
    seen: dict[str, bytes] = {}

    def fake_spawn(*command, **kwargs):
        # Capture the attachment while the request-scoped scratch dir still
        # exists; it is removed with the request.
        path = Path(command[command.index("--image") + 1])
        seen["path"] = str(path)
        seen["bytes"] = path.read_bytes()
        return _FakeProcess(stdout=stdout)

    with patch("tusker_gateway.provider_adapters.muse_code.shutil.which", return_value="/usr/bin/muse"), \
         patch("tusker_gateway.provider_adapters.muse_code.asyncio.create_subprocess_exec",
               side_effect=fake_spawn) as spawn:
        result = asyncio.run(MuseCodeCLIAdapter().chat(
            provider="muse-code-cli", model="muse-ember-1.1",
            messages=[{"role": "user", "content": [
                {"type": "text", "text": "What color?"},
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{png}"}},
            ]}],
        ))
    assert result["choices"][0]["message"]["content"] == "Salmon"
    assert seen["path"].endswith(".png")
    assert seen["bytes"][:4] == b"\x89PNG"
    # The scratch dir is removed with the request, so no image bytes survive it.
    assert not Path(seen["path"]).exists()


def test_tool_call_from_call_file_becomes_a_tool_completion():
    def fake_spawn(*command, **kwargs):
        call_file = kwargs["env"]["TUSKER_MCP_CALL_FILE"]
        with open(call_file, "w", encoding="utf-8") as handle:
            json.dump({"id": "call_abc", "name": "ping", "arguments": {"value": 7}}, handle)
        return _FakeProcess(stdout=_events())

    with patch("tusker_gateway.provider_adapters.muse_code.shutil.which", return_value="/usr/bin/muse"), \
         patch("tusker_gateway.provider_adapters.muse_code.asyncio.create_subprocess_exec",
               side_effect=fake_spawn):
        result = asyncio.run(MuseCodeCLIAdapter().chat(
            provider="muse-code-cli", model="muse-ember-1.1",
            messages=[{"role": "user", "content": "call ping"}],
            tools=[_tool()],
        ))
    choice = result["choices"][0]
    assert choice["finish_reason"] == "tool_calls"
    call = choice["message"]["tool_calls"][0]
    assert call["function"]["name"] == "ping"
    assert json.loads(call["function"]["arguments"]) == {"value": 7}


def test_nonzero_exit_is_a_provider_error():
    with patch("tusker_gateway.provider_adapters.muse_code.shutil.which", return_value="/usr/bin/muse"), \
         patch("tusker_gateway.provider_adapters.muse_code.asyncio.create_subprocess_exec",
               return_value=_FakeProcess(stderr=b"not logged in", returncode=1)):
        with pytest.raises(ProviderError) as excinfo:
            asyncio.run(MuseCodeCLIAdapter().chat(
                provider="muse-code-cli", model="muse-ember-1.1",
                messages=[{"role": "user", "content": "hi"}],
            ))
    assert excinfo.value.code == "muse_code_auth_required"


def test_streaming_yields_openai_chunks():
    stdout = _events(
        {"payload_type": "run.output.delta", "payload": {"text": "hi"}},
    )
    with patch("tusker_gateway.provider_adapters.muse_code.shutil.which", return_value="/usr/bin/muse"), \
         patch("tusker_gateway.provider_adapters.muse_code.asyncio.create_subprocess_exec",
               return_value=_FakeProcess(stdout=stdout)):

        async def run() -> list[bytes]:
            stream = await MuseCodeCLIAdapter().chat(
                provider="muse-code-cli", model="muse-ember-1.1",
                messages=[{"role": "user", "content": "hi"}], stream=True,
            )
            return [frame async for frame in stream]

        frames = asyncio.run(run())
    assert frames[-1] == b"data: [DONE]\n\n"
    assert b'"content": "hi"' in frames[0]
