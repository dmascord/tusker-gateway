"""Process-backed adapter for the official Muse Code CLI.

The adapter drives the real ``muse`` binary in headless mode and bridges the
client's declared tools through a request-scoped stdio MCP server
(:mod:`tusker_gateway.provider_adapters.mcp_stdio`), which publishes the tool
call to a request-scoped file the gateway polls. ``--trust-workspace`` is
required because Muse refuses to start an MCP server in an untrusted
workspace; the run itself stays in the request-scoped scratch directory and
``--no-foreign-personal-context`` keeps the operator's personal rules out of
the prompt.
"""
from __future__ import annotations

import asyncio
import json
import os
import shutil
import signal
import sys
import tempfile
from pathlib import Path
from typing import Any

from tusker_gateway.errors import BadRequestError, ProviderError
from tusker_gateway.provider_adapters.claude_code import _normalise_tools, _prompt
from tusker_gateway.sse import format_openai_chunk, sse_done, sse_frame

_ALLOWED_MODELS = frozenset({"muse-ember-1.1", "muse-spark-1.3", "muse-wonder-1.0", "muse-spark-1.2"})


_QUOTA_MARKERS = (
    "quota", "rate limit", "rate_limit", "usage limit", "allowance exhausted",
    "too many requests", "out of credits", "insufficient credits",
)
_AUTH_MARKERS = (
    "not logged in", "login required", "please log in", "unauthorized",
    "authentication required", "authentication failed", "invalid api key",
    "missing api key", "no api key", "credential", "token expired",
    "client_attestation_denied",
)


def _error_kind(*parts: bytes | str) -> str | None:
    """Classify a Muse failure as a quota, auth, or generic provider failure."""
    text = " ".join(p.decode("utf-8", "replace") if isinstance(p, bytes) else p for p in parts).lower()
    if any(marker in text for marker in _QUOTA_MARKERS):
        return "muse_code_quota_exhausted"
    if any(marker in text for marker in _AUTH_MARKERS):
        return "muse_code_auth_required"
    return None


def _completion(model: str, text: str, usage: dict[str, Any] | None = None) -> dict[str, Any]:
    usage = usage or {}
    inp = int(usage.get("input_tokens", 0) or 0)
    out = int(usage.get("output_tokens", 0) or 0)
    return {"id": "muse-code-cli", "object": "chat.completion", "model": model,
            "choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": inp, "completion_tokens": out, "total_tokens": inp + out}}


def _cli_env() -> dict[str, str]:
    """Minimal child environment: no gateway or provider secrets leak to the CLI.

    ``HOME`` points at the runtime home that holds the Muse credential
    (``~/.config/muse/auth.json``), so the CLI finds the subscription login the
    worker pod seeded. The credential file itself is never copied into the
    request-scoped scratch directory and never appears in the child
    environment.
    """
    home = os.environ.get("MUSE_CLI_HOME") or os.environ.get("HOME") or "/home/tusker"
    return {
        "PATH": os.environ.get("PATH", "/usr/local/bin:/usr/bin:/bin"),
        "HOME": home,
        "LANG": os.environ.get("LANG", "C.UTF-8"),
        "LC_ALL": os.environ.get("LC_ALL", "C.UTF-8"),
        "TMPDIR": os.environ.get("TMPDIR", "/tmp"),
        "USER": os.environ.get("USER", ""),
        # The CLI reads its subscription login from ~/.config/muse/auth.json.
        "XDG_CONFIG_HOME": os.environ.get("XDG_CONFIG_HOME") or os.path.join(home, ".config"),
    }


def _usage(payload: dict[str, Any]) -> dict[str, Any]:
    """Sum the per-model token counters Muse reports in ``run.usage``."""
    models = payload.get("models")
    if not isinstance(models, list):
        return {}
    inp = out = 0
    for entry in models:
        if not isinstance(entry, dict):
            continue
        inp += int(entry.get("input_tokens", 0) or 0)
        out += int(entry.get("output_tokens", 0) or 0)
    return {"input_tokens": inp, "output_tokens": out}


def _tool_completion(model: str, call: dict[str, Any]) -> dict[str, Any]:
    return {"id": f"chatcmpl-{str(call['id']).removeprefix('call_')}", "object": "chat.completion", "model": model,
            "choices": [{"index": 0, "message": {"role": "assistant", "content": None, "tool_calls": [{
                "id": str(call["id"]), "type": "function", "function": {"name": call["name"],
                "arguments": json.dumps(call["arguments"], ensure_ascii=False, separators=(",", ":"))}}]},
                "finish_reason": "tool_calls"}], "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}}


class MuseCodeCLIAdapter:
    """Invoke ``muse exec`` with a request-scoped MCP bridge."""
    def __init__(self, *, executable: str | None = None) -> None:
        self._executable = executable

    async def chat(self, *, provider: str, model: str, messages: list[dict[str, Any]], stream: bool = False,
                   tools: list[dict[str, Any]] | None = None, tool_choice: Any = None) -> dict[str, Any] | Any:
        cli_model = model.rsplit("/", 1)[-1]
        if cli_model not in _ALLOWED_MODELS:
            raise BadRequestError("Muse Code CLI model is not supported", code="unsupported_model")
        executable = self._executable or os.environ.get("TUSKER_MUSE_CODE_PATH") or "muse"
        resolved = shutil.which(executable)
        if not resolved:
            raise ProviderError("Muse Code CLI is not installed", code="muse_code_cli_unavailable")
        manifest = _normalise_tools(tools, tool_choice)
        prompt = _prompt(
            messages, has_tools=bool(manifest), tool_choice=tool_choice,
            allow_images=True, provider_label="muse-code-cli",
        )
        if manifest:
            listing = "\n".join(
                f"- {tool['mcp_name']}: {tool['name']} — {tool['description']}".rstrip(" —")
                for tool in manifest
            )
            prompt += (
                "\n\n<gateway_mcp_tools>The tools above are exposed to you by an MCP server "
                "named gateway, so the tool you must call is named "
                "mcp__gateway__<mcp_name>:\n" + listing +
                "\nCall the tool by its mcp__gateway__ name with the arguments in its schema.</gateway_mcp_tools>"
            )
        temp_dir = Path(tempfile.mkdtemp(prefix="tusker-muse-code-"))
        from tusker_gateway.provider_adapters.claude_code import _image_attachments
        image_paths = _image_attachments(messages, temp_dir, provider_label="muse-code-cli")
        manifest_file = temp_dir / "tools.json"
        call_file = temp_dir / "tool-call.json"
        manifest_file.write_text(json.dumps(manifest, ensure_ascii=False), encoding="utf-8")
        env = _cli_env()
        env["TUSKER_MCP_MANIFEST"] = str(manifest_file)
        env["TUSKER_MCP_CALL_FILE"] = str(call_file)
        command = [resolved, "exec", "--json", "--preset", "empty", "--approval-mode", "never",
                   "--contributor-mode", "off", "--no-session-log", "--trust-workspace",
                   "--no-foreign-personal-context", "--model", cli_model]
        if manifest:
            config = {"command": sys.executable, "args": ["-m", "tusker_gateway.provider_adapters.mcp_stdio"],
                      "env": {"TUSKER_MCP_MANIFEST": "${TUSKER_MCP_MANIFEST}", "TUSKER_MCP_CALL_FILE": "${TUSKER_MCP_CALL_FILE}"}}
            command += ["-c", "mcpServers.gateway=" + json.dumps(config, separators=(",", ":"))]
        for image_path in image_paths:
            command.extend(["--image", image_path])
        command.append(prompt)
        proc = None
        try:
            proc = await asyncio.create_subprocess_exec(*command, stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE, env=env, cwd=temp_dir, start_new_session=True)
            communicate = asyncio.create_task(proc.communicate())
            call_task = asyncio.create_task(self._wait_call(call_file, communicate)) if manifest else None
            timeout = max(1.0, float(os.environ.get("TUSKER_MUSE_CODE_TIMEOUT_SECS", "600")))
            done, _ = await asyncio.wait({communicate, *( [call_task] if call_task else [])}, timeout=timeout,
                                         return_when=asyncio.FIRST_COMPLETED)
            call = call_task.result() if call_task and call_task in done else None
            if call is None and call_task is not None:
                # The child may publish the call and exit in the same tick, so
                # re-read the channel once after the process finished.
                call = await self._read_call(call_file)
            if call is not None:
                await self._stop(proc)
                communicate.cancel()
                if not isinstance(call.get("name"), str) or not isinstance(call.get("arguments"), dict):
                    raise ProviderError(
                        "Muse Code CLI returned an invalid tool request",
                        code="invalid_upstream_response",
                    )
                result = _tool_completion(model, call)
                return self._stream(result) if stream else result
            if communicate not in done:
                await self._stop(proc)
                raise ProviderError("Muse Code CLI request timed out", code="upstream_timeout")
            stdout, stderr = communicate.result()
            if proc.returncode != 0:
                kind = _error_kind(stdout, stderr)
                raise ProviderError("Muse Code CLI request failed", code=kind or "muse_code_cli_failed")
            text_parts: list[str] = []
            usage: dict[str, Any] = {}
            for line in stdout.splitlines():
                try: event = json.loads(line)
                except (ValueError, UnicodeDecodeError): continue
                payload = event.get("payload") if isinstance(event, dict) else None
                typ = event.get("payload_type") if isinstance(event, dict) else None
                if not isinstance(payload, dict): continue
                if typ == "run.output.delta" and isinstance(payload.get("text"), str): text_parts.append(payload["text"])
                elif typ == "run.terminal.completed" and not text_parts and isinstance(payload.get("text"), str): text_parts.append(payload["text"])
                elif typ == "run.usage": usage = _usage(payload)
                elif typ == "run.terminal.failed":
                    kind = _error_kind(str(payload.get("reason") or ""), str(payload.get("text") or ""))
                    raise ProviderError("Muse Code CLI request failed", code=kind or "muse_code_cli_failed")
            result = _completion(model, "".join(text_parts), usage)
            return self._stream(result) if stream else result
        except asyncio.TimeoutError as exc:
            raise ProviderError("Muse Code CLI request timed out", code="upstream_timeout") from exc
        except ProviderError:
            raise
        except OSError as exc:
            raise ProviderError("Could not start Muse Code CLI", code="muse_code_cli_failed") from exc
        finally:
            if proc is not None and proc.returncode is None:
                await self._stop(proc)
            shutil.rmtree(temp_dir, ignore_errors=True)

    @staticmethod
    async def _wait_call(path: Path, process_done: asyncio.Task) -> dict[str, Any] | None:
        while not process_done.done():
            value = await MuseCodeCLIAdapter._read_call(path)
            if value is not None:
                return value
            await asyncio.sleep(.03)
        return await MuseCodeCLIAdapter._read_call(path)

    @staticmethod
    async def _read_call(path: Path) -> dict[str, Any] | None:
        try:
            value = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        return value if isinstance(value, dict) else None

    @staticmethod
    async def _stop(proc: asyncio.subprocess.Process) -> None:
        if proc.returncode is not None: return
        try:
            os.killpg(proc.pid, signal.SIGTERM)
            await asyncio.wait_for(proc.wait(), 3)
        except (ProcessLookupError, asyncio.TimeoutError):
            try: os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError: pass
            await proc.wait()

    @staticmethod
    def _stream(completion: dict[str, Any]):
        async def events():
            msg = completion["choices"][0]["message"]
            if msg.get("tool_calls"):
                call = msg["tool_calls"][0]
                yield sse_frame({"id": completion["id"], "object": "chat.completion.chunk", "model": completion["model"], "choices": [{"index": 0, "delta": {"tool_calls": [{"index": 0, **call}]}, "finish_reason": "tool_calls"}]})
            else:
                yield sse_frame(format_openai_chunk(content=msg.get("content", ""), model=completion["model"]))
            yield sse_done()
        return events()
