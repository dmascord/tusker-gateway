"""OpenCode CLI provider transport with isolated gateway tool proxies.

Requests run either against a long-lived ``opencode serve`` (warm) or against a
private per-request server (``--standalone``). The warm server owns provider and
session state, so it removes per-request startup; because its MCP configuration
is fixed when it starts, the shared bridge resolves each request's tools through
a broker pointer (see ``mcp_stdio``).
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import shutil
import sys
import tempfile
from collections.abc import AsyncGenerator, AsyncIterator
from pathlib import Path
from typing import Any

from tusker_gateway.errors import (
    BadRequestError,
    ProviderAuthError,
    ProviderError,
    ProviderModelRetiredError,
    ProviderRouteDisabledError,
    RateLimitError,
)
from tusker_gateway.provider_adapters.claude_code import (
    _has_image_parts,
    _image_attachments,
    _normalise_tools,
    _prompt,
    _read_tool_call,
    _stop_process,
)
from tusker_gateway.provider_adapters.claude_code import ClaudeCodeCLIAdapter

from tusker_gateway.provider_adapters.mcp_broker import _clear_broker, _point_broker
from tusker_gateway.sse import format_openai_chunk, sse_done, sse_frame
from tusker_gateway.provider_adapters.cli_streaming import CLI_STREAM_READ_LIMIT

logger = logging.getLogger(__name__)


def _enabled() -> bool:
    return os.environ.get("TUSKER_OPENCODE_CLI_ENABLED", "").strip().lower() in {
        "1", "true", "yes", "on",
    }


def _model_for_cli(model: str) -> str:
    value = model if "/" in model else f"opencode/{model}"
    parts = value.split("/")
    if (
        len(parts) != 2
        or parts[0] != "opencode"
        or not parts[1]
        or parts[1] in {".", ".."}
        or parts[1].startswith("-")
        or any(not (ch.isalnum() or ch in "._-") for ch in parts[1])
    ):
        raise BadRequestError("Invalid OpenCode CLI model identifier", code="unsupported_model")
    return value


# --- warm server path -------------------------------------------------------
#
# ``opencode run --standalone`` starts a private HTTP server per request; a
# long-lived server keeps provider, auth, and session state warm, which is worth
# seconds on a trivial turn. Its MCP configuration is fixed when the server
# starts, so tool requests resolve their manifest through the shared bridge
# pointer and run one at a time.

_WARM_SERVICE_URL: str | None = None
_WARM_SERVICE_LOCK = asyncio.Lock()
_WARM_REQUEST_LOCK = asyncio.Lock()
_WARM_IDLE_TASK: asyncio.Task[None] | None = None
_WARM_LAST_USE = 0.0
_SERVICE_URL_RE = re.compile(r"https?://[^\s\"']+")


def _warm_enabled() -> bool:
    return os.environ.get("TUSKER_OPENCODE_WARM_ENABLED", "1").strip().lower() in {
        "1", "true", "yes", "on",
    }


def _warm_broker_dir() -> Path:
    override = os.environ.get("TUSKER_OPENCODE_WARM_BROKER_DIR", "").strip()
    return Path(override) if override else Path(tempfile.gettempdir()) / "tusker-opencode-broker"


def _warm_idle_secs() -> float:
    try:
        return max(0.0, float(os.environ.get("TUSKER_OPENCODE_WARM_IDLE_SECS", "300")))
    except ValueError:
        return 300.0


def _service_url(output: bytes) -> str | None:
    match = _SERVICE_URL_RE.search(output.decode("utf-8", errors="replace"))
    return match.group(0).rstrip("/") if match else None


def _warm_bridge_config(broker_dir: Path) -> dict[str, Any]:
    """MCP config for the shared warm server: one bridge, request-scoped tools."""
    return {"mcp": {"servers": {"gateway": {
        "type": "local",
        "command": [sys.executable, "-m", "tusker_gateway.provider_adapters.mcp_stdio"],
        "environment": {"TUSKER_MCP_BROKER_DIR": str(broker_dir)},
        "enabled": True,
        "timeout": 120000,
    }}}}


def _image_modality_config(cli_model: str) -> dict[str, Any]:
    """Override stale OpenCode registry image metadata for a model.

    OpenCode v2.4.2 declares some vision-capable Zen models (notably
    ``opencode/big-pickle``) as text-only, so the CLI drops attached images
    unless the request config explicitly widens the model's input modalities.
    The modality qualification probe still verifies actual image support.
    """
    _, model_id = cli_model.split("/", 1)
    return {
        "provider": {
            "opencode": {
                "models": {
                    model_id: {
                        "modalities": {
                            "input": ["text", "image"],
                            "output": ["text"],
                        },
                    },
                },
            },
        },
    }


def _no_builtin_tools_config() -> dict[str, Any]:
    """Disable OpenCode's built-in agent tools for tool-less requests.

    The default ``build`` agent exposes shell/read/edit/web tools against the
    isolated request directory even when the caller declared no gateway tools.
    Those local tools must not run for plain gateway requests or modality
    probes: a model can otherwise spend the whole attempt budget on a shell
    inspection loop (big-pickle did this while reading an attached probe PNG),
    and the worker filesystem is outside the client's requested tool surface.
    """
    return {
        "permissions": [
            {"action": "*", "resource": "*", "effect": "deny"},
        ],
    }


def _write_project_config(directory: Path, config: dict[str, Any]) -> None:
    """Write the request or warm-server MCP config where OpenCode reads it."""
    (directory / "opencode.json").write_text(
        json.dumps(config, separators=(",", ":")), encoding="utf-8",
    )


async def _run_cli_tool(
    binary: str, args: list[str], env: dict[str, str], *, timeout: float = 30.0,
    cwd: Path | None = None,
) -> tuple[int, bytes, bytes]:
    """Run a short-lived control command (service lifecycle, session control).

    ``cwd`` is inherited by any daemon the command starts: ``service start``
    launches the shared warm server, so it must run from the broker directory
    rather than the gateway's source tree.
    """
    proc = await asyncio.create_subprocess_exec(
        binary, *args,
        stdin=asyncio.subprocess.DEVNULL,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
        env=env,
        cwd=cwd,
        start_new_session=True,
    )
    try:
        stdout, stderr = await asyncio.wait_for(proc.communicate(), timeout)
    except asyncio.TimeoutError:
        await _stop_process(proc)
        return 124, b"", b""
    return proc.returncode if proc.returncode is not None else 0, stdout, stderr


# Deterministic model-level rejections: the CLI (or its upstream) says the
# model itself is gone, identically on every request. Mapping these to a
# retired-model error lets the gateway's permanent-failure marker prune the
_MODEL_REJECTION_RE = re.compile(
    # The CLI also emits `provider.no-route: Model unavailable: <slug>` for
    # catalog entries that are advertised but not servable (2026-11-27,
    # opencode/seaglass-alpha-free), without the word "is".
    r"has been deprecated|model\s+(?:is\s+)?unavailable|invalid model reference",
    re.IGNORECASE,
)
# CLI outputs that signal a provider-side rate limit (HTTP 429). The cooldown
# parser (``_cooldown_seconds_for_429``) already understands JSON envelopes with
# `statusCode` and prose like "Try again in N seconds"; the same heuristics
# applied to the diagnostics below route the failure onto the 429 cooldown
# path with the operator-stated retry window.
#
# Every pattern must name a rate limit outright. Bare `quota`, a stray `429`,
# or the phrase `rate limit` are rejected: they also appear in unrelated CLI
# failures (a model priced by quota, a citation line, an exit code), and a
# false match sends the route onto the 429 cooldown path - which classifies as
# a permanent provider error and quarantines the candidate for the full
# window - rather than the transient ladder that the real failure deserves.
_RATE_LIMIT_PATTERNS = (
    r"statuscode[^\d]{0,8}429",
    r"(?:status|http(?:\s+status)?|error)\D{0,16}429",
    r"429\s+too\s+many\s+requests",
    r"too\s+many\s+requests",
    r"rate[_ -]?limit(?:ed|ing|s)?\b",
    # OpenCode reports exhausted free allowance as provider.free-limit and
    # FreeUsageLimitError; its envelope may not include the words "rate limit".
    r"provider\.free-limit",
    r"freeusagelimiterror",
    r"free usage limit reached",
    r"try again in \d+ ?(seconds?|minutes?|hours?|days?)",
)
_RATE_LIMIT_RE = re.compile("|".join(_RATE_LIMIT_PATTERNS), re.IGNORECASE)

# Credential failures. The CLI reports them as a `provider.auth` error event
# on stdout with an HTTP 401, and stderr stays empty, so the diagnostics never
# mention auth in the obvious place. Production evidence (2026-10-21,
# req_d021ef863a033d52): an expired key produced four identical rc=1 failures
# that classified as generic and re-probed on the transient ladder forever.
_AUTH_PATTERNS = (
    r"provider\.auth",
    r"api_key_expired",
    r"api key (?:has )?expired",
    r"authentication_error",
    r"invalid api key",
    # A bare 401 only counts next to an HTTP/status word: a stray number must
    # not quarantine a route for an hour.
    r"(?:http|status|error|code)\D{0,12}401",
)
_AUTH_RE = re.compile("|".join(_AUTH_PATTERNS), re.IGNORECASE)

def _cli_failure_error(diagnostics: bytes) -> ProviderError:
    """Map a non-zero CLI exit to the matching provider error.

    ``diagnostics`` combines stderr with the raw stdout tail: in
    ``--format json`` mode the CLI reports every failure as a stdout error
    event and leaves stderr empty, so stdout is often the only evidence.

    Auth and model rejections are checked first because both are permanent
    for the route; a rate limit next, so the gateway applies the stated retry
    window; otherwise a generic provider failure.
    """

    text = diagnostics.decode("utf-8", errors="replace")
    if _AUTH_RE.search(text):
        return ProviderAuthError(
            "OpenCode CLI credential was rejected; rotate the provider API key"
        )
    if _MODEL_REJECTION_RE.search(text):
        return ProviderModelRetiredError(
            "OpenCode CLI rejected the model as deprecated or unavailable"
        )
    if _RATE_LIMIT_RE.search(text):
        retry_after: dict[str, str] = {}
        retry_ms = re.search(r"[\"']?retryAfterMs[\"']?\s*:\s*[\"']?(\d+)", text)
        if retry_ms:
            retry_after["Retry-After"] = str(max(1, (int(retry_ms.group(1)) + 999) // 1000))
        return RateLimitError(
            "OpenCode CLI rate limit exceeded; retry shortly.",
            code="rate_limit_exceeded",
            body=text,
            headers=retry_after,
        )
    return ProviderError("OpenCode CLI request failed", code="opencode_cli_failed")


async def _ensure_warm_service(binary: str, env: dict[str, str]) -> str | None:
    """Return the URL of our warm server, starting or replacing it as needed.

    A service this process did not configure cannot serve the shared bridge
    pointer, so any other service (for example one auto-started by a client) is
    replaced.
    """
    global _WARM_SERVICE_URL

    async with _WARM_SERVICE_LOCK:
        if _WARM_SERVICE_URL is not None:
            code, stdout, _ = await _run_cli_tool(binary, ["service", "status"], env)
            if code == 0 and _service_url(stdout) == _WARM_SERVICE_URL:
                return _WARM_SERVICE_URL
            _WARM_SERVICE_URL = None
        broker_dir = _warm_broker_dir()
        try:
            broker_dir.mkdir(parents=True, exist_ok=True)
            _clear_broker(broker_dir / "active.json")
        except OSError as exc:
            logger.warning("opencode warm broker unavailable (%s)", type(exc).__name__)
            return None
        service_env = dict(env)
        _write_project_config(broker_dir, _warm_bridge_config(broker_dir))
        # The project-config flag (set in _child_env) would otherwise stop
        # OpenCode from reading the broker's opencode.json, so the shared
        # gateway MCP bridge would never load. Point OPENCODE_CONFIG at the
        # file we just wrote instead of relying on project discovery.
        service_env["OPENCODE_CONFIG"] = str(broker_dir / "opencode.json")
        service_env.pop("OPENCODE_CONFIG_CONTENT", None)
        await _run_cli_tool(binary, ["service", "stop"], env, timeout=60)
        code, stdout, stderr = await _run_cli_tool(
            binary, ["service", "start"], service_env, timeout=180, cwd=broker_dir,
        )
        url = _service_url(stdout) if code == 0 else None
        if not url:
            logger.warning(
                "opencode warm service unavailable rc=%s stderr=%r",
                code, stderr.decode("utf-8", errors="replace")[:256],
            )
            return None
        _WARM_SERVICE_URL = url
        logger.info("opencode warm service ready url=%s", url)
        _schedule_warm_idle_stop(binary, env)
        return url


def _schedule_warm_idle_stop(binary: str, env: dict[str, str]) -> None:
    global _WARM_IDLE_TASK

    idle = _warm_idle_secs()
    if idle <= 0 or (_WARM_IDLE_TASK is not None and not _WARM_IDLE_TASK.done()):
        return
    _WARM_IDLE_TASK = asyncio.ensure_future(_warm_idle_watchdog(binary, env, idle))


async def _warm_idle_watchdog(binary: str, env: dict[str, str], idle: float) -> None:
    """Release the server, and its memory, once traffic stops."""
    global _WARM_SERVICE_URL

    try:
        while True:
            await asyncio.sleep(min(30.0, idle))
            if asyncio.get_running_loop().time() - _WARM_LAST_USE < idle:
                continue
            async with _WARM_SERVICE_LOCK:
                if _WARM_SERVICE_URL is None:
                    return
                await _run_cli_tool(binary, ["service", "stop"], env, timeout=60)
                _WARM_SERVICE_URL = None
            logger.info("opencode warm service stopped after %.0fs idle", idle)
            return
    except asyncio.CancelledError:
        raise
    except Exception as exc:  # pragma: no cover - a watchdog must never break serving
        logger.debug("opencode warm idle watchdog ended (%s)", type(exc).__name__)


async def _control_session(binary: str, env: dict[str, str], session_id: str, action: str) -> None:
    """Interrupt or delete a session on the warm server; never fail a request."""
    args = (
        ["api", "POST", f"/api/session/{session_id}/interrupt"]
        if action == "interrupt"
        else ["api", "DELETE", f"/api/session/{session_id}"]
    )
    try:
        code, _, stderr = await _run_cli_tool(binary, args, env, timeout=20)
        if code != 0:
            logger.debug(
                "opencode session %s rc=%s stderr=%r",
                action, code, stderr.decode("utf-8", errors="replace")[:200],
            )
    except Exception as exc:
        logger.debug("opencode session %s failed (%s)", action, type(exc).__name__)


def _call_payload(call_file: Path) -> dict[str, Any] | None:
    try:
        value = json.loads(call_file.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return value if isinstance(value, dict) else None


async def _warm_events(
    *, binary: str, cli_model: str, prompt: str, env: dict[str, str],
    tool_manifest: list[dict[str, Any]],
) -> AsyncIterator[tuple[str, Any]]:
    """Yield ``("text", delta)`` as it arrives, then one terminal event.

    The terminal event is ``("tool_call", payload)`` when the request's tool was
    called, otherwise ``("end", text)``. Requests are serialized because the
    shared bridge pointer names exactly one in-flight request: a concurrent
    request could otherwise observe another request's tools.
    """
    from tusker_gateway.provider_adapters.cli_streaming import text_from_event

    global _WARM_LAST_USE

    timeout = max(10.0, float(os.environ.get("TUSKER_OPENCODE_CLI_TIMEOUT_SECS", "600")))
    async with _WARM_REQUEST_LOCK:
        _WARM_LAST_USE = asyncio.get_running_loop().time()
        request_dir = Path(tempfile.mkdtemp(prefix="tusker-opencode-warm-"))
        pointer = _warm_broker_dir() / "active.json"
        manifest_file = request_dir / "tools.json"
        call_file = request_dir / "tool-call.json"
        proc: asyncio.subprocess.Process | None = None
        stderr_task: asyncio.Task[bytes] | None = None
        session_id: str | None = None
        try:
            if tool_manifest:
                manifest_file.write_text(json.dumps(tool_manifest), encoding="utf-8")
                _point_broker(pointer, manifest_file, call_file)
            else:
                _clear_broker(pointer)
            proc = await asyncio.create_subprocess_exec(
                binary, "run", "--format", "json", "--model", cli_model,
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                env=env,
                cwd=request_dir,
                start_new_session=True,
                limit=CLI_STREAM_READ_LIMIT,
            )
            assert proc.stdin and proc.stdout and proc.stderr
            proc.stdin.write(prompt.encode())
            await proc.stdin.drain()
            proc.stdin.close()
            stderr_task = asyncio.create_task(proc.stderr.read())
            deadline = asyncio.get_running_loop().time() + timeout
            chunks: list[str] = []
            raw_tail: list[bytes] = []
            while True:
                remaining = deadline - asyncio.get_running_loop().time()
                if remaining <= 0:
                    raise asyncio.TimeoutError
                try:
                    raw_line = await asyncio.wait_for(proc.stdout.readline(), min(remaining, 0.05))
                except asyncio.TimeoutError:
                    raw_line = None
                if tool_manifest:
                    payload = _call_payload(call_file)
                    if payload is not None:
                        if (
                            not isinstance(payload.get("name"), str)
                            or not isinstance(payload.get("arguments"), dict)
                        ):
                            raise ProviderError(
                                "OpenCode returned an invalid tool request",
                                code="invalid_upstream_response",
                            )
                        if session_id:
                            # The server keeps generating after the client exits.
                            await _control_session(binary, env, session_id, "interrupt")
                        await _stop_process(proc)
                        yield ("tool_call", payload)
                        return
                if raw_line is None:
                    continue
                if not raw_line:
                    break
                if len(raw_tail) < 64:
                    raw_tail.append(raw_line)
                try:
                    event = json.loads(raw_line)
                except (json.JSONDecodeError, UnicodeDecodeError):
                    continue
                if not isinstance(event, dict):
                    continue
                found = event.get("sessionID")
                if isinstance(found, str) and found:
                    session_id = found
                text = text_from_event(event)
                if text:
                    chunks.append(text)
                    yield ("text", text)
            try:
                await asyncio.wait_for(
                    proc.wait(), max(0.1, deadline - asyncio.get_running_loop().time()),
                )
            except asyncio.TimeoutError as exc:
                await _stop_process(proc)
                raise ProviderError("OpenCode CLI request timed out", code="upstream_timeout") from exc
            stderr = await stderr_task if stderr_task is not None else b""
            if proc.returncode != 0:
                logger.warning(
                    "opencode-cli warm exited rc=%s stderr_bytes=%d stderr=%r stdout_tail=%r",
                    proc.returncode, len(stderr),
                    stderr.decode("utf-8", errors="replace")[:512],
                    b"\n".join(raw_tail)[:1024].decode("utf-8", errors="replace"),
                )
                raise _cli_failure_error(stderr + b"\n" + b"\n".join(raw_tail))
            text = "".join(chunks)
            if not text:
                raise ProviderError(
                    "OpenCode CLI returned no assistant response",
                    code="invalid_upstream_response",
                )
            yield ("end", text)
        except asyncio.TimeoutError as exc:
            if proc is not None:
                await _stop_process(proc)
            raise ProviderError("OpenCode CLI request timed out", code="upstream_timeout") from exc
        except (asyncio.CancelledError, GeneratorExit):
            if proc is not None:
                await _stop_process(proc)
            raise
        finally:
            if stderr_task is not None and not stderr_task.done():
                stderr_task.cancel()
            if tool_manifest:
                _clear_broker(pointer)
            if session_id:
                await _control_session(binary, env, session_id, "delete")
            shutil.rmtree(request_dir, ignore_errors=True)


def _child_env() -> dict[str, str]:
    """Allowlisted child environment shared by every OpenCode CLI invocation."""
    env = {
        "PATH": os.environ.get("PATH", "/usr/local/bin:/usr/bin:/bin"),
        "HOME": os.environ.get("HOME", "/home/tusker"),
        "LANG": os.environ.get("LANG", "C.UTF-8"),
        "LC_ALL": os.environ.get("LC_ALL", "C.UTF-8"),
        "USER": os.environ.get("USER", ""),
        "LOGNAME": os.environ.get("LOGNAME", os.environ.get("USER", "")),
        "TMPDIR": os.environ.get("TMPDIR", "/tmp"),
        "OPENCODE_DISABLE_PROJECT_CONFIG": "true",
        "OPENCODE_DISABLE_DEFAULT_PLUGINS": "true",
    }
    # The OpenCode CLI is the sole Zen transport. Its API key is supplied by
    # the deployment's TUSKER_OPENCODE_CLI_API_KEY mapping.
    # Do not pass unrelated provider credentials into the child process.
    opencode_api_key = (
        os.environ.get("OPENCODE_API_KEY")
        or os.environ.get("TUSKER_OPENCODE_CLI_API_KEY")
    )
    if opencode_api_key:
        env["OPENCODE_API_KEY"] = opencode_api_key
    for name in ("XDG_CONFIG_HOME", "XDG_DATA_HOME", "XDG_STATE_HOME", "OPENCODE_TEST_HOME"):
        value = os.environ.get(name)
        if value:
            env[name] = value
    package_root = str(Path(__file__).resolve().parents[2])
    env["PYTHONPATH"] = os.pathsep.join(
        part for part in (package_root, os.environ.get("PYTHONPATH", "")) if part
    )
    return env
def _opencode_tool_prompt(prompt: str, tool_manifest: list[dict[str, Any]]) -> str:
    """Tell OpenCode the MCP names exposed for the request's gateway tools."""
    if not tool_manifest:
        return prompt
    mappings = ", ".join(
        f"{item['name']} -> gateway_{item['mcp_name']}"
        for item in tool_manifest
    )
    return (
        f"{prompt}\n\n<gateway_mcp_tool_names>"
        f"The supplied gateway functions are exposed as MCP tools with these exact names: "
        f"{mappings}. Call the MCP tool name on the right, not the function name on the left."
        "</gateway_mcp_tool_names>"
    )


class OpenCodeCLIAdapter:
    """Run OpenCode in an isolated headless process and proxy client tools."""

    def __init__(self, *, executable: str | None = None) -> None:
        self._executable = executable
    async def chat(
        self,
        *,
        provider: str,
        model: str,
        messages: list[dict[str, Any]],
        stream: bool = False,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: Any = None,
    ) -> dict[str, Any] | Any:
        if not _enabled():
            raise ProviderRouteDisabledError(provider)
        cli_model = _model_for_cli(model)
        # Prefer an explicit operator path. PATH lookup can otherwise select
        # an older Homebrew install ahead of a separately installed v2 CLI.
        executable = self._executable or os.environ.get("TUSKER_OPENCODE_CLI_PATH") or "opencode"
        resolved = shutil.which(executable)
        if not resolved:
            raise ProviderError("OpenCode CLI is not installed in the runtime", code="opencode_cli_unavailable")

        tool_manifest = _normalise_tools(tools, tool_choice)
        has_images = _has_image_parts(messages)
        prompt = _opencode_tool_prompt(
            _prompt(
                messages, has_tools=bool(tool_manifest), tool_choice=tool_choice,
                allow_images=has_images, provider_label="opencode-cli",
            ),
            tool_manifest,
        )
        env = _child_env()

        if _warm_enabled() and not has_images:
            warm = await self._warm_request(
                binary=resolved,
                cli_model=cli_model,
                model=model,
                prompt=prompt,
                tool_manifest=tool_manifest,
                stream=stream,
            )
            if warm is not None:
                return warm

        if stream:
            from tusker_gateway.provider_adapters.cli_streaming import (
                stream_cli_jsonl,
                text_from_event,
            )

            temp_dir = Path(tempfile.mkdtemp(prefix="tusker-opencode-stream-"))
            image_paths = _image_attachments(
                messages, temp_dir, provider_label="opencode-cli",
            )
            call_file: Path | None = None
            config: dict[str, Any] = {}
            if has_images:
                config.update(_image_modality_config(cli_model))
            if not tool_manifest:
                config.update(_no_builtin_tools_config())
            else:
                manifest_file = temp_dir / "tools.json"
                call_file = temp_dir / "tool-call.json"
                manifest_file.write_text(json.dumps(tool_manifest), encoding="utf-8")
                config["mcp"] = {
                    "servers": {
                        "gateway": {
                            "type": "local",
                            "command": [sys.executable, "-m", "tusker_gateway.provider_adapters.mcp_stdio"],
                            "environment": {
                                "TUSKER_MCP_MANIFEST": str(manifest_file),
                                "TUSKER_MCP_CALL_FILE": str(call_file),
                            },
                            "enabled": True,
                            "timeout": 120000,
                        },
                    },
                }
            if config:
                _write_project_config(temp_dir, config)
                # Project config is disabled in _child_env() for isolation, so
                # OpenCode would never read the file we just wrote. Load it
                # explicitly so the request-scoped MCP bridge and image
                # modality override are available to the model.
                env["OPENCODE_CONFIG"] = str(temp_dir / "opencode.json")
                env.pop("OPENCODE_CONFIG_CONTENT", None)

            def stream_error(event: dict[str, Any]) -> Exception | None:
                if event.get("type") not in {"error", "result"}:
                    return None
                if event.get("type") == "result" and not event.get("is_error"):
                    return None
                return _cli_failure_error(json.dumps(event, separators=(",", ":")).encode())

            def diagnostic_error(data: bytes) -> Exception | None:
                return _cli_failure_error(data) if data else None

            command = [resolved, "run", "--standalone", "--format", "json", "--model", cli_model]
            for image_path in image_paths:
                command.extend(["--file", image_path])
            timeout = max(10.0, float(os.environ.get("TUSKER_OPENCODE_CLI_TIMEOUT_SECS", "600")))
            return stream_cli_jsonl(
                command, env=env, prompt=prompt.encode(), model=model, timeout=timeout,
                text_extractor=text_from_event, event_error_extractor=stream_error,
                diagnostic_error_extractor=diagnostic_error,
                call_file=call_file, cleanup_dir=temp_dir, cwd=temp_dir,
                error_code="opencode_cli_failed",
                timeout_message="OpenCode CLI request timed out",
            )

        with tempfile.TemporaryDirectory(prefix="tusker-opencode-") as temp_name:
            temp_dir = Path(temp_name)
            image_paths = _image_attachments(
                messages, temp_dir, provider_label="opencode-cli",
            )
            call_file: Path | None = None
            config: dict[str, Any] = {}
            if has_images:
                config.update(_image_modality_config(cli_model))
            if not tool_manifest:
                config.update(_no_builtin_tools_config())
            else:
                manifest_file = temp_dir / "tools.json"
                call_file = temp_dir / "tool-call.json"
                manifest_file.write_text(json.dumps(tool_manifest), encoding="utf-8")
                config["mcp"] = {
                    "servers": {
                        "gateway": {
                            "type": "local",
                            "command": [
                                sys.executable,
                                "-m", "tusker_gateway.provider_adapters.mcp_stdio",
                            ],
                            "environment": {
                                "TUSKER_MCP_MANIFEST": str(manifest_file),
                                "TUSKER_MCP_CALL_FILE": str(call_file),
                            },
                            "enabled": True,
                            "timeout": 120000,
                        },
                    },
                }
                # Do not set OpenCode's `permission` config in tool requests.
                # OpenCode Zen free-tier auth rejected CLI requests with custom
                # permission rules in earlier tests (403), while MCP-only config
                # works and its run command auto-rejects permission prompts in
                # non-interactive mode.
            if config:
                _write_project_config(temp_dir, config)
                # Project config is disabled in _child_env() for isolation, so
                # OpenCode would never read the file we just wrote. Load it
                # explicitly so the request-scoped MCP bridge and image
                # modality override are available to the model.
                env["OPENCODE_CONFIG"] = str(temp_dir / "opencode.json")
                env.pop("OPENCODE_CONFIG_CONTENT", None)
            # The model must not inherit the gateway's working tree as its
            # project. Keep its workspace request-scoped and empty.

            command = [
                resolved, "run", "--standalone", "--format", "json",
                "--model", cli_model,
            ]
            for image_path in image_paths:
                command.extend(["--file", image_path])
            try:
                proc = await asyncio.create_subprocess_exec(
                    *command,
                    stdin=asyncio.subprocess.PIPE,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE,
                    env=env,
                    cwd=temp_dir,
                    start_new_session=True,
                    limit=CLI_STREAM_READ_LIMIT,
                )
                communicate_task = asyncio.create_task(proc.communicate(prompt.encode()))
                timeout = max(10.0, float(os.environ.get("TUSKER_OPENCODE_CLI_TIMEOUT_SECS", "600")))
                tool_call = None
                if call_file is not None:
                    call_task = asyncio.create_task(_read_tool_call(call_file, communicate_task))
                    try:
                        done, _ = await asyncio.wait(
                            {communicate_task, call_task}, timeout=timeout,
                            return_when=asyncio.FIRST_COMPLETED,
                        )
                        if call_task in done:
                            tool_call = call_task.result()
                        if tool_call is not None:
                            await _stop_process(proc)
                            try:
                                await asyncio.wait_for(communicate_task, 3)
                            except asyncio.TimeoutError:
                                communicate_task.cancel()
                            call_task.cancel()
                        elif communicate_task not in done:
                            await _stop_process(proc)
                            communicate_task.cancel()
                            call_task.cancel()
                            raise asyncio.TimeoutError
                        else:
                            call_task.cancel()
                    except asyncio.CancelledError:
                        await _stop_process(proc)
                        communicate_task.cancel()
                        call_task.cancel()
                        raise
                else:
                    try:
                        await asyncio.wait_for(asyncio.shield(communicate_task), timeout)
                    except asyncio.TimeoutError:
                        await _stop_process(proc)
                        communicate_task.cancel()
                        raise
                if tool_call is not None:
                    if not isinstance(tool_call.get("name"), str) or not isinstance(tool_call.get("arguments"), dict):
                        raise ProviderError("OpenCode returned an invalid tool request", code="invalid_upstream_response")
                    completion = ClaudeCodeCLIAdapter._tool_completion(model, tool_call)
                    return ClaudeCodeCLIAdapter._stream_completion(completion, stream) if stream else completion
                stdout, stderr = await communicate_task
            except asyncio.TimeoutError as exc:
                raise ProviderError("OpenCode CLI request timed out", code="upstream_timeout") from exc
            except asyncio.CancelledError:
                raise
            except ProviderError:
                raise
            except Exception as exc:
                logger.warning("opencode-cli spawn failed: %s", type(exc).__name__)
                raise ProviderError("Could not start OpenCode CLI", code="opencode_cli_failed") from exc

        if proc.returncode != 0:
            stderr_preview = stderr.decode("utf-8", errors="replace")[:512]
            logger.warning(
                "opencode-cli exited rc=%s stderr_bytes=%d stderr=%r stdout=%r",
                proc.returncode, len(stderr), stderr_preview,
                stdout[:1024].decode("utf-8", errors="replace"),
            )
            raise _cli_failure_error(stderr + b"\n" + stdout[:8192])
        text = self._extract_text(stdout)
        if text is None:
            raise ProviderError("OpenCode CLI returned no assistant response", code="invalid_upstream_response")
        completion = {
            "id": f"chatcmpl-opencode-{os.urandom(8).hex()}",
            "object": "chat.completion",
            "model": model,
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": text},
                "finish_reason": "stop",
            }],
            "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
        }
        return ClaudeCodeCLIAdapter._stream_completion(completion, stream) if stream else completion

    async def _warm_request(
        self,
        *,
        binary: str,
        cli_model: str,
        model: str,
        prompt: str,
        tool_manifest: list[dict[str, Any]],
        stream: bool,
    ) -> dict[str, Any] | AsyncIterator[bytes] | None:
        """Serve this request from the warm server, or return None to fall back.

        A missing or unstartable server falls back before any bytes are sent.
        Non-streaming failures fall back as well; a streaming failure after the
        first frame propagates, because the client already holds partial output.
        """
        env = _child_env()
        try:
            if await _ensure_warm_service(binary, env) is None:
                return None
        except Exception as exc:
            logger.warning("opencode warm service unavailable (%s)", type(exc).__name__)
            return None
        events = _warm_events(
            binary=binary,
            cli_model=cli_model,
            prompt=prompt,
            env=env,
            tool_manifest=tool_manifest,
        )
        if stream:
            return self._warm_stream(events, model=model)
        try:
            return await self._warm_completion(events, model=model)
        except Exception as exc:
            logger.warning(
                "opencode warm request failed (%s); using isolated CLI", type(exc).__name__,
            )
            return None

    async def _warm_completion(
        self, events: AsyncGenerator[tuple[str, Any], None], *, model: str,
    ) -> dict[str, Any]:
        text: str | None = None
        try:
            async for kind, value in events:
                if kind == "tool_call":
                    # A tool call ends the turn: release the worker deterministically
                    # instead of leaving it suspended until garbage collection.
                    return ClaudeCodeCLIAdapter._tool_completion(model, value)
                if kind == "end":
                    text = value
        finally:
            await events.aclose()
        if not text:
            raise ProviderError(
                "OpenCode CLI returned no assistant response", code="invalid_upstream_response",
            )
        return {
            "id": f"chatcmpl-opencode-{os.urandom(8).hex()}",
            "object": "chat.completion",
            "model": model,
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": text},
                "finish_reason": "stop",
            }],
            "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
        }

    async def _warm_stream(
        self, events: AsyncGenerator[tuple[str, Any], None], *, model: str,
    ) -> AsyncIterator[bytes]:
        """Close the worker generator when the caller stops reading frames."""
        try:
            async for frame in self._warm_frames(events, model=model):
                yield frame
        except GeneratorExit:
            await events.aclose()
            raise

    async def _warm_frames(
        self, events: AsyncIterator[tuple[str, Any]], *, model: str,
    ) -> AsyncIterator[bytes]:
        stream_id = f"chatcmpl-opencode-{os.urandom(8).hex()}"
        finish = "stop"
        async for kind, value in events:
            if kind == "text":
                chunk = format_openai_chunk(content=value, model=model)
                chunk["id"] = stream_id
                yield sse_frame(chunk)
            elif kind == "tool_call":
                completion = ClaudeCodeCLIAdapter._tool_completion(model, value)
                call = completion["choices"][0]["message"]["tool_calls"][0]
                finish = "tool_calls"
                tool_frame = format_openai_chunk(model=model)
                tool_frame["id"] = stream_id
                tool_frame["choices"] = [{
                    "index": 0,
                    "delta": {"tool_calls": [{
                        "index": 0,
                        "id": call["id"],
                        "type": "function",
                        "function": {
                            "name": call["function"]["name"],
                            "arguments": call["function"]["arguments"],
                        },
                    }]},
                    "finish_reason": None,
                }]
                yield sse_frame(tool_frame)
        finish_frame = format_openai_chunk(finish_reason=finish, model=model)
        finish_frame["id"] = stream_id
        yield sse_frame(finish_frame)
        yield sse_done()

    @staticmethod
    def _extract_text(stdout: bytes) -> str | None:
        text: list[str] = []
        try:
            for raw_line in stdout.decode("utf-8").splitlines():
                if not raw_line.strip():
                    continue
                event = json.loads(raw_line)
                if not isinstance(event, dict) or event.get("type") != "text":
                    continue
                part = event.get("part")
                if isinstance(part, dict) and isinstance(part.get("text"), str):
                    text.append(part["text"])
        except (UnicodeDecodeError, json.JSONDecodeError):
            return None
        return "".join(text) if text else None
