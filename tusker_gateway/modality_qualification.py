"""Qualify chat input modalities through the gateway boundary.

This is an explicit, low-concurrency operation. It tests a concrete
provider/model route and stores only the result in ``ModelCapabilityDB``. The
default image probe is restricted to models whose catalog advertises image
input; pass ``--include-unadvertised`` when an operator wants to investigate
an unknown provider claim.

Examples::

    python -m tusker_gateway.modality_qualification --input-modality image
    tusker-gateway-qualify-modalities --all-pools --input-modality image
    tusker-gateway-qualify-modalities --provider synthetic --include-unadvertised

The runner intentionally does not probe image/audio/video generation. Those
calls can be billable or create asynchronous jobs; use the existing provider
capability discovery for non-billable catalog/endpoint evidence and add an
explicit provider-approved generation probe before enabling such calls.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import re
import time
from pathlib import Path
from typing import Any

import aiohttp

from tusker_gateway.catalog import (
    CatalogRegistry,
    advertised_input_modalities,
)
from tusker_gateway.config import load_config
from tusker_gateway.model_capability import (
    MODEL_CAPABILITY_PROBE_VERSION,
    ModelCapabilityDB,
    default_model_capability_db_path,
)
from tusker_gateway.tool_qualification import _record_durable_auth_failure
from tusker_gateway.pools import PoolManager, is_general_chat_model

logger = logging.getLogger(__name__)

# 128x128 PNG: providers like DashScope reject 1x1 probes with an
# "image length and width" 400, which would falsely mark vision-capable
# models as unsupported. Keep it small (268 bytes) but above minimum-size
# checks, and keep it a *decodable* PNG: strict decoders (the Go image/png
# behind Ollama's OpenAI shim) reject a truncated file with "Failed to load
# image or audio file", which records a false capability negative.
# Layout: three horizontal stripes — red (rows 0-42), green (43-85, the
# literal middle stripe the composite image+tools probe asks about), blue
# (86-127). The fixture previously held a 2x2 quadrant grid with no stripe
# at all, so the required "middle stripe" observation could not be made and
# honest vision models were scored unsupported (deepseek-v4.1-flash:1017,
# 2026-11-24).
# test_probe_image_data_url_is_a_decodable_png guards this constant.
_TINY_IMAGE_DATA_URL = (
    "data:image/png;base64,"
    "iVBORw0KGgoAAAANSUhEUgAAAIAAAACACAIAAABMXPacAAAA00lEQVR42u3R"
    "QQ0AMAgAMZQgZ5ombHIQMw28CEmTU3CNytRgYQEAAAIAQAAACAAAAQAgAAAE"
    "AIAAABAAAAIAQAAACAAAAQAgAAAEAIAAABAAAAIAQAAACAAAAdgFkO9oMAAA"
    "AAgAAAEAIAAABACAAAAQAAACAEAAAAgAAAEAIAAABACAAAAQAAACAEAAAAgA"
    "AAEAIAAABGAbwC0NBgAAAAEAIAAABACAAAAQAAACAEAAAAgAAAEAIAAABACA"
    "AAAQAAACAEAAAAgAAAEAIAAABACAmn1VQGaEYV1X7wAAAABJRU5ErkJggg=="
)
_TINY_WAV_BASE64 = "UklGRiQAAABXQVZFZm10IBAAAAABAAEARKwAAIhYAQACABAAZGF0YQAAAAAA"
_MODALITY_TO_CAPABILITY = {
    "text": "input_text",
    "image": "input_image",
    "audio": "input_audio",
    "video": "input_video",
}

# Ollama's web catalog exposes vision/tools/cloud badges, but its
# OpenAI-compatible ``/v1/models`` response omits those capabilities. The
# generic catalog adapter consequently supplies a conservative text default.
# Let the behavioral probe discover image support for this provider instead of
# requiring a hand-maintained per-model capability overlay.
_PROBE_UNADVERTISED_MODALITY_PROVIDERS = frozenset({"ollama-cloud", "opencode-cli"})


def _classify_http_failure(
    status: int,
    body: str,
    headers: Any | None = None,
) -> tuple[str, str]:
    """Classify a failure without retaining the upstream response body."""
    lowered = body.lower()
    if status in {401, 403} or any(
        marker in lowered
        for marker in ("unauthorized", "forbidden", "invalid api key", "authentication")
    ):
        return "auth_failed", "auth"
    provider_failure = ""
    if headers is not None:
        try:
            provider_failure = str(
                headers.get("X-Tusker-Provider-Failure", "")
            ).strip().lower()
        except AttributeError:
            provider_failure = ""
    if provider_failure == "provider_auth":
        # The gateway preserves an upstream 401/403 through this
        # machine-readable header even when it sanitizes the status code.
        return "auth_failed", "auth"
    if provider_failure == "provider_quota":
        return "unavailable", "provider_quota"
    if status == 429 or any(
        marker in lowered
        for marker in ("rate limit", "rate-limited", "quota", "capacity", "resourceexhausted")
    ):
        return "unavailable", "rate_limited"
    if status >= 500:
        return "unavailable", "upstream_error"
    if status == 400 and any(
        marker in lowered
        for marker in (
            "unsupported",
            "not support",
            "image",
            "audio",
            "video",
            "modality",
            "content type",
        )
    ):
        return "unsupported", "modality_rejected"
    return "unavailable", "gateway_error"


def _messages_for_modality(
    modality: str, *, no_tools: bool = False,
) -> list[dict[str, Any]]:
    """Build the smallest OpenAI-compatible input for one modality."""
    if modality == "text":
        return [{"role": "user", "content": "Reply with the word acknowledged."}]
    if modality == "image":
        # The fixture has three horizontal stripes and a literal green middle
        # stripe. Asking for that colour gives the probe a deterministic
        # observation to validate instead of treating any HTTP 200 text -- including
        # a model's "I can't view images" refusal -- as proof of image support.
        prompt = (
            "What color is the middle horizontal stripe of this image? "
            "Reply with one word."
        )
        if no_tools:
            # A CLI-hosted model may otherwise reach for its built-in shell or
            # file tools to inspect the attached temp file, burning the whole
            # gateway attempt-idle budget (big-pickle's 13-step loop hit the
            # 45s timeout). The modality probe has no client tools; ask the
            # model to answer straight from the attached image.
            prompt += (
                " Do not call any tools; answer directly from the attached image."
            )
    else:
        prompt = "Describe the supplied media in one word."
    content: list[dict[str, Any]] = [
        {"type": "text", "text": prompt},
    ]
    if modality == "image":
        content.append(
            {
                "type": "image_url",
                "image_url": {"url": _TINY_IMAGE_DATA_URL, "detail": "low"},
            }
        )
    elif modality == "audio":
        content.append(
            {
                "type": "input_audio",
                "input_audio": {"data": _TINY_WAV_BASE64, "format": "wav"},
            }
        )
    elif modality == "video":
        # Video input is provider-specific. This intentionally uses the
        # standard URL block so a provider can explicitly accept or reject it.
        content.append(
            {
                "type": "video_url",
                "video_url": {"url": "data:video/mp4;base64,AAAA"},
            }
        )
    else:
        raise ValueError(f"unsupported input modality: {modality}")
    return [{"role": "user", "content": content}]


_PROBE_REFUSAL_MARKERS = (
    "does not support image",
    "doesn't support image",
    "do not support image",
    "don't support image",
    "does not support vision",
    "doesn't support vision",
    "image input is not supported",
    "image inputs are not supported",
    "image input not supported",
    "vision input not supported",
    "not support image input",
    "not support vision input",
    "cannot view the image",
    "can't view the image",
    "cannot view image",
    "can't view image",
    "cannot see the image",
    "can't see the image",
    "cannot see image",
    "can't see image",
    "cannot read the image",
    "can't read the image",
    "cannot read image",
    "can't read image",
    "unable to view the image",
    "unable to view image",
    "unable to see the image",
    "unable to see image",
    "unable to read the image",
    "unable to read image",
    "cannot process the image",
    "can't process the image",
    "cannot analyze the image",
    "can't analyze the image",
    "does not accept image",
    "doesn't accept image",
    "does not accept images",
    "doesn't accept images",
    "no image input",
    "not a vision model",
    "text-only model",
    "vision is not supported",
    "vision not supported",
)


def _collect_probe_text(value: Any, parts: list[str]) -> None:
    if isinstance(value, str):
        if value.strip():
            parts.append(value.strip())
    elif isinstance(value, list):
        for item in value:
            _collect_probe_text(item, parts)
    elif isinstance(value, dict):
        for key in ("text", "content", "refusal", "output_text"):
            if key in value:
                _collect_probe_text(value[key], parts)


def _probe_response_text(body: Any) -> str:
    """Extract only assistant-visible text from a 200 probe response."""
    if not isinstance(body, dict):
        return ""
    parts: list[str] = []
    choices = body.get("choices")
    if isinstance(choices, list):
        for choice in choices:
            if not isinstance(choice, dict):
                continue
            message = choice.get("message")
            if isinstance(message, dict):
                _collect_probe_text(message.get("content"), parts)
                _collect_probe_text(message.get("refusal"), parts)
            _collect_probe_text(choice.get("text"), parts)
    output = body.get("output")
    if isinstance(output, list):
        for item in output:
            _collect_probe_text(item, parts)
    return " ".join(parts)


def _normalised_probe_text(value: str) -> str:
    return " ".join(
        value.lower().replace("\u2019", "'").replace("\u2018", "'").split()
    )


def _modality_refusal(text: str) -> bool:
    lowered = _normalised_probe_text(text)
    return any(marker in lowered for marker in _PROBE_REFUSAL_MARKERS)


async def probe_input_model(
    session: aiohttp.ClientSession,
    *,
    base_url: str,
    api_key: str,
    provider: str,
    model: str,
    modality: str,
    timeout_secs: float = 45.0,
) -> dict[str, Any]:
    """Send one bounded non-streaming input-modality probe."""
    started = time.monotonic()
    url = f"{base_url.rstrip('/')}/v1/chat/completions"
    payload = {
        "model": f"{provider}::{model}",
        "messages": _messages_for_modality(modality, no_tools=True),
        "stream": False,
        "temperature": 0,
        # Reasoning models (gpt-5.6, inkling, etc.) can spend 16 tokens on
        # thinking and return no visible answer, causing false image_evidence_mismatch.
        "max_tokens": 256,
    }
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "Accept": "application/json",
        "X-Tusker-Cache": "bypass",
        "X-Tusker-Modality-Qualification": MODEL_CAPABILITY_PROBE_VERSION,
    }
    capability = _MODALITY_TO_CAPABILITY[modality]
    result: dict[str, Any] = {
        "provider": provider,
        "model": model,
        "capability": capability,
        "status": "unavailable",
        "source": "modality_probe",
        "http_status": None,
        "latency_ms": None,
        "failure_class": None,
    }
    try:
        timeout = aiohttp.ClientTimeout(total=timeout_secs)
        async with session.post(url, json=payload, headers=headers, timeout=timeout) as response:
            result["http_status"] = response.status
            if response.status != 200:
                body = (await response.read())[:4096].decode("utf-8", "replace")
                result["status"], result["failure_class"] = _classify_http_failure(
                    response.status, body, response.headers
                )
                return _finish_result(result, started)
            try:
                body = await response.json()
            except (TypeError, ValueError, json.JSONDecodeError):
                result["status"] = "unsupported"
                result["failure_class"] = "invalid_response"
                return _finish_result(result, started)
            if not isinstance(body, dict) or not (
                isinstance(body.get("choices"), list)
                or isinstance(body.get("output"), list)
            ):
                result["status"] = "unsupported"
                result["failure_class"] = "invalid_response"
            else:
                response_text = _probe_response_text(body)
                if _modality_refusal(response_text):
                    result["status"] = "unsupported"
                    result["failure_class"] = "modality_refused"
                elif modality == "image" and not re.search(
                    r"\bgreen\b", _normalised_probe_text(response_text)
                ):
                    # A text-only model can return HTTP 200 with a polite
                    # refusal or an invented answer when the file never
                    # reached the model. Require the deterministic fixture
                    # observation before recording image support.
                    result["status"] = "unsupported"
                    result["failure_class"] = "image_evidence_mismatch"
                else:
                    result["status"] = "passed"
    except asyncio.TimeoutError:
        result["failure_class"] = "timeout"
    except (aiohttp.ClientError, OSError) as exc:
        result["failure_class"] = type(exc).__name__
    return _finish_result(result, started)


def _finish_result(result: dict[str, Any], started: float) -> dict[str, Any]:
    result["latency_ms"] = round((time.monotonic() - started) * 1000, 1)
    return result


def _catalog_registry(
    config: dict[str, Any],
    capability_db: ModelCapabilityDB,
    session: aiohttp.ClientSession,
    *,
    credential_rotators: dict[str, Any] | None = None,
) -> CatalogRegistry:
    """Build catalog clients with the same auth isolation as the gateway."""
    registry = CatalogRegistry.default(
        config.get("providers"),
        model_capability_db=capability_db,
    )
    keys = config.get("provider_api_keys", {})
    if not isinstance(keys, dict):
        keys = {}
    for provider, client in registry._clients.items():
        client.set_api_key(keys.get(provider))

    # Read-only token source by default: a standalone qualification job must
    # never consume the shared single-use Codex refresh token — the rotated
    # result could not be persisted here and would kill the credential for
    # the gateway (refresh_token_reused).
    #
    # In-process maintenance passes the gateway's LIVE rotators instead:
    # those refresh and persist via the DB CAS path, so catalog enumeration
    # uses the same tokens (and refresh semantics) as request routing.
    live = credential_rotators or {}
    credential_pools = config.get("credential_pools", {})
    if isinstance(credential_pools, dict):
        from tusker_gateway.passthrough import CodexTokenRotator

        for provider in (
            "openai-codex",
            "github-copilot",
            "github-copilot-enterprise",
        ):
            client = registry.get_client(provider)
            if client is None or keys.get(provider):
                continue
            existing = live.get(provider)
            if existing is not None and callable(getattr(existing, "get_token", None)):
                client.set_token_source(existing.get_token)
                continue
            credentials = credential_pools.get(provider)
            if not isinstance(credentials, list) or not credentials:
                continue
            rotator = CodexTokenRotator(
                credentials,
                http_client=session,
                provider=provider,
                refresh_enabled=False,
            )
            client.set_token_source(rotator.get_token)
    return registry


def _candidate_pairs(
    manager: PoolManager,
    registry: CatalogRegistry,
    pool_names: list[str],
    *,
    modality: str,
    include_unadvertised: bool,
    providers: set[str],
    model_pairs: set[tuple[str, str]],
) -> list[tuple[str, str]]:
    pairs: set[tuple[str, str]] = set()
    for pool_name in pool_names:
        for spec in manager.models.get(pool_name, []):
            if not is_general_chat_model(spec.provider, spec.model):
                continue
            pair = (spec.provider, spec.model)
            if providers and pair[0] not in providers:
                continue
            if model_pairs and pair not in model_pairs:
                continue
            if not include_unadvertised and modality != "text":
                entry = manager._catalog_entry_for(spec)
                advertised = spec.input_modalities
                if advertised is None:
                    advertised = advertised_input_modalities(entry)
                if (
                    pair[0] not in _PROBE_UNADVERTISED_MODALITY_PROVIDERS
                    and (not advertised or modality not in advertised)
                ):
                    continue
            pairs.add(pair)
    return sorted(pairs)


def _needs_probe(
    record: Any,
    *,
    force: bool,
    max_age_secs: float,
    transient_max_age_secs: float | None = None,
) -> bool:
    """Decide whether a candidate is still due for a fresh probe.

    Authoritative capability claims (``passed`` / ``unsupported``) are cached
    for ``max_age_secs`` — the model either advertises image input or it
    doesn't, and that does not flip at runtime. Transient evidence
    (``unavailable`` from a 5xx / timeout) is cached only for
    ``transient_max_age_secs`` so a flaky provider can be re-probed sooner.
    Durable ``auth_failed`` evidence skips re-probing for the configured
    credential-rotation window (default seven days).
    """
    if force or record is None:
        return True
    if record.source != "modality_probe":
        return True
    if record.probe_version != MODEL_CAPABILITY_PROBE_VERSION:
        return True
    age_secs = time.time() - record.checked_at
    if record.status == "auth_failed":
        # Durable exclusion: 401/403 repeats identically on every retry.
        # Re-probe only after the auth retry window (credential rotation
        # is the only realistic recovery), not every transient cycle.
        try:
            auth_window = max(
                60.0,
                float(os.environ.get(
                    "TUSKER_MODALITY_QUALIFICATION_AUTH_RETRY_SECS",
                    "604800",
                )),
            )
        except (TypeError, ValueError):
            auth_window = 604_800.0
        return age_secs >= auth_window
    if record.status == "unavailable":
        if transient_max_age_secs is None:
            transient_max_age_secs = max_age_secs
        return age_secs >= transient_max_age_secs
    return age_secs >= max_age_secs


def _route_is_quarantined(
    provider: str,
    model: str,
    cooldown_store: Any | None,
) -> bool:
    """Avoid probing a route while its provider/model quarantine is active."""
    try:
        from tusker_gateway.cooldown import global_tracker

        if global_tracker().is_cooldown(provider, model):
            return True
    except Exception:
        logger.debug("in-memory cooldown check failed", exc_info=True)
    if cooldown_store is None:
        return False
    try:
        return bool(
            cooldown_store.is_active(provider, model) or cooldown_store.is_provider_active(provider)
        )
    except Exception:
        logger.debug("persistent cooldown check failed", exc_info=True)
        return False




async def run_qualification(
    *,
    pool_names: list[str] | None = None,
    base_url: str = "http://127.0.0.1:8642",
    input_modality: str = "image",
    max_concurrency: int = 1,
    timeout_secs: float = 45.0,
    max_age_secs: float = 86_400.0,
    transient_max_age_secs: float | None = None,
    per_probe_delay_secs: float = 0.0,
    force: bool = False,
    limit: int | None = None,
    providers: set[str] | None = None,
    model_pairs: set[tuple[str, str]] | None = None,
    include_unadvertised: bool = False,
    ignore_cooldowns: bool = False,
    credential_rotators: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Qualify one input modality across selected pool candidates."""
    config = load_config()
    gateway_key = os.environ.get("API_KEYS", "").split(",", 1)[0].strip()
    if not gateway_key:
        raise RuntimeError("API_KEYS must contain the gateway caller key")
    quality_path = config.get("quality_db_path", "data/quality.db")
    capability_db = ModelCapabilityDB(
        config.get("model_capability_db_path") or default_model_capability_db_path(quality_path)
    )
    cooldown_store = None
    if not ignore_cooldowns and quality_path != ":memory:":
        from tusker_gateway.persistent_cooldown import PersistentCooldownStore

        cooldown_store = PersistentCooldownStore(Path(quality_path).parent / "cooldowns.db")
    selected_pools = pool_names or ["code"]
    provider_filter = {
        str(provider).strip().lower().replace("_", "-")
        for provider in (providers or set())
        if str(provider).strip()
    }
    model_filter = {
        (
            str(provider).strip().lower().replace("_", "-"),
            str(model).strip(),
        )
        for provider, model in (model_pairs or set())
        if str(provider).strip() and str(model).strip()
    }
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=timeout_secs)) as session:
        registry = _catalog_registry(
            config,
            capability_db,
            session,
            credential_rotators=credential_rotators,
        )
        await registry.refresh_all(session)
        manager = PoolManager(config)
        manager.catalog_registry = registry
        manager.extend_pools_with_auto_catalog()
        pairs = _candidate_pairs(
            manager,
            registry,
            selected_pools,
            modality=input_modality,
            include_unadvertised=include_unadvertised,
            providers=provider_filter,
            model_pairs=model_filter,
        )
        capability = _MODALITY_TO_CAPABILITY[input_modality]
        pairs = [
            pair
            for pair in pairs
            if _needs_probe(
                capability_db.get(pair[0], pair[1], capability),
                force=force,
                max_age_secs=max_age_secs,
                transient_max_age_secs=transient_max_age_secs,
            )
        ]
        skipped_quarantine = 0
        skipped_permanent = 0
        if not ignore_cooldowns:
            from tusker_gateway.cooldown import is_permanently_failed

            unquarantined = []
            for pair in pairs:
                if is_permanently_failed(pair[0], pair[1]):
                    skipped_permanent += 1
                    continue
                if _route_is_quarantined(pair[0], pair[1], cooldown_store):
                    skipped_quarantine += 1
                    continue
                unquarantined.append(pair)
            pairs = unquarantined
        if limit is not None:
            pairs = pairs[: max(0, limit)]
        logger.info(
            "modality qualification pools=%s modality=%s candidates=%d "
            "concurrency=%d include_unadvertised=%s",
            ",".join(selected_pools),
            input_modality,
            len(pairs),
            max(1, max_concurrency),
            include_unadvertised,
        )
        if skipped_quarantine:
            logger.info(
                "modality qualification modality=%s skipped_quarantined=%d",
                input_modality,
                skipped_quarantine,
            )
        if skipped_permanent:
            logger.info(
                "modality qualification modality=%s skipped_permanent_failures=%d",
                input_modality,
                skipped_permanent,
            )
        semaphore = asyncio.Semaphore(max(1, max_concurrency))
        probe_delay = max(0.0, per_probe_delay_secs)

        async def one(pair: tuple[str, str]) -> dict[str, Any] | None:
            async with semaphore:
                # Per-probe quarantine re-check (see structured runner):
                # a sibling's 429 may have cooled the provider mid-batch.
                if not ignore_cooldowns and _route_is_quarantined(
                    pair[0], pair[1], cooldown_store
                ):
                    return None
                result = await probe_input_model(
                    session,
                    base_url=base_url,
                    api_key=gateway_key,
                    provider=pair[0],
                    model=pair[1],
                    modality=input_modality,
                    timeout_secs=timeout_secs,
                )
                capability_db.record(
                    provider=pair[0],
                    model=pair[1],
                    capability=result["capability"],
                    status=("unavailable" if result["status"] == "auth_failed" else result["status"]),
                    source="modality_probe",
                    probe_version=MODEL_CAPABILITY_PROBE_VERSION,
                    http_status=result.get("http_status"),
                    latency_ms=result.get("latency_ms"),
                    failure_class=result.get("failure_class"),
                )
                if result.get("failure_class") == "auth":
                    _record_durable_auth_failure(pair[0], pair[1], cooldown_store)
                # Polite gap between consecutive probes even when concurrency
                # is 1: gives a transient provider time to recover between
                # attempts without prolonging the cycle by orders of magnitude
                # (e.g. 8 probes × 2s delay ≈ 16s of breathing room).
                if probe_delay > 0:
                    await asyncio.sleep(probe_delay)
                return result

        gathered = await asyncio.gather(*(one(pair) for pair in pairs))
        return [result for result in gathered if result is not None]


def _print_results(results: list[dict[str, Any]], *, modality: str) -> None:
    counts: dict[str, int] = {}
    for result in results:
        status = str(result["status"])
        counts[status] = counts.get(status, 0) + 1
        latency = result.get("latency_ms")
        latency_text = f"{latency:.0f}ms" if isinstance(latency, (int, float)) else "-"
        print(
            f"{result['provider']}/{result['model']}"
            f" modality={modality} status={status}"
            f" http={result.get('http_status') or '-'}"
            f" latency={latency_text} failure={result.get('failure_class') or '-'}"
        )
    print(
        f"modality={modality} tested={len(results)} statuses={json.dumps(counts, sort_keys=True)}"
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--pool",
        action="append",
        default=None,
        help="pool to test; repeat for multiple pools (default: code)",
    )
    parser.add_argument(
        "--all-pools",
        action="store_true",
        help="test candidates from every configured pool",
    )
    parser.add_argument(
        "--input-modality",
        choices=sorted(_MODALITY_TO_CAPABILITY),
        default="image",
    )
    parser.add_argument("--provider", action="append", default=[])
    parser.add_argument(
        "--model",
        action="append",
        default=[],
        metavar="PROVIDER:MODEL",
        help="restrict to a provider:model pair; repeatable",
    )
    parser.add_argument("--base-url", default="http://127.0.0.1:8642")
    parser.add_argument("--max-concurrency", type=int, default=1)
    parser.add_argument("--timeout-secs", type=float, default=45.0)
    parser.add_argument("--max-age-secs", type=float, default=86_400.0)
    parser.add_argument(
        "--transient-max-age-secs",
        type=float,
        default=None,
        help=(
            "Override for ``unavailable`` records only. Authoritative "
            "``passed`` / ``unsupported`` records always use "
            "``--max-age-secs``. Defaults to ``--max-age-secs`` when unset."
        ),
    )
    parser.add_argument(
        "--per-probe-delay-secs",
        type=float,
        default=0.0,
        help="Sleep this many seconds between consecutive probes within a cycle.",
    )
    parser.add_argument("--limit", type=int)
    parser.add_argument("--force", action="store_true")
    parser.add_argument(
        "--ignore-cooldowns",
        action="store_true",
        help="probe quarantined routes explicitly (operator recovery test)",
    )
    parser.add_argument(
        "--include-unadvertised",
        action="store_true",
        help="probe models without catalog evidence for this modality",
    )
    args = parser.parse_args(argv)

    model_pairs: set[tuple[str, str]] = set()
    for value in args.model:
        provider, separator, model = value.partition(":")
        if not separator or not provider.strip() or not model.strip():
            parser.error("--model must be PROVIDER:MODEL")
        model_pairs.add((provider.strip(), model.strip()))

    config = load_config()
    pools = list(args.pool or ["code"])
    if args.all_pools:
        pools = list(config.get("pools", {}))
    results = asyncio.run(
        run_qualification(
            pool_names=pools,
            base_url=args.base_url,
            input_modality=args.input_modality,
            max_concurrency=args.max_concurrency,
            timeout_secs=args.timeout_secs,
            max_age_secs=args.max_age_secs,
            transient_max_age_secs=args.transient_max_age_secs,
            per_probe_delay_secs=args.per_probe_delay_secs,
            force=args.force,
            limit=args.limit,
            providers=set(args.provider),
            model_pairs=model_pairs,
            include_unadvertised=args.include_unadvertised,
            ignore_cooldowns=args.ignore_cooldowns,
        )
    )
    _print_results(results, modality=args.input_modality)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
