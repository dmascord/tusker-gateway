"""Low-rate runtime maintenance for provider capability evidence.

The gateway keeps qualification separate from request routing. This module
only schedules small batches of the existing tool probes, rotates through the
configured pools, and purges expired persistent cooldown rows. It never
probes media-generation endpoints.
"""

from __future__ import annotations

import asyncio
import logging
import os
import time
from pathlib import Path
from typing import Any

import aiohttp

from tusker_gateway.config import load_config
from tusker_gateway.persistent_cooldown import PersistentCooldownStore
from tusker_gateway.structured_qualification import (
    qualified_count,
    run_structured_qualification,
)
from tusker_gateway.tool_qualification import run_qualification

logger = logging.getLogger(__name__)

_DEFAULT_POOL_ORDER = ("code", "privacy", "premium", "swarm")
_DEFAULT_STRUCTURED_POOL = "privacy"
# Vision+tool requests are bottlenecked when the live catalog loses the
# input_modalities field for models that actually support image input (the
# pool-eligibility filter strips them before any other fallback can run).
# A periodic modality probe against the gateway boundary keeps the capability
# DB authoritative, so a stale catalog row does not lock vision-capable
# routes out of selection.
_DEFAULT_MODALITY_POOL_ORDER = ("code", "privacy", "premium", "swarm")
_DEFAULT_MODALITY = "image"


def _env_float(name: str, default: float, *, minimum: float = 0.0) -> float:
    try:
        return max(minimum, float(os.environ.get(name, str(default))))
    except (TypeError, ValueError):
        return default


def _env_int(name: str, default: int, *, minimum: int = 1) -> int:
    try:
        return max(minimum, int(os.environ.get(name, str(default))))
    except (TypeError, ValueError):
        return default


def _maintenance_pools(config: dict[str, Any]) -> tuple[str, ...]:
    """Return a stable, operator-overridable pool rotation order."""
    configured = {
        str(name).strip().lower().replace("_", "-")
        for name in config.get("pools", {})
        if str(name).strip()
    }
    requested = tuple(
        item.strip().lower().replace("_", "-")
        for item in os.environ.get("TUSKER_QUALIFICATION_MAINTENANCE_POOLS", "").split(",")
        if item.strip()
    )
    order = requested or _DEFAULT_POOL_ORDER
    result = [name for name in order if name in configured]
    result.extend(name for name in sorted(configured) if name not in result)
    return tuple(result)


def _cooldown_store(config: dict[str, Any]) -> PersistentCooldownStore | None:
    quality_path = str(config.get("quality_db_path", "data/quality.db"))
    if quality_path == ":memory:":
        return None
    return PersistentCooldownStore(Path(quality_path).parent / "cooldowns.db")


async def _wait_or_stop(stop_event: asyncio.Event, delay_secs: float) -> bool:
    """Wait for a delay and return whether shutdown was requested."""
    if delay_secs <= 0:
        return stop_event.is_set()
    try:
        await asyncio.wait_for(stop_event.wait(), timeout=delay_secs)
    except asyncio.TimeoutError:
        return False
    return True


async def run_maintenance_cycle(
    *,
    pool_name: str,
    base_url: str = "http://127.0.0.1:8642",
    limit: int = 12,
    timeout_secs: float = 30.0,
    max_age_secs: float = 86_400.0,
    credential_rotators: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run one bounded tool-qualification batch and purge expired cooldowns."""
    config = load_config()
    store = _cooldown_store(config)
    purged = store.purge_expired() if store is not None else 0
    results = await run_qualification(
        pool_name=pool_name,
        base_url=base_url,
        max_concurrency=1,
        timeout_secs=timeout_secs,
        max_age_secs=max_age_secs,
        limit=limit,
        # The qualification runner skips active provider/model quarantines by
        # default, so maintenance cannot turn a known outage into a retry storm.
        ignore_cooldowns=False,
        credential_rotators=credential_rotators,
    )
    passed = sum(1 for result in results if result.get("status") == "passed")
    return {
        "pool": pool_name,
        "tested": len(results),
        "passed": passed,
        "failed": len(results) - passed,
        "purged_cooldowns": purged,
    }


def _structured_qualification_enabled(config: dict[str, Any]) -> bool:
    """Return whether the Hindsight JSON contract monitor is enabled."""
    raw = os.environ.get("TUSKER_STRUCTURED_QUALIFICATION_ENABLED", "1")
    if raw.strip().lower() in {"0", "false", "no", "off"}:
        return False
    return _structured_pool_name(config) in config.get("pools", {})


def _structured_pool_name(config: dict[str, Any]) -> str:
    return (
        os.environ.get(
            "TUSKER_STRUCTURED_QUALIFICATION_POOL",
            _DEFAULT_STRUCTURED_POOL,
        )
        .strip()
        .lower()
        .replace("_", "-")
    )


def _modality_qualification_enabled(config: dict[str, Any]) -> bool:
    """Return whether the input-modality probe maintenance is enabled.

    Off by default — an operator opts in once vision+tool traffic is observed
    failing the pool-eligibility filter. The probe is bounded and read-only
    (1×1px image / 1×16-byte wav) but still costs an upstream round trip per
    candidate, so the operator retains explicit control.
    """
    raw = os.environ.get("TUSKER_MODALITY_QUALIFICATION_ENABLED", "0")
    if raw.strip().lower() in {"0", "false", "no", "off"}:
        return False
    pools = _modality_pool_order(config)
    return bool(pools)

def _privacy_qualification_enabled(config: dict[str, Any]) -> bool:
    """Return whether privacy policy probes are enabled.

    Privacy evidence is required for auto-discovered ZDR routes. Enable it
    by default whenever a privacy pool exists; operators can disable it
    explicitly while investigating provider behavior.
    """
    raw = os.environ.get("TUSKER_PRIVACY_QUALIFICATION_ENABLED", "1")
    if raw.strip().lower() in {"0", "false", "no", "off"}:
        return False
    pool = config.get("pools", {}).get("privacy")
    return bool(pool is not None and getattr(pool, "zdr", False))


def _modality_pool_order(config: dict[str, Any]) -> tuple[str, ...]:
    """Return the operator-overridable rotation order for modality probes.

    Unlike the tool-qualification rotation, modality probes are explicitly
    scoped to ``code``/``premium``/``swarm`` by default. The ``privacy``
    pool is excluded on purpose — image-bearing requests never go there, and
    keeping the probe set small avoids spending maintenance cycles on routes
    the filter would never select. Operator overrides are honoured but
    never extended with leftovers; an unknown pool name silently drops.
    """
    configured = {
        str(name).strip().lower().replace("_", "-")
        for name in config.get("pools", {})
        if str(name).strip()
    }
    requested = tuple(
        item.strip().lower().replace("_", "-")
        for item in os.environ.get("TUSKER_MODALITY_QUALIFICATION_POOLS", "").split(",")
        if item.strip()
    )
    order = requested or _DEFAULT_MODALITY_POOL_ORDER
    return tuple(name for name in order if name in configured)


def _modality_name() -> str:
    raw = (
        os.environ.get("TUSKER_MODALITY_QUALIFICATION_MODALITY", _DEFAULT_MODALITY).strip().lower()
    )
    return raw or _DEFAULT_MODALITY


async def run_structured_maintenance_cycle(
    *,
    pool_name: str = _DEFAULT_STRUCTURED_POOL,
    base_url: str = "http://127.0.0.1:8642",
    limit: int = 4,
    timeout_secs: float = 45.0,
    max_age_secs: float = 21_600.0,
    credential_rotators: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Refresh Hindsight-compatible candidates and report pool coverage."""
    from tusker_gateway.pools import PoolManager

    manager = PoolManager(load_config())
    minimum_required = 2
    try:
        max_rounds = max(
            1,
            int(os.environ.get("TUSKER_STRUCTURED_QUALIFICATION_MAX_ROUNDS", "3")),
        )
    except (TypeError, ValueError):
        max_rounds = 3
    # Build and refresh the catalog registry once per cycle; every probing
    # round below reuses it so a degraded pool costs one catalog refresh,
    # not one per round.
    registry = None
    try:
        from tusker_gateway.tool_qualification import _catalog_registry

        async with aiohttp.ClientSession() as refresh_session:
            registry = _catalog_registry(
                manager.config,
                http_client=refresh_session,
                credential_rotators=credential_rotators,
            )
            try:
                await registry.refresh_all(refresh_session)
            except Exception:
                # The registry may have received a valid provider snapshot
                # before a non-critical postprocess failed. Keep and reuse it
                # rather than rebuilding and refreshing the catalog again.
                logger.warning("structured qualification catalog postprocess failed")
    except Exception as exc:
        logger.warning(
            "structured qualification catalog setup failed error_class=%s",
            type(exc).__name__,
        )
    results = await run_structured_qualification(
        pool_name=pool_name,
        base_url=base_url,
        max_concurrency=1,
        timeout_secs=timeout_secs,
        max_age_secs=max_age_secs,
        ignore_cooldowns=False,
        catalog_registry=registry,
        manager=manager,
        credential_rotators=credential_rotators,
    )
    qualified = qualified_count(
        manager=manager,
        pool_name=pool_name,
        max_age_secs=max_age_secs,
    )
    # A degraded result means live structured-output requests are one model
    # loss away from "no eligible candidates". Don't wait for the next
    # multi-hour cycle: keep probing stale candidates in this cycle until the
    # pool clears the minimum or the candidate list is exhausted.
    rounds = 1
    while qualified < minimum_required and rounds < max_rounds and results:
        more = await run_structured_qualification(
            pool_name=pool_name,
            base_url=base_url,
            max_concurrency=1,
            timeout_secs=timeout_secs,
            max_age_secs=max_age_secs,
            ignore_cooldowns=False,
            catalog_registry=registry,
            manager=manager,
            credential_rotators=credential_rotators,
        )
        if not more:
            break
        results.extend(more)
        rounds += 1
        qualified = qualified_count(
            manager=manager,
            pool_name=pool_name,
            max_age_secs=max_age_secs,
        )
    summary = {
        "pool": pool_name,
        "tested": len(results),
        "passed": sum(1 for result in results if result.get("status") == "passed"),
        "failed": sum(1 for result in results if result.get("status") != "passed"),
        "qualified": qualified,
        "minimum_required": minimum_required,
        "degraded": qualified < minimum_required,
    }
    if summary["degraded"]:
        logger.warning(
            "structured qualification degraded pool=%s qualified=%d minimum_required=%d",
            pool_name,
            qualified,
            summary["minimum_required"],
        )
    return summary


async def run_modality_maintenance_cycle(
    *,
    pool_names: tuple[str, ...],
    base_url: str = "http://127.0.0.1:8642",
    input_modality: str = _DEFAULT_MODALITY,
    limit: int = 8,
    timeout_secs: float = 45.0,
    max_age_secs: float = 86_400.0,
    transient_max_age_secs: float | None = None,
    per_probe_delay_secs: float = 0.0,
    credential_rotators: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Probe input modality on a small batch of candidates across the pool set.

    The runner refreshes the catalog once, picks candidates whose catalog row
    advertises the modality (or every general-chat candidate when
    ``include_unadvertised`` is forced), stamps ``passed``/``unsupported``
    records into ``ModelCapabilityDB`` and reports a single summary line. The
    capability DB is then consulted by ``_input_modalities_allowed`` in
    ``pools.py``, so vision+tool requests stop being filtered by stale catalog
    rows within one probe cycle.

    Polite-provider semantics:

    * ``max_concurrency`` is forced to ``1`` so probes are sequential — no
      fan-out against a single upstream.
    * ``per_probe_delay_secs`` adds a small gap between consecutive probes
      so a flaky provider gets a chance to recover before the next attempt.
    * Authoritative ``passed`` / ``unsupported`` records are cached for
      ``max_age_secs`` (typically 24h — a capability claim is stable).
      ``unavailable`` records (transient 5xx / timeout / auth) are cached for
      ``transient_max_age_secs`` (typically a few hours) so the runner
      retries them sooner without re-probing every cycle.
    * Quarantined routes are skipped — the gateway's persistent and
      in-memory cooldowns prevent the maintenance cycle from turning a known
      outage into a probe storm.
    """
    from tusker_gateway.modality_qualification import run_qualification

    config = load_config()
    api_key = os.environ.get("API_KEYS", "").split(",", 1)[0].strip()
    if not api_key:
        # Mirrors the structured/tool runners — the gateway caller key is
        # always present in production via the env vault, so we treat absence
        # as a configuration error rather than silently skipping the probe.
        raise RuntimeError("API_KEYS must contain the gateway caller key")
    results = await run_qualification(
        pool_names=list(pool_names),
        base_url=base_url,
        input_modality=input_modality,
        max_concurrency=1,
        timeout_secs=timeout_secs,
        max_age_secs=max_age_secs,
        transient_max_age_secs=transient_max_age_secs,
        per_probe_delay_secs=per_probe_delay_secs,
        limit=limit,
        ignore_cooldowns=False,
        credential_rotators=credential_rotators,
    )
    counts: dict[str, int] = {}
    for result in results:
        status = str(result.get("status", "unavailable"))
        counts[status] = counts.get(status, 0) + 1
    return {
        "modality": input_modality,
        "pools": ",".join(pool_names),
        "tested": len(results),
        "passed": counts.get("passed", 0),
        "unsupported": counts.get("unsupported", 0),
        "unavailable": counts.get("unavailable", 0),
    }


async def run_composite_maintenance_cycle(
    *,
    pool_names: tuple[str, ...],
    base_url: str = "http://127.0.0.1:8642",
    limit: int = 8,
    timeout_secs: float = 45.0,
    max_age_secs: float = 86_400.0,
    credential_rotators: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Refresh stale image-plus-tool evidence for lightweight chat routes."""
    from tusker_gateway.tool_qualification import run_image_tool_qualification

    results = await run_image_tool_qualification(
        base_url=base_url,
        max_concurrency=1,
        timeout_secs=timeout_secs,
        max_age_secs=max_age_secs,
        limit=limit,
        pool_names=pool_names,
        credential_rotators=credential_rotators,
    )
    passed = sum(1 for result in results if result.get("status") == "passed")
    return {
        "pools": ",".join(pool_names),
        "tested": len(results),
        "passed": passed,
        "failed": len(results) - passed,
    }


async def run_privacy_maintenance_cycle(
    *,
    base_url: str = "http://127.0.0.1:8642",
    limit: int = 8,
    timeout_secs: float = 45.0,
    max_age_secs: float = 86_400.0,
) -> dict[str, Any]:
    """Refresh privacy-route evidence for auto-discovered ZDR candidates.

    Each probe is one bounded non-streaming chat request through the
    privacy request path (``PassthroughClient.chat(..., pool="privacy")``),
    so a pass proves the route accepted the pool's privacy policy — for
    Command Code, the ``x-cmd-zdr: 1`` header — rather than merely
    advertising a capability.
    """
    from tusker_gateway.privacy_qualification import run_privacy_qualification

    results = await run_privacy_qualification(
        base_url=base_url,
        max_concurrency=1,
        timeout_secs=timeout_secs,
        max_age_secs=max_age_secs,
        limit=limit,
    )
    counts: dict[str, int] = {}
    for result in results:
        status = str(result.get("status", "unavailable"))
        counts[status] = counts.get(status, 0) + 1
    return {
        "tested": len(results),
        "passed": counts.get("passed", 0),
        "unsupported": counts.get("unsupported", 0),
        "unavailable": counts.get("unavailable", 0),
    }

async def run_quality_warmup_cycle(
    *,
    pool_names: tuple[str, ...],
    base_url: str = "http://127.0.0.1:8642",
    providers: frozenset[str] = frozenset({"mlx-mac", "local-llm"}),
    limit: int = 8,
    timeout_secs: float = 60.0,
    max_age_secs: float = 604_800.0,
) -> dict[str, Any]:
    """Send cheap chat probes to candidates with no or stale quality evidence.

    Local providers (MLX Mac, the local LLM host) never appear in LLM Stats
    leaderboards and earn quality rows only when real traffic reaches them.
    If selection tiering keeps them below the top quality tier, that traffic
    never comes and the routes stay permanently under-scored. This cycle
    routes a small number of real ``/v1/chat/completions`` calls through the
    gateway, so the ordinary passthrough quality recording populates their
    evidence and the next selection tier reflects learned behavior instead
    of the adaptive floor.

    Candidates qualify when the quality DB has no row for them, or when
    their thin evidence (``total_calls <= 1``) has not seen a success within
    ``max_age_secs``. Quarantined and permanently failed routes are skipped,
    matching the other maintenance runners. Probes run sequentially so a
    single local host is never probed fan-out.
    """
    config = load_config()
    api_key = os.environ.get("API_KEYS", "").split(",", 1)[0].strip()
    if not api_key:
        raise RuntimeError("API_KEYS must contain the gateway caller key")

    from pathlib import Path as _Path

    from tusker_gateway.cooldown import global_tracker, is_permanently_failed
    from tusker_gateway.pools import PoolManager
    from tusker_gateway.quality import QualityDB

    quality_db = QualityDB(config.get("quality_db_path", "data/quality.db"))
    cooldown_store = None
    quality_path = config.get("quality_db_path", "data/quality.db")
    if quality_path != ":memory:":
        cooldown_store = PersistentCooldownStore(
            db_path=_Path(quality_path).parent / "cooldowns.db"
        )

    manager = PoolManager(config)
    manager.extend_pools_with_auto_catalog()
    now = time.time()
    pairs: list[tuple[str, str]] = []
    for pool_name in pool_names:
        for spec in manager.models.get(pool_name, []):
            if spec.provider.lower() not in providers:
                continue
            pair = (spec.provider, spec.model)
            if pair in pairs:
                continue
            evidence = quality_db.evidence(*pair)
            if evidence is None:
                pairs.append(pair)
                continue
            total_calls, last_success = evidence
            if total_calls <= 1 and (now - last_success) > max_age_secs:
                pairs.append(pair)
    pairs.sort()

    skipped_quarantine = 0
    probed: list[tuple[str, str]] = []
    for pair in pairs:
        if is_permanently_failed(*pair):
            continue
        try:
            if global_tracker().is_cooldown(*pair):
                skipped_quarantine += 1
                continue
        except Exception:
            logger.debug("warmup cooldown check failed", exc_info=True)
        if cooldown_store is not None:
            try:
                if cooldown_store.is_active(*pair) or cooldown_store.is_provider_active(
                    pair[0]
                ):
                    skipped_quarantine += 1
                    continue
            except Exception:
                logger.debug("warmup persistent cooldown check failed", exc_info=True)
        probed.append(pair)
        if len(probed) >= limit:
            break

    results: dict[str, int] = {"ok": 0, "failed": 0}
    timeout = aiohttp.ClientTimeout(total=timeout_secs, sock_read=timeout_secs)
    async with aiohttp.ClientSession(timeout=timeout) as session:
        for provider, model in probed:
            payload = {
                "model": f"{provider}/{model}",
                "messages": [
                    {"role": "user", "content": "Reply with the single word: ok"}
                ],
                "max_tokens": 128,
                "temperature": 0,
                "stream": False,
            }
            headers = {
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
                "X-Tusker-Cache": "bypass",
            }
            url = f"{base_url.rstrip('/')}/v1/chat/completions"
            try:
                async with session.post(url, json=payload, headers=headers) as resp:
                    if resp.status == 200:
                        body = await resp.json()
                        content = (
                            body.get("choices", [{}])[0]
                            .get("message", {})
                            .get("content", "")
                        )
                        if isinstance(content, str) and content.strip():
                            results["ok"] += 1
                        else:
                            # Dead terminal: the ordinary failure path has
                            # already recorded the outcome downstream.
                            results["failed"] += 1
                    else:
                        results["failed"] += 1
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.debug(
                    "quality warmup probe failed %s/%s: %s",
                    provider,
                    model,
                    type(exc).__name__,
                )
                results["failed"] += 1
    return {
        "pools": ",".join(pool_names),
        "providers": ",".join(sorted(providers)),
        "eligible": len(pairs),
        "skipped_quarantine": skipped_quarantine,
        "probed": len(probed),
        **results,
}


def _quality_warmup_settings() -> tuple[bool, frozenset[str], int, float, float, float, float, float]:
    raw = os.environ.get("TUSKER_QUALITY_WARMUP_ENABLED", "0")
    enabled = raw.strip().lower() not in {"0", "false", "no", "off"}
    raw_providers = os.environ.get("TUSKER_QUALITY_WARMUP_PROVIDERS", "mlx-mac,local-llm")
    providers = frozenset(
        p.strip().lower().replace("_", "-")
        for p in raw_providers.split(",")
        if p.strip()
    )
    return (
        enabled,
        providers,
        _env_int("TUSKER_QUALITY_WARMUP_LIMIT", 8),
        _env_float("TUSKER_QUALITY_WARMUP_TIMEOUT_SECS", 60.0, minimum=5.0),
        _env_float("TUSKER_QUALITY_WARMUP_MAX_AGE_SECS", 604_800.0, minimum=60.0),
        _env_float("TUSKER_QUALITY_WARMUP_INTERVAL_SECS", 21_600.0, minimum=60.0),
        _env_float("TUSKER_QUALITY_WARMUP_INITIAL_DELAY_SECS", 600.0, minimum=0.0),
    )


def _composite_qualification_settings() -> tuple[bool, int, float, float, float, float]:
    raw = os.environ.get("TUSKER_COMPOSITE_QUALIFICATION_ENABLED", "0")
    enabled = raw.strip().lower() not in {"0", "false", "no", "off"}
    return (
        enabled,
        _env_int("TUSKER_COMPOSITE_QUALIFICATION_LIMIT", 8),
        _env_float("TUSKER_COMPOSITE_QUALIFICATION_TIMEOUT_SECS", 45.0, minimum=5.0),
        _env_float("TUSKER_COMPOSITE_QUALIFICATION_MAX_AGE_SECS", 86_400.0, minimum=60.0),
        _env_float("TUSKER_COMPOSITE_QUALIFICATION_INTERVAL_SECS", 43_200.0, minimum=60.0),
        _env_float("TUSKER_COMPOSITE_QUALIFICATION_INITIAL_DELAY_SECS", 600.0, minimum=0.0),
    )


async def qualification_maintenance_loop(
    stop_event: asyncio.Event,
    *,
    credential_rotators: dict[str, Any] | None = None,
) -> None:
    """Rotate small qualification batches without blocking gateway startup."""
    config = load_config()
    pools = _maintenance_pools(config)
    if not pools:
        logger.warning("qualification maintenance disabled: no configured pools")
        return

    interval_secs = _env_float(
        "TUSKER_QUALIFICATION_MAINTENANCE_INTERVAL_SECS",
        21_600.0,
        minimum=60.0,
    )
    initial_delay_secs = _env_float(
        "TUSKER_QUALIFICATION_MAINTENANCE_INITIAL_DELAY_SECS",
        300.0,
        minimum=0.0,
    )
    limit = _env_int(
        "TUSKER_QUALIFICATION_MAINTENANCE_LIMIT",
        12,
        minimum=1,
    )
    timeout_secs = _env_float(
        "TUSKER_QUALIFICATION_MAINTENANCE_TIMEOUT_SECS",
        30.0,
        minimum=5.0,
    )
    max_age_secs = _env_float(
        "TUSKER_QUALIFICATION_MAINTENANCE_MAX_AGE_SECS",
        86_400.0,
        minimum=60.0,
    )
    base_url = (
        os.environ.get(
            "TUSKER_TOOL_QUALIFICATION_BASE_URL",
            "http://127.0.0.1:8642",
        ).strip()
        or "http://127.0.0.1:8642"
    )
    (
        composite_enabled,
        composite_limit,
        composite_timeout_secs,
        composite_max_age_secs,
        composite_interval_secs,
        composite_initial_delay_secs,
    ) = _composite_qualification_settings()
    (
        warmup_enabled,
        warmup_providers,
        warmup_limit,
        warmup_timeout_secs,
        warmup_max_age_secs,
        warmup_interval_secs,
        warmup_initial_delay_secs,
    ) = _quality_warmup_settings()
    if warmup_enabled:
        logger.info(
            "quality warmup enabled providers=%s limit=%d timeout=%.0fs "
            "max_age=%.0fs interval=%.0fs initial_delay=%.0fs",
            ",".join(sorted(warmup_providers)), warmup_limit,
            warmup_timeout_secs, warmup_max_age_secs,
            warmup_interval_secs, warmup_initial_delay_secs,
        )
    if composite_enabled:
        logger.info(
            "composite qualification enabled pools=%s limit=%d timeout=%.0fs "
            "max_age=%.0fs interval=%.0fs initial_delay=%.0fs",
            ",".join(pools), composite_limit, composite_timeout_secs,
            composite_max_age_secs, composite_interval_secs,
            composite_initial_delay_secs,
        )
    structured_enabled = _structured_qualification_enabled(config)
    structured_pool = _structured_pool_name(config)
    structured_limit = _env_int(
        "TUSKER_STRUCTURED_QUALIFICATION_LIMIT",
        4,
        minimum=1,
    )
    structured_timeout_secs = _env_float(
        "TUSKER_STRUCTURED_QUALIFICATION_TIMEOUT_SECS",
        45.0,
        minimum=5.0,
    )
    structured_max_age_secs = _env_float(
        "TUSKER_STRUCTURED_QUALIFICATION_MAX_AGE_SECS",
        21_600.0,
        minimum=60.0,
    )
    modality_enabled = _modality_qualification_enabled(config)
    modality_pools = _modality_pool_order(config)
    modality_name = _modality_name()
    modality_limit = _env_int(
        "TUSKER_MODALITY_QUALIFICATION_LIMIT",
        8,
        minimum=1,
    )
    modality_timeout_secs = _env_float(
        "TUSKER_MODALITY_QUALIFICATION_TIMEOUT_SECS",
        45.0,
        minimum=5.0,
    )
    modality_max_age_secs = _env_float(
        "TUSKER_MODALITY_QUALIFICATION_MAX_AGE_SECS",
        86_400.0,
        minimum=60.0,
    )
    modality_transient_max_age_secs = _env_float(
        "TUSKER_MODALITY_QUALIFICATION_TRANSIENT_MAX_AGE_SECS",
        21_600.0,
        minimum=60.0,
    )
    modality_per_probe_delay_secs = _env_float(
        "TUSKER_MODALITY_QUALIFICATION_PER_PROBE_DELAY_SECS",
        2.0,
        minimum=0.0,
    )
    modality_initial_delay_secs = _env_float(
        "TUSKER_MODALITY_QUALIFICATION_INITIAL_DELAY_SECS",
        600.0,
        minimum=0.0,
    )
    modality_interval_secs = _env_float(
        "TUSKER_MODALITY_QUALIFICATION_INTERVAL_SECS",
        43_200.0,
        minimum=60.0,
    )
    privacy_enabled = _privacy_qualification_enabled(config)
    privacy_limit = _env_int(
        "TUSKER_PRIVACY_QUALIFICATION_LIMIT",
        8,
        minimum=1,
    )
    privacy_timeout_secs = _env_float(
        "TUSKER_PRIVACY_QUALIFICATION_TIMEOUT_SECS",
        45.0,
        minimum=5.0,
    )
    privacy_max_age_secs = _env_float(
        "TUSKER_PRIVACY_QUALIFICATION_MAX_AGE_SECS",
        86_400.0,
        minimum=60.0,
    )
    privacy_initial_delay_secs = _env_float(
        "TUSKER_PRIVACY_QUALIFICATION_INITIAL_DELAY_SECS",
        600.0,
        minimum=0.0,
    )
    privacy_interval_secs = _env_float(
        "TUSKER_PRIVACY_QUALIFICATION_INTERVAL_SECS",
        43_200.0,
        minimum=60.0,
    )
    prune_enabled = _env_float("TUSKER_QUALITY_EVENT_PRUNE_ENABLED", 1.0) > 0
    prune_interval_secs = _env_float(
        "TUSKER_QUALITY_EVENT_PRUNE_INTERVAL_SECS",
        43_200.0,
        minimum=60.0,
    )

    logger.info(
        "qualification maintenance started interval=%.0fs initial_delay=%.0fs limit=%d pools=%s",
        interval_secs,
        initial_delay_secs,
        limit,
        ",".join(pools),
    )
    if structured_enabled:
        logger.info(
            "structured qualification enabled pool=%s limit=%d timeout=%.0fs max_age=%.0fs",
            structured_pool,
            structured_limit,
            structured_timeout_secs,
            structured_max_age_secs,
        )
    if modality_enabled:
        logger.info(
            "modality qualification enabled modality=%s pools=%s limit=%d "
            "timeout=%.0fs max_age=%.0fs transient_max_age=%.0fs "
            "per_probe_delay=%.1fs interval=%.0fs initial_delay=%.0fs",
            modality_name,
            ",".join(modality_pools),
            modality_limit,
            modality_timeout_secs,
            modality_max_age_secs,
            modality_transient_max_age_secs,
            modality_per_probe_delay_secs,
            modality_interval_secs,
            modality_initial_delay_secs,
        )
    first_cycle = True
    pool_index = 0
    modality_next_due_at = (
        time.monotonic() + modality_initial_delay_secs if modality_enabled else None
    )
    # Composite runs on its own ``initial_delay`` + ``interval`` clock, like
    # the modality probe. Scheduling the first run at the full interval left
    # a pod that lives hours with no composite evidence at all, so every
    # image-plus-tools request was filtered down to the curated routes that
    # the static pool already listed.
    composite_next_due_at = (
        time.monotonic() + composite_initial_delay_secs if composite_enabled else None
    )
    warmup_next_due_at = (
        time.monotonic() + warmup_initial_delay_secs if warmup_enabled else None
    )
    # Privacy evidence gates auto-discovered ZDR routes, so it also needs its
    # first run shortly after startup instead of one full interval later.
    privacy_next_due_at = (
        time.monotonic() + privacy_initial_delay_secs if privacy_enabled else None
    )
    # Event pruning runs shortly after startup so a fresh deploy trims the
    # accumulated table instead of waiting a full interval.
    prune_next_due_at = time.monotonic() + 300.0 if prune_enabled else None
    while not stop_event.is_set():
        # The tool/structured probes run on a coarse cadence (typically
        # every few hours) while the modality probe runs on its own
        # ``initial_delay`` + ``interval`` clock. Wake up for whichever is
        # due next so the modality probe can fire independently of the tool
        # cycle — otherwise it would wait for the next tool cycle and miss
        # the configured initial_delay by hours.
        tool_delay = initial_delay_secs if first_cycle else interval_secs
        if modality_enabled and modality_next_due_at is not None:
            modality_delay = max(
                0.0,
                modality_next_due_at - time.monotonic(),
            )
        else:
            modality_delay = float("inf")
        if composite_enabled and composite_next_due_at is not None:
            composite_delay = max(0.0, composite_next_due_at - time.monotonic())
        else:
            composite_delay = float("inf")
        if warmup_enabled and warmup_next_due_at is not None:
            warmup_delay = max(0.0, warmup_next_due_at - time.monotonic())
        else:
            warmup_delay = float("inf")
        if privacy_enabled and privacy_next_due_at is not None:
            privacy_delay = max(0.0, privacy_next_due_at - time.monotonic())
        else:
            privacy_delay = float("inf")
        delay = min(tool_delay, modality_delay, composite_delay, warmup_delay, privacy_delay)
        first_cycle = False
        if await _wait_or_stop(stop_event, delay):
            return
        now_mono = time.monotonic()
        # The tool cycle is due only when we just woke from the tool cadence
        # (``delay == tool_delay`` and that delay has elapsed). The modality
        # cycle is due only when ``now_mono >= modality_next_due_at``.
        # These two are independent so a modality probe firing early does
        # not pull the tool cycle along with it.
        tool_due = tool_delay <= modality_delay
        if tool_due:
            pool_name = pools[pool_index % len(pools)]
            pool_index += 1
            try:
                summary = await run_maintenance_cycle(
                    pool_name=pool_name,
                    base_url=base_url,
                    limit=limit,
                    timeout_secs=timeout_secs,
                    max_age_secs=max_age_secs,
                    credential_rotators=credential_rotators,
                )
                logger.info("qualification maintenance result=%s", summary)
                if structured_enabled:
                    structured_summary = await run_structured_maintenance_cycle(
                        pool_name=structured_pool,
                        base_url=base_url,
                        limit=structured_limit,
                        timeout_secs=structured_timeout_secs,
                        max_age_secs=structured_max_age_secs,
                        credential_rotators=credential_rotators,
                    )
                    logger.info(
                        "structured qualification result=%s",
                        structured_summary,
                    )
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                # Keep the scheduler alive and avoid logging provider response data.
                logger.warning(
                    "qualification maintenance cycle failed pool=%s error_class=%s",
                    pool_name,
                    type(exc).__name__,
                )
        if composite_enabled and composite_next_due_at is not None and now_mono >= composite_next_due_at:
            try:
                composite_summary = await run_composite_maintenance_cycle(
                    pool_names=tuple(pools),
                    base_url=base_url,
                    limit=composite_limit,
                    timeout_secs=composite_timeout_secs,
                    max_age_secs=composite_max_age_secs,
                    credential_rotators=credential_rotators,
                )
                logger.info("composite qualification result=%s", composite_summary)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.warning(
                    "composite qualification cycle failed error_class=%s",
                    type(exc).__name__,
                )
            finally:
                composite_next_due_at = time.monotonic() + composite_interval_secs
        # Modality probe: independent cadence. If due, run after the tool
        # cycle completes (so a slow tool probe doesn't delay the modality
        # probe's clock). Reschedule relative to *now*.
        if (
            modality_enabled
            and modality_next_due_at is not None
            and now_mono >= modality_next_due_at
        ):
            try:
                modality_summary = await run_modality_maintenance_cycle(
                    pool_names=modality_pools,
                    base_url=base_url,
                    input_modality=modality_name,
                    limit=modality_limit,
                    timeout_secs=modality_timeout_secs,
                    max_age_secs=modality_max_age_secs,
                    transient_max_age_secs=modality_transient_max_age_secs,
                    per_probe_delay_secs=modality_per_probe_delay_secs,
                    credential_rotators=credential_rotators,
                )
                logger.info(
                    "modality qualification result=%s",
                    modality_summary,
                )
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.warning(
                    "modality qualification cycle failed error_class=%s",
                    type(exc).__name__,
                )
            finally:
                modality_next_due_at = time.monotonic() + modality_interval_secs
        # Quality warm-up: independent cadence, last so a slow earlier cycle
        # never delays its clock. Reschedule relative to *now*.
        if (
            warmup_enabled
            and warmup_next_due_at is not None
            and now_mono >= warmup_next_due_at
        ):
            try:
                warmup_summary = await run_quality_warmup_cycle(
                    pool_names=tuple(pools),
                    base_url=base_url,
                    providers=warmup_providers,
                    limit=warmup_limit,
                    timeout_secs=warmup_timeout_secs,
                    max_age_secs=warmup_max_age_secs,
                )
                logger.info("quality warmup result=%s", warmup_summary)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.warning(
                    "quality warmup cycle failed error_class=%s",
                    type(exc).__name__,
                )
            finally:
                warmup_next_due_at = time.monotonic() + warmup_interval_secs
        if prune_enabled and prune_next_due_at is not None and now_mono >= prune_next_due_at:
            try:
                from tusker_gateway.quality import QualityDB

                quality_cfg = load_config()
                removed = QualityDB(quality_cfg["quality_db_path"]).prune_events()
                logger.info("quality event prune removed=%d", removed)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.warning(
                    "quality event prune failed error_class=%s",
                    type(exc).__name__,
                )
            finally:
                prune_next_due_at = time.monotonic() + prune_interval_secs
        if privacy_enabled and privacy_next_due_at is not None and now_mono >= privacy_next_due_at:
            try:
                privacy_summary = await run_privacy_maintenance_cycle(
                    base_url=base_url,
                    limit=privacy_limit,
                    timeout_secs=privacy_timeout_secs,
                    max_age_secs=privacy_max_age_secs,
                )
                logger.info("privacy qualification result=%s", privacy_summary)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.warning(
                    "privacy qualification cycle failed error_class=%s",
                    type(exc).__name__,
                )
            finally:
                privacy_next_due_at = time.monotonic() + privacy_interval_secs


async def retention_maintenance_loop(stop_event: asyncio.Event) -> None:
    """Prune expired turn captures and audit events on a daily cadence.

    Retention is a state-hygiene guarantee, not a qualification probe, so it
    must not share the qualification scheduler's switches: a deployment with
    qualification maintenance disabled (or an operator turning the unrelated
    quality-event pruning off) still has to honour the documented 7-day
    capture window and 90-day audit window.
    """
    from tusker_gateway.retention import run_retention_prune

    interval_secs = _env_float(
        "TUSKER_RETENTION_PRUNE_INTERVAL_SECS",
        86_400.0,
        minimum=60.0,
    )
    initial_delay_secs = _env_float(
        "TUSKER_RETENTION_PRUNE_INITIAL_DELAY_SECS",
        300.0,
        minimum=0.0,
    )
    next_due_at = time.monotonic() + initial_delay_secs
    logger.info(
        "retention maintenance started interval=%.0fs initial_delay=%.0fs",
        interval_secs,
        initial_delay_secs,
    )
    while not stop_event.is_set():
        delay = max(0.0, next_due_at - time.monotonic())
        try:
            await asyncio.wait_for(stop_event.wait(), timeout=delay)
            break
        except asyncio.TimeoutError:
            pass
        except asyncio.CancelledError:
            raise
        try:
            removed = await asyncio.to_thread(run_retention_prune)
            logger.info("retention prune result=%s", removed)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.warning(
                "retention prune failed error_class=%s",
                type(exc).__name__,
            )
        next_due_at = time.monotonic() + interval_secs


async def cooldown_rehydration_loop(stop_event: asyncio.Event) -> None:
    """Periodically re-hydrate persistent cooldowns into the live tracker.

    The tracker is process-local. ``PersistentCooldownStore.record`` writes
    every cooldown to the shared store, but startup hydration is the only
    consumer, so with more than one replica a long quota window recorded by
    one pod goes unenforced on the other until a restart. On 2026-11-30 the
    same ``opencode-go`` models were dispatched upstream at 11:23Z and again
    at 13:05Z despite a 15-day monthly-quota cooldown.

    The merge only ever widens a window
    (``max(existing_until, stored_until)``), never shortens one, so a pod
    that already honoured a longer window keeps it.
    """
    from pathlib import Path

    from tusker_gateway.config import load_config
    from tusker_gateway.cooldown import global_tracker
    from tusker_gateway.persistent_cooldown import PersistentCooldownStore

    interval_secs = _env_float("TUSKER_COOLDOWN_REHYDRATE_INTERVAL_SECS", 90.0, minimum=10.0)
    initial_delay_secs = _env_float(
        "TUSKER_COOLDOWN_REHYDRATE_INITIAL_DELAY_SECS", 30.0, minimum=0.0
    )
    logger.info(
        "cooldown rehydration started interval=%.0fs initial_delay=%.0fs",
        interval_secs,
        initial_delay_secs,
    )
    next_due_at = time.monotonic() + initial_delay_secs
    while not stop_event.is_set():
        delay = max(0.0, next_due_at - time.monotonic())
        try:
            await asyncio.wait_for(stop_event.wait(), timeout=delay)
            break
        except asyncio.TimeoutError:
            pass
        except asyncio.CancelledError:
            raise

        def _merge() -> int:
            config = load_config()
            db_dir = Path(config.get("quality_db_path", "data/quality.db")).parent
            store = PersistentCooldownStore(db_path=db_dir / "cooldowns.db")
            return store.rehydrate(global_tracker())

        try:
            merged = await asyncio.to_thread(_merge)
            if merged:
                logger.info("cooldown rehydration merged %d windows", merged)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            # A merge failure must never take the loop down: the next tick
            # retries and the in-memory tracker keeps whatever it has.
            logger.warning(
                "cooldown rehydration failed error_class=%s",
                type(exc).__name__,
            )
        next_due_at = time.monotonic() + interval_secs
