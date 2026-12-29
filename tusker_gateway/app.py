"""Application factory: assemble aiohttp app from modules."""

import asyncio
import logging
import os
from typing import TYPE_CHECKING, Any

import aiohttp
from aiohttp import web

from tusker_gateway.auth import AuthMiddleware
from tusker_gateway.audit import AuditLogger, attach_audit_middleware, load_audit_config_from_env
from tusker_gateway.budget import BudgetTracker, load_budget_config_from_env
from tusker_gateway.cache import ResponseCache, load_cache_config_from_env
from tusker_gateway.circuit_breaker import CircuitBreaker, load_circuit_config_from_env
from tusker_gateway.config import load_config
from tusker_gateway.config_runtime import ConfigRuntime
from tusker_gateway.dashboard import (
    dashboard_breakers,
    dashboard_cooldowns,
    dashboard_handler,
    dashboard_guardrails,
    dashboard_meta,
    dashboard_pools,
    dashboard_quality,
    dashboard_quota,
)
from tusker_gateway.endpoints import (
    chat_completions_handler,
    images_handler,
    metrics_handler,
    models_handler,
    rerank_handler,
    embeddings_handler,
    responses_handler,
    tts_handler,
    transcription_handler,
    video_handler,
 )
from tusker_gateway.anthropic_adapter import anthropic_messages_handler
from tusker_gateway.mcp_guard import mcp_handler

from tusker_gateway.errors import GatewayError, openai_error
from tusker_gateway.health import health_handler, ready_handler, status_handler
from tusker_gateway.memory import hindsight_compat_handler, hindsight_version_handler, memory_handler
from tusker_gateway.admin import (
    admin_audit_events,
    admin_breakers,
    admin_catalog,
    admin_claude_auth_status,
    admin_cooldowns,
    admin_diagnostics,
    admin_keys,
    admin_login,
    admin_logout,
    admin_page,
    admin_pools,
    admin_providers,
    admin_session,
    admin_usage,
    attach_admin_access_middleware,
)
from tusker_gateway.guardrails import init_guard_pipeline, load_guardrails_config_from_env
from tusker_gateway.deadline import attach_deadline_middleware, load_deadline_config_from_env
from tusker_gateway.idempotency import (
    IdempotencyStore,
    attach_idempotency_middleware,
    load_idempotency_config_from_env,
)
from tusker_gateway.identity import (
    IdentityConfig,
    IdentityStore,
    attach_authorization_middleware,
    load_identity_config_from_env,
)
from tusker_gateway.metrics import MetricsRegistry
from tusker_gateway.oauth_refresh_lock import bind_metrics_registry
from tusker_gateway.rate_limit import RateLimiter, load_rate_limit_config_from_env
from tusker_gateway.observability import attach_request_id_middleware, AccessLog
from tusker_gateway.provider_health import provider_health_handler
from tusker_gateway.tracing import Tracer, load_tracer_config_from_env
from tusker_gateway.providers.capabilities import (
    CapabilitiesRegistry,
    capabilities_refresh_loop,
)
from tusker_gateway.model_capability import ModelCapabilityDB
from tusker_gateway.providers.rerank import RerankHandler
from tusker_gateway.providers.embed import EmbedHandler
from tusker_gateway.quality import QualityDB


if TYPE_CHECKING:
    from tusker_gateway.passthrough import CodexTokenRotator


def create_app() -> web.Application:
    """Build and return the aiohttp Application."""
    # Configure structured logging for the gateway.
    log_level = os.environ.get("TUSKER_LOG_LEVEL", "INFO").upper()
    logging.basicConfig(
        level=getattr(logging, log_level, logging.INFO),
        format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
        datefmt="%Y-%m-%dT%H:%M:%S",
    )
    log = logging.getLogger("tusker_gateway.app")

    # Client request bodies can carry base64 images from tool results: three
    # ~4.6 MiB images reached ~14 MiB and were rejected by the 10 MiB cap
    # (req_e46dbc2861aa63e1). The cap is explicit and configurable, matching
    # the worker's own limit (TUSKER_WORKER_MAX_BODY_MIB, default 16 MiB), so
    # the gateway does not reject a turn the worker would have accepted.
    max_body_mib = int(os.environ.get("TUSKER_GATEWAY_MAX_BODY_MIB", "16"))
    max_body = max_body_mib * 1024 * 1024
    app = web.Application(client_max_size=max_body)
    app["config"] = load_config()
    # DB-backed config store (opt-in). When enabled, provides runtime_config
    # and identity_config that can override static config on generation change.
    if os.environ.get("TUSKER_CONFIG_DATABASE_ENABLED", "").strip().lower() in {"1", "true", "yes", "on"}:
        try:
            from tusker_gateway.config_store import ConfigStore
            store = ConfigStore(
                database=None,
                fallback_config=app["config"],
                fallback_identity_config=IdentityConfig(),
            )
            app["config_store"] = store

            async def _reload_config() -> bool:
                runtime = app.get("config_runtime")
                if runtime is not None:
                    return await runtime.apply_reload()
                return bool(store.reload_now())
            app["reload_config"] = _reload_config

            app["config_runtime_status"] = {}
            app["config_generation"] = 0
            app["config"]["_persist_credentials"] = getattr(store, "persist_credentials", None)
            app["config"]["_load_oauth_credentials"] = getattr(store, "load_oauth_credentials", None)
            app["config"]["_oauth_refresh_lock"] = getattr(store, "oauth_refresh_lock", None)
            app["config_runtime"] = ConfigRuntime(app)
        except Exception as exc:
            log.warning("config store init failed (legacy config will be used): %s", exc)
    app["quality_db"] = QualityDB(app["config"]["quality_db_path"])
    app["model_capabilities"] = ModelCapabilityDB(
        app["config"].get("model_capability_db_path", "data/model_capability.db")
    )

    # Release 1 capabilities: cache, budget, metrics. All default-disabled
    # via env so existing deployments are unaffected.
    metrics = MetricsRegistry()
    metrics.add_meta("version", "0.1.0")
    app["metrics"] = metrics
    bind_metrics_registry(metrics)

    cache_cfg = load_cache_config_from_env()
    app["cache"] = ResponseCache(cache_cfg)

    budget_cfg = load_budget_config_from_env()
    app["budget"] = BudgetTracker(budget_cfg)

    # Release 2 capabilities: circuit breaker, rate limiter, OTLP tracing,
    # dashboard. All default-disabled via env.
    breaker_cfg = load_circuit_config_from_env()
    app["breaker"] = CircuitBreaker(breaker_cfg)

    ratelimit_cfg = load_rate_limit_config_from_env()
    app["ratelimit"] = RateLimiter(ratelimit_cfg)

    tracer_cfg = load_tracer_config_from_env()
    app["tracer"] = Tracer(tracer_cfg)

    # Enterprise controls: identity policy, tamper-evident audit, bounded
    # request deadlines, and persistent duplicate suppression.
    identity_store = IdentityStore(load_identity_config_from_env())
    app["identity_store"] = identity_store
    audit = AuditLogger(load_audit_config_from_env())
    app["audit"] = audit
    deadline_cfg = load_deadline_config_from_env()
    app["deadline_config"] = deadline_cfg
    idempotency = IdempotencyStore(load_idempotency_config_from_env())
    app["idempotency"] = idempotency
    log.info(
        "enterprise controls identities=%d strict_identity=%s audit=%s "
        "deadline_ms=%d idempotency=%s",
        len(identity_store.config.identities),
        identity_store.config.required,
        audit.config.enabled,
        deadline_cfg.default_timeout_ms if deadline_cfg.enabled else 0,
        idempotency.config.enabled,
    )

    # Release 3: semantic cache (optional, default-disabled).
    try:
        from tusker_gateway.semantic_cache import SemanticCache, load_semantic_cache_config_from_env
        sem_cache_cfg = load_semantic_cache_config_from_env()
        app["semantic_cache"] = SemanticCache(sem_cache_cfg)
        if sem_cache_cfg.enabled:
            log.info(
                "semantic cache configured enabled=true similarity=%.2f model=%s revision=%s local_files_only=%s deterministic_only=%s excluded_pools=%s",
                sem_cache_cfg.similarity_threshold,
                sem_cache_cfg.model_name,
                sem_cache_cfg.model_revision or "unversioned",
                sem_cache_cfg.local_files_only,
                sem_cache_cfg.require_deterministic,
                ",".join(sem_cache_cfg.excluded_pools) or "none",
            )
        else:
            log.info("semantic cache disabled")
    except ImportError:
        log.info("semantic cache unavailable (missing deps: chromadb, sentence-transformers)")
        app["semantic_cache"] = None

    # Guardrails: default-disabled via env.
    guard_cfg = load_guardrails_config_from_env()
    app["guard_pipeline"] = init_guard_pipeline(guard_cfg)
    if guard_cfg.get("enabled", False):
        log.info("guardrails enabled (max_output=%s)", guard_cfg.get("max_output_tokens"))
    else:
        log.info("guardrails disabled")

    # Response-side redaction restore: the tokenizer used by the
    # SecretRedactionGuard; None when redaction is off or key is absent.
    app["redaction_tokenizer"] = _extract_redaction_tokenizer(app["guard_pipeline"])

    # Persist learned route signals (context windows) in the active backend.
    try:
        from tusker_gateway.context_limits import configure_learned_context_window_store

        configure_learned_context_window_store()
    except Exception:
        log.warning("learned context window store could not be configured", exc_info=True)



    # Shared PoolManager so catalog refresh + session stickiness +
    # cooldown state are consistent across all request handlers.
    from tusker_gateway.pools import PoolManager
    app["pool_manager"] = PoolManager(app["config"])
    app["pool_manager"]._quality = app["quality_db"]

    # Image generation handler (Phase: image/video generation support).
    from tusker_gateway.providers.image_generation import ImageGenerationHandler
    # Build one rotator per OAuth/Codex provider. These pools are deliberately
    # independent: a Copilot token must never be selected for chatgpt.com, and
    # a Codex credential must never be used to authenticate a Copilot catalog.
    from tusker_gateway.passthrough import CodexTokenRotator
    from tusker_gateway.persistent_cooldown import PersistentCooldownStore
    config = app["config"]
    from pathlib import Path

    cooldown_db_path = (
        Path(config.get("quality_db_path", "data/quality.db")).parent / "cooldowns.db"
    )
    try:
        model_exclusion_store = PersistentCooldownStore(cooldown_db_path)
    except Exception:
        model_exclusion_store = None
        logging.getLogger("tusker_gateway.startup").warning(
            "credential model exclusion storage unavailable", exc_info=True
        )
    credential_rotators: dict[str, CodexTokenRotator] = {}
    configured_pools = config.get("credential_pools")
    if isinstance(configured_pools, dict):
        for provider_name, credentials in configured_pools.items():
            provider = str(provider_name).lower()
            if provider not in {
                "openai-codex",
                "github-copilot",
                "github-copilot-enterprise",
            } or not isinstance(credentials, list):
                continue
            credential_rotators[provider] = CodexTokenRotator(
                [credential for credential in credentials if isinstance(credential, dict)],
                auth_file=(config.get("auth_file") if provider == "openai-codex" else None),
                provider=provider,
                persist_credentials=config.get("_persist_credentials"),
                load_credentials=config.get("_load_oauth_credentials"),
                refresh_lock=config.get("_oauth_refresh_lock"),
                model_exclusion_store=model_exclusion_store,
            )
    codex_rotator = credential_rotators.get("openai-codex")
    if codex_rotator is None:
        codex_rotator = CodexTokenRotator(
            config.get("codex_credentials") or [],
            auth_file=config.get("auth_file"),
            provider="openai-codex",
            persist_credentials=config.get("_persist_credentials"),
            load_credentials=config.get("_load_oauth_credentials"),
            refresh_lock=config.get("_oauth_refresh_lock"),
            model_exclusion_store=model_exclusion_store,
        )
    credential_rotators["openai-codex"] = codex_rotator
    app["credential_rotators"] = credential_rotators
    app["codex_rotator"] = codex_rotator
    # Ranking reads the rotators through this one mapping, which
    # ConfigRuntime._rebuild_rotators updates in place on every reload.
    app["pool_manager"].credential_rotators = credential_rotators
    capability_registry = CapabilitiesRegistry(
        provider_keys=config.get("provider_api_keys", {}),
        codex_rotator=codex_rotator,
        model_capability_db=app["model_capabilities"],
    )
    app["capability_registry"] = capability_registry
    app["image_handler"] = ImageGenerationHandler(
        app["config"], capability_registry=capability_registry
    )
    # TTS, transcription and video handlers (OpenAI-compatible media endpoints).
    from tusker_gateway.providers.stt import STTHandler
    from tusker_gateway.providers.tts import TTSHandler
    from tusker_gateway.providers.video import VideoHandler
    app["tts_handler"] = TTSHandler(
        app["config"], capability_registry=capability_registry
    )
    app["stt_handler"] = STTHandler(
        app["config"], capability_registry=capability_registry
    )
    app["video_handler"] = VideoHandler(
        app["config"], capability_registry=capability_registry
    )
    app["rerank_handler"] = RerankHandler(
        app["config"], capability_db=app["model_capabilities"]
    )
    app["embed_handler"] = EmbedHandler(
        app["config"], capability_db=app["model_capabilities"]
    )

    async def on_startup(app):
        startup_log = logging.getLogger("tusker_gateway.startup")
        config = app["config"]
        app["http_session"] = aiohttp.ClientSession(
            timeout=aiohttp.ClientTimeout(
                total=max(120.0, deadline_cfg.max_timeout_ms / 1000)
            ),
        )
        for rotator in app.get("credential_rotators", {}).values():
            # The rotators are constructed before aiohttp startup so they can
            # also be passed to handlers during app assembly. Attach the
            # shared session before catalog/capability refresh begins.
            rotator._http = app["http_session"]
        startup_log.info("HTTP session created")
        # Apply database-backed credentials before catalog and capability
        # refreshes. Otherwise startup can probe stale environment credentials
        # before the background config poller gets its first turn.
        config_runtime = app.get("config_runtime")
        if config_runtime is not None and config_runtime.enabled():
            await config_runtime.initialize()
            config = app["config"]
        # One stop signal controls every refresh loop using the shared session.
        stop_event = asyncio.Event()
        app["refresh_stop_event"] = stop_event
        # Single-precision epoch columns (cooldown expiry, rate-limit refill,
        # cache/idempotency TTLs, audit created_at) lose up to ±64 s on
        # PostgreSQL: `REAL` is float4 there, and at ~1.7e9 epoch seconds one
        # ulp is 128 s. Widen them once per process, before any store writes
        # a fresh timestamp. No stored value moves — the cast is exact.
        from tusker_gateway.storage import shared_database, widen_epoch_columns

        try:
            widen_epoch_columns(
                shared_database(config.get("quality_db_path", "data/quality.db"))
            )
        except Exception as exc:  # pragma: no cover - startup resilience
            startup_log.warning(
                "epoch column widening skipped: %s", exc.__class__.__name__
            )
        # Hydrate persistent cooldowns into the in-memory tracker
        try:
            from pathlib import Path as _P
            from tusker_gateway.cooldown import global_tracker
            from tusker_gateway.persistent_cooldown import PersistentCooldownStore
            db_dir = _P(config.get("quality_db_path", "data/quality.db")).parent
            store = PersistentCooldownStore(db_path=db_dir / "cooldowns.db")
            loaded_models = store.hydrate(global_tracker())
            loaded_providers = store.hydrate_providers(global_tracker())
            loaded_permanent = store.hydrate_permanent_failures()
            purged = store.purge_expired()
            startup_log.info("cooldowns hydrated: %d model, %d provider, %d permanent, %d expired purged", loaded_models, loaded_providers, loaded_permanent, purged)
        except Exception as exc:
            startup_log.warning("cooldown hydration failed: %s", exc)
        # Start OTLP trace flusher.
        tracer = app.get("tracer")
        if tracer is not None and getattr(tracer, "enabled", False):
            await tracer.start()
            startup_log.info("OTLP tracer started (endpoint=%s)", tracer._config.endpoint)
        # Initialize semantic cache embedding model.
        sem_cache = app.get("semantic_cache")
        if sem_cache is not None and sem_cache.enabled:
            await sem_cache.initialize()
            startup_log.info(
                "semantic cache initialization complete enabled=%s",
                sem_cache.enabled,
            )
        # Dynamic model catalog refresh (provider-native catalogs plus
        # Codex/Copilot/OpenRouter/OpenCode/Xiaomi and models.dev). Initial
        # refresh is synchronous so
        # the pool has data on the first request; the background loop keeps it fresh.
        catalog_enabled = os.environ.get("TUSKER_CATALOG_ENABLED", "1").strip().lower()
        if catalog_enabled not in {"0", "false", "no", "off"}:
            try:
                from tusker_gateway.catalog import (
                    CatalogRegistry,
                    catalog_refresh_loop,
                )
                interval_secs = float(os.environ.get("TUSKER_CATALOG_REFRESH_SECS", "300"))
                registry = CatalogRegistry.default(
                    config.get("providers"),
                    model_capability_db=app["model_capabilities"],
                )
                # Wire API keys into catalog clients that need them.
                _wire_catalog_api_keys(
                    registry, config.get("provider_api_keys", {}),
                    codex_rotator=app.get("codex_rotator"),
                    credential_rotators=app.get("credential_rotators"),
                    provider_registry=config.get("providers"),
                )
                # Wire into PoolManager so extend_pools_with_catalog() can read.
                pool_manager = app.get("pool_manager")
                app["catalog_registry"] = registry
                if pool_manager is not None:
                    pool_manager.catalog_registry = registry
                    # PoolManager built its value cost model before the
                    # registry existed; bind it now or pricing (and with
                    # it the value term and pacing) stays inert forever.
                    bind_registry = getattr(
                        getattr(pool_manager, "_value_cost_model", None),
                        "bind_registry",
                        None,
                    )
                    if callable(bind_registry):
                        bind_registry(registry)
                startup_timeout_secs = float(
                    os.environ.get("TUSKER_CATALOG_STARTUP_TIMEOUT_SECS", "10")
                )
                catalog_started = asyncio.get_running_loop().time()
                try:
                    await asyncio.wait_for(
                        registry.refresh_all(app["http_session"]),
                        timeout=startup_timeout_secs,
                    )
                except asyncio.TimeoutError:
                    startup_log.warning(
                        "catalog initial refresh timed out after %.1fs; continuing with static pools",
                        startup_timeout_secs,
                    )
                except Exception as exc:
                    startup_log.warning(
                        "catalog initial refresh failed; continuing with static pools: %s",
                        exc,
                    )
                startup_log.info(
                    "catalog initial refresh window elapsed=%.1fs",
                    asyncio.get_running_loop().time() - catalog_started,
                )
                if pool_manager is not None:
                    catalog_counts = pool_manager.extend_pools_with_catalog()
                    auto_catalog = pool_manager.extend_pools_with_auto_catalog()
                    startup_log.info(
                        "catalog confirmed %d pool entries; auto_catalog pools: %s",
                        sum(catalog_counts.values()),
                        {k: len(v) for k, v in auto_catalog.items()},
                    )
                app["catalog_task"] = asyncio.create_task(
                    catalog_refresh_loop(
                        registry,
                        app["http_session"],
                        interval_secs,
                        stop_event,
                        on_refresh=(
                            pool_manager.extend_pools_with_auto_catalog
                            if pool_manager is not None
                            else None
                        ),
                    ),
                    name="catalog-refresh",
                )
                startup_log.info(
                    "catalog refresh task started (interval=%.0fs, providers=%s)",
                    interval_secs,
                    ", ".join(sorted({c.provider for c in registry._clients.values()})),
                )
            except Exception as exc:
                startup_log.warning("catalog refresh failed to start: %s", exc)
        capabilities_enabled = os.environ.get(
            "TUSKER_CAPABILITIES_ENABLED", "1"
        ).strip().lower()
        # RTK (token-saver) opt-in. Default OFF — RTK is a best-effort
        # text compressor and we want operators to enable it explicitly
        # once they've reviewed the filter set. See tusker_gateway.rtk.
        rtk_enabled = os.environ.get(
            "TUSKER_RTK_ENABLED", "0"
        ).strip().lower() in {"1", "true", "yes", "on"}
        from tusker_gateway.rtk import set_enabled as rtk_set_enabled

        # Set the global explicitly in both directions. This matters for
        # in-process reloads/tests where a previous app instance may have
        # enabled RTK before a new instance starts with the flag off.
        rtk_set_enabled(rtk_enabled)
        app["rtk_enabled"] = rtk_enabled
        startup_log.info(
            "rtk token-saver state enabled=%s env=TUSKER_RTK_ENABLED",
            rtk_enabled,
        )
        from tusker_gateway.tool_formats import tool_diagnostics_enabled

        startup_log.info(
            "tool markup diagnostics state enabled=%s env=TUSKER_TOOL_DIAGNOSTICS",
            tool_diagnostics_enabled(),
        )
        startup_log.info(
            "provider auth inventory static_keys=%s credential_pools=%s",
            sorted(
                provider for provider, key in config.get("provider_api_keys", {}).items()
                if key
            ),
            {
                provider: len(credentials)
                for provider, credentials in config.get("credential_pools", {}).items()
            },
        )
        if capabilities_enabled not in {"0", "false", "no", "off"}:
            interval_secs = float(
                os.environ.get("TUSKER_CAPABILITIES_REFRESH_SECS", "3600")
            )
            app["capabilities_task"] = asyncio.create_task(
                capabilities_refresh_loop(
                    app["capability_registry"],
                    app["http_session"],
                    interval_secs,
                    stop_event,
                ),
                name="capabilities-refresh",
            )
            # The loop performs its first refresh immediately. Yield once so
            # startup requests see discovered media providers when available.
            await asyncio.sleep(0)
            startup_log.info(
                "capability refresh task started (interval=%.0fs)",
                interval_secs,
            )
        qualification_enabled = os.environ.get(
            "TUSKER_QUALIFICATION_MAINTENANCE_ENABLED", "0"
        ).strip().lower() not in {"0", "false", "no", "off"}
        media_qualification_enabled = os.environ.get(
            "TUSKER_MEDIA_QUALIFICATION_ENABLED", "0"
        ).strip().lower() not in {"0", "false", "no", "off"}
        if qualification_enabled or media_qualification_enabled:
            from tusker_gateway.maintenance_primary import maintenance_primary_loop

            maintenance_status: dict[str, Any] = {}
            app["maintenance_primary_status"] = maintenance_status
            maintenance_task = asyncio.create_task(
                maintenance_primary_loop(
                    stop_event,
                    credential_rotators=app.get("credential_rotators"),
                    status=maintenance_status,
                ),
                name="maintenance-primary",
            )
            app["maintenance_task"] = maintenance_task
            if qualification_enabled:
                app["qualification_task"] = maintenance_task
            if media_qualification_enabled:
                app["media_qualification_task"] = maintenance_task
            startup_log.info(
                "maintenance primary supervisor started (qualification=%s media=%s)",
                qualification_enabled,
                media_qualification_enabled,
            )
        # Retention pruning is a state-hygiene guarantee and must run even
        # when qualification maintenance is disabled.
        from tusker_gateway.maintenance import retention_maintenance_loop

        app["retention_task"] = asyncio.create_task(
            retention_maintenance_loop(stop_event),
            name="retention-maintenance",
        )
        startup_log.info("retention maintenance task started")
        # Re-hydrate persistent cooldowns so a replica that never saw a 429
        # still honours the shared store's windows. With more than one
        # replica, pod-local tracker state diverges the moment one pod
        # records a long quota cooldown; startup hydration alone leaves that
        # window unenforced on the other pod until a restart.
        from tusker_gateway.maintenance import cooldown_rehydration_loop

        app["cooldown_rehydration_task"] = asyncio.create_task(
            cooldown_rehydration_loop(stop_event),
            name="cooldown-rehydration",
        )
        startup_log.info("cooldown rehydration task started")
        if app.get("config", {}).get("llm_stats_api_key"):
            from tusker_gateway.model_rankings import llm_stats_refresh_loop

            app["llm_stats_task"] = asyncio.create_task(
                llm_stats_refresh_loop(
                    app["config"],
                    app["http_session"],
                    stop_event,
                ),
                name="llm-stats-refresh",
            )
            startup_log.info("llm stats refresh task started")

        # Poll subscription quota out of band. Stale or unavailable snapshots
        # have no routing effect; upstream cooldowns still gate known failures.
        pool_manager = app.get("pool_manager")
        if pool_manager is not None and config.get("provider_api_keys", {}).get("minimax"):
            from tusker_gateway.provider_quota import minimax_quota_refresh_loop

            app["provider_quota_task"] = asyncio.create_task(
                minimax_quota_refresh_loop(
                    app["http_session"], stop_event, pool_manager,
                    lambda: app["config"],
                    interval_secs=float(os.environ.get("TUSKER_PROVIDER_QUOTA_REFRESH_SECS", "300")),
                ),
                name="provider-quota-refresh",
            )
            startup_log.info("provider quota refresh task started provider=minimax interval=300s")

        # Start config store live-reload poller when DB-backed config is enabled.
        config_runtime = app.get("config_runtime")
        if config_runtime is not None and config_runtime.enabled():
            interval = float(os.environ.get("TUSKER_CONFIG_REFRESH_SECS") or 30)
            await config_runtime.start(stop_event, interval_secs=interval)
            startup_log.info("config runtime started (interval=%.0fs)", interval)
            try:
                from tusker_gateway.admin import register_admin_config_routes
                register_admin_config_routes(app)
            except (ImportError, AttributeError):
                pass

    async def on_cleanup(app):
        # Stop the config store poller and any runtime tasks it spawned before
        # tearing down the shared HTTP session.
        config_runtime = app.get("config_runtime")
        if config_runtime is not None:
            await config_runtime.stop()
        # Stop refresh tasks before closing the shared HTTP session.
        stop_event = app.get("refresh_stop_event")
        if stop_event is not None:
            stop_event.set()
        stopped_tasks: set[asyncio.Task[Any]] = set()
        for task_name in (
            "catalog_task",
            "capabilities_task",
            "maintenance_task",
            "qualification_task",
            "media_qualification_task",
            "llm_stats_task",
            "provider_quota_task",
            "retention_task",
        ):
            task = app.get(task_name)
            if task is None or task in stopped_tasks:
                continue
            stopped_tasks.add(task)
            try:
                await asyncio.wait_for(task, timeout=5.0)
            except (asyncio.TimeoutError, asyncio.CancelledError):
                task.cancel()
        tracer = app.get("tracer")
        if tracer is not None and getattr(tracer, "enabled", False):
            await tracer.stop()
        sem_cache = app.get("semantic_cache")
        if sem_cache is not None and sem_cache.enabled:
            await sem_cache.close()
        if "http_session" in app:
            await app["http_session"].close()
        from tusker_gateway.storage import close_shared_pools
        close_shared_pools()

    auth = AuthMiddleware()
    metrics_token = os.environ.get("TUSKER_METRICS_TOKEN", "").strip()

    @web.middleware
    async def auth_middleware(request, handler):
        if request.path in ("/health", "/ready"):
            return await handler(request)
        # /admin/* enforces its own session-cookie-or-Bearer auth; the
        # gateway Bearer check would reject cookie-only console requests
        # and block open /admin/login.
        if request.path == "/admin" or request.path.startswith("/admin/"):
            return await handler(request)
        # /metrics + /dashboard require a configured TUSKER_METRICS_TOKEN.
        # Without it, the endpoint returns 500 (misconfiguration) so operators
        # notice the gap rather than silently leaking pool/cooldown/breaker data.
        if request.path in ("/metrics", "/dashboard") or request.path.startswith("/dashboard/"):
            if not metrics_token:
                return web.json_response(
                    openai_error(
                        "metrics token not configured: set TUSKER_METRICS_TOKEN",
                        code="configuration_required",
                        error_type="invalid_request_error",
                    ),
                    status=500,
                )
            token = request.headers.get("X-Tusker-Metrics-Token", "").strip()
            if not token:
                # Also accept Authorization: Bearer token for standard scrape
                token = request.headers.get("Authorization", "").strip()
                if token.lower().startswith("bearer "):
                    token = token[7:]  # strip "Bearer " prefix
            if not _secrets_compare(token, metrics_token):
                return web.json_response(
                    openai_error(
                        "invalid metrics token",
                        code="invalid_api_key",
                        error_type="invalid_request_error",
                    ),
                    status=401,
                )
            return await handler(request)
        try:
            await auth.verify(request)
        except GatewayError as exc:
            return web.json_response(
                openai_error(exc.message, code=exc.code, error_type=exc.error_type),
                status=exc.status,
            )
        return await handler(request)
    # Middleware order is deliberate: correlation and audit wrap authentication;
    # authorization precedes deadlines and duplicate suppression.
    app["access_log"] = AccessLog()
    attach_request_id_middleware(app)
    attach_audit_middleware(app, audit)
    app.middlewares.append(auth_middleware)
    attach_authorization_middleware(app)
    # Deadline and idempotency middlewares.
    # Note: these were imported but not attached - fixing the wiring.
    attach_deadline_middleware(app, deadline_cfg)
    attach_idempotency_middleware(app, idempotency)
    # Admin console + read-only admin API. The access middleware (session
    # cookie or Bearer key for /admin/*) runs after gateway auth middleware
    # so Bearer callers still get identity resolution.
    attach_admin_access_middleware(app)
    app.router.add_get("/health", health_handler)
    app.router.add_get("/ready", ready_handler)
    app.router.add_get("/admin", admin_page)
    app.router.add_get("/admin/", admin_page)
    app.router.add_post("/admin/login", admin_login)
    app.router.add_post("/admin/logout", admin_logout)
    app.router.add_get("/admin/session", admin_session)
    app.router.add_get("/admin/diagnostics", admin_diagnostics)
    app.router.add_get("/admin/claude/auth", admin_claude_auth_status)
    app.router.add_get("/admin/providers", admin_providers)
    app.router.add_get("/admin/pools", admin_pools)
    app.router.add_get("/admin/catalog", admin_catalog)
    app.router.add_get("/admin/cooldowns", admin_cooldowns)
    app.router.add_get("/admin/breakers", admin_breakers)
    app.router.add_get("/admin/keys", admin_keys)
    app.router.add_get("/admin/usage", admin_usage)
    app.router.add_get("/admin/audit/events", admin_audit_events)
    app.router.add_get("/status", status_handler)
    app.router.add_get("/metrics", metrics_handler)
    app.router.add_get("/dashboard", dashboard_handler)
    app.router.add_get("/dashboard/partials/meta", dashboard_meta)
    app.router.add_get("/dashboard/partials/pools", dashboard_pools)
    app.router.add_get("/dashboard/partials/breakers", dashboard_breakers)
    app.router.add_get("/dashboard/partials/cooldowns", dashboard_cooldowns)
    app.router.add_get("/dashboard/partials/quota", dashboard_quota)
    app.router.add_get("/dashboard/partials/quality", dashboard_quality)
    app.router.add_post("/v1/images/generations", images_handler)
    app.router.add_post("/v1/images/edits", images_handler)
    app.router.add_post("/v1/images/variations", images_handler)
    app.router.add_post("/v1/rerank", rerank_handler)
    app.router.add_post("/v1/embeddings", embeddings_handler)
    app.router.add_post("/v1/videos", video_handler)
    app.router.add_post("/v1/audio/speech", tts_handler)
    app.router.add_post("/v1/audio/transcriptions", transcription_handler)
    app.router.add_get("/v1/models", models_handler)
    app.router.add_get("/v1/provider-health", provider_health_handler)
    app.router.add_post("/v1/chat/completions", chat_completions_handler)
    app.router.add_post("/v1/responses", responses_handler)
    app.router.add_post("/v1/messages", anthropic_messages_handler)
    app.router.add_get("/version", hindsight_version_handler)
    app.router.add_route("*", "/v1/default/banks/{bank}/{tail:.*}", hindsight_compat_handler)
    app.router.add_route("*", "/v1/default/banks/{bank}", hindsight_compat_handler)
    app.router.add_post("/v1/memory/retain", memory_handler)
    app.router.add_post("/v1/memory/recall", memory_handler)
    app.router.add_get("/v1/memory/list", memory_handler)
    app.router.add_get("/v1/memory/profile", memory_handler)
    app.router.add_put("/v1/memory/profile", memory_handler)
    app.router.add_patch("/v1/memory/bank", memory_handler)
    app.router.add_delete("/v1/memory/memories", memory_handler)
    app.router.add_delete("/v1/memory/bank", memory_handler)
    app.router.add_post("/v1/memory/reflect", memory_handler)
    app.router.add_post("/v1/memory/consolidate", memory_handler)
    app.router.add_get("/v1/memory/stats", memory_handler)
    app.router.add_get("/v1/memory/health", memory_handler)
    app.router.add_post("/mcp", mcp_handler)

    app.on_cleanup.append(on_cleanup)

    app.on_startup.append(on_startup)
    return app


def _extract_redaction_tokenizer(pipeline: Any) -> Any:
    """Pull the redaction Tokenizer out of the guard pipeline, or None."""
    if pipeline is None:
        return None
    for guard in getattr(pipeline, "guards", []) or []:
        sentinel = object()
        tok = getattr(guard, "tokenizer", sentinel)
        if tok is not sentinel and tok is not None and hasattr(tok, "restore_text"):
            return tok
    return None



def _wire_catalog_api_keys(
    registry,
    provider_keys: dict[str, str | None],
    codex_rotator: "CodexTokenRotator | None" = None,
    credential_rotators: dict[str, "CodexTokenRotator"] | None = None,
    provider_registry: dict[str, Any] | None = None,
) -> None:
    """Inject configured bearer keys into authenticated catalog clients.

    Static bearer providers (openrouter/opencode/xiaomi) get a long-lived
    API key via ``set_api_key``. Codex and Copilot need per-refresh
    OAuth tokens, so they get an async ``set_token_source`` closure that
    resolves the current rotator token (or the raw GitHub token, for
    Copilot) on each fetch — matching the chat-path auth strategy.
    """
    startup_log = logging.getLogger("tusker_gateway.startup")
    provider_keys = {
        str(provider).lower(): value
        for provider, value in (provider_keys or {}).items()
    }
    provider_registry = provider_registry or {}
    # Wire OAuth token sources for Codex and Copilot providers
    # (must come before API key injection to ensure proper order)
    
    def _rotator_for(provider: str):
        if credential_rotators is None:
            return codex_rotator
        return credential_rotators.get(provider)

    async def _codex_token_source() -> str | None:
        rotator = _rotator_for("openai-codex")
        if rotator is None:
            return None
        return await rotator.get_token()

    codex_client = registry.get_client("openai-codex")
    if codex_client is not None:
        codex_client.set_token_source(_codex_token_source)

    # Public vs enterprise Copilot use different raw tokens. Fetch the
    # public token from provider_api_keys["github-copilot"] and the
    # enterprise token from provider_api_keys["github-copilot-enterprise"]
    # so each catalog client authenticates against its own host.
    copilot_raw_key = provider_keys.get("github-copilot")
    copilot_ent_raw_key = provider_keys.get("github-copilot-enterprise")
    copilot_rotator = _rotator_for("github-copilot")
    copilot_ent_rotator = _rotator_for("github-copilot-enterprise")

    async def _copilot_token_source() -> str | None:
        # Mirrors OAuthAuthenticator: a static GitHub token (gho_/
        # github_pat_) wins over the OAuth rotator so operators can
        # override per-deployment, and falls back to the rotator.
        if copilot_raw_key:
            return copilot_raw_key
        if copilot_rotator is None:
            return None
        return await copilot_rotator.get_token()

    async def _copilot_ent_token_source() -> str | None:
        if copilot_ent_raw_key:
            return copilot_ent_raw_key
        if copilot_ent_rotator is None:
            return None
        return await copilot_ent_rotator.get_token()

    copilot_client = registry.get_client("github-copilot")
    if copilot_client is not None:
        copilot_client.set_token_source(_copilot_token_source)
    copilot_ent_client = registry.get_client("github-copilot-enterprise")
    if copilot_ent_client is not None:
        copilot_ent_client.set_token_source(_copilot_ent_token_source)

    # Inject API keys for all configured providers to their catalog clients.
    for provider in provider_keys:
        client = registry.get_client(provider)
        if client is not None:
            client.set_api_key(provider_keys.get(provider))

    # Report only providers whose configured auth mode actually requires a
    # credential. models.dev and local catalogs are intentionally public or
    # local and should not create misleading 401/403 warnings.
    for provider in registry._clients:
        client = registry.get_client(provider)
        if client is None:
            continue

        if provider == "models.dev":
            continue
        config = provider_registry.get(provider)
        if isinstance(config, dict):
            kind = config.get("kind", config.get("auth_type"))
        else:
            kind = getattr(config, "kind", None)
            if kind is None:
                kind = getattr(config, "auth_type", None)
        if str(kind or "").lower() in {"local", "none", "public"}:
            continue

        has_api_key = bool(provider_keys.get(provider))
        has_token_source = bool(getattr(client, "_token_source", None))
        if not has_api_key and not has_token_source:
            startup_log.warning(
                "provider %s catalog has no authentication configured; "
                "refresh may return 401/403",
                provider,
            )

def _secrets_compare(a: str, b: str) -> bool:
    import secrets
    if not a or not b:
        return False
    return secrets.compare_digest(a, b)


def main() -> None:
    config = load_config()
    app = create_app()
    web.run_app(app, host=config["host"], port=config["port"])


if __name__ == "__main__":
    main()
