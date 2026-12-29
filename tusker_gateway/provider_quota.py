"""Small provider-owned quota snapshots used by value routing."""
from __future__ import annotations

import asyncio
import logging
import time
from typing import Any

import aiohttp

logger = logging.getLogger(__name__)

MINIMAX_USAGE_URL = "https://api.minimax.io/backend/account/token_plan/remains_percent"


def minimax_remaining_fraction(payload: Any) -> float | None:
    """Return the conservative remaining fraction from MiniMax M Plan data."""
    if not isinstance(payload, dict):
        return None
    base_resp = payload.get("base_resp")
    if not isinstance(base_resp, dict) or base_resp.get("status_code") != 0:
        return None
    rows = payload.get("model_remains")
    if not isinstance(rows, list) or not rows:
        return None

    def remaining(field: str) -> float | None:
        value = rows[0].get(field)
        if value is None:
            return None
        try:
            text = str(value).strip().removesuffix("%")
            return min(max(1.0 - float(text) / 100.0, 0.0), 1.0)
        except (TypeError, ValueError):
            return None

    windows = [
        remaining("current_interval_used_percent"),
        remaining("current_weekly_used_percent"),
    ]
    valid = [value for value in windows if value is not None]
    return min(valid) if valid else None


async def minimax_quota_refresh_loop(
    session: aiohttp.ClientSession,
    stop_event: asyncio.Event,
    pool_manager: Any,
    get_config: Any,
    interval_secs: float = 60.0,
) -> None:
    """Refresh MiniMax's authoritative usage window without blocking requests."""
    while not stop_event.is_set():
        config = get_config()
        key = (config.get("provider_api_keys", {}).get("minimax") or "").strip()
        if key:
            try:
                timeout = aiohttp.ClientTimeout(total=8.0)
                async with session.get(
                    MINIMAX_USAGE_URL,
                    headers={"Authorization": f"Bearer {key}"},
                    timeout=timeout,
                ) as response:
                    if response.status == 200:
                        remaining = minimax_remaining_fraction(await response.json())
                        if remaining is not None:
                            pool_manager._provider_quota["minimax"] = (remaining, time.monotonic())
                            logger.info("provider quota refreshed provider=minimax remaining=%.3f", remaining)
                    else:
                        logger.warning("provider quota refresh failed provider=minimax status=%d", response.status)
            except (aiohttp.ClientError, asyncio.TimeoutError, ValueError) as exc:
                logger.warning("provider quota refresh failed provider=minimax error=%s", type(exc).__name__)
        try:
            await asyncio.wait_for(stop_event.wait(), timeout=max(10.0, interval_secs))
        except asyncio.TimeoutError:
            pass
