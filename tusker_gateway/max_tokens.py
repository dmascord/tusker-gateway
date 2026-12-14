"""Automatic max_tokens floor for reasoning / thinking models.

Reasoning models (Qwen3, Qwopus, OpenAI o1/o3, DeepSeek-R1, etc.) consume
output tokens on an internal chain-of-thought before emitting visible
content.  When a client sends ``max_tokens=20`` for a reasoning model the
entire budget is consumed by the hidden thinking phase and the response
comes back empty or truncated.

This module defines a per-model **floor**: if the caller's ``max_tokens``
is below the floor, the gateway raises it to the floor before forwarding
the request upstream.  The floor is only applied to models whose slug
matches a known reasoning pattern.
"""

from __future__ import annotations

import os
import re
from typing import Any


# ---------------------------------------------------------------------------
# Reasoning model detection
# ---------------------------------------------------------------------------

# Slug substrings (case-insensitive) that identify reasoning / thinking models.
_REASONING_SLUGS: tuple[str, ...] = (
    # Qwen family (MLX-native and upstream)
    "qwen3",  # Qwen3-8B, Qwen3-Coder-30B, etc.
    "qwopus",  # MLX-Qwopus3.5-* family (all reasoning)
    # OpenAI reasoning line
    "o1-",  # o1, o1-preview, o1-mini
    "o3-",  # o3, o3-mini
    "o4-",  # o4-mini
    # DeepSeek
    "deepseek-r1",
    "-r1",  # catch-all for R1 variants
    # DeepSeek V4 family (V4, V4.1-Flash, ...): streams reasoning deltas
    # before the answer. hf:deepseek-ai/DeepSeek-V4.1-Flash-1017 spent a
    # 120-token OMP caption cap entirely on reasoning (2026-11-07), ending
    # in finish_reason=length with no text, which OMP retried until
    # "Length-stop recovery gave up".
    "deepseek-v4",
    # Anthropic (extended thinking by default)
    "claude-opus",
    # Google (thinking models)
    "gemini-2.5",
    # MiniMax — all current M-series models emit inline <think> blocks before
    # the visible answer; without a floor the thinking budget eats the
    # response budget.
    "minimax",
    # GLM family (Z.AI / zai provider and ollama-cloud mirror): every
    # glm-* model currently shipped emits inline <think> blocks before the
    # visible answer. Without a floor the thinking budget eats the
    # response budget, which surfaced as silent empty turns on
    # ollama-cloud/glm-5.3-flash in 2026-10-16 captures.
    "glm",
    # Models confirmed to stream a reasoning channel in production gateway
    # logs (tool diagnostics `fields=reasoning_content`). Each one can burn
    # a small client output budget entirely on reasoning and stop with
    # finish_reason=length and no visible text, which is the 2026-11-07
    # "Length-stop recovery gave up" failure.
    "kimi-k3",  # synthetic/hf:moonshotai/Kimi-K3.1-Pro
    "claude-fable",  # mlx-mac/shirdel-coder-9b-claude-fable-5:*
    "ornith",  # mlx-mac/ornith-1.5:35b
    "gemma4",  # ollama-cloud/gemma4:31b
    "beam",  # ollama-cloud/beam
    "muse-ember",  # Meta Muse Ember 1.x streams reasoning effort before the answer
)

_REASONING_RE = re.compile(
    "|".join(re.escape(s) for s in _REASONING_SLUGS),
    re.IGNORECASE,
)


# ---------------------------------------------------------------------------
# Per-model floor values
# ---------------------------------------------------------------------------

# Floor in tokens.  Reasoning models need enough budget for thinking
# *plus* the actual visible answer.  2000 is a conservative floor that
# accommodates short-to-medium reasoning chains without being wasteful.
# Environment-variable override (TUSKER_REASONING_MAX_TOKENS_FLOOR) lets
# operators tune this without a code change.
REASONING_FLOOR: int = int(os.environ.get("TUSKER_REASONING_MAX_TOKENS_FLOOR", "2000"))

# Command Code routes run models with an internal thinking budget of 24576
# tokens. The upstream rejects the request when the output cap is below it:
# "max_completion_tokens [16384] must be greater than thinking_budget
# [24576]". A client-supplied cap (the gateway default is 16384) therefore
# fails every Command Code route, so this provider needs its own floor above
# the budget. Env override for operators whose routes differ.
COMMANDCODE_FLOOR: int = int(
    os.environ.get("TUSKER_COMMANDCODE_MAX_TOKENS_FLOOR", "32768")
)

# Non-reasoning models use no floor (value 0 = no enforcement).
# Upstream providers handle their own defaults when max_tokens is absent.
DEFAULT_FLOOR: int = 0


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def is_reasoning_model(model: str) -> bool:
    """Return *True* when *model* matches a known reasoning model slug."""
    return bool(_REASONING_RE.search(model))


def max_tokens_floor(provider: str, model: str) -> int:
    """Return the minimum ``max_tokens`` for the route.

    Command Code routes have the hard provider floor (above the upstream
    thinking budget); reasoning models take the generic reasoning floor;
    everything else is unenforced.
    """
    if provider.strip().lower() == "commandcode":
        return COMMANDCODE_FLOOR
    if is_reasoning_model(model):
        return REASONING_FLOOR
    return DEFAULT_FLOOR


def apply_max_tokens_floor(
    extra_body: dict[str, Any] | None,
    provider: str,
    model: str,
) -> dict[str, Any]:
    """Return *extra_body* with ``max_tokens`` bumped to the per-model floor.

    This is a **pure function** — it returns a *new* dict when a change is
    needed, or the original dict unchanged.  It never mutates its input.

    Parameters
    ----------
    extra_body:
        The passthrough fields dict from ``_build_extra_body()``.
    provider:
        Resolved upstream provider name (for logging context only).
    model:
        Resolved upstream model name (for slug matching).
    """
    if extra_body is None:
        extra_body = {}

    floor = max_tokens_floor(provider, model)
    if floor <= 0:
        return extra_body

    current = extra_body.get("max_tokens")
    if current is None or current >= floor:
        return extra_body

    # Caller sent a low value that would exhaust thinking budget.
    bumped = dict(extra_body)
    bumped["max_tokens"] = floor
    import logging

    logging.getLogger(__name__).info(
        "max_tokens floor: %s/%s %s → %d (provider/model floor)",
        provider,
        model,
        current,
        floor,
    )
    return bumped
