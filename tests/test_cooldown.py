import pytest

from tusker_gateway.cooldown import CooldownTracker


def test_model_scoped_provider_does_not_block_sibling_models():
    tracker = CooldownTracker()

    tracker.cooldown("openrouter", "google/gemma-4-31b-it:free", 60)

    assert tracker.is_cooldown("openrouter", "google/gemma-4-31b-it:free")
    assert not tracker.is_cooldown("openrouter", "openai/gpt-oss-20b:free")



def test_codex_json_reset_seconds_override_generic_quota_default():
    from tusker_gateway.cooldown import _cooldown_seconds_for_429

    body = (
        '{"error":{"type":"usage_limit_reached",'
        '"resets_in_seconds":252782}}'
    )

    assert _cooldown_seconds_for_429({"body": body, "headers": {}}) == 252782


def test_gemini_and_groq_are_model_scoped():
    for provider in ("google", "groq"):
        tracker = CooldownTracker()
        tracker.cooldown(provider, "model-a", 60)

        assert tracker.is_cooldown(provider, "model-a")
        assert not tracker.is_cooldown(provider, "model-b")


def test_provider_scoped_cooldown_still_blocks_provider():
    tracker = CooldownTracker()

    tracker.cooldown("openrouter", "", 300)

    assert tracker.is_cooldown("openrouter", "model-a")
    assert tracker.is_cooldown("openrouter", "model-b")


def test_cohere_model_scoped_cooldown_does_not_block_sibling_models():
    tracker = CooldownTracker()

    tracker.cooldown("cohere", "rerank-v3.5", 60)

    assert tracker.is_cooldown("cohere", "rerank-v3.5")
    assert not tracker.is_cooldown("cohere", "another-model")


def test_model_unavailable_for_integrator_is_detected():
    from tusker_gateway.cooldown import is_model_unavailable_error

    assert is_model_unavailable_error(
        '{"error":{"message":"The requested model is not available for '
        'integrator \\\"copilot-developer-cli\\\"."}}'
    )
    assert not is_model_unavailable_error("model not found")


def test_model_requiring_anthropic_messages_shape_is_detected():
    from tusker_gateway.cooldown import is_model_unavailable_error

    assert is_model_unavailable_error(
        '{"error":{"message":"Model \\"claude-fable-5\\" must be called via '
        '/provider/v1/messages (Anthropic Messages shape).","type":"invalid_request_error",'
        '"param":"model","code":"unsupported_model"}}'
    )
    assert not is_model_unavailable_error("must be called via /v1/chat/completions")

def test_permanent_failure_marker_covers_404_and_410():
    """404/410 are permanent for this key/account even when the upstream
    catalog still advertises the model (e.g. Google deprecated gemini-2.5-pro
    and gemini-2.0-flash but continues to list them in /v1beta/openai/models).
    """
    from tusker_gateway.cooldown import (
        clear_permanently_failed,
        is_permanently_failed,
        mark_permanently_failed,
    )

    route = ("google", "gemini-2.5-pro")
    try:
        mark_permanently_failed(*route)
        assert is_permanently_failed(*route)
        # Sibling models are unaffected.
        assert not is_permanently_failed("google", "gemini-2.5-flash")
    finally:
        clear_permanently_failed(*route)
        assert not is_permanently_failed(*route)


def test_permanent_failure_hydration_honours_expiry(tmp_path):
    """Persisted expires_at must not become an indefinite in-memory failure."""
    import time as _time

    from tusker_gateway.cooldown import is_permanently_failed
    from tusker_gateway.persistent_cooldown import PersistentCooldownStore

    store = PersistentCooldownStore(db_path=tmp_path / "cooldowns.db")
    store.record_permanent_failure("p", "expired-model")
    store.record_permanent_failure("p", "active-model")

    # Force one row to be expired.
    with store._connect() as conn:
        conn.execute(
            "UPDATE permanent_failures SET expires_at = ? WHERE model = ?",
            (_time.time() - 10, "expired-model"),
        )
        conn.commit()

    loaded = store.hydrate_permanent_failures()

    assert loaded == 1
    assert not is_permanently_failed("p", "expired-model")
    assert is_permanently_failed("p", "active-model")


def _provider_error(message: str = "boom", code: str | None = None):
    from tusker_gateway.errors import ProviderError

    error = ProviderError(message, code=code)
    return error


def test_provider_error_honours_explicit_retry_after_secs():
    """A local transport (CLI adapter) that knows its exact reset window
    (``resets 4am (UTC)``) drives the breaker cooldown directly."""
    from tusker_gateway.cooldown import _cooldown_seconds_for_provider_error

    error = _provider_error("limit hit", code="claude_code_cli_quota")
    error.upstream_body = "You've hit your session limit · resets 4am (UTC)"
    error.retry_after_secs = 9187.0

    assert _cooldown_seconds_for_provider_error(error) == 9187.0


def test_cli_quota_code_gets_quota_cooldown_without_http_status():
    from tusker_gateway.cooldown import _cooldown_seconds_for_provider_error

    error = _provider_error("limit hit", code="claude_code_cli_quota")
    error.upstream_body = "You've hit your session limit"

    assert _cooldown_seconds_for_provider_error(error) == 3600.0


def test_generic_cli_failure_keeps_policy_fallback():
    from tusker_gateway.cooldown import _cooldown_seconds_for_provider_error

    assert _cooldown_seconds_for_provider_error(
        _provider_error("Claude Code CLI request failed", code="claude_code_cli_failed")
    ) is None


def test_5xx_and_permanent_status_semantics_unchanged():
    from tusker_gateway.cooldown import (
        PERMANENT_ERROR_COOLDOWN_SECS,
        _cooldown_seconds_for_provider_error,
    )

    transient = _provider_error("overloaded", code="upstream_error")
    transient.upstream_status = 503
    assert _cooldown_seconds_for_provider_error(transient) is None

    permanent = _provider_error("gone", code="not_found")
    permanent.upstream_status = 404
    assert _cooldown_seconds_for_provider_error(permanent) == PERMANENT_ERROR_COOLDOWN_SECS


def test_repeated_5xx_escalates_past_the_policy_cooldown():
    """A route failing 5xx hundreds of times must not be re-probed on the
    same 60s cadence as one that failed once."""
    from tusker_gateway.cooldown import _cooldown_seconds_for_provider_error

    error = _provider_error("overloaded", code="upstream_error")
    error.upstream_status = 503

    # First few failures stay on the breaker policy cooldown.
    for count in (0, 1, 2, 3):
        assert _cooldown_seconds_for_provider_error(
            error, consecutive_failures=count
        ) is None
    # Then the window grows along the ladder.
    assert _cooldown_seconds_for_provider_error(error, consecutive_failures=4) == 60.0
    assert _cooldown_seconds_for_provider_error(error, consecutive_failures=5) == 300.0
    assert _cooldown_seconds_for_provider_error(error, consecutive_failures=6) == 3600.0
    # And saturates at the longest step rather than growing without bound.
    assert _cooldown_seconds_for_provider_error(error, consecutive_failures=500) == 3600.0


def test_status_less_transport_failure_escalates_too():
    """CLI/transport errors carry no upstream status; repeated failures still
    escalate instead of probing forever on the policy cooldown."""
    from tusker_gateway.cooldown import _cooldown_seconds_for_provider_error

    error = _provider_error("Claude Code CLI request failed", code="claude_code_cli_failed")
    assert _cooldown_seconds_for_provider_error(error) is None
    assert _cooldown_seconds_for_provider_error(error, consecutive_failures=4) == 60.0
    assert _cooldown_seconds_for_provider_error(error, consecutive_failures=6) == 3600.0


def test_quota_hint_on_5xx_still_earns_the_quota_window():
    """A quota exhaustion surfaced on a 5xx is not a transient blip."""
    from tusker_gateway.cooldown import _cooldown_seconds_for_provider_error

    error = _provider_error("upstream error", code="upstream_error")
    error.upstream_status = 503
    error.upstream_body = '{"error":{"message":"monthly limit reached"}}'

    assert _cooldown_seconds_for_provider_error(error, consecutive_failures=99) == 3600.0


def test_transient_escalation_ladder_is_configurable():
    from tusker_gateway.cooldown import (
        _cooldown_seconds_for_provider_error,
        _transient_escalation_ladder,
    )

    error = _provider_error("overloaded", code="upstream_error")
    error.upstream_status = 502
    monkey_env = {"TUSKER_RETRY_TRANSIENT_ESCALATION_SECS": "90,900"}
    original = __import__("os").environ.copy()
    try:
        __import__("os").environ.update(monkey_env)
        assert _transient_escalation_ladder() == (90.0, 900.0)
        assert _cooldown_seconds_for_provider_error(error, consecutive_failures=4) == 90.0
        assert _cooldown_seconds_for_provider_error(error, consecutive_failures=5) == 900.0
        assert _cooldown_seconds_for_provider_error(error, consecutive_failures=9) == 900.0
    finally:
        __import__("os").environ.clear()
        __import__("os").environ.update(original)


def test_malformed_escalation_ladder_falls_back_to_defaults():
    from tusker_gateway.cooldown import (
        DEFAULT_TRANSIENT_ESCALATION_SECS,
        _transient_escalation_ladder,
    )

    original = __import__("os").environ.copy()
    try:
        __import__("os").environ["TUSKER_RETRY_TRANSIENT_ESCALATION_SECS"] = "60,not-a-number"
        assert _transient_escalation_ladder() == DEFAULT_TRANSIENT_ESCALATION_SECS
        __import__("os").environ["TUSKER_RETRY_TRANSIENT_ESCALATION_SECS"] = "0,60"
        assert _transient_escalation_ladder() == DEFAULT_TRANSIENT_ESCALATION_SECS
    finally:
        __import__("os").environ.clear()
        __import__("os").environ.update(original)

def test_429_short_stated_cooldown_floored_under_tpm_phrasing():
    """Stated short cooldowns on TPM/quota-flavoured 429s are bumped to 60s.

    Incident req_50a994b481aa7fe3 (2026-10-21): a Grok/xAI response
    ``"Token limit is exceeded. Try again in 8 seconds."`` was parsed by
    ``_cooldown_seconds_for_429`` and applied as an 8s breaker window.
    The next chat request was sent inside the same minute, hit the same
    TPM window, and surfaced the verbatim upstream envelope to the
    client. The intent of "Try again in 8 seconds" on a TPM ledger is
    "this minute's window is full", so the floor must hold the breaker
    off until the next whole-minute boundary.
    """
    from tusker_gateway.cooldown import _cooldown_seconds_for_429

    body = (
        '{ "statusCode": 429, "message": '
        '"Token limit is exceeded. Try again in 8 seconds.", '
        '"error": "Too Many Requests" }'
    )
    assert _cooldown_seconds_for_429({"body": body, "headers": {}}) == 60.0


def test_429_short_stated_cooldown_floored_for_rate_limit_phrasing():
    """Non-token rate-limit phrasing also gets the 60s floor.

    RPM-flavoured ledgers may reply with the same short-second phrasing.
    A 429 body that says "Rate limit reached. Try again in 5 seconds."
    is a near-term hint with a longer actual reset, so the floor applies.
    """
    from tusker_gateway.cooldown import _cooldown_seconds_for_429

    body = "Rate limit reached. Try again in 5 seconds."
    assert _cooldown_seconds_for_429({"body": body, "headers": {}}) == 60.0


def test_429_short_cooldown_preserved_when_body_lacks_quota_phrasing():
    """Without a quota/TPM hint the stated seconds remain honoured.

    A transient 429 with a truthful "Try again in 3 seconds" hint
    should not be inflated — the floor is quota-aware, not universal.
    """
    from tusker_gateway.cooldown import _cooldown_seconds_for_429

    assert _cooldown_seconds_for_429(
        {"body": "Service warming up. Try again in 3 seconds.", "headers": {}}
    ) == 3.0


def test_opencode_go_model_scoped_cooldown_does_not_block_sibling_models():
    tracker = CooldownTracker()
    tracker.cooldown("opencode-go", "glm-5.3-flash", 60)

    assert tracker.is_cooldown("opencode-go", "glm-5.3-flash")
    assert not tracker.is_cooldown("opencode-go", "beam-free")
    assert not tracker.is_cooldown("opencode-go", "deepseek-v4.1-flash-free")


def test_day_unit_is_parsed_in_quota_cooldown():
    """Providers state monthly quotas as ``15d`` / ``15d 8h`` (opencode-go).

    The compound-duration parser only knew ``ms``/``s``/``m``/``h``, so
    ``15d 8h`` failed to match as a whole and the regex latched onto the
    trailing ``8h``: the route cooled for 8 hours instead of 15 days 8 hours,
    a 46x under-estimate that re-probes an exhausted account for the whole
    window.
    """
    from tusker_gateway.cooldown import _cooldown_seconds_for_429

    body = (
        '{"type":"error","error":{"type":"GoUsageLimitError","message":'
        '"OpenCode Go usage limit reached (monthly, resets in 15d 8h). '
        'To keep going now, turn on Extra Usage."}}'
    )
    assert _cooldown_seconds_for_429({"body": body, "headers": {}}) == 15 * 86400 + 8 * 3600


def test_day_only_quota_cooldown_uses_the_day_duration():
    """``resets in 15d`` alone must not fall through to the quota default.

    The compound regex did not know the ``d`` unit, so a day-only window
    matched nothing and the quota-hint branch returned the static default
    (3600s unless ``TUSKER_RETRY_QUOTA_COOLDOWN`` says otherwise) instead of
    the stated 15 days.
    """
    from tusker_gateway.cooldown import _cooldown_seconds_for_429

    body = "OpenCode Go usage limit reached (monthly, resets in 15d)."
    assert _cooldown_seconds_for_429({"body": body, "headers": {}}) == 15 * 86400


def test_day_duration_composes_with_smaller_units():
    """A full compound day window sums every component."""
    from tusker_gateway.cooldown import _cooldown_seconds_for_429

    body = "usage limit reached (resets in 15d 8h 45m 30s)"
    assert _cooldown_seconds_for_429({"body": body, "headers": {}}) == (
        15 * 86400 + 8 * 3600 + 45 * 60 + 30
    )


def test_day_duration_keeps_existing_units_working():
    """Adding the ``d`` unit must not disturb the units already supported."""
    from tusker_gateway.cooldown import _cooldown_seconds_for_429

    assert _cooldown_seconds_for_429(
        {"body": "Please retry in 15h45m48.711411753s", "headers": {}}
    ) == pytest.approx(15 * 3600 + 45 * 60 + 48, abs=1)

    assert _cooldown_seconds_for_429(
        {"body": "wait 2m5s and try again", "headers": {}}
    ) == 125.0

    assert _cooldown_seconds_for_429(
        {"body": "retry after 250ms", "headers": {}}
    ) == 30.0

    assert _cooldown_seconds_for_429(
        {"body": "usage limit reached (resets in 8h)", "headers": {}}
    ) == 8 * 3600


def test_day_unit_does_not_fire_on_unrelated_text():
    """A stray ``d`` after a number must not start a day window."""
    from tusker_gateway.cooldown import _cooldown_seconds_for_429

    # No duration token at all: falls back to the rate-limit default.
    assert _cooldown_seconds_for_429(
        {"body": "see https://example.com/docs/abc 5 items", "headers": {}}
    ) == 60.0


# --- Keyword-guess ceilings (a bare word must not quarantine for a month) ---

def test_month_keyword_guess_is_capped_at_a_day():
    """The bare word "month" is a guess, not a stated reset.

    Before the cap, any 429 body containing ``month`` returned 30 days, and
    for a provider outside ``MODEL_SCOPED_COOLDOWN_PROVIDERS`` that window was
    mirrored provider-wide with no re-probe: one response removed every route
    on the provider for a month.
    """
    from tusker_gateway.cooldown import _cooldown_seconds_for_429

    body = "your requests are paused until the month ends"
    assert _cooldown_seconds_for_429({"body": body, "headers": {}}) <= 86400.0


def test_week_keyword_guess_is_capped_at_a_day():
    from tusker_gateway.cooldown import _cooldown_seconds_for_429

    body = "your requests are paused until the week ends"
    assert _cooldown_seconds_for_429({"body": body, "headers": {}}) <= 86400.0


def test_keyword_guess_cap_is_env_tunable(monkeypatch):
    from tusker_gateway.cooldown import _cooldown_seconds_for_429

    monkeypatch.setenv("TUSKER_QUOTA_KEYWORD_COOLDOWN_SECS", "7200")
    body = "your requests are paused until the month ends"
    assert _cooldown_seconds_for_429({"body": body, "headers": {}}) == 7200.0


def test_keyword_guess_cap_ignores_an_unusable_value(monkeypatch):
    from tusker_gateway.cooldown import _cooldown_seconds_for_429

    monkeypatch.setenv("TUSKER_QUOTA_KEYWORD_COOLDOWN_SECS", "not-a-number")
    body = "your requests are paused until the month ends"
    assert _cooldown_seconds_for_429({"body": body, "headers": {}}) == 86400.0


def test_provider_stated_reset_is_not_capped_by_the_keyword_ceiling():
    """A window the upstream actually stated keeps its full length."""
    from tusker_gateway.cooldown import _cooldown_seconds_for_429

    body = "usage limit reached (resets in 15d 8h)"
    seconds = _cooldown_seconds_for_429({"body": body, "headers": {}})
    assert seconds > 14 * 86400


def test_provider_wide_mirror_is_capped_while_the_model_window_is_not():
    """The sibling-facing mirror gets the ceiling; the stated window does not.

    For a provider whose limits are provider-wide, one model's window wrote an
    identical provider-wide entry, so a 15-day statement about one model also
    removed every other model for 15 days with nothing ever re-probed.
    """
    tracker = CooldownTracker()

    tracker.cooldown("workers-ai", "cf/bge-small-en", 15 * 86400)

    # The exhausted route keeps the stated window...
    assert tracker.remaining_cooldown_seconds(
        "workers-ai", "cf/bge-small-en"
    ) > 14 * 86400
    # ...but a healthy sibling is held for at most the ceiling.
    assert tracker.remaining_cooldown_seconds(
        "workers-ai", "some/healthy-model"
    ) <= 86400.0 + 1.0


def test_provider_wide_mirror_cap_is_env_tunable(monkeypatch):
    tracker = CooldownTracker()
    monkeypatch.setenv("TUSKER_PROVIDER_WIDE_COOLDOWN_CAP_SECS", "3600")

    tracker.cooldown("workers-ai", "cf/bge-small-en", 15 * 86400)

    assert tracker.remaining_cooldown_seconds(
        "workers-ai", "some/healthy-model"
    ) <= 3600.0 + 1.0


def test_empty_model_keeps_the_full_provider_wide_window():
    """An explicit provider-wide sentinel is a stated provider-wide window."""
    tracker = CooldownTracker()

    tracker.cooldown("workers-ai", "", 15 * 86400)

    assert tracker.remaining_cooldown_seconds("workers-ai", "any-model") > 14 * 86400


# --- Persistence must not undo the in-memory ceilings ----------------------


def _stored_until(store, table: str, key: tuple[str, ...]) -> float:
    with store._connect() as conn:
        if table == "provider_cooldowns":
            row = conn.execute(
                "SELECT until_epoch FROM provider_cooldowns WHERE provider = ?",
                key,
            ).fetchone()
        else:
            row = conn.execute(
                "SELECT until_epoch FROM cooldowns WHERE provider = ? AND model = ?",
                key,
            ).fetchone()
    assert row is not None, (table, key)
    return float(row[0])


def test_persisted_provider_mirror_is_capped(tmp_path):
    """A restart must not restore the quarantine the tracker had shortened.

    ``PersistentCooldownStore.record`` mirrors a model's window into
    ``provider_cooldowns`` so a restart cannot immediately probe a
    quota-exhausted provider.  It copied the model's window verbatim, so the
    provider-wide ceiling applied in memory was undone by the next hydration:
    the tracker held siblings for a day while the store still held them for
    the upstream's full window.
    """
    import time as _time

    from tusker_gateway.persistent_cooldown import PersistentCooldownStore

    store = PersistentCooldownStore(db_path=tmp_path / "cooldowns.db")
    store.record("workers-ai", "cf/bge-small-en", 15 * 86400)

    provider_remaining = _stored_until(store, "provider_cooldowns", ("workers-ai",)) - _time.time()
    model_remaining = _stored_until(store, "cooldowns", ("workers-ai", "cf/bge-small-en")) - _time.time()
    # The exhausted route keeps the stated window...
    assert model_remaining > 14 * 86400
    # ...but the sibling-suppressing mirror does not.
    assert provider_remaining <= 86400 + 5


def test_persisted_explicit_provider_window_is_kept(tmp_path):
    """A deliberately provider-wide window is a statement, not a mirror."""
    import time as _time

    from tusker_gateway.persistent_cooldown import PersistentCooldownStore

    store = PersistentCooldownStore(db_path=tmp_path / "cooldowns.db")
    store.record("workers-ai", "", 15 * 86400)

    remaining = _stored_until(store, "provider_cooldowns", ("workers-ai",)) - _time.time()
    assert remaining > 14 * 86400


def test_commandcode_paid_route_cooldown_does_not_quarantine_free_routes():
    """Command Code's per-model quotas are independent; credit exhaustion on
    one paid model must not freeze out the free Muse/Beam/Flint/Glyph/Crux
    routes. Mirror windows are capped at the provider-wide ceiling, while
    the exhausted route keeps its full stated window.
    """
    tracker = CooldownTracker()

    tracker.cooldown("commandcode", "deepseek/deepseek-v4-flash", 15 * 86400)

    # The exhausted route keeps its full stated window...
    assert tracker.remaining_cooldown_seconds(
        "commandcode", "deepseek/deepseek-v4-flash"
    ) > 14 * 86400
    # ...but free siblings are not held by any provider-wide mirror at all:
    # credit exhaustion on one paid model must not freeze out the free
    # Muse/Beam/Flint/Glyph/Crux routes.
    assert tracker.remaining_cooldown_seconds(
        "commandcode", "meta/muse-ember-1.1:free"
    ) == 0
    assert tracker.remaining_cooldown_seconds(
        "commandcode", "reflection/beam-contributor:free"
    ) == 0
    assert tracker.remaining_cooldown_seconds(
        "commandcode", "recursive/flint-v1.1:free"
    ) == 0
    assert tracker.remaining_cooldown_seconds(
        "commandcode", "stealth/glyph-cluster:free"
    ) == 0
    assert tracker.remaining_cooldown_seconds(
        "commandcode", "stealth/crux-alpha:free"
    ) == 0