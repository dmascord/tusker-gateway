"""Format-preserving authenticated redaction regression tests."""
from __future__ import annotations

import json
import re

import pytest

from tests.appcheck_fixtures import appcheck_token
from tusker_gateway.redaction import RedactionRuleSet, Tokenizer, _BufferedRestorer, restore_response

KEY = b"0123456789abcdef0123456789abcdef"
EMAIL = "mail" + chr(64) + "example.test"


def tokenizer() -> Tokenizer:
    return Tokenizer(KEY, RedactionRuleSet(format_preserving_aliases=True))


def test_appcheck_alias_preserves_jwt_shape_without_plaintext_claims():
    t = tokenizer()
    original = appcheck_token()
    alias = t.tokenize_text("X-Firebase-AppCheck: " + original)
    value = alias.split(": ", 1)[1]
    header, payload, signature = value.split(".")
    assert len((header, payload, signature)) == 3
    assert header == "eyJhbGciOiJSUzI1NiIsInR5cCI6IkpXVCJ9"
    assert signature == "dHVza2VyLXJlZGFjdGVk"
    assert original not in alias
    assert "projects/" not in alias
    assert t.tokenize_text(alias) == alias
    assert t.restore_text(alias) == "X-Firebase-AppCheck: " + original


def test_appcheck_alias_rejects_tampering_and_streams_back_original():
    t = tokenizer()
    original = appcheck_token()
    wire = t.tokenize_text("X-Firebase-AppCheck: " + original)
    alias = wire.split(": ", 1)[1]
    assert t.restore_text(alias[:-1] + "x") == alias[:-1] + "x"
    restorer = _BufferedRestorer(t)
    restored = "".join(restorer.feed(wire[i : i + 5]) for i in range(0, len(wire), 5))
    assert restored + restorer.flush() == "X-Firebase-AppCheck: " + original


@pytest.mark.parametrize("original", [EMAIL, "other" + chr(64) + "example.test"])
def test_email_alias_is_valid_stable_and_reversible(original: str) -> None:
    t = tokenizer()
    alias = t.tokenize_text(original)
    assert alias != original
    assert alias.endswith(".redact.invalid")
    assert re.fullmatch(r"[^@\s]+@[^@\s]+", alias)
    assert t.tokenize_text(original) == alias
    assert t.tokenize_text(alias) == alias
    assert t.restore_text(alias) == original


@pytest.mark.parametrize(
    ("prefix", "body"),
    [
        ("sk-", "a" * 35),
        ("ghp_", "b" * 35),
        ("gho_", "c" * 35),
        ("github_pat_", "d" * 35),
        ("npm_", "e" * 35),
        ("xoxb-", "f" * 35),
        ("AIza", "g" * 35),
    ],
)
def test_key_alias_preserves_prefix_and_restores(prefix: str, body: str) -> None:
    t = tokenizer()
    original = prefix + body
    alias = t.tokenize_text(original)
    assert alias != original
    assert alias.startswith(prefix + "z")
    assert t.tokenize_text(alias) == alias
    assert t.restore_text(alias) == original


@pytest.mark.asyncio
async def test_appcheck_alias_replays_in_tool_arguments():
    from tusker_gateway.guardrails import SecretRedactionGuard

    t = tokenizer()
    original = appcheck_token()
    body = {
        "messages": [
            {
                "role": "assistant",
                "tool_calls": [
                    {
                        "type": "function",
                        "function": {
                            "name": "bash",
                            "arguments": json.dumps(
                                {"command": "curl -H 'X-Firebase-AppCheck: " + original + "'"}
                            ),
                        },
                    }
                ],
            }
        ]
    }
    guarded = await SecretRedactionGuard(tokenizer=t).check(body)
    modified = guarded.modified_body
    assert modified is not None
    serialized = json.dumps(modified)
    assert original not in serialized
    alias = t.tokenize_text("X-Firebase-AppCheck: " + original).split(": ", 1)[1]
    assert alias in serialized
    assert json.dumps(restore_response(modified, t)) == json.dumps(body)

@pytest.mark.parametrize("chunk", [1, 2, 3, 7, 19, 4096])
def test_streamed_alias_round_trip(chunk: int) -> None:
    t = tokenizer()
    original = "Contact " + EMAIL + " using " + "sk-" + "a" * 35 + " now!"
    wire = t.tokenize_text(original)
    restorer = _BufferedRestorer(t)
    actual = "".join(
        restorer.feed(wire[index : index + chunk])
        for index in range(0, len(wire), chunk)
    ) + restorer.flush()
    assert actual == original


def test_wrong_key_and_modified_alias_do_not_restore() -> None:
    t = tokenizer()
    alias = t.tokenize_text(EMAIL)
    other = Tokenizer(b"x" * 32, RedactionRuleSet(format_preserving_aliases=True))
    assert other.restore_text(alias) == alias
    mutated = alias.replace("u@", "x@")
    assert t.restore_text(mutated) == mutated


def test_valid_alias_is_not_resealed() -> None:
    t = tokenizer()
    alias = t.tokenize_text(EMAIL)
    assert t.tokenize_text(alias) == alias
    assert t.restore_text(alias) == EMAIL


def test_wrapped_alias_with_extra_reserved_domain_suffix_restores() -> None:
    t = tokenizer()
    alias = t.tokenize_text(EMAIL)
    wrapped = alias + ".62a.redact.invalid"

    # The authenticated alias is intact before the model-added suffix. Recover
    # the original value and discard the corrupt wrapper instead of showing an
    # unusable placeholder to the client.
    assert t.restore_text(wrapped) == EMAIL
    assert t.tokenize_text(wrapped) == wrapped


def test_dot_merged_alias_restores() -> None:
    # A multi-label alias (ciphertext > 63 base32 chars) whose interior dots
    # the model dropped still restores: email_restore strips dots before
    # decoding, and the relaxed matcher accepts the resulting long label.
    t = tokenizer()
    original = "m" * 40 + chr(64) + "example.test"
    alias = t.tokenize_text(original)
    body = alias[len("u@") : -len(".redact.invalid")]
    assert "." in body  # multiple ciphertext labels
    merged = "u@" + body.replace(".", "") + ".redact.invalid"
    assert len(merged.split("@", 1)[1].split(".")[0]) > 63
    assert t.restore_text(merged) == original


def test_dot_repartitioned_alias_restores() -> None:
    # A model that reflows the same ciphertext into differently sized labels
    # (including one over the 63-character generator width) still restores.
    t = tokenizer()
    original = "m" * 40 + chr(64) + "example.test"
    alias = t.tokenize_text(original)
    body = alias[len("u@") : -len(".redact.invalid")].replace(".", "")
    repartitioned = "u@" + body[:70] + "." + body[70:] + ".redact.invalid"
    assert t.restore_text(repartitioned) == original


def test_malformed_reserved_alias_is_preserved_and_logged(caplog) -> None:
    t = tokenizer()
    with caplog.at_level("WARNING", logger="tusker_gateway.redaction"):
        malformed = "u@" + "a" * 64 + ".redact.invalid"
        assert t.tokenize_text(malformed) == malformed
        assert t.restore_text(malformed) == malformed
    assert "reason=authentication_failed" in caplog.text


def test_invalid_shape_reserved_alias_is_preserved_and_logged(caplog) -> None:
    # A label longer than the authenticated matcher's 255-character bound is
    # still a reserved alias shape but can never be a valid alias. It must
    # stay verbatim, never re-sealed, and the reason must be logged.
    t = tokenizer()
    with caplog.at_level("WARNING", logger="tusker_gateway.redaction"):
        malformed = "u@" + "a" * 256 + ".redact.invalid"
        assert t.tokenize_text(malformed) == malformed
        assert t.restore_text(malformed) == malformed
    assert "reason=invalid_shape" in caplog.text


def test_non_base32_digit_in_reserved_alias_is_preserved_and_logged(caplog) -> None:
    # A model mistyped one base32 character ('8') into a generated alias.
    # The reserved domain still marks it as ours: preserve instead of sealing
    # it as a fresh ordinary email on replay, and classify as malformed.
    t = tokenizer()
    malformed = (
        "u@8kkthgffyetuimr7sbd7o4ejfjyqbmuyhykxyccxkxfimcvdvh3v3x3kkg8gbb"
        ".redact.invalid"
    )
    with caplog.at_level("WARNING", logger="tusker_gateway.redaction"):
        assert t.tokenize_text(malformed) == malformed
        assert t.restore_text(malformed) == malformed
    assert "redaction_broken_alias type=email reason=invalid_shape" in caplog.text


def test_mutated_local_part_reserved_alias_is_preserved(caplog) -> None:
    t = tokenizer()
    alias = t.tokenize_text(EMAIL)
    mutated = alias.replace("u@", "x@", 1)
    with caplog.at_level("WARNING", logger="tusker_gateway.redaction"):
        assert t.tokenize_text(mutated) == mutated
        assert t.restore_text(mutated) == mutated
    assert "reason=invalid_shape" in caplog.text


def test_truncated_ciphertext_alias_logs_on_restore(caplog) -> None:
    # Model output containing a broken valid-alphabet alias must leave a
    # diagnostic on the response restore path too, not only when an eventual
    # replay is tokenized on request ingress.
    t = tokenizer()
    truncated = (
        "u@ag3osrdb6c2zfkw7zbz3he77i4x6jhwrjm5taj7c4c6gi3semrs5avbqrkclh"
        ".redact.invalid"
    )
    with caplog.at_level("WARNING", logger="tusker_gateway.redaction"):
        assert t.restore_text(truncated) == truncated
    assert "redaction_broken_alias type=email reason=authentication_failed" in caplog.text


def test_valid_alias_restore_does_not_log_broken_alias(caplog) -> None:
    t = tokenizer()
    alias = t.tokenize_text(EMAIL)
    with caplog.at_level("WARNING", logger="tusker_gateway.redaction"):
        assert t.restore_text(alias) == EMAIL
    assert "redaction_broken_alias" not in caplog.text


def test_streamed_malformed_reserved_alias_is_preserved_and_logged(caplog) -> None:
    t = tokenizer()
    malformed = (
        "u@8kkthgffyetuimr7sbd7o4ejfjyqbmuyhykxyccxkxfimcvdvh3v3x3kkg8gbb"
        ".redact.invalid"
    )
    restorer = _BufferedRestorer(t)
    with caplog.at_level("WARNING", logger="tusker_gateway.redaction"):
        actual = "".join(
            restorer.feed(malformed[index : index + 5])
            for index in range(0, len(malformed), 5)
        ) + restorer.flush()
    assert actual == malformed
    assert "redaction_broken_alias type=email reason=invalid_shape" in caplog.text


def test_ordinary_email_is_still_redacted_and_reversible() -> None:
    t = tokenizer()
    ordinary = "someone" + chr(64) + "corp.example"
    sealed = t.tokenize_text(ordinary)
    assert sealed != ordinary
    assert ordinary not in sealed
    assert t.restore_text(sealed) == ordinary

def test_legacy_mode_remains_default() -> None:
    t = Tokenizer(KEY, RedactionRuleSet())
    assert t.tokenize_text(EMAIL).startswith("[TUSKER:email:")


def test_mixed_old_and_new_tokens_restore() -> None:
    old = Tokenizer(KEY, RedactionRuleSet())
    new = tokenizer()
    old_token = old.tokenize_text(EMAIL)
    new_alias = new.tokenize_text(EMAIL)
    assert new.restore_text(old_token + " " + new_alias) == EMAIL + " " + EMAIL


@pytest.mark.asyncio
async def test_omp_tool_arguments_restore_aliases_without_encrypted_token_leakage() -> None:
    from tusker_gateway.endpoints import _normalize_stream

    t = tokenizer()
    alias = t.tokenize_text(EMAIL)
    args = json.dumps({"to": alias})

    async def upstream():
        yield (
            "data: "
            + json.dumps(
                {
                    "choices": [
                        {
                            "index": 0,
                            "delta": {
                                "tool_calls": [
                                    {
                                        "index": 0,
                                        "id": "call_1",
                                        "type": "function",
                                        "function": {
                                            "name": "send_mail",
                                            "arguments": args,
                                        },
                                    }
                                ]
                            },
                        }
                    ]
                }
            )
            + "\n\n"
        ).encode()
        yield b'data: {"choices":[{"delta":{},"finish_reason":"tool_calls"}]}\n\n'

    frames = [
        frame
        async for frame in _normalize_stream(
            upstream(), provider="p", model="m", tools_requested=True, restorer=t
        )
    ]
    payload = b"".join(frames).decode()
    assert alias not in payload
    assert "[TUSKER:email:" not in payload
    assembled = "".join(
        call["function"]["arguments"]
        for frame in frames
        if frame.startswith(b"data: ")
        for call in (
            json.loads(frame[6:]).get("choices", [{}])[0]
            .get("delta", {})
            .get("tool_calls")
            or []
        )
    )
    assert json.loads(assembled)["to"] == EMAIL

def test_deployment_enables_syntax_shaped_redaction_for_omp():
    """Production must not regress to opaque ciphertext for OMP callers."""
    import pathlib
    import yaml

    manifest = pathlib.Path(__file__).parents[1] / "k8s" / "deployment.yaml"
    document = yaml.safe_load(manifest.read_text())
    env = {
        item["name"]: item.get("value")
        for item in document["spec"]["template"]["spec"]["containers"][0]["env"]
        if "name" in item
    }
    assert env["TUSKER_REDACTION_FORMAT_PRESERVING"] == "true"
