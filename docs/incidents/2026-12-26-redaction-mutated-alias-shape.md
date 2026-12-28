# 2026-12-26 — mutated `.redact.invalid` aliases bypassed malformed-alias handling

## Symptom

In OMP session `01a2afe8-cd0b-7137-a3f4-3177a2977f5a` (model
`tusker-gateway/hermes-code`), tool calls reached the client carrying literal
`.redact.invalid` aliases instead of the original email/host:

- ~08:43Z (row 2483): `ssh … u@ag3os…kclh.redact.invalid …`; DNS failed
  (`Could not resolve hostname ag3os…`). The emitted 61-character base32 body
  was a truncation of the canonical 72-character body for
  `tusker@wildduck.tusker.net.au` (11 characters dropped from the middle).
- ~09:19Z (row 2568): `ssh … u@8kkth…g8gbb.redact.invalid …`; the 62-character
  body contains `8`, outside the base32 alphabet (`[a-z2-7]`).

The deployed gateway included `51f2a00` / `269c9f0` / `44906a3` and had
`TUSKER_REDACTION_FORMAT_PRESERVING=true`. The canonical alias restored
correctly; tampered aliases cannot authenticate and are intentionally passed
through unchanged.

## Root cause

Two gaps remained in the malformed-alias handling:

1. `_EMAIL_ALIAS_SHAPE_RE` only accepted `u@` plus base32 characters
   (`[a-z2-7.]`). A model-mutated alias containing a non-base32 digit (`8`) or
   another local-part character was classified as an **ordinary** email. On
   replay, `tokenize_text` then re-sealed that already-broken alias as a new
   valid email alias rather than leaving the reserved `.redact.invalid`
   placeholder untouched.
2. Broken-alias diagnostics were emitted only from `tokenize_text` on request
   ingress. The response restore path (`restore_text`) silently passed through
   models' truncated/unauthenticated aliases, so assistant-output corruption
   was not logged when restored.

## Fix

- Reserve the whole `.redact.invalid` domain rather than only `u@[a-z2-7.]…`:
  any email-shaped value at that domain is treated as an alias attempt,
  preserved verbatim when malformed, and never re-sealed on replay.
- Centralised alias decoding in `_open_email_alias`, used by both request-side
  classification and response-side restoration. Both paths now log
  `redaction_broken_alias type=email reason=<invalid_shape|payload_decode_failed|authentication_failed>`
  without exposing payloads.
- Regression tests cover the observed non-base32 digit alias, a mutated local
  part, restore-side logging for a truncated ciphertext, and silence for valid
  alias restoration.

## Verification

- Targeted redaction/guardrail/tool-argument/stream suites after the final
  streaming-tail change: 164 passed.
- Full offline suite (`--ignore=tests/test_passthrough_providers.py`):
  2564 passed, 8 skipped (started before the final streaming-tail test
  addition; targeted suites above cover it).

## Open item

Deployment of the updated image/digest was requested after verification.
