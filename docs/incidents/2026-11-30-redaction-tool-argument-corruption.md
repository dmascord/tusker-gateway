# 2026-11-30 — Redaction corrupted replayed tool-call arguments

## Symptom

Code-pool turns failed across every candidate. The audit chain recorded
`all_candidates_failed` with 12–24 attempts and 50–140 s of failover:

```text
req_aae7a29f91e1f379   All 14 eligible provider candidates failed
req_10332c609254efe0   All 14 eligible provider candidates failed
req_6fff2aa9fa234a69   All 24 eligible provider candidates failed
```

Providers that validate replayed tool calls rejected the request outright:

```text
Validation: `messages[228].tool_calls[0].function.arguments`
must be a valid JSON object string: invalid escape at line 1 column 691
```

## Root cause

`SecretRedactionGuard._seal_tool_calls` sealed secrets by running
`tokenizer.tokenize_text()` over the whole `arguments` string. That string is
a JSON document, and a newline inside it is the two characters backslash + `n`.

A format-preserving email alias begins with `u@`. When an email sat
immediately after an escaped newline, the email regex matched starting at the
`u` that follows the backslash, so the alias was substituted directly after
it:

```text
before:  {"content": "line 1\n<email>"}
after:   {"content": "line 1\u@<alias>.redact.invalid"}
```

`\u@` is not a valid `\uXXXX` escape, so any provider that parses `arguments`
rejected the whole request. The gateway's own boundary validator
(`validate_request_tool_arguments`) runs *before* the guard pipeline, so it
never saw the corrupted body.

This only affects replayed assistant tool calls — the request-side restore
path (`restore_response`) already used `json_escape=True` and was correct.

## Fix

`_seal_json_string_leaves` parses the arguments document, seals each string
value on its own, and re-serializes. Aliases are inserted into parsed values
rather than into raw text, so no escape sequence can be split. Behaviour is
preserved for:

- **Non-JSON arguments** — falls back to the previous whole-string sealing.
- **Nothing redacted** — returns the caller's exact bytes, so clients that
  fingerprint or sign arguments are unaffected.
- **Whitespace style** — the source's separator style is reused, keeping
  alias restoration byte-exact for verbatim-replay callers.

## Verification

`tests/test_tool_arguments_roundtrip_handler.py` drives the real
`chat_completions_handler` with a valid client payload whose replayed tool
call contains a genuine email after a newline, and asserts the body handed to
the provider still parses. It fails against the previous code with the
production error and passes with the fix.

The full offline suite passes, including the existing byte-exact App Check
replay test.
