# Structured qualification `ValueError` on auth-failed probes

## Symptom

The first post-deploy qualification maintenance cycle on the primary replica
logged:

```
qualification maintenance result={'pool': 'code', 'tested': 12, 'passed': 0, 'failed': 12, ...}
structured qualification pool=privacy candidates=53 concurrency=1
qualification maintenance cycle failed pool=code error_class=ValueError
```

The structured qualification batch aborted after its first auth-failed probe,
so the remaining 52 privacy candidates were never tested.

## Root cause

`structured_qualification.probe_model` classifies HTTP 401/403 as
`status="auth_failed"` with `failure_class="auth"`. The runner passed that
result straight into `ModelCapabilityDB.record`, whose allowed persisted
statuses are evidence-oriented (`passed`, `unsupported`, `unavailable`,
`advertised`, `discovered`, `unknown`). `auth_failed` was rejected with
`ValueError("unknown capability status: auth_failed")`, and `asyncio.gather`
propagated it out of the whole batch.

The same latent path existed for composite image-plus-tool probes, which also
return `auth_failed` from `_classify_composite_http_failure`.

## Fix

- `ModelCapabilityDB.record` now normalizes the probe verdict `auth_failed` to
  persisted status `unavailable`; `failure_class="auth"` keeps the reason.
- Composite qualification now records the durable auth-failure marker and skips
  permanently failed routes on later cycles, matching structured, modality, and
  tool qualification.
- Regression tests cover the DB normalization, a structured cycle containing an
  auth-failed candidate followed by a healthy candidate, and composite auth
  persistence plus next-cycle skipping.

## Verification

- Targeted qualification/capability/maintenance tests pass.
- Full offline suite passes.
- Live primary maintenance cycle completes without the `ValueError` warning.
