# The `shared-code` memory bank was wiped by an unguarded DELETE (2026-11-30)

## What happened

While cleaning up a one-off verification memory from the shared Hindsight
bank, I sent a `DELETE` to the Tusker gateway's memory proxy:

```
DELETE /v1/default/banks/shared-code/memories?memory_ids=<id>
```

The gateway forwarded it to Hindsight. Hindsight's route
`DELETE /v1/default/banks/{bank}/memories` **clears every memory unit in the
bank** — its only filter is the optional fact type (`world` / `experience` /
`observation`). The `memory_ids` parameter was ignored, because no such
parameter exists on that route.

The response said so plainly:

```json
{"success":true,"message":"Cleared 1257 memory unit(s) from bank 'shared-code'","deleted_count":1257}
```

Lost: 1,255 memory units, 73 documents, 14,992 links. The `tusker-omp` bank
(20,113 units) was untouched — the banks are separate in Postgres.

The damage was not visible at first: the API reported 0 nodes while the
database still held 20,113 rows for `tusker-omp` and none for `shared-code`.
The bank had been genuinely emptied.

## Why it was possible

The gateway proxies the Hindsight API shape used by OMP/OpenCode:

```python
# tusker_gateway/memory.py
app.router.add_route("*", "/v1/default/banks/{bank}/{tail:.*}", hindsight_compat_handler)
```

That catch-all forwards every method and path straight through, including
`DELETE`. It authenticated the caller and checked their bank allowlist, but
nothing distinguished "delete this one memory" from "delete every memory in
the bank".

The upstream contract, read from Hindsight's own source
(`/app/api/hindsight_api/api/http.py`):

| Route | Effect |
| `DELETE /v1/default/banks/{bank}/memories` | clears every memory unit in the bank; optional `type` filter |
| `GET` / `PATCH /v1/default/banks/{bank}/memories/{memory_id}` | read / curate one memory. **There is no per-memory DELETE**: `PATCH {"state":"invalidated"}` soft-retires one memory (reversible with `{"state":"valid"}`); `DELETE` on that path answers 405. Verified against the running Hindsight on 2026-11-30 and against its source (`/app/api/hindsight_api/api/http.py`). |
| `DELETE /v1/default/banks/{bank}` | deletes the bank itself |

None of them are reversible: no undo endpoint, no soft-delete flag
(`invalidated_memory_units` stayed empty), and `audit_log` was empty.

## Recovery

The `hindsight-postgres` Longhorn volume had a backup from the `weekly-backup`
recurring job:

```
backup-3f27784cc50849f3   Completed   2026-11-29T04:02:15Z   2.3 GB
s3://longhorn-backups@us-east-1/?backup=backup-3f27784cc50849f3&volume=pvc-664d6ffb-...
```

That is ~19 hours before the wipe, so it predates the loss.

Recovery steps (no downtime on the live database):

1. Restored the backup into a **scratch** Longhorn volume
   (`spec.fromBackup` with the backup's S3 URL) and bound a scratch PVC to it
   via a hand-written PV whose `volumeHandle` is the restored volume name.
   A PVC alone is not enough: the CSI provisioner creates a *new* empty
   volume instead of adopting the restored one.
2. Ran `postgres:18` (the live database is `pgvector/pgvector:pg18`; the
   restored `PGDATA` is version 18 — a `postgres:16` image refuses it) against
   the restored datadir.
3. Confirmed the bank was intact in the backup: 1,255 units, 203 chunks,
   1,757 entities, 14,992 links, 463 observation-history rows.
4. Exported only the `shared-code` rows with `\copy ... to stdout` and
   re-inserted them into the live database with `\copy ... from stdin`, in
   foreign-key order: `documents` → `chunks` → `entities` → `memory_units` →
   `memory_links` → `observation_history`.
5. Verified through the API: `total_nodes: 1255`, `total_links: 14992`,
   `total_documents: 73`; `recall` and `reflect` both answered with the
   original content.

The `tusker-omp` bank and the 244 units written after the backup timestamp
were preserved — a whole-volume restore would have rolled those back.

### What was *not* recovered

Nothing, in the end: the re-inserted rows match the backup exactly. But note
that anything written to `shared-code` between 2026-11-29 04:02 and the
wipe would have been lost. The `shared-code` bank's own `updated_at` was
2026-11-16, so in this case nothing was lost between the backup and the
wipe.

## The guard added afterwards

`tusker_gateway/memory.py` now refuses a bank-wide delete unless the caller
confirms it:

```
DELETE /v1/default/banks/shared-code/memories                 -> 409 destructive_operation_requires_confirmation
DELETE /v1/default/banks/shared-code/memories?dry_run=1       -> 200 {dry_run, memory_units, message}
DELETE /v1/default/banks/shared-code/memories?confirm=clear-bank -> proceeds
DELETE /v1/default/banks/shared-code/memories/<memory_id>     -> proceeds (one memory)
```

`tests/test_memory_destructive_guard.py` covers all four. The three guard
tests fail against the unguarded proxy (`200` instead of `409`) and pass with
the fix.

## Lesson

An authenticated proxy that forwards a destructive upstream verb unchanged
inherits that verb's blast radius. The gateway authenticated the caller and
checked the bank allowlist, and still let a single call erase a shared
knowledge base. Scope checks are not scope limits.

The general rule this incident suggests: when proxying an API whose paths
encode destructive operations, classify the operation from the *method and
path shape*, not from the caller's intent, and require an explicit token for
the wide ones.

## Related

- `docs/agent-workspaces.md` — the Sillage deployment that motivated the
  memory work, and the bridge that reaches this bank.
