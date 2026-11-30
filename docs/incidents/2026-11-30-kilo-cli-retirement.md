# The kilo CLI worker was retired (2026-11-30)

## What was retired

The process-backed kilo CLI path:

| Removed | Role it had |
|---|---|
| `tusker_gateway/kilo_worker.py` | standalone HTTP worker that launched the kilo CLI |
| `tusker_gateway/provider_adapters/kilo_cli.py` | the CLI adapter (879 lines, warm-server/MCP-broker machinery) |
| `k8s/kilo-worker.yaml` | the `tusker-kilo-worker` Deployment + Service manifest |
| `Dockerfile` kilo stage | `COPY build-cli/kilo` + `/opt/provider-cli/kilo` in the image |
| `KILO_CLI_VERSION` in `k8s/cli-drift-cronjob.yaml` | the drift-check entry for `@kilocode/cli` |
| the `build-cli/kilo` binary requirement | a 265 MB operator-supplied binary that had to be copied into every build tree |

## What was NOT retired

The **`kilo` HTTP provider** (`tusker_gateway/config.py`):
`https://api.kilo.ai/api/openrouter`, `/chat/completions`, `/models`. It
serves the 7 free `kilo/...` routes currently in the code and swarm pools via
catalog auto-discovery. That is the API path, and it is untouched.

## Why it was safe

1. **Nothing routed to it.** The gateway's adapter registry
   (`tusker_gateway/provider_adapters/__init__.py`) registers `opencode-cli`
   and `claude-code-cli`; it never registered a kilo adapter. A request for a
   `kilo-cli` route would have failed with `provider_route_disabled`, not
   reached the worker.
2. **Zero traffic.** The live `tusker-kilo-worker` pod had been up since
   2026-11-13 with an empty log: no request had reached it.
3. **The HTTP provider has no dependency on the binary.** `grep` for
   `provider-cli/kilo` / `build-cli/kilo` across `tusker_gateway/` returns
   nothing outside the CLI modules being removed.
4. **No tests referenced it.** The kilo CLI tests were deleted with the
   module in commit `a874147`; nothing re-imported them.
5. **It was blocking builds.** The Dockerfile's `test -f build-cli/kilo`
   failed on any exported build tree that did not carry the operator-supplied
   265 MB binary — a hard build failure for a component that served no
   traffic.

## History note

Commit `a874147` ("remove Kilo CLI worker") removed the modules and manifest;
commit `886dc67` restored the two Python modules; commit `cafd568` restored
the manifest and added the drift-check entry. The restoration reintroduced a
build dependency on a binary that exists only on `visor`, in
`/srv/opencode/tusker-ai-gateway/build-cli/kilo` — nothing else used it. The
retirement removes the path again, this time along with the Dockerfile stage
that made the binary a build prerequisite.

## Verification

- `pytest tests/ -p no:cacheprovider --ignore=tests/test_passthrough_providers.py`
  passes (2,371 passed, 8 skipped).
- `ruff check tusker_gateway tests` passes.
- `python3 tools/check_module_size.py` reports no new hotspot.
- `kubectl get deploy tusker-kilo-worker` still exists at the time of writing;
  delete it with the live-manifest cleanup below.

## Live cleanup (operator)

The manifest removal does not delete the live objects. After deploying:

```bash
kubectl -n hermes delete deploy tusker-kilo-worker
kubectl -n hermes delete svc tusker-kilo-worker
kubectl -n hermes delete networkpolicy allow-tusker-gateway-to-kilo-worker
```

The Service and NetworkPolicy were applied manually (they are not in
`k8s/deploy.sh`'s manifest list), so they must be deleted by hand. The pod
and deployment will be replaced by the next `k8s/deploy.sh` run only if the
manifest is still present — after this change it is not, and `deploy.sh` no
longer lists `tusker-kilo-worker` in `TARGETS`' manifest lookup.

## Related

- `docs/agent-workspaces.md` — the Sillage deployment whose model traffic
  makes the CLI path redundant (agents reach the code pool over HTTP).
- `docs/incidents/2026-11-30-shared-code-bank-wipe.md` — the incident worked
  in the same session; the kilo retirement also unblocked that gateway build.
