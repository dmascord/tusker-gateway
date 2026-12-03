# Agent workspaces: Sillage + OpenCode on the Tusker gateway

This documents the Sillage deployment in the `hermes` namespace: a
multi-user web harness whose agent runtime is OpenCode, with every model call
routed through the Tusker gateway's code pool.

Live URL: <https://sillage.tusker.net.au>
Manifest: `k8s/sillage.yaml`

## Why this topology

The requirement was a persistent web gateway where an agent can resume work on
items on the local network, without being locked to one model or provider.

The gateway's own `code` pool already handles multi-provider routing, failover,
cooldowns and qualification. What it does not provide is an agent runtime:
the `code` pool assumes tool calling happens in the client. So the agent
harness is a separate layer, and the gateway stays the model plane.

```
browser (Sillage web UI / phone)
  └─> Sillage  (web UI, accounts, projects, per-conversation worktrees)
        └─> opencode serve   (one per conversation, agent runtime)
              └─> Tusker gateway  https://ai.tusker.net.au  (in-cluster: tusker-gateway.hermes.svc:8642)
                    └─> code pool: minimax / synthetic / groq / openai-codex / ... (pool routing + failover)
```

Verified end to end on 2026-11-30: `opencode run` inside the pod returned
`OPENCODE_GATEWAY_OK`, and the gateway audit chain recorded
`principal=sillage-agent-workspace`, `requested_model=hermes-code`,
`pool=code`, `route_kind=pool`, `status=200`.

## Long-term memory (the `shared-code` bank)

The agent's long-term memory is the shared Hindsight bank `shared-code` — the
same one your local OpenCode and OMP already use through
`memory.tusker.net.au`.

```
OpenCode ──stdio MCP──> hindsight_mcp_bridge.mjs (in the pod)
                             └─HTTP, Bearer──> Tusker gateway
                                                   └─> hindsight (bank shared-code)
```
Note: the memory traffic also makes the kilo CLI worker redundant — the same
code pool is reachable over HTTP from any harness, so the CLI subprocess path
was retired the same day (see
`docs/incidents/2026-11-30-kilo-cli-retirement.md`).

The bridge is required, not decoration:

- **Hindsight's own `/mcp` endpoint is unauthenticated.** `tools/list` and
  `list_banks` both succeed with no `Authorization` header (verified
  2026-11-30). Anything that can reach it can read and write every bank.
- **The gateway enforces identity on the memory API**: scopes
  (`memory:read` / `memory:write`) and the per-identity bank allowlist. A
  request for a bank outside the allowlist is refused with 403.
- **The pod has no route to hindsight**: the `hindsight` namespace admits
  only `app=tusker-gateway` from `hermes`
  (NetworkPolicy `hindsight-api-from-gateway`).

So the bridge speaks MCP on stdio (what OpenCode expects) and REST on the
gateway (what is actually authenticated). The gateway URL is the in-cluster
service, so memory traffic never leaves the cluster.

## Forgejo (git.tusker.net.au)

Projects live in the `tusker` Forgejo org on `git.tusker.net.au`. The pod can
reach it directly (same network path as the gateway).

Authentication is a Forgejo access token named `sillage-agents` (scopes
`write:repository`, `read:user` — nothing else), stored through Sillage's own
git-credential store (`PUT /api/git-credentials`). Clones through the UI and
agent fetches/pushes resolve it per-operation through
`sillage-git-credential.mjs`, which decrypts the row at call time; the token
is never in a clone URL, git config, or the environment.

Verified 2026-11-30: `PUT /api/git-credentials` → 204; clone of
`tusker/fakeams` through `/api/projects/clone` → project created at
`/home/node/workspace/fakeams` with the credential helper injected into
`.git/config`; authenticated `git fetch` → exit 0; helper returns the
`sillage-agents` token; agent turn against the cloned repo works.

Rotating: generate a new token in Forgejo with the same two scopes and
`PUT /api/git-credentials` again — Sillage replaces the row idempotently and
the next git call uses it. The old token can then be deleted in Forgejo.

## Autonomous review of the gateway repo

The `tusker/tusker-ai-gateway` Forgejo repo is a mirror of
`dmascord/tusker-gateway` (GitHub), created so the agent has a clone it can
read and push through the same `sillage-agents` credential as every other
project. It is a Sillage project at `/home/node/workspace/tusker-ai-gateway`.

`daily gateway review` is a scheduled task (cron `17 3 * * *`, 30-minute cap,
overlap `skip`) that runs a read-only review of that project with OpenCode:

| Setting | Value | Why |
|---|---|---|
| `permissions.edit` | `deny` | the agent cannot modify the repository |
| `permissions.bash` | `allow` | it needs `git log`, `pytest`, `ruff` to analyse |
| `permissions.webfetch` | `""` (off) | no outbound browsing |
| `primaryAgent` | `plan` | the OpenCode read-only agent |
| `decisionsEnabled` | `false` | no human-in-the-loop prompts |

Every run posts its findings as a Sillage conversation, so the output is
readable from the web UI or your phone.

Verified 2026-11-30 with a manual run: 87 tool calls over ~10 minutes, and
the repository was untouched afterwards — `git status` clean, `HEAD` unchanged
at `c143566`, nothing committed, nothing pushed. The run audited the
destructive-delete guard against dot-segment and percent-encoded bypasses
(all refused: 409 for the normalised path, 403 for a different bank) and
re-checked the open `TODO.md` items.

### Diagnosing the live gateway from the agent

The agent can see what the gateway recorded without any Kubernetes RBAC.
`GET /admin/audit/events` reads the integrity-chained audit log
(`audit_events` in the shared state database) and returns the newest events
first, filtered by `event_type`, `since_seconds`, `status_min` and `limit`.

Each `gateway.request` event carries the fields an operator needs to triage:
`status`, `pool`, `provider`, `model`, `duration_ms`, `outcome`,
`candidate_attempts`, `request_id` and `protocol_family`. In production the
chain records roughly 7,400 request events per day.

The endpoint is gated on a dedicated `diagnostics:read` scope, **not**
`admin:read`. A key holding only `diagnostics:read` reaches
`/admin/audit/events` and is refused on every other admin route — including
`/admin/keys` and the config snapshot — so an unattended agent cannot read
credentials or change configuration. `admin:read` still works on the route.

Requesting the endpoint with `status_min=400` filters to failures. The filter
is applied after JSON decoding (the payload is stored as text on both SQLite
and PostgreSQL), so the query looks back further than the caller's `limit`
before dropping non-matching rows — otherwise newer successes would hide
older failures behind a small result limit.

The Sillage pod has no `curl`, `jq`, `psql` or `python3` — only `node`. The
schedule prompt therefore uses `node -e` with `fetch` for every HTTP call,
and says so explicitly so the agent does not waste turns on missing
binaries.

### Granting the scope

The identity profile lives in the `TUSKER_IDENTITIES_JSON` key of the
`hermes/tusker-env-vault` Secret, alongside the existing
`tusker-gateway-admin` profile. The agent's key is the `sillage-gateway-key`
Secret. To grant the agent the diagnostics scope, add a profile keyed by the
SHA-256 fingerprint of the agent's key:

```json
{
  "3923ccd139ee96773e0af794603506b7f95976e072a068d4cc393144370c8ce3": {
    "principal": "sillage-agent",
    "tenant": "operations",
    "scopes": ["diagnostics:read"]
  }
}
```

The fingerprint is `sha256(TUSKER_GATEWAY_API_KEY)`; it is a public
identifier, not a secret. `scopes` must stay `["diagnostics:read"]` — adding
`admin:read` would also expose `/admin/keys` and the config snapshot.

This Secret is covered by the repository's destructive-action policy, so
changing it needs operator approval. The alternative is a dedicated
`/admin/audit/events` bearer key in `API_KEYS` with its own profile, which
keeps the agent's credential separate from the admin key entirely.

Two findings from that run worth acting on:

- The pod image has **no Python** (it is a Node base), so the agent
  bootstrapped a static `uv` toolchain into `/tmp/opencode` to run pytest.
  That work is ephemeral; a durable toolchain would need a base image change.
- The guard's correctness partly rests on aiohttp normalising `..` in the
  request path before routing. That is a dependency worth stating in the
  guard's comment.

Tools exposed: `hindsight_recall`, `hindsight_reflect`, `hindsight_retain`,
`hindsight_list`.

The MCP server is declared in the seeded `opencode.json`, so it is available
in every OpenCode session without per-conversation selection. Verified on
2026-11-30 through a Sillage conversation created with `mcpServers: []`: the
server connected (`external: true`) and the agent called
`hindsight_hindsight_recall`.

### Destructive deletes

Three upstream routes are bank-wide and irreversible:

- `DELETE /v1/default/banks/{bank}/memories` clears every memory unit in
  the bank (its only filter is the optional fact type)
- `DELETE /v1/default/banks/{bank}/observations` clears every derived
  observation
- `DELETE /v1/default/banks/{bank}` deletes the bank itself

There is **no per-memory DELETE upstream** (verified 2026-11-30 against the
running Hindsight and its source: `/memories/{memory_id}` answers `GET` and
`PATCH` only; `DELETE` answers 405). A single memory is retired with the
reversible `PATCH .../memories/{memory_id}` using `{"state":"invalidated"}`,
restored with `{"state":"valid"}`.

The gateway refuses every bank-wide delete unless the caller sends
`?confirm=clear-bank`, and offers `?dry_run=1` to report the blast radius
without deleting. The reversible single-memory PATCH is not gated. See
`tests/test_memory_destructive_guard.py`.

This guard exists because the unguarded proxy did exactly what its name
says: a `DELETE` to clear one memory during cleanup wiped the whole
`shared-code` bank (1,255 units, 73 documents, 14,992 links) on 2026-11-30.
It was recovered from Longhorn backup `backup-3f27784cc50849f3`
(2026-11-29 04:02) by restoring the volume to a scratch PVC and
re-inserting only the `shared-code` rows, so the `tusker-omp` bank and the
244 units written after the backup were preserved. The guard was added
immediately afterwards.

## What was deliberately not deployed

An earlier draft proposed OpenWebUiCode (a .NET/Blazor fork of Open WebUI) as
the web layer. It was **not** deployed:

- Its published image exists and pulls, but its production maturity and API
  contract are not established here, so it cannot be justified as the
  best-of-breed choice for a shared production domain.
- Its claims about an OpenAI-compatible `/v1` surface and per-user worktree
  isolation were not verified before being recommended.

Sillage was chosen instead because its own documentation states the behaviour
we depend on: it launches one `opencode serve` per conversation over HTTP+SSE,
keeps OpenCode sessions on persistent storage, supports multiple accounts, and
ships a Kubernetes chart built for exactly one replica on a ReadWriteOnce
block volume (SQLite in WAL mode).

## Hostname: one level under the zone

`https://sillage.tusker.net.au`, not a path under `ai.tusker.net.au`.

Two independent constraints force a dedicated hostname:

1. **No path-prefix hosting.** Sillage's frontend serves root-scoped assets and
   API/service-worker paths; OpenCode's SPA serves root-absolute `/_assets/...`
   paths. A prefix proxying both is brittle and breaks the UI.
2. **Cloudflare's edge certificate is a wildcard `*.tusker.net.au`.** That
   covers one level only. `sillage.ai.tusker.net.au` is two levels, so the edge
   handshake failed with `alert 40` while the same name worked directly
   against the traefik origin (verified 2026-11-30). A single-level name is
   covered by the existing wildcard and needs no new edge certificate.

The gateway keeps `https://ai.tusker.net.au` unchanged.

## DNS ownership

The DNS record is managed by **external-dns**, not by hand, so a cluster
rebuild reproduces the hostname from Git:

- `Ingress/sillage` carries
  `external-dns.alpha.kubernetes.io/hostname: sillage.tusker.net.au`
- external-dns writes the TXT registry record
  `a-sillage.tusker.net.au` (`external-dns/owner=k8s-tusker`,
  `external-dns/resource=ingress/hermes/sillage`), matching the pattern used
  by `git.tusker.net.au` and the other managed hosts
- `external-dns.alpha.kubernetes.io/cloudflare-proxied: "true"` keeps the
  record proxied (orange cloud), like the gateway's own `ai.tusker.net.au`.
  Without it external-dns publishes DNS-only and the wildcard edge
  certificate does not apply.

Adoption detail, because it is not obvious: external-dns does **not** take
ownership of a pre-existing A record that already matches its desired state.
It reports "All records are already up to date" and writes no TXT record, so
the hostname stays invisible to it. The manually created A record was
therefore deleted once; external-dns recreated it under its own ownership
within ~30 s (verified 2026-11-30). Do not re-create it by hand — a manual
record and an external-dns record for the same name diverge on the next
change.

The gateway's own `ai.tusker.net.au` still has this gap: no hostname
annotation and no `a-ai.` TXT record, so its DNS is also manual. That is
pre-existing and tracked separately — it was not changed here.

## Gateway identity for Sillage

`Secret/sillage-gateway-key` holds a **managed gateway identity** created
through the admin API, not a raw vault key:

| Field | Value |
|---|---|
| principal | `sillage-agent-workspace` |
| tenant | `operations` |
| scopes | `inference:chat`, `models:read` |
| allowed_pools | `code` |
| allowed_models | `*` (see below) |
| allowed_providers | `*` |

Scope enforcement was verified:

- `hermes-code` → `200` with `GATEWAY_OK`
- `hermes-premium` → `403 pool_not_allowed`
- `hermes-privacy` → `403 pool_not_allowed`

Only the `code` pool is permitted: that is what `hermes-code` resolves to,
and `premium`/`swarm` are heavyweight pools this workload does not need.

`allowed_models` must stay `["*"]`: the gateway matches that pattern against
the **concrete** model slug (`minimax/minimax-m3.1-flash`), not the virtual
alias. An alias-only list (`["hermes-code"]`) empties the candidate set and
produces `503 no_healthy_models`.

## Components

| Object | Role |
|---|---|
| `Deployment/sillage` | one replica, `Recreate` strategy (RWO SQLite: two writers corrupt it) |
| `Service/sillage` | ClusterIP on 7317 (7318 = dev-server previews) |
| `IngressRoute/sillage` | traefik route for `sillage.tusker.net.au` |
| `Certificate/sillage-tls` | cert-manager, Cloudflare DNS-01 |
| `ConfigMap/sillage-config` | `config.toml`: public URL, session limits, OpenCode enabled |
| `ConfigMap/sillage-opencode-config` | OpenCode provider entry pointing at the gateway |
| `PVC/sillage-data` | Sillage SQLite DB, worktrees, attachments, installed CLIs |
| `PVC/sillage-home` | agent CLI credentials + OpenCode's session database |
| `PVC/sillage-workspace` | project repositories (the "local network items") |
| `NetworkPolicy/allow-traefik-to-sillage` | traefik → 7317 (default-deny-ingress selects every pod) |
| `NetworkPolicy/allow-sillage-to-gateway` | Sillage pods → gateway 8642 |

Image: `ghcr.io/marlburrow/sillage@sha256:077a9a804d8c6cb18fb0d1113a36e280014e2e0c5fb7e60e65413437dd04983c`
— tags `0.47.0` and `latest` both resolve to this digest; the OCI index carries
`linux/amd64`, which matches this cluster. (Tag `v0.46.1` returns
`MANIFEST_UNKNOWN` upstream despite being listed, so the digest is pinned
rather than a tag.)

## OpenCode as a gateway client

`ConfigMap/sillage-opencode-config` is what makes OpenCode call the gateway
instead of its own bundled providers:

```json
{
  "provider": {
    "tusker": {
      "npm": "@ai-sdk/openai-compatible",
      "env": ["TUSKER_GATEWAY_API_KEY"],
      "options": { "baseURL": "http://tusker-gateway.hermes.svc.cluster.local:8642/v1" },
      "models": { "hermes-code": { "name": "hermes-code" } }
    }
  },
  "model": "tusker/hermes-code"
}
```

- The package is `@ai-sdk/openai-compatible`, which speaks the gateway's
  OpenAI surface.
- `baseURL` is the **in-cluster** service DNS name, so model calls never
  traverse the public ingress.
- The credential comes from the environment (`env` list), never from the
  config file. Verified against a mock OpenAI-compatible server: OpenCode
  posted to `/v1/chat/completions` with `Authorization: Bearer <env value>`.

## First-run state (already completed)

- Admin account `admin` — password in `Secret/sillage-admin-credentials`.
- OpenCode 2.4.2 installed into the data volume via
  `POST /api/agents/opencode/install` (Sillage's managed prefix;
  `/home/node/.local/share/sillage/agents/bin/opencode`).
- An API token with the `mcp` scope exists for MCP clients; the MCP surface
  answers `initialize` and exposes 44 tools. `/api/v1/mcp` requires a bearer
  token — session cookies are rejected there by design.

## Operations

```bash
# status
kubectl get pods,pvc -n hermes -l app=sillage
kubectl logs -n hermes deploy/sillage --tail=50

# Sillage's API health (JSON, no auth). /health would fall back to the SPA
# and answer 200 even with a broken server.
kubectl exec -n hermes deploy/sillage -- \
  node -e "fetch('http://127.0.0.1:7317/api/health').then(r=>r.text()).then(console.log)"

# update the image
kubectl -n hermes set image deployment/sillage \
  sillage=ghcr.io/marlburrow/sillage@sha256:<new-digest>
```

### Restart and persistence

`kubectl delete pod -n hermes -l app=sillage` is safe. Verified after a
restart: the admin account still logged in, OpenCode was still installed at
2.4.2, and a fresh turn returned `AFTER_RESTART_OK` through the gateway.

### Backups

Back up the `sillage-data` volume **and** `secret.key` from it: that key
encrypts stored secrets and git credentials, and is unreadable without it.
Stop the pod (or use `sqlite3 sillage.db ".backup ..."`) — copying the
database while the server writes to it can be torn.

## Scope limits

- **One replica.** Sillage's state is SQLite in WAL mode on an RWO volume;
  two pods writing to it corrupt it. The `Recreate` strategy accepts brief
  downtime instead of a rolling update that would deadlock on the volume.
- **Agent CLIs are not in the image.** They are installed on demand into the
  data volume, so the pod needs egress to `registry.npmjs.org` and
  `github.com`. A strict egress NetworkPolicy would break CLI installation.
- **Projects live on the workspace PVC**, not on arbitrary host paths. Sillage
  projects point at directories under `/home/node/workspace`; attach another
  absolute path from the project page if a related directory is needed.
- **The gateway's own worker pods are not part of this.** `tusker-opencode-worker`
  and `tusker-claude-worker` run process-backed provider adapters for the
  gateway's CLI providers. They are unrelated to this deployment and take no
  part in Sillage chat traffic.
