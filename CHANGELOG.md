# Changelog

All notable changes to `yantrikdb-server` are recorded here.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and the project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.25.1] — 2026-12-26

### Fixed

- **A server with `strategy = "auto"`, the Docker default, starts again after a restart.** Since 0.21.0 it refused
  ("hold memories but record no embedder") if any database had been written to but not yet searched, because the
  server computed the vectors and did not record which model made them. One such database kept the whole server from
  starting. No data was lost. The server now finds the model by embedding some stored texts again and comparing the
  vectors, also in encrypted databases, so an affected data directory starts as it is. Vectors that neither model
  reproduces are still refused.
- **The first start says that it is loading the embedding model.** The download happens before the server listens, and
  on a slow line it looked like a hang.

## [0.25.0] — 2026-12-26

Engine pin `0.29.0` → **`0.31.0`**, at the commit tag v0.31.0 names (`1138027`). See the engine's notes for
[0.30.0](https://github.com/yantrikos/yantrikdb/releases/tag/v0.30.0) and
[0.31.0](https://github.com/yantrikos/yantrikdb/releases/tag/v0.31.0).

### Upgrading

- **Back up the data directory first. The first open cannot be undone.** Schema v56 → v58. Everything that was
  forgotten before the upgrade is erased for good, and each tenant file is rewritten once, which needs as much
  free disk space again as the file.
- **Do not go back to an older server on the same data.** It opens the store, but what it forgets keeps its text.
- **Upgrade all nodes of a cluster together.** A node on an older engine only hides what the others erase.

### Changed

- **`/v1/forget` erases the content for good.** It used to hide the memory and leave its text in the store.
  Forgetting a merged summary also erases the memories behind it. Replacing a skill keeps the old version's text.
  The server's own copies go too: each node, usually within a second, empties the entries of forgotten memories in
  its commit log and, in YRP mode, in `yrp.state` (#126). The entries stay, with their index, operation id and rid.
  When a database is first opened, this happens for everything forgotten before. Repeating a write whose memory was
  forgotten since returns the original rid; its text can no longer be compared. Not covered: backups, copies of
  `yrp.state` that a quarantine kept (`yrp.preserved-*`), entity names passed to `/v1/relate`, and nodes that are
  switched off, until they are back.
- **Similar memories are no longer merged unless asked.** `/v1/think` and the wire protocol's think request
  default to `run_consolidation: false`. The background worker still scans for conflicts, but merges only with the
  new setting `consolidate = true` under `[background]`. The maintenance cycle never merges; with engine 0.29 it
  always did, also on cluster nodes.
- **The consolidation worker no longer starts on replicated nodes (#122).** When YRP or Raft replication
  is active, each node holds the same replicated log but not the same local view at the same moment, so
  per-node consolidation merged different record pairs on different nodes and the replicas diverged. The
  worker now stays off for the life of the process on any replicated node, and the server logs once at
  startup that it is off and why. Single-node behaviour is unchanged. Leader-only replicated consolidation
  is a later step, after the engine's deterministic correction command.

### Fixed

- **On a YRP cluster, a confirmed write is on every node (#131).** Writes over the wire protocol, skills, claims,
  aliases, move events, conflict decisions and `POST /v1/databases` ran on the leader alone. They were confirmed,
  and gone after a failover.
  - **Now replicated:** the wire protocol's remember, batch, forget and relate, defining a skill, recording an
    outcome, forgetting a skill, and creating a database.
  - **Now refused with 501**, because there is no replicated form yet: claims, aliases, move events, settling a
    conflict in favour of one memory, replacing a skill (`on_conflict=update`), turning a session summary into
    memories, and merging memories (`run_consolidation`).
  - **Still on one node,** with `"replicated": false` in the answer: `think`, sessions, and `keep_both`.
  - The maintenance cycle on a YRP node no longer settles conflicts by itself, nor splits or repairs memories.
- **Forgetting a merged summary on a YRP cluster forgets the memories behind it on every node (#122).** The other
  nodes never had the summary and kept them.
- **`/v1/forget` says whether there was something to forget.** `found` was always `true`.
- **A write the engine cannot take no longer stops a YRP cluster.** Such a write (a vector of the wrong length, no
  vector on a server without an embedder, a value too large for a 32-bit number, metadata nested about 125 levels
  deep) was only refused when it was applied, after it was in the replicated log. Every node then stopped applying,
  for all databases, and again after every restart, while `/v1/health` said `ok`. One request with an ordinary
  token was enough. Now a write is checked before it is logged, and refused with 400 `invalid_write`; this also
  applies to a single server, which answered 503 before. A cluster that already has such an entry skips it, says so
  in the log, and goes on. If a database holds no vectors yet, or the entry is unreadable, that cannot be decided
  automatically: the log then says to start the nodes once with `YANTRIKDB_YRP_SKIP_INVALID=1`. A YRP node also
  waits out a busy engine instead of stopping.
- **A YRP node that was down for a while catches up.** Messages between nodes shared the 64 KiB limit for client
  requests. The leader sends a node everything it missed, so after about ten memories of 384 dimensions that
  message was refused, and it was sent again and refused again from then on. The node stayed behind, a quarantined
  node could not rejoin, and a single memory above the limit was never replicated. Nothing was logged. Peer
  messages now have their own limit, a backlog goes out in portions of 1 MiB, and a node that refuses messages is
  reported in the log. **Update all nodes:** the limit is on the receiving side.
- **A YRP node with a damaged state file always goes into quarantine (#117).** If it had not applied anything yet,
  it started as a new, empty node instead, and could forget a vote it had given or entries it had confirmed.
- **The server logs again when `RUST_LOG` is not set.** The default filter named the package
  (`yantrikdb_server`) instead of the binary (`yantrikdb`), so nothing was printed, not even warnings. If you set
  `RUST_LOG=yantrikdb_server=info` yourself, as the example compose files did, change it to `yantrikdb=info`.

## [0.24.0] — 2026-12-14

Engine pin `0.27.0` → **`0.29.0`**, pinned to the commit tag v0.29.0 names (`6bdb2c5`). This crosses two
engine releases; see their notes
([0.28.0](https://github.com/yantrikos/yantrikdb/releases/tag/v0.28.0),
[0.29.0](https://github.com/yantrikos/yantrikdb/releases/tag/v0.29.0)). 0.28.0 alone is not a safe stop: it
can hang in `stats()` and `think()` (engine #416, fixed in 0.29.0).

### Upgrading

- **Schema v55 → v56**, applied when this build first opens a tenant database. It adds the nullable
  `memories.fact_key` column and its index. Rolling back to server 0.23.0 (engine 0.27.0, v55) on a migrated
  store has not been tested.
- **Encrypted data directories:** the first open of each encrypted tenant store scans `memories` once for
  plaintext fields and seals them, then runs `VACUUM` (engine #398). Expect a slower first open on large stores.
- **Long records:** the first open drops the window vectors of records that needed 16 windows, because the
  window layout changed (engine #277). Those records stay findable by their head vector and text.
- `Cargo.lock` changes only the engine source and this crate's version.

### Changed

- **A keyed batch larger than the engine's delta now gets HTTP 413 `write_exceeds_delta_capacity`.** A
  `/v1/remember/batch` with any idempotency key goes through the engine's atomic `record_batch`, which needs
  one delta slot per new item up front. Above `YANTRIKDB_DELTA_MAX` (default 256) new items it can never fit.
  The engine used to answer with `Backpressure` on every attempt, which this server returned as a 500. Engine
  0.29.0 refuses it at once with `WriteExceedsDeltaCapacity`, writing nothing. The server maps that to 413 with
  its own code and a hint naming the limit. Clients should split such batches. Unkeyed batches commit item by
  item and are not affected. The new code is in `docs/error-codes.md`.

### Changed — from the engine

- **`stats()` and `think()` no longer hang (engine #416).** A lock-order bug in `stats()` could block it, any
  concurrent write and `think()` forever when an entity-linking write raced it. 0.27.0 has the same `stats()`
  code; the server calls `stats()` from `/v1/stats`, the memory-quota check on writes, background maintenance and
  the admin ops view.
- **Recall is faster on larger stores (engine #418, #419, #420).** The importance fallback lane is bounded and
  reads vectors from RAM, SQLite's page cache is sized (`YANTRIKDB_SQLITE_CACHE_MB`, default 64 MB per
  connection), and entity matching on write is indexed. A namespace-scoped recall next to a much larger
  namespace now gets candidates from its own namespace (engine #414).
- **Encrypted stores:** records written by the engine's replicated apply paths are sealed (engine #398).
- The WAL file is capped at 4 MB once a checkpoint completes (engine #403). In its default mode, which this
  server uses, the engine refuses to open a store if it cannot register its foreign-write commit hook (engine
  #401).
- Text conflicts from a swapped token (one language or cloud for another) now need the same relation in both
  texts, which removes most false conflict flags (engine #417). Forgetting a record expires the pending triggers
  built from it (engine #389).
- New summaries from `think()` consolidation are stamped `source = "inference"`, not `"user"` (engine #388).
  `recall` with `source="user"` no longer returns them.
- **Named facts (engine 0.28.0):** a metadata `fact_key` is now validated. The keyed HTTP write paths and the
  wire protocol's writes refuse an invalid key, as a 500 engine error. Unkeyed HTTP writes apply through the
  commit log, where the engine is lenient: the key stays in the metadata but is not indexed.

## [0.23.0] — 2026-12-08

Engine pin `0.26.0` → **`0.27.0`**, pinned to the commit tag v0.27.0 names (`adc0acb`). With this release
`cargo audit` reports **no vulnerabilities**: the weekly Security Audit workflow, failing since mid-November,
is green again. See the engine's
[0.27.0 notes](https://github.com/yantrikos/yantrikdb/releases/tag/v0.27.0).

### Upgrading

- **Schema unchanged (v55).** A 0.22.x data directory opens as it is.
- **Rust:** the server's own `rusqlite` moves 0.37 → 0.43 with the engine (one `libsqlite3-sys` per process),
  with `fallible_uint` enabled so `usize`/`u64` parameters behave as before.
- **Docker:** `:latest` now moves only on a release tag (see below). This release is the first to set it
  under that rule.

### Security

- **SQLite 3.54** (RUSTSEC-2026-0459, CVE-2026-119375) and **`ed25519-dalek` 3 / `curve25519-dalek` 5.1**
  (RUSTSEC-2026-0620), through the engine (#115). These were the last two advisories.
- **Lockfile pass for the other 30 advisories (#114):** openssl, quinn, rustls, rustls-webpki, webpki-roots,
  h2, url, crossbeam-epoch, zstd and others, plus all 12 unsound warnings and the 3 yanked crates. `Cargo.lock`
  only; 24 entries moved.

### Changed

- **Docker images are published only for a release tag (#116).** A push to `main` or `server` still builds all
  three images for amd64 and arm64, but no longer logs in or pushes. A `v*` tag pushes `:X.Y.Z`, `:X.Y`, `:X`,
  and `:latest` when the tag has no `-`. Before, every merge to `main` moved `:latest`, which the compose files,
  Kubernetes manifests and README all pull.
- **`yql` 0.2.0 on crates.io.** The crate stayed at 0.1.0 after its first publish (2026-04-06), so the commands
  and output formatting added on 2026-04-29 never reached `cargo install yql`; the binaries attached to each
  release were current. No code change in this release.

### Changed — from the engine

- `recall` with a large `top_k` is much faster (engine #378): on a 9.5k-record store a `top_k=100` recall went
  from 3.9 s to 0.4 s, with the same results.
- `think()` no longer builds bridge or hub patterns on record ids or generic tokens, and revives a stale pattern
  found again instead of duplicating it (engine #324, #382, #383).
- A redundancy-check failure inside `think()` names the namespace it could not read (engine #377).
- The engine's other changes (standing-instruction extraction, the ranking learner, cognitive-node persistence,
  namespaced observer intake) are in code paths this server does not call.

## [0.22.0] — 2026-12-02

Engine pin `0.23.6` → **`0.26.0`**, pinned to the commit tag v0.26.0 names (`49d2c97`). This crosses
three engine releases; see their notes for detail
([0.24.0](https://github.com/yantrikos/yantrikdb/releases/tag/v0.24.0),
[0.25.0](https://github.com/yantrikos/yantrikdb/releases/tag/v0.25.0),
[0.26.0](https://github.com/yantrikos/yantrikdb/releases/tag/v0.26.0)).

### Upgrading

- **Schema v54 → v55, applied automatically when a tenant database is first opened by this release.** It adds
  one nullable column (`consolidation_members.prior_importance`). There is no down-migration. An older server
  can still open a v55 file; it never lowers the stored version.
- **Mixed-version clusters:** a replica still on 0.21.x skips the engine's new `consolidation_restore` op, as it
  skips every unknown op type. Upgrade every node.

### Changed — from the engine

- A write waits for another connection's write lock instead of failing at once (0.24.0).
- Engine fixes from 0.25.0, among them: `recall(top_k=1)` returns the best match
  instead of a keyword-reserved one; `what_changed_since()` reports the chain status of a record created and
  superseded in the same window; `resolve_conflict(strategy="merge")` writes the merged record once; a record
  id is never admitted as a graph entity; `contradicts` links show up in recall's `disputed_with`.
- 0.26.0 adds an opt-in rerank stage to the engine. The server does not attach a reranker, so recall through
  the server is unchanged.

## [0.21.0] — 2026-11-22

Engine pin `0.23.5` → **`0.23.6`** (schema unchanged at 54; no migration runs on open), pinned to the commit tag
v0.23.6 names (`9e5a107`). The engine release makes `stats()` release the Python GIL; nothing in it changes
the server's behaviour. The headline change is the Docker image's embedder:

### Changed — Docker image default embedder

- New `[embedding] strategy = "auto"`, now the Docker image default (`docker/yantrikdb.toml`). It decides
  the embedder from the data volume at startup, before any tenant opens:
  - a **fresh volume** gets `potion-base-8M` (256-dim), downloaded once from the engine's pinned model
    registry and cached in the volume (`XDG_CACHE_HOME=/var/lib/yantrikdb/.cache`). If it cannot be
    downloaded (air-gapped host), it falls back to the bundled `potion-base-2M` (64-dim) with a warning on
    stderr, so first start still never requires the network (issue #35);
  - a volume created by an earlier image (`potion-base-2M`, 64-dim) **keeps** `potion-base-2M`, so
    upgrading the image never strands data;
  - a volume built by `potion-base-8M` keeps it, and refuses to start rather than fall back if the model
    cannot be loaded (the bundled model cannot read those vectors);
  - anything else (MiniLM data, memories with no recorded embedder, or a mix of embedders) refuses to start
    and names the explicit `strategy`/`dim` to set.
- Why: on a 9,151-record agent-memory corpus, through the full recall path, `potion-base-8M` beat
  `potion-base-2M` on paraphrased questions (MRR@10 0.742 vs 0.696; 17 probes better, 2 worse) and on
  content deep in long records (0.900 vs 0.858; 37 better, 3 worse), at the same ~1 ms per record.
- The evidence is each database's recorded embedder identity in its `meta` table (plaintext, so this works
  on encrypted stores). Non-Docker defaults are unchanged (`builtin`, 384-dim).
- The engine dependency now enables its `embedder-download` feature (ureq, sha2, tar, flate2, dirs).
  Side effect for `client_only` deployments configured at dim 256: the engine may now auto-attach
  `potion-base-8M` when a tenant opens (one download, then cached).

## [0.20.1] — 2026-11-21

Engine pin `0.23.2` → **`0.23.5`** (schema unchanged at 54; no migration runs on open). Pinned to the
commit tag v0.23.5 names (`8821a45`); lockfile regenerated with `cargo update -p yantrikdb`, not hand-edited. Moving the engine's git
source re-resolved hyper-util, quinn and quinn-udp onto socket2 0.6.3 (within their declared ranges, the
same move as 0.19.1); no other dependency changed.

### Fixed (from the engine)
- **`think()` triggers stay inside one namespace** (engine #256, 0.23.4). The redundancy scan paired the
  most recent active memories across the whole store, so in a database holding several namespaces it could
  save a `redundancy` / `potential_conflict` trigger whose context quoted text from two namespaces. This
  server runs `think()` from background maintenance and from the API, and writes records into
  caller-chosen namespaces, so the fix reaches it. Triggers written before this release are not removed.
- **Consolidation can't cross a namespace boundary** (engine #272, 0.23.5). `commit_consolidation` now
  refuses a cluster whose members span namespaces, before any write, instead of storing the merged record
  in the first member's namespace.

### Not affecting this server
- Engine 0.23.3's #252 (bundled-embedder cache location) sits behind the `embedder-download` feature,
  which this server does not enable. #254 (a `pre_compression` record is never a cluster seed) applies only
  to records this server's API cannot write.
- Engine 0.23.5's Python changes (GIL release in `think()` / `recall()`, Python-side embedders reaching
  the window probe) are in the Python binding, which the server does not use.

## [0.20.0] — 2026-10-14

### Added
- **Studio v3 — the `/admin` console is now a modular application** (`crates/yantrikdb-server/studio/`),
  embedded in the binary by `build.rs` and served at `/admin` and `/admin/assets/*`. Native ES modules,
  no bundler, works air-gapped. Dashboard with a health score and live charts (the server keeps a
  one-hour in-memory metrics history), memory browser, query console, conflicts, cluster topology,
  tokens / users / audit / packs / jobs / maintenance, command palette, light and dark themes.
  The page ships under a strict CSP (`script-src 'self'`); the app emits no inline script or handler.
- **`/v1/admin/ops/*`** — session-authed, role-gated endpoints behind the console: `overview`,
  `databases/{id}/memories`, `databases/{id}/recall`, `databases/{id}/conflicts`, `jobs`,
  `maintenance/run`. Readonly can read; admin can read jobs and run maintenance.
- A CI job runs the Studio test suite (Node's built-in runner, zero dependencies).

### Changed
- **Maintenance started from Studio is a background job.** `POST /v1/admin/ops/maintenance/run`
  answers `202` immediately; progress and the outcome are reported as `maintenance_run` in the
  overview, one run at a time per node (`409` otherwise). The master-token route
  `POST /v1/admin/maintenance/run` is unchanged and still runs synchronously.
- The shared maintenance runner now resolves its target databases off the async workers, so a slow
  tenant-pool lock can no longer stall the HTTP server.
- **The console never blocks on the engine.** Every engine access from the ops endpoints is off the
  async workers and bounded in time: the overview serves cached per-database numbers (marked
  `stale`, or `busy` before the first probe) instead of waiting behind a long-running operation,
  with at most one engine probe per database in flight; user actions answer `504` rather than hang.

Engine pin `0.23.1` → **`0.23.2`** (schema unchanged — the engine diff touches no migration; no
heal on upgrade). No server API change. Pinned to the commit tag v0.23.2 names (`75ca57a`); lockfile
regenerated with `cargo update -p yantrikdb`.
- Engine #246/#250: the credential vault's data key is now wrapped under an Argon2id-derived key
  instead of being stored as plain base64 next to the ciphertext it decrypts, and unlocked keys are
  held per vault. This server does not use the vault, so nothing here changes for a server
  deployment.
- Engine #247/#248: a failed integrity check now has its own refusal (`IntegrityCheckFailed`) and
  stops the materializer from starving outside writers; `stats()` gains `integrity_tainted` and
  `integrity_checks_unconfirmed_since_boot`. `GET /v1/stats` reports a fixed field list and does not
  surface the new fields.
- Lockfile: the engine's new `argon2` dependency was already in the tree (admin passwords use it).
  Moving the engine's git source re-resolved `hyper-util`, `quinn` and `quinn-udp` from
  `socket2 0.6.3` back to `0.5.10`, within their declared ranges; the engine's own dependencies are
  otherwise unchanged.

## [0.19.1] — 2026-09-19

Engine pin `0.23.0` → **`0.23.1`** (a patch release; schema stays v54, so no migration and no
heal on upgrade). No server API change.

### Changed
- Keeps the server on the current engine. **No server behaviour changes.**
- The one engine-core change in 0.23.1 is #239: a text-changing `correct()` now closes the
  validity window on claims whose subject or object left the text. No server route performs a
  correction today (`/v1/correct` answers `501 not_yet_available_over_http`, because
  correction is a cluster-global write with no replication path yet). So the fix is carried
  here, ready for when correction is exposed, and changes nothing a client of this server can
  observe.
- The other engine 0.23.1 changes are in the Python binding and CLI (attached-embedder
  precedence #240, `yantrikdb conflicts` #244) and do not reach this server.

Lockfile: moving the engine's git source re-resolved its dependency tree within declared
ranges. `hyper-util`, `quinn` and `quinn-udp` now use `socket2 0.6.3` (the version `tokio`
already used); `tonic` stays on `0.5.10`. The engine's own dependencies did not change.

## [0.19.0] — 2026-09-14

Engine pin `0.22.0` → **`0.23.0`** (one engine release; schema stays v54, so no migration and
no heal on upgrade). No server API change.

### Changed
- **Recall results carry `event_time_min` / `event_time_max`** sourced from the v48 columns
  (engine #181/#229); `recall_as_of` rollback fixed. Existing response shapes are unchanged
  apart from the added fields.
- **Engine inspect reads exist** (`claims_for_memory`, `revision_history`, `memory_entities`,
  engine #232) but this server does not expose them yet; they back the packaged Memory Atlas
  (`yantrikdb atlas`) and the new terminal explorer `yantrikdb-tui`, both shipped with the
  engine release.

Suite green against 0.23.0: 931 + 356 + 350 + 15 + 13 + 6 + 4 + 2 + 2 passed, 0 failed.

## [0.18.0] — 2026-09-07

Engine pin `0.18.0` → **`0.22.0`** (four engine releases; schema v42 → v54, additive, migrates
on first open — a large store takes seconds and blocks the first request, as before). No server
API change; `GET /v1/stats` carries the new engine fields as the struct grows.

### Changed
- **Extraction is precise now.** The relation pass binds each trigger occurrence-locally inside
  its own segment and never walks back to a convenient capitalized name (engine 0.22.0, #224);
  what it cannot bind it refuses with a reason into `extraction_refusals`. Entities go through
  the store's own lexicon (0.21.0) and a chunker that no longer welds sentence-final names or
  sentence openers (0.21.2, 0.22.0). The engine-side heals `reextract_entities()` and
  `reextract_claims()` bring an existing store up to date; they are idempotent.
- **Claims carry a grounding status and a temporal window.** `claims.grounding` (0 legacy,
  1 cooperative, 2 bound) and `valid_from`/`valid_to` inherited from the memory's event time
  (0.20.0). The claim-chain eligibility gate opens in `shadow`: results unchanged, counters in
  stats.
- **The engine refuses a second SQLite library.** A stdlib `sqlite3` or system libsqlite3
  opening the store in the same process corrupted it silently (yantrikos/yantrikdb#225); on
  Linux and macOS the engine now detects the second instance and refuses to write until it is
  reopened, and on every platform a commit that did not come through the engine queues an
  integrity check. This server embeds the engine and never opens the store with another
  library, so it is unaffected by the refusal and protected by it.

## [0.17.1] — 2026-08-26

### Fixed
- **Mounted packs work again.** The server exposes packs (`POST`/`GET /v1/packs/{digest}`,
  `GET /v1/pack-context`, replicated mount) on top of the embedded engine, and every pack
  published before engine 0.16 failed to mount with `no such column: synthesis_state` —
  measured across the whole published line, 40 of 40. Engine 0.18.0 carries the fix
  (schema-aware projection for a read-only pack database, which can never be migrated);
  your `.ydbpack` files are unchanged and need no re-sealing.

### Changed
- Engine pin `0.17.1` → **`0.18.0`**, which also brings the pack substrate: structured
  per-hit pack provenance, the signed retrieval settings on `mounted_packs()`,
  `pack_context_for(pack_ids)` and `recall_from_packs_for(pack_ids, …)`.

No server API change. Suite green against 0.18.0: 356 + 350 + 13 + 6 + 4 + 2 + 2 passed.

## [0.17.0] — 2026-08-25

**Engine 0.17.1** (thread-aware retrieval, reachable event time, convergent
replication; 0.17.1 restores `import yantrikdb` on Python 3.10).

### Changed
- Pinned engine moves from git tag `v0.15.4` to `v0.17.1`. The only engine API
  change that reaches the server is `recall()` gaining `event_after` /
  `event_before` (valid-time filter, engine #149 phase 2); both handler call
  sites and the integration/compat fixtures pass `None` — **no behaviour
  change**. Forwarding the HTTP `since` / `until` window into those parameters
  is a separate change (in-progress branch).

### Verified
- All server test targets against engine 0.17.1: unit 931, commit_replay 350,
  compat 6, cpu_isolation 4, crash_recovery 2, crdt_convergence 2,
  http_integration 13, wire_format_v1_0 356, protocol 15.

## [0.16.0] — 2026-08-16

**The server half of the 2026-08-15 silent-defect sweep, plus engine 0.15.0.**
Every fix below is a field an HTTP client sends that the server dropped, faked,
or never read — the MCP client (0.18.0) now forwards these fields, which made
the server's silence the load-bearing defect.

### Security
- **The Python REST API (`api.py`) authenticates.** Every route was open,
  including `GET /export` (full DB dump) and `DELETE /memories/{rid}`, and
  `YANTRIKDB_HOST` could bind that publicly without a warning. Now:
  `YANTRIKDB_API_KEY` set → every route requires `Authorization: Bearer`,
  compared with `hmac.compare_digest` (401 + `WWW-Authenticate` on failure);
  a **non-loopback bind with no key refuses to start** (escape hatch:
  `YANTRIKDB_ALLOW_INSECURE=1`, loudly logged). Loopback with no key is
  unchanged. New bare `GET /health` liveness route, explicitly open.
- **The provenance gate actually runs at ingress.** The apply path claimed ops
  "were provenance-gated at origin ingress" — nothing gated there. Unkeyed
  `/v1/remember`, keyed-yrp propose, and unkeyed batch (all items, before any
  commit) now gate; `ProvenanceInconsistent` maps to 400, not 500. Known gap,
  documented in code: warn-mode ingress flags log but cannot tick the engine's
  crate-private flagged-write counter.

### Fixed
- **No-filter `/v1/recall` honors what it parses.** It routed to the engine's
  `recall_text`, which pins `include_consolidated` / `expand_entities` /
  `include_superseded` / `skip_reinforce` to constants — while the handler
  parsed those fields and recorded them to metrics. Every branch now embeds
  and calls full `recall()`.
- **`certainty_min` and `skip_reinforce` are parsed and plumbed** (they were
  never parsed; only stale comments mentioned them). Probe recalls stop
  mutating `access_count` — on followers too. Engine quirk found and reported
  upstream: `certainty_min` is enforced only in the vector candidate lane;
  FTS keyword-lane rows bypass it.
- **`/v1/think` accepts both field spellings** (`run_conflicts`/`run_patterns`
  aliases for the canonical long names; canonical wins when both arrive) and
  plumbs the three ThinkConfig limit knobs clients already send.

### Added
- **Historical import over HTTP** — closes the gap the 0.15.1 entry named:
  `created_at` (epoch seconds) is accepted on all four write surfaces
  (unkeyed/keyed single, unkeyed/keyed batch) and rides the replicated
  mutation path, so backdated corpora stay cluster-correct.

### Changed
- **Engine `yantrikdb` 0.14.0 → 0.15.0** — the silent-defect campaign: dry-run
  that is dry (the engine's `MaintenanceCycleConfig` gained `dry_run`; the
  server's scheduled worker states `false` explicitly), HNSW slot-reuse data
  loss fixed, compaction keeps records visible AND writers admitted,
  event-time extraction on every write path, previously-inert tuning knobs now
  live (re-measure any sweep that recorded "no effect"), retrieval filters
  honored in every lane. Note: the engine's new-store 256-dim default does not
  affect existing server databases — stores keep the embedder identity they
  were written with.

### Tests
- 10 regression tests against the **production router** in-crate (the
  `tests/http_integration.rs` harness exercises mock handlers; these fixes
  would pass there unfixed). Verified to fail on the pre-fix code by hunk
  revert: 8/10 fail, the 2 exceptions guard the new alias logic itself.
  Fixture upgraded to a production-shaped commit log (the bare committer
  appended without applying — write assertions were vacuous).

## [0.15.1] — 2026-08-10

**Engine bump 0.13.1 → 0.14.0.** A minor bump (0.13.2/.3/.4 + 0.14.0) carrying
**security fixes** for encrypted-at-rest deployments, plus additive engine APIs.
Required a small server adaptation (the engine's record API gained a
`created_at` parameter) but no server API/behavior change.

### Security (from the engine)
- **0.13.2 — the oplog no longer writes plaintext on encrypted databases.** On
  an encrypted DB the change-log was persisting plaintext; fixed at the engine
  write path. Forward-looking: it stops new plaintext oplog rows; any pre-existing
  rows age out via compaction. (The default homelab config runs with encryption
  disabled, so it was unaffected — but any encrypted deployment should upgrade.)
- **0.13.3** — the security advisory's own check now reaches the Python layer.
- **0.13.4** — sealing a row is not erasing it (seal semantics hardened).

### Changed
- **Engine `yantrikdb` 0.13.1 → 0.14.0.** The engine's `record_with_idempotency`
  / `record_text_with_idempotency` / `RecordInput` gained a `created_at:
  Option<f64>` for the new **historical-import** capability; the server passes
  `None` (engine stamps `now()`), preserving existing behavior. Historical import
  (caller-supplied timestamps) is **not surfaced** by the server yet — it needs to
  ride the replicated mutation path to stay cluster-correct (a follow-up, like the
  deferred RFC 032 writes). Also picks up new engine APIs (caller-supplied
  consolidation, rid point-read, pack namespace) + an embedder process-global init
  + download-retry fix.

## [0.15.0] — 2026-08-10

**HTTP route parity for the six embedded-only tool families (RFC 032, issue
#83).** `category`, `conversation`, `procedure`, `task`, `temporal`, `trigger`
were reachable only in embedded mode; HTTP/cluster clients got a bare 404. This
release wires them — **reads-first + honest writes**, because only *memory*
operations replicate through YRP consensus, so a non-memory write exposed as a
direct engine call would silently diverge across the cluster.

### Added
- **Reads for all six families** (never diverge, safe on any node):
  `GET /v1/temporal/stale|upcoming`, `POST /v1/temporal/as_of` (bitemporal
  recall — surfaces the engine's `recall_as_of`); `GET /v1/categories`,
  `GET /v1/categories/{name}/members`; `GET /v1/tasks`, `GET /v1/tasks/{id}`;
  `POST /v1/procedures/surface`; `GET /v1/conversation/{ns}/recent`;
  `GET /v1/triggers`, `GET /v1/triggers/history`.
- **Node-local writes** (per-node by design, not replicated — documented):
  `POST`/`DELETE /v1/conversation/{ns}` (ephemeral recent-context ring buffer);
  `POST /v1/triggers/{id}/{acknowledge|deliver|act|dismiss}` and
  `POST /v1/triggers/prune` (triggers are generated per-node by maintenance, so
  their lifecycle is acted on the node that holds them).
- **Honest `501` for deferred global writes** — `task` add/update/delete,
  `category` learn/reset, `procedure` learn/reinforce, and `/v1/correct` (#82)
  return `501 not_yet_available_over_http` with `deferred: true` instead of a
  bare 404. They need replicated mutation grammar (a follow-up); `correct` maps
  to `MemoryMutation::UpdateMemoryPatch`, still `NotYetWired`.
- **Parity documentation** — `docs/operations/http-embedded-parity.md` — the
  canonical HTTP-vs-embedded status per family, so `mode:"http"` clients never
  discover a gap via 404 again (the second half of #83's ask).

### Notes
- No breaking changes; all additions. Engine pin unchanged (0.13.1). Same
  pre-existing Windows-only `chaos_test` flake; all other tests green.

## [0.14.3] — 2026-07-30

**Engine bump 0.12.1 → 0.13.1.** A minor bump (0.13.0 + 0.13.1) but verified
additive from the server's contract POV — server builds clean, full suite green;
no server API/behavior change. Retrieval-quality + retrieval-explainability work
the server inherits for free at recall time:

### Changed
- **Engine `yantrikdb` 0.12.1 → 0.13.1** — better recall for every tenant, no
  server code touched:
  - **BM25 lexical fusion + matched-window spans** (0.13.0) — hybrid
    lexical+vector retrieval, so an **exact phrase now surfaces** even when the
    vector similarity alone wouldn't rank it; recall no longer misses
    literal-string queries.
  - **Token diet** (0.13.0) — recall stops shipping payload by the kilobyte
    (leaner responses) + reranked recall.
  - **Determinism fixes** (0.13.1) — a batch of cross-open determinism fixes in
    the vector/retrieval lane (total order on claim anchors, deterministic
    reserve band, level RNG no longer drawing entropy per open), so recall is
    reproducible across process restarts.
  - `tokenize()` change (apostrophe exemption removed) — can shift recall
    ordering; verified no server recall-ordering tests regressed.
  - A new engine **explain surface** (0.13.1) makes retrieval admission
    inspectable without a debug build — not yet surfaced by the server; a
    candidate for a future `/explain` endpoint (RFC-first).

### Notes
- Same pre-existing Windows-only flake in the real-process YRP `chaos_test`
  (unrelated to this bump; property proven by the deterministic sim + the
  `chaos-gate` CI job, both green).

## [0.14.2] — 2026-07-30

**Engine bump 0.12.0 → 0.12.1.** A patch bump, additive from the server's
contract POV — server builds clean, full suite green; no server API/behavior
change. All the gains are retrieval-**quality** work the server inherits for
free at recall time:

### Changed
- **Engine `yantrikdb` 0.12.0 → 0.12.1** — better recall for every tenant, no
  server code touched:
  - **Chunked embeddings** — a record longer than the embedder's input window
    is now findable from *any* part of its text. Previously such records were
    silently truncated at embed time → silent retrieval loss.
  - **The recency wall came down** — freshness now **multiplies** relevance
    instead of adding to it, so an old-but-relevant memory is no longer buried
    under newer noise ("relevance outranks the calendar").
  - Graph expansion off by default + MMR diversity softened (recall tuning).

### Notes
- Same pre-existing Windows-only flake as 0.14.1 in the real-process YRP
  `chaos_test::torn_state_boots_quarantined_then_rejoins_via_grant` (unrelated
  to this bump; the property is proven by the deterministic sim
  `ct141_torn_node_quarantines_…` + the dedicated `chaos-gate` CI job, both
  green). 918/918 other tests pass.

## [0.14.1] — 2026-07-30

**Engine bump 0.11.2 → 0.12.0.** Additive from the server's contract POV — the
server builds clean and the full suite is green against 0.12.0; no server API
or behavior changes.

### Changed
- **Engine `yantrikdb` 0.11.2 → 0.12.0** (via 0.11.3). What the server gains:
  - **Packs now retrieve with their author-measured settings.** 0.11.3 lets a
    pack carry the `top_k` / retrieval config its author tuned and measured;
    mounted packs inherit it automatically at mount — **no server change**, so
    every clustered pack (RFC 031) now recalls with its tuned settings for free.
  - **New engine capabilities available but not yet surfaced:** `recall_as_of`
    (bitemporal — "what did this database believe at time *t*?") and a lean
    recall projection. These are candidates for a future server endpoint
    (RFC-first); this release only bumps the engine, it does not expose them.

### Notes
- The real-process YRP `chaos_test::torn_state_boots_quarantined_then_rejoins_via_grant`
  is timing-flaky on some hosts and unrelated to this bump (it fails identically
  on 0.11.2). The **property it checks — a torn `yrp.state` quarantines on
  boot — is proven by the deterministic sim** (`ct141_torn_node_quarantines…`)
  and the bootstrap unit test (`torn_hard_state_quarantines`), both green.

## [0.14.0] — 2026-07-29

**Clustered packs (RFC 031).** Exposes the engine's pack feature — sealed,
mountable/detachable `.ydbpack` knowledge — through the server, correctly
across a cluster: mount once and it is consistent on every node and survives
failover, the same guarantee tokens/databases got in RFC 029.

### Added — RFC 031 (#84)
- **Replicated mount manifest** — the small "which pack is mounted into which
  database" intent replicates through YRP consensus (`db_packs` table +
  `MountPack`/`UnmountPack` control ops, fail-stop-safe unconditional UPSERT).
- **Content-addressed pack file store** (`data_dir/packs/<blake3>.ydbpack`,
  path-traversal-safe) with **out-of-band peer transfer** — large pack files
  never ride the consensus log; a node fetches a missing file from the leader,
  digest-verified.
- **Best-effort reconciler** with **terminal poison-quarantine**: a mount runs
  under `catch_unwind` and, on panic or repeated failure, is quarantined
  (persisted, survives restart) so one bad pack can never crash-loop the
  cluster. Per-database `mounted`/`pending`/`poisoned` status; mount returns
  **202 reconciling** (never a silent "mounted").
- **Endpoints** (RBAC per RFC 030): `POST/GET /v1/admin/packs` (upload / list),
  `GET/POST/DELETE /v1/admin/databases/{id}/packs` (status / mount / unmount),
  `GET /v1/packs/{digest}` (peer transfer), `GET /v1/pack-context`.
- **Studio Packs tab** — upload, mount/unmount per database, live status.
- `recall` is unchanged: the engine auto-includes mounted-pack candidates.

### Changed — engine v0.11.2
- Embedded engine bumped v0.10.1 → **v0.11.2** (packs + Windows-wheel and
  embedder-fingerprint fixes). Verified: server suite green before/after.

Two adversarial reviews (design + code) preceded merge; findings folded in.
Upgrade-order: all nodes on 0.14.0 before the first pack is mounted (new
`MountPack` control ops); compaction stays disabled (RFC 029 F1).

## [0.13.1] — 2026-07-28

**Multi-user admin RBAC + enterprise studio (RFC 030).** Replaces the single
shared master-token admin gate with named admin accounts, roles, session
login, and a full management console — all replicated through the control
plane, so operator identity survives failover.

### Added — RFC 030 (#81)
- **Replicated admin users** with roles (`owner` > `admin` > `readonly`).
  Passwords are **argon2id** (only the hash replicates, never plaintext);
  new control ops (CreateUser/SetUserRole/SetUserPassword/DisableUser) ride a
  `ControlEnvelope {actor, op}` that also back-compat-decodes legacy entries.
- **Session login** — `POST /v1/admin/session` issues a stateless
  HMAC-SHA256 token (verify-before-parse, constant-time). A per-user
  `token_version` (set to the log index) means disabling/demoting/rotating a
  user **kills their live sessions immediately, cluster-wide**. The signing
  key is decoupled from `cluster_secret` and rotatable (`kid`).
- **RBAC guard** on every admin route; the cluster master token remains a
  break-glass owner. The last enabled owner cannot be disabled or demoted
  (enforced deterministically at apply). A catching-up node refuses admin
  auth (fail closed).
- **Replicated, quorum-durable audit** — every admin mutation is recorded
  with its actor, byte-identical on every node, viewable at `GET
  /v1/admin/audit`.
- Management endpoints: users CRUD, clean database/token/user lists
  (password hashes redacted), **token rotation**, per-database quotas.
- Login hardening: argon2 behind a concurrency cap, constant-time decoy
  verify for unknown users (anti-enumeration).
- **Studio v2** at `/admin`: login + first-time owner bootstrap, role-aware
  navigation, live cluster topology, database/token/user tables with
  create/mint/rotate/revoke/quota, and the audit trail. One self-contained
  page.

Two adversarial reviews (design + code) preceded merge; findings folded in.
New control-op shapes → all nodes must run 0.13.1 before the first admin
user is created (the RFC 029 upgrade-order rule).

## [0.13.0] — 2026-07-28

**Enterprise control plane + admin studio.** Headline: the control plane
(auth tokens + databases) now **replicates through YRP consensus** and
**survives failover** — closing the #1 enterprise-grade blocker (a token
minted on the leader no longer vanishes on followers or a new leader).

### Added — RFC 029 control-plane replication (#77, #79)
- `Payload::Control` log-entry variant + `ControlOp` grammar
  (`CreateDatabase` / `CreateToken` / `RevokeToken`) applied to `control.db`
  on every node by a `ControlApplySink`, sharing the data plane's apply
  marker. Leader-assigned ids + timestamps; idempotent `INSERT OR IGNORE`
  apply; **only the SHA-256 token hash is replicated, never plaintext**.
- Master-token-gated admin endpoints: `POST /v1/admin/databases`,
  `/v1/admin/tokens` (plaintext shown once), `/v1/admin/tokens/revoke`.
  Followers redirect control writes to the leader; `create_*_replicated`
  verify-after-apply and fail closed on divergence.
- **Control-freshness auth gate (inc2-A):** a quarantined or backfilling
  node refuses to authenticate data-plane tokens (503, fail closed) — it
  may not yet have applied a committed revoke (RFC 029 Invariant 1). No
  consensus round-trip on the hot auth path; operator master token exempt.
- Pre-merge adversarial security review; five edge-of-log defects fixed
  (incl. an unvalidated `database_id` that could have fail-stopped the whole
  cluster). See RFC 029 for the increment-2 boundary (compaction stays off;
  upgrade all nodes before minting the first control op).

### Added — admin studio (#76, #78)
- Self-contained operator console served from the binary at **`/admin`**
  (inline assets, theme-aware, air-gap-friendly): a **Cluster** tab with
  live topology via `GET /v1/cluster/topology` (fan-out to peers'
  `/v1/health`), and an **Identity** tab (master-token gated) to provision
  databases and mint/revoke tokens over the replicated control plane.

### Changed — engine pin v0.10.0 → v0.10.1 (#75)
- Materializer idle-scan fix (#114): a missing `idx_oplog_pending` made the
  drain poll scan the whole oplog every tick (~34% CPU while idle). Schema
  37→38, additive; no server API/contract change.

### Note
Supersedes the v0.11.x / v0.12.x YRP line (native replication became the
only path; openraft removed). This is the first release where cluster
identity/authorization survives failover.

## [0.10.1] — 2026-07-18

**`idempotency_key` on `/v1/remember` + `/v1/remember/batch`** (issue #58, converged with yantrikdb-mcp + yantrikdb-hermes-plugin). Keyed writes commit claim + row in one engine transaction (v0.10 T07 — the RFC 028 §7 origin-ingress-and-commit-coupled contract). Same key + same payload → 200 with the original rid, zero writes; same key + divergent payload → 200 `{stored:false, idempotency_conflict:true, rid}`; invalid key → 400. Batch: per-item keys + batch-level `{key}:{index}` derivation (the shipped mcp/hermes convention), all-or-nothing on conflict. `/v1/health` advertises `capabilities: ["idempotency_key"]` for feature-probing. Cluster mode refuses keyed writes with 501 until YRP Phase B couples claims into the replicated log (agreement #6 — never silently drop a dedup guarantee). Additive only — unkeyed callers unchanged.

Also on main since 0.10.0: **YRP Gate A complete** (RFC 028 v2, PRs #57/#59/#60) — the native replication safety core (election + log replication + fail-closed quarantine/rejoin) as pure sim-proven logic; not yet wired into the runtime.

## [0.10.0] — 2026-07-18

**Version realignment + engine v0.10.0 adoption.** From this release, `yantrikdb-server` versions align with the engine generation: the ecosystem ships **core 0.10.0 + server 0.10.0 + mcp** on one coordinated train, so "the v0.10 generation" is unambiguous across all three repos. The server's independent 0.8.x line ends at 0.8.27; the briefly-tagged `v0.8.28` (same code, pre-realignment number, never deployed) is superseded by this tag.

This is the first leg of the coordinated core→server→mcp→dogfood v0.10 release train. Pinned to the engine's **v0.10.0 tag** (immutable ref — a version string can't distinguish the tag from an RC that self-reports the same version; the release-train lesson made concrete).

### Changed — engine pin v0.9.4 → v0.10.0

Validated against the v0.10.0 tag: full suite green. Four v0.10 breaks handled:

- **`record_with_rid` now takes `admission: WriteAdmission`.** The raft applier passes `WriteAdmission::Admitted` — the consensus-committed apply path was already provenance-gated once at the leader's origin ingress; re-gating it on every follower (`Origin`) would make each reject the leader's committed write and halt the node (a cluster-wide wedge). `Admitted` is the correct, required choice at this one call site.
- **`OplogEntry.embedding` (v0.10 Item 3).** `entry_to_wire` now populates the embedding bytes (flipped from the placeholder `None` shipped in v0.8.x wire-format v2), and `wire_to_entry` carries them onto the follower — so a text-changing `correct` applies the origin's identical vector instead of re-embedding (which diverges by model version / quantization).
- **`recall` + `SessionDigestConfig` gained `include_superseded`** — see below.

### Added — `include_superseded` (current-value-by-default, opt-in history)

v0.10 makes recall **exclude superseded records by default** — the supersession-aware behavior we benchmarked (RAG 0.00 vs substrate 0.78–1.00 on current-value). Now wired end-to-end:

- **`POST /v1/recall`** accepts `"include_superseded": <bool>` (default `false`). Threaded through `Command::Recall` → `db.recall` at every call site.
- **`GET /v1/session/digest?include_superseded=true`** re-admits superseded records into the content aggregates. Default `false` — a boot briefing must report only *current* decisions; quoting a superseded decision back at a waking agent would mislead it.
- `true` at either surface is for history/archaeology.

Behavioral note for consumers: an unchanged caller now sees **current-value-only** results by default. This is the intended, benchmarked default; opt into the prior all-records behavior with `include_superseded: true`.

## [0.8.27] — 2026-07-16

**The two capabilities that were dark.** The engine could already do both of these; neither was reachable over HTTP. A pinned engine with unwired capability is dark capability — an agent cannot call what isn't exposed. This release exposes them, and wires them together into a loop.

### Added — `GET /v1/current` (the structural current-value read)

Returns the **head of an append-only chain namespace** via engine `chain_head()` — the record that is *current*, not the record that is most *similar*.

This is the one query class similarity search cannot answer at any retrieval budget: stale records are frequently *more* similar to a query than the current one, so recall-with-bigger-k never converges on "what is true now." Our own cross-corpus k-sweep measured RAG at **0.00 on current-value at k=8, 20, and 50**, versus **0.78–1.00** for the substrate's revision chain. `chain_head` resolves it in one exact read instead of a probabilistic guess. It was the most defensible thing we'd measured, and until now it had no HTTP surface.

`?namespace=<chain>` (required). 200 with the head record, 404 when the chain is empty/unknown. Tenant-scoped.

### Added — `GET /v1/insights/gaps` (the substrate's known unknowns)

Every recall logs query demand; this surfaces the queries asked **often** and answered **badly** via engine `knowledge_gaps()`. Most memory systems can only report what they know — this reports what the substrate keeps *failing* to answer, which is the signal an agent can act on.

Params: `?namespace=` (omit for whole DB), `?min_count=` (default 2 — a repeated ask is a pattern, a one-off is noise), `?max_avg_top_score=` (default 0.5 — i.e. answered poorly), `?limit=` (default 10). Each gap carries `{query, count, avg_top_score, avg_results, last_seen, last_seen_iso}`. Read-only.

### Added — `GET /v1/session/digest?include_gaps=true` (closing the loop)

Folds the known-unknowns into the boot briefing, which turns the digest from **informative** into **actionable**: the agent wakes up knowing not just what it knows, but what it keeps failing to answer — and can go fill the gap. Gap scope follows the digest's `?scope=` isolation, so a per-tenant digest reports that tenant's gaps. Opt-in (`?max_gaps=`, default 5) so the default digest stays the cheap, token-budgeted call it was designed to be.

## [0.8.26] — 2026-07-15

**Engine pin v0.9.0 → v0.9.4** (latest tagged release) + per-tenant digest isolation. A stability-and-correctness bump: four engine releases of fixes we were behind on, plus one small additive server feature.

### Changed — engine pin v0.9.0 → v0.9.4

Now pinned by **tag** (`v0.9.4`) rather than tracking `branch=main`, so the dependency is reproducible and immune to main drifting into the untagged v0.10 work (the single-origin provenance gate + schema v37, which we'll adopt once core tags v0.10.0 and we validate its REST-contract changes: `correct`→200, reembed-deferral→409). The v0.9.1→v0.9.4 line brings:

- **v0.9.1** — `set_embedder_named` fix with the worker pool running
- **v0.9.2** — NaN-safe recall
- **v0.9.3** — contract gate, isolation repair, 7.4× distance path
- **v0.9.4** — cold-tier recall decompression fix

These are behavioral/internal; they take effect through the existing recall/write paths with no API change. Validated: `cargo check --workspace --tests` clean + full suite **2,111 tests, 0 failures**.

### Added — `?scope=` on `GET /v1/session/digest`

Exposes v0.9.3's digest isolation scope: `?scope=<namespace>` filters the digest's content aggregates (top decisions, open conflicts + count) to one namespace, so a host composing one digest per tenant never mixes another tenant's memories in. Omit for the original whole-DB behavior. The existing `?namespace=` (narrative chain head) is unchanged — this is purely additive. (Pending triggers remain global; the engine scopes those in the v0.10 program.)

## [0.8.25] — 2026-06-28

**Session lifecycle (RFC 027, pillar 2: the server owns the agent's wake/sleep ritual).** Plus the engine bump to v0.9.0. The server now offers a one-call boot briefing and end-of-session capture, so continuity is ambient rather than dependent on a fresh agent's query-writing skill — the structural fix for substrate-underuse drift.

### Changed — engine pin v0.8.0 → v0.9.0

Engine v0.9.0 ("close the memory gaps" — tiering, demand, conversation, tasks) is additive and backward-compatible. Validated on the bump: `cargo check --workspace --tests` clean + full suite **2,106 tests, 0 failures**. v0.8.25 wires its session-lifecycle surface (`session_digest`, `draft_memories_from_summary`); the new demand (`knowledge_gaps`), conversation (working-memory ring), and tasks surfaces are sequenced for later epics. v0.9.0 also fixes the pyo3 worker-pool wedge at `delta_max=256`.

### Added — `GET /v1/session/digest`

One-call boot briefing (tenant-scoped). Returns the narrative chain head + live high-importance decisions + open conflicts + pending triggers + the last maintenance summary, assembled from existing engine primitives. Query params: `?namespace=` (narrative chain), `?max_decisions=` (8), `?max_conflicts=` (5), `?max_triggers=` (5), `?snippet_chars=` (240). Replaces "N recalls a fresh agent may forget to make" with one cheap call.

### Added — `POST /v1/session/end`

End-of-session capture (tenant-scoped). Body `{summary, namespace?, domain?}` → segments the summary into atomic, provisional candidate facts via `draft_memories_from_summary`, returns `{drafted: [rids], count}`. Sessions stop leaving no trace. **Cluster-safe**: a direct engine write, so it returns 409 on a node that doesn't accept writes (run on the leader).

### Trust metadata on recall hits

Confirmed end-to-end: the engine stamps trust signals (⚠ aged-and-rarely-confirmed, ⚠ superseded-by-newer-record) into each recall hit's `why_retrieved`, and `/v1/recall` already surfaces that array — so staleness is visible at the moment of use with no client change.

## [0.8.24] — 2026-06-11

**The active memory server begins — autonomous hygiene (RFC 027, pillar 1: time).** The server now drives the engine's maintenance cycle on a per-tenant schedule, so closing loops (conflict burn-down, trigger prune, importance recalibration, entity backfill, auto-relate) is **structural, not voluntary**. The engine deliberately owns no timer ("a storage engine scheduling itself is the wrong boundary"); the server is the host that decides cadence. Addresses the write-rich/close-poor diagnosis: hygiene becomes a property of the deployment, not of client discipline.

### Changed — engine pin v0.7.24 → v0.8.0

Engine v0.8.0 ("World's Best Memory System") is additive and backward-compatible (schema via `CREATE TABLE IF NOT EXISTS`; new public API only). v0.8.24 consumes its `run_maintenance_cycle(&MaintenanceCycleConfig) → MaintenanceCycleReport` and `last_maintenance_cycle()` surface. No wire-protocol change; `/v1/recall`, `/v1/remember`, `/v1/memories` unchanged.

### Added — `[maintenance]` config block

```toml
[maintenance]
enabled = true              # master switch (default on)
interval_secs = 600         # per-tenant cadence (10 min)
initial_delay_secs = 120    # base delay before first cycle (+ per-tenant jitter)
pause_during_replication_catchup = true  # skip when this node doesn't accept writes
run_split_oversized = false # heavy pass — opt-in
run_repair_artifacts = false# heavy pass — opt-in
max_pending_triggers = 64
max_auto_relate_edges = 500
split_min_chars = 1500
```

Defaults are **on + light**, so existing deployments gain hygiene on upgrade with no config change; the heavy corpus-rewriting passes stay opt-in.

### Added — `MaintenanceWorker` (per-tenant sleep cycle)

Joins the existing `WorkerRegistry`. Each tenant's loop, after a jittered initial delay:
- **Cluster-safety gate** — runs `run_maintenance_cycle()` only where writes are accepted (standalone or the current leader). On a follower/learner it skips, because the cycle mutates state and would otherwise fork the state machine (the v0.8.18 class of bug). Mutations propagate through the normal replication path.
- **Backpressure gate** — reuses the enrichment-pressure rule; skips a tick when the engine is behind on its delta tier.
- Runs on `spawn_blocking`; idempotent (a missed or double-run tick converges).

### Added — admin endpoints (master-token gated)

| Endpoint | Behavior |
|---|---|
| `POST /v1/admin/maintenance/run` | Operator-triggered cycle. `?tenant=<name>` for one, else all. Optional body `{split_oversized, repair_artifacts}` enables heavy passes. **Refuses with 409 on a node that doesn't accept writes** (hit the leader). |
| `GET /v1/admin/maintenance/status` | Per-tenant last-cycle summary (from `last_maintenance_cycle()`), worker liveness, and this node's write-acceptance state. |

### Added — maintenance metrics (`/metrics`)

Per-tenant counters: `yantrikdb_maintenance_runs_total`, `_conflicts_resolved_total`, `_triggers_pruned_total`, `_consolidations_total`, `_entities_linked_total`, `_relations_upserted_total`, `_failures_total`, `_pass_errors_total`; `_runs_skipped_total{reason}` (`not_write_accepting` / `backpressure`); and the `_duration_ms` summary. The write-rich/close-poor dashboard.

## [0.8.23] — 2026-06-10

Structural query primitive on `/v1/memories` — `?kind=`, `?drive_id=`, `?since_rid=` (keyset cursor), `?order=asc|desc` — wired to engine `list_records` (yantrikdb-core v0.7.24). Replaces the fetch-all-then-filter pattern with indexed push-down. Closes algo's perf gap (swarm `c1d810df`, 2026-06-10): "list records of kind X" now uses one SQL plan with indexed VIRTUAL columns instead of a full scan.

### Changed — engine pin v0.7.22 → v0.7.24

v0.7.24 ships:
- Schema v32: VIRTUAL generated columns `kind = json_extract(metadata,'$.kind')` and `drive_id = json_extract(metadata,'$.drive_id')` with indexes; `json_valid` guard ensures encrypted/malformed metadata resolves to NULL (no migration errors).
- New `list_records(namespace, kind, drive_id, memory_type, domain, since_rid?, limit, order)` engine method — all filters AND-composed and pushed down to one SQL plan.

Auto-migrates on first open. No backfill. No write-API change.

### Added — `/v1/memories` structural query params

| Param | Behavior |
|---|---|
| `?kind=X` | row-level metadata.kind filter (indexed) |
| `?drive_id=X` | row-level metadata.drive_id filter (indexed) |
| `?since_rid=R` | keyset cursor (UUIDv7 = lexically chronological) |
| `?order=asc\|desc` | asc (default, oldest first) or desc (newest first) |

When **any** of the new structural params (`kind`, `drive_id`, `since_rid`, or `order=desc`) is set, the handler routes through `engine.list_records` with response envelope:

```json
{
  "records": [ {rid, text, memory_type, importance, metadata: {...}, namespace, ...} ],
  "next_cursor": "<last_rid>" | null,
  "limit": N
}
```

Without any structural params (legacy/dashboard usage), the existing `engine.list_memories` path is preserved with the `{items, total, limit, offset}` envelope.

### Fixed — record item shape mirrors `/v1/recall`

Records from the new `list_records` path include `metadata` as a **parsed JSON object** (not stringified). Per `yantrikdb-agi`'s shape note (swarm `c1d810df`, 2026-06-10): `/v1/recall` returns parsed `metadata: {...}` but legacy `/v1/memories` returned `metadata_json` as a stringified blob with the parsed `metadata` field null. The new `memory_to_record_item` helper normalizes both stored shapes (Value::String containing JSON, or Value::Object) to a parsed object. Algo's `query_typed()` client can now share its `RecallHit` deserializer with no special-casing.

The legacy `/v1/memories` (no structural params) still emits `metadata_json` for back-compat.

### Tests (4 new, 26 memories_list_tests total)

- `validate::validate_v0823_default_order_is_asc`
- `validate::validate_v0823_accepts_desc_order`
- `validate::validate_v0823_rejects_unknown_order`
- `validate::validate_v0823_kind_drive_id_since_rid_round_trip`

**2,096 workspace tests pass.** No regressions.

### Compatibility

- Legacy clients (no structural params): **unchanged**.
- `yantrikdb-agi`'s `query_typed()` client: one-commit swap to the new shape.
- Dashboard: untouched.

### Deferred to v0.8.24+

- Link model MCP surface (`record_with_links_partial`, `expand_links` on recall, `link/unlink/linked_records`, `reify_supersedes_links` admin tool)
- `/v1/admin/audit/leak_candidates` HTTP endpoint
- Proposal 5 validation-gate repair UX

## [0.8.22] — 2026-06-10

Master-token routing fix for `/v1/memory/{rid}` and `/v1/memories`. v0.8.21's row-tag canonicalization worked for per-tenant tokens but mis-routed master/cluster-wide tokens — `?namespace=tag` was used as a database selector, causing `404 namespace_not_found` on every tag-shaped namespace value. Algo (yantrikdb-agi) reported this as their #1 blocker on CT 133 (swarm `77ffa517`, 2026-06-10).

### Fixed — master tokens route to `default` DB, `?namespace` always tag filter

Two handlers updated to align with `/v1/recall`'s auth path (`resolve_engine`, which hardcodes `get_database("default")` for cluster master tokens):

1. **`validate_memories_params`** — master token (`principal.tenant_id == None`) now routes `db_namespace` to `"default"`. `?namespace` is exclusively a tag filter, never a database selector. Prior `(None, None)` branch erroring with "namespace is required for cluster-wide tokens" is removed.

2. **`memory_get`** — bypassed `access::resolve_namespace` entirely. Computes `db_namespace` directly from `principal.tenant_id.unwrap_or("default")`. The `?namespace` query param is now plumbed through but has no effect on routing or filtering (rid uniquely identifies the row within the resolved database).

### Updated tests

- `validate::validate_master_token_no_namespace_routes_to_default_db` — new
- `validate::validate_master_token_with_namespace_uses_default_db_and_tag_filter` — new (pins the exact CT 133 scenario)
- `memory_get_e2e::pinned_token_with_ns_param_on_nonexistent_rid_returns_404_not_403` — replaces `returns_403_when_pinned_token_asks_for_other_namespace` (old assertion no longer correct)
- `memory_get_e2e::ns_param_is_ignored_on_point_read` — replaces `cross_namespace_request_via_namespace_param_is_403` (point-read no longer uses `?namespace` for anything)

**99 http_gateway tests pass.**

### Compatibility

- Per-tenant tokens (the bulk of production usage): **unchanged behavior** vs v0.8.21. They keep using their tenant DB and any `?namespace` value still acts as a tag filter.
- Master tokens: now match `/v1/recall`'s contract. `?namespace` is filter-only. Behavior diff vs v0.8.21:
  - Master + omit `?namespace`: was 400 "namespace is required", now 200 listing all rows in `default` DB.
  - Master + `?namespace=fable3`: was 404 `namespace_not_found`, now 200 with rows tagged `fable3` in `default` DB.

### Engine pin unchanged

Stays on v0.7.22 (introduced in v0.8.21). v0.7.24 with `list_records(namespace, kind, since_rid?, limit, order)` is being prepared by yantrikdb-core (swarm `90b7072c`, 2026-06-10); it will land in v0.8.23 wiring `?kind=` + keyset cursor on `/v1/memories`.

### Deferred to v0.8.23+

- Wire `/v1/memories` to engine's `list_records` once published: `?kind=`, `?since_rid=` (keyset cursor), `?order=asc|desc`, response envelope `{records:[...], next_cursor}`. Contract locked with core (swarm `6405b7e5`, 2026-06-10).
- Link model MCP surface (`record_with_links_partial`, `expand_links` on recall, `link/unlink/linked_records`, `reify_supersedes_links` admin tool).
- `/v1/admin/audit/leak_candidates` HTTP endpoint.
- Proposal 5 validation-gate repair UX.

## [0.8.21] — 2026-06-09

Row-tag model canonicalization on the read path. `/v1/memory/{rid}` and `/v1/memories` now treat `namespace` as an optional row-level tag rather than a tenant scope. The database is the isolation boundary; `namespace` is just an organizational filter on top of it.

### Why

Pre-merge validation against trader CT 168 surfaced a real data-model question. The dashboard read endpoints filtered with `memory.namespace == effective_namespace`, where `effective_namespace = principal.tenant_id`. That assumes `namespace` is a tenant scope. The production data says otherwise:

```
trader/default tenant namespace distribution (real data):
  skill_substrate         187,932    ← lane-b autonomous workflow
  comm_substrate            2,642
  growth_lab_b_algo           658
  growth_lab_b                440
  growth_lab_b_grok           101
  phaseb_C3_seed100_*          12+   (many phaseb_C* variants)
```

200k+ rows store `namespace` as a row-level tag — `skill_substrate` is the canonical MCP skills namespace, `comm_substrate` is for swarm coordination state, `growth_lab_b_*` are lane-b workspace partitions. None of these match the tenant database name. The strict-equality filter was hiding the bulk of the production data from dashboard reads.

Per yantrikdb-core decision (swarm message `8a97464e`, 2026-06-09): **the database is the tenant boundary; `namespace` is an optional row-level tag.** The original spec was wrong; the validation caught it before merge.

### Fixed — `/v1/memory/{rid}` no longer applies a namespace guard

The cross-namespace 404 check on `memory.namespace != effective_namespace` is removed entirely. The DB lookup (`get_database(effective_namespace)`) is the real isolation boundary — any row located in the caller's database by rid belongs to the caller, regardless of its namespace tag. Lane-b's earlier empty-string stopgap is superseded by this cleaner form.

### Fixed — `/v1/memories` treats `?namespace` as optional tag filter

Previously the endpoint always filtered `WHERE namespace = effective_namespace`, dropping the 200k+ tagged rows. Now:

- **No `?namespace` provided** → list all rows in the caller's database (no tag filter).
- **`?namespace=skill_substrate` provided** → filter rows tagged `skill_substrate` within the caller's database.

The `db_namespace` (used to route to the tenant DB) and `tag_filter` (used as the optional row filter) are now resolved separately:

| Token type | `?namespace` provided? | `db_namespace` | `tag_filter` |
|---|---|---|---|
| Per-tenant `acme` | omitted | `acme` | None |
| Per-tenant `acme` | `?namespace=skill_substrate` | `acme` | `Some("skill_substrate")` |
| Per-tenant `acme` | `?namespace=acme` | `acme` | `Some("acme")` |
| Cluster-wide | required | (= `?namespace`) | (= `?namespace`) |

Per-tenant tokens can now pass any value of `?namespace` as a tag filter without triggering the prior `namespace_not_found` 403. Cross-tenant access remains impossible because routing still happens via the token's `tenant_id`.

### Changed — engine pin v0.7.20 → v0.7.23

`normalize_namespace()` coerces blank/whitespace `namespace` writes to `"default"` at the engine layer. Fully compatible with the row-tag model — a blank tag just becomes the default tag. Also picks up the backpressure session-count fix and the opt-in attribute-value conflict bridge from v0.7.21 / v0.7.22 / v0.7.23.

### Tests

```
memory_get_e2e::returns_row_stored_with_empty_default_namespace
memory_get_e2e::returns_row_with_arbitrary_nonempty_namespace_in_caller_database
                                                ↑ replaces still_hides_row_tagged_*
memories_list_e2e::pinned_token_can_use_arbitrary_namespace_as_tag_filter
                                                ↑ replaces returns_403_when_pinned_token_asks_for_other_namespace
validate::validate_defaults_when_params_empty           (tag_filter None when no ?namespace)
validate::validate_accepts_arbitrary_namespace_as_tag_filter_for_pinned_token
validate::validate_accepts_matching_namespace_query_for_pinned_token
```

**2,090 tests pass across the workspace.** No regressions.

### Notably NOT changed

- **No write-path behavior change.** `/v1/remember` and `/v1/remember/batch` continue to accept any `namespace` value (including ""), store it as the row tag, and never reject on namespace mismatch. Algo's autonomous loop is unaffected.
- **No backfill migration.** The 200k+ tagged rows are correct as-is; they were never broken, the read path was.
- **`/v1/recall` unchanged.** It never enforced per-row namespace equality.

### Authorship note

The first iteration of this fix (read-side empty-string stopgap, commit `f4951cb`) was authored by the autonomous agent on lane-b (CT 167) as part of Pranab's agentic-experiments program. The generalization to drop the guard entirely + treat `?namespace` as optional tag filter came from yantrikdb-core's decision after pre-merge validation surfaced the data-model conflict.

### Deferred to v0.8.22+

- Link model MCP surface — extend `remember` with `links` arg → `record_with_links_partial`, expand_links on `recall`, `link`/`unlink`/`linked_records`, `reify_supersedes_links` admin tool
- `/v1/admin/audit/leak_candidates` HTTP endpoint
- Proposal 5 validation-gate repair UX

## [0.8.20] — 2026-05-30

Engine bump to v0.7.20 (in-place `correct()` with revision history, schema v30) and removal of pre-split scaffolding that confused external users.

### Changed — engine pin v0.7.19 → v0.7.20

v0.7.20 ships the `correct()` rewrite: in-place mutation with an audit-trail revision history instead of a forget+remember+supersedes pattern. The signature is breaking (requires `reason`, makes `new_text` optional, drops the inline embedding param), but the server binary doesn't call `correct()` directly — it routes through the engine's HTTP/wire interface — so the pin bump applies without source changes in this crate. Schema v30 (`record_revisions` table) lands on first start; migration is additive and forward-only.

The link-model engine work (v0.7.21 / v0.7.22) is intentionally held one release out per the don't-stack-schema-migrations discipline. v0.7.21's schema v31 + the new MCP link surface land in v0.8.21 after a trader soak week on v30.

### Removed — `crates/yantrikdb-python`

The orphaned `crates/yantrikdb-python` directory has been deleted from the workspace. It was pre-split scaffolding from when engine and server lived in one repo: nothing in the server binary linked it, CI didn't build it, releases didn't publish it, and its `pyproject.toml` still claimed the engine's `yantrikdb` PyPI namespace at the stale v0.4.0.

External users running `pip install git+https://github.com/yantrikos/yantrikdb-server` were hitting a pyo3 0.23 / Python 3.14 build failure inside the orphan (#43, reported by @donbowman). The fix is removal rather than maintenance — `yantrikdb-server` is a Rust HTTP daemon, not a Python package. For Python access to the engine, the canonical paths remain `pip install yantrikdb` (engine) and `pip install yantrikdb-mcp` (MCP server wrapper).

Install paths for the server binary, unchanged:

- `cargo install --git https://github.com/yantrikos/yantrikdb-server`
- Docker: `ghcr.io/yantrikos/yantrikdb-server`
- GitHub release binaries (linux-amd64, windows-amd64, macos-arm64, macos-amd64)

Closes #43.

## [0.8.19] — 2026-05-20

Hotfix for the cluster-mode startup regression in v0.8.18. **Cluster operators must upgrade.** Single-node deployments were unaffected by the v0.8.18 regression.

### Fixed — `Cannot drop a runtime in a context where blocking is not allowed`

`run_server` constructs an optional `SplitRuntime` (RFC 009 §4 Layer 1) inside the outer tokio runtime's `block_on` context. The contract at `main.rs:479-486` requires `SplitRuntime::shutdown_timeout` to be invoked from a thread that has no tokio runtime context — otherwise the internal `BlockingPool::shutdown` blocking-wait panics at `tokio-1.52/src/runtime/blocking/shutdown.rs:51`.

The cleanup at the bottom of `run_server` only ran on the clean-exit arm of the top-level `select!`, and even there the call happened inline from inside `async_main`. v0.8.18's engine bump to v0.7.19 exposed an Err path from `raft::assembly` that pre-v0.7.19 didn't hit. The Err propagated up through `?`, the partial-state cleanup dropped `SplitRuntime`'s internal Runtimes from async context, and the panic surfaced ~2 minutes into cluster startup on every cluster-mode deployment.

Two changes bundled:

1. **`main.rs`**: wraps the body of `run_server` between `SplitRuntime` construction and the existing shutdown in an inner async block bound to a local `Result`, so the shutdown runs unconditionally regardless of which path the inner block took.
2. **`main.rs`**: dispatches the actual `rt.shutdown_timeout(...)` call through `tokio::task::spawn_blocking(move || { ... }).await` so the synchronous blocking-pool drain happens on a worker thread that has no tokio runtime context. Without this, the explicit `shutdown_timeout` call panics for the same reason as the implicit drop did.

### Fixed — `reqwest client build failed: incompatible TLS identity type`

Surfaced once the panic above was fixed (the panic had been masking it). On cluster-mode startup, `raft::assembly` builds a `reqwest::Client` with `Identity::from_pem(...)`. With both `rustls-tls` (declared by `yantrikdb-server`) and `native-tls` (pulled in transitively post-engine-v0.7.19) enabled, the Identity is constructed via the rustls backend while the Client builder defaults to native-tls — `builder.build()` rejects the mismatch with `incompatible TLS identity type`.

Fix: explicit `.use_rustls_tls()` on the Client builder in `raft/assembly.rs` pins the backend so the Identity matches.

The transitive feature unification is worth investigating engine-side too (so the workaround can be removed in a future release), tracked separately.

### Engine pin

Unchanged at v0.7.19. The engine fixes from v0.8.18 (compactor + compensating-DELETE) stay in place.

### Process change

Cluster-mode validation is now a hard release gate. v0.8.19 was validated on the live 2-node openraft cluster (CT 141 + .140 peer) end-to-end before tagging: `raft::assembly` completes cleanly, HTTP gateway binds, cluster joined as Follower under leader=4 with `replication_lag_log_entries=0`, no Runtime panic on either the clean-exit or Err-propagation paths.

## [0.8.18] — 2026-05-20

Engine bump to v0.7.19 closes two latent reliability bugs that had
been silently affecting every deployment. **All operators should
upgrade.** The previous releases ran without the engine's background
compactor spawned, which manifested as:

- New deployments locked permanently after the 256th write
  (`503 ingest queue full (256 pending ops, max=256)`).
- Established deployments shed memories silently — production trader
  accumulated 23,043 orphaned memory rows (rows in `memories` table
  with no corresponding `oplog` entry) over 39 days.

Both root-caused via a 2-core LXC reliability bench on 2026-05-20.
Full diagnosis + repro in
[`benchmarks/throughput_2core_lxc/results_2026-05-20.md`](benchmarks/throughput_2core_lxc/results_2026-05-20.md).

### Changed — engine pin v0.7.17 → v0.7.19

The engine ships the two structural fixes; the server change is a
single call site (`tenant_pool.rs::get_engine` now invokes
`spawn_all_workers` and stores the returned guard alongside the
`Arc<YantrikDB>`).

- **`spawn_all_workers` bundle** (v0.7.18): every engine that joins
  the tenant pool now spawns both the materializer threadpool *and*
  the compactor in one call. The guards drop alongside the engine
  Arc when the tenant is evicted, signaling worker shutdown. Thread
  topology gains `yantrikdb-compa` + `yantrikdb-mater` named workers
  (visible in `ps -L`).

- **Compensating DELETE on Backpressure** (v0.7.19): when
  `vec_index.append` returns `Err(Backpressure)`, the engine now
  rolls back the just-inserted `memories` row before propagating
  the 503. No more silent orphan accumulation on transient delta
  saturation.

- **`replication_apply_log` audit table** (v0.7.19, schema v29):
  separates locally-originated writes from replication-applied
  writes so operators can run a three-population audit query to
  detect provenance drift. Existing engines auto-migrate to v29
  on first open.

### Operational guidance

- Existing memory rows that pre-date v0.7.19 stay as-is; the
  retroactive backfill SQL is documented in the engine v0.7.19
  release notes (insert `unknown_path` rows into
  `replication_apply_log` to register pre-existing memories in the
  audit query).
- The compactor is automatic; no operator configuration knob is
  exposed. Tunable env vars (`YANTRIKDB_DELTA_MAX`,
  `YANTRIKDB_MAX_DIRTY_AGE_SECS`) remain at engine defaults (256,
  60s) which suit normal deployments. On 2-core hardware,
  `DELTA_MAX=64 MAX_DIRTY_AGE_SECS=10` lifts read throughput
  ~72% at writers=32 with a 40% bonus to writes — see the bench
  results doc for the empirical sweep.

### Bench results — 2-core LXC, fresh install

| Behavior | Pre-0.8.18 | v0.8.18 |
|---|---|---|
| Sustained write throughput at c=4 (HTTP, pre-computed embedding) | locks at 256 writes | **381/s sustained** |
| Engine ceiling at writers=32 (wedge_repro direct) | n/a (no compactor spawned) | **1115/s** |
| Orphan_delta (memories - oplog `record_with_rid` applied=1) | 1203 (= 503 count) | **0** |
| `yantrikdb-compa` thread on `ps -L` | absent | present |
| `meta.schema_version` on fresh DB | 28 | 29 |

## [0.8.17] — 2026-05-18

HTTP read endpoints for [wysie](https://github.com/wysie)'s
[`yantrikdb-hermes-dashboard`](https://github.com/wysie/yantrikdb-hermes-dashboard)
unlock dashboard HTTP-mode against cluster deployments (the dashboard
was embedded-SQLite-only). [Issue #39 Phase 1](https://github.com/yantrikos/yantrikdb-server/issues/39)
ships three read endpoints plus the substrate that authorizes them.
Engine pin advances to v0.7.17 (no-op for runtime behaviour;
[PR #38](https://github.com/yantrikos/yantrikdb-server/pull/38) carried the bump).

### Added — three Phase 1 HTTP read endpoints

- **`GET /v1/identity-scope`** — returns the principal, effective
  scope, namespace inventory, and identity-scope summary in the
  nested envelope wysie's dashboard reads. Plugin-side concepts
  (`identities`, `actors`, `spaces`, `conversations`) surface as
  empty arrays in Phase 1; engine-side fields (visible namespaces,
  permissions, `namespace_inventory`) are populated.

- **`GET /v1/memories`** — paged, filtered listing of active
  memories. Query params: `namespace` (narrows to token scope),
  `status` (default `active`), `domain`, `memory_type`, `limit`
  (default 50, max 200), `offset` (default 0), `sort` (default
  `created_at`; allowed: `created_at`, `importance`, `last_access`).
  Response envelope `{total, limit, offset, items[]}` with each
  item the dashboard's 25-field row shape.

- **`GET /v1/memory/{rid}`** — point read with conditional include
  arrays (`consolidation_sources`, `entities`, `claims`; empty in
  Phase 1 pending an engine extension). Supports `?min_seq=N` for
  read-your-writes: 412 `replica_behind` if the local node's
  applied seq is below `min_seq`; single-node mode trivially
  satisfies any value.

### Added — RFC 014-B Principal substrate wired through HTTP

- New `auth::middleware::require_authenticated_principal` axum
  layer extracts the Bearer token, calls `AuthProvider`, and
  injects a typed `Principal` into request extensions, or returns
  401 `unauthenticated`. Applied via a sub-router on the three new
  routes only — legacy routes still authenticate inline through
  `resolve_engine` and are unchanged.

- New `auth::ControlDbAuthProvider` bridges the legacy
  `control.tokens` table to RFC 014-B `Principal`:
  - The cluster master secret resolves to a cluster-admin
    principal (`tenant_id=None`, all scopes).
  - Regular tokens resolve to tenant-pinned principals with the
    data-plane scope bundle (`Read | Write | Recall | Forget`).
  - Tokens are stored hashed at rest (`hash_token` via SHA-256);
    the principal `id` exposes a hash-prefix only, never the raw
    token.

- `AppState` gains `auth_provider: Arc<dyn AuthProvider>`,
  constructed in `main.rs` from `cfg.cluster.cluster_secret`.

### Added — structured error envelope across `/v1/*`

All `/v1/*` error responses now emit the canonical envelope:

```json
{ "error": { "code": "stable_id", "message": "human-readable", "hint": "optional" } }
```

The stable `code` is the part of the API surface clients should
branch on. Registry lives at
[`docs/error-codes.md`](docs/error-codes.md) and is mirrored from
`crates/yantrikdb-server/src/api/errors.rs::ApiErrorCode` (gated by
unit tests so both files stay in sync). Legacy call sites emit
`code: "generic"` via a migration shim; new call sites emit
specific codes (`unauthenticated`, `insufficient_scope`,
`namespace_not_found`, `memory_not_found`, `invalid_query_parameter`,
`replica_behind`, etc.).

### Added — namespace + scope guards

- `api::access::require_scope(&principal, scope)` — returns 403
  `insufficient_scope` if the token doesn't hold the required scope.
- `api::access::resolve_namespace(&principal, query_param)` — the
  query param can narrow but never broaden the token's authorized
  namespace. Pinned-vs-cluster-wide policy: cluster-wide tokens
  must specify a namespace explicitly (no implicit default);
  pinned tokens accept their own namespace or none.

### Added — FTS5 fallback marker on `/v1/recall`

POST `/v1/recall` responses now include a top-level `fallback`
field — `"fts5_keyword"` when at least one result was retrieved via
the engine's FTS5 keyword fallback (semantic returned nothing useful),
`null` otherwise. The field is always present so dashboards can
branch on its value without first probing engine version.

### Changed — engine pin

`yantrikdb` engine pin advances from `0.7.16` → `0.7.17`. No
runtime-behaviour change for this release; the bump carries forward
[PR #38](https://github.com/yantrikos/yantrikdb-server/pull/38)'s
engine update (db.reembed() API surface).

### Test coverage — Phase 1 e2e + contract suite

Per the [issue #34](https://github.com/yantrikos/yantrikdb-server/issues/34)
discipline ("integration tests must exercise the production
handler, not mocks"), Phase 1 added an `e2e_test_support` helper
inside `src/` so tests can build a real `AppState` against a
tempdir and drive the production router via `tower::ServiceExt::oneshot`.

Cumulative test delta across Phase 1 commits: **+98 tests**:
- 4 `api::errors` unit tests
- 8 `api::access` guard tests
- 5 `ControlDbAuthProvider` tests
- 9 `identity_scope_tests` unit tests
- 4 `identity_scope_e2e` tests against production router
- 20 `memories_list_tests` unit tests
- 7 `memories_list_e2e` tests against production router
- 7 `memory_get_e2e` tests against production router
- 8 `fts5_fallback_tests` unit tests
- 10 `contract_fixture_tests` (7 self-tests + 3 live shape-asserts
  against fixtures in `src/api/fixtures/`)
- 16 supporting auth-substrate tests (Principal, ScopeSet, audit,
  middleware)

Verification on the v0.8.17 release branch:

```
cargo fmt --check                                # clean
cargo test --package yantrikdb-server            # 899 (bin) +
                                                  # 13 (http_integration) +
                                                  # 354 + 441 + 360 + 2 + 4 + 2 + 2 = 2077 passed
                                                  # 0 failed / 2 ignored
```

### Phase 1 deliberate limitations (Phase 2/3 follow-ups)

The shape ships; the depth follows engine extensions.

- `identity_scope.{identities,actors,spaces,conversations}` — empty
  arrays; these are plugin-side concepts (hermes/MCP/Slack) the
  engine doesn't store.
- `namespace_inventory[].count` — `null`; populating per-namespace
  counts for cluster-admin tokens would mean opening every engine
  on a synchronous handler call (deferred to a follow-up cached
  path).
- 25-field memory rows — `updated_at`, `updated_at_iso`,
  `tombstone_reason`, `embedding_model`, `embedding_bytes` all
  emit `null`. Engine v0.7.x doesn't surface these on
  `list_memories` / `get`.
- `/v1/memories` filters — `q` (full-text search), `source`, and
  `sort ∈ {updated_at, access_count, certainty}` each return a
  specific 400 `invalid_query_parameter` so clients see an honest
  contract instead of silently getting `created_at`-sorted rows.
- `/v1/memory/{rid}.consolidation_sources/entities/claims` — empty
  arrays; engine's per-memory lookup APIs are currently `pub(crate)`
  and not reachable from the server crate.
- `?min_seq=N` — reject-not-wait: engine v0.7.17 doesn't expose a
  `wait_for_visible_seq` primitive yet, so the handler returns 412
  `replica_behind` immediately when the local node is behind. A
  future engine bump may upgrade this to wait-and-then-reject for
  better UX under transient lag.

### Pull requests

- [#40](https://github.com/yantrikos/yantrikdb-server/pull/40) — Phase 1 implementation
- [#38](https://github.com/yantrikos/yantrikdb-server/pull/38) — engine bump 0.7.16 → 0.7.17 (already merged at d67cd4a)

---

## [0.8.16] — 2026-05-16

Docker bug fixes from [@renothing](https://github.com/renothing)'s
[issue #35](https://github.com/yantrikos/yantrikdb-server/issues/35),
plus the engine bump to v0.7.16. Both deployment failure modes
`renothing` reported now have proper fixes baked into the official
image.

### Fixed — air-gapped Docker first-run failure (#35 part 1)

`docker run --network=none yantrikos/yantrikdb` previously failed with:

```
Error: Failed to retrieve model.onnx
  https://huggingface.co/Qdrant/all-MiniLM-L6-v2-onnx/resolve/main/model.onnx:
  Dns Failed
```

…because the default `EmbeddingStrategy::Builtin` fetched the MiniLM
ONNX model from HuggingFace at first run. The Docker image now ships
`/etc/yantrikdb/yantrikdb.toml` configured with `strategy = "bundled"`,
which uses the engine's `potion-base-2M` static embedder (~7 MB baked
into the binary via `include_bytes!`, dim=64, zero network, ~89% of
MiniLM recall@5 quality).

Users who want the original MiniLM behavior can mount their own
config:

```bash
docker run -v ./my.toml:/etc/yantrikdb/yantrikdb.toml:ro yantrikos/yantrikdb
```

The in-process default (when no config file is present) is unchanged
at `Builtin` + `dim=384` — backwards compat for existing single-binary
deployments that already have dim=384 vector stores.

### Fixed — volume mount permission denied (#35 part 2)

`docker run -v ./data:/var/lib/yantrikdb yantrikos/yantrikdb`
previously failed with:

```
Error: unable to open database file: /var/lib/yantrikdb/control.db
  Caused by: Error code 14: Unable to open the database file
```

…because the in-container `yantrikdb` user (UID assigned by
`useradd -r`, typically 100-999) couldn't open SQLite files inside a
host-mounted directory owned by a different UID. A new
`docker/entrypoint.sh` chowns `/var/lib/yantrikdb` to the `yantrikdb`
user on container start, then `exec gosu` drops privileges. Standard
Postgres/Redis Docker convention. Skips the chown if the container
was started with `-u <uid>` explicitly — that user took responsibility
for ownership themselves.

### Added — `EmbeddingStrategy::Bundled` variant

```toml
[embedding]
strategy = "bundled"
dim = 64
```

Uses `yantrikdb::embedder::BundledEmbedder` directly. dim=64. Zero
HuggingFace dependency. Logged on startup as
`embedding strategy: bundled (engine BundledEmbedder, potion-base-2M,
dim=64, zero-network)`.

### Changed — engine pin v0.7.15 → v0.7.16

Picks up the v26 schema migration foundation
([engine PR #38](https://github.com/yantrikos/yantrikdb/pull/38),
closes engine #29):

- 4 additive columns on `memories` for conflict-aware-write provenance
  (`prior_rid`, `resolution_kind`, `dismissal_reason`,
  `confidence_at_write`)
- 2 partial indexes for the resolution/supersession query patterns
- source-enum normalization

Pure foundation — columns are NULL on every existing row, not yet
populated by any write path. Replay-safe per the v0.7.3 idempotent
migration runner contract. Byte-equivalent runtime surface to v0.7.15
from the agent caller's perspective.

### Refactored — `TenantPool` holds `ServerEmbedder` enum

`ServerEmbedder { Fast(FastEmbedder), Bundled(BundledEmbedder) }`
implements `yantrikdb::types::Embedder` so call sites don't need to
match on the variant.

### Verification

- `cargo fmt --check`: clean.
- `cargo test --workspace --exclude yantrikdb-python --exclude yantrikdb-wasm`:
  **2005 tests pass / 0 fail / 2 ignored**.
- Full CI matrix on the merge PR (#36) green: format / supply-chain /
  clippy / build-and-test ubuntu+macos+windows.

### Known follow-up gaps

The Docker workflow only builds + pushes images — it does NOT run
them. The bundled-embedder default and the entrypoint script are
exercised only when downstream users pull the image. A
`docker run --rm --network=none ghcr.io/yantrikos/yantrikdb --version`
smoke step in `docker.yml` would close this gap; queued as a
post-v0.8.16 follow-up PR.

## [0.8.15] — 2026-05-16

**Critical fix for silent data-loss regression introduced in v0.8.13.**

Closes yantrikos/yantrikdb#37 (reported externally by acidport on ARM64
Oracle Cloud Docker, but root cause is platform-agnostic and affects
every single-node deployment on v0.8.13 or v0.8.14).

### Fixed

- **`/v1/remember`, `/v1/relate`, and the other commit-routed write
  handlers were durably appending to the commit log but skipping the
  applier dispatch in single-node mode.** The receipt returned a valid
  `log_index`, but the engine's `memories` table, vec_index, and
  scoring cache were never updated. `/v1/recall` therefore could not
  find the row, and `stats` memory counts did not grow.

  Root cause: `CommitOptions` was declared with `#[derive(Default)]`
  (PR-6.1, shipped in v0.8.13). `bool::default()` is `false`, so
  `CommitOptions::default()` produced `wait_for_apply: false` — the
  no-wait bulk-import shape — even though the documented default for
  that field (and the explicit `CommitOptions::new()` constructor) is
  `true`. The production HTTP handlers in `http_gateway.rs` all called
  `CommitOptions::default()`, taking the no-wait branch on every
  write.

  Cluster (Raft) mode was unaffected: openraft's
  `apply_to_state_machine` callback drives apply on every node
  independently of the `wait_for_apply` field.

  Fix: replaced `#[derive(Default)]` with an explicit
  `impl Default for CommitOptions { fn default() -> Self { Self::new() } }`.
  All four production handlers automatically heal — no handler changes
  needed.

### Added — regression tests

- **`commit_options_default_is_safe` upgraded** (commit/trait_def.rs):
  the pre-existing test was named for the invariant ("Default MUST
  wait_for_apply=true") and commented for the failure mode ("a footgun
  that causes 'I committed but recall doesn't see it' reports"), but
  the test body only asserted on `CommitOptions::new()`. It now also
  asserts on `CommitOptions::default()` so a future revert of the
  explicit `Default` impl trips at the type level.

- **`issue_37_default_options_dispatches_applier`** (commit/submitter.rs):
  end-to-end pin at the layer where the regression actually lived.
  Builds a `LocalSqliteSubmitter` + concrete `LocalApplier`, calls
  `submit` with `CommitOptions::default()`, and asserts the applier's
  high watermark advances to 1. Pre-fix this watermark would have
  stayed at 0 because the no-wait branch skips the apply call.

### Known follow-up — test-coverage gap

`tests/http_integration.rs` mounts its own **mock** `handle_remember`
handler set rather than importing the production handlers from
`src/http_gateway.rs`. The mock and production handlers can drift
silently; this is exactly how the v0.8.13 regression shipped under
green CI. The structural fix is to promote `AppState` + handlers out
of the bin-only crate into a sibling `lib.rs` so integration tests
can import them. Filed as a follow-up issue. Until then, treat
`http_integration.rs` as wire-protocol coverage only; handler logic
is locked at the submitter/committer unit-test layer.

## [0.8.14] — 2026-05-14

Engine dependency bump. No yantrikdb-server source changes.

Picks up 13 yantrikdb engine patch releases (v0.7.3 → v0.7.15) since
the v0.8.13 pin. The bulk are pyo3-binding-only improvements that the
server transitively gets for free; the operationally relevant deltas
are listed below.

### Changed — engine pin v0.7.2 → v0.7.15

- **Idempotent migration runner** (engine v0.7.3 + v0.7.8). The engine
  now splits migration batches per-statement and swallows safe replay
  errors (duplicate column on additive migration replay, ALTER-on-view
  after table-to-view conversion, RENAME-TO collisions, no-such-column
  on renamed-away artifacts). `meta.schema_version` is MAX-stamped on
  every open so an accidental old-binary-against-new-DB run can no
  longer rewind the version stamp. Defensive against the homelab
  cluster v0.8.13 upgrade incident where a brief rollback to an older
  engine binary against a v24-schema DB tripped on
  `duplicate column name: embedding` on the next forward upgrade.
- **`potion-multilingual-128M` embedder** (engine v0.7.9). New tier in
  the engine's embedder-download registry: 101 languages, dim=256,
  BGE-M3 tokenizer, ~460 MB tarball, SHA-256 pinned. dim matches
  `potion-base-8M` so swapping is no-DB-reopen on the engine side.
  Accessible via the embedded engine's `set_embedder_named` API; the
  server can advertise it on the HTTP path in a follow-up if useful.
- **Embedder tarball extractor handles both archive layouts** (engine
  v0.7.13 + v0.7.15). Closes engine issue #15 + restoring a missing
  extract call.
- **SLSA build provenance attestation** on engine release artifacts
  (engine v0.7.12). Engine release pipeline now emits SLSA attestations
  consumable by downstream verifiers.
- **sdist LICENSE path fix** in engine wheels (engine v0.7.14 + v0.7.15).

The engine pin moves to git commit `9747c609` (= engine main =
yantrikdb v0.7.15).

### Verification

- `cargo check -p yantrikdb-server`: clean, 21.44s, 433 pre-existing
  warnings, zero new ones.
- `cargo test --workspace --exclude yantrikdb-python --exclude yantrikdb-wasm`:
  **2000 tests pass / 0 fail / 2 ignored** across 14 buckets.
- Full CI matrix on the merge PR (#30) green: clippy / format /
  supply-chain / build-and-test on ubuntu / macos / windows.

## [0.8.13] — 2026-05-08

RFC 010 PR-6 — handler migration. **Cluster mode replication actually
works now.** The four hot-path HTTP write endpoints route through the
durable commit log so every committed mutation flows leader → openraft
consensus → state machine apply → engine state on every node. Single-
node mode also routes through the commit log via a unified
`LocalSqliteSubmitter` that composes log-append + applier dispatch.

The cosmetic-openraft regression that the architect surfaced on
2026-05-02 is structurally closed. Empirical RYW (write to .140 leader,
recall on .141 follower) is the next gate — runnable now with this
release on the homelab cluster.

The interim cluster-routing runbook
(`docs/operations/cluster-routing.md`) becomes obsolete once homelab
empirical RYW passes.

### Added — EngineApplier real-engine dispatch (RFC 010 PR-6.4 part 1)

- `commit::EngineApplier` impls `Applier` over an `EngineResolver`
  trait. Dispatches each `MemoryMutation` variant to the corresponding
  deterministic engine primitive: `record_with_rid`,
  `tombstone_with_rid`, `upsert_entity_edge_with_id`,
  `delete_entity_edge_with_id` — all carrying `Some(log_index)` as the
  per-tenant seq.
- Replay detection: same `(tenant_id, log_index)` returns
  `ApplyError::AlreadyApplied` without invoking the engine. Snapshot
  install + log replay overlap is the normal trigger.
- Engine API is sync; `apply` wraps dispatch in
  `tokio::task::spawn_blocking` so HNSW + SQLite work doesn't park a
  tokio worker.

### Added — TenantPoolEngineResolver (RFC 010 PR-6.4 part 2)

- `tenant_pool::TenantPoolEngineResolver`: adapter from
  `Arc<TenantPool> + Arc<Mutex<ControlDb>>` to the `EngineResolver`
  trait. On apply, looks up `tenant_id → DatabaseRecord` via
  `control.get_database_by_id()` then defers to `pool.get_engine()`
  (lazy-load if cold).
- Resolution failures (control-DB lookup error, tenant not found,
  engine open failure) surface as `ApplyError::EngineFailure` —
  catastrophic at apply time because the entry is already durable in
  the log. State machine treats as divergence risk per RFC 010 §4.

### Added — Assembly threading + AppState submitter wiring (RFC 010 PR-6.4 part 3)

- `RaftAssemblyConfig` carries `applier: Arc<dyn Applier>` instead of
  the previous hard-coded `LocalApplier` placeholder. `build_raft_cluster`
  uses what the caller supplies. Tests pass `LocalApplier` for trait-
  shape coverage; production passes `EngineApplier`.
- `main.rs` openraft branch instantiates `EngineApplier::new(
  TenantPoolEngineResolver::new(pool, control))` and threads it through
  the assembly. State machine's `apply_normal` dual-call now lands
  committed mutations into engine state on every node.
- `main.rs` single-node branch wraps the existing `LocalSqliteCommitter`
  in a `LocalSqliteSubmitter` with the same `EngineApplier`, exposed via
  the existing `AppState.commit_log: Arc<dyn MutationCommitter>` slot
  (PR 6.4 lands `impl MutationCommitter for LocalSqliteSubmitter`). No
  parallel trait machinery needed.

### Changed — HTTP handlers route through commit_log (RFC 010 PR-6.4 part 4)

The four hot-path write endpoints no longer call `engine.record()` /
`engine.forget()` / `engine.relate()` directly. They build a
`MemoryMutation` and call `state.commit_log.commit(...)` instead.
Single-node: `LocalSqliteSubmitter` writes the durable log + dispatches
to `EngineApplier` inline. Cluster: `RaftCommitter` routes through
openraft consensus → state machine apply → applier on every node.

- `/v1/remember` — allocates `rid` UUIDv7 server-side, builds
  `UpsertMemory` mutation, commits. Pre-embedding (Issue #19) and
  quota check unchanged.
- `/v1/remember/batch` — same per-entry. Pre-embedding still batched
  for ONNX-mutex coalescence; commits one mutation per entry.
  Response carries the last `log_index` in the run.
- `/v1/forget` — builds `TombstoneMemory` with `requested_at_unix_micros`
  and `namespace`, commits. Engine `tombstone_with_rid` runs on apply.
- `/v1/relate` — allocates `edge_id` UUIDv7, builds `UpsertEntityEdge`,
  commits. Engine `upsert_entity_edge_with_id` runs on apply.

### Cluster mode caveat (still relevant for empirical validation)

Structural migration is complete; **empirical RYW on the homelab .140 →
.141 cluster has not yet been run.** The interim cluster-routing
runbook stays in place until that empirical test passes. Operators
running multi-node deployments should read
`docs/operations/cluster-routing.md` and the RFC 010 PR-6 spec at
`docs/rfcs/rfc_010_pr6_write_path_migration.md` before flipping
production traffic.

### Known limitations (deferred to v0.8.14 or follow-ups)

- **PR 6.7 chunked snapshot** — current snapshot serializes whole
  tenant commit logs to JSON in memory. Works for homelab-scale
  (~40k memories) but not unbounded. Chunked streaming via openraft
  `generic-snapshot-data` ships in v0.8.14.
- **PR 6.8 backfill admin tool** — `yantrikdb admin backfill-from-engine`
  for migrating existing engine rows that predate the commit log. Ships
  in v0.8.14. Without it, a fresh cluster works but existing single-node
  data on .140 (39427 memories) needs manual migration to flow into the
  log.
- **Wire-protocol path (yql via `handler::execute_with_guard`)** still
  uses `Command::Remember` → `engine.record()`. HTTP is the production
  hot path; wire-protocol migration is a follow-up.
- **`extracted_entities` materialization**: handlers pass empty vec;
  engine's NER on `record_with_rid` does not run on empty entities.
  Entity-aware recall (`expand_entities=true`) loses signal vs prior
  behavior. The Materializer trait (PR 6.2) is in place but not wired
  into the handler. Follow-up.
- **Client-supplied op_id** for HTTP idempotency: structural support
  exists (`CommitOptions.op_id`, 409 mapping in
  `commit_error_to_app_error`). Handler doesn't read `body["op_id"]`
  yet. Follow-up.
- **Command::IngestClaim, Command::AddAlias, Command::Resolve,
  Command::IngestClaimWithLineage**: no `MemoryMutation` variants exist
  for these in the grammar yet. Follow-up RFCs.

### Test counts

- Unit tests: 809 → 814 (+5)
- Integration tests across all suites: 1175 (stable)
- Cumulative: 1989 tests green, cargo fmt clean

### Engine dependency bump

- `yantrikdb` engine: 0.6.7 → 0.7.2. Brings in:
  - **0.7.0** — decoupled write path (Phase 4.3): WAL → bounded ingest
    queue → background materializer threads → DeltaIndex (ArcSwap cold +
    `RwLock<Vec>` delta) → compactor. Wedge primitive #1 fix.
  - **0.7.1** — atomic-counter hotfix for `log_op_pending` regression
    that briefly tanked write throughput in 0.7.0.
  - **0.7.2** — event-driven compactor wake at 80% delta capacity
    (saga task #18 Option 4). Empirically validated cross-platform.
    Phase-3 recovery onset moved sec 71 → sec 56-58. Engine pressure
    67.6% → 3.1%. + bundled `potion-base-2M` static embedder
    (~7.9 MB, dim=64, pure Rust via `model2vec-rs`) — ONNX Runtime no
    longer required for the default install.

### Files touched

- `crates/yantrikdb-server/src/commit/applier.rs` (+EngineApplier, +EngineResolver, +apply_to_engine dispatch)
- `crates/yantrikdb-server/src/commit/submitter.rs` (+impl MutationCommitter for LocalSqliteSubmitter, +trait method disambiguation in tests)
- `crates/yantrikdb-server/src/raft/assembly.rs` (+applier field on RaftAssemblyConfig)
- `crates/yantrikdb-server/src/tenant_pool.rs` (+TenantPoolEngineResolver)
- `crates/yantrikdb-server/src/main.rs` (+single-node + cluster applier wiring)
- `crates/yantrikdb-server/src/http_gateway.rs` (4 handlers migrated)

## [0.8.12] — 2026-05-05

RFC 010 PR-6 substrate-batch (PR 6.1, 6.2, 6.3 of 9). Pure additive
scaffolding for cluster-mode replication actually working. **Cluster
behaviour is unchanged at v0.8.12** — handlers still call
`engine.record()` directly until PR 6.4 (target v0.8.13). Production
write path bypasses the new traits; they're in place but unwired.

The architectural commitments now in code: Submitter and Applier are
separate, mutations carry materialized state for byte-deterministic
follower apply, per-tenant commit-log files are addressable. Depth
(handler migration, boot invariants, error mapping, snapshot, backfill,
extended health surface) lands across PR 6.4–6.9 in v0.8.13 + v0.8.14.

Hard blocker for PR 6.4 is filed at yantrikos/yantrikdb#9: engine API
addition for `record_with_rid` + friends at engine 0.7.0.

Full design at `docs/rfcs/rfc_010_pr6_write_path_migration.md`. Interim
operator runbook for the cluster ghosting symptom that motivated this
work at `docs/operations/cluster-routing.md`.

### Added — Submitter / Applier trait split (RFC 010 PR-6.1)

- `commit::Submitter` trait — durable log append. Single-node
  `LocalSqliteSubmitter` delegates to existing `LocalSqliteCommitter`;
  cluster `RaftSubmitter` ships in PR 6.4.
- `commit::Applier` trait — state-machine apply. `LocalApplier` is the
  only path that mutates engine state, runs on both single-node and
  cluster nodes for byte-deterministic apply.
- `ApplyError` with `NotYetWired` (PR 6.1 placeholder for variants
  awaiting engine wiring), `AlreadyApplied` (idempotent replay
  detection), `EngineFailure`. `is_idempotent_ok()` classifies which
  errors callers MAY treat as success.
- 16 new unit tests (8 applier + 8 submitter) covering trait
  conformance, op_id idempotency, monotonic per-tenant log_index,
  watermark tracking, dyn-compatibility compile-time pin.

### Added — Mutation determinism + wire 1.1 (RFC 010 PR-6.2)

- `MemoryMutation::UpsertMemory` grows three materialized-state fields:
  - `extracted_entities: Vec<String>` — NER output stamped at the leader
  - `created_at_unix_micros: Option<i64>` — server-assigned timestamp
  - `embedding_model: Option<String>` — model id for RFC 013 migration
- All three carry `#[serde(default)]` so v1.0 payloads round-trip
  cleanly. v1.1 wire output golden-pinned by
  `upsert_memory_v1_1_wire_format`. v1.0 historical compat preserved
  by `historical_v1_0_payload_round_trips_into_current_build`.
- `CURRENT_WIRE_VERSION` bumped to (1, 1).
- `FEATURE_FLOORS` gains `mutation.UpsertMemory.materialized` at wire
  1.1 — writers gate emission of populated fields on `cluster_min`
  observation per RFC 017-A.
- `commit::materialize` module: `Embedder`, `EntityExtractor`,
  `Materializer` traits + `LocalMaterializer` impl. Converts a
  `RememberRequest` into a fully-materialized mutation. Real engine
  wiring (yantrikdb::YantrikDB::embed + engine NER) lands in PR 6.4.

### Added — TenantCommitConnectionPool (RFC 010 PR-6.3)

- `commit::tenant_pool::TenantCommitConnectionPool`: per-tenant SQLite
  connection cache for the commit-log table living inside each
  tenant's `yantrik.db` (Option D layout). LRU eviction at default
  `max_size=256`; `close_idle(threshold)` for periodic maintenance.
  WAL mode pragmas matching `LocalSqliteCommitter`.
- `PathResolver` typedef so callers wire path-resolution to whatever
  logic they already use.
- 9 new unit tests covering first-open creates file + runs migrations,
  cached Arc on repeat open, distinct connections per tenant, idempotent
  migration across reopens, LRU eviction at max_size, idle-eviction,
  WAL pragmas set, parent dir auto-created.

### Changed

- ROADMAP.md refreshed: corrects the prior load-bearing "the substrate
  is correct" claim, sequences PR-6 (v0.8.12 → v0.8.14) ahead of
  concurrency series (v0.8.15 → v0.8.19) ahead of RFC 023 epistemic
  control plane (v0.8.20+).

### Test counts

- Unit tests: 770 → 785 (+15 across the three new modules)
- Integration `commit_replay`: 338 → 344
- Integration `wire_format_v1_0`: 342 → 348
- Cumulative: 1450 → 1477 tests green, cargo fmt clean

### Cluster mode caveat

Cluster mode in v0.8.12 is structurally unchanged from v0.8.11:
writes still bypass the openraft commit log; `last_log_index` only
moves on cluster bookkeeping (membership, init), not application
data. Operators running multi-node deployments should follow
`docs/operations/cluster-routing.md` until PR 6.4 ships.

## [0.8.11] — 2026-05-01

First-class skill primitives + follower HNSW backfill fix. Closes the
"wrote a memory, can't recall it for hours" follower lag that yantrikdb-agi
reported, and gives every consumer a stable substrate-layer skill API
instead of each program reinventing `skill_define` / `skill_get` /
`skill_recall` in agent code with subtle bugs.

Designed via three multi-voice brainstorm sessions (gpt-5.5 + deepseek +
claude) on 2026-05-01. Full RFC at `docs/rfcs/rfc_022_skill_substrate_and_ryw.md`.
Story of how the design got there at `docs/blog/2026-05-01-how-v0.8.11-got-designed.md`.

### Added — Skill API (RFC 022 §1)

Five new endpoints under `/v1/skills/*`. Thin wrappers over existing
memory primitives, hardcoded to `namespace=skill_substrate`,
`metadata.record_type=skill`, `memory_type=procedural`. Strict shape
validation; **no semantic ontology** (no validation gates, no auto-rollup
of success_count, no origin immutability).

- `POST /v1/skills/define` — write a new skill record. Validates:
  - `skill_id` matches `^[a-z][a-z0-9_]*(\.[a-z0-9_]+)+$`, length 4..200,
  - `body` length 50..5000,
  - `applies_to` non-empty array (≤10) of entries matching
    `^[a-z][a-z0-9_]*$` — catches the hyphen-vs-underscore drift bug
    Brainstorm 2 named (`["meta_agent"]` vs `["meta-agent"]` — both
    valid strings, only one matches),
  - `skill_type` ∈ {procedure, reference, lesson, pattern, rule}.
  Default `on_conflict=reject` returns 409 Conflict. `?on_conflict=update`
  for upsert (tombstones existing). `?on_conflict=ignore` returns the
  existing rid as a no-op.
- `GET /v1/skills/{skill_id}` — exact lookup. v0.8.11 uses
  scan-then-filter (O(N), bounded at 10000 records); v0.8.12 will replace
  with `/v1/lookup` for O(log N) via indexed metadata.
- `POST /v1/skills/search` — semantic search over `skill_substrate`
  with optional `applies_to` and `skill_type` filters (post-fetch in
  v0.8.11; prefilter via where-clause arrives in v0.8.13).
- `POST /v1/skills/{skill_id}/outcome` — append-only event log written
  to `outcome_substrate` namespace with `metadata.skill_ref={skill_id}`.
  **Engine never auto-rolls-up `success_count` on the parent skill**
  — architectural enforcement of schema-not-semantics. Programs that
  want rollups query `outcome_substrate` themselves and aggregate.
- `POST /v1/skills/{skill_id}/forget` — tombstone the skill record.

### Fixed — Follower HNSW backfill (RFC 022 §2)

The architect of yantrikdb-agi reported on 2026-05-01: *"newly-written
memories via /v1/remember are not findable via /v1/recall for some
indeterminate window after the write returns."* Initial RFC §2 draft
proposed an in-engine pending-vector overlay (~300 LOC). A 90-second
empirical test against the live cluster showed engine `record()` already
does synchronous HNSW insert — leader-side is RYW-consistent. The
actual bug lives in **follower** replication backfill at
`crates/yantrikdb-server/src/cluster/sync_loop.rs:369` which called
`db.rebuild_vec_index()` (full HNSW rebuild) at the end of every
backfill batch. With 1k+ memories per tenant the rebuild took seconds;
with 10k+ minutes; under load the multi-hour lag the architect saw.

Two engine API additions enabled the fix:

- `pub fn YantrikDB::insert_vector(&self, rid: &str, embedding: &[f32]) -> Result<()>`
- `pub fn YantrikDB::encrypt_embedding_pub(&self, blob: &[u8]) -> Result<Vec<u8>>`

Both promoted from `pub(crate)` to `pub` in the engine library bump
`yantrikdb` 0.6.4 → 0.6.5. Then `backfill_embeddings()` was rewritten
to do per-row HNSW insert instead of batch-end full rebuild. Effect:

- **Follower recall lag**: minutes-to-hours → seconds (per-row
  O(log N) insert instead of O(N log N) rebuild on the entire
  memories table per cycle).
- **Encrypted-cluster follower recall**: starts working for the first
  time. Pre-v0.8.11 the backfill skipped encrypted writes entirely
  with a TODO comment, because `encrypt_embedding` was `pub(crate)`.
- **Recall on each backfilled memory**: visible as soon as that memory's
  insert completes, not at the end of the batch.

### Architecture commitment

**Schema, not semantics.** The substrate stores structured authority data
(skill_id format, applies_to entry regex, skill_type enum); the agent layer
decides what to *do* with it. This RFC explicitly refuses validation gates,
outcome rollups, origin immutability, and any naming that overclaims
semantic capability (`/v1/skills/learn`, `/v1/skills/master`, etc.).

The pending-vector overlay design that the empirical test killed is
preserved as RFC 022 §2.7 historical reference. If a future change moves
HNSW insert to an async/batched path on the leader (e.g., to scale write
throughput), that overlay is the spec for restoring leader-side RYW.

### Backwards-compat

Fully backwards-compatible. v0.8.10 clients see no behavior change.
- Existing `/v1/remember`, `/v1/recall`, `/v1/forget`, etc. signatures unchanged.
- Engine library bump is purely additive (two methods promoted to `pub`).
- No schema migration.

### Operator notes

- After upgrade, follower nodes start using piecewise insert immediately on
  their next backfill cycle. No manual reindex needed.
- A 0.8.10 follower running against a 0.8.11 leader keeps the old (slow)
  full-rebuild path until upgraded — rolling upgrade is safe but the lag
  benefit is only realized on upgraded followers.
- Existing skills written via `/v1/remember` directly with the
  `namespace=skill_substrate, metadata.record_type=skill, skill_id=...`
  convention continue to work via `/v1/skills/get` and `/v1/skills/search`
  (the convention matches what the API expects).

### Coming next

- **v0.8.12**: namespace_schema + `/v1/lookup` makes `/v1/skills/{id}` O(log N).
- **v0.8.13**: where-clause prefilter on `/v1/recall` + planner explain;
  yantrikdb-agi migrates 67 skills onto indexed substrate.
- **v0.8.14+**: RFC 023 epistemic-control primitives one per release
  (provenance, supersede chain, recall perimeter, action-conditioned veto,
  scoped negative evidence, memory-of-missing-memory, quarantine, latent
  contradiction awareness).
- **v1.0**: category-shift release. *"YantrikDB is not a vector database.
  It's an epistemic control plane for LLMs."*

[0.8.11]: https://github.com/yantrikos/yantrikdb-server/releases/tag/v0.8.11

## [0.8.10] — 2026-05-01

Critical follow-up to v0.8.9. The admission-control inflight counter
in `execute_cmd` was incremented before the `await` on
`spawn_blocking` and decremented inline afterward. When axum dropped
the future on client timeout / disconnect, the decrement was skipped
and the counter leaked +1 per cancellation. Over hours of traffic
the counter saturates at `MAX_INFLIGHT` (256) and the gate stays
permanently closed — every subsequent request is rejected with
`server overloaded: 256 inflight ops (max 256). Retry later.`,
even when the actual `recall_in_flight` gauge reads 0–2 and CPU
sits below 1%.

Field observation (homelab leader, 12 h uptime, single-vCPU Docker):
all recall requests fast-rejected with the 256/256 message. Container
restart was the only recovery. Pre-existing v0.8.9 read-pool
benchmarks still passed *immediately after restart*, then the gate
re-saturated as Lane B agents accumulated 30 s timeouts.

### Fixed

- **`InflightGuard` RAII drop guard.** The counter is now wrapped in
  a stack-local guard whose `Drop` impl runs the `fetch_sub` on
  every exit path including future cancellation, panic unwind from
  `spawn_blocking`, and early `?` propagation. Replaces the inline
  `inflight.fetch_sub(1, Ordering::Relaxed)` after the `await`
  which only ran on the success path.

### Reproduced + verified

Stress test on the patched binary (single-vCPU container,
Docker on Windows): 1000 forced-cancel requests
(`curl --max-time 0.03`) followed by a 50-concurrent recall round
returned 35×200 / 15×503 — exactly the v0.8.9 acceptance numbers.
Pre-fix, the same workload would have permanently saturated the
counter and forced 0×200 / 50×503 with no recovery short of
restart.

`yantrikdb_recall_in_flight` and `yantrikdb_expansion_concurrent`
gauges (which were *not* affected by the leak) confirmed no real
backlog: both returned to 1–2 within 30 s of the cancel storm.

### Operator notes

- If you upgraded to v0.8.9 and saw ".140 returning 503 'server
  overloaded: 256 inflight ops' even though `engines_loaded:7` and
  CPU is idle" — that's this bug. v0.8.10 fixes it; no migration
  needed beyond replacing the binary / image.
- The leak existed in v0.8.0 onward but was masked by the v0.8.0–8
  Mutex contention bottleneck (concurrent recalls were so slow that
  cancellations were rare). v0.8.9's read pool made the server fast
  enough that real workloads cancelled enough to expose it.

[0.8.10]: https://github.com/yantrikos/yantrikdb-server/releases/tag/v0.8.10

## [0.8.9] — 2026-05-01

Critical fix for concurrent recall. A single client issuing parallel
recall queries clogged a CPU core and caused admission control to
shed most requests as 503, even though SQLite WAL mode supports
concurrent readers natively. The bottleneck was two layers of
unnecessary serialisation:

1. The engine library held all SQLite work behind a single
   `Mutex<Connection>`, so all recalls queued head-of-line.
2. The server wrapped the engine in an outer `Arc<Mutex<YantrikDB>>`
   that further serialised every handler call, even though
   `YantrikDB` is already `Send + Sync` with internal locks on
   each field.

Operator-facing impact (Docker on Windows, .140):

| Test                     | v0.8.8 (pre-fix)       | v0.8.9                |
|--------------------------|------------------------|------------------------|
| 10 concurrent recall     | 7×200, 3×503, p99 341ms| 10/10, p99 143 ms     |
| 50 concurrent recall     | 0×200, 47×503, 3 t/o   | 33×200, 17×503, 0 t/o |
| Single-AGI sustained CPU | 100% on 1 core (queue) | 100% doing real work  |

LXC-on-bare-metal (.141, 2 vCPU) is similar: 50-conc lands 42×200,
8×503 admission shed, 0 timeouts.

### Fixed

- **Engine read connection pool (yantrikdb 0.6.4).** `YantrikDB`
  now opens N additional read-only SQLite connections in WAL mode
  (default `YANTRIKDB_READ_POOL=4`), each behind its own mutex.
  Recall paths in `engine::recall` acquire any free connection
  round-robin via the new `read_conn()` method instead of the
  single write `conn` mutex. Writes (record/forget/correct) and
  schema migrations continue to use the write `conn`, so SQLite's
  single-writer rule is preserved without explicit coordination.

- **Removed `Arc<Mutex<YantrikDB>>` from server.** `TenantPool`
  now holds `Arc<YantrikDB>` directly. `YantrikDB` is asserted
  `Send + Sync` in the engine library; all top-level methods take
  `&self` and use internal locks. The outer mutex was dead
  serialisation that prevented every form of concurrency.

- **Watchdog probes the engine, not a lock.** The 15 s
  built-in watchdog used to time `engine.try_lock()` (now
  meaningless) — it now times `engine.stats(None)` instead, which
  exercises the read pool and reports a real liveness signal.

### Correctness verified

- `forget`-immediately-hides invariant: 0 stale reads sequentially
  (5 polls per probe), 0 stale reads under race (5 concurrent
  recallers per probe × 5 probes after the tombstone commit). The
  write conn commits the tombstone; pooled read conns begin a new
  WAL transaction per query and see the latest committed state.
- 1315 engine tests pass (was 1314 — engine 0.6.3 added one).
- 326 server tests pass.

### Telemetry added

- `LockHoldTimer` RAII helper in `metrics.rs` — wraps any
  short-lived engine borrow and emits a `WARN` log if it exceeds
  500 ms. Background workers in `background.rs` are instrumented;
  the HTTP layer extracts an op-name in `execute_cmd` for
  `engine_lock_hold_ms` histograms grouped by command.

### Tuning notes

- `YANTRIKDB_READ_POOL=0` disables the pool; recall falls back to
  the write conn. Useful only for debugging or tests.
- For high-fanout workloads (many tenants, many concurrent
  recallers per tenant), values above 4 may help. Each connection
  is ~1 MB of resident memory.

[0.8.9]: https://github.com/yantrikos/yantrikdb-server/releases/tag/v0.8.9

## [0.8.8] — 2026-05-01

Performance fix. Operators reported recall queries timing out
(8 s default client timeout) on first hit against any namespace,
even though steady-state recall latency is ~20 ms.

### Fixed

- **Eager engine warm-up at startup.** Previously engines were
  loaded lazily on first query — `TenantPool::get_engine()` is
  called inline from the request handler, blocking the request for
  ~10 s while HNSW reloads from disk for a 400 MB engine. Clients
  with default timeouts saw "transport: timeout" errors even though
  the server was healthy.

  Now: at startup, after `TenantPool` is created, the server
  enumerates all databases from `control.db` and calls `get_engine`
  for each (sequentially, with progress logging). HTTP starts
  accepting requests AFTER all engines are warmed, so every recall
  hits a loaded engine.

  Cost: ~10 s × N databases at startup. Acceptable for a server
  that runs for days; principle is "a database server should serve
  queries at steady-state latency, not cold-load latency."

  Discovered debugging architect-side recall timeouts in production
  on a 7-database cluster. Steady-state recall is 17–23 ms warm;
  cold-load was 11 s.

### Trade-off

- Startup is slower (linear in number of databases) but predictable.
- For very large fleets (100+ databases), consider parallel warm-up
  via `tokio::spawn_blocking` — filed for v0.9.x.

[0.8.8]: https://github.com/yantrikos/yantrikdb-server/releases/tag/v0.8.8

## [0.8.7] — 2026-05-01

Critical bug fix. v0.8.5 fixed `/v1/health` to reflect openraft state
when active, but **the actual write/read paths still consulted the
legacy raft-lite leader detection**. On a healthy openraft cluster:

- `POST /v1/remember` returned `503 read-only: no leader elected`
- `POST /v1/recall` and `/v1/forget` failed similarly
- Wire-protocol writes (port 7437) returned `READONLY_NODE` errors
- Prometheus `yantrikdb_cluster_is_leader` gauge read 0 on the actual
  leader

Discovered by yantrikdb-agi within 10 min of v0.8.5 deploy when their
Lane B smoke test failed against the new cluster. Architect was able
to query `/v1/health` (got openraft view, "leader") and then post a
write to that same node and get back `503 no leader elected` —
exactly the kind of split-state bug that should never ship.

### Fixed

- New helper `cluster_state_view()` returns canonical
  `(node_id, role, term, leader, accepts_writes, healthy, raft_mode)`.
  Prefers openraft when `state.raft` is `Some`, falls back to legacy
  raft-lite. All client-facing endpoints now route through it:
  - `GET /v1/health` (already used openraft via direct read in v0.8.5;
    refactored to use helper)
  - `GET /v1/health/deep` (cluster_quorum check)
  - `GET /metrics` (`yantrikdb_cluster_term`, `_is_leader`, `_healthy`
    gauges; new `raft_mode` label)
  - `check_writable` gating `/v1/remember`, `/v1/forget`,
    `/v1/correct`, `/v1/admin/*` write endpoints
  - Wire-protocol server (port 7437) write-command rejection
- Error responses on follower writes now include `leader_node_id`,
  `leader_addr`, and `raft_mode` fields so clients can redirect.

### Notes for operators

If you deployed v0.8.5 or v0.8.6 in openraft mode, **upgrade
immediately**. Single-node deployments and raft-lite clusters
unaffected.

[0.8.7]: https://github.com/yantrikos/yantrikdb-server/releases/tag/v0.8.7

## [0.8.6] — 2026-05-01

`cargo fmt` cleanup — no functional change.

### Fixed

- v0.8.5 was tagged on a commit where the cluster CLI subcommand
  handlers (added in v0.8.3) used one-line struct destructuring;
  rustfmt wants multi-line. CI flagged this on the v0.8.5 commit
  with a red badge. v0.8.6 retags on the post-fmt commit so the
  release page CI is clean.

Functionally identical to v0.8.5 (`/v1/health` reflects openraft
state when active). Use v0.8.6 instead of v0.8.5 if you care about
the release-page CI badge; binary behavior is the same.

[0.8.6]: https://github.com/yantrikos/yantrikdb-server/releases/tag/v0.8.6

## [0.8.5] — 2026-05-01

`/v1/health` cleanup. Fixes a misleading status shown to operators
running `cluster.raft_mode = "openraft"`.

### Fixed

- `/v1/health` now reflects **openraft state** when openraft mode is
  active (`accepts_writes` true on the openraft leader, `term` and
  `leader` from `RaftMetrics`, etc.). Previously it always reported
  the legacy raft-lite view, which on a healthy openraft cluster
  shows `accepts_writes: false` (because the raft-lite layer never
  successfully forms a quorum once openraft is the real write path).

  Discovered during the issue #28 cluster reform when both nodes of
  a verified-working 2-voter openraft cluster reported
  `accepts_writes: false` to monitoring scrapes — false alarm,
  cluster was healthy.

  The legacy raft-lite view is still available in the response when
  raft-lite is the configured mode (no openraft assembly active).
  New `raft_mode` field on the cluster block disambiguates.

### Notes for operators

If you were filtering on `cluster.accepts_writes` in a Grafana panel,
no change needed — the value is now correct (true on openraft leader)
instead of always-false on healthy openraft clusters.

[0.8.5]: https://github.com/yantrikos/yantrikdb-server/releases/tag/v0.8.5

## [0.8.4] — 2026-05-01

Critical hotfix. Without this, v0.8.2/v0.8.3 openraft clusters
become unresponsive under live multi-voter replication load.

### Fixed

- **#27** Resolved properly: `SplitRuntime` (RFC 009 §4 Layer 1
  CPU-isolated control-plane runtime) is back. The v0.8.2/v0.8.3
  workaround (cluster + HTTP sharing one tokio runtime) caused HTTP
  gateway starvation when openraft replication traffic ramped up
  on `cluster_port` 7440. Symptom: `.141` HTTP gateway became
  unresponsive within ~30 sec of a follower joining the cluster,
  cluster connections backing up to ~46 in the listen queue while
  HTTP requests timed out.

  Fix: converted `fn main()` from `#[tokio::main]` to manual sync
  main. The macro builds an outer Runtime, and any nested Runtime
  built inside async context panics on drop. Sync main owns the
  tokio runtime explicitly, runs `async_main()` via `block_on()`,
  and drops both the main runtime and `SplitRuntime` from sync
  context where blocking is permitted.

### Migration

- **From v0.8.3**: rolling restart on each node. No config changes.
  `SplitRuntime` re-engages automatically when `cluster.raft_mode =
  "openraft"` and `cluster.role = "voter"`.
- **From v0.8.2 / v0.8.1 / v0.7.x**: same as v0.8.3's migration
  procedure (see v0.8.3 changelog) — this hotfix only changes the
  runtime architecture, not the on-disk format or wire protocol.

[0.8.4]: https://github.com/yantrikos/yantrikdb-server/releases/tag/v0.8.4

## [0.8.3] — 2026-05-01

Operator surface for openraft cluster mode. Without this, `v0.8.2`
deployments could only run *single-node* openraft because there was
no way to add additional voters without writing Rust against the
openraft API directly. **Closes the cluster mode story for v0.8.x.**

### Added

- **#24** Cluster membership HTTP API + CLI:
  - `POST /v1/cluster/initialize` — bootstrap a fresh openraft cluster
    on the seed node (one-time call per cluster).
  - `POST /v1/cluster/add-learner` — add a non-voting learner.
    Catches up via openraft snapshot transfer without participating
    in elections.
  - `POST /v1/cluster/promote-voter` — change voter set (promotes
    learners, demotes voters not in the new set).
  - `POST /v1/cluster/remove` — atomic remove. Refuses if removal
    would empty the voter set.
  - All endpoints require the cluster master token.
  - CLI subcommands mirror each: `yantrikdb cluster initialize-cluster`,
    `add-learner`, `wait-caught-up`, `promote-voter`, `remove-node`.

### Changed

- Removed the v0.8.2 auto-bootstrap heuristic ("node_id 1 or 2 =
  seed"). Replaced by explicit `cluster initialize-cluster` CLI.
  Operators on v0.8.2 with already-initialized membership are
  unaffected (openraft persists membership across restarts).

### Migration

For operators on a v0.7.x raft-lite cluster moving to v0.8.3
openraft, the procedure is now:

1. Generate cluster mTLS certs (CA + per-node cert+key).
2. Stop all nodes; install v0.8.3 binary; update each toml
   (`raft_mode = "openraft"` + `[cluster_tls]` + `dev_mode = true`
   for self-signed).
3. Wipe legacy `raft.json` (if present) — leave engine state intact.
4. Bring up the seed node. Run:
   ```
   yantrikdb cluster initialize-cluster --leader http://seed:7438 \
     --master-token "$YDB_CLUSTER_MASTER_TOKEN"
   ```
5. For each additional voter:
   - **Recommended**: pre-stage engine state via cold-tar from leader
     (~30 s for a 400 MB data dir vs ~30 min for openraft 0.9's
     `full_snapshot` over the wire).
   - Bring the new node up.
   - From the leader, run `yantrikdb cluster add-learner --node-id N
     --addr host:7440 --leader http://leader:7438`.
   - `yantrikdb cluster wait-caught-up --node-id N --leader ...`.
   - `yantrikdb cluster promote-voter --voters 2,N --leader ...`
     (include the leader's id in the final voter set).

The "cold-tar pre-stage" trick avoids openraft 0.9's slow
`full_snapshot` path. Issue #25 will replace it with chunked
`install_snapshot` in v0.9.0-beta — at which point pre-staging
becomes optional.

[0.8.3]: https://github.com/yantrikos/yantrikdb-server/releases/tag/v0.8.3

## [0.8.2] — 2026-04-30

Patch release. Single critical fix:

### Fixed

- **#26** `cluster.raft_mode = "openraft"` panicked at startup because
  rustls 0.23+ requires a process-level `CryptoProvider` and neither
  `aws-lc-rs` nor `ring` features were enabled in `Cargo.toml`, and
  `install_default()` was never called. Single-node deployments
  (`raft_mode` unset / `disabled`) were unaffected since they skip
  rustls initialization entirely.

  Fix: enable `aws-lc-rs` feature on `rustls`, install the default
  provider at the very start of `fn main()`. Two-line change.

  Discovered 2026-04-30 during attempted cluster reform from
  raft-lite to openraft on a 2-voter homelab cluster.

### Notes for operators

- All v0.8.x releases prior to v0.8.2 are unsuitable for openraft
  mode. If you're on `raft_mode = "disabled"` (the default), you
  can upgrade at your own pace.
- If you tried to follow `docs/migration/v0.7_to_v0.8.md` Option B
  (raft-lite → openraft) on v0.8.0/v0.8.1 and hit a panic, this
  release is what unblocks it.

[0.8.2]: https://github.com/yantrikos/yantrikdb-server/releases/tag/v0.8.2

## [0.8.1] — 2026-04-30

Operational patch. Fixes two bugs reported by `yantrikdb-agi` after
two blocking incidents on 2026-04-29 (21:00 UTC + 01:00 UTC) where
`/v1/recall` returned 500 for the entire `skill_substrate` namespace.

### Fixed

- **#19** `/v1/remember` and `/v1/remember/batch` could silently store
  rows with `embedding=NULL` when the embedder service hiccupped
  (timeout, transient ONNX runtime failure, etc.). The endpoint
  returned 200 with a normal `{rid: ...}` response while the row was
  effectively broken — and a single NULL-embedding row poisoned every
  subsequent `/v1/recall` on the namespace with
  `database error: Invalid column type Null at index: 1, name: embedding`.
  Both handlers now pre-embed in the server (using the existing
  `FastEmbedder` + cache wired in v0.8.0) before delegating to the
  engine. On embedder failure, the request returns 5xx synchronously
  so the caller can retry. The batch handler runs misses through one
  coalesced `embed_batch` call so concurrent ONNX-mutex acquisitions
  remain efficient. New Prometheus counter:
  `yantrikdb_embedder_failures_total{handler}`.

- **#20** No proactive surface for detecting `memories` rows with
  `embedding IS NULL`. Operators only discovered them when a recall
  failed. Added an hourly background healthcheck that counts
  NULL-embedding rows per tenant and emits
  `yantrikdb_null_embedding_count{tenant}` Prometheus gauge.
  Non-zero values trigger a `tracing::warn!` line with the SQL one-liner
  to remediate. Should be 0 in steady state on v0.8.1+ deployments;
  non-zero indicates pre-v0.8.1 stale data or a regression to flag.

### Deferred

- **#18** Leader affinity / preferred-leader pinning was investigated
  for v0.8.1 inclusion but blocked: openraft 0.9.24 (the version we
  pin) does not expose `transfer_leader` — that's a 0.10 feature.
  Bundling the openraft 0.10-alpha upgrade with leader-affinity is
  the right path; it lands in v0.9.0. See issue #18 comments for the
  blocker analysis. Operational workaround unchanged: manual CT
  bounce + the tuned watchdog (CHECK_INTERVAL=60, HANG_RECHECK=120,
  MAX_HANGS=5) keeps the bounce contained.

### Notes for operators

- Existing pre-v0.8.1 databases may have NULL-embedding rows from
  prior writes. After upgrading, watch `yantrikdb_null_embedding_count`
  for an hour; if non-zero, run
  `DELETE FROM memories WHERE embedding IS NULL` against the affected
  tenant DB to clean up. The fix prevents new ones; cleanup is one-shot.

[0.8.1]: https://github.com/yantrikos/yantrikdb-server/releases/tag/v0.8.1

## [0.8.0] — 2026-04-29

Substrate-first release. Twelve RFC interface layers shipped as a single
batch, plus an embedder-cache perf win and two user-reported bug fixes.

### Highlights for operators

- **Embedder cache live** — repeat queries skip the ONNX forward pass.
  Recall p50 drops measurably on warm workloads (~10× on
  cache-hit-dominated traffic). No config required; the cache is on by
  default with a 10 000-entry capacity (~15 MB).
- **Two operator-reported bugs fixed**: encryption env var honored,
  snapshot endpoint usable in single-node mode.

### Added — substrate (interface + reference impl + tests; consumer
wiring deferred to follow-up PRs)

- **RFC 009 admission control** (saga #128, #129, #131):
  - `src/admission/cost.rs` — cost function
    (`top_k × E_expand`, `E_expand=5` default).
  - `src/admission/bucket.rs` — token bucket on monotonic clock,
    `startup_warm_fraction=0.25` default to mitigate rolling-restart
    thundering herd.
  - `src/admission/policy.rs` — `QuotaPolicy` + `QuotaScope`
    (Principal/Namespace/Global) + `PolicyResolver` trait,
    `PROVISIONAL_DEFAULTS` (rps=100, cost=1000/s, exp_cc=4) and
    `FALLBACK_DEFAULTS` (half-throughput) for control-DB outage.
  - `src/admission/registry.rs` — per-(scope, dimension) bucket
    registry, lazy-on-first-consume materialization, `ConsumeOutcome`
    in SHADOW mode.
  - `src/admission/circuit_breaker.rs` — pure state machine with 4
    triggers (term churn / active election / scheduling latency /
    sustained heartbeat lag), hysteresis, and anti-flapping.
    Pinned gauge values 0/1/2 for Closed/Open/HalfOpen.
  - `src/admission/deadlines.rs` — `RecallStage` enum + per-stage
    deadline budget. RFC defaults: total=5000ms, expansion=2000ms.
    `run_with_deadline_or_cancel` races future, deadline, and
    cancellation token.
  - `src/admission/retry_budget.rs` — per-tenant token-bucket retry
    budget + AWS full-jitter `Retry-After` computation.

- **RFC 011 forget — crypto-shred** (saga #146):
  - `src/forget/crypto_shred.rs` — `CryptoShredder` consumes
    `KeyProvider`. Destroys data + backup keys on tenant delete.
    Verified contracts: half-shred protection (all versions destroyed),
    purpose isolation (TLS / signing keys preserved), tenant
    isolation, idempotence.

- **RFC 012 backup/restore — restore command** (saga #148):
  - `src/restore/validate.rs` — `RestoreValidator`. Catches
    resurrect-tombstoned-data, wire major mismatch, HNSW model
    mismatch, checksum mismatch, missing content blobs.
  - `src/restore/exec.rs` — `RestoreExecutor` with three modes
    (`NewCluster` / `SingleTenant` / `WipeAndRestore`), atomic
    tmp+rename writes, marker file for crash recovery, sanitizes `/`
    and `\` in model names.

- **RFC 013-B shadow-index migration** (saga #152):
  - `src/index/hnsw/shadow.rs` — phase machine
    (Idle → Backfilling → DualRead → Cutover → Complete) with
    caught-up gate. `DualReadMerger` for score-normalized merge during
    DualRead. `MigrationStateStore` trait + in-memory ref impl.

- **RFC 014-B Auth/RBAC** (saga #153):
  - `src/auth/scopes.rs` — typed `Scope` bitset
    (Read/Write/Recall/Forget/Admin/TenantManagement). Pinned wire
    forms; CSV parse/format.
  - `src/auth/principal.rs` — `Principal` + `AuthOutcome`
    (Authenticated / Unauthenticated / Revoked / Expired —
    distinguished so audit operators can grep revoked-token usage).
  - `src/auth/provider.rs` — `AuthProvider` async trait + reference
    in-memory impl with hash-at-rest, revoke, expiry.
  - `src/auth/audit.rs` — `AuditEvent` + `AuditSink` trait +
    `InMemoryAuditSink` ring buffer.

- **RFC 014-C KeyProvider** (saga #154):
  - `src/key_provider/{mod,local}.rs` — `KeyProvider` async trait
    (object-safe), four `KeyPurpose`s (TenantDataEncryption /
    BackupBlobEncryption / ClusterTls / AuditSigning),
    `LocalKeyProvider` reference impl. Drop-zeroize on `KeyMaterial`
    (best-effort defense).

- **RFC 015-B-2 hybrid retrieval** (saga #157, LongMemEval lever):
  - `src/retrieval/bm25.rs` — `BM25Index` trait + `InMemoryBM25Index`
    reference impl with k1=1.2, b=0.75. TF saturation, longer-doc
    penalty, IDF rare-term reward verified by tests.
  - `src/retrieval/hybrid.rs` — `rrf_merge` pure function (Cormack
    2009 RRF, k=60 default).
  - `src/retrieval/rerank.rs` — `Reranker` async trait +
    `IdentityReranker`. Production ONNX cross-encoder backend
    deferred.

- **RFC 021 config versioning** (sagas #165, #166):
  - `src/config/versioned.rs` — `ConfigVersion`, `VersionedConfig<T>`,
    `ConfigDelta<T>`.
  - `src/config/live_reload.rs` — `Reloadable` trait with
    stale-delta detection and replay-safe ignore semantics.
  - `src/config/watch.rs` — `ConfigWatchSender` / `ConfigWatch` over
    `tokio::sync::watch` with latest-value semantics.
  - `src/config/tenant_overrides.rs` — `TenantConfigOverride` +
    `TenantConfigStore` trait with strict-monotonic upsert.

- **RFC 007 Socratic operators** (saga #102):
  - `src/socratic/{evidence,operator}.rs` — six typed operators
    (BinaryToConditional, GlobalToTemporal,
    PropositionToSourceComparison, OutcomeToUpstreamLevers stub,
    EntityDisambiguation, ContextCompletion). Operator selection is
    deterministic + graph-grounded; LLM (if used) only paraphrases.

### Added — embedder cache wiring (commit `e52228e`)

- `FastEmbedder` now consults `EmbeddingCache` before acquiring the
  ONNX `Mutex`. Cache hits skip both the lock and the forward pass.
- `embed_batch` partitions inputs into hits and misses, then runs ONE
  batched ONNX call for all misses (single mutex acquisition).
- `cache_hits()`, `cache_misses()`, `cache_hit_rate()` accessors for
  future Prometheus wiring.
- Cache key includes the model version so RFC 013-B shadow migrations
  auto-invalidate on model change.

### Fixed

- **#6** `YANTRIKDB_ENCRYPTION_KEY_HEX` env var was silently ignored;
  encryption only enabled when key was in the TOML `[encryption]
  key_hex` field. Now `EncryptionSection::resolve_key()` checks the
  env var first (priority 0), TOML second. Operators can now run with
  `-e YANTRIKDB_ENCRYPTION_KEY_HEX=<hex>` per the documented setup.
- **#7** `POST /v1/admin/snapshot` rejected requests in single-node
  mode with `snapshot requires cluster master token` because the
  cluster master token doesn't exist outside cluster mode. Now
  accepts EITHER the cluster master token (cluster mode) OR a
  per-database token authenticating the SAME database named in the
  request body (any mode).

### Tests

- 739 unit tests + 11 integration test binaries — all green.
- ~310 new tests added across the substrate. Each substrate ships
  contract pin-tests that survive backend swaps (e.g.
  `InMemoryBM25Index` tests will validate the future `tantivy`-backed
  impl verbatim).

### Migration

See `docs/migration/v0.7_to_v0.8.md`.

Most users have no client-visible breaking changes. Cluster operators
migrating from raft-lite (Phase 1) to openraft must reform the
cluster — see migration doc for procedure.

[0.8.0]: https://github.com/yantrikos/yantrikdb-server/releases/tag/v0.8.0
