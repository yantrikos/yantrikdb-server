# Runbook: Node Quarantined (Apply Fail-Stop)

## What quarantine means

Quarantine is the node's fail-stop posture. It is entered when the node
can no longer prove its replicated state is advancing correctly:

- the apply sink failed on a committed entry (`DriverExit::ApplyFailure`),
- durable state could not be persisted (`DriverExit::PersistFailure`), or
- boot inspection found torn replication state.

Semantics, as designed and accepted:

- **A quarantined node leaves Raft voting.** Its driver has exited (or,
  after a torn boot, the fail-closed rejoin loop runs in its place — it
  has no vote or append handlers at all). It does not elect, vote, or
  accept appends.
- **Writes are refused.** `propose` / `read_barrier` return
  `Unavailable ("node quarantined: …")`; the cluster view reports
  `accepts_writes: false` and `healthy: false`.
- **Reads are refused at auth.** Data-plane requests with a tenant
  token get **503** (`control_auth_stale`): a quarantined node may not
  have applied a committed token revoke, so it must not authenticate.
  The operator/bootstrap master token is exempt, so the node stays
  reachable for diagnostics.
- **Only a restart clears it.** There is no in-process un-quarantine
  for a driver fail-stop. A restart runs boot inspection: healthy
  state resumes replication; torn state re-enters quarantine and
  rejoins only through a quorum-authorized grant (snapshot adoption,
  with the old state preserved as `yrp.preserved-<ts>` first).

## The all-replicas case is intended

An entry that fails the same way on every replica — a poison entry —
quarantines **every** node as it commits on each of them. The whole
cluster stops. **That fail-stop is the intended behavior**: halting is
correct; diverging, skipping the entry, or serving reads from state
that stopped advancing are not. Do not try to clear it by deleting or
skipping the log entry — the entry is durable and will fail again on
restart. Fix the underlying cause (the sink error names it), then
restart.

## Symptoms

- `/v1/health` on the node returns `"status": "quarantined"` with a
  `yrp_quarantine_reasons` array, e.g.
  `driver exit: ApplyFailure("apply sink failed at index 1234: …")`.
- `/v1/health` cluster view: `"role": "quarantined"`,
  `"healthy": false`, `"accepts_writes": false`.
- Data-plane requests with tenant tokens return 503
  `control plane not ready for auth: node quarantined: …`.
- If the failing entry replicated everywhere: the same on all nodes.

## Diagnosis

1. **Read the reason — it names the failing index and the sink error:**
   ```bash
   curl -sS http://localhost:7438/v1/health | python3 -m json.tool | grep -A3 quarantine
   journalctl -u yantrikdb -n 100 --no-pager | grep -E "apply sink failed|driver FAILED"
   ```

2. **Check the blast radius** — one node or all of them:
   ```bash
   for h in 192.168.4.140 192.168.4.141; do
     echo "=== $h ==="
     curl -sS http://$h:7438/v1/health | python3 -c "import sys,json;d=json.load(sys.stdin);print(d['status'], d.get('yrp_quarantine_reasons'))"
   done
   ```
   The same failing index on every node = a deterministic (poison)
   entry. One node only = a local cause (disk, engine DB, build skew).

3. **Identify the cause from the sink error** before restarting
   anything: a restart replays the same entry through the same apply
   path, so restarting into an unfixed cause just re-quarantines.

## Recovery

1. **Fix the root cause first** (deploy the apply-path fix, repair the
   engine data, free the disk — whatever the sink error names).

2. **Restart the quarantined node:**
   ```bash
   systemctl restart yantrikdb
   ```
   Boot inspection runs on startup. Watch health until it leaves
   quarantine and its applied index passes the failing index:
   ```bash
   watch -n2 'curl -sS http://localhost:7438/v1/health | python3 -c "import sys,json;d=json.load(sys.stdin);print(d[\"status\"], d[\"cluster\"][\"last_applied_index\"])"'
   ```

3. **If all nodes are quarantined:** fix the cause, then restart the
   nodes one at a time. Once a majority is back, the cluster elects a
   leader and the remaining nodes catch up (or rejoin via grant if
   their state was torn). Verify each node's applied index passes the
   failing index.

4. **Verify:**
   ```bash
   curl -sS http://<leader>:7438/v1/health   # status ok, healthy: true
   curl -sS -X POST http://<leader>:7438/v1/recall \
     -H "Authorization: Bearer <token>" -H "Content-Type: application/json" \
     -d '{"query":"test","top_k":1}'
   ```

## Data Safety

- Quarantine never discards committed data: the log entry that failed
  stays durable in the log and is re-applied after the cause is fixed.
- A torn-state rejoin preserves the old replication state on disk
  (`yrp.preserved-<ts>`) before adopting the quorum snapshot — keep it
  for forensics until the node has run clean.
- Never hand-edit `yrp.state` or the apply marker (`yrp_apply.sqlite`)
  to force a node past a failing index; that manufactures exactly the
  silent state hole quarantine exists to prevent.
