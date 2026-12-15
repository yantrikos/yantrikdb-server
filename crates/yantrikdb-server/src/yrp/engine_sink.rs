//! The production [`super::driver::ApplySink`] — where replicated YRP
//! entries land in real engine state.
//!
//! ## The atomicity story (the ApplySink contract, honestly)
//!
//! The sink's durable footprint spans three stores that cannot share one
//! SQLite transaction (per-tenant engine DBs, the shared commit log, and
//! the sink's own marker DB). The contract's guarantee — a crash never
//! separates an entry's effects from its applied-index/outcome record in
//! an observable way — is met by ORDER + IDEMPOTENCE instead:
//!
//! 1. **Commit-log first** ([`crate::commit::LocalSqliteCommitter`]):
//!    the `(tenant, op_id)` unique index makes this exactly-once — a
//!    crash-replay returns the ORIGINAL receipt (same shape openraft's
//!    state machine relied on).
//! 2. **Engine apply second** ([`crate::commit::Applier`]): the
//!    deterministic `*_with_rid` primitives are idempotent per rid/seq;
//!    `AlreadyApplied` is success. `UpdateMemoryPatch` (`/v1/correct`) is
//!    the exception — the engine mints a revision id/timestamp per call —
//!    so an `Applying` intent row is persisted before that one variant's
//!    engine call. A crash in that window is then detected on replay and
//!    fails closed instead of silently appending a duplicate revision.
//! 3. **Marker + outcome LAST**, in one transaction of the sink DB. The
//!    marker is what `durable_applied()` reports, so a crash before step
//!    3 replays the entry. For replay-safe variants steps 1–2 are no-ops
//!    and step 3 completes; for `UpdateMemoryPatch` an interrupted step 2
//!    is detected by its `Applying` row and halts loudly rather than
//!    risk a duplicate revision. The marker can never run AHEAD of the
//!    effects — which is the direction that would violate the contract
//!    (acking an apply that didn't happen).
//!
//! Client acks release only on the marker (the driver's `Applied` event),
//! so "success reported, effect missing" is structurally impossible.
//!
//! Known residual (codex F1, shared with the openraft baseline): the
//! marker certifies effects that were durable in the ENGINE's own store
//! at step-2 commit time. Destruction of an engine DB with a surviving
//! marker is data-corruption territory — the Phase C engine-checkpoint
//! manifest (content hash + frontier binding) is the planned detection,
//! feeding the same quarantine posture as replication-state damage.

use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use parking_lot::Mutex;
use rusqlite::Connection;

use super::driver::ApplySink;
use super::op::YrpOp;
use super::replica::{LogEntry, Payload};
use crate::commit::{
    Applier, ApplyError, CommitError, CommitOptions, MemoryMutation, MutationCommitter, TenantId,
};

/// How an applied entry landed in engine state. Persisted so a skipped
/// correction is a *recorded* outcome, not a silent gap: operators (and
/// the gateway's dedup replay) can tell "applied" from "the target rid
/// did not exist, so every replica skipped it deterministically".
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OutcomeStatus {
    /// The engine apply ran and succeeded (or was an idempotent replay).
    Applied,
    /// The mutation was a deterministic no-op: the target rid does not
    /// exist (or was forgotten before apply). Non-fatal by contract.
    SkippedNotFound,
    /// The mutation was a deterministic no-op because the engine
    /// rejected the request itself (provenance / `confidence_basis`
    /// validation). Every replica reaches the same verdict from the
    /// same log prefix, so it is recorded, not fatal — the client
    /// answer is a 400, not a retryable failure (PR #119 maintainer
    /// decision, Dec 14 2026).
    SkippedInvalid,
    /// **In flight.** Written for mutation variants whose engine apply is
    /// NOT replay-safe (today: `UpdateMemoryPatch`, which mints a fresh
    /// revision id/timestamp per call), and only cleared once the final
    /// status is known. Seeing this on replay means the process died
    /// between the engine apply and the outcome commit: whether the
    /// engine effect landed is unknowable without an engine-side
    /// deterministic `correct` (caller-supplied revision id/seq), so the
    /// sink refuses to guess. A loud halt beats a silent duplicate.
    Applying,
}

impl OutcomeStatus {
    pub fn as_str(&self) -> &'static str {
        match self {
            OutcomeStatus::Applied => "applied",
            OutcomeStatus::SkippedNotFound => "skipped_not_found",
            OutcomeStatus::SkippedInvalid => "skipped_invalid",
            OutcomeStatus::Applying => "applying",
        }
    }

    fn from_db(s: &str) -> Self {
        match s {
            "skipped_not_found" => OutcomeStatus::SkippedNotFound,
            "skipped_invalid" => OutcomeStatus::SkippedInvalid,
            "applying" => OutcomeStatus::Applying,
            // Unknown/legacy values read back as Applied — the pre-status
            // rows were all ordinary applies.
            _ => OutcomeStatus::Applied,
        }
    }
}

impl Default for OutcomeStatus {
    fn default() -> Self {
        OutcomeStatus::Applied
    }
}

/// One applied entry's durable outcome — everything the gateway needs to
/// answer a deduped retry (the original rid), verify the full idempotency
/// key against hash collisions, and rebuild a commit receipt.
#[derive(Debug, Clone, PartialEq)]
pub struct AppliedOutcome {
    pub yrp_index: u64,
    pub term: u64,
    pub tenant_id: i64,
    pub op_id: String,
    /// The protocol claim digest (`LogEntry.key`).
    pub key_hash: Option<u64>,
    /// The FULL client idempotency key (collision verification).
    pub key_str: Option<String>,
    /// Client-visible outcome id, when the mutation has one.
    pub rid: Option<String>,
    /// Per-tenant commit-log index assigned in step 1.
    pub tenant_log_index: u64,
    pub applied_at_unix_micros: i64,
    /// Whether the engine apply took effect or was a deterministic skip.
    pub status: OutcomeStatus,
}

/// Durable applied-index marker + outcome table (`yrp_apply.sqlite`).
pub struct OutcomeStore {
    conn: Mutex<Connection>,
    applied: AtomicU64,
}

impl OutcomeStore {
    pub fn open(path: impl AsRef<Path>) -> Result<Self, String> {
        let conn = Connection::open(path).map_err(|e| format!("open yrp_apply: {e}"))?;
        Self::init(conn)
    }

    pub fn open_in_memory() -> Result<Self, String> {
        let conn = Connection::open_in_memory().map_err(|e| format!("open yrp_apply: {e}"))?;
        Self::init(conn)
    }

    fn init(conn: Connection) -> Result<Self, String> {
        conn.execute_batch(
            "PRAGMA journal_mode=WAL;
             PRAGMA synchronous=FULL;
             CREATE TABLE IF NOT EXISTS yrp_applied (
                 id INTEGER PRIMARY KEY CHECK (id = 1),
                 applied_index INTEGER NOT NULL
             );
             INSERT OR IGNORE INTO yrp_applied (id, applied_index) VALUES (1, 0);
             CREATE TABLE IF NOT EXISTS yrp_outcome (
                 yrp_index INTEGER PRIMARY KEY,
                 term INTEGER NOT NULL,
                 tenant_id INTEGER NOT NULL,
                 op_id TEXT NOT NULL,
                 key_hash INTEGER,
                 key_str TEXT,
                 rid TEXT,
                 tenant_log_index INTEGER NOT NULL,
                 applied_at_unix_micros INTEGER NOT NULL,
                 status TEXT NOT NULL DEFAULT 'applied'
             );
             CREATE INDEX IF NOT EXISTS idx_yrp_outcome_key
                 ON yrp_outcome (key_hash);",
        )
        .map_err(|e| format!("init yrp_apply schema: {e}"))?;

        // Migration: a DB created before the outcome-status column exists
        // gets it added here. Every pre-status row was an ordinary apply,
        // so the column default ('applied') is correct for them.
        let has_status = conn
            .prepare("PRAGMA table_info(yrp_outcome)")
            .map_err(|e| format!("pragma yrp_outcome: {e}"))?
            .query_map([], |r| r.get::<_, String>(1))
            .map_err(|e| format!("pragma rows: {e}"))?
            .filter_map(Result::ok)
            .any(|name| name == "status");
        if !has_status {
            conn.execute(
                "ALTER TABLE yrp_outcome \
                 ADD COLUMN status TEXT NOT NULL DEFAULT 'applied'",
                [],
            )
            .map_err(|e| format!("migrate yrp_outcome status: {e}"))?;
        }
        let applied: i64 = conn
            .query_row(
                "SELECT applied_index FROM yrp_applied WHERE id = 1",
                [],
                |r| r.get(0),
            )
            .map_err(|e| format!("read applied marker: {e}"))?;
        Ok(Self {
            conn: Mutex::new(conn),
            applied: AtomicU64::new(applied as u64),
        })
    }

    /// Highest durably-applied YRP index.
    pub fn applied(&self) -> u64 {
        self.applied.load(Ordering::Acquire)
    }

    /// Record an applied op's outcome AND advance the marker, atomically.
    pub fn record(&self, out: &AppliedOutcome) -> Result<(), String> {
        let mut conn = self.conn.lock();
        let tx = conn.transaction().map_err(|e| format!("outcome tx: {e}"))?;
        Self::insert_row(&tx, out)?;
        tx.execute(
            "UPDATE yrp_applied SET applied_index = MAX(applied_index, ?1) WHERE id = 1",
            [out.yrp_index as i64],
        )
        .map_err(|e| format!("advance marker: {e}"))?;
        tx.commit().map_err(|e| format!("commit outcome tx: {e}"))?;
        self.applied.fetch_max(out.yrp_index, Ordering::AcqRel);
        Ok(())
    }

    /// Record an in-flight (`Applying`) outcome WITHOUT advancing the
    /// marker. Written before a non-replay-safe engine apply so a crash
    /// during that window is detectable on replay instead of silently
    /// re-running the mutation. The later `record` replaces this row
    /// atomically with the final status and the marker advance.
    pub fn record_pending(&self, out: &AppliedOutcome) -> Result<(), String> {
        let mut conn = self.conn.lock();
        let tx = conn.transaction().map_err(|e| format!("pending tx: {e}"))?;
        Self::insert_row(&tx, out)?;
        tx.commit().map_err(|e| format!("commit pending tx: {e}"))?;
        Ok(())
    }

    fn insert_row(tx: &rusqlite::Transaction<'_>, out: &AppliedOutcome) -> Result<(), String> {
        tx.execute(
            "INSERT OR REPLACE INTO yrp_outcome
                 (yrp_index, term, tenant_id, op_id, key_hash, key_str, rid,
                  tenant_log_index, applied_at_unix_micros, status)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10)",
            rusqlite::params![
                out.yrp_index as i64,
                out.term as i64,
                out.tenant_id,
                out.op_id,
                out.key_hash.map(|k| k as i64),
                out.key_str,
                out.rid,
                out.tenant_log_index as i64,
                out.applied_at_unix_micros,
                out.status.as_str(),
            ],
        )
        .map_err(|e| format!("insert outcome: {e}"))?;
        Ok(())
    }

    /// Advance the marker without an outcome row (protocol no-ops).
    pub fn advance(&self, index: u64) -> Result<(), String> {
        let conn = self.conn.lock();
        conn.execute(
            "UPDATE yrp_applied SET applied_index = MAX(applied_index, ?1) WHERE id = 1",
            [index as i64],
        )
        .map_err(|e| format!("advance marker: {e}"))?;
        self.applied.fetch_max(index, Ordering::AcqRel);
        Ok(())
    }

    pub fn lookup_by_index(&self, yrp_index: u64) -> Result<Option<AppliedOutcome>, String> {
        let conn = self.conn.lock();
        Self::query_one(
            &conn,
            "SELECT yrp_index, term, tenant_id, op_id, key_hash, key_str, rid,
                    tenant_log_index, applied_at_unix_micros, status
             FROM yrp_outcome WHERE yrp_index = ?1",
            [yrp_index as i64],
        )
    }

    /// Outcome rows in `(from_exclusive, to_inclusive]`, ascending — the
    /// serve side of Phase C backfill. Contiguity is the caller's to
    /// verify (a gap here means this node cannot fully cover the range and
    /// must refuse rather than serve a partial answer, codex source-
    /// completeness invariant).
    pub fn outcomes_in_range(
        &self,
        from_exclusive: u64,
        to_inclusive: u64,
    ) -> Result<Vec<AppliedOutcome>, String> {
        let conn = self.conn.lock();
        let mut stmt = conn
            .prepare(
                "SELECT yrp_index, term, tenant_id, op_id, key_hash, key_str, rid,
                        tenant_log_index, applied_at_unix_micros, status
                 FROM yrp_outcome
                 WHERE yrp_index > ?1 AND yrp_index <= ?2
                 ORDER BY yrp_index ASC",
            )
            .map_err(|e| format!("prepare range: {e}"))?;
        let rows = stmt
            .query_map([from_exclusive as i64, to_inclusive as i64], |r| {
                Ok(AppliedOutcome {
                    yrp_index: r.get::<_, i64>(0)? as u64,
                    term: r.get::<_, i64>(1)? as u64,
                    tenant_id: r.get(2)?,
                    op_id: r.get(3)?,
                    key_hash: r.get::<_, Option<i64>>(4)?.map(|k| k as u64),
                    key_str: r.get(5)?,
                    rid: r.get(6)?,
                    tenant_log_index: r.get::<_, i64>(7)? as u64,
                    applied_at_unix_micros: r.get(8)?,
                    status: OutcomeStatus::from_db(&r.get::<_, String>(9)?),
                })
            })
            .map_err(|e| format!("query range: {e}"))?;
        let mut out = Vec::new();
        for row in rows {
            out.push(row.map_err(|e| format!("row: {e}"))?);
        }
        Ok(out)
    }

    fn query_one(
        conn: &Connection,
        sql: &str,
        params: impl rusqlite::Params,
    ) -> Result<Option<AppliedOutcome>, String> {
        let mut stmt = conn.prepare(sql).map_err(|e| format!("prepare: {e}"))?;
        let mut rows = stmt
            .query(params)
            .map_err(|e| format!("query outcome: {e}"))?;
        match rows.next().map_err(|e| format!("row: {e}"))? {
            None => Ok(None),
            Some(r) => Ok(Some(AppliedOutcome {
                yrp_index: r.get::<_, i64>(0).map_err(|e| e.to_string())? as u64,
                term: r.get::<_, i64>(1).map_err(|e| e.to_string())? as u64,
                tenant_id: r.get(2).map_err(|e| e.to_string())?,
                op_id: r.get(3).map_err(|e| e.to_string())?,
                key_hash: r
                    .get::<_, Option<i64>>(4)
                    .map_err(|e| e.to_string())?
                    .map(|k| k as u64),
                key_str: r.get(5).map_err(|e| e.to_string())?,
                rid: r.get(6).map_err(|e| e.to_string())?,
                tenant_log_index: r.get::<_, i64>(7).map_err(|e| e.to_string())? as u64,
                applied_at_unix_micros: r.get(8).map_err(|e| e.to_string())?,
                status: OutcomeStatus::from_db(&r.get::<_, String>(9).map_err(|e| e.to_string())?),
            })),
        }
    }
}

/// Wall-clock microseconds, used only for outcome bookkeeping.
fn unix_micros_now() -> i64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_micros() as i64)
        .unwrap_or(0)
}

/// The rid a mutation makes client-visible, when it has one.
fn outcome_rid(m: &MemoryMutation) -> Option<String> {
    match m {
        MemoryMutation::UpsertMemory { rid, .. } => Some(rid.clone()),
        MemoryMutation::TombstoneMemory { rid, .. } => Some(rid.clone()),
        // Retained for operator reconciliation: a correction that hit the
        // crash window is identified by its rid in the outcome row, not
        // just by its log index.
        MemoryMutation::UpdateMemoryPatch { rid, .. } => Some(rid.clone()),
        _ => None,
    }
}

/// Production sink: commit-log + engine + outcome marker, in the order
/// documented at module level.
pub struct EngineApplySink {
    committer: Arc<dyn MutationCommitter>,
    applier: Arc<dyn Applier>,
    outcomes: Arc<OutcomeStore>,
    /// RFC 029: applies `Payload::Control` entries to `control.db`. `None`
    /// on the pure data-plane wiring (tests); `Some` in the production
    /// runtime, where control ops ride the same log + apply marker.
    control: Option<Arc<super::control_op::ControlApplySink>>,
}

impl EngineApplySink {
    pub fn new(
        committer: Arc<dyn MutationCommitter>,
        applier: Arc<dyn Applier>,
        outcomes: Arc<OutcomeStore>,
    ) -> Self {
        Self {
            committer,
            applier,
            outcomes,
            control: None,
        }
    }

    /// Attach the RFC 029 control-plane sink so committed `Payload::Control`
    /// entries are applied to `control.db`. Without it, a control entry is a
    /// fail-stop (a control op reached a node with no control sink wired).
    pub fn with_control(mut self, control: Arc<super::control_op::ControlApplySink>) -> Self {
        self.control = Some(control);
        self
    }
}

#[async_trait::async_trait]
impl ApplySink for EngineApplySink {
    async fn apply(&mut self, index: u64, entry: &LogEntry) -> Result<(), String> {
        let bytes = match &entry.payload {
            // Election no-ops and capability-activation carriers: nothing
            // to apply, just advance the durable marker.
            Payload::Noop => return self.outcomes.advance(index),
            // A Test payload on the production sink is a wiring bug —
            // fail-stop rather than silently skip (contract clause 3).
            Payload::Test(n) => {
                return Err(format!(
                    "Test payload {n} reached production sink at {index}"
                ))
            }
            // RFC 029: control-plane op — apply to control.db, then advance
            // the shared marker. Idempotent apply; an Err fail-stops the
            // whole worker (Invariant 2: never serve stale authorization).
            Payload::Control(b) => {
                let env = super::control_op::ControlEnvelope::decode(b)?;
                self.control
                    .as_ref()
                    .ok_or_else(|| {
                        format!("Payload::Control at {index} but no control sink wired")
                    })?
                    .apply(index, &env)?;
                return self.outcomes.advance(index);
            }
            Payload::Op(b) => b,
        };
        let op = YrpOp::decode(bytes)?;

        // Durable replay detection. If this exact index already has a
        // FINAL recorded outcome, the entry was fully applied before — the
        // commit-log row, the engine effect, and the marker all landed.
        // Skipping here makes replay idempotent for ALL variants (not just
        // the ones whose engine primitive is seq-idempotent), so a re-run
        // after step 3 never re-invokes the engine.
        //
        // An `Applying` row is different: it means a previous attempt
        // appended the commit-log row and wrote its intent but died before
        // the outcome commit, so the engine effect may or may not have
        // landed. `UpdateMemoryPatch` is not replay-safe (each call mints a
        // revision id and timestamp), so replaying it blind could create a
        // duplicate revision on this replica only. Refuse loudly; the
        // full cure is an engine-side deterministic `correct` with a
        // caller-supplied revision id/seq (maintainer API decision).
        match self.outcomes.lookup_by_index(index) {
            Ok(Some(out)) if out.status == OutcomeStatus::Applying => {
                return Err(format!(
                    "ambiguous apply at {index}: prior attempt recorded 'applying' but no \
                     final outcome (crash between engine apply and outcome commit). \
                     Refusing to replay a non-idempotent correction; operator \
                     reconciliation required"
                ))
            }
            Ok(Some(_)) => return self.outcomes.advance(index),
            Ok(None) => {}
            Err(e) => return Err(format!("outcome lookup at {index}: {e}")),
        }

        // Step 1 — durable commit-log append, exactly-once on (tenant, op_id).
        let receipt = match self
            .committer
            .commit(
                op.tenant_id,
                op.mutation.clone(),
                CommitOptions::new().with_op_id(op.op_id),
            )
            .await
        {
            Ok(r) => r,
            // A collision here means a crash-replay carried a DIFFERENT
            // mutation for the same op_id — divergence evidence, fail-stop.
            Err(CommitError::OpIdCollision { op_id, .. }) => {
                return Err(format!("op_id collision during YRP apply: {op_id}"))
            }
            Err(e) => return Err(format!("commit-log append during YRP apply: {e}")),
        };

        // Step 1.5 — intent marker for engine applies that are NOT
        // replay-safe. `UpdateMemoryPatch` mints a fresh revision id and
        // stamps `now()` inside the engine, so a blind replay after a crash
        // would append a second, divergent revision. Writing `Applying`
        // BEFORE the engine call turns that silent duplicate into a
        // detectable, fail-closed halt (see replay detection above). Every
        // other variant's engine primitive is idempotent per rid/seq, so
        // they do not pay this extra write.
        let needs_intent = matches!(&op.mutation, MemoryMutation::UpdateMemoryPatch { .. });
        if needs_intent {
            self.outcomes
                .record_pending(&AppliedOutcome {
                    yrp_index: index,
                    term: entry.term.0,
                    tenant_id: op.tenant_id.0,
                    op_id: op.op_id.to_string(),
                    key_hash: entry.key,
                    key_str: op.idempotency_key.clone(),
                    rid: outcome_rid(&op.mutation),
                    tenant_log_index: receipt.log_index,
                    applied_at_unix_micros: unix_micros_now(),
                    status: OutcomeStatus::Applying,
                })
                .map_err(|e| format!("record apply intent at {index}: {e}"))?;
        }

        // Step 2 — engine apply (live index updates inside). Seq = the
        // GLOBAL yrp index, mirroring openraft's use of the raft index.
        let mut status = OutcomeStatus::Applied;
        match self.applier.apply(op.tenant_id, index, &op.mutation).await {
            Ok(()) => {}
            Err(e) if e.is_idempotent_ok() => {}
            // Deterministic not-found (target rid absent, or forgotten
            // between handler commit and apply). Every replica sees the
            // same absence, so this is a recorded, non-fatal no-op — the
            // marker must advance, never fail-stop the worker.
            Err(ApplyError::SkippedNotFound { message }) => {
                tracing::warn!(
                    index,
                    %message,
                    "YRP apply: correction skipped (rid not found); recorded non-fatal"
                );
                status = OutcomeStatus::SkippedNotFound;
            }
            // Deterministic validation rejection (provenance /
            // confidence_basis): the same recorded, non-fatal posture.
            // The verdict depends only on the request and the target
            // record, so every replica records the identical skip.
            Err(ApplyError::SkippedInvalid { message }) => {
                tracing::warn!(
                    index,
                    %message,
                    "YRP apply: correction skipped (deterministic validation rejection); recorded non-fatal"
                );
                status = OutcomeStatus::SkippedInvalid;
            }
            // Grammar variants without an apply path yet: non-fatal, same
            // posture as the openraft state machine (the commit-log row is
            // the durable truth; the engine wiring lands with its RFC).
            Err(ApplyError::NotYetWired { variant, .. }) => {
                tracing::warn!(
                    variant,
                    index,
                    "YRP apply: mutation not yet wired to engine"
                );
            }
            Err(e) => return Err(format!("engine apply at {index}: {e}")),
        }

        // Step 3 — outcome + marker, atomically, LAST.
        let applied_at = unix_micros_now();
        self.outcomes.record(&AppliedOutcome {
            yrp_index: index,
            term: entry.term.0,
            tenant_id: op.tenant_id.0,
            op_id: op.op_id.to_string(),
            key_hash: entry.key,
            key_str: op.idempotency_key.clone(),
            rid: outcome_rid(&op.mutation),
            tenant_log_index: receipt.log_index,
            applied_at_unix_micros: applied_at,
            status,
        })
    }

    fn durable_applied(&self) -> u64 {
        self.outcomes.applied()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::commit::{LocalSqliteCommitter, OpId};
    use crate::yrp::types::Term;

    fn op_entry(term: u64, key: Option<u64>, op: &YrpOp) -> LogEntry {
        LogEntry {
            term: Term(term),
            payload: Payload::Op(op.encode().unwrap()),
            key,
            activate: None,
        }
    }

    fn sample_op(key: Option<&str>) -> YrpOp {
        YrpOp {
            tenant_id: TenantId::new(1),
            op_id: OpId::new_random(),
            mutation: MemoryMutation::UpsertMemory {
                rid: "rid-sink-test".into(),
                text: "sink test".into(),
                memory_type: "semantic".into(),
                importance: 0.5,
                valence: 0.0,
                half_life: 168.0,
                metadata: serde_json::json!({}),
                namespace: "ns".into(),
                certainty: 1.0,
                domain: "work".into(),
                source: "user".into(),
                emotional_state: None,
                embedding: Some(vec![0.1, 0.2]),
                extracted_entities: vec![],
                created_at_unix_micros: Some(1),
                embedding_model: Some("default".into()),
            },
            idempotency_key: key.map(String::from),
        }
    }

    /// The crash-replay property end-to-end: applying the same index
    /// twice (as after a crash between engine apply and marker) yields
    /// ONE commit-log row, ONE outcome, and the same receipt fields.
    #[tokio::test]
    async fn replay_of_same_index_is_idempotent() {
        let committer: Arc<dyn MutationCommitter> =
            Arc::new(LocalSqliteCommitter::open_in_memory().unwrap());
        let applier: Arc<dyn Applier> = Arc::new(crate::commit::LocalApplier::new());
        let outcomes = Arc::new(OutcomeStore::open_in_memory().unwrap());
        let mut sink = EngineApplySink::new(committer.clone(), applier, outcomes.clone());

        let op = sample_op(Some("k1"));
        let key = Some(crate::yrp::op::claim_key_for_idempotency(
            op.tenant_id,
            "k1",
        ));
        let entry = op_entry(3, key, &op);

        sink.apply(5, &entry).await.expect("first apply");
        assert_eq!(sink.durable_applied(), 5);
        let first = outcomes.lookup_by_index(5).unwrap().expect("outcome");
        assert_eq!(first.rid.as_deref(), Some("rid-sink-test"));
        assert_eq!(first.key_str.as_deref(), Some("k1"));
        assert_eq!(first.tenant_log_index, 1);

        // Crash-replay: same index, same entry.
        sink.apply(5, &entry).await.expect("replay apply");
        let again = outcomes.lookup_by_index(5).unwrap().expect("outcome");
        assert_eq!(first.tenant_log_index, again.tenant_log_index);
        assert_eq!(
            committer.high_watermark(op.tenant_id).await.unwrap(),
            1,
            "replay must not append a second commit-log row"
        );
    }

    /// Noop entries advance the marker without an outcome row; the marker
    /// survives reopen (recovered `durable_applied`).
    #[tokio::test]
    async fn noop_advances_marker_and_marker_is_durable() {
        let dir = tempfile::TempDir::new().unwrap();
        let path = dir.path().join("yrp_apply.sqlite");
        {
            let committer: Arc<dyn MutationCommitter> =
                Arc::new(LocalSqliteCommitter::open_in_memory().unwrap());
            let applier: Arc<dyn Applier> = Arc::new(crate::commit::LocalApplier::new());
            let outcomes = Arc::new(OutcomeStore::open(&path).unwrap());
            let mut sink = EngineApplySink::new(committer, applier, outcomes.clone());
            let noop = LogEntry {
                term: Term(1),
                payload: Payload::Noop,
                key: None,
                activate: None,
            };
            sink.apply(1, &noop).await.unwrap();
            assert_eq!(sink.durable_applied(), 1);
            assert!(outcomes.lookup_by_index(1).unwrap().is_none());
        }
        let reopened = OutcomeStore::open(&path).unwrap();
        assert_eq!(reopened.applied(), 1, "marker must survive restart");
    }

    /// Applier stub: returns a fixed result and counts how many times the
    /// engine apply was actually invoked. Used to prove the skip and
    /// durable-replay properties without a real engine.
    struct FixedApplier {
        result: Result<(), ApplyError>,
        calls: std::sync::atomic::AtomicUsize,
    }

    impl FixedApplier {
        fn new(result: Result<(), ApplyError>) -> Self {
            Self {
                result,
                calls: std::sync::atomic::AtomicUsize::new(0),
            }
        }
        fn calls(&self) -> usize {
            self.calls.load(std::sync::atomic::Ordering::SeqCst)
        }
    }

    #[async_trait::async_trait]
    impl Applier for FixedApplier {
        async fn apply(
            &self,
            _tenant_id: TenantId,
            _log_index: u64,
            _mutation: &MemoryMutation,
        ) -> Result<(), ApplyError> {
            self.calls.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            self.result.clone()
        }

        async fn applied_high_watermark(&self, _tenant_id: TenantId) -> Result<u64, ApplyError> {
            Ok(0)
        }
    }

    /// Issue #82 review, blocking item 1: a deterministic not-found must be
    /// a RECORDED, non-fatal outcome at apply time. It must advance the
    /// marker (not fail-stop the worker), and the skip must be visible in
    /// the durable outcome row.
    #[tokio::test]
    async fn deterministic_not_found_is_recorded_non_fatal_skip() {
        let committer: Arc<dyn MutationCommitter> =
            Arc::new(LocalSqliteCommitter::open_in_memory().unwrap());
        let applier = Arc::new(FixedApplier::new(Err(ApplyError::SkippedNotFound {
            message: "correct(does-not-exist): memory not found: memory: does-not-exist".into(),
        })));
        let applier_dyn: Arc<dyn Applier> = applier.clone();
        let outcomes = Arc::new(OutcomeStore::open_in_memory().unwrap());
        let mut sink = EngineApplySink::new(committer.clone(), applier_dyn, outcomes.clone());

        let op = sample_op(Some("k-skip"));
        let key = Some(crate::yrp::op::claim_key_for_idempotency(
            op.tenant_id,
            "k-skip",
        ));
        let entry = op_entry(4, key, &op);

        // The load-bearing assertion: apply() returns Ok (no fail-stop) for
        // a not-found correction.
        sink.apply(8, &entry)
            .await
            .expect("a deterministic not-found must not fail-stop apply");
        assert_eq!(sink.durable_applied(), 8, "marker advanced past the skip");
        let out = outcomes
            .lookup_by_index(8)
            .unwrap()
            .expect("skip is a recorded outcome, not a gap");
        assert_eq!(out.status, OutcomeStatus::SkippedNotFound);
        assert_eq!(applier.calls(), 1, "engine apply was attempted once");
        // The log row is still durable: the entry is a recorded no-op.
        assert_eq!(committer.high_watermark(op.tenant_id).await.unwrap(), 1);
    }

    /// PR #119 maintainer decision (Dec 14 2026): a deterministic
    /// validation rejection gets the same recorded, non-fatal treatment
    /// as a not-found, under its own status so the gateway can answer
    /// the client 400 (invalid request) instead of conflating it with
    /// a missing target.
    #[tokio::test]
    async fn deterministic_validation_rejection_is_recorded_non_fatal_skip() {
        let committer: Arc<dyn MutationCommitter> =
            Arc::new(LocalSqliteCommitter::open_in_memory().unwrap());
        let applier = Arc::new(FixedApplier::new(Err(ApplyError::SkippedInvalid {
            message: "correct(rid-1): provenance inconsistent at confidence_basis: unknown confidence_basis 'bogus'".into(),
        })));
        let applier_dyn: Arc<dyn Applier> = applier.clone();
        let outcomes = Arc::new(OutcomeStore::open_in_memory().unwrap());
        let mut sink = EngineApplySink::new(committer.clone(), applier_dyn, outcomes.clone());

        let op = sample_op(Some("k-invalid"));
        let key = Some(crate::yrp::op::claim_key_for_idempotency(
            op.tenant_id,
            "k-invalid",
        ));
        let entry = op_entry(4, key, &op);

        sink.apply(9, &entry)
            .await
            .expect("a deterministic validation rejection must not fail-stop apply");
        assert_eq!(sink.durable_applied(), 9, "marker advanced past the skip");
        let out = outcomes
            .lookup_by_index(9)
            .unwrap()
            .expect("skip is a recorded outcome, not a gap");
        assert_eq!(out.status, OutcomeStatus::SkippedInvalid);
        assert_eq!(out.status.as_str(), "skipped_invalid");
        assert_eq!(applier.calls(), 1, "engine apply was attempted once");
        assert_eq!(committer.high_watermark(op.tenant_id).await.unwrap(), 1);
    }

    /// Issue #82 review, non-blocking: the replay window. Once the outcome
    /// row is durable, replaying the same index must NOT re-invoke the
    /// engine (this is the durable replacement for the in-memory `seen`
    /// set). A residual window — crash between engine apply and the
    /// outcome write — needs the engine-side deterministic `correct`.
    #[tokio::test]
    async fn replay_after_recorded_outcome_does_not_reinvoke_applier() {
        let committer: Arc<dyn MutationCommitter> =
            Arc::new(LocalSqliteCommitter::open_in_memory().unwrap());
        let applier = Arc::new(FixedApplier::new(Ok(())));
        let applier_dyn: Arc<dyn Applier> = applier.clone();
        let outcomes = Arc::new(OutcomeStore::open_in_memory().unwrap());
        let mut sink = EngineApplySink::new(committer.clone(), applier_dyn, outcomes.clone());

        let op = sample_op(Some("k-replay"));
        let key = Some(crate::yrp::op::claim_key_for_idempotency(
            op.tenant_id,
            "k-replay",
        ));
        let entry = op_entry(2, key, &op);

        sink.apply(9, &entry).await.expect("first apply");
        assert_eq!(applier.calls(), 1);

        // Simulate a crash-replay after the outcome was recorded (fresh
        // sink over the same durable stores): the applier must NOT run
        // again, and no second commit-log row may appear.
        sink.apply(9, &entry).await.expect("replay apply");
        assert_eq!(
            applier.calls(),
            1,
            "durable outcome must prevent a second engine apply on replay"
        );
        assert_eq!(
            committer.high_watermark(op.tenant_id).await.unwrap(),
            1,
            "replay must not append a second commit-log row"
        );
    }

    /// Issue #82 review, non-blocking: the one window durable replay cannot
    /// resolve — a crash after the engine apply started but before the final
    /// outcome row landed. The sink leaves an `applying` intent row, so a
    /// replay must fail CLOSED (operator reconciliation) instead of
    /// re-running a `correct` that mints a fresh revision id on every call.
    #[tokio::test]
    async fn replay_over_ambiguous_pending_outcome_refuses_instead_of_duplicating() {
        let committer: Arc<dyn MutationCommitter> =
            Arc::new(LocalSqliteCommitter::open_in_memory().unwrap());
        let applier = Arc::new(FixedApplier::new(Ok(())));
        let applier_dyn: Arc<dyn Applier> = applier.clone();
        let outcomes = Arc::new(OutcomeStore::open_in_memory().unwrap());
        let mut sink = EngineApplySink::new(committer.clone(), applier_dyn, outcomes.clone());

        let op = sample_op(Some("k-ambiguous"));
        let key = Some(crate::yrp::op::claim_key_for_idempotency(
            op.tenant_id,
            "k-ambiguous",
        ));
        let entry = op_entry(2, key, &op);

        // What the previous process left behind: the commit-log row and the
        // intent marker, then the crash.
        outcomes
            .record_pending(&AppliedOutcome {
                yrp_index: 11,
                term: entry.term.0,
                tenant_id: op.tenant_id.0,
                op_id: op.op_id.to_string(),
                key_hash: entry.key,
                key_str: op.idempotency_key.clone(),
                rid: Some("rid-sink-test".into()),
                tenant_log_index: 1,
                applied_at_unix_micros: 0,
                status: OutcomeStatus::Applying,
            })
            .unwrap();

        let err = sink
            .apply(11, &entry)
            .await
            .expect_err("ambiguous replay must fail closed, not re-apply");
        assert!(err.contains("ambiguous apply"), "unexpected error: {err}");
        assert_eq!(applier.calls(), 0, "engine must not be invoked again");
        assert_eq!(
            committer.high_watermark(op.tenant_id).await.unwrap(),
            0,
            "refused replay must not append a commit-log row"
        );
    }

    /// `UpdateMemoryPatch` must persist its `applying` intent BEFORE the
    /// engine call and replace it with the final status afterwards. The
    /// stub asserts what it sees at engine-apply time; the test then
    /// checks the row the replay path will read.
    struct IntentAssertingApplier {
        outcomes: Arc<OutcomeStore>,
        saw_applying: std::sync::atomic::AtomicBool,
    }

    #[async_trait::async_trait]
    impl Applier for IntentAssertingApplier {
        async fn apply(
            &self,
            _tenant_id: TenantId,
            log_index: u64,
            _mutation: &MemoryMutation,
        ) -> Result<(), ApplyError> {
            let pending = self
                .outcomes
                .lookup_by_index(log_index)
                .unwrap()
                .expect("intent row must exist before the engine apply");
            self.saw_applying.store(
                pending.status == OutcomeStatus::Applying,
                std::sync::atomic::Ordering::SeqCst,
            );
            Ok(())
        }

        async fn applied_high_watermark(&self, _tenant_id: TenantId) -> Result<u64, ApplyError> {
            Ok(0)
        }
    }

    #[tokio::test]
    async fn correct_apply_writes_intent_before_engine_and_final_status_after() {
        let committer: Arc<dyn MutationCommitter> =
            Arc::new(LocalSqliteCommitter::open_in_memory().unwrap());
        let outcomes = Arc::new(OutcomeStore::open_in_memory().unwrap());
        let applier = Arc::new(IntentAssertingApplier {
            outcomes: outcomes.clone(),
            saw_applying: std::sync::atomic::AtomicBool::new(false),
        });
        let applier_dyn: Arc<dyn Applier> = applier.clone();
        let mut sink = EngineApplySink::new(committer, applier_dyn, outcomes.clone());

        let op = YrpOp {
            tenant_id: TenantId::new(1),
            op_id: OpId::new_random(),
            mutation: MemoryMutation::UpdateMemoryPatch {
                rid: "rid-correct-test".into(),
                text: None,
                importance: Some(0.9),
                valence: None,
                certainty: None,
                metadata_patch: None,
                reason: Some("user_request".into()),
            },
            idempotency_key: None,
        };
        let entry = op_entry(3, None, &op);

        sink.apply(12, &entry).await.expect("patch apply");
        assert!(
            applier
                .saw_applying
                .load(std::sync::atomic::Ordering::SeqCst),
            "the engine call must see the applying intent row"
        );
        let out = outcomes
            .lookup_by_index(12)
            .unwrap()
            .expect("final outcome");
        assert_eq!(out.status, OutcomeStatus::Applied);
        assert_eq!(
            sink.durable_applied(),
            12,
            "final record advances the marker"
        );
    }
    /// Exactly the reviewer's probe, but against the production sink with a
    /// real engine: `EngineApplySink` over `EngineApplier`, fed an
    /// `UpdateMemoryPatch` for a rid that does not exist. Before this fix it
    /// returned Err and fail-stopped the apply worker; it must now return Ok,
    /// advance the marker, and record the skip.
    #[tokio::test]
    async fn real_engine_missing_rid_probe_does_not_fail_stop_the_sink() {
        struct OneEngine(Arc<yantrikdb::YantrikDB>);
        impl crate::commit::EngineResolver for OneEngine {
            fn resolve(&self, _t: TenantId) -> Result<Arc<yantrikdb::YantrikDB>, ApplyError> {
                Ok(self.0.clone())
            }
        }

        let dir = tempfile::TempDir::new().unwrap();
        let db_path = dir.path().join("probe.db");
        let engine = Arc::new(
            yantrikdb::YantrikDB::new(db_path.to_str().unwrap(), 4).expect("engine opens"),
        );

        let committer: Arc<dyn MutationCommitter> =
            Arc::new(LocalSqliteCommitter::open_in_memory().unwrap());
        let applier: Arc<dyn Applier> = Arc::new(crate::commit::EngineApplier::new(Arc::new(
            OneEngine(engine.clone()),
        )));
        let outcomes = Arc::new(OutcomeStore::open_in_memory().unwrap());
        let mut sink = EngineApplySink::new(committer.clone(), applier, outcomes.clone());

        let op = YrpOp {
            tenant_id: TenantId::new(1),
            op_id: OpId::new_random(),
            mutation: MemoryMutation::UpdateMemoryPatch {
                rid: "does-not-exist".into(),
                text: None,
                importance: Some(0.5),
                valence: None,
                certainty: None,
                metadata_patch: None,
                reason: Some("user_request".into()),
            },
            idempotency_key: None,
        };
        let entry = op_entry(1, None, &op);

        sink.apply(7, &entry)
            .await
            .expect("a missing rid must not fail-stop the YRP sink");
        assert_eq!(sink.durable_applied(), 7, "marker advanced past the skip");
        let out = outcomes.lookup_by_index(7).unwrap().expect("recorded");
        assert_eq!(out.status, OutcomeStatus::SkippedNotFound);
        assert_eq!(out.rid.as_deref(), Some("does-not-exist"));
        // The commit-log row is still durable: a permanent, deterministic no-op.
        assert_eq!(committer.high_watermark(op.tenant_id).await.unwrap(), 1);
    }
}
