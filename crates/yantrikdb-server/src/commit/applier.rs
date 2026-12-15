//! `Applier` — the trait that drives mutations into engine state.
//!
//! ## Why this exists (RFC 010 PR-6 §1)
//!
//! Today's `MutationCommitter::commit` conflates two responsibilities:
//! durably appending the mutation to a log, and applying it to engine
//! state. PR-6 splits these so the same Applier implementation runs on
//! both leader and follower.
//!
//! - On a single-node deployment, `LocalSqliteSubmitter::submit` calls
//!   `Applier::apply` synchronously after the log insert.
//! - On a cluster, `RaftSubmitter::submit` (PR 6.4) returns once the
//!   entry is durable on majority quorum; the openraft state machine's
//!   `apply_to_state_machine` callback then calls `Applier::apply` on
//!   every node — including followers that received the entry via
//!   append-entries.
//!
//! This is the structural enforcement of "every node applies the same
//! mutation to the same state." Combined with PR 6.2's deterministic
//! mutations (which carry materialized embedding + extracted entities +
//! server-assigned timestamps), follower apply is byte-deterministic.
//!
//! ## Scope of PR 6.1 (this file)
//!
//! PR 6.1 ships the trait shape and a placeholder `LocalApplier` that
//! tracks applied `(tenant_id, log_index)` pairs in-memory for
//! idempotency tests. The real engine wiring — calls into
//! `yantrikdb::YantrikDB` for `UpsertMemory`, `TombstoneMemory`,
//! `UpsertEntityEdge`, `DeleteEntityEdge` — lands in PR 6.4 (handler
//! migration), once the engine API surface lands the
//! `record_with_rid`-style methods that deterministic mutations need.
//!
//! Until PR 6.4: handlers continue to call `engine.record()` directly.
//! `Applier` is unused on the production hot path. The trait shape is
//! what PR 6.1 commits to.

use std::collections::HashSet;
use std::sync::Arc;

use async_trait::async_trait;
use parking_lot::Mutex;
use thiserror::Error;
use yantrikdb::YantrikDB;

use super::mutation::{MemoryMutation, TenantId};

/// Apply errors. Distinct from `CommitError` because apply is a
/// downstream phase: by the time we're applying, the entry is already
/// durable in the log. Any non-transient error here means the state
/// machine has diverged or is about to — callers SHOULD treat it as
/// cause for shutdown rather than retry.
#[derive(Debug, Clone, PartialEq, Error)]
pub enum ApplyError {
    /// The mutation variant exists in the grammar but the apply path
    /// isn't wired yet. PR 6.1 returns this for every variant; PR 6.4
    /// wires `UpsertMemory` / `TombstoneMemory` / `UpsertEntityEdge` /
    /// `DeleteEntityEdge` to real engine calls.
    #[error("apply path for `{variant}` not yet wired (planned in {planned_pr})")]
    NotYetWired {
        variant: &'static str,
        planned_pr: &'static str,
    },

    /// Replay-detection: this `(tenant_id, log_index)` was already
    /// applied. Idempotent — callers MAY treat this as success.
    /// `LocalApplier` returns this on duplicate `apply` calls.
    #[error("(tenant {tenant_id}, log_index {log_index}) already applied")]
    AlreadyApplied { tenant_id: TenantId, log_index: u64 },

    /// The mutation is well-formed but engine-side execution failed.
    /// In production this is a hard error: the log entry is durable
    /// but the state machine couldn't apply it. Treat as divergence
    /// risk and shut down the node rather than continuing.
    #[error("engine apply failed: {message}")]
    EngineFailure { message: String },
}

impl ApplyError {
    /// Stable label for metrics. No user data — safe for Prometheus.
    pub fn metric_label(&self) -> &'static str {
        match self {
            ApplyError::NotYetWired { .. } => "not_yet_wired",
            ApplyError::AlreadyApplied { .. } => "already_applied",
            ApplyError::EngineFailure { .. } => "engine_failure",
        }
    }

    /// `true` for errors that callers MAY safely treat as success
    /// (the apply effectively happened or doesn't need to happen).
    pub fn is_idempotent_ok(&self) -> bool {
        matches!(self, ApplyError::AlreadyApplied { .. })
    }
}

/// The trait every state-machine apply backend implements.
///
/// Contract:
/// - **Deterministic.** Given identical input mutation, every node
///   produces identical engine state. PR 6.2 enforces this at the
///   mutation grammar level (materialized embedding/entities/timestamps);
///   the Applier MUST NOT introduce nondeterminism (no random ids, no
///   wall-clock reads, no embedder calls).
/// - **Idempotent on `(tenant_id, log_index)`.** Replaying the same
///   entry yields the same state. Implementations track a high
///   watermark per tenant and return `ApplyError::AlreadyApplied`
///   for duplicates. Callers (snapshot replay, append-entries with
///   already-applied entries) treat that as success.
/// - **Errors are catastrophic.** Any non-`AlreadyApplied` error
///   diverges the state machine. Implementations SHOULD log loudly
///   and the caller SHOULD raise a node-level health alarm.
#[async_trait]
pub trait Applier: Send + Sync {
    /// Apply a single committed mutation to engine state.
    async fn apply(
        &self,
        tenant_id: TenantId,
        log_index: u64,
        mutation: &MemoryMutation,
    ) -> Result<(), ApplyError>;

    /// High watermark: the largest `log_index` this Applier has applied
    /// for `tenant_id`. Returns 0 if no entries have been applied.
    /// Used by snapshot/replay code to skip already-applied entries.
    async fn applied_high_watermark(&self, tenant_id: TenantId) -> Result<u64, ApplyError>;
}

/// In-memory replay-detection LocalApplier scaffold.
///
/// PR 6.1 scope: tracks `(tenant_id, log_index)` pairs that have been
/// applied so the idempotency contract is exercised by tests. Real
/// engine integration (`yantrikdb::YantrikDB::record_with_rid`,
/// `tombstone`, `upsert_entity_edge`, `delete_entity_edge`) lands in
/// PR 6.4.
///
/// Until then, every apply call returns `ApplyError::NotYetWired` for
/// the engine-mutating variants — except on duplicate replay, which
/// returns `AlreadyApplied` (caller treats as ok).
pub struct LocalApplier {
    /// Set of `(tenant_id, log_index)` pairs already seen by `apply`.
    /// Cheap in-memory cache; no persistence in PR 6.1 because the
    /// production hot path doesn't go through Applier yet.
    seen: Arc<Mutex<HashSet<(TenantId, u64)>>>,
}

impl Default for LocalApplier {
    fn default() -> Self {
        Self::new()
    }
}

impl LocalApplier {
    pub fn new() -> Self {
        Self {
            seen: Arc::new(Mutex::new(HashSet::new())),
        }
    }
}

#[async_trait]
impl Applier for LocalApplier {
    async fn apply(
        &self,
        tenant_id: TenantId,
        log_index: u64,
        mutation: &MemoryMutation,
    ) -> Result<(), ApplyError> {
        // Replay detection first — duplicate apply is a normal case
        // (snapshot install, log replay) and must be a fast no-op.
        {
            let mut seen = self.seen.lock();
            if !seen.insert((tenant_id, log_index)) {
                return Err(ApplyError::AlreadyApplied {
                    tenant_id,
                    log_index,
                });
            }
        }

        // Real engine wiring lands in PR 6.4. Until then, the trait
        // shape is exercised but the engine isn't touched.
        Err(ApplyError::NotYetWired {
            variant: mutation.variant_name(),
            planned_pr: "RFC 010 PR-6.4",
        })
    }

    async fn applied_high_watermark(&self, tenant_id: TenantId) -> Result<u64, ApplyError> {
        let seen = self.seen.lock();
        Ok(seen
            .iter()
            .filter(|(t, _)| *t == tenant_id)
            .map(|(_, idx)| *idx)
            .max()
            .unwrap_or(0))
    }
}

/// Map a `TenantId` to the engine that owns its data.
///
/// Decoupled from `EngineApplier` (rather than holding `Arc<TenantPool>`
/// directly) so tests can inject mocks. Production wiring uses an impl
/// over the existing [`crate::tenant_pool::TenantPool`].
pub trait EngineResolver: Send + Sync {
    /// Return the engine handle for `tenant_id`, or
    /// [`ApplyError::EngineFailure`] if resolution fails. Engine
    /// resolution failure during apply is catastrophic — the entry is
    /// already durable in the log but the state machine has nowhere to
    /// apply it. Caller raises a node-level health alarm.
    fn resolve(&self, tenant_id: TenantId) -> Result<Arc<YantrikDB>, ApplyError>;
}

/// Real-engine [`Applier`] for RFC 010 PR-6.4.
///
/// Resolves `tenant_id` → `Arc<YantrikDB>` via the injected
/// [`EngineResolver`], then dispatches each [`MemoryMutation`] variant
/// to the corresponding deterministic engine primitive
/// (`record_with_rid`, `tombstone_with_rid`, `upsert_entity_edge_with_id`,
/// `delete_entity_edge_with_id`) — all of which take `Some(log_index)`
/// as the seq, satisfying the engine v0.6.7 contract.
///
/// Idempotency: same `(tenant_id, log_index)` returns
/// [`ApplyError::AlreadyApplied`] without invoking the engine. Snapshot
/// install + log replay overlap is the normal trigger.
///
/// Engine API is synchronous; `apply` wraps the dispatch in
/// `tokio::task::spawn_blocking` so the tokio runtime worker isn't held
/// across HNSW or SQLite work.
pub struct EngineApplier {
    resolver: Arc<dyn EngineResolver>,
    /// `(tenant_id, log_index)` pairs whose engine apply COMPLETED.
    /// This is the only set [`Applier::applied_high_watermark`] reads:
    /// an index earns its entry here only on a successful apply.
    seen: Arc<Mutex<HashSet<(TenantId, u64)>>>,
    /// `(tenant_id, log_index)` pairs with an apply currently running.
    /// Kept separate from `seen` so an in-flight index neither advances
    /// the watermark nor answers a concurrent duplicate with
    /// `AlreadyApplied` — the in-flight attempt may still fail, and
    /// acking the duplicate would acknowledge a write that never
    /// landed. A duplicate that finds its index here gets a retryable
    /// [`ApplyError::EngineFailure`] instead (issue #123 review).
    in_flight: Arc<Mutex<HashSet<(TenantId, u64)>>>,
}

impl EngineApplier {
    pub fn new(resolver: Arc<dyn EngineResolver>) -> Self {
        Self {
            resolver,
            seen: Arc::new(Mutex::new(HashSet::new())),
            in_flight: Arc::new(Mutex::new(HashSet::new())),
        }
    }
}

#[async_trait]
impl Applier for EngineApplier {
    async fn apply(
        &self,
        tenant_id: TenantId,
        log_index: u64,
        mutation: &MemoryMutation,
    ) -> Result<(), ApplyError> {
        // Replay detection FIRST — a completed duplicate (snapshot
        // install, log replay) must be a fast no-op before we even
        // touch the engine. An index that is merely IN FLIGHT is not
        // a duplicate: refuse it with a retryable error and let the
        // caller retry once the in-flight attempt settles (it lands
        // in `seen` on success, or frees the index on failure).
        // Answering AlreadyApplied here would acknowledge a write
        // whose apply may still fail — the callers that treat
        // AlreadyApplied as success would ack a write that never
        // landed (issue #123 review).
        {
            let mut in_flight = self.in_flight.lock();
            if self.seen.lock().contains(&(tenant_id, log_index)) {
                return Err(ApplyError::AlreadyApplied {
                    tenant_id,
                    log_index,
                });
            }
            if !in_flight.insert((tenant_id, log_index)) {
                return Err(ApplyError::EngineFailure {
                    message: format!(
                        "apply of (tenant {tenant_id}, log_index {log_index}) is already \
                         in flight; retry once the in-flight apply settles"
                    ),
                });
            }
        }

        // Issue #123: the in-flight claim above is not a completion
        // record, and it must be settled on EVERY exit path —
        // including cancellation of this future. The settle therefore
        // does not live only in this async body: the success/failure
        // transition runs inside the `spawn_blocking` closure below,
        // which runs to completion even if this future is dropped
        // while awaiting it (dropping a JoinHandle detaches the
        // blocking task; it does not abort it). The steps before the
        // closure is spawned are synchronous — no await point — so
        // their releases cannot be skipped by cancellation either.
        // Only a successful apply moves the index into `seen`; any
        // failure frees it, so a retry re-attempts the engine call
        // instead of being swallowed as AlreadyApplied, and
        // `applied_high_watermark` never reports an index whose
        // effects are missing.
        let engine = match self.resolver.resolve(tenant_id) {
            Ok(engine) => engine,
            Err(e) => {
                self.in_flight.lock().remove(&(tenant_id, log_index));
                return Err(e);
            }
        };
        let mutation = mutation.clone();
        let seen = self.seen.clone();
        let in_flight = self.in_flight.clone();

        // Engine API is sync (parking_lot internal). Don't hold a tokio
        // worker across SQLite + HNSW work.
        let outcome = tokio::task::spawn_blocking(move || -> Result<(), ApplyError> {
            let result = apply_to_engine(&engine, log_index, &mutation);
            // Settle the claim HERE, inside the blocking task: on
            // success the index graduates to `seen`; on failure the
            // claim is released so a retry re-attempts the engine
            // call. Running this in the closure is what makes the
            // rollback cancellation-proof (issue #123 review).
            {
                let mut in_flight = in_flight.lock();
                in_flight.remove(&(tenant_id, log_index));
                if result.is_ok() {
                    seen.lock().insert((tenant_id, log_index));
                }
            }
            result
        })
        .await;

        match outcome {
            Ok(result) => result,
            Err(join_err) => {
                // The closure itself failed to complete (a panic in
                // the engine call): its settle step may not have run.
                // Release the claim so the index is not poisoned, and
                // surface the failure.
                self.in_flight.lock().remove(&(tenant_id, log_index));
                Err(ApplyError::EngineFailure {
                    message: format!("spawn_blocking join: {join_err}"),
                })
            }
        }
    }

    async fn applied_high_watermark(&self, tenant_id: TenantId) -> Result<u64, ApplyError> {
        let seen = self.seen.lock();
        Ok(seen
            .iter()
            .filter(|(t, _)| *t == tenant_id)
            .map(|(_, idx)| *idx)
            .max()
            .unwrap_or(0))
    }
}

/// Dispatch a single mutation against the engine. Pulled out as a free
/// function so test mocks can call it without spinning up a tokio
/// runtime, and so the dispatch logic is testable in isolation.
fn apply_to_engine(
    engine: &YantrikDB,
    log_index: u64,
    mutation: &MemoryMutation,
) -> Result<(), ApplyError> {
    match mutation {
        MemoryMutation::UpsertMemory {
            rid,
            text,
            memory_type,
            importance,
            valence,
            half_life,
            namespace,
            certainty,
            domain,
            source,
            emotional_state,
            embedding,
            metadata,
            extracted_entities,
            created_at_unix_micros,
            embedding_model,
        } => {
            let emb = embedding
                .as_deref()
                .ok_or_else(|| ApplyError::EngineFailure {
                    message: format!(
                        "UpsertMemory rid={} missing embedding — leader did not materialize \
                     before commit (PR 6.2 contract violation)",
                        rid
                    ),
                })?;
            let entities_ref: Vec<&str> = extracted_entities.iter().map(String::as_str).collect();
            let created_at = created_at_unix_micros.unwrap_or(0);
            let model = embedding_model.as_deref().unwrap_or("default");

            // engine.record_with_rid signature (engine v0.10):
            //   (..., seq: Option<u64>, admission: WriteAdmission)
            //
            // `WriteAdmission::Admitted` is REQUIRED here and is the whole
            // reason the arg exists (yantrikdb-core 4a.6b). This is the
            // consensus-committed apply path: the op was already provenance-
            // gated once at the leader's ORIGIN ingress before it entered the
            // raft log. Passing `Origin` would re-gate it on *every* node, so
            // each follower would reject the leader's committed write; our
            // contract turns that into `EngineFailure` (not idempotent-ok),
            // which halts the node's apply path — a cluster-wide wedge, not a
            // soft failure. `Admitted` says "already admitted upstream, do not
            // re-gate". A genuine ORIGIN write (a new write, not a replicated
            // apply) must NOT use this path.
            engine
                .record_with_rid(
                    rid,
                    text,
                    memory_type,
                    *importance,
                    *valence,
                    *half_life,
                    metadata,
                    emb,
                    namespace,
                    *certainty,
                    domain,
                    source,
                    emotional_state.as_deref(),
                    created_at,
                    &entities_ref,
                    model,
                    Some(log_index),
                    yantrikdb::provenance::WriteAdmission::Admitted,
                )
                .map_err(|e| ApplyError::EngineFailure {
                    message: format!("record_with_rid({rid}): {e}"),
                })?;
            Ok(())
        }
        MemoryMutation::TombstoneMemory {
            rid,
            reason,
            requested_at_unix_micros,
            namespace,
        } => {
            // namespace defaults to "" on legacy v1.0/v1.1 payloads.
            // Engine 0.6.7 tolerates empty namespace by falling back to
            // a memory-row lookup; emit a trace-level info log so
            // operators can see legacy bleed-through during snapshot
            // install per yantrikdb-core's note in msg 15489f0a.
            let ns = if namespace.is_empty() {
                tracing::info!(
                    rid,
                    log_index,
                    "TombstoneMemory legacy v1.0/v1.1 payload — namespace empty, engine will resolve from row"
                );
                ""
            } else {
                namespace.as_str()
            };
            engine
                .tombstone_with_rid(
                    rid,
                    ns,
                    reason.as_deref(),
                    *requested_at_unix_micros,
                    Some(log_index),
                )
                .map_err(|e| ApplyError::EngineFailure {
                    message: format!("tombstone_with_rid({rid}): {e}"),
                })?;
            Ok(())
        }
        MemoryMutation::UpsertEntityEdge {
            edge_id,
            src,
            dst,
            rel_type,
            weight,
            namespace,
        } => {
            // engine.upsert_entity_edge_with_id (engine 0.6.7) requires
            // a created_at_unix_micros: i64 between namespace and seq.
            // UpsertEntityEdge mutation grammar doesn't carry one today;
            // pass 0 (engine treats as "use current wall clock"). This
            // is a determinism gap the cluster recovers from since edge
            // timestamps don't feed HNSW. Future wire 1.3 adds the
            // field for stricter byte-determinism on edges.
            engine
                .upsert_entity_edge_with_id(
                    edge_id,
                    src,
                    dst,
                    rel_type,
                    *weight,
                    namespace,
                    0,
                    Some(log_index),
                )
                .map_err(|e| ApplyError::EngineFailure {
                    message: format!("upsert_entity_edge_with_id({edge_id}): {e}"),
                })?;
            Ok(())
        }
        MemoryMutation::DeleteEntityEdge {
            edge_id,
            namespace,
            requested_at_unix_micros,
        } => {
            let ns = if namespace.is_empty() {
                tracing::info!(
                    edge_id,
                    log_index,
                    "DeleteEntityEdge legacy v1.0/v1.1 payload — namespace empty"
                );
                ""
            } else {
                namespace.as_str()
            };
            engine
                .delete_entity_edge_with_id(edge_id, ns, *requested_at_unix_micros, Some(log_index))
                .map_err(|e| ApplyError::EngineFailure {
                    message: format!("delete_entity_edge_with_id({edge_id}): {e}"),
                })?;
            Ok(())
        }
        // Variants whose RFCs haven't shipped — rejected at apply time
        // exactly as before.
        MemoryMutation::UpdateMemoryPatch { .. } => Err(ApplyError::NotYetWired {
            variant: "UpdateMemoryPatch",
            planned_pr: "RFC 011-A correct semantics",
        }),
        MemoryMutation::PurgeMemory { .. } => Err(ApplyError::NotYetWired {
            variant: "PurgeMemory",
            planned_pr: "RFC 011 PR-3",
        }),
        MemoryMutation::TenantConfigPatch { .. } => Err(ApplyError::NotYetWired {
            variant: "TenantConfigPatch",
            planned_pr: "RFC 021 PR-2",
        }),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::commit::mutation::OpId;
    use serde_json::json;

    fn upsert_memory(rid: &str) -> MemoryMutation {
        MemoryMutation::UpsertMemory {
            rid: rid.to_string(),
            text: "hello".into(),
            memory_type: "semantic".into(),
            importance: 0.5,
            valence: 0.0,
            half_life: 86400.0,
            namespace: "test".into(),
            certainty: 1.0,
            domain: "general".into(),
            source: "test".into(),
            emotional_state: None,
            embedding: None,
            extracted_entities: vec![],
            created_at_unix_micros: None,
            embedding_model: None,
            metadata: json!({}),
        }
    }

    fn tombstone(rid: &str) -> MemoryMutation {
        MemoryMutation::TombstoneMemory {
            rid: rid.to_string(),
            reason: None,
            requested_at_unix_micros: 0,
            namespace: String::new(),
        }
    }

    #[tokio::test]
    async fn first_apply_returns_not_yet_wired() {
        // PR 6.1 scope: real engine wiring is PR 6.4. Until then every
        // first apply returns NotYetWired so callers see the gap loudly.
        let applier = LocalApplier::new();
        let err = applier
            .apply(TenantId::new(1), 1, &upsert_memory("rid-1"))
            .await
            .unwrap_err();
        assert!(matches!(err, ApplyError::NotYetWired { .. }));
        assert_eq!(err.metric_label(), "not_yet_wired");
    }

    #[tokio::test]
    async fn duplicate_apply_is_idempotent() {
        // The non-negotiable contract: replaying the same (tenant, log_index)
        // is detected and reported as AlreadyApplied (which callers treat
        // as success).
        let applier = LocalApplier::new();
        let m = upsert_memory("rid-1");
        let _ = applier.apply(TenantId::new(1), 1, &m).await;
        let err = applier.apply(TenantId::new(1), 1, &m).await.unwrap_err();
        assert!(matches!(err, ApplyError::AlreadyApplied { .. }));
        assert!(err.is_idempotent_ok());
    }

    #[tokio::test]
    async fn different_log_index_same_tenant_is_not_duplicate() {
        let applier = LocalApplier::new();
        let m1 = upsert_memory("rid-1");
        let m2 = upsert_memory("rid-2");
        let e1 = applier.apply(TenantId::new(1), 1, &m1).await.unwrap_err();
        let e2 = applier.apply(TenantId::new(1), 2, &m2).await.unwrap_err();
        // Both are first-time applies → NotYetWired, not AlreadyApplied.
        assert!(matches!(e1, ApplyError::NotYetWired { .. }));
        assert!(matches!(e2, ApplyError::NotYetWired { .. }));
    }

    #[tokio::test]
    async fn same_log_index_different_tenant_is_not_duplicate() {
        // (tenant_id, log_index) is the dedup key — log_index alone is
        // not unique across tenants because each tenant has its own log.
        let applier = LocalApplier::new();
        let m = upsert_memory("rid-1");
        let e1 = applier.apply(TenantId::new(1), 1, &m).await.unwrap_err();
        let e2 = applier.apply(TenantId::new(2), 1, &m).await.unwrap_err();
        assert!(matches!(e1, ApplyError::NotYetWired { .. }));
        assert!(matches!(e2, ApplyError::NotYetWired { .. }));
    }

    #[tokio::test]
    async fn watermark_tracks_per_tenant_max() {
        let applier = LocalApplier::new();
        assert_eq!(
            applier
                .applied_high_watermark(TenantId::new(1))
                .await
                .unwrap(),
            0
        );

        // Even though apply returns NotYetWired, the watermark is updated
        // before the engine call — replay detection is the load-bearing
        // contract, not engine success.
        let m = upsert_memory("rid-1");
        let _ = applier.apply(TenantId::new(1), 7, &m).await;
        let _ = applier.apply(TenantId::new(1), 3, &m).await;
        let _ = applier.apply(TenantId::new(2), 9, &m).await;

        assert_eq!(
            applier
                .applied_high_watermark(TenantId::new(1))
                .await
                .unwrap(),
            7
        );
        assert_eq!(
            applier
                .applied_high_watermark(TenantId::new(2))
                .await
                .unwrap(),
            9
        );
        assert_eq!(
            applier
                .applied_high_watermark(TenantId::new(99))
                .await
                .unwrap(),
            0
        );
    }

    #[tokio::test]
    async fn tombstone_variant_routes_through_apply() {
        // Variant dispatch is the trait's job — tombstones and upserts
        // both land in the same apply() but the variant_name() shows
        // up in the NotYetWired error so callers can tell which
        // engine method PR 6.4 needs to wire.
        let applier = LocalApplier::new();
        let err = applier
            .apply(TenantId::new(1), 1, &tombstone("rid-1"))
            .await
            .unwrap_err();
        match err {
            ApplyError::NotYetWired { variant, .. } => {
                assert_eq!(variant, "TombstoneMemory");
            }
            other => panic!("expected NotYetWired, got {other:?}"),
        }
    }

    #[test]
    fn apply_error_metric_labels_are_stable() {
        // Dashboards key on these strings.
        assert_eq!(
            ApplyError::NotYetWired {
                variant: "x",
                planned_pr: "y"
            }
            .metric_label(),
            "not_yet_wired"
        );
        assert_eq!(
            ApplyError::AlreadyApplied {
                tenant_id: TenantId::new(1),
                log_index: 1
            }
            .metric_label(),
            "already_applied"
        );
        assert_eq!(
            ApplyError::EngineFailure {
                message: "x".into()
            }
            .metric_label(),
            "engine_failure"
        );
    }

    #[test]
    fn is_idempotent_ok_classification() {
        // AlreadyApplied is the ONLY error a caller should silently
        // swallow as success — duplicate apply during replay/snapshot
        // is normal. Everything else is a real failure.
        assert!(ApplyError::AlreadyApplied {
            tenant_id: TenantId::new(1),
            log_index: 1
        }
        .is_idempotent_ok());
        assert!(!ApplyError::NotYetWired {
            variant: "x",
            planned_pr: "y"
        }
        .is_idempotent_ok());
        assert!(!ApplyError::EngineFailure {
            message: "x".into()
        }
        .is_idempotent_ok());
    }

    /// Resolver that always hands back the same real engine.
    struct StaticResolver {
        engine: Arc<YantrikDB>,
    }

    impl EngineResolver for StaticResolver {
        fn resolve(&self, _tenant_id: TenantId) -> Result<Arc<YantrikDB>, ApplyError> {
            Ok(self.engine.clone())
        }
    }

    /// Resolver whose first `resolve` fails (engine pool momentarily
    /// unavailable) and succeeds afterwards.
    struct FailOnceResolver {
        engine: Arc<YantrikDB>,
        failed: std::sync::atomic::AtomicBool,
    }

    impl EngineResolver for FailOnceResolver {
        fn resolve(&self, _tenant_id: TenantId) -> Result<Arc<YantrikDB>, ApplyError> {
            if !self.failed.swap(true, std::sync::atomic::Ordering::SeqCst) {
                return Err(ApplyError::EngineFailure {
                    message: "resolver unavailable (test)".into(),
                });
            }
            Ok(self.engine.clone())
        }
    }

    /// Resolver whose FIRST `resolve` blocks until the test releases
    /// it, so a test can hold an apply in flight (claim taken, engine
    /// call not yet run) and observe concurrent behavior
    /// deterministically. Later resolves pass through.
    struct GatedResolver {
        engine: Arc<YantrikDB>,
        calls: std::sync::atomic::AtomicUsize,
        entered: std::sync::atomic::AtomicBool,
        gate: Arc<(std::sync::Mutex<bool>, std::sync::Condvar)>,
    }

    impl GatedResolver {
        fn new(engine: Arc<YantrikDB>) -> Self {
            Self {
                engine,
                calls: std::sync::atomic::AtomicUsize::new(0),
                entered: std::sync::atomic::AtomicBool::new(false),
                gate: Arc::new((std::sync::Mutex::new(false), std::sync::Condvar::new())),
            }
        }

        /// True once the first apply is parked inside `resolve`.
        fn entered(&self) -> bool {
            self.entered.load(std::sync::atomic::Ordering::SeqCst)
        }

        fn release(&self) {
            let (lock, cvar) = &*self.gate;
            *lock.lock().unwrap() = true;
            cvar.notify_all();
        }
    }

    impl EngineResolver for GatedResolver {
        fn resolve(&self, _tenant_id: TenantId) -> Result<Arc<YantrikDB>, ApplyError> {
            if self.calls.fetch_add(1, std::sync::atomic::Ordering::SeqCst) == 0 {
                self.entered
                    .store(true, std::sync::atomic::Ordering::SeqCst);
                let (lock, cvar) = &*self.gate;
                let mut released = lock.lock().unwrap();
                while !*released {
                    released = cvar.wait(released).unwrap();
                }
            }
            Ok(self.engine.clone())
        }
    }

    async fn wait_until_entered(resolver: &GatedResolver) {
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        while !resolver.entered() {
            assert!(
                std::time::Instant::now() < deadline,
                "first apply never reached the gated resolve"
            );
            tokio::time::sleep(std::time::Duration::from_millis(10)).await;
        }
    }

    fn real_engine(dir: &tempfile::TempDir) -> Arc<YantrikDB> {
        let path = dir.path().join("engine.db");
        Arc::new(YantrikDB::new(path.to_str().expect("utf8 path"), 2).expect("engine opens"))
    }

    fn upsert_with_embedding(rid: &str) -> MemoryMutation {
        let mut m = upsert_memory(rid);
        if let MemoryMutation::UpsertMemory { embedding, .. } = &mut m {
            *embedding = Some(vec![0.1, 0.2]);
        }
        m
    }

    #[tokio::test]
    async fn failed_engine_apply_is_not_seen_and_retry_applies() {
        // Issue #123 regression: an apply whose engine call fails must
        // NOT mark the index seen. Before the fix, the seen insert ran
        // first, so the retry below returned AlreadyApplied and the
        // watermark advanced past an index that was never applied.
        let dir = tempfile::tempdir().expect("tempdir");
        let applier = EngineApplier::new(Arc::new(StaticResolver {
            engine: real_engine(&dir),
        }));
        let tenant = TenantId::new(1);

        // (a) The engine call fails: an UpsertMemory without a
        // materialized embedding is an EngineFailure inside the apply
        // path (PR 6.2 contract violation), after resolution succeeds.
        let bad = upsert_memory("rid-123");
        let err = applier.apply(tenant, 5, &bad).await.unwrap_err();
        assert!(
            matches!(err, ApplyError::EngineFailure { .. }),
            "expected EngineFailure, got {err:?}"
        );

        // (c) The watermark must not advance past the unapplied index.
        assert_eq!(
            applier.applied_high_watermark(tenant).await.unwrap(),
            0,
            "failed apply must not move the watermark"
        );

        // (b) A retry of the same index applies for real — it must not
        // be swallowed as AlreadyApplied.
        let good = upsert_with_embedding("rid-123");
        applier
            .apply(tenant, 5, &good)
            .await
            .expect("retry of a failed apply must reach the engine");
        assert_eq!(applier.applied_high_watermark(tenant).await.unwrap(), 5);

        // Only now is the index a duplicate.
        let err = applier.apply(tenant, 5, &good).await.unwrap_err();
        assert!(matches!(err, ApplyError::AlreadyApplied { .. }));
    }

    #[tokio::test]
    async fn failed_resolve_is_not_seen_and_retry_applies() {
        // Issue #123, resolver leg: a resolve failure happens after
        // the seen insert in the old shape, so it poisoned the index
        // the same way. The rollback covers it too.
        let dir = tempfile::tempdir().expect("tempdir");
        let applier = EngineApplier::new(Arc::new(FailOnceResolver {
            engine: real_engine(&dir),
            failed: std::sync::atomic::AtomicBool::new(false),
        }));
        let tenant = TenantId::new(1);
        let good = upsert_with_embedding("rid-123-resolve");

        let err = applier.apply(tenant, 3, &good).await.unwrap_err();
        assert!(matches!(err, ApplyError::EngineFailure { .. }));
        assert_eq!(applier.applied_high_watermark(tenant).await.unwrap(), 0);

        applier
            .apply(tenant, 3, &good)
            .await
            .expect("retry after a failed resolve must reach the engine");
        assert_eq!(applier.applied_high_watermark(tenant).await.unwrap(), 3);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn in_flight_duplicate_gets_retryable_error_not_already_applied() {
        // Issue #123 review: while an apply is running, its index is
        // a claim, not a completion. The watermark must not report
        // it, and a concurrent duplicate must not be answered
        // AlreadyApplied (both production callers treat that as
        // success) — if the in-flight attempt then failed, the
        // duplicate's caller would have acked a write that never
        // landed. The duplicate gets a retryable EngineFailure.
        let dir = tempfile::tempdir().expect("tempdir");
        let resolver = Arc::new(GatedResolver::new(real_engine(&dir)));
        let applier = Arc::new(EngineApplier::new(resolver.clone()));
        let tenant = TenantId::new(1);
        let good = upsert_with_embedding("rid-inflight");

        // Park the first apply inside resolve: claim held, no engine
        // call yet.
        let first = {
            let applier = applier.clone();
            let good = good.clone();
            tokio::spawn(async move { applier.apply(tenant, 9, &good).await })
        };
        wait_until_entered(&resolver).await;

        // In flight is not applied: the watermark stays at 0.
        assert_eq!(
            applier.applied_high_watermark(tenant).await.unwrap(),
            0,
            "an in-flight index must not advance the watermark"
        );

        // The concurrent duplicate is refused, retryably — never
        // AlreadyApplied.
        let err = applier.apply(tenant, 9, &good).await.unwrap_err();
        match &err {
            ApplyError::EngineFailure { message } => {
                assert!(
                    message.contains("in flight"),
                    "duplicate error must name the in-flight state: {message}"
                );
            }
            other => panic!("expected retryable EngineFailure, got {other:?}"),
        }
        assert!(
            !err.is_idempotent_ok(),
            "an in-flight duplicate must not be treatable as success"
        );

        // Release: the first apply lands for real.
        resolver.release();
        first
            .await
            .expect("first apply task")
            .expect("first apply succeeds once released");
        assert_eq!(applier.applied_high_watermark(tenant).await.unwrap(), 9);

        // Only NOW is the index a duplicate.
        let err = applier.apply(tenant, 9, &good).await.unwrap_err();
        assert!(matches!(err, ApplyError::AlreadyApplied { .. }));
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn dropped_apply_future_still_releases_failed_claim() {
        // Issue #123 review: if the apply future is dropped while it
        // awaits spawn_blocking (e.g. the single-node submit is
        // dropped on a client disconnect), the rollback that used to
        // live in the async body never ran, and a failed engine call
        // left the index poisoned. The settle now runs inside the
        // blocking closure, which runs to completion detached — so
        // after a dropped future, a retry must reach the engine.
        let dir = tempfile::tempdir().expect("tempdir");
        let resolver = Arc::new(GatedResolver::new(real_engine(&dir)));
        let applier = Arc::new(EngineApplier::new(resolver.clone()));
        let tenant = TenantId::new(1);

        // The doomed attempt: an apply whose engine call WILL fail
        // (no materialized embedding), parked in resolve first so the
        // abort lands while the future is live.
        let bad = upsert_memory("rid-cancel");
        let doomed = {
            let applier = applier.clone();
            tokio::spawn(async move { applier.apply(tenant, 4, &bad).await })
        };
        wait_until_entered(&resolver).await;
        doomed.abort();
        resolver.release();

        // The detached blocking task settles the failed claim. Poll a
        // retry: it may briefly see the in-flight refusal, but it
        // must eventually apply for real — never AlreadyApplied and
        // never stuck.
        let good = upsert_with_embedding("rid-cancel");
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
        loop {
            match applier.apply(tenant, 4, &good).await {
                Ok(()) => break,
                Err(ApplyError::EngineFailure { ref message }) if message.contains("in flight") => {
                    assert!(
                        std::time::Instant::now() < deadline,
                        "claim was never released after the apply future was dropped"
                    );
                    tokio::time::sleep(std::time::Duration::from_millis(50)).await;
                }
                Err(e) => panic!("unexpected error while retrying a dropped apply: {e:?}"),
            }
        }
        assert_eq!(applier.applied_high_watermark(tenant).await.unwrap(), 4);
    }

    // Compile-time pin: the OpId import keeps mutation.rs and the
    // applier in lock-step. If OpId moves or its public interface
    // changes, this trips.
    #[allow(dead_code)]
    fn _op_id_compile_check() {
        let _ = OpId::new_random();
    }
}
