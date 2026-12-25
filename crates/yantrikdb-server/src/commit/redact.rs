//! Removes the content of erased memories from this node's own logs
//! (issue #126).
//!
//! `forget` erases a memory's content from the engine's store. The server
//! keeps a second copy of everything that was written: the commit log, and in
//! YRP mode the replicated log. This module empties those copies.
//!
//! ## The rule
//!
//! The engine decides. Whatever it has erased (`memories.erased_at` is set) is
//! emptied in the logs. That covers the memory that was forgotten, those
//! erased along with it (the sources of a summary), the ones the engine erases
//! when it first opens an older store, and those that arrive already erased
//! through sync. Memories that were only taken out of use, such as the loser
//! of a conflict or a replaced skill, keep their text in the engine and so in
//! the logs.
//!
//! Every node does this for itself. Nothing about it is replicated.
//!
//! ## What an emptied entry looks like
//!
//! The entry stays, with its index, operation id, kind and rid, so nobody ever
//! sees a hole. See [`MemoryMutation::redacted`] for what is removed. A
//! follower that receives one skips it.
//!
//! ## When
//!
//! Shortly after a forget, once a minute for anything erased some other way,
//! and a full pass at startup and every ten minutes. The full pass picks up
//! what an interrupted run left behind.
//!
//! ## What it does not reach
//!
//! Backups, disk blocks the file system freed when `yrp.state` was replaced,
//! copies of `yrp.state` a quarantine preserved, and nodes that never come
//! back.

use std::collections::HashMap;
use std::sync::Arc;
use std::time::{Duration, Instant};

use tokio::sync::Notify;
use yantrikdb::YantrikDB;

use super::{CommitObserver, MemoryMutation, TenantId};

/// Between a forget reaching the commit log and the pass that follows it: the
/// engine applies the forget after the log write.
const SETTLE: Duration = Duration::from_millis(500);
const IDLE: Duration = Duration::from_secs(60);
const FULL_EVERY: Duration = Duration::from_secs(600);

/// A log that keeps copies of memory content.
pub trait ContentLog: Send + Sync {
    /// Empty the entries of these memories. Entries that are already empty
    /// and rids without entries are not an error. Returns how many entries
    /// were emptied, or handed over to be.
    fn redact(&self, tenant_id: TenantId, rids: &[String]) -> Result<usize, String>;
}

/// Wakes the redactor when a forget is committed on this node.
#[derive(Default)]
pub struct ForgetSignal(Notify);

impl CommitObserver for ForgetSignal {
    fn after_commit(&self, _tenant_id: TenantId, mutation: &MemoryMutation) {
        if mutation.tombstoned_rid().is_some() {
            self.0.notify_one();
        }
    }
}

type LoadedEngines = Box<dyn Fn() -> Vec<(TenantId, Arc<YantrikDB>)> + Send + Sync>;

pub struct LogRedactor {
    logs: Vec<Arc<dyn ContentLog>>,
    /// The engines this node has open. One that is not open is handled by the
    /// full pass that follows its opening; the engine itself does not erase
    /// anything before that either.
    engines: LoadedEngines,
    signal: Arc<ForgetSignal>,
}

/// How far one tenant has been processed.
struct Progress {
    /// Newest `erased_at` seen.
    since: f64,
    full_at: Instant,
}

impl LogRedactor {
    pub fn new(
        logs: Vec<Arc<dyn ContentLog>>,
        engines: impl Fn() -> Vec<(TenantId, Arc<YantrikDB>)> + Send + Sync + 'static,
        signal: Arc<ForgetSignal>,
    ) -> Self {
        Self {
            logs,
            engines: Box::new(engines),
            signal,
        }
    }

    pub fn spawn(self) -> tokio::task::JoinHandle<()> {
        tokio::spawn(async move {
            let this = Arc::new(self);
            let mut progress: HashMap<TenantId, Progress> = HashMap::new();
            loop {
                let worker = Arc::clone(&this);
                progress = match tokio::task::spawn_blocking(move || {
                    worker.pass(&mut progress);
                    progress
                })
                .await
                {
                    Ok(p) => p,
                    Err(e) => {
                        tracing::error!(error = %e, "log redaction pass failed; starting over");
                        HashMap::new()
                    }
                };
                tokio::select! {
                    _ = this.signal.0.notified() => tokio::time::sleep(SETTLE).await,
                    _ = tokio::time::sleep(IDLE) => {}
                }
            }
        })
    }

    /// One pass over every open engine.
    fn pass(&self, progress: &mut HashMap<TenantId, Progress>) {
        for (tenant, engine) in (self.engines)() {
            let full = progress
                .get(&tenant)
                .is_none_or(|p| p.full_at.elapsed() >= FULL_EVERY);
            let since = match progress.get(&tenant) {
                Some(p) if !full => p.since,
                _ => f64::MIN,
            };
            match self.redact_tenant(tenant, &engine, since) {
                Ok(newest) => {
                    let p = progress.entry(tenant).or_insert(Progress {
                        since: f64::MIN,
                        full_at: Instant::now(),
                    });
                    p.since = p.since.max(newest);
                    if full {
                        p.full_at = Instant::now();
                    }
                }
                Err(e) => {
                    // Forget how far we got, so the next pass is a full one.
                    progress.remove(&tenant);
                    tracing::warn!(
                        tenant_id = tenant.0,
                        error = %e,
                        "forgotten content is still in this node's logs; will retry"
                    );
                }
            }
        }
    }

    /// Empty the entries of everything erased at or after `since`. Returns
    /// the newest erase time seen.
    fn redact_tenant(
        &self,
        tenant: TenantId,
        engine: &YantrikDB,
        since: f64,
    ) -> Result<f64, String> {
        let erased = erased_since(engine, since)?;
        let newest = erased.iter().fold(since, |m, (_, at)| m.max(*at));
        let rids: Vec<String> = erased.into_iter().map(|(rid, _)| rid).collect();
        for log in &self.logs {
            let n = log.redact(tenant, &rids)?;
            if n > 0 {
                tracing::info!(
                    tenant_id = tenant.0,
                    entries = n,
                    "emptied log entries of forgotten memories"
                );
            }
        }
        Ok(newest)
    }
}

fn erased_since(engine: &YantrikDB, since: f64) -> Result<Vec<(String, f64)>, String> {
    let conn = engine.conn();
    let mut stmt = conn
        .prepare_cached("SELECT rid, erased_at FROM memories WHERE erased_at >= ?1")
        .map_err(|e| format!("prepare erased memories: {e}"))?;
    let rows = stmt
        .query_map([since], |r| Ok((r.get(0)?, r.get(1)?)))
        .map_err(|e| format!("query erased memories: {e}"))?;
    rows.collect::<Result<_, _>>()
        .map_err(|e| format!("read erased memories: {e}"))
}
