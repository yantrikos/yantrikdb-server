//! Migration 005 — support for emptying the log entries of erased memories
//! (issue #126). See [`crate::commit::redact`].
//!
//! - `redacted_at_unix_micros`: when the entry's content was removed; NULL
//!   while it is still there.
//! - A partial index from `(tenant_id, rid)` to the entries that can carry
//!   content and still do. The rid lives inside the JSON payload, so it is an
//!   index on an expression. Entries leave the index once they are redacted.
//!
//! Id 4 was used by an openraft migration that no longer exists, see
//! [`super`].

use rusqlite::{Error, Transaction};

use super::Migration;

/// The rid inside a payload. The index and the lookup must use the very same
/// expression, or SQLite does not use the index. An unreadable payload gives
/// NULL instead of failing the migration.
pub const RID_EXPR: &str = "CASE WHEN json_valid(CAST(payload AS TEXT)) \
     THEN json_extract(CAST(payload AS TEXT), '$.rid') END";

/// Entries that still carry a memory's content.
pub const HAS_CONTENT: &str =
    "redacted_at_unix_micros IS NULL AND op_kind IN ('UpsertMemory', 'UpdateMemoryPatch')";

pub struct M005;

impl Migration for M005 {
    fn id(&self) -> u32 {
        5
    }

    fn name(&self) -> &'static str {
        "log_redaction"
    }

    fn up(&self, tx: &Transaction<'_>) -> Result<(), Error> {
        tx.execute_batch(&format!(
            "ALTER TABLE memory_commit_log ADD COLUMN redacted_at_unix_micros INTEGER;
             CREATE INDEX IF NOT EXISTS idx_memory_commit_log_content_rid
                 ON memory_commit_log (tenant_id, {RID_EXPR})
                 WHERE {HAS_CONTENT};"
        ))
    }
}
