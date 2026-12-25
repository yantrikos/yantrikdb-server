//! What happens to a [`Command`] that writes, on a YRP node (issue #131).
//!
//! Only what goes through the replicated log exists on every node. A command
//! that is run directly on the leader's engine is stored there and nowhere
//! else: the client gets its confirmation, and the next leader knows nothing
//! about it. So on a YRP node every command is one of
//!
//! - **replicated**: turned into a mutation and proposed;
//! - **node-local**: derived or bookkeeping state that each node may have for
//!   itself. The answer says `"replicated": false`;
//! - **refused**: what a user wrote and expects to find again, but which has
//!   no mutation yet. No answer is better than a wrong confirmation.
//!
//! The match has no catch-all arm, so a new command does not compile until
//! someone has decided this for it.

use serde_json::{json, Value};

use crate::command::Command;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Route {
    Read,
    Replicated,
    NodeLocal,
    /// With what the client tried to do.
    Refused(&'static str),
}

pub fn route(cmd: &Command) -> Route {
    match cmd {
        Command::Remember { .. }
        | Command::RememberBatch { .. }
        | Command::Forget { .. }
        | Command::Relate { .. } => Route::Replicated,

        // Merging hides memories on one node; the others keep showing them.
        Command::Think {
            run_consolidation: true,
            ..
        } => Route::Refused("merging memories (run_consolidation)"),
        // Writes conflicts, triggers and patterns, found by looking at the
        // memories, which every node has.
        Command::Think { .. } => Route::NodeLocal,
        Command::SessionStart { .. } | Command::SessionEnd { .. } => Route::NodeLocal,
        // Marks a conflict as settled and leaves both memories alone.
        Command::Resolve { strategy, .. } if strategy == "keep_both" => Route::NodeLocal,

        Command::Resolve { .. } => Route::Refused("settling a conflict in favour of one memory"),
        Command::IngestClaim { .. } | Command::IngestClaimWithLineage { .. } => {
            Route::Refused("adding a claim")
        }
        Command::AddAlias { .. } => Route::Refused("adding an alias"),
        Command::RecordMoveEvent { .. } => Route::Refused("recording a move event"),
        // `/v1/databases` and the admin route propose a control entry.
        Command::CreateDb { .. } => Route::Refused("creating a database over the wire protocol"),

        Command::Recall { .. }
        | Command::Edges { .. }
        | Command::Conflicts { .. }
        | Command::GetClaims { .. }
        | Command::Personality
        | Command::Stats
        | Command::ListDb
        | Command::Ping
        | Command::GetMobility { .. }
        | Command::GetContest { .. }
        | Command::ListFlaggedPropositions { .. } => Route::Read,
    }
}

/// The text of a refusal.
pub fn refusal(what: &str) -> String {
    format!(
        "{what} is not available on a YRP cluster yet: it would be stored on this node only and \
         be lost when another node takes over (issue #131)"
    )
}

/// Mark the answer of a node-local write.
pub fn mark_node_local(mut answer: Value) -> Value {
    if let Some(fields) = answer.as_object_mut() {
        fields.insert("replicated".into(), json!(false));
    }
    answer
}
