//! Chaos gate (saga 237): mechanical proof, not vibes — the cluster-mode
//! release gate the v0.8.18 regression made mandatory.
//!
//! Every scenario runs REAL servers over real localhost HTTP with real
//! persistence, then breaks something and asserts the two properties the
//! whole protocol exists for:
//! - **never-double-write**: a key acked with rid R answers R forever;
//! - **never-lost-ack**: a 200 survives kills, partitions, and rejoins.
//!
//! Faults are injected at the receive seam (`FaultRegistry::verdict` in
//! the `/v1/yrp/msg` route) — the codex-D1 design: externally
//! controllable, restart-surviving, exercising the production HTTP path.

use serde_json::json;

use super::testkit::*;
use crate::debug::FaultKind;

/// Retry a keyed write (same key + same text) and assert it answers the
/// ORIGINAL rid as a silent HIT — on whichever node currently leads.
async fn assert_dedupes_everywhere(
    nodes: &[&TestNode],
    key: &str,
    text: &str,
    emb: &serde_json::Value,
    expected_rid: &str,
) {
    let (rid, _) = keyed_write_until_accepted(nodes, key, text, emb).await;
    assert_eq!(
        rid, expected_rid,
        "key {key} answered a DIFFERENT rid after chaos — double-write"
    );
}

/// Kill the leader mid-stream under keyed write load. Acked writes must
/// dedupe to their original rid on the new leader; nothing double-writes;
/// the restarted node catches up live.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn kill_leader_under_keyed_load_never_double_writes() {
    let _serial = serial_guard().await;
    let (nodes, _tmps) = spawn_cluster(3, ClusterSpec::default()).await;
    let mut live: Vec<TestNode> = nodes;
    let emb = embedding(0.3);

    // Phase 1: writes while healthy.
    let all: Vec<&TestNode> = live.iter().collect();
    let mut rids = Vec::new();
    for i in 0..5 {
        let (rid, _) = keyed_write_until_accepted(
            &all,
            &format!("chaos-k{i}"),
            &format!("chaos replicated memory {i}"),
            &emb,
        )
        .await;
        rids.push(rid);
    }

    // Kill the current leader.
    let leader_idx = wait_leader(&live.iter().collect::<Vec<_>>()).await;
    let dead = live.remove(leader_idx).kill().await;

    // Phase 2: writes against the survivors (forces re-election).
    let survivors: Vec<&TestNode> = live.iter().collect();
    for i in 5..10 {
        let (rid, _) = keyed_write_until_accepted(
            &survivors,
            &format!("chaos-k{i}"),
            &format!("chaos replicated memory {i}"),
            &emb,
        )
        .await;
        rids.push(rid);
    }

    // EVERY acked key — from before and after the kill — dedupes to its
    // original rid on the surviving cluster.
    for i in 0..10 {
        assert_dedupes_everywhere(
            &survivors,
            &format!("chaos-k{i}"),
            &format!("chaos replicated memory {i}"),
            &emb,
            &rids[i],
        )
        .await;
    }

    // The killed ex-leader restarts from disk and converges live.
    let revived = dead.restart().await;
    wait_for_recall(&revived, &emb, &rids[9]).await;
}

/// Partition the leader from the majority: its writes stall (never
/// commit), the majority elects, and on heal the stale leader is fenced,
/// truncates, and adopts canonical history — retries dedupe, nothing
/// leaks.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn partition_and_heal_fences_stale_leader() {
    let _serial = serial_guard().await;
    let (nodes, _tmps) = spawn_cluster(3, ClusterSpec::default()).await;
    let emb = embedding(1.1);
    let all: Vec<&TestNode> = nodes.iter().collect();
    let leader_idx = wait_leader(&all).await;
    let leader_id = nodes[leader_idx].node_id as u32;
    let others: Vec<u32> = nodes
        .iter()
        .filter(|n| n.node_id as u32 != leader_id)
        .map(|n| n.node_id as u32)
        .collect();

    // Full cut, injected at every RECEIVER's registry.
    for n in &nodes {
        n.state.fault_registry.inject(
            FaultKind::Partition {
                side_a: vec![leader_id],
                side_b: others.clone(),
            },
            None,
        );
    }

    // A write fired at the partitioned leader must never report success —
    // fire-and-forget with a short client timeout; the claim may sit
    // tentative and is expected to be truncated on heal OR re-executed
    // cleanly on retry (both are correct; double-success is not).
    let doomed = reqwest::Client::builder()
        .timeout(std::time::Duration::from_secs(2))
        .build()
        .unwrap()
        .post(format!("{}/v1/remember", nodes[leader_idx].base))
        .bearer_auth(&nodes[leader_idx].token)
        .json(&json!({
            "text": "doomed partition write",
            "embedding": emb,
            "idempotency_key": "chaos-doomed",
        }))
        .send()
        .await;
    assert!(
        doomed.is_err() || !doomed.unwrap().status().is_success(),
        "a partitioned leader must not ack a write"
    );

    // Majority side elects and commits.
    let majority: Vec<&TestNode> = nodes
        .iter()
        .filter(|n| n.node_id as u32 != leader_id)
        .collect();
    let (rid_k, _) =
        keyed_write_until_accepted(&majority, "chaos-part-k", "canonical partition write", &emb)
            .await;

    // Heal.
    for n in &nodes {
        n.state.fault_registry.clear();
    }

    // The canonical write dedupes cluster-wide; the ex-leader converges
    // to it live (its tentative suffix truncated in favor of canon).
    assert_dedupes_everywhere(
        &all,
        "chaos-part-k",
        "canonical partition write",
        &emb,
        &rid_k,
    )
    .await;
    wait_for_recall(&nodes[leader_idx], &emb, &rid_k).await;

    // The doomed key resolves EXACTLY-ONCE post-heal: first retry gets
    // some rid, second retry gets the same one.
    let (rid_d1, _) =
        keyed_write_until_accepted(&all, "chaos-doomed", "doomed partition write", &emb).await;
    assert_dedupes_everywhere(
        &all,
        "chaos-doomed",
        "doomed partition write",
        &emb,
        &rid_d1,
    )
    .await;
}

/// Whether the node kept a copy of its old state, as it does on entering
/// quarantine.
fn preserved_state(node: &TestNode) -> bool {
    std::fs::read_dir(&node.data_dir)
        .unwrap()
        .filter_map(|e| e.ok())
        .any(|e| {
            e.file_name()
                .to_string_lossy()
                .starts_with("yrp.preserved-")
        })
}

/// Torn replication state boots QUARANTINED (fail closed, health says
/// so), then rejoins via a quorum-authorized grant and resumes as a
/// follower — the CT 141 posture, live end to end.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn torn_state_boots_quarantined_then_rejoins_via_grant() {
    let _serial = serial_guard().await;
    let (nodes, _tmps) = spawn_cluster(3, ClusterSpec::default()).await;
    let emb = embedding(2.2);
    let all: Vec<&TestNode> = nodes.iter().collect();
    let (_rid_a, _) =
        keyed_write_until_accepted(&all, "chaos-torn-a", "pre-tear write", &emb).await;

    // Kill node 3 and tear its replication state (NOT its engine data).
    let mut live = nodes;
    let victim_idx = live
        .iter()
        .position(|n| n.node_id == 3 && !n.handle.is_leader())
        .unwrap_or_else(|| {
            live.iter()
                .position(|n| !n.handle.is_leader())
                .expect("some follower")
        });
    let victim_id = live[victim_idx].node_id as u32;
    let dead = live.remove(victim_idx).kill().await;
    std::fs::write(dead.data_dir.join("yrp.state"), b"CORRUPT GARBAGE BYTES").unwrap();

    // Meanwhile the cluster keeps committing.
    let survivors: Vec<&TestNode> = live.iter().collect();
    let (rid_b, _) =
        keyed_write_until_accepted(&survivors, "chaos-torn-b", "post-tear write", &emb).await;

    // Isolate the victim BEFORE restarting it: its rejoin Requests are
    // dropped at every survivor's receive seam, so no grant can arrive.
    // This both removes the observation race (on a fast machine the very
    // first rejoin retry heals within milliseconds) and proves the
    // stronger property: quarantine HOLDS under repeated retries until a
    // quorum-authorized grant actually lands (fail closed, not
    // fail-until-lucky).
    let survivor_ids: Vec<u32> = survivors.iter().map(|n| n.node_id as u32).collect();
    for n in &survivors {
        n.state.fault_registry.inject(
            FaultKind::Partition {
                side_a: vec![victim_id],
                side_b: survivor_ids.clone(),
            },
            None,
        );
    }

    // Restart: boot inspection must quarantine, honestly, on /v1/health —
    // and STAY quarantined across several 2s rejoin-retry cycles.
    let revived = dead.restart().await;
    let client = reqwest::Client::new();
    for _ in 0..2 {
        tokio::time::sleep(std::time::Duration::from_millis(2500)).await;
        let health: serde_json::Value = client
            .get(format!("{}/v1/health", revived.base))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(
            health["status"],
            json!("quarantined"),
            "torn state must surface (and hold) as quarantine: {health}
             quarantine was entered at boot: {} (issue #117: if so, something              lifted it; if not, the state file was whole again at boot)",
            preserved_state(&revived)
        );
    }

    // Heal the isolation: rejoin loop → leader grant → adoption.
    for n in &survivors {
        n.state.fault_registry.clear();
    }
    let deadline = tokio::time::Instant::now() + std::time::Duration::from_secs(30);
    while revived.handle.quarantine_reasons().is_some() {
        assert!(
            tokio::time::Instant::now() < deadline,
            "quarantined node never rejoined"
        );
        tokio::time::sleep(std::time::Duration::from_millis(200)).await;
    }
    // Forensics preserved before resync (the automated CT 141 backup).
    assert!(
        preserved_state(&revived),
        "old state must be preserved before resync"
    );

    // Post-rejoin the node replicates live again.
    wait_for_recall(&revived, &emb, &rid_b).await;
}

/// A straggler that falls below the leader's compaction base catches up
/// via InstallSnapshot — claims RIDE the snapshot (a keyed retry of a
/// COMPACTED entry still dedupes, P1-9), AND its ENGINE state is
/// backfilled: a memory written into the compacted range while the
/// straggler was dead is RECALLABLE after rejoin (RFC 028 Phase C —
/// the beyond-GC engine backfill, the correctness hole that gated
/// compaction off).
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn straggler_beyond_gc_catches_up_and_compacted_claims_survive() {
    let _serial = serial_guard().await;
    let (nodes, _tmps) = spawn_cluster(
        3,
        ClusterSpec {
            compact_after_entries: 8,
            leader_retain_entries: 2,
        },
    )
    .await;
    // DISTINCT embeddings per write (each seed unique) so recall can
    // target a SPECIFIC memory — identical vectors would make recall
    // unable to rank any one write within top_k.
    let emb_first = embedding(100.0);
    let all: Vec<&TestNode> = nodes.iter().collect();

    let (rid_first, _) = keyed_write_until_accepted(
        &all,
        "chaos-gc-first",
        "the earliest keyed write",
        &emb_first,
    )
    .await;

    // Kill a follower, then push the cluster far past the compaction
    // threshold so the victim's next_index falls below the leader's base.
    let mut live = nodes;
    let victim_idx = live
        .iter()
        .position(|n| !n.handle.is_leader())
        .expect("some follower");
    let dead = live.remove(victim_idx).kill().await;

    let survivors: Vec<&TestNode> = live.iter().collect();
    let mut last_rid = String::new();
    let mut mid_rid = String::new();
    let emb_mid = embedding(12.5);
    let emb_last = embedding(29.5);
    for i in 0..30 {
        // Each write gets its own vector; the middle and last ones use
        // the exact vectors we later query with.
        let e = if i == 12 {
            emb_mid.clone()
        } else if i == 29 {
            emb_last.clone()
        } else {
            embedding(i as f32)
        };
        let (rid, _) = keyed_write_until_accepted(
            &survivors,
            &format!("chaos-gc-{i}"),
            &format!("bulk write {i}"),
            &e,
        )
        .await;
        // A write from the MIDDLE of the burst — its log entry is
        // compacted away (below base) by the time the straggler rejoins,
        // so it can only reach the straggler's engine via backfill, never
        // via tail AppendEntries.
        if i == 12 {
            mid_rid = rid.clone();
        }
        last_rid = rid;
    }

    // Sanity: mid_rid is genuinely committed (recallable on a survivor)
    // before we test the revived straggler — guards against a phantom rid.
    wait_for_recall(survivors[0], &emb_mid, &mid_rid).await;

    // Restart the straggler: it must converge (snapshot install + engine
    // backfill + tail replication) to the newest write, LIVE.
    let revived = dead.restart().await;
    wait_for_recall(&revived, &emb_last, &last_rid).await;

    // THE PHASE C PROPERTY: the compacted-range memory is in the revived
    // straggler's LIVE engine, not just its protocol state. Without
    // engine backfill this recall never surfaces mid_rid (the driver
    // fast-forwarded the marker past the mutation without applying it).
    wait_for_recall(&revived, &emb_mid, &mid_rid).await;

    // The claim of the FIRST write — whose log entry is long compacted on
    // the leader — still dedupes to the original rid. Claims ride the
    // snapshot; compaction may never open a replay window.
    let with_revived: Vec<&TestNode> = survivors
        .iter()
        .copied()
        .chain(std::iter::once(&revived))
        .collect();
    assert_dedupes_everywhere(
        &with_revived,
        "chaos-gc-first",
        "the earliest keyed write",
        &emb_first,
        &rid_first,
    )
    .await;
}

/// A node that was down while the others wrote more than fits in one request
/// of the client API (64 KiB, about ten memories at 384 dimensions) catches
/// up. Peer messages used to share that limit: the leader sent everything the
/// node had missed in one message, the node refused it, and that repeated
/// forever without a word in any log.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_node_that_missed_many_writes_catches_up() {
    let _serial = serial_guard().await;
    let (mut live, _tmps) = spawn_cluster(3, ClusterSpec::default()).await;
    let all: Vec<&TestNode> = live.iter().collect();
    keyed_write_until_accepted(&all, "m0", "before", &embedding(200.0)).await;
    let down = live
        .iter()
        .position(|n| !n.handle.is_leader())
        .expect("a follower");
    let dead = live.remove(down).kill().await;

    let up: Vec<&TestNode> = live.iter().collect();
    // Three times the old limit. Not more: a debug build is slow at writing
    // its log, and the election timeout here is a fraction of a second.
    let filler = "x".repeat(4_000);
    let mut rids = Vec::new();
    for i in 0..24 {
        let (key, text) = (format!("missed-{i}"), format!("missed {i} {filler}"));
        let (rid, _) =
            keyed_write_until_accepted(&up, &key, &text, &embedding(i as f32 * 3.0)).await;
        rids.push(rid);
    }

    let back = dead.restart().await;
    wait_for_recall(&back, &embedding(23.0 * 3.0), &rids[23]).await;
    wait_for_recall(&back, &embedding(0.0), &rids[0]).await;
}

/// The same for a node that has to fetch the whole log again.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_quarantined_node_rejoins_a_cluster_with_a_long_log() {
    let _serial = serial_guard().await;
    let (mut live, _tmps) = spawn_cluster(3, ClusterSpec::default()).await;
    let all: Vec<&TestNode> = live.iter().collect();
    let filler = "x".repeat(4_000);
    let mut last = String::new();
    for i in 0..20 {
        let (key, text) = (format!("long-{i}"), format!("long {i} {filler}"));
        last = keyed_write_until_accepted(&all, &key, &text, &embedding(i as f32 * 3.0))
            .await
            .0;
    }
    let down = live
        .iter()
        .position(|n| !n.handle.is_leader())
        .expect("a follower");
    let dead = live.remove(down).kill().await;
    std::fs::write(dead.data_dir.join("yrp.state"), b"CORRUPT GARBAGE BYTES").unwrap();

    let back = dead.restart().await;
    let deadline = tokio::time::Instant::now() + std::time::Duration::from_secs(30);
    while back.handle.quarantine_reasons().is_some() {
        assert!(
            tokio::time::Instant::now() < deadline,
            "quarantined node never rejoined"
        );
        tokio::time::sleep(std::time::Duration::from_millis(200)).await;
    }
    wait_for_recall(&back, &embedding(19.0 * 3.0), &last).await;
}

/// Which files of a node contain `word`.
fn files_with(node: &TestNode, word: &str) -> Vec<String> {
    fn walk(dir: &std::path::Path, word: &[u8], out: &mut Vec<String>) {
        for f in std::fs::read_dir(dir).unwrap().flatten() {
            let path = f.path();
            if path.is_dir() {
                walk(&path, word, out);
            } else if std::fs::read(&path)
                .is_ok_and(|bytes| bytes.windows(word.len()).any(|w| w == word))
            {
                out.push(path.file_name().unwrap().to_string_lossy().into_owned());
            }
        }
    }
    let mut out = Vec::new();
    walk(&node.data_dir, word.as_bytes(), &mut out);
    out
}

async fn wait_until_gone(node: &TestNode, word: &str) {
    let deadline = tokio::time::Instant::now() + std::time::Duration::from_secs(30);
    loop {
        let left = files_with(node, word);
        if left.is_empty() {
            return;
        }
        assert!(
            tokio::time::Instant::now() < deadline,
            "node {} still has {word} in {left:?}",
            node.node_id
        );
        tokio::time::sleep(std::time::Duration::from_millis(200)).await;
    }
}

async fn forget_until_accepted(nodes: &[&TestNode], rid: &str) {
    let deadline = tokio::time::Instant::now() + std::time::Duration::from_secs(20);
    loop {
        for n in nodes {
            let (st, _) = post_json(n, "/v1/forget", &json!({ "rid": rid })).await;
            if st == reqwest::StatusCode::OK {
                return;
            }
        }
        assert!(tokio::time::Instant::now() < deadline, "forget not taken");
        tokio::time::sleep(std::time::Duration::from_millis(100)).await;
    }
}

/// Issue #126: a forgotten memory leaves every file on every node, also on
/// one that was down when it was forgotten, and the cluster works on.
async fn forgotten_content_leaves_every_node(spec: ClusterSpec) {
    let _serial = serial_guard().await;
    let (mut live, _tmps) = spawn_cluster(3, spec).await;
    let (e1, e2, e3) = (embedding(3.0), embedding(40.0), embedding(80.0));
    let all: Vec<&TestNode> = live.iter().collect();
    let (rid, _) = keyed_write_until_accepted(&all, "f1", "the QUOKKASECRET", &e1).await;
    let (_, _) = keyed_write_until_accepted(&all, "f2", "the WOMBATKEPT", &e2).await;
    for n in &all {
        wait_for_recall(n, &e1, &rid).await;
        assert!(!files_with(n, "QUOKKASECRET").is_empty());
    }

    // One node holds the first memory in full and misses what follows.
    let down = live
        .iter()
        .position(|n| !n.handle.is_leader())
        .expect("a follower");
    let dead = live.remove(down).kill().await;
    let up: Vec<&TestNode> = live.iter().collect();
    let (missed, _) = keyed_write_until_accepted(&up, "f3", "the NUMBATSECRET", &e3).await;
    forget_until_accepted(&up, &rid).await;
    forget_until_accepted(&up, &missed).await;
    for n in &up {
        wait_until_gone(n, "QUOKKASECRET").await;
        wait_until_gone(n, "NUMBATSECRET").await;
        assert!(!files_with(n, "WOMBATKEPT").is_empty());
    }
    for i in 0..15 {
        let text = format!("later write {i}");
        keyed_write_until_accepted(&up, &format!("l{i}"), &text, &embedding(i as f32)).await;
    }

    // It gets the second memory only as an emptied entry.
    let back = dead.restart().await;
    let e4 = embedding(120.0);
    let (last, _) = keyed_write_until_accepted(&up, "f4", "the newest memory", &e4).await;
    wait_for_recall(&back, &e4, &last).await;
    assert_eq!(files_with(&back, "NUMBATSECRET"), Vec::<String>::new());
    wait_until_gone(&back, "QUOKKASECRET").await;
    assert!(back.handle.quarantine_reasons().is_none());
    let (_, hits) = post_json(
        &back,
        "/v1/recall",
        &json!({ "query": "secret", "query_embedding": e3, "top_k": 30 }),
    )
    .await;
    for h in hits["results"].as_array().unwrap() {
        assert!(h["rid"] != json!(rid) && h["rid"] != json!(missed), "{h}");
        assert_ne!(h["text"], json!(""), "an emptied entry became a memory");
    }

    // A client that never got its answer repeats the write.
    let with_back: Vec<&TestNode> = up.iter().copied().chain([&back]).collect();
    assert_dedupes_everywhere(&with_back, "f1", "the QUOKKASECRET", &e1, &rid).await;
    for n in &with_back {
        wait_until_gone(n, "QUOKKASECRET").await;
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn forgotten_content_leaves_every_node_from_the_log() {
    forgotten_content_leaves_every_node(ClusterSpec::default()).await;
}

/// The node that was down catches up from the commit log of a peer.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn forgotten_content_leaves_every_node_from_backfill() {
    forgotten_content_leaves_every_node(ClusterSpec {
        compact_after_entries: 8,
        leader_retain_entries: 2,
    })
    .await;
}

async fn write_reaches_every_node(nodes: &[&TestNode], key: &str, seed: f32) {
    let emb = embedding(seed);
    let (rid, _) = keyed_write_until_accepted(nodes, key, &format!("text {key}"), &emb).await;
    for n in nodes {
        wait_for_recall(n, &emb, &rid).await;
    }
}

/// A write the engine cannot take is refused with a reason, before it is in
/// the log. In the log it would stop every node, and again after a restart.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn an_unusable_write_is_refused_and_the_cluster_goes_on() {
    let _serial = serial_guard().await;
    let (live, _tmps) = spawn_cluster(3, ClusterSpec::default()).await;
    let all: Vec<&TestNode> = live.iter().collect();
    write_reaches_every_node(&all, "before", 1.0).await;
    let leader = all[wait_leader(&all).await];

    let mut too_large = embedding(2.0);
    too_large[7] = json!(1e300); // infinite as f32
    let bad = [
        ("a short vector", json!({ "embedding": [0.1, 0.2] })),
        ("an empty vector", json!({ "embedding": [] })),
        ("no vector", json!({})),
        ("an infinite value", json!({ "embedding": too_large })),
        (
            "our own marker",
            json!({ "text": "", "embedding": vec![0.0; 384], "metadata": { "_redacted": true } }),
        ),
    ];
    for (what, fields) in bad {
        for key in [None, Some("bad-key")] {
            let mut body = json!({ "text": "unusable" });
            for (k, v) in fields.as_object().unwrap() {
                body[k] = v.clone();
            }
            if let Some(key) = key {
                body["idempotency_key"] = json!(key);
            }
            let (st, resp) = post_json(leader, "/v1/remember", &body).await;
            if key.is_some() && what == "no vector" {
                // Refused earlier, by the keyed path itself.
                assert_eq!(st, reqwest::StatusCode::SERVICE_UNAVAILABLE, "{resp}");
                continue;
            }
            assert_eq!(st, reqwest::StatusCode::BAD_REQUEST, "{what}: {resp}");
            assert_eq!(resp["error"], "invalid_write", "{what}: {resp}");
        }
    }
    // A batch with one of them.
    let batch = json!({ "memories": [{ "text": "x", "embedding": [0.5] }] });
    let (st, _) = post_json(leader, "/v1/remember/batch", &batch).await;
    assert_eq!(st, reqwest::StatusCode::BAD_REQUEST);
    // Metadata nested as deep as a request can carry sits deeper in the log.
    let mut only_the_log_minds = 0;
    for depth in 120..=128 {
        let mut nested = json!({});
        for _ in 0..depth {
            nested = json!({ "a": nested });
        }
        let body = json!({ "text": "deep", "embedding": embedding(5.0), "metadata": nested });
        let (st, resp) = post_json(leader, "/v1/remember", &body).await;
        assert!(st.as_u16() < 500, "depth {depth}: {st} {resp}");
        if resp["error"] == "invalid_write" {
            only_the_log_minds += 1;
        }
        // This test's own client could not read such a memory back.
        if st == reqwest::StatusCode::OK {
            forget_until_accepted(&all, resp["rid"].as_str().unwrap()).await;
        }
    }
    assert!(
        only_the_log_minds > 0,
        "the case this is about did not occur"
    );
    write_reaches_every_node(&all, "after", 60.0).await;
}

/// The same entries in the log of a cluster that took them before the check
/// existed. They stopped it; with this version it goes on.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_cluster_goes_on_past_an_entry_nobody_can_apply() {
    use crate::commit::{MemoryMutation, OpId, TenantId};
    let _serial = serial_guard().await;
    let (mut live, _tmps) = spawn_cluster(3, ClusterSpec::default()).await;
    let all: Vec<&TestNode> = live.iter().collect();
    write_reaches_every_node(&all, "before", 1.0).await;
    let leader = all[wait_leader(&all).await];
    let tenant = leader
        .state
        .control
        .lock()
        .get_database(TENANT)
        .unwrap()
        .unwrap()
        .id;
    for (i, vector) in [None, Some(vec![0.1, 0.2])].into_iter().enumerate() {
        let op = crate::yrp::op::YrpOp {
            tenant_id: TenantId::new(tenant),
            op_id: OpId::new_random(),
            mutation: MemoryMutation::UpsertMemory {
                rid: format!("unusable-{i}"),
                text: "unusable".into(),
                memory_type: "semantic".into(),
                importance: 0.5,
                valence: 0.0,
                half_life: 168.0,
                metadata: json!({}),
                namespace: "default".into(),
                certainty: 1.0,
                domain: "".into(),
                source: "user".into(),
                emotional_state: None,
                embedding: vector,
                extracted_entities: vec![],
                created_at_unix_micros: Some(1),
                embedding_model: Some("default".into()),
            },
            idempotency_key: None,
        };
        let answer = leader
            .handle
            .propose_encoded(900 + i as u64, op.encode().unwrap())
            .await;
        assert!(answer.is_err(), "a skipped write must not be confirmed");
    }
    write_reaches_every_node(&all, "after", 60.0).await;

    let node = live.remove(0).kill().await.restart().await;
    live.push(node);
    let all: Vec<&TestNode> = live.iter().collect();
    write_reaches_every_node(&all, "after a restart", 90.0).await;
}

/// Whether each node's own engine has a live memory with this text.
fn who_has(nodes: &[&TestNode], text: &str) -> Vec<bool> {
    nodes
        .iter()
        .map(|n| {
            n.state.pool.loaded().iter().any(|(_, engine)| {
                let conn = engine.conn();
                conn.query_row(
                    "SELECT EXISTS(SELECT 1 FROM memories
                      WHERE text LIKE ?1 AND consolidation_status = 'active')",
                    [format!("%{text}%")],
                    |r| r.get::<_, bool>(0),
                )
                .unwrap()
            })
        })
        .collect()
}

async fn wait_who_has(nodes: &[&TestNode], text: &str, expected: bool) {
    let deadline = tokio::time::Instant::now() + std::time::Duration::from_secs(20);
    loop {
        let has = who_has(nodes, text);
        if has.iter().all(|h| *h == expected) {
            return;
        }
        assert!(
            tokio::time::Instant::now() < deadline,
            "{text}: expected {expected} on every node, got {has:?}"
        );
        tokio::time::sleep(std::time::Duration::from_millis(50)).await;
    }
}

/// One wire protocol client on a node.
struct Wire {
    framed: tokio_util::codec::Framed<tokio::net::TcpStream, yantrikdb_protocol::YantrikCodec>,
}

impl Wire {
    async fn connect(node: &TestNode) -> Self {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(crate::server::run_wire_server(
            listener,
            node.state.clone(),
            None,
        ));
        let stream = tokio::net::TcpStream::connect(addr).await.unwrap();
        let framed =
            tokio_util::codec::Framed::new(stream, yantrikdb_protocol::YantrikCodec::new());
        let mut wire = Self { framed };
        let (op, _) = wire
            .ask(
                yantrikdb_protocol::OpCode::Auth,
                json!({ "token": node.token }),
            )
            .await;
        assert_eq!(op, yantrikdb_protocol::OpCode::AuthOk);
        wire
    }

    async fn ask(
        &mut self,
        op: yantrikdb_protocol::OpCode,
        msg: serde_json::Value,
    ) -> (yantrikdb_protocol::OpCode, serde_json::Value) {
        use futures::{SinkExt, StreamExt};
        let payload = yantrikdb_protocol::pack(&msg).unwrap();
        self.framed
            .send(yantrikdb_protocol::Frame::new(op, 1, payload))
            .await
            .unwrap();
        let frame = self.framed.next().await.unwrap().unwrap();
        (
            frame.opcode,
            yantrikdb_protocol::unpack(&frame.payload).unwrap(),
        )
    }
}

/// Issue #131: a write is confirmed only if every node gets it.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_confirmed_write_is_on_every_node() {
    use yantrikdb_protocol::OpCode;
    let _serial = serial_guard().await;
    let (live, _tmps) = spawn_cluster(3, ClusterSpec::default()).await;
    let all: Vec<&TestNode> = live.iter().collect();
    write_reaches_every_node(&all, "before", 1.0).await;
    let leader = all[wait_leader(&all).await];

    // The wire protocol.
    let mut wire = Wire::connect(leader).await;
    let (op, answer) = wire
        .ask(
            OpCode::Remember,
            json!({ "text": "WIREONE", "embedding": embedding(2.0) }),
        )
        .await;
    assert_eq!(op, OpCode::RememberOk, "{answer}");
    wait_who_has(&all, "WIREONE", true).await;
    let rid = answer["rid"].clone();
    let (op, answer) = wire.ask(OpCode::Forget, json!({ "rid": rid })).await;
    assert_eq!((op, &answer["found"]), (OpCode::ForgetOk, &json!(true)));
    wait_who_has(&all, "WIREONE", false).await;
    let (_, answer) = wire.ask(OpCode::Forget, json!({ "rid": rid })).await;
    assert_eq!(answer["found"], json!(false), "already forgotten");
    let (op, answer) = wire
        .ask(
            OpCode::Remember,
            json!({ "text": "WIREBAD", "embedding": [0.5] }),
        )
        .await;
    assert_eq!(op, OpCode::Error, "{answer}");
    assert!(answer["message"].as_str().unwrap().contains("dimensions"));

    // Forgetting what is not there says so over HTTP as well.
    let (_, answer) = post_json(leader, "/v1/forget", &json!({ "rid": "nothing" })).await;
    assert_eq!(answer["found"], json!(false));

    // Refused, and nowhere.
    let refused = [
        (
            "/v1/claim",
            json!({ "src": "CLAIMANT", "rel_type": "owns", "dst": "BOAT" }),
        ),
        (
            "/v1/alias",
            json!({ "alias": "CLAIMANT", "canonical_name": "X" }),
        ),
        ("/v1/think", json!({ "run_consolidation": true })),
        (
            "/v1/conflicts/c1/resolve",
            json!({ "strategy": "keep_a", "winner_rid": "x" }),
        ),
        ("/v1/session/end", json!({ "summary": "We met CLAIMANT." })),
    ];
    for (path, body) in refused {
        let (st, answer) = post_json(leader, path, &body).await;
        assert_eq!(st, reqwest::StatusCode::NOT_IMPLEMENTED, "{path}: {answer}");
    }
    for n in &all {
        assert_eq!(files_with(n, "CLAIMANT"), Vec::<String>::new());
    }

    // Accepted, and honest about it.
    for (path, body) in [
        ("/v1/think", json!({})),
        ("/v1/sessions", json!({ "client_id": "t" })),
    ] {
        let (st, answer) = post_json(leader, path, &body).await;
        assert_eq!(st, reqwest::StatusCode::OK, "{path}: {answer}");
        assert_eq!(answer["replicated"], json!(false), "{path}: {answer}");
    }
}

/// Issue #122: clusters have summaries that were merged on the leader alone.
/// Forgetting one forgets the memories behind it on every node.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn forgetting_a_summary_reaches_its_sources_on_every_node() {
    let _serial = serial_guard().await;
    let (live, _tmps) = spawn_cluster(3, ClusterSpec::default()).await;
    let all: Vec<&TestNode> = live.iter().collect();
    let texts = ["HARBOURA", "HARBOURB", "HARBOURC"];
    for (i, word) in texts.iter().enumerate() {
        let text = format!("Alice Moreau met Bob Tanner at the harbour {word}");
        let emb = embedding(7.0 + i as f32 * 0.0001);
        // Not the word itself: keys stay in the log.
        keyed_write_until_accepted(&all, &format!("k{i}"), &text, &emb).await;
    }
    write_reaches_every_node(&all, "unrelated", 60.0).await;

    // What the leader's worker did before this version.
    let leader = all[wait_leader(&all).await];
    let (_, engine) = leader.state.pool.loaded().remove(0);
    let merged = engine
        .think(&yantrikdb::types::ThinkConfig {
            run_consolidation: true,
            min_active_memories: 1,
            ..Default::default()
        })
        .unwrap();
    assert!(merged.consolidation_count > 0, "nothing was merged");
    let summary: String = engine
        .conn()
        .query_row(
            "SELECT consolidated_into FROM memories WHERE text LIKE '%HARBOURA%'
              AND consolidated_into IS NOT NULL",
            [],
            |r| r.get(0),
        )
        .unwrap();

    let (st, answer) = post_json(leader, "/v1/forget", &json!({ "rid": summary })).await;
    assert_eq!(st, reqwest::StatusCode::OK, "{answer}");
    assert_eq!(answer["found"], json!(true));
    for n in &all {
        for word in texts {
            wait_until_gone(n, word).await;
        }
    }
    wait_who_has(&all, "unrelated", true).await;
}
