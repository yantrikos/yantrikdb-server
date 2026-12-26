//! `[embedding] strategy = "auto"`: choose the embedder from the data
//! directory rather than from a configured `dim` (v0.21.0, Docker default).
//!
//! Every tenant in one server shares one embedding dimension (the pool
//! opens all of them at `embedding.dim`), so the choice is made once at
//! startup from what the existing databases record about themselves:
//!
//! | Data directory holds                         | Result                          |
//! |----------------------------------------------|---------------------------------|
//! | nothing with memories                        | `potion-base-8M`, else fallback |
//! | only `potion-base-2M` / 64-dim databases     | bundled `potion-base-2M`        |
//! | only `potion-base-8M` / 256-dim databases    | `potion-base-8M`                |
//! | anything else, a mix, or unidentified memory | refuse, naming the strategy     |
//!
//! The first evidence is the embedder identity in each database's `meta`
//! table. The engine records it when the engine itself produces a vector,
//! which the server's write paths never ask for: they compute the vector
//! first and hand it over, and a cluster follower receives it in the log. A
//! database that was written to but never searched therefore holds memories
//! and no identity. For those the model is proven instead: stored texts are
//! embedded again and compared with the stored vectors ([`identify`]). Only
//! vectors that no model served here reproduces are refused.

use std::path::Path;

use crate::control::DatabaseRecord;
use crate::embedder::{ServerEmbedder, SharedDownloaded};
use yantrikdb::types::Embedder;

/// The registry model a fresh data directory gets: the engine's own
/// default for new stores, so a server and an embedded engine agree.
pub const AUTO_MODEL: &str = yantrikdb::engine::DEFAULT_NEW_STORE_EMBEDDER;
const BUNDLED_NAME: &str = "potion-base-2M";

/// What one database says about the embedder that built it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StoreEvidence {
    /// No file yet, or no memories in it: nothing to stay compatible with.
    Empty,
    /// The identity recorded in `meta`.
    Identity { name: Option<String>, dim: usize },
    /// Holds vectors but records no embedder, and none of the models served
    /// here reproduces them (vectors supplied by clients, or another
    /// model's). Its vector space is unknown.
    Unidentified,
}

/// What one database file says before any model is loaded.
#[derive(Debug, Clone, PartialEq)]
enum StoreRecord {
    Empty,
    Identity {
        name: Option<String>,
        dim: usize,
    },
    /// No recorded embedder: stored texts with their vectors, to test
    /// against the models served here.
    Samples(Vec<(String, Vec<f32>)>),
}

/// How many of the newest and how many of the oldest memories are tested.
const SAMPLES_PER_END: usize = 32;
/// Embedding the same text with the same model again gives the same vector
/// up to rounding; two different texts or models do not come close to this.
const SAME_VECTOR_COSINE: f64 = 0.999;

/// The embedder `auto` settled on.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AutoChoice {
    Bundled,
    Downloaded,
}

/// The decision plus the message an operator must see, if any.
#[derive(Debug, PartialEq, Eq)]
pub struct AutoDecision {
    pub choice: AutoChoice,
    pub warning: Option<String>,
}

/// Pure decision over the evidence. `fetch` is only called when the answer
/// depends on whether the default model can be obtained.
pub fn decide(
    evidence: &[(String, StoreEvidence)],
    fetch: impl FnOnce() -> Result<(), String>,
) -> anyhow::Result<AutoDecision> {
    let unidentified: Vec<&str> = evidence
        .iter()
        .filter(|(_, e)| *e == StoreEvidence::Unidentified)
        .map(|(n, _)| n.as_str())
        .collect();
    if !unidentified.is_empty() {
        anyhow::bail!(
            "embedding strategy \"auto\": database(s) {unidentified:?} hold vectors, but record no \
             embedder, and neither {BUNDLED_NAME} nor {AUTO_MODEL} reproduces them, so auto cannot \
             tell which vector space they are in. Set [embedding] strategy explicitly: \"builtin\" \
             with dim = 384 for MiniLM data, or \"client_only\" with the dim of your vectors if \
             clients supply them."
        );
    }

    let mut kinds: Vec<(Option<String>, usize)> = Vec::new();
    for (_, e) in evidence {
        if let StoreEvidence::Identity { name, dim } = e {
            let k = (name.clone(), *dim);
            if !kinds.contains(&k) {
                kinds.push(k);
            }
        }
    }

    match kinds.as_slice() {
        [] => match fetch() {
            Ok(()) => Ok(AutoDecision {
                choice: AutoChoice::Downloaded,
                warning: None,
            }),
            Err(e) => Ok(AutoDecision {
                choice: AutoChoice::Bundled,
                warning: Some(format!(
                    "embedding strategy \"auto\": could not obtain {AUTO_MODEL} ({e}); this fresh \
                     data directory will use the bundled {BUNDLED_NAME} (64-dim) instead. That is \
                     permanent for the data written now: switching later means re-embedding. If \
                     this host can reach GitHub, fix connectivity and restart BEFORE writing data."
                )),
            }),
        },
        [(name, dim)]
            if *dim == yantrikdb::embedder::BUNDLED_EMBEDDER_DIM
                && name.as_deref().is_none_or(|n| n == BUNDLED_NAME) =>
        {
            Ok(AutoDecision {
                choice: AutoChoice::Bundled,
                warning: None,
            })
        }
        [(Some(name), dim)]
            if name == AUTO_MODEL
                && Some(*dim)
                    == yantrikdb::embedder::DownloadedEmbedder::registry_dim(AUTO_MODEL) =>
        {
            // Existing data needs this exact model: no fallback, because the
            // bundled model cannot read these vectors.
            fetch().map_err(|e| {
                anyhow::anyhow!(
                    "embedding strategy \"auto\": the data directory was built by {AUTO_MODEL}, \
                     which could not be loaded ({e}). It is cached after the first download; \
                     restore network access to GitHub once, or copy the model cache."
                )
            })?;
            Ok(AutoDecision {
                choice: AutoChoice::Downloaded,
                warning: None,
            })
        }
        [(name, dim)] => anyhow::bail!(
            "embedding strategy \"auto\": the data directory was built by {} at {dim} dims, which \
             auto does not serve (it serves {BUNDLED_NAME} and {AUTO_MODEL}). Set [embedding] \
             strategy and dim explicitly for this data (\"builtin\" with dim = 384 for MiniLM).",
            name.as_deref().unwrap_or("an unnamed embedder")
        ),
        many => anyhow::bail!(
            "embedding strategy \"auto\": databases in this data directory were built by different \
             embedders {many:?}, but one server serves one dimension. Split them across servers \
             or re-embed to one model."
        ),
    }
}

/// Read one database's record. A missing file, or one that holds no vector,
/// is `Empty`: there is nothing in it to stay compatible with. Opened
/// read-only from a fresh connection before any engine opens it, so this
/// never contends with the engine's own SQLite.
fn read_store(db_file: &Path, master_key: Option<&[u8; 32]>) -> anyhow::Result<StoreRecord> {
    if !db_file.exists() {
        return Ok(StoreRecord::Empty);
    }
    let conn = rusqlite::Connection::open_with_flags(
        db_file,
        rusqlite::OpenFlags::SQLITE_OPEN_READ_ONLY | rusqlite::OpenFlags::SQLITE_OPEN_NO_MUTEX,
    )?;
    let has_table = |t: &str| -> anyhow::Result<bool> {
        Ok(conn.query_row(
            "SELECT EXISTS(SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?1)",
            [t],
            |r| r.get::<_, bool>(0),
        )?)
    };
    let get = |k: &str| -> anyhow::Result<Option<String>> {
        match conn.query_row("SELECT value FROM meta WHERE key = ?1", [k], |r| r.get(0)) {
            Ok(v) => Ok(Some(v)),
            Err(rusqlite::Error::QueryReturnedNoRows) => Ok(None),
            Err(e) => Err(e.into()),
        }
    };
    let mut cipher = None;
    if has_table("meta")? {
        if let Some(dim) = get("embedder_dim")?.and_then(|d| d.parse::<usize>().ok()) {
            return Ok(StoreRecord::Identity {
                name: get("embedder_name")?,
                dim,
            });
        }
        if let Some(wrapped) = get("encrypted_dek")? {
            let key = master_key.ok_or_else(|| {
                anyhow::anyhow!("the database is encrypted, but no encryption key is configured")
            })?;
            let wrapped = base64::Engine::decode(
                &base64::engine::general_purpose::STANDARD,
                wrapped.as_bytes(),
            )?;
            let dek = yantrikdb::encryption::unwrap_dek(key, &wrapped)?;
            cipher = Some(yantrikdb::encryption::EncryptionProvider::from_dek(&dek));
        }
    }
    if !has_table("memories")? {
        return Ok(StoreRecord::Empty);
    }

    // Both ends of the history: one of them can be vectors that clients
    // supplied while the other is the server's own.
    let mut stmt = conn.prepare(
        "SELECT text, embedding FROM memories WHERE rowid IN \
           (SELECT rowid FROM memories WHERE embedding IS NOT NULL ORDER BY rowid LIMIT ?1) \
         OR rowid IN \
           (SELECT rowid FROM memories WHERE embedding IS NOT NULL ORDER BY rowid DESC LIMIT ?1)",
    )?;
    let rows = stmt
        .query_map([SAMPLES_PER_END as i64], |r| {
            Ok((r.get::<_, String>(0)?, r.get::<_, Vec<u8>>(1)?))
        })?
        .collect::<Result<Vec<_>, _>>()?;
    if rows.is_empty() {
        return Ok(StoreRecord::Empty);
    }
    let mut samples = Vec::with_capacity(rows.len());
    for (text, blob) in rows {
        // A row that cannot be read proves nothing either way.
        let (text, blob) = match &cipher {
            None => (text, blob),
            Some(c) => match (c.decrypt_string(&text), c.decrypt_bytes(&blob)) {
                (Ok(t), Ok(b)) => (t, b),
                _ => continue,
            },
        };
        let vector = yantrikdb::compression::decode_embedding_blob(&blob);
        if !text.is_empty() && !vector.is_empty() {
            samples.push((text, vector));
        }
    }
    Ok(StoreRecord::Samples(samples))
}

fn cosine(a: &[f32], b: &[f32]) -> f64 {
    let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
    for (x, y) in a.iter().zip(b) {
        let (x, y) = (f64::from(*x), f64::from(*y));
        dot += x * y;
        na += x * x;
        nb += y * y;
    }
    if na == 0.0 || nb == 0.0 {
        return 0.0;
    }
    dot / (na.sqrt() * nb.sqrt())
}

/// Did `model` build these vectors? One reproduced vector is proof that it
/// filled this database. The others may differ: clients may supply some
/// vectors, and the vector of a merged memory is an average.
fn reproduces(model: &dyn Embedder, samples: &[(String, Vec<f32>)]) -> bool {
    samples.iter().any(|(text, stored)| {
        stored.len() == model.dim()
            && model
                .embed(text)
                .is_ok_and(|v| cosine(&v, stored) >= SAME_VECTOR_COSINE)
    })
}

/// Which of the models served here filled a database that records none.
/// `default_model` is only called for vectors of its width.
fn identify<'m>(
    samples: &[(String, Vec<f32>)],
    default_model: impl FnOnce() -> anyhow::Result<&'m dyn Embedder>,
) -> anyhow::Result<StoreEvidence> {
    let has_dim = |d: usize| samples.iter().any(|(_, v)| v.len() == d);
    if has_dim(yantrikdb::embedder::BUNDLED_EMBEDDER_DIM)
        && reproduces(&yantrikdb::embedder::BundledEmbedder::new(), samples)
    {
        return Ok(StoreEvidence::Identity {
            name: Some(BUNDLED_NAME.to_string()),
            dim: yantrikdb::embedder::BUNDLED_EMBEDDER_DIM,
        });
    }
    let auto_dim = yantrikdb::embedder::DownloadedEmbedder::registry_dim(AUTO_MODEL);
    if auto_dim.is_some_and(has_dim) {
        let model = default_model()?;
        if reproduces(model, samples) {
            return Ok(StoreEvidence::Identity {
                name: Some(AUTO_MODEL.to_string()),
                dim: model.dim(),
            });
        }
    }
    Ok(StoreEvidence::Unidentified)
}

/// The first use downloads the model, before the server listens. On a slow
/// line that takes minutes, so say what the start is waiting for; on stderr,
/// like everything `docker logs` must show.
fn fetch_default_model() -> yantrikdb::error::Result<yantrikdb::embedder::DownloadedEmbedder> {
    eprintln!("[yantrikdb] embedding: loading {AUTO_MODEL} (downloaded on first use, about 28 MB)");
    yantrikdb::embedder::DownloadedEmbedder::fetch(AUTO_MODEL)
}

/// What `auto` settled on for a data directory.
pub struct Resolved {
    pub embedder: ServerEmbedder,
    /// The dimension every tenant must open at.
    pub dim: usize,
    /// Databases that recorded no embedder and were proven to be built by
    /// this one. Record it in them once they are open
    /// (`YantrikDB::adopt_embedder_identity`), so it is proven only once.
    pub proven: Vec<String>,
}

/// Resolve `auto` for a data directory.
pub fn resolve(
    data_dir: &Path,
    databases: &[DatabaseRecord],
    master_key: Option<&[u8; 32]>,
) -> anyhow::Result<Resolved> {
    // Loaded at most once, whoever needs it first.
    let mut loaded: Option<yantrikdb::embedder::DownloadedEmbedder> = None;
    let mut proven = Vec::new();
    let mut evidence = Vec::with_capacity(databases.len());
    for db in databases {
        let file = data_dir.join(&db.path).join("yantrik.db");
        let found = read_store(&file, master_key)
            .map_err(|e| anyhow::anyhow!("reading database {:?}: {e}", db.name))?;
        let e = match found {
            StoreRecord::Empty => StoreEvidence::Empty,
            StoreRecord::Identity { name, dim } => StoreEvidence::Identity { name, dim },
            StoreRecord::Samples(samples) => {
                let e = identify(&samples, || {
                    if loaded.is_none() {
                        loaded = Some(fetch_default_model().map_err(|e| {
                            anyhow::anyhow!(
                                "embedding strategy \"auto\": database {:?} records no \
                                         embedder, and {AUTO_MODEL}, which may have built it, \
                                         could not be loaded to check ({e}). Restore network \
                                         access to GitHub once, or copy the model cache.",
                                db.name
                            )
                        })?);
                    }
                    Ok(loaded.as_ref().expect("loaded above") as &dyn Embedder)
                })?;
                if let StoreEvidence::Identity { name, .. } = &e {
                    tracing::info!(
                        db = %db.name,
                        model = name.as_deref().unwrap_or_default(),
                        "database records no embedder; its vectors prove this one built it"
                    );
                    proven.push(db.name.clone());
                }
                e
            }
        };
        evidence.push((db.name.clone(), e));
    }

    let decision = decide(&evidence, || {
        if loaded.is_none() {
            loaded = Some(fetch_default_model().map_err(|e| e.to_string())?);
        }
        Ok(())
    })?;
    if let Some(w) = &decision.warning {
        tracing::warn!("{w}");
        // Also on stderr: the Docker-log lesson from issue #3, where a
        // tracing-only warning never reached `docker logs`.
        eprintln!("[yantrikdb] WARNING: {w}");
    }
    let (embedder, dim) = match decision.choice {
        AutoChoice::Bundled => (
            ServerEmbedder::Bundled(yantrikdb::embedder::BundledEmbedder::new()),
            yantrikdb::embedder::BUNDLED_EMBEDDER_DIM,
        ),
        AutoChoice::Downloaded => {
            let emb = loaded.expect("decide() returns Downloaded only after a successful fetch");
            let dim = emb.dim();
            (
                ServerEmbedder::Downloaded(SharedDownloaded(std::sync::Arc::new(emb))),
                dim,
            )
        }
    };
    Ok(Resolved {
        embedder,
        dim,
        proven,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn id(name: Option<&str>, dim: usize) -> StoreEvidence {
        StoreEvidence::Identity {
            name: name.map(str::to_string),
            dim,
        }
    }
    fn ev(items: &[StoreEvidence]) -> Vec<(String, StoreEvidence)> {
        items
            .iter()
            .enumerate()
            .map(|(i, e)| (format!("db{i}"), e.clone()))
            .collect()
    }
    fn ok() -> Result<(), String> {
        Ok(())
    }
    fn offline() -> Result<(), String> {
        Err("offline".into())
    }
    fn never() -> Result<(), String> {
        panic!("fetch must not be called for this evidence")
    }
    fn dim8m() -> usize {
        yantrikdb::embedder::DownloadedEmbedder::registry_dim(AUTO_MODEL).unwrap()
    }

    #[test]
    fn fresh_directory_gets_the_default_model() {
        let d = decide(&ev(&[]), ok).unwrap();
        assert_eq!(d.choice, AutoChoice::Downloaded);
        assert!(d.warning.is_none());
        let d = decide(&ev(&[StoreEvidence::Empty, StoreEvidence::Empty]), ok).unwrap();
        assert_eq!(d.choice, AutoChoice::Downloaded);
    }

    #[test]
    fn fresh_directory_offline_falls_back_loudly() {
        let d = decide(&ev(&[StoreEvidence::Empty]), offline).unwrap();
        assert_eq!(d.choice, AutoChoice::Bundled);
        let w = d.warning.expect("an offline fallback must warn");
        assert!(w.contains("permanent") && w.contains("offline"), "{w}");
    }

    #[test]
    fn existing_bundled_volume_keeps_its_embedder_without_touching_the_network() {
        // The upgrade case this strategy exists for: a v0.8.16+ Docker volume.
        for e in [id(Some("potion-base-2M"), 64), id(None, 64)] {
            let d = decide(&ev(&[e, StoreEvidence::Empty]), never).unwrap();
            assert_eq!(d.choice, AutoChoice::Bundled);
            assert!(d.warning.is_none());
        }
    }

    #[test]
    fn existing_default_model_volume_keeps_it_and_never_falls_back() {
        let e = id(Some(AUTO_MODEL), dim8m());
        assert_eq!(
            decide(&ev(std::slice::from_ref(&e)), ok).unwrap().choice,
            AutoChoice::Downloaded
        );
        // Offline with data built by the default model must refuse, not
        // fall back: the bundled model cannot read those vectors.
        let err = decide(&ev(&[e]), offline).unwrap_err().to_string();
        assert!(err.contains("could not be loaded"), "{err}");
    }

    #[test]
    fn refuses_what_it_cannot_serve() {
        let cases = [
            ev(&[StoreEvidence::Unidentified]),
            ev(&[id(Some("all-MiniLM-L6-v2"), 384)]),
            ev(&[id(Some("some-other-64d"), 64)]),
            ev(&[
                id(Some("potion-base-2M"), 64),
                id(Some(AUTO_MODEL), dim8m()),
            ]),
            ev(&[id(Some("potion-base-2M"), 64), StoreEvidence::Unidentified]),
        ];
        for c in cases {
            let err = decide(&c, never).unwrap_err().to_string();
            assert!(err.contains("strategy"), "refusal must name the fix: {err}");
        }
    }

    fn database(name: &str) -> DatabaseRecord {
        DatabaseRecord {
            id: 1,
            name: name.into(),
            path: name.into(),
            created_at: String::new(),
        }
    }

    /// Write the way the server does: the vector is computed outside the
    /// engine and handed over, so the engine records no embedder.
    fn write_with_vector(db: &yantrikdb::YantrikDB, text: &str, vector: &[f32]) {
        db.record(
            text,
            "semantic",
            0.5,
            0.0,
            604800.0,
            &serde_json::json!({}),
            vector,
            "default",
            0.8,
            "general",
            "user",
            None,
        )
        .unwrap();
    }

    fn open(dir: &Path, name: &str, dim: usize, key: Option<&[u8; 32]>) -> yantrikdb::YantrikDB {
        std::fs::create_dir_all(dir.join(name)).unwrap();
        let p = dir.join(name).join("yantrik.db");
        let p = p.to_str().unwrap();
        match key {
            Some(k) => yantrikdb::YantrikDB::new_encrypted(p, dim, k).unwrap(),
            None => yantrikdb::YantrikDB::new(p, dim).unwrap(),
        }
    }

    #[test]
    fn reads_absence_and_a_recorded_identity() {
        let dir = tempfile::tempdir().unwrap();
        let missing = dir.path().join("missing.db");
        assert_eq!(read_store(&missing, None).unwrap(), StoreRecord::Empty);

        let p = dir.path().join("a.db");
        let c = rusqlite::Connection::open(&p).unwrap();
        c.execute_batch(
            "CREATE TABLE meta(key TEXT PRIMARY KEY, value TEXT);
             CREATE TABLE memories(rid TEXT, text TEXT, embedding BLOB);",
        )
        .unwrap();
        assert_eq!(read_store(&p, None).unwrap(), StoreRecord::Empty);
        // A memory without a vector is in no vector space.
        c.execute("INSERT INTO memories VALUES ('r1', 'x', NULL)", [])
            .unwrap();
        assert_eq!(read_store(&p, None).unwrap(), StoreRecord::Empty);
        // A vector that cannot be tested must not pass for an empty store.
        c.execute("INSERT INTO memories VALUES ('r2', '', x'0000803f')", [])
            .unwrap();
        assert_eq!(read_store(&p, None).unwrap(), StoreRecord::Samples(vec![]));
        c.execute_batch(
            "INSERT INTO meta VALUES ('embedder_dim','64'), ('embedder_name','potion-base-2M');",
        )
        .unwrap();
        assert_eq!(
            read_store(&p, None).unwrap(),
            StoreRecord::Identity {
                name: Some("potion-base-2M".into()),
                dim: 64
            }
        );
    }

    /// The restart that refused to start: a database the server wrote to and
    /// nobody searched. Plain and encrypted, because the Docker image
    /// encrypts by default.
    #[test]
    fn a_written_but_never_searched_database_starts_again() {
        let model = yantrikdb::embedder::BundledEmbedder::new();
        let key = [7u8; 32];
        for key in [None, Some(&key)] {
            let dir = tempfile::tempdir().unwrap();
            let dbs = [database("default")];
            {
                let db = open(dir.path(), "default", 64, key);
                // One vector of the client's own among the server's.
                write_with_vector(&db, "supplied by a client", &[0.125; 64]);
                let text = "the deploy key lives on node4";
                write_with_vector(&db, text, &model.embed(text).unwrap());
                assert!(db.embedder_identity().unwrap().is_none(), "precondition");
            }
            let r = resolve(dir.path(), &dbs, key).unwrap();
            assert_eq!((r.dim, r.proven.as_slice()), (64, &["default".into()][..]));
            // Recorded once, it is not proven again.
            {
                let mut db = open(dir.path(), "default", r.dim, key);
                db.set_embedder(r.embedder.boxed()).unwrap();
                db.adopt_embedder_identity().unwrap();
            }
            let r = resolve(dir.path(), &dbs, key).unwrap();
            assert_eq!((r.dim, r.proven.len()), (64, 0));
        }
    }

    #[test]
    fn vectors_of_unknown_origin_are_still_refused() {
        // The right width is not proof: these are 64 wide like the bundled
        // model's, but clients supplied them.
        let dir = tempfile::tempdir().unwrap();
        {
            let db = open(dir.path(), "default", 64, None);
            let mut v = [0.0f32; 64];
            v[3] = 1.0;
            write_with_vector(&db, "the deploy key lives on node4", &v);
        }
        let err = match resolve(dir.path(), &[database("default")], None) {
            Err(e) => e.to_string(),
            Ok(r) => panic!("accepted foreign vectors as {:?}", r.proven),
        };
        assert!(
            err.contains("client_only") && err.contains("default"),
            "{err}"
        );
    }

    #[test]
    fn an_encrypted_database_without_its_key_is_an_error_not_an_empty_store() {
        let dir = tempfile::tempdir().unwrap();
        {
            let db = open(dir.path(), "default", 64, Some(&[7u8; 32]));
            write_with_vector(&db, "x", &[0.125; 64]);
        }
        for key in [None, Some(&[8u8; 32])] {
            assert!(resolve(dir.path(), &[database("default")], key).is_err());
        }
    }

    /// The default model's half, without the network: the model is asked for
    /// only when the vectors are as wide as its own, and must reproduce them.
    #[test]
    fn the_default_model_must_reproduce_the_vectors_too() {
        struct Fake(f32);
        impl Embedder for Fake {
            fn embed(
                &self,
                text: &str,
            ) -> Result<Vec<f32>, Box<dyn std::error::Error + Send + Sync>> {
                let mut v = vec![self.0; dim8m()];
                v[text.len()] = 1.0;
                Ok(v)
            }
            fn dim(&self) -> usize {
                dim8m()
            }
        }
        let built = |m: &Fake| vec![("a text".to_string(), m.embed("a text").unwrap())];
        assert_eq!(
            identify(&built(&Fake(0.0)), || Ok(&Fake(0.0))).unwrap(),
            id(Some(AUTO_MODEL), dim8m())
        );
        assert_eq!(
            identify(&built(&Fake(0.5)), || Ok(&Fake(0.0))).unwrap(),
            StoreEvidence::Unidentified
        );
        let minilm = vec![("a text".to_string(), vec![0.1f32; 384])];
        assert_eq!(
            identify(&minilm, || panic!("no model here is 384 wide")).unwrap(),
            StoreEvidence::Unidentified
        );
        // Not being able to check is an error, not a verdict.
        assert!(identify(&built(&Fake(0.0)), || anyhow::bail!("offline")).is_err());
    }

    /// The real engine writes the identity this module reads: a store the
    /// bundled embedder filled must read back as potion-base-2M / 64, and
    /// `auto` must then keep the bundled embedder for it. Uses the engine,
    /// not a hand-built table, so a rename of the meta keys breaks here.
    #[test]
    fn a_real_bundled_store_reads_back_as_bundled() {
        let dir = tempfile::tempdir().unwrap();
        {
            let db = open(dir.path(), "default", 64, None);
            db.record_text(
                "the deploy key lives on node4",
                "semantic",
                0.5,
                0.0,
                604800.0,
                &serde_json::json!({}),
                "default",
                0.8,
                "general",
                "user",
                None,
            )
            .unwrap();
        }
        assert_eq!(
            read_store(&dir.path().join("default/yantrik.db"), None).unwrap(),
            StoreRecord::Identity {
                name: Some("potion-base-2M".into()),
                dim: 64
            }
        );
        let r = resolve(dir.path(), &[database("default")], None).unwrap();
        assert!(matches!(r.embedder, ServerEmbedder::Bundled(_)));
        assert!(r.proven.is_empty());
    }
}
