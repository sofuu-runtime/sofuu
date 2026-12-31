// rt/brain_worker.rs — the Rust-only `W_BRAIN` worker and its coordinator
// client (PLAN-ADAPTIVE-COORDINATOR-ON-DEMAND-LIFECYCLE, L3).
//
// The worker is a separate process reachable only over a length-prefixed Unix
// domain socket. It loads no QuickJS context, no GPU library and no baked JS
// driver: `sofuu __worker brain` takes the shortest possible path from argv to
// a listening socket.
//
// Storage note (2026-12-08): this host builds without the QTSQ codec
// (`SOFUU_QTSQ_DIR` unset), so the worker owns a deterministic segmented store
// in `<store>.worker/` built on the same pure-Rust `Cma` index the runtime
// uses. The `W_BRAIN` lifecycle contract — leases, async flush, warm context,
// two-phase shutdown — is storage-format independent; a QTSQ-backed backend
// can implement the same `dispatch/flush` surface when the codec is linked.
//
// Concurrency: the `Cma` index is intentionally thread-local to the serving
// thread. The async flusher thread owns only serialized batches, so the mmap
// pointer inside the HNSW snapshot is never shared across threads.
//
// Protocol: 4-byte big-endian length | JSON body. Every request carries an
// `id`; the reply carries the same `id`. A worker that cannot answer a
// `PrepareShutdown` with zero work replies `nack_busy` and the coordinator
// aborts the kill.

use std::collections::{BTreeMap, HashSet, VecDeque};
use std::io::{Read, Write};
use std::os::unix::net::{UnixListener, UnixStream};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};

use crate::domains::memory::cma::Cma;
use crate::rt::budget_governor::process_start_abstime;
use crate::rt::continuity::{Envelope, EnvelopeKind};
use crate::rt::deadline::{connect_unix, reap_child, UnixIoDeadline};
use crate::rt::supervisor::{
    classify_replay, DrainStats, IdempotencyClass, PrepareReply, ReplayDirective, WorkerExit,
    WorkerProcess,
};
use crate::rt::wal;

pub const PROTOCOL_VERSION: u32 = 1;
pub const MAX_FRAME_BYTES: usize = 32 * 1024 * 1024;
const MAX_PENDING_WRITES: usize = 4096;
const SEGMENT_BATCH: usize = 1024;
const FLUSH_AFTER_MS: u64 = 150;
const STORE_SCHEMA: &str = "sofuu.worker.brain/1";
const OPS_SCHEMA: &str = "sofuu.worker.opledger/1";
const OPS_FILE: &str = "ops.json";
const SQLITE_WORKER_FILE: &str = "brain.db";
const SQLITE_OPS_TABLE: &str = "_worker_ops";
const OP_ID_MAX: usize = 256;
const ACK_FLUSH_TIMEOUT: Duration = Duration::from_secs(2);
const IDLE_POLL_MS: i32 = 200;
const WORKER_START_TIMEOUT: Duration = Duration::from_secs(10);
const WORKER_FRAME_TIMEOUT: Duration = Duration::from_secs(30);

pub const E_WORKER_BACKPRESSURE: &str = "E_WORKER_BACKPRESSURE";
pub const E_WORKER_PROTOCOL: &str = "E_WORKER_PROTOCOL";
pub const E_WORKER_STORE: &str = "E_WORKER_STORE";

// ── Frames ───────────────────────────────────────────────────────────────

pub fn write_frame(w: &mut impl Write, value: &serde_json::Value) -> std::io::Result<()> {
    let body = serde_json::to_vec(value)?;
    if body.len() > MAX_FRAME_BYTES {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "worker frame exceeds the 32 MiB cap",
        ));
    }
    w.write_all(&(body.len() as u32).to_be_bytes())?;
    w.write_all(&body)?;
    w.flush()
}

pub fn read_frame(r: &mut impl Read) -> std::io::Result<Option<serde_json::Value>> {
    let mut len = [0u8; 4];
    match r.read_exact(&mut len[..1]) {
        Ok(()) => {}
        Err(e) if e.kind() == std::io::ErrorKind::UnexpectedEof => return Ok(None),
        Err(e) => return Err(e),
    }
    r.read_exact(&mut len[1..])?;
    let len = u32::from_be_bytes(len) as usize;
    if len == 0 || len > MAX_FRAME_BYTES {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!("worker frame length {len} is outside 1..={MAX_FRAME_BYTES}"),
        ));
    }
    let mut body = vec![0u8; len];
    r.read_exact(&mut body)?;
    serde_json::from_slice(&body)
        .map(Some)
        .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))
}

// ── Store ────────────────────────────────────────────────────────────────

#[derive(Clone, Debug, Serialize, Deserialize)]
struct StoreManifest {
    schema: String,
    dim: usize,
    epoch: u64,
    segments: Vec<String>,
    records: u64,
    updated_ms: u64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct StoredRecord {
    id: u32,
    vec: Vec<f32>,
    meta: serde_json::Value,
}

/// One committed idempotent operation. Present only after the underlying
/// record is durable, so `committed == true` can never name a lost write.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
struct OpCommit {
    op: String,
    result: serde_json::Value,
    committed_ms: u64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct OpsDoc {
    schema: String,
    #[serde(default)]
    ops: BTreeMap<String, OpCommit>,
}

struct PendingWrite {
    id: u32,
    vec: Vec<f32>,
}

struct FlushBatch {
    epoch: u64,
    records: Vec<StoredRecord>,
    #[cfg(has_sqlite)]
    ops: Vec<(String, String)>,
}

#[derive(Default)]
struct FlushState {
    in_flight: u32,
    error: Option<String>,
}

/// Everything the flusher thread may touch. Deliberately contains no `Cma`:
/// the index (and the mmap pointer inside its HNSW snapshot) stays on the
/// serving thread, which serializes records into an owned `FlushBatch`.
struct Shared {
    dir: PathBuf,
    manifest: Mutex<StoreManifest>,
    /// When present, `W_BRAIN` persists batches and idempotent ops in one
    /// SQLite WAL database instead of JSON+gzip segments.
    #[cfg(has_sqlite)]
    sqlite: Option<Mutex<crate::rt::sqlite_store::SqliteStore>>,
    /// Records remembered but not yet durable (queued + handed to the flusher).
    dirty: AtomicU32,
    /// Uninterruptible critical section counter (§6.1.3).
    critical_guard: AtomicU32,
    bytes_written: AtomicU64,
    state: Mutex<FlushState>,
    cv: Condvar,
    /// Set while the store is being dropped so a retrying flusher can stop
    /// instead of hanging the join on a permanently failing disk.
    stop: AtomicBool,
}

impl Shared {
    fn complete_batch(&self, batch_size: usize, bytes: u64) {
        self.dirty.fetch_sub(batch_size as u32, Ordering::SeqCst);
        self.bytes_written.fetch_add(bytes, Ordering::Relaxed);
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        state.in_flight = state.in_flight.saturating_sub(1);
        state.error = None;
        drop(state);
        self.cv.notify_all();
    }

    fn fail_batch(&self, error: String) {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        state.in_flight = state.in_flight.saturating_sub(1);
        state.error = Some(error);
        drop(state);
        self.cv.notify_all();
    }
}

struct BrainStore {
    store_path: String,
    dim: usize,
    cma: Cma,
    shared: Arc<Shared>,
    pending: VecDeque<PendingWrite>,
    /// Durable idempotency ledger, keyed by the caller's `op_id`. Only
    /// entries whose record has been flushed are published here.
    ops: BTreeMap<String, OpCommit>,
    /// Acknowledged keyed writes not yet flushed. They are deliberately not
    /// persisted: a crash before the flush replays the write, and the Cma
    /// text index merges it back onto the same record.
    pending_ops: BTreeMap<String, OpCommit>,
    ops_path: PathBuf,
    tx: Option<Sender<FlushBatch>>,
    flusher: Option<std::thread::JoinHandle<()>>,
    last_flush_ms: u64,
    last_error: Option<String>,
}

fn path_is_sqlite_ext(path: &str) -> bool {
    let lower = path.to_ascii_lowercase();
    lower.ends_with(".db") || lower.ends_with(".sqlite") || lower.ends_with(".sqlite3")
}

impl BrainStore {
    fn open(store_path: &str, requested_dim: usize) -> Result<Self, String> {
        use crate::rt::storage_backend::{existing_brain_file, BackendKind};

        let path = Path::new(store_path);
        let existing = existing_brain_file(path).map_err(|e| e.to_string())?;
        if existing == Some(BackendKind::Qtsq) {
            return Err(format!("{E_WORKER_STORE}: {store_path} requires the native QTSQ backend"));
        }
        let existing_sqlite = existing == Some(BackendKind::Sqlite);
        if existing_sqlite && !cfg!(has_sqlite) {
            return Err(format!("{E_WORKER_STORE}: {store_path} requires SQLite support"));
        }
        let dir = PathBuf::from(format!("{store_path}.worker"));
        // Preserve legacy worker manifests, but a real SQLite file at the
        // requested path takes precedence over a sibling worker directory.
        let use_sqlite = cfg!(has_sqlite) && (existing_sqlite || !dir.join("manifest.json").exists());
        let direct_sqlite = use_sqlite && (existing_sqlite || path_is_sqlite_ext(store_path));
        if !direct_sqlite {
            std::fs::create_dir_all(&dir)
                .map_err(|e| format!("{E_WORKER_STORE}: create {dir:?}: {e}"))?;
            restrict_dir(&dir);
        } else if let Some(parent) = Path::new(store_path).parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)
                    .map_err(|e| format!("{E_WORKER_STORE}: create {parent:?}: {e}"))?;
            }
        }
        let ops_path = dir.join(OPS_FILE);

        #[cfg(has_sqlite)]
        let (sqlite_opt, ops, manifest, records) = if use_sqlite {
            use crate::rt::sqlite_store::{SqliteStore, SqliteStoreConfig};

            let db_path = if direct_sqlite {
                path.to_path_buf()
            } else {
                dir.join(SQLITE_WORKER_FILE)
            };
            let cfg = SqliteStoreConfig {
                dim: requested_dim,
                space: String::new(),
                strict_durability: true,
                busy_timeout_ms: 5000,
                require_encrypted: false,
            };
            let store = SqliteStore::open_rw(&db_path, &cfg)
                .map_err(|e| format!("{E_WORKER_STORE}: open sqlite {db_path:?}: {e}"))?;
            let dim = if store.dim() > 0 {
                store.dim()
            } else {
                requested_dim
            };
            let raw_recs = store
                .load_all_records()
                .map_err(|e| format!("{E_WORKER_STORE}: load sqlite records: {e}"))?;
            let mut merged: BTreeMap<u32, StoredRecord> = BTreeMap::new();
            let mut max_epoch = 1u64;
            for r in raw_recs {
                max_epoch = max_epoch.max(r.epoch);
                let meta: serde_json::Value = serde_json::from_str(&r.metadata)
                    .unwrap_or_else(|_| serde_json::json!({ "text": r.text, "vector_index": r.id }));
                merged.insert(
                    r.id as u32,
                    StoredRecord {
                        id: r.id as u32,
                        vec: r.vec,
                        meta,
                    },
                );
            }
            let mut ops: BTreeMap<String, OpCommit> = BTreeMap::new();
            for row in store
                .table_scan(SQLITE_OPS_TABLE)
                .map_err(|e| format!("{E_WORKER_STORE}: load sqlite ops: {e}"))?
            {
                let op: OpCommit = serde_json::from_str(&row.row_json)
                    .map_err(|e| format!("{E_WORKER_STORE}: parse sqlite op {}: {e}", row.row_key))?;
                ops.insert(row.row_key, op);
            }
            for (id, body) in store.load_brain_ops()
                .map_err(|e| format!("{E_WORKER_STORE}: load op ledger: {e}"))?
            {
                let op = serde_json::from_str(&body)
                    .map_err(|e| format!("{E_WORKER_STORE}: parse ledger op {id}: {e}"))?;
                ops.insert(id, op);
            }
            let m = StoreManifest {
                schema: crate::rt::sqlite_store::SQLITE_SCHEMA_VERSION.to_string(),
                dim,
                epoch: max_epoch,
                segments: Vec::new(),
                records: merged.len() as u64,
                updated_ms: now_ms(),
            };
            (Some(Mutex::new(store)), ops, m, merged)
        } else {
            let (ops, manifest, records) = load_legacy_worker_store(&dir, &ops_path, requested_dim)?;
            (None, ops, manifest, records)
        };

        #[cfg(not(has_sqlite))]
        let (ops, manifest, records) = load_legacy_worker_store(&dir, &ops_path, requested_dim)?;

        let dim = if manifest.dim > 0 {
            manifest.dim
        } else {
            requested_dim
        };
        if dim == 0 {
            return Err(format!("{E_WORKER_STORE}: dimension must be > 0"));
        }
        let mut cma = Cma::new(dim);
        if !records.is_empty() {
            let n = records.len();
            let mut vecs = Vec::with_capacity(n * dim);
            let mut values = Vec::with_capacity(n);
            for (expect, rec) in records.values().enumerate() {
                if rec.id as usize != expect {
                    return Err(format!(
                        "{E_WORKER_STORE}: non-contiguous record id {} (expected {expect})",
                        rec.id
                    ));
                }
                if rec.vec.len() != dim {
                    return Err(format!(
                        "{E_WORKER_STORE}: record {} has dim {}, expected {dim}",
                        rec.id,
                        rec.vec.len()
                    ));
                }
                vecs.extend_from_slice(&rec.vec);
                values.push(rec.meta.clone());
            }
            if !cma.hydrate_from_values(&vecs, n, dim, values, None) {
                return Err(format!(
                    "{E_WORKER_STORE}: hydrate rejected the record table"
                ));
            }
        }
        let shared = Arc::new(Shared {
            dir: dir.clone(),
            manifest: Mutex::new(manifest),
            #[cfg(has_sqlite)]
            sqlite: sqlite_opt,
            dirty: AtomicU32::new(0),
            critical_guard: AtomicU32::new(0),
            bytes_written: AtomicU64::new(0),
            state: Mutex::new(FlushState::default()),
            cv: Condvar::new(),
            stop: AtomicBool::new(false),
        });
        // Orphan segments from a crash between "segment written" and
        // "manifest published" are not referenced and are reclaimed lazily.
        if !use_sqlite {
            let keep = shared
                .manifest
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .segments
                .clone();
            cleanup_orphans(&dir, &keep);
        }
        let (tx, rx) = mpsc::channel::<FlushBatch>();
        let thread_shared = shared.clone();
        let handle = std::thread::Builder::new()
            .name("sofuu-brain-flusher".to_string())
            .spawn(move || flusher_loop(thread_shared, rx))
            .map_err(|e| format!("{E_WORKER_STORE}: flusher thread: {e}"))?;
        Ok(Self {
            store_path: store_path.to_string(),
            dim,
            cma,
            shared,
            pending: VecDeque::new(),
            ops,
            pending_ops: BTreeMap::new(),
            ops_path,
            tx: Some(tx),
            flusher: Some(handle),
            last_flush_ms: 0,
            last_error: None,
        })
    }

    fn remember(
        &mut self,
        vec: Vec<f32>,
        text: String,
        role: String,
        kv_page_id: u32,
    ) -> Result<u32, String> {
        if vec.len() != self.dim {
            return Err(format!(
                "{E_WORKER_STORE}: vector length {} != dim {}",
                vec.len(),
                self.dim
            ));
        }
        if self.pending.len() >= MAX_PENDING_WRITES {
            return Err(format!(
                "{E_WORKER_BACKPRESSURE}: {MAX_PENDING_WRITES} writes are already queued"
            ));
        }
        let id = self.cma.remember(&vec, &text, &role, kv_page_id);
        if id < 0 {
            return Err(format!("{E_WORKER_STORE}: remember rejected the record"));
        }
        self.queue_record(id as u32, vec);
        Ok(id as u32)
    }

    /// Validate and dedupe a keyed write against the durable ledger. Shared
    /// by the plain and entity remember paths so they cannot drift on the
    /// replay contract (§6.3.2).
    fn keyed_begin(&self, op_id: &str) -> Result<Option<u32>, String> {
        if op_id.is_empty() {
            return Err(format!(
                "{E_WORKER_PROTOCOL}: brain_remember requires a non-empty op_id"
            ));
        }
        if op_id.len() > OP_ID_MAX {
            return Err(format!(
                "{E_WORKER_PROTOCOL}: op_id exceeds {OP_ID_MAX} bytes"
            ));
        }
        if let Some(done) = self.ops.get(op_id).or_else(|| self.pending_ops.get(op_id)) {
            let id = done
                .result
                .get("id")
                .and_then(|v| v.as_u64())
                .ok_or_else(|| format!("{E_WORKER_STORE}: committed op {op_id} has no id"))?;
            return Ok(Some(id as u32));
        }
        Ok(None)
    }

    fn queue_record(&mut self, id: u32, vec: Vec<f32>) {
        self.pending.push_back(PendingWrite { id, vec });
        self.shared.dirty.fetch_add(1, Ordering::SeqCst);
    }

    /// Idempotent-keyed write (§6.3.2). The ACK stays off the fsync path: the
    /// write is queued exactly like a plain remember, and the op stays
    /// `pending` until the flusher makes the record durable. A replay of a
    /// pending op returns the same id; after a crash the replay re-executes
    /// `remember`, which the Cma text index merges onto the same record.
    fn remember_keyed(
        &mut self,
        vec: Vec<f32>,
        text: String,
        role: String,
        kv_page_id: u32,
        op_id: &str,
    ) -> Result<(u32, bool), String> {
        if let Some(id) = self.keyed_begin(op_id)? {
            return Ok((id, true));
        }
        let id = self.remember(vec, text, role, kv_page_id)?;
        self.pending_ops.insert(
            op_id.to_string(),
            OpCommit {
                op: "brain_remember".to_string(),
                result: serde_json::json!({ "id": id }),
                committed_ms: now_ms(),
            },
        );
        if self.pending.len() >= 128 {
            self.dispatch_pending()?;
        }
        Ok((id, false))
    }

    /// Entity-scoped remember for the JS brain surface (`rememberEntity` and
    /// `rememberEntityTurn`). `entity`/`entity_type` land on a fresh row and
    /// the hit stream returns them, so agent.js can filter private scopes out
    /// of a shared physical store. `scoped` selects the accumulating
    /// `agent:<name>:<fp>` address instead of the upsert-by-name root.
    fn remember_entity_keyed(
        &mut self,
        vec: Vec<f32>,
        text: String,
        name: String,
        etype: String,
        scoped: bool,
        op_id: &str,
    ) -> Result<(u32, bool), String> {
        if let Some(id) = self.keyed_begin(op_id)? {
            return Ok((id, true));
        }
        if vec.len() != self.dim {
            return Err(format!(
                "{E_WORKER_STORE}: vector length {} != dim {}",
                vec.len(),
                self.dim
            ));
        }
        if self.pending.len() >= MAX_PENDING_WRITES {
            return Err(format!(
                "{E_WORKER_BACKPRESSURE}: {MAX_PENDING_WRITES} writes are already queued"
            ));
        }
        let id = if scoped {
            self.cma
                .remember_entity_scoped(&vec, &text, &name, &etype)
        } else {
            self.cma.remember_entity(&vec, &text, &name, &etype)
        };
        if id < 0 {
            return Err(format!("{E_WORKER_STORE}: rememberEntity rejected the record"));
        }
        self.queue_record(id as u32, vec);
        self.pending_ops.insert(
            op_id.to_string(),
            OpCommit {
                op: "brain_remember_entity".to_string(),
                result: serde_json::json!({ "id": id }),
                committed_ms: now_ms(),
            },
        );
        if self.pending.len() >= 128 {
            self.dispatch_pending()?;
        }
        Ok((id as u32, false))
    }

    #[cfg(test)]
    fn committed_op(&self, op_id: &str) -> Option<&OpCommit> {
        self.ops.get(op_id)
    }

    fn check_committed(&self, op_id: &str) -> serde_json::Value {
        match self.ops.get(op_id) {
            Some(done) => serde_json::json!({
                "op_id": op_id,
                "committed": true,
                "op": done.op,
                "result": done.result,
                "committed_ms": done.committed_ms,
            }),
            None => serde_json::json!({ "op_id": op_id, "committed": false }),
        }
    }

    /// Promote pending ops only after the store is quiet and every record
    /// they reference is durable. Called from the idle tick and from
    /// `flush_sync`; never from an RPC reply path.
    fn promote_idle_ops(&mut self) {
        if !self.pending_ops.is_empty()
            && self.pending.is_empty()
            && self.shared.dirty.load(Ordering::SeqCst) == 0
        {
            if let Err(e) = self.promote_pending_ops() {
                self.last_error = Some(e);
            }
        }
    }

    fn promote_pending_ops(&mut self) -> Result<(), String> {
        if self.pending_ops.is_empty() {
            return Ok(());
        }
        let promoted: Vec<(String, OpCommit)> = std::mem::take(&mut self.pending_ops)
            .into_iter()
            .collect();
        for (op_id, entry) in &promoted {
            self.ops.insert(op_id.clone(), entry.clone());
        }
        if let Err(e) = self.publish_ops() {
            for (op_id, _) in &promoted {
                self.ops.remove(op_id);
            }
            self.pending_ops.extend(promoted);
            return Err(e);
        }
        Ok(())
    }

    fn publish_ops(&self) -> Result<(), String> {
        #[cfg(has_sqlite)]
        if self.shared.sqlite.is_some() {
            // The flusher commits the record and its operation in one transaction.
            return Ok(());
        }
        let doc = OpsDoc {
            schema: OPS_SCHEMA.to_string(),
            ops: self.ops.clone(),
        };
        let body = serde_json::to_vec_pretty(&doc).map_err(|e| e.to_string())?;
        let tmp = self.ops_path.with_file_name(format!("{OPS_FILE}.tmp"));
        std::fs::write(&tmp, &body)
            .map_err(|e| format!("{E_WORKER_STORE}: write {OPS_FILE}: {e}"))?;
        // A ledger rename is a critical section, like the manifest publish.
        let _guard = CriticalGuard::enter(&self.shared.critical_guard);
        if !wal::publish_paths(&tmp, &self.ops_path) {
            return Err(format!("{E_WORKER_STORE}: publish {OPS_FILE} failed"));
        }
        Ok(())
    }

    fn queue_dirty_from_cma(&mut self) {
        let dirty = self.cma.take_dirty();
        for id in dirty {
            let vec = self.cma.index.vector(id);
            if vec.len() == self.dim {
                self.queue_record(id, vec);
            }
        }
        if self.pending.len() >= 128 {
            let _ = self.dispatch_pending();
        }
    }

    fn recall(
        &mut self,
        vec: &[f32],
        k: usize,
        query_text: Option<&str>,
    ) -> Result<Vec<serde_json::Value>, String> {
        if vec.len() != self.dim {
            return Err(format!(
                "{E_WORKER_STORE}: query length {} != dim {}",
                vec.len(),
                self.dim
            ));
        }
        let k = k.clamp(1, 256);
        let hits = match query_text.filter(|t| !t.is_empty()) {
            Some(text) => self.cma.recall_tokens(vec, k, text),
            None => self.cma.recall(vec, k),
        };
        Ok(hits
            .into_iter()
            .map(|h| {
                serde_json::json!({
                    "id": h.id,
                    "distance": h.distance,
                    "score": h.score,
                    "role": h.role,
                    "text": h.text,
                    "tier": h.tier,
                    "strength": h.strength,
                    "entity": h.entity,
                    "fusion": h.fusion,
                })
            })
            .collect())
    }

    fn stats(&self) -> serde_json::Value {
        let (count, live) = (self.cma.len(), self.cma.live_len());
        let manifest = self
            .shared
            .manifest
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        #[cfg(has_sqlite)]
        let backend = if self.shared.sqlite.is_some() {
            "sqlite-wal"
        } else {
            "worker-legacy"
        };
        #[cfg(not(has_sqlite))]
        let backend = "worker-legacy";
        serde_json::json!({
            "path": self.store_path,
            "backend": backend,
            "dim": self.dim,
            "count": count,
            "live": live,
            "epoch": manifest.epoch,
            "segments": manifest.segments.len(),
            "dirty": self.shared.dirty.load(Ordering::SeqCst),
            "pending": self.pending.len(),
            "idempotent_ops": self.ops.len() + self.pending_ops.len(),
            "bytes_written": self.shared.bytes_written.load(Ordering::Relaxed),
            "flush_error": self.last_error.clone(),
        })
    }

    /// Serialize every queued record into one or more owned batches and hand
    /// them to the flusher thread. The serving thread never writes segments.
    fn dispatch_pending(&mut self) -> Result<(), String> {
        if self.pending.is_empty() {
            return Ok(());
        }
        let tx = self
            .tx
            .as_ref()
            .ok_or_else(|| format!("{E_WORKER_STORE}: flusher is shut down"))?;
        let metadata = self.cma.records_value();
        let records = metadata
            .get("records")
            .and_then(|v| v.as_array())
            .cloned()
            .unwrap_or_default();
        let epoch = {
            let m = self
                .shared
                .manifest
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            m.epoch.saturating_add(1)
        };
        let take = self.pending.len().min(SEGMENT_BATCH * 4);
        let drained: Vec<PendingWrite> = self.pending.drain(..take).collect();
        let out: Vec<StoredRecord> = drained
            .into_iter()
            .map(|p| {
                let meta = records
                    .get(p.id as usize)
                    .cloned()
                    .unwrap_or_else(|| serde_json::json!({ "vector_index": p.id }));
                StoredRecord {
                    id: p.id,
                    vec: p.vec,
                    meta,
                }
            })
            .collect();
        let batch = FlushBatch {
            epoch,
            #[cfg(has_sqlite)]
            ops: if self.shared.sqlite.is_some() {
                let ids: std::collections::HashSet<_> = out.iter().map(|r| r.id as u64).collect();
                let remaining: std::collections::HashSet<_> =
                    self.pending.iter().map(|r| r.id as u64).collect();
                self.pending_ops.iter().filter(|(_, op)| {
                    op.result["id"].as_u64()
                        .is_some_and(|id| ids.contains(&id) && !remaining.contains(&id))
                }).map(|(id, op)| (id.clone(), serde_json::json!({
                    "op": op.op,
                    "result": op.result,
                    "committed_ms": op.committed_ms,
                }).to_string()))
                    .collect()
            } else {
                Vec::new()
            },
            records: out,
        };
        {
            let mut state = self.shared.state.lock().unwrap_or_else(|e| e.into_inner());
            state.in_flight = state.in_flight.saturating_add(1);
        }
        if let Err(e) = tx.send(batch) {
            // The channel is gone: restore the writes so a later retry (or
            // the next boot from a clean manifest) never loses them.
            let mut state = self.shared.state.lock().unwrap_or_else(|e| e.into_inner());
            state.in_flight = state.in_flight.saturating_sub(1);
            state.error = Some(e.to_string());
            drop(state);
            let batch = e.0;
            for rec in batch.records.into_iter().rev() {
                self.pending.push_front(PendingWrite {
                    id: rec.id,
                    vec: rec.vec,
                });
            }
            return Err(format!("{E_WORKER_STORE}: flusher channel closed"));
        }
        self.last_flush_ms = now_ms();
        Ok(())
    }

    /// Durability barrier: dispatch everything and wait for the flusher.
    fn flush_sync(&mut self, timeout: Duration) -> bool {
        let deadline = Instant::now() + timeout;
        loop {
            if let Err(e) = self.dispatch_pending() {
                self.last_error = Some(e);
                return false;
            }
            let mut state = self.shared.state.lock().unwrap_or_else(|e| e.into_inner());
            if state.in_flight == 0 && self.shared.dirty.load(Ordering::SeqCst) == 0 {
                state.error = None;
                drop(state);
                // The records are durable now; the idempotency ledger can
                // name them. This is the only promotion point besides idle.
                if let Err(e) = self.promote_pending_ops() {
                    self.last_error = Some(e);
                    return false;
                }
                return true;
            }
            if let Some(err) = state.error.clone() {
                self.last_error = Some(err);
                return false;
            }
            let left = deadline.saturating_duration_since(Instant::now());
            if left.is_zero() {
                self.last_error = Some(format!("flush timed out after {:?}", timeout));
                return false;
            }
            let (guard, _) = self
                .shared
                .cv
                .wait_timeout(state, left.min(Duration::from_millis(25)))
                .unwrap_or_else(|e| e.into_inner());
            state = guard;
        }
    }

    /// Called between RPCs and on an idle socket tick: flush on a small delay
    /// rather than an fsync per write.
    fn maybe_flush(&mut self) {
        if self.pending.is_empty() {
            return;
        }
        if now_ms().saturating_sub(self.last_flush_ms) >= FLUSH_AFTER_MS
            || self.pending.len() >= 128
        {
            if let Err(e) = self.dispatch_pending() {
                self.last_error = Some(e);
            }
        }
    }

    fn shutdown_flusher(&mut self) {
        if self.tx.is_none() {
            return;
        }
        let _ = self.flush_sync(Duration::from_secs(5));
        self.shared.stop.store(true, Ordering::SeqCst);
        // Dropping the sender ends the flusher loop once the queue is drained.
        self.tx.take();
        if let Some(handle) = self.flusher.take() {
            let end = Instant::now() + Duration::from_millis(500);
            while !handle.is_finished() && Instant::now() < end {
                std::thread::sleep(Duration::from_millis(5));
            }
            if handle.is_finished() {
                let _ = handle.join();
            } else {
                eprintln!("[E_TIMEOUT] brain flusher did not stop");
            }
        }
    }

    fn warm_context(&self) -> Envelope {
        let stats = self.stats();
        let doc = self.cma.records_value();
        let mut snippets: Vec<String> = doc
            .get("records")
            .and_then(|v| v.as_array())
            .map(|rows| {
                rows.iter()
                    .rev()
                    .filter_map(|r| r.get("text").and_then(|t| t.as_str()))
                    .filter(|t| !t.is_empty())
                    .take(16)
                    .map(|t| t.chars().take(64).collect())
                    .collect()
            })
            .unwrap_or_default();
        snippets.shrink_to_fit();
        let epoch = stats.get("epoch").and_then(|v| v.as_u64()).unwrap_or(0);
        Envelope::new(
            EnvelopeKind::Brain,
            self.store_path.clone(),
            epoch,
            // Working facts are memory content: never disk without a sealer.
            true,
            serde_json::json!({
                "brain_path": self.store_path,
                "dim": self.dim,
                "count": stats.get("count").cloned().unwrap_or(serde_json::Value::Null),
                "live": stats.get("live").cloned().unwrap_or(serde_json::Value::Null),
                "manifest_epoch": epoch,
                "snippets": snippets,
            }),
        )
    }
}

impl Drop for BrainStore {
    fn drop(&mut self) {
        self.shutdown_flusher();
    }
}

fn flusher_loop(shared: Arc<Shared>, rx: Receiver<FlushBatch>) {
    while let Ok(batch) = rx.recv() {
        let size = batch.records.len();
        let bytes = loop {
            match write_batch(&shared, &batch) {
                Ok(written) => break written,
                Err(e) => {
                    eprintln!("[sofuu/brain-worker] flush failed: {e}");
                    if shared.stop.load(Ordering::SeqCst) {
                        // The store is closing and durability cannot be
                        // established; do not hang the join forever. The
                        // caller's flush barrier has already timed out/NACKed.
                        shared.fail_batch(e);
                        return;
                    }
                    // Wake explicit flush callers on the first failure. Keep
                    // the batch for a background retry while the worker lives.
                    {
                        let mut state = shared.state.lock().unwrap_or_else(|poison| poison.into_inner());
                        state.error = Some(e);
                        shared.cv.notify_all();
                    }
                    std::thread::sleep(Duration::from_millis(200));
                }
            }
        };
        shared.complete_batch(size, bytes);
    }
}

thread_local! {
    /// A2: the flusher's gzip scratch. `RetainOneChunk` keeps one 2 MiB
    /// mapping across flushes (only the written tail is resident), so a
    /// 1,024-record segment no longer mallocs/frees a fresh body per file.
    /// `new_shared` registers the arena with the global purge dispatch, so
    /// `Warn`/`Critical` decommit the retained scratch and `runtime status`
    /// sees its bytes. Accounted under `Brain(0)` — the flusher is a single
    /// thread and the store id is not known at this layer.
    static FLUSH_ARENA: std::cell::RefCell<std::sync::Arc<sofuu_alloc::arena::SofuuArena>> =
        std::cell::RefCell::new(sofuu_alloc::arena::SofuuArena::new_shared(
            2 * 1024 * 1024,
            sofuu_alloc::arena::ArenaMode::RetainOneChunk,
            sofuu_alloc::account::MemoryAccount::global(
                sofuu_alloc::account::AccountId::Brain(0),
            ),
        ));
}

/// `std::io::Write` sink over one arena slice: gzip writes into the retained
/// chunk instead of growing a `Vec`. A full buffer is an error, never a
/// silent truncation; the caller sizes it from the deflate worst case.
struct ArenaSink<'a> {
    buf: &'a mut [u8],
    len: usize,
}

impl std::io::Write for ArenaSink<'_> {
    fn write(&mut self, data: &[u8]) -> std::io::Result<usize> {
        if self.len + data.len() > self.buf.len() {
            return Err(std::io::Error::new(
                std::io::ErrorKind::WriteZero,
                "flush scratch exhausted",
            ));
        }
        self.buf[self.len..self.len + data.len()].copy_from_slice(data);
        self.len += data.len();
        Ok(data.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

/// Deflate worst case: stored blocks add 5 bytes per 16 KiB plus header and
/// trailer. One KiB of slack absorbs the gzip framing.
fn gzip_bound(len: usize) -> usize {
    len.saturating_add(len / 16_384 * 5 + 1024)
}

type LegacyWorkerStore = (
    BTreeMap<String, OpCommit>,
    StoreManifest,
    BTreeMap<u32, StoredRecord>,
);

fn load_legacy_worker_store(
    dir: &Path,
    ops_path: &Path,
    requested_dim: usize,
) -> Result<LegacyWorkerStore, String> {
    let ops = if ops_path.exists() {
        let body = std::fs::read(ops_path)
            .map_err(|e| format!("{E_WORKER_STORE}: read {OPS_FILE}: {e}"))?;
        let doc: OpsDoc = serde_json::from_slice(&body)
            .map_err(|e| format!("{E_WORKER_STORE}: parse {OPS_FILE}: {e}"))?;
        if doc.schema != OPS_SCHEMA {
            return Err(format!(
                "{E_WORKER_STORE}: unsupported op ledger schema {}",
                doc.schema
            ));
        }
        doc.ops
    } else {
        BTreeMap::new()
    };
    let manifest_path = dir.join("manifest.json");
    let (manifest, records) = if manifest_path.exists() {
        let body = std::fs::read(&manifest_path)
            .map_err(|e| format!("{E_WORKER_STORE}: read manifest: {e}"))?;
        let manifest: StoreManifest = serde_json::from_slice(&body)
            .map_err(|e| format!("{E_WORKER_STORE}: parse manifest: {e}"))?;
        if manifest.schema != STORE_SCHEMA {
            return Err(format!(
                "{E_WORKER_STORE}: unsupported schema {}",
                manifest.schema
            ));
        }
        let merged = load_segments(dir, &manifest)?;
        (manifest, merged)
    } else {
        let m = StoreManifest {
            schema: STORE_SCHEMA.to_string(),
            dim: requested_dim,
            epoch: 1,
            segments: Vec::new(),
            records: 0,
            updated_ms: now_ms(),
        };
        (m, BTreeMap::new())
    };
    Ok((ops, manifest, records))
}

fn write_batch(shared: &Shared, batch: &FlushBatch) -> Result<u64, String> {
    if batch.records.is_empty() {
        return Ok(0);
    }
    #[cfg(has_sqlite)]
    if let Some(sq) = &shared.sqlite {
        use crate::rt::storage_backend::{MemoryRecord, StorageBackend};
        let _guard = CriticalGuard::enter(&shared.critical_guard);
        let mut recs = Vec::with_capacity(batch.records.len());
        let mut est_bytes = 0u64;
        for r in &batch.records {
            let text = r
                .meta
                .get("text")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_string();
            let metadata = r.meta.to_string();
            let tomb = r
                .meta
                .get("tier")
                .and_then(|v| v.as_u64())
                .map(|t| t as u8 == crate::domains::memory::cma::TIER_FORGOTTEN)
                .unwrap_or(false);
            let updated_ms = r
                .meta
                .get("ts")
                .and_then(|v| v.as_i64())
                .unwrap_or_else(|| now_ms() as i64);
            est_bytes = est_bytes
                .saturating_add(text.len() as u64)
                .saturating_add(metadata.len() as u64)
                .saturating_add((r.vec.len() * 4) as u64);
            recs.push(MemoryRecord {
                id: r.id as u64,
                epoch: batch.epoch,
                text,
                metadata,
                vec: r.vec.clone(),
                tombstone: tomb,
                updated_ms,
            });
        }
        let mut st = sq.lock().unwrap_or_else(|e| e.into_inner());
        st.put_batch_with_ops(&recs, &batch.ops)
            .map_err(|e| format!("{E_WORKER_STORE}: sqlite put_batch: {e}"))?;
        st.flush()
            .map_err(|e| format!("{E_WORKER_STORE}: sqlite flush: {e}"))?;
        drop(st);
        let mut m = shared.manifest.lock().unwrap_or_else(|e| e.into_inner());
        m.epoch = batch.epoch;
        m.records = m.records.saturating_add(batch.records.len() as u64);
        m.updated_ms = now_ms();
        return Ok(est_bytes);
    }
    let mut names = Vec::new();
    let mut written = 0u64;
    for (seq, chunk) in batch.records.chunks(SEGMENT_BATCH).enumerate() {
        let name = format!("seg-{:06}-{seq:06}.json.gz", batch.epoch);
        let path = shared.dir.join(&name);
        let json = serde_json::to_vec(&chunk).map_err(|e| e.to_string())?;
        let mut body_len = 0usize;
        FLUSH_ARENA.with(|cell| -> Result<(), String> {
            let arena = cell.borrow();
            // SAFETY: the previous iteration's `ArenaBuf` was dropped when
            // that closure returned; nothing borrows the arena here.
            unsafe { arena.reset_shared() };
            let cap = gzip_bound(json.len());
            let mut buf = arena
                .alloc(cap, 16)
                .map_err(|e| format!("E_MEM_BUDGET: flush scratch: {e:?}"))?;
            let sink = ArenaSink {
                buf: buf.as_mut_slice(),
                len: 0,
            };
            let mut enc = flate2::write::GzEncoder::new(
                sink,
                flate2::Compression::fast(),
            );
            enc.write_all(&json).map_err(|e| e.to_string())?;
            let sink = enc.finish().map_err(|e| e.to_string())?;
            body_len = sink.len;
            std::fs::write(shared.dir.join(format!("{name}.tmp")), &sink.buf[..body_len])
                .map_err(|e| format!("write {name}.tmp: {e}"))?;
            Ok(())
        })?;
        let tmp = shared.dir.join(format!("{name}.tmp"));
        if !wal::publish_paths(&tmp, &path) {
            return Err(format!("publish {path:?} failed"));
        }
        written = written.saturating_add(body_len as u64);
        names.push(name);
    }
    {
        // §6.1.3: the manifest rename is uninterruptible. A drain that sees a
        // non-zero guard NACKs instead of tearing the rename.
        let _guard = CriticalGuard::enter(&shared.critical_guard);
        let mut m = shared.manifest.lock().unwrap_or_else(|e| e.into_inner());
        m.epoch = batch.epoch;
        m.segments.extend(names);
        m.records = m.records.saturating_add(batch.records.len() as u64);
        m.updated_ms = now_ms();
        let body = serde_json::to_vec_pretty(&*m).map_err(|e| e.to_string())?;
        let tmp = shared.dir.join("manifest.json.tmp");
        std::fs::write(&tmp, &body).map_err(|e| format!("write manifest: {e}"))?;
        if !wal::publish_paths(&tmp, &shared.dir.join("manifest.json")) {
            return Err("publish manifest failed".to_string());
        }
    }
    Ok(written)
}

fn load_segments(
    dir: &Path,
    manifest: &StoreManifest,
) -> Result<BTreeMap<u32, StoredRecord>, String> {
    let mut merged: BTreeMap<u32, StoredRecord> = BTreeMap::new();
    for name in &manifest.segments {
        if name.contains('/') || name.contains('\\') || name.contains("..") {
            return Err(format!("{E_WORKER_STORE}: unsafe segment name {name}"));
        }
        let path = dir.join(name);
        let body =
            std::fs::read(&path).map_err(|e| format!("{E_WORKER_STORE}: read {name}: {e}"))?;
        let plain = gunzip(&body).map_err(|e| format!("{E_WORKER_STORE}: {name}: {e}"))?;
        let recs: Vec<StoredRecord> = serde_json::from_slice(&plain)
            .map_err(|e| format!("{E_WORKER_STORE}: parse {name}: {e}"))?;
        for rec in recs {
            if rec.vec.len() != manifest.dim && manifest.dim > 0 {
                return Err(format!(
                    "{E_WORKER_STORE}: {name} record {} has dim {} != {}",
                    rec.id,
                    rec.vec.len(),
                    manifest.dim
                ));
            }
            // Later segments win: an appended record id is a newer version.
            merged.insert(rec.id, rec);
        }
    }
    Ok(merged)
}

fn cleanup_orphans(dir: &Path, keep: &[String]) {
    let keep: HashSet<&str> = keep.iter().map(|s| s.as_str()).collect();
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    let now = std::time::SystemTime::now();
    for entry in entries.flatten() {
        let name = entry.file_name().to_string_lossy().to_string();
        if !name.starts_with("seg-") || keep.contains(name.as_str()) {
            continue;
        }
        let Ok(meta) = entry.metadata() else { continue };
        let Ok(modified) = meta.modified() else {
            continue;
        };
        // Only reclaim files old enough that no in-flight flush owns them.
        if now
            .duration_since(modified)
            .map(|d| d.as_secs() > 600)
            .unwrap_or(false)
        {
            let _ = std::fs::remove_file(entry.path());
        }
    }
}

fn gunzip(body: &[u8]) -> Result<Vec<u8>, String> {
    use flate2::read::GzDecoder;
    let mut out = Vec::new();
    GzDecoder::new(body)
        .read_to_end(&mut out)
        .map_err(|e| e.to_string())?;
    Ok(out)
}

// ── Gate: leases / in-flight / dirty / critical guards ───────────────────

#[derive(Default)]
struct Gate {
    leases: AtomicU32,
    in_flight: AtomicU32,
    lease_ids: Mutex<HashSet<u64>>,
    next_lease: AtomicU64,
    draining: AtomicBool,
}

impl Gate {
    fn can_shutdown(&self) -> bool {
        self.leases.load(Ordering::SeqCst) == 0 && self.in_flight.load(Ordering::SeqCst) == 0
    }

    fn acquire(&self) -> u64 {
        let id = self.next_lease.fetch_add(1, Ordering::SeqCst).max(1);
        self.lease_ids
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(id);
        self.leases.fetch_add(1, Ordering::SeqCst);
        id
    }

    fn release(&self, id: u64) -> bool {
        if self
            .lease_ids
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .remove(&id)
        {
            self.leases.fetch_sub(1, Ordering::SeqCst);
            true
        } else {
            false
        }
    }
}

struct InFlight<'a>(&'a Gate);

impl<'a> InFlight<'a> {
    fn enter(gate: &'a Gate) -> Self {
        gate.in_flight.fetch_add(1, Ordering::SeqCst);
        Self(gate)
    }
}

impl Drop for InFlight<'_> {
    fn drop(&mut self) {
        self.0.in_flight.fetch_sub(1, Ordering::SeqCst);
    }
}

/// An uninterruptible critical section (§6.1.3). A drain that observes a
/// non-zero guard must NACK rather than tear a manifest rename.
struct CriticalGuard<'a>(&'a AtomicU32);

impl<'a> CriticalGuard<'a> {
    fn enter(counter: &'a AtomicU32) -> Self {
        counter.fetch_add(1, Ordering::SeqCst);
        Self(counter)
    }
}

impl Drop for CriticalGuard<'_> {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::SeqCst);
    }
}

// ── Server ───────────────────────────────────────────────────────────────

pub fn runtime_dir() -> PathBuf {
    if let Some(dir) = std::env::var_os("SOFUU_RUNTIME_DIR") {
        return PathBuf::from(dir);
    }
    if let Some(dir) = std::env::var_os("XDG_RUNTIME_DIR") {
        return PathBuf::from(dir).join("sofuu");
    }
    std::env::temp_dir().join("sofuu-run")
}

/// A socket path the kernel can bind. macOS caps `sun_path` at 104 bytes;
/// an XDG runtime dir or a long temp path can exceed that, so fall back to a
/// per-uid directory under `/tmp` while keeping the same hashed name.
pub fn socket_path_in_runtime(name: &str) -> PathBuf {
    let candidate = runtime_dir().join(name);
    if candidate.as_os_str().as_encoded_bytes().len() < 96 {
        return candidate;
    }
    // SAFETY: getuid has no preconditions.
    let uid = unsafe { libc::getuid() };
    PathBuf::from("/tmp")
        .join(format!("sofuu-{uid}"))
        .join(name)
}

fn socket_path_for(store_path: &str) -> PathBuf {
    let hash = wal::sha256_hex(store_path.as_bytes());
    socket_path_in_runtime(&format!("brain-{}-{}.sock", std::process::id(), &hash[..16]))
}

pub(crate) fn remove_worker_sockets(owner: u32) {
    use std::os::unix::fs::FileTypeExt;
    let prefix = format!("brain-{owner}-");
    let sample = socket_path_in_runtime(&format!("{prefix}{:016x}.sock", 0));
    let Some(dir) = sample.parent() else { return };
    let Ok(entries) = std::fs::read_dir(dir) else { return };
    for entry in entries.flatten() {
        let name = entry.file_name();
        let Some(hash) = name.to_str().and_then(|n| n.strip_prefix(&prefix))
            .and_then(|suffix| suffix.strip_suffix(".sock")) else { continue };
        if hash.len() == 16 && hash.bytes().all(|b| b.is_ascii_hexdigit())
            && entry.file_type().is_ok_and(|kind| kind.is_socket())
        {
            let _ = std::fs::remove_file(entry.path());
        }
    }
}

fn restrict_dir(path: &Path) {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = std::fs::create_dir_all(path);
        let _ = std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o700));
    }
}

fn restrict_socket(path: &Path) {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o600));
    }
}

/// Wait until bytes, EOF, or an error can be read, or the idle tick elapses.
fn wait_readable(fd: std::os::unix::io::RawFd, timeout_ms: i32) -> bool {
    let mut pfd = libc::pollfd {
        fd,
        events: libc::POLLIN,
        revents: 0,
    };
    // SAFETY: one valid pollfd; the call only writes revents.
    let rc = unsafe { libc::poll(&mut pfd, 1, timeout_ms) };
    rc > 0 && (pfd.revents & (libc::POLLIN | libc::POLLHUP | libc::POLLERR)) != 0
}

fn peer_uid(stream: &UnixStream) -> Option<u32> {
    #[cfg(target_os = "macos")]
    {
        use std::os::unix::io::AsRawFd;
        let mut uid: libc::uid_t = 0;
        let mut gid: libc::gid_t = 0;
        // SAFETY: fd is an open socket; getpeereid writes both out params.
        let rc = unsafe { libc::getpeereid(stream.as_raw_fd(), &mut uid, &mut gid) };
        (rc == 0).then_some(uid as u32)
    }
    #[cfg(target_os = "linux")]
    {
        use std::os::unix::io::AsRawFd;
        let fd = stream.as_raw_fd();
        let mut cred: libc::ucred = libc::ucred {
            pid: 0,
            uid: 0,
            gid: 0,
        };
        let mut len = std::mem::size_of::<libc::ucred>() as libc::socklen_t;
        // SAFETY: fd is an open socket; cred and len are writable out params.
        let rc = unsafe {
            libc::getsockopt(
                fd,
                libc::SOL_SOCKET,
                libc::SO_PEERCRED,
                &mut cred as *mut _ as *mut libc::c_void,
                &mut len,
            )
        };
        return (rc == 0).then_some(cred.uid);
    }
    #[cfg(not(any(target_os = "macos", target_os = "linux")))]
    {
        let _ = stream;
        None
    }
}

/// `sofuu __worker brain --socket <path> --store <path> [--dim N]`.
pub fn run_worker_cli(args: &[String]) -> i32 {
    let mut socket: Option<PathBuf> = None;
    let mut store: Option<String> = None;
    let mut dim = 768usize;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--socket" => {
                socket = args.get(i + 1).map(PathBuf::from);
                i += 1;
            }
            "--store" => {
                store = args.get(i + 1).cloned();
                i += 1;
            }
            "--dim" => {
                if let Some(v) = args.get(i + 1).and_then(|v| v.parse::<usize>().ok()) {
                    dim = v;
                }
                i += 1;
            }
            _ => {}
        }
        i += 1;
    }
    let (Some(socket), Some(store)) = (socket, store) else {
        eprintln!(
            "{E_WORKER_PROTOCOL}: usage: sofuu __worker brain --socket <path> --store <path> [--dim N]"
        );
        return 2;
    };
    if let Some(parent) = socket.parent() {
        restrict_dir(parent);
    }
    let _ = std::fs::remove_file(&socket);
    let listener = match UnixListener::bind(&socket) {
        Ok(l) => l,
        Err(e) => {
            eprintln!("{E_WORKER_PROTOCOL}: bind {}: {e}", socket.display());
            return 1;
        }
    };
    restrict_socket(&socket);
    let result = serve_loop(&listener, &socket, &store, dim);
    let _ = std::fs::remove_file(&socket);
    // If the coordinator had to use `_exit`, the worker can be the last
    // owner in this directory. Leave the shared Darwin fallback alone.
    let dir = runtime_dir();
    if socket.parent() == Some(dir.as_path()) {
        let _ = std::fs::remove_dir(dir);
    }
    match result {
        Ok(()) => 0,
        Err(e) => {
            eprintln!("{e}");
            1
        }
    }
}

fn serve_loop(
    listener: &UnixListener,
    socket: &Path,
    store_path: &str,
    dim: usize,
) -> Result<(), String> {
    use std::os::fd::AsRawFd;
    let mut store = BrainStore::open(store_path, dim)?;
    let gate = Gate::default();
    // One coordinator owns the socket. A second connection is refused.
    if !wait_readable(listener.as_raw_fd(), WORKER_START_TIMEOUT.as_millis() as i32) {
        return Err("E_TIMEOUT: brain worker waited for its coordinator".into());
    }
    let (stream, _) = listener
        .accept()
        .map_err(|e| format!("{E_WORKER_PROTOCOL}: accept: {e}"))?;
    let own_uid = unsafe { libc::getuid() } as u32;
    if peer_uid(&stream).is_some_and(|uid| uid != own_uid) {
        return Err(format!("{E_WORKER_PROTOCOL}: peer uid mismatch"));
    }
    let start_time = process_start_abstime(std::process::id()).unwrap_or(0);
    let instance_uuid = crate::rt::crypto::generate_uuid_v4()
        .map_err(|e| format!("E_CRYPTO_RNG: {e}"))?;
    let hello = serde_json::json!({
        "status": "hello",
        "id": 0,
        "data": {
            "pid": std::process::id(),
            "start_time": start_time,
            "instance_uuid": instance_uuid,
            "protocol": PROTOCOL_VERSION,
            "socket": socket.display().to_string(),
            "store": store_path,
            "dim": store.dim,
        }
    });
    worker_write(&stream, &hello)?;
    let fd = stream.as_raw_fd();
    loop {
        if !wait_readable(fd, IDLE_POLL_MS) {
            // No request in flight: this is the async flush window.
            store.maybe_flush();
            store.promote_idle_ops();
            continue;
        }
        let mut reader = UnixIoDeadline::new(&stream, Instant::now() + WORKER_FRAME_TIMEOUT, None);
        let frame = match read_frame(&mut reader) {
            Ok(Some(v)) => v,
            Ok(None) => break,
            Err(e) => return Err(worker_io_error("read", e)),
        };
        let id = frame.get("id").and_then(|v| v.as_u64()).unwrap_or(0);
        let op = frame.get("op").and_then(|v| v.as_str()).unwrap_or("");
        let op_id = frame
            .get("op_id")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_string();
        // Older clients predate the idempotency fields. A keyed write still
        // needs a unique key; an ephemeral one preserves the old semantics
        // without pretending the caller can replay it across processes.
        let op_id = if op_id.is_empty() && op == "brain_remember" {
            format!("legacy-{}-{}", instance_uuid, id)
        } else {
            op_id
        };
        let class_raw = frame
            .get("idempotency_class")
            .and_then(|v| v.as_str())
            .map(str::to_string);
        let payload = frame
            .get("payload")
            .cloned()
            .unwrap_or(serde_json::Value::Null);
        if op == "prepare_shutdown" {
            let epoch = payload.get("epoch").and_then(|v| v.as_u64()).unwrap_or(0);
            let stats = drain_stats(&gate, &store);
            let dirty = stats
                .get("dirty_wal_queue")
                .and_then(|v| v.as_u64())
                .unwrap_or(0);
            if !gate.can_shutdown() || dirty > 0 {
                if !gate.can_shutdown() {
                    reply_nack(&stream, id, epoch, &stats)?;
                    continue;
                }
                if !store.flush_sync(ACK_FLUSH_TIMEOUT) {
                    reply_nack(&stream, id, epoch, &drain_stats(&gate, &store))?;
                    continue;
                }
            }
            // Records are durable by now; publish the idempotency ledger so a
            // respawned worker can answer CheckCommitted for this ACK.
            store.promote_idle_ops();
            let stats = drain_stats(&gate, &store);
            let envelope = store.warm_context();
            let reply = serde_json::json!({
                "id": id,
                "status": "ack_ready",
                "data": { "epoch": epoch, "stats": stats, "envelope": envelope },
            });
            worker_write(&stream, &reply)?;
            gate.draining.store(true, Ordering::SeqCst);
            break;
        }
        let _inflight = InFlight::enter(&gate);
        if op == "brain_remember" {
            if let Some(fault) = crate::rt::fault_inject::take_boundary("worker.kill_mid_call") {
                eprintln!("{}", fault.message);
                // SAFETY: getpid identifies only this worker.
                unsafe { libc::kill(libc::getpid(), libc::SIGKILL) };
                return Err(fault.message);
            }
        }
        let reply = (|| -> Result<(IdempotencyClass, serde_json::Value), String> {
            let class = request_class(op, class_raw.as_deref())?;
            if op == "brain_remember" {
                if let Some(fault) = crate::rt::fault_inject::take_boundary("worker.oom") {
                    return Err(fault.message);
                }
            }
            if let Some(required) = required_class(op) {
                if class != required {
                    return Err(format!(
                        "{E_WORKER_PROTOCOL}: {op} requires idempotency_class {} (got {})",
                        required.as_str(),
                        class.as_str()
                    ));
                }
            }
            let data = match op {
                "ping" => serde_json::json!({ "pong": true, "protocol": PROTOCOL_VERSION }),
                "lease_acquire" => {
                    let lease = gate.acquire();
                    serde_json::json!({ "lease_id": lease })
                }
                "lease_release" => {
                    let lease = payload
                        .get("lease_id")
                        .and_then(|v| v.as_u64())
                        .unwrap_or(0);
                    serde_json::json!({ "released": gate.release(lease) })
                }
                "brain_remember" => {
                    let vec = float_vec(&payload, "vec")?;
                    let text = payload
                        .get("text")
                        .and_then(|v| v.as_str())
                        .unwrap_or("")
                        .to_string();
                    let role = payload
                        .get("role")
                        .and_then(|v| v.as_str())
                        .unwrap_or("memory")
                        .to_string();
                    let kv = payload
                        .get("kv_page_id")
                        .and_then(|v| v.as_u64())
                        .unwrap_or(0) as u32;
                    let entity = payload
                        .get("entity")
                        .and_then(|v| v.as_str())
                        .filter(|s| !s.is_empty());
                    let (id, replayed) = match entity {
                        Some(name) => {
                            let etype = payload
                                .get("entity_type")
                                .and_then(|v| v.as_str())
                                .unwrap_or("unknown")
                                .to_string();
                            let scoped = payload
                                .get("scoped")
                                .and_then(|v| v.as_bool())
                                .unwrap_or(false);
                            store.remember_entity_keyed(
                                vec,
                                text,
                                name.to_string(),
                                etype,
                                scoped,
                                &op_id,
                            )?
                        }
                        None => store.remember_keyed(vec, text, role, kv, &op_id)?,
                    };
                    serde_json::json!({
                        "id": id,
                        "replayed": replayed,
                    })
                }
                "brain_recall" => {
                    let vec = float_vec(&payload, "vec")?;
                    let k = payload.get("k").and_then(|v| v.as_u64()).unwrap_or(8) as usize;
                    let query_text = payload
                        .get("query_text")
                        .and_then(|v| v.as_str())
                        .filter(|s| !s.is_empty());
                    let hits = store.recall(&vec, k, query_text)?;
                    serde_json::json!({ "hits": hits })
                }
                "brain_check_committed" => {
                    let probe = payload
                        .get("op_id")
                        .and_then(|v| v.as_str())
                        .unwrap_or("");
                    if probe.is_empty() {
                        return Err(format!(
                            "{E_WORKER_PROTOCOL}: brain_check_committed requires op_id"
                        ));
                    }
                    if probe.len() > OP_ID_MAX {
                        return Err(format!(
                            "{E_WORKER_PROTOCOL}: op_id exceeds {OP_ID_MAX} bytes"
                        ));
                    }
                    store.check_committed(probe)
                }
                "brain_forget" => {
                    let id = payload.get("id").and_then(|v| v.as_u64()).ok_or_else(|| {
                        format!("{E_WORKER_PROTOCOL}: brain_forget requires integer id")
                    })? as u32;
                    let ok = store.cma.forget(id);
                    if ok {
                        store.queue_dirty_from_cma();
                    }
                    serde_json::json!({ "ok": ok })
                }
                "brain_pin" => {
                    let id = payload.get("id").and_then(|v| v.as_u64()).ok_or_else(|| {
                        format!("{E_WORKER_PROTOCOL}: brain_pin requires integer id")
                    })? as u32;
                    let ok = store.cma.pin(id);
                    if ok {
                        store.queue_dirty_from_cma();
                    }
                    serde_json::json!({ "ok": ok })
                }
                "brain_unpin" => {
                    let id = payload.get("id").and_then(|v| v.as_u64()).ok_or_else(|| {
                        format!("{E_WORKER_PROTOCOL}: brain_unpin requires integer id")
                    })? as u32;
                    let ok = store.cma.unpin(id);
                    if ok {
                        store.queue_dirty_from_cma();
                    }
                    serde_json::json!({ "ok": ok })
                }
                "brain_mark_positive" => {
                    let ids: Vec<u32> = if let Some(arr) = payload.get("ids").and_then(|v| v.as_array()) {
                        arr.iter().filter_map(|v| v.as_u64().map(|x| x as u32)).collect()
                    } else if let Some(one) = payload.get("id").and_then(|v| v.as_u64()) {
                        vec![one as u32]
                    } else {
                        Vec::new()
                    };
                    let marked = store.cma.mark_positive(&ids);
                    store.queue_dirty_from_cma();
                    serde_json::json!({ "marked": marked })
                }
                "brain_decay_tick" => {
                    let raw = payload.get("dt_seconds").and_then(|v| v.as_f64()).unwrap_or(-1.0);
                    if !raw.is_finite() || raw < 0.0 {
                        return Err(format!(
                            "{E_WORKER_PROTOCOL}: brain_decay_tick requires finite non-negative dt_seconds"
                        ));
                    }
                    let dt = raw.min(u32::MAX as f64) as u32;
                    store.cma.decay_tick(dt);
                    store.queue_dirty_from_cma();
                    serde_json::json!({ "ok": true, "dt_seconds": dt })
                }
                "brain_consolidate" => {
                    let before = store.cma.len();
                    let count = store.cma.consolidate();
                    let after = store.cma.len();
                    store.queue_dirty_from_cma();
                    for id in before..after {
                        let vec = store.cma.index.vector(id as u32);
                        if vec.len() == store.dim {
                            store.queue_record(id as u32, vec);
                        }
                    }
                    serde_json::json!({ "consolidated": count })
                }
                "brain_kv_hints" => {
                    let vec = float_vec(&payload, "vec")?;
                    if vec.len() != store.dim {
                        return Err(format!(
                            "{E_WORKER_STORE}: query length {} != dim {}",
                            vec.len(),
                            store.dim
                        ));
                    }
                    let n = payload.get("n").and_then(|v| v.as_u64()).unwrap_or(5).clamp(1, 256) as usize;
                    let hints = store.cma.kv_hints(&vec, n);
                    store.queue_dirty_from_cma();
                    serde_json::json!({ "hints": hints })
                }
                "brain_list" => {
                    let filter = crate::domains::memory::cma::ListFilter {
                        tier: payload.get("tier").and_then(|v| v.as_u64()).map(|t| t as u8),
                        role: payload.get("role").and_then(|v| v.as_str()).map(str::to_string),
                        entity: payload.get("entity").and_then(|v| v.as_str()).map(str::to_string),
                        text: payload.get("text").and_then(|v| v.as_str()).map(str::to_string),
                        min_strength: payload.get("min_strength").and_then(|v| v.as_f64()).map(|f| f as f32),
                        offset: payload.get("offset").and_then(|v| v.as_u64()).unwrap_or(0) as usize,
                        limit: payload.get("limit").and_then(|v| v.as_u64()).unwrap_or(0) as usize,
                    };
                    let raw = store.cma.list_json(&filter);
                    serde_json::from_str::<serde_json::Value>(&raw)
                        .unwrap_or_else(|_| serde_json::json!({ "total": 0, "offset": 0, "limit": 0, "records": [] }))
                }
                "brain_stats" => store.stats(),
                "brain_flush" => {
                    let ok = store.flush_sync(Duration::from_secs(10));
                    let stats = store.stats();
                    serde_json::json!({ "flushed": ok, "stats": stats })
                }
                "prepare_shutdown" => unreachable!("handled before the in-flight guard"),
                other => {
                    return Err(format!("{E_WORKER_PROTOCOL}: unknown op {other}"));
                }
            };
            Ok((class, data))
        })();
        match reply {
            Ok((class, data)) => {
                let out = serde_json::json!({
                    "id": id,
                    "op_id": op_id,
                    "idempotency_class": class.as_str(),
                    "status": "ok",
                    "data": data,
                });
                worker_write(&stream, &out)?;
            }
            Err(e) => {
                let out = serde_json::json!({
                    "id": id,
                    "op_id": op_id,
                    "status": "error",
                    "code": e.split(':').next().unwrap_or(E_WORKER_PROTOCOL),
                    "message": e,
                });
                worker_write(&stream, &out)?;
            }
        }
        store.maybe_flush();
        store.promote_idle_ops();
    }
    store.shutdown_flusher();
    Ok(())
}

fn worker_write(stream: &UnixStream, value: &serde_json::Value) -> Result<(), String> {
    let mut io = UnixIoDeadline::new(stream, Instant::now() + WORKER_FRAME_TIMEOUT, None);
    write_frame(&mut io, value).map_err(|e| worker_io_error("write", e))
}

fn worker_io_error(operation: &str, e: std::io::Error) -> String {
    let code = if e.kind() == std::io::ErrorKind::TimedOut { "E_TIMEOUT" } else { E_WORKER_PROTOCOL };
    format!("{code}: {operation}: {e}")
}

fn reply_nack(
    stream: &UnixStream,
    id: u64,
    epoch: u64,
    stats: &serde_json::Value,
) -> Result<(), String> {
    let reply = serde_json::json!({
        "id": id,
        "status": "nack_busy",
        "data": { "epoch": epoch, "stats": stats },
    });
    worker_write(stream, &reply)
}

fn drain_stats(gate: &Gate, store: &BrainStore) -> serde_json::Value {
    serde_json::json!({
        "active_leases": gate.leases.load(Ordering::SeqCst),
        "in_flight_rpcs": gate.in_flight.load(Ordering::SeqCst),
        "dirty_wal_queue": store.shared.dirty.load(Ordering::SeqCst),
        "critical_guards": store.shared.critical_guard.load(Ordering::SeqCst),
    })
}

/// Every RPC carries an idempotency class. Known ops have exactly one legal
/// class; an unknown/absent class falls back to the op's class so an older
/// client cannot silently downgrade a keyed write to a replayable read.
fn request_class(op: &str, raw: Option<&str>) -> Result<IdempotencyClass, String> {
    match raw.filter(|s| !s.is_empty()) {
        None => Ok(default_class(op)),
        Some("idempotent_read") => Ok(IdempotencyClass::IdempotentRead),
        Some("idempotent_keyed_write") => Ok(IdempotencyClass::IdempotentKeyedWrite),
        Some("non_idempotent_side_effect") => Ok(IdempotencyClass::NonIdempotentSideEffect),
        Some(other) => Err(format!(
            "{E_WORKER_PROTOCOL}: unknown idempotency_class '{other}'"
        )),
    }
}

fn default_class(op: &str) -> IdempotencyClass {
    match required_class(op) {
        Some(class) => class,
        None => IdempotencyClass::IdempotentRead,
    }
}

fn required_class(op: &str) -> Option<IdempotencyClass> {
    match op {
        "brain_remember" | "brain_forget" | "brain_pin" | "brain_unpin" => {
            Some(IdempotencyClass::IdempotentKeyedWrite)
        }
        "brain_mark_positive" | "brain_decay_tick" | "brain_consolidate" | "brain_kv_hints" => {
            Some(IdempotencyClass::NonIdempotentSideEffect)
        }
        "ping" | "lease_acquire" | "lease_release" | "brain_recall" | "brain_list"
        | "brain_stats" | "brain_flush" | "brain_check_committed" => {
            Some(IdempotencyClass::IdempotentRead)
        }
        _ => None,
    }
}

fn float_vec(payload: &serde_json::Value, key: &str) -> Result<Vec<f32>, String> {    payload
        .get(key)
        .and_then(|v| v.as_array())
        .ok_or_else(|| format!("{E_WORKER_PROTOCOL}: missing float array '{key}'"))
        .and_then(|arr| {
            arr.iter()
                .map(|v| {
                    v.as_f64()
                        .map(|f| f as f32)
                        .ok_or_else(|| format!("{E_WORKER_PROTOCOL}: non-number in '{key}'"))
                })
                .collect()
        })
}

fn remember_op_id(vec: &[f32], text: &str, role: &str) -> String {
    // FNV-1a: stable across processes and Rust releases, unlike DefaultHasher.
    let mut h = 0xcbf29ce484222325u64;
    let mut mix = |b: u8| {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    };
    for b in role.as_bytes() {
        mix(*b);
    }
    mix(0xff);
    for b in text.as_bytes() {
        mix(*b);
    }
    mix(0xff);
    for f in vec {
        for b in f.to_bits().to_le_bytes() {
            mix(b);
        }
    }
    format!("remember-{h:016x}")
}

/// Deterministic op id for the JS `rememberEntity` / `rememberEntityTurn`
/// surface. The namespace and scope are part of the key: the same text under
/// two agents is two independent writes, while a retry is one.
pub fn remember_entity_op_id(
    vec: &[f32],
    text: &str,
    name: &str,
    etype: &str,
    scoped: bool,
) -> String {
    let mut h = 0xcbf29ce484222325u64;
    let mut mix = |b: u8| {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    };
    for b in name.as_bytes() {
        mix(*b);
    }
    mix(0xff);
    for b in etype.as_bytes() {
        mix(*b);
    }
    mix(0xff);
    mix(scoped as u8);
    mix(0xff);
    for b in text.as_bytes() {
        mix(*b);
    }
    mix(0xff);
    for f in vec {
        for b in f.to_bits().to_le_bytes() {
            mix(b);
        }
    }
    format!("entity-{h:016x}")
}

fn now_ms() -> u64 {
    use std::sync::OnceLock;
    static START: OnceLock<Instant> = OnceLock::new();
    START.get_or_init(Instant::now).elapsed().as_millis() as u64
}

// ── Coordinator client ───────────────────────────────────────────────────

/// Result of an idempotent-keyed write. `replayed` is true when the worker
/// recognized the `op_id` from an earlier attempt (including after a restart)
/// and returned the committed record instead of writing again.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub struct WriteReceipt {
    pub id: u32,
    pub replayed: bool,
}

/// What the coordinator should do with an in-flight op after a respawn.
#[derive(Clone, Debug, PartialEq)]
pub enum ResumeAction {
    /// Safe to resend: the previous attempt left no committed result.
    Replay,
    /// The recovered store already committed `op_id`; do not resend.
    AlreadyCommitted(serde_json::Value),
}

/// Structured `E_WORKER_INTERRUPTED_MID_OP` refusal (§6.3.2). The caller can
/// surface this to the agent/user without guessing whether a side effect ran.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ReplayRefusal {
    pub code: &'static str,
    pub op_id: String,
    pub checkpoint_id: Option<String>,
}

impl std::fmt::Display for ReplayRefusal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}: op {} was interrupted", self.code, self.op_id)?;
        if let Some(cp) = &self.checkpoint_id {
            write!(f, " at checkpoint {cp}")?;
        }
        Ok(())
    }
}

impl std::error::Error for ReplayRefusal {}

#[derive(Clone, Debug, PartialEq)]
pub enum ResumeError {
    /// Non-idempotent side effect: never re-run, tell the caller.
    Interrupted(ReplayRefusal),
    /// The committed-status probe itself failed; fail closed (do not replay).
    Transport(String),
}

impl std::fmt::Display for ResumeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ResumeError::Interrupted(r) => write!(f, "{r}"),
            ResumeError::Transport(e) => write!(f, "{e}"),
        }
    }
}

impl std::error::Error for ResumeError {}

/// Compact resumption state from a previous `W_BRAIN` instance (§5.2). The
/// payload is `(brain_path, dim, manifest_epoch, count, snippets)`; it is
/// advisory prompt context, while the durable records always come from the
/// reopened store.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct WarmContext {
    pub snippets: Vec<String>,
    pub manifest_epoch: u64,
    pub count: Option<u64>,
    pub dim: usize,
}

pub struct BrainWorker {
    child: Child,
    stream: Option<UnixStream>,
    socket_path: PathBuf,
    store_path: String,
    dim: usize,
    /// Set by `adopt_warm` on a supervisor-driven respawn.
    warm: Option<WarmContext>,
    pid: u32,
    start_time: u64,
    instance_uuid: String,
    protocol: u32,
    next_id: u64,
}

impl BrainWorker {
    /// Spawn the worker from THIS executable. Only valid inside the `sofuu`
    /// binary; tests should use [`BrainWorker::spawn_with_program`].
    pub fn spawn(store: &str, dim: usize) -> Result<Self, String> {
        let exe = std::env::current_exe().map_err(|e| format!("current_exe: {e}"))?;
        Self::spawn_with_program(&exe, store, dim)
    }

    pub fn spawn_with_program(program: &Path, store: &str, dim: usize) -> Result<Self, String> {
        if let Some(fault) = crate::rt::fault_inject::take_boundary("worker.spawn") {
            return Err(fault.message);
        }
        // U0: never start a fresh brain when the spendable budget cannot hold
        // it. The check runs before the socket is unlinked so a refusal leaves
        // an existing (live) worker untouched.
        crate::rt::runtime_control::admit_spawn(
            crate::rt::budget_governor::WorkerClass::Brain,
        )?;
        let socket = socket_path_for(store);
        if let Some(parent) = socket.parent() {
            restrict_dir(parent);
        }
        let _ = std::fs::remove_file(&socket);
        let trace = std::env::var_os("SOFUU_TRACE_LIFECYCLE").is_some();
        let mut cmd = Command::new(program);
        cmd.arg("__worker")
            .arg("brain")
            .arg("--socket")
            .arg(&socket)
            .arg("--store")
            .arg(store)
            .arg("--dim")
            .arg(dim.to_string())
            .stdin(Stdio::null())
            .stdout(Stdio::null());
        if trace {
            cmd.stderr(Stdio::inherit());
        } else {
            cmd.stderr(Stdio::null());
        }
        {
            use std::os::unix::process::CommandExt;
            #[cfg(target_os = "linux")]
            let parent_pid = std::process::id() as libc::pid_t;
            // SAFETY: the pre-exec hook uses async-signal-safe syscalls.
            unsafe {
                cmd.pre_exec(move || {
                    if libc::setsid() < 0 {
                        return Err(std::io::Error::last_os_error());
                    }
                    #[cfg(target_os = "linux")]
                    {
                        libc::prctl(libc::PR_SET_PDEATHSIG, libc::SIGTERM);
                        if libc::getppid() != parent_pid {
                            libc::_exit(1);
                        }
                    }
                    Ok(())
                });
            }
        }
        let mut child = cmd
            .spawn()
            .map_err(|e| format!("spawn {}: {e}", program.display()))?;
        let pid = child.id();
        // U4: on Windows the worker joins its own Job Object so a crashed
        // coordinator cannot orphan it (no-op on other platforms).
        let brain_cap = crate::rt::budget_governor::BudgetGovernor::rss_cap_bytes(
            crate::rt::budget_governor::WorkerClass::Brain,
            crate::rt::budget_governor::BudgetGovernor::global().tier(),
        );
        let _ = crate::rt::win_job::contain(pid, brain_cap);
        crate::rt::orphan_guard::track(pid);
        let deadline = Instant::now() + WORKER_START_TIMEOUT;
        let handshake = (|| {
            let stream = loop {
                match connect_unix(&socket, deadline) {
                    Ok(stream) => break stream,
                    Err(e) => {
                        if let Some(status) = child.try_wait().map_err(|e| e.to_string())? {
                            return Err(format!(
                                "brain worker exited before listening ({status}); socket {} ({e})",
                                socket.display()
                            ));
                        }
                        if Instant::now() >= deadline {
                            return Err(format!("E_TIMEOUT: brain worker did not listen on {} ({e})", socket.display()));
                        }
                        std::thread::sleep(Duration::from_millis(10));
                    }
                }
            };
            let mut io = UnixIoDeadline::new(&stream, deadline, None);
            let hello = read_frame(&mut io)
                .map_err(|e| worker_io_error("read hello", e))?
                .ok_or_else(|| "worker closed before hello".to_string())?;
            if hello.get("status").and_then(|v| v.as_str()) != Some("hello") {
                return Err(format!("unexpected worker hello: {hello}"));
            }
            let data = &hello["data"];
            let hello_pid = data["pid"].as_u64().unwrap_or(0) as u32;
            if hello_pid != pid {
                return Err(format!("worker claimed pid {hello_pid} but the child is {pid}"));
            }
            let start_time = data["start_time"].as_u64().unwrap_or(0);
            let observed_start = process_start_abstime(pid).unwrap_or(0);
            if start_time != 0 && observed_start != 0 && start_time != observed_start {
                return Err("worker start-time mismatch (possible PID reuse)".to_string());
            }
            let protocol = data["protocol"].as_u64().unwrap_or(0) as u32;
            if protocol != PROTOCOL_VERSION {
                return Err(format!("worker protocol {protocol} != coordinator protocol {PROTOCOL_VERSION}"));
            }
            let instance_uuid = data["instance_uuid"].as_str().unwrap_or("").to_string();
            if instance_uuid.is_empty() {
                return Err("worker hello carried no instance uuid".to_string());
            }
            Ok((stream, start_time, protocol, instance_uuid))
        })();
        let (stream, start_time, protocol, instance_uuid) = match handshake {
            Ok(handshake) => handshake,
            Err(e) => {
                kill_and_reap(&mut child);
                let _ = std::fs::remove_file(&socket);
                return Err(e);
            }
        };
        Ok(Self {
            child,
            stream: Some(stream),
            socket_path: socket,
            store_path: store.to_string(),
            dim,
            warm: None,
            pid,
            start_time,
            instance_uuid,
            protocol,
            next_id: 1,
        })
    }

    pub fn pid(&self) -> u32 {
        self.pid
    }

    pub fn instance_uuid(&self) -> &str {
        &self.instance_uuid
    }

    pub fn protocol(&self) -> u32 {
        self.protocol
    }

    /// Kernel start time captured at handshake; paired with the PID it makes
    /// a recycled PID identifiable.
    pub fn start_time(&self) -> u64 {
        self.start_time
    }

    pub fn socket_path(&self) -> &Path {
        &self.socket_path
    }

    /// The warm context adopted from the previous instance, if any. Callers
    /// can serve read-only prompt hits from these snippets without touching
    /// the store, exactly as §5.2 describes.
    pub fn warm_context_state(&self) -> Option<&WarmContext> {
        self.warm.as_ref()
    }

    pub fn warm_snippets(&self) -> &[String] {
        self.warm
            .as_ref()
            .map(|w| w.snippets.as_slice())
            .unwrap_or(&[])
    }

    /// §5.2: accept the envelope returned by the previous instance's
    /// `ACK_READY`. Only a Brain envelope for this exact store and dimension
    /// is adopted; anything else is refused and the worker stays cold.
    pub fn adopt_warm(&mut self, envelope: &Envelope) -> bool {
        if envelope.kind != EnvelopeKind::Brain {
            return false;
        }
        let path = envelope
            .payload
            .get("brain_path")
            .and_then(|v| v.as_str());
        if path != Some(self.store_path.as_str()) {
            return false;
        }
        let dim = envelope
            .payload
            .get("dim")
            .and_then(|v| v.as_u64())
            .unwrap_or(0) as usize;
        if dim != self.dim {
            return false;
        }
        let snippets = envelope
            .payload
            .get("snippets")
            .and_then(|v| v.as_array())
            .map(|rows| {
                rows.iter()
                    .filter_map(|v| v.as_str())
                    .map(str::to_string)
                    .collect()
            })
            .unwrap_or_default();
        self.warm = Some(WarmContext {
            snippets,
            manifest_epoch: envelope.epoch,
            count: envelope.payload.get("count").and_then(|v| v.as_u64()),
            dim,
        });
        true
    }

    fn call_raw(
        &mut self,
        op: &str,
        payload: serde_json::Value,
    ) -> Result<serde_json::Value, String> {
        let class = default_class(op);
        self.call_with_meta(op, payload, None, class)
    }

    /// Every frame carries `(op_id, idempotency_class)` (§6.3.2). `op_id`
    /// defaults to `<instance_uuid>#<frame id>`, unique across respawns;
    /// callers that need replay detection pass a deterministic key.
    fn call_with_meta(
        &mut self,
        op: &str,
        payload: serde_json::Value,
        op_id: Option<&str>,
        class: IdempotencyClass,
    ) -> Result<serde_json::Value, String> {
        let id = self.next_id;
        self.next_id = self.next_id.wrapping_add(1).max(1);
        let op_id = op_id
            .map(str::to_string)
            .unwrap_or_else(|| format!("{}#{id}", self.instance_uuid));
        let req = serde_json::json!({
            "id": id,
            "op": op,
            "op_id": op_id,
            "idempotency_class": class.as_str(),
            "payload": payload,
        });
        let stream = self
            .stream
            .as_ref()
            .ok_or_else(|| format!("{E_WORKER_PROTOCOL}: connection is closed"))?;
        let mut io = UnixIoDeadline::new(stream, Instant::now() + WORKER_FRAME_TIMEOUT, None);
        let frame = write_frame(&mut io, &req)
            .map_err(|e| worker_io_error("write", e))
            .and_then(|()| read_frame(&mut io).map_err(|e| worker_io_error("read", e)));
        let reply = match frame {
            Ok(Some(reply)) => reply,
            other => {
                // A partial frame or late reply makes this stream unusable.
                self.stream.take();
                return Err(other.err().unwrap_or_else(|| {
                    format!("{E_WORKER_PROTOCOL}: worker closed before replying")
                }));
            }
        };
        if reply.get("id").and_then(|v| v.as_u64()) != Some(id) {
            return Err(format!("{E_WORKER_PROTOCOL}: reply id mismatch"));
        }
        if let Some(reply_op) = reply.get("op_id").and_then(|v| v.as_str()) {
            if reply_op != op_id {
                return Err(format!("{E_WORKER_PROTOCOL}: reply op_id mismatch"));
            }
        }
        match reply.get("status").and_then(|v| v.as_str()).unwrap_or("") {
            "error" => {
                let code = reply
                    .get("code")
                    .and_then(|v| v.as_str())
                    .unwrap_or("E_WORKER");
                let message = reply.get("message").and_then(|v| v.as_str()).unwrap_or("");
                Err(format!("{code}: {message}"))
            }
            _ => Ok(reply),
        }
    }

    pub fn ping(&mut self) -> Result<bool, String> {
        let reply = self.call_raw("ping", serde_json::Value::Null)?;
        Ok(reply
            .get("data")
            .and_then(|d| d.get("pong"))
            .and_then(|v| v.as_bool())
            .unwrap_or(false))
    }

    pub fn acquire_lease(&mut self) -> Result<u64, String> {
        let reply = self.call_raw("lease_acquire", serde_json::Value::Null)?;
        reply
            .pointer("/data/lease_id")
            .and_then(|v| v.as_u64())
            .ok_or_else(|| format!("{E_WORKER_PROTOCOL}: lease_acquire reply had no id"))
    }

    pub fn release_lease(&mut self, lease_id: u64) -> Result<bool, String> {
        let reply = self.call_raw("lease_release", serde_json::json!({ "lease_id": lease_id }))?;
        Ok(reply
            .pointer("/data/released")
            .and_then(|v| v.as_bool())
            .unwrap_or(false))
    }

    pub fn remember(&mut self, vec: &[f32], text: &str, role: &str) -> Result<u32, String> {
        let op_id = remember_op_id(vec, text, role);
        self.remember_with_op_id(vec, text, role, &op_id)
            .map(|receipt| receipt.id)
    }

    /// Deterministic content-addressed `op_id`: retrying the same fact is a
    /// replay, not a second write. Callers with their own event id can use
    /// [`Self::remember_with_op_id`] instead.
    pub fn remember_with_op_id(
        &mut self,
        vec: &[f32],
        text: &str,
        role: &str,
        op_id: &str,
    ) -> Result<WriteReceipt, String> {
        let reply = self.call_with_meta(
            "brain_remember",
            serde_json::json!({ "vec": vec, "text": text, "role": role, "kv_page_id": 0 }),
            Some(op_id),
            IdempotencyClass::IdempotentKeyedWrite,
        )?;
        let id = reply
            .pointer("/data/id")
            .and_then(|v| v.as_u64())
            .map(|v| v as u32)
            .ok_or_else(|| format!("{E_WORKER_PROTOCOL}: remember reply had no id"))?;
        Ok(WriteReceipt {
            id,
            replayed: reply
                .pointer("/data/replayed")
                .and_then(|v| v.as_bool())
                .unwrap_or(false),
        })
    }

    /// Entity-scoped keyed write for the JS brain surface. The frame is the
    /// same `brain_remember` op with `entity`/`entity_type`/`scoped`, so the
    /// durable ledger, dedupe and §6.3.2 replay machinery are shared.
    #[allow(clippy::too_many_arguments)]
    pub fn remember_entity_with_op_id(
        &mut self,
        vec: &[f32],
        text: &str,
        name: &str,
        etype: &str,
        scoped: bool,
        op_id: &str,
    ) -> Result<WriteReceipt, String> {
        let reply = self.call_with_meta(
            "brain_remember",
            serde_json::json!({
                "vec": vec,
                "text": text,
                "role": if scoped { "agent_turn" } else { "entity" },
                "kv_page_id": 0,
                "entity": name,
                "entity_type": etype,
                "scoped": scoped,
            }),
            Some(op_id),
            IdempotencyClass::IdempotentKeyedWrite,
        )?;
        let id = reply
            .pointer("/data/id")
            .and_then(|v| v.as_u64())
            .map(|v| v as u32)
            .ok_or_else(|| format!("{E_WORKER_PROTOCOL}: rememberEntity reply had no id"))?;
        Ok(WriteReceipt {
            id,
            replayed: reply
                .pointer("/data/replayed")
                .and_then(|v| v.as_bool())
                .unwrap_or(false),
        })
    }

    /// Ask the worker (and therefore the recovered store) whether `op_id`
    /// already committed. Returns the stored result on success.
    pub fn check_committed(
        &mut self,
        op_id: &str,
    ) -> Result<Option<serde_json::Value>, String> {
        let reply = self.call_with_meta(
            "brain_check_committed",
            serde_json::json!({ "op_id": op_id }),
            None,
            IdempotencyClass::IdempotentRead,
        )?;
        if reply
            .pointer("/data/committed")
            .and_then(|v| v.as_bool())
            .unwrap_or(false)
        {
            Ok(reply.pointer("/data/result").cloned())
        } else {
            Ok(None)
        }
    }

    /// The §6.3.2 barrier after a respawn. Reads replay; keyed writes check the
    /// recovered store first; non-idempotent side effects are refused without
    /// sending a frame.
    pub fn resume_op(
        &mut self,
        op_id: &str,
        class: IdempotencyClass,
        checkpoint_id: Option<&str>,
    ) -> Result<ResumeAction, ResumeError> {
        match classify_replay(class, op_id, checkpoint_id) {
            ReplayDirective::Replay => Ok(ResumeAction::Replay),
            ReplayDirective::CheckCommitted { op_id } => match self.check_committed(&op_id) {
                Ok(Some(result)) => Ok(ResumeAction::AlreadyCommitted(result)),
                Ok(None) => Ok(ResumeAction::Replay),
                Err(e) => Err(ResumeError::Transport(e)),
            },
            ReplayDirective::RefuseInterrupted {
                code,
                op_id,
                checkpoint_id,
            } => Err(ResumeError::Interrupted(ReplayRefusal {
                code,
                op_id,
                checkpoint_id,
            })),
        }
    }

    pub fn recall(&mut self, vec: &[f32], k: usize) -> Result<Vec<serde_json::Value>, String> {
        self.recall_with_text(vec, k, None)
    }

    /// Recall with the optional lexical re-rank (`recall_tokens`) the JS
    /// agent's `recall(vec, k, queryText)` promises.
    pub fn recall_with_text(
        &mut self,
        vec: &[f32],
        k: usize,
        query_text: Option<&str>,
    ) -> Result<Vec<serde_json::Value>, String> {
        let reply = self.call_raw(
            "brain_recall",
            serde_json::json!({ "vec": vec, "k": k, "query_text": query_text }),
        )?;
        reply
            .pointer("/data/hits")
            .and_then(|v| v.as_array())
            .cloned()
            .ok_or_else(|| format!("{E_WORKER_PROTOCOL}: recall reply had no hits"))
    }

    pub fn stats(&mut self) -> Result<serde_json::Value, String> {
        let reply = self.call_raw("brain_stats", serde_json::Value::Null)?;
        Ok(reply.get("data").cloned().unwrap_or_default())
    }

    pub fn flush(&mut self) -> Result<serde_json::Value, String> {
        let reply = self.call_raw("brain_flush", serde_json::Value::Null)?;
        Ok(reply.get("data").cloned().unwrap_or_default())
    }

    pub fn call_op(
        &mut self,
        op: &str,
        payload: serde_json::Value,
    ) -> Result<serde_json::Value, String> {
        let reply = self.call_raw(op, payload)?;
        Ok(reply.get("data").cloned().unwrap_or_default())
    }

    fn close_stream(&mut self) {
        self.stream = None;
    }
}

impl WorkerProcess for BrainWorker {
    fn pid(&self) -> u32 {
        self.pid
    }

    fn instance_uuid(&self) -> &str {
        &self.instance_uuid
    }

    fn start_time(&self) -> Option<u64> {
        Some(self.start_time)
    }

    fn adopt_warm_context(&mut self, envelope: &Envelope) -> bool {
        self.adopt_warm(envelope)
    }

    fn try_exit(&mut self) -> Option<WorkerExit> {
        use std::os::unix::process::ExitStatusExt;
        match self.child.try_wait() {
            Ok(Some(status)) => {
                self.close_stream();
                Some(WorkerExit {
                    code: status.code(),
                    signal: status.signal(),
                })
            }
            Ok(None) => None,
            Err(_) => Some(WorkerExit {
                code: None,
                signal: None,
            }),
        }
    }

    fn prepare_shutdown(&mut self, epoch: u64) -> PrepareReply {
        let reply = match self.call_raw("prepare_shutdown", serde_json::json!({ "epoch": epoch })) {
            Ok(r) => r,
            Err(e) => return PrepareReply::Failed(e),
        };
        let status = reply.get("status").and_then(|v| v.as_str()).unwrap_or("");
        let stats = parse_stats(reply.pointer("/data/stats"));
        match status {
            "ack_ready" => {
                let envelope = reply
                    .pointer("/data/envelope")
                    .and_then(|v| serde_json::from_value::<Envelope>(v.clone()).ok());
                PrepareReply::AckReady { envelope, stats }
            }
            "nack_busy" => {
                let epoch = reply
                    .pointer("/data/epoch")
                    .and_then(|v| v.as_u64())
                    .unwrap_or(epoch);
                PrepareReply::NackBusy { epoch, stats }
            }
            other => PrepareReply::Failed(format!(
                "{E_WORKER_PROTOCOL}: unexpected prepare_shutdown status {other}"
            )),
        }
    }

    fn terminate(&mut self) {
        // A recycled PID reports a different start time; refuse to signal it.
        if !self.identity_matches() {
            trace_signal_refused(self.pid, "sigterm");
            return;
        }
        // SAFETY: kill(2) on a pid whose start time still matches the
        // handshake, i.e. the worker this handle owns.
        unsafe {
            libc::kill(self.pid as libc::pid_t, libc::SIGTERM);
        }
    }

    fn kill(&mut self) {
        if !self.identity_matches() {
            trace_signal_refused(self.pid, "sigkill");
            return;
        }
        let _ = self.child.kill();
        self.close_stream();
    }
}

fn trace_signal_refused(pid: u32, signal: &str) {
    let enabled = std::env::var_os("SOFUU_TRACE_LIFECYCLE").is_some();
    if enabled {
        eprintln!(
            "{}",
            serde_json::json!({
                "event": "worker_signal_refused",
                "pid": pid,
                "signal": signal,
                "reason": "pid_recycled",
            })
        );
    }
}

impl BrainWorker {
    /// Keep the socket path alive when this handle is dropped. An in-place
    /// respawn installs the replacement at the same deterministic path; the
    /// dying handle must not unlink the new worker's listener.
    fn forget_socket(&mut self) {
        self.socket_path = PathBuf::new();
    }
}

fn kill_and_reap(child: &mut Child) {
    if child.try_wait().ok().flatten().is_none() {
        let _ = child.kill();
        if let Err(e) = reap_child(child, Duration::from_millis(500)) {
            eprintln!("brain worker {}: {e}", child.id());
            return;
        }
    }
    crate::rt::orphan_guard::untrack(child.id());
}

impl Drop for BrainWorker {
    fn drop(&mut self) {
        // A dropped handle must never leave a zombie or an orphan worker.
        kill_and_reap(&mut self.child);
        if !self.socket_path.as_os_str().is_empty() {
            let _ = std::fs::remove_file(&self.socket_path);
        }
    }
}

fn parse_stats(value: Option<&serde_json::Value>) -> DrainStats {
    let get = |key: &str| {
        value
            .and_then(|v| v.get(key))
            .and_then(|v| v.as_u64())
            .unwrap_or(0) as u32
    };
    DrainStats {
        active_leases: get("active_leases"),
        in_flight_rpcs: get("in_flight_rpcs"),
        dirty_wal_queue: get("dirty_wal_queue"),
        critical_guards: get("critical_guards"),
    }
}

/// §6.3.2: how long a caller parks on the singleflight replacement barrier.
/// A cold worker spawn waits up to 10 s in `spawn_with_program`, so the
/// barrier has to cover that window without turning a dead worker into an
/// immediate user-visible failure.
const REPLAY_BARRIER_WAIT_MS: u64 = 12_000;

#[derive(Clone)]
struct BrainSpawnParams {
    program: PathBuf,
    store: String,
    dim: usize,
}

/// A `WorkerProcess` that callers can still talk to. The supervisor owns the
/// trait object; application code keeps this cloneable handle for RPCs.
///
/// The `Arc<Mutex<BrainWorker>>` is deliberately shared by every clone: when
/// the supervisor replaces a false-killed worker in place, callers holding a
/// clone keep using the same slot instead of a dead socket.
#[derive(Clone)]
pub struct SharedBrainWorker {
    inner: Arc<Mutex<BrainWorker>>,
    uuid: String,
    pid: Arc<AtomicU32>,
    /// Bumped after every in-place replacement. A caller that hit the dead
    /// incarnation parks until this changes, then runs the replay barrier.
    generation: Arc<AtomicU64>,
    /// Number of callers that actually reached `resume_op` on a replacement.
    /// Diagnostics for the lifecycle test; never a control path.
    replay_barriers: Arc<AtomicU64>,
    spawn_params: Option<Arc<BrainSpawnParams>>,
}

impl SharedBrainWorker {
    pub fn new(worker: BrainWorker) -> Self {
        Self::with_params(worker, None)
    }

    /// A shared handle that can replace its own process in place after a
    /// false kill. The supervisor detects the exit and calls
    /// [`WorkerProcess::respawn_in_place`]; every caller clone stays valid.
    pub fn respawnable(program: &Path, store: &str, dim: usize) -> Result<Self, String> {
        let worker = BrainWorker::spawn_with_program(program, store, dim)?;
        Ok(Self::with_params(
            worker,
            Some(BrainSpawnParams {
                program: program.to_path_buf(),
                store: store.to_string(),
                dim,
            }),
        ))
    }

    fn with_params(worker: BrainWorker, params: Option<BrainSpawnParams>) -> Self {
        let uuid = worker.instance_uuid().to_string();
        let pid = worker.pid();
        Self {
            inner: Arc::new(Mutex::new(worker)),
            uuid,
            pid: Arc::new(AtomicU32::new(pid)),
            generation: Arc::new(AtomicU64::new(0)),
            replay_barriers: Arc::new(AtomicU64::new(0)),
            spawn_params: params.map(Arc::new),
        }
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, BrainWorker> {
        self.inner.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// A worker error is replayable only when the transport is gone. A
    /// server-side validation error (wrong dimension, bad op id) must go
    /// straight back to the caller instead of waiting for a respawn.
    fn replayable_transport(err: &str) -> bool {
        err.starts_with(E_WORKER_PROTOCOL) || err.contains("worker closed")
    }

    fn worker_dead(&self) -> bool {
        self.lock().try_exit().is_some()
    }

    fn wait_for_replacement(&self, seen: u64, timeout: Duration) -> bool {
        let deadline = Instant::now() + timeout;
        while Instant::now() < deadline {
            if self.generation.load(Ordering::SeqCst) != seen {
                return true;
            }
            std::thread::sleep(Duration::from_millis(5));
        }
        false
    }

    /// True when this caller may run the barrier: either the supervisor has
    /// already installed a replacement, or the old process is dead and a new
    /// generation is still coming. A live worker with a protocol error is
    /// *not* replayed.
    fn replacement_ready(&self, seen: u64) -> bool {
        if self.generation.load(Ordering::SeqCst) != seen {
            return true;
        }
        self.worker_dead()
            && self.wait_for_replacement(seen, Duration::from_millis(REPLAY_BARRIER_WAIT_MS))
    }

    /// Read-side §6.3.2 barrier: a dead transport parks the caller for the
    /// supervisor's replacement, then `resume_op` authorises exactly one
    /// replay. Reads have no external side effect, so `Replay` is always
    /// safe; `AlreadyCommitted` cannot occur for this class.
    fn read_with_replay<T>(
        &self,
        op_id: &str,
        mut op: impl FnMut(&mut BrainWorker) -> Result<T, String>,
    ) -> Result<T, String> {
        let generation = self.generation.load(Ordering::SeqCst);
        let first = op(&mut self.lock());
        match first {
            Ok(value) => Ok(value),
            Err(err) if !Self::replayable_transport(&err) => Err(err),
            Err(err) => {
                if !self.replacement_ready(generation) {
                    return Err(err);
                }
                let mut worker = self.lock();
                self.replay_barriers.fetch_add(1, Ordering::SeqCst);
                match worker.resume_op(op_id, IdempotencyClass::IdempotentRead, None) {
                    Ok(ResumeAction::Replay) => op(&mut worker),
                    Ok(ResumeAction::AlreadyCommitted(_)) => Err(format!(
                        "{E_WORKER_PROTOCOL}: read barrier returned a committed result"
                    )),
                    Err(replay) => Err(format!("{err}; replay barrier: {replay}")),
                }
            }
        }
    }

    pub fn remember(&self, vec: &[f32], text: &str, role: &str) -> Result<u32, String> {
        let op_id = remember_op_id(vec, text, role);
        self.remember_with_op_id(vec, text, role, &op_id)
            .map(|receipt| receipt.id)
    }

    /// §6.3.2 write barrier: after a false kill the replacement first answers
    /// whether `op_id` already committed. A committed write returns its
    /// recorded receipt without re-sending; an uncommitted write is replayed
    /// exactly once with the same deterministic `op_id`.
    fn write_with_replay(
        &self,
        op_id: &str,
        mut op: impl FnMut(&mut BrainWorker) -> Result<WriteReceipt, String>,
    ) -> Result<WriteReceipt, String> {
        let generation = self.generation.load(Ordering::SeqCst);
        let first = op(&mut self.lock());
        match first {
            Ok(receipt) => Ok(receipt),
            Err(err) if !Self::replayable_transport(&err) => Err(err),
            Err(err) => {
                if !self.replacement_ready(generation) {
                    return Err(err);
                }
                let mut worker = self.lock();
                self.replay_barriers.fetch_add(1, Ordering::SeqCst);
                match worker.resume_op(op_id, IdempotencyClass::IdempotentKeyedWrite, None) {
                    Ok(ResumeAction::Replay) => op(&mut worker),
                    Ok(ResumeAction::AlreadyCommitted(result)) => {
                        let id = result.get("id").and_then(|v| v.as_u64()).ok_or_else(|| {
                            format!(
                                "{E_WORKER_PROTOCOL}: committed replay has no record id: {result}"
                            )
                        })?;
                        Ok(WriteReceipt {
                            id: id as u32,
                            replayed: true,
                        })
                    }
                    Err(replay) => Err(format!("{err}; replay barrier: {replay}")),
                }
            }
        }
    }

    pub fn remember_with_op_id(
        &self,
        vec: &[f32],
        text: &str,
        role: &str,
        op_id: &str,
    ) -> Result<WriteReceipt, String> {
        self.write_with_replay(op_id, |worker| {
            worker.remember_with_op_id(vec, text, role, op_id)
        })
    }

    /// Entity-scoped keyed write through the same §6.3.2 barrier. The
    /// deterministic op id is built by the caller (the JS binding) from the
    /// fact, namespace and scope.
    pub fn remember_entity_with_op_id(
        &self,
        vec: &[f32],
        text: &str,
        name: &str,
        etype: &str,
        scoped: bool,
        op_id: &str,
    ) -> Result<WriteReceipt, String> {
        self.write_with_replay(op_id, |worker| {
            worker.remember_entity_with_op_id(vec, text, name, etype, scoped, op_id)
        })
    }

    pub fn resume_op(
        &self,
        op_id: &str,
        class: IdempotencyClass,
        checkpoint_id: Option<&str>,
    ) -> Result<ResumeAction, ResumeError> {
        self.lock().resume_op(op_id, class, checkpoint_id)
    }

    pub fn recall(&self, vec: &[f32], k: usize) -> Result<Vec<serde_json::Value>, String> {
        self.read_with_replay("brain_recall", |worker| worker.recall(vec, k))
    }

    pub fn recall_with_text(
        &self,
        vec: &[f32],
        k: usize,
        query_text: Option<&str>,
    ) -> Result<Vec<serde_json::Value>, String> {
        self.read_with_replay("brain_recall", |worker| {
            worker.recall_with_text(vec, k, query_text)
        })
    }

    pub fn stats(&self) -> Result<serde_json::Value, String> {
        self.read_with_replay("brain_stats", |worker| worker.stats())
    }

    pub fn flush(&self) -> Result<serde_json::Value, String> {
        self.read_with_replay("brain_flush", |worker| worker.flush())
    }

    pub fn call_op(
        &self,
        op: &str,
        payload: serde_json::Value,
    ) -> Result<serde_json::Value, String> {
        if default_class(op) == IdempotencyClass::IdempotentRead {
            self.read_with_replay(op, |worker| worker.call_op(op, payload.clone()))
        } else {
            self.lock().call_op(op, payload)
        }
    }

    pub fn pid(&self) -> u32 {
        self.pid.load(Ordering::SeqCst)
    }

    /// True while this incarnation's child has not exited. Used by the host
    /// binding to skip a flush that would otherwise park on the replacement
    /// barrier for a worker nobody is going to revive.
    pub fn is_alive(&self) -> bool {
        self.lock().try_exit().is_none()
    }

    pub fn generation(&self) -> u64 {
        self.generation.load(Ordering::SeqCst)
    }

    /// How many callers ran the §6.3.2 barrier on a replacement. The
    /// lifecycle gate uses this to prove the replay path was exercised
    /// instead of a coincidental warm worker.
    pub fn replay_barriers(&self) -> u64 {
        self.replay_barriers.load(Ordering::SeqCst)
    }

    pub fn warm_context_state(&self) -> Option<WarmContext> {
        self.lock().warm_context_state().cloned()
    }

    pub fn adopt_warm(&self, envelope: &Envelope) -> bool {
        self.lock().adopt_warm(envelope)
    }
}

impl WorkerProcess for SharedBrainWorker {
    fn pid(&self) -> u32 {
        self.pid.load(Ordering::SeqCst)
    }
    fn instance_uuid(&self) -> &str {
        &self.uuid
    }
    fn respawn_in_place(&mut self) -> Result<bool, String> {
        let Some(params) = self.spawn_params.clone() else {
            return Ok(false);
        };
        // Never start a second process on the deterministic socket while the
        // old one is still listening: the spawn would unlink its socket.
        if self.is_alive() {
            return Err("worker is still alive; refusing an in-place respawn".to_string());
        }
        let fresh = BrainWorker::spawn_with_program(&params.program, &params.store, params.dim)?;
        let pid = fresh.pid();
        {
            let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            let mut old = std::mem::replace(&mut *guard, fresh);
            // The replacement already owns the deterministic socket path;
            // the dead handle must not unlink it during drop.
            old.forget_socket();
        }
        self.pid.store(pid, Ordering::SeqCst);
        self.generation.fetch_add(1, Ordering::SeqCst);
        Ok(true)
    }
    fn start_time(&self) -> Option<u64> {
        Some(self.inner.lock().unwrap_or_else(|e| e.into_inner()).start_time())
    }
    fn adopt_warm_context(&mut self, envelope: &Envelope) -> bool {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .adopt_warm(envelope)
    }
    fn try_exit(&mut self) -> Option<WorkerExit> {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .try_exit()
    }
    fn prepare_shutdown(&mut self, epoch: u64) -> PrepareReply {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .prepare_shutdown(epoch)
    }
    fn terminate(&mut self) {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .terminate()
    }
    fn kill(&mut self) {
        self.inner.lock().unwrap_or_else(|e| e.into_inner()).kill()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_store(tag: &str) -> String {
        let dir = std::env::temp_dir().join(format!(
            "sofuu-brain-{tag}-{}-{}",
            std::process::id(),
            now_ms()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir.join("brain.qtsq").display().to_string()
    }

    #[test]
    fn frames_round_trip_and_reject_bad_lengths() {
        let mut buf = Vec::new();
        write_frame(&mut buf, &serde_json::json!({ "hello": true })).unwrap();
        let mut cursor = std::io::Cursor::new(buf.clone());
        let got = read_frame(&mut cursor).unwrap().unwrap();
        assert_eq!(got["hello"], true);
        let mut bad = vec![0u8, 0, 0, 9, b'x'];
        assert!(read_frame(&mut std::io::Cursor::new(&mut bad)).is_err());
    }

    #[test]
    fn store_flushes_asynchronously_and_reopens_with_the_records() {
        let store_path = temp_store("reopen");
        let mut store = BrainStore::open(&store_path, 4).unwrap();
        let a = store
            .remember(
                vec![1.0, 0.0, 0.0, 0.0],
                "alpha".to_string(),
                "memory".to_string(),
                0,
            )
            .unwrap();
        let b = store
            .remember(
                vec![0.0, 1.0, 0.0, 0.0],
                "beta".to_string(),
                "memory".to_string(),
                0,
            )
            .unwrap();
        assert_eq!(a, 0);
        assert_eq!(b, 1);
        // The reply path only queued the writes.
        assert!(store.shared.dirty.load(Ordering::SeqCst) >= 1);
        assert!(store.flush_sync(Duration::from_secs(5)));
        assert_eq!(store.shared.dirty.load(Ordering::SeqCst), 0);
        let warm = store.warm_context();
        assert!(warm.sensitive);
        store.shutdown_flusher();
        drop(store);
        let mut reopened = BrainStore::open(&store_path, 4).unwrap();
        let hits = reopened.recall(&[1.0, 0.0, 0.0, 0.0], 2, None).unwrap();
        assert_eq!(hits[0]["text"], "alpha");
        assert_eq!(reopened.stats()["count"], 2);
        reopened.shutdown_flusher();
        let _ = std::fs::remove_dir_all(format!("{store_path}.worker"));
    }

    #[test]
    fn prepare_shutdown_is_refused_while_a_lease_is_held() {
        let gate = Gate::default();
        assert!(gate.can_shutdown());
        let lease = gate.acquire();
        assert!(!gate.can_shutdown());
        assert_eq!(gate.leases.load(Ordering::SeqCst), 1);
        assert!(gate.release(lease));
        assert!(!gate.release(lease), "double release must not underflow");
        assert!(gate.can_shutdown());
    }

    #[test]
    fn a_queued_write_is_flushed_on_the_idle_tick() {
        let store_path = temp_store("idle");
        let mut store = BrainStore::open(&store_path, 2).unwrap();
        store
            .remember(vec![0.5, 0.5], "wake".to_string(), "memory".to_string(), 0)
            .unwrap();
        // Pretend the idle poll fired after the debounce window.
        store.last_flush_ms = 0;
        std::thread::sleep(Duration::from_millis(FLUSH_AFTER_MS + 20));
        store.maybe_flush();
        assert!(store.flush_sync(Duration::from_secs(5)));
        let stats = store.stats();
        assert_eq!(stats["count"], 1);
        store.shutdown_flusher();
        let _ = std::fs::remove_dir_all(format!("{store_path}.worker"));
    }

    // ── §6.3.2 wire-level idempotency ────────────────────────────────────

    #[test]
    fn keyed_write_commits_once_across_reopen() {
        let store_path = temp_store("idem-reopen");
        let mut store = BrainStore::open(&store_path, 2).unwrap();
        let (id, replayed) = store
            .remember_keyed(
                vec![1.0, 0.0],
                "alpha".to_string(),
                "memory".to_string(),
                0,
                "op-alpha",
            )
            .unwrap();
        assert_eq!((id, replayed), (0, false));
        // The ACK did not fsync; the op is pending until the flusher lands.
        assert!(store.committed_op("op-alpha").is_none());
        assert!(store.flush_sync(Duration::from_secs(5)));
        #[cfg(has_sqlite)]
        let durable = store.ops_path.exists() || store.shared.sqlite.is_some();
        #[cfg(not(has_sqlite))]
        let durable = store.ops_path.exists();
        assert!(durable, "the op ledger is durable after flush");
        let committed = store.committed_op("op-alpha").expect("committed").clone();
        assert_eq!(committed.result["id"], 0);
        assert_eq!(store.stats()["count"].as_u64(), Some(1));
        store.shutdown_flusher();
        drop(store);

        // A respawned worker opens the same store and ledger.
        let mut reopened = BrainStore::open(&store_path, 2).unwrap();
        assert!(reopened.check_committed("op-alpha")["committed"]
            .as_bool()
            .unwrap());
        let (id2, replayed2) = reopened
            .remember_keyed(
                vec![1.0, 0.0],
                "alpha".to_string(),
                "memory".to_string(),
                0,
                "op-alpha",
            )
            .unwrap();
        assert_eq!((id2, replayed2), (0, true), "replay returns the committed id");
        assert_eq!(
            reopened.stats()["count"].as_u64(),
            Some(1),
            "a replay must not write a second record"
        );
        // A read after the respawn sees the durable record.
        let hits = reopened.recall(&[1.0, 0.0], 1, None).unwrap();
        assert_eq!(hits[0]["text"], "alpha");
        assert_eq!(reopened.check_committed("op-missing")["committed"], false);
        reopened.shutdown_flusher();
        let _ = std::fs::remove_dir_all(format!("{store_path}.worker"));
    }

    #[test]
    fn replayed_read_is_safe_while_a_side_effect_is_refused() {
        let (client, mut server) = UnixStream::pair().unwrap();
        let socket_path = std::env::temp_dir().join(format!(
            "sofuu-brain-fake-{}-{}.sock",
            std::process::id(),
            now_ms()
        ));
        let server = std::thread::spawn(move || {
            let mut served = Vec::new();
            while let Ok(Some(frame)) = read_frame(&mut server) {
                let id = frame["id"].as_u64().unwrap();
                let op = frame["op"].as_str().unwrap().to_string();
                let op_id = frame["op_id"].as_str().unwrap().to_string();
                let class = frame["idempotency_class"].as_str().unwrap();
                assert_eq!(class, "idempotent_read", "probe/read frames carry the read class");
                let data = match op.as_str() {
                    "brain_recall" => serde_json::json!({
                        "hits": [{ "id": 0, "text": "alpha" }]
                    }),
                    "brain_check_committed" => {
                        let probe = frame["payload"]["op_id"].as_str().unwrap();
                        if probe == "op-write" {
                            serde_json::json!({
                                "op_id": probe,
                                "committed": true,
                                "result": { "id": 7 },
                            })
                        } else {
                            serde_json::json!({ "op_id": probe, "committed": false })
                        }
                    }
                    other => panic!("unexpected op on the wire: {other}"),
                };
                write_frame(
                    &mut server,
                    &serde_json::json!({
                        "id": id,
                        "op_id": op_id,
                        "status": "ok",
                        "data": data,
                    }),
                )
                .unwrap();
                served.push(op);
            }
            served
        });
        let child = Command::new("/bin/sleep")
            .arg("30")
            .spawn()
            .expect("dummy child for the client handle");
        let mut worker = BrainWorker {
            child,
            stream: Some(client),
            socket_path,
            store_path: "/tmp/fake-brain".to_string(),
            dim: 2,
            warm: None,
            pid: 0,
            start_time: 0,
            instance_uuid: "fake-instance".to_string(),
            protocol: PROTOCOL_VERSION,
            next_id: 1,
        };

        // 1. A read replays transparently and returns real data.
        assert_eq!(
            worker
                .resume_op("op-read", IdempotencyClass::IdempotentRead, None)
                .unwrap(),
            ResumeAction::Replay
        );
        let hits = worker.recall(&[1.0, 0.0], 1).unwrap();
        assert_eq!(hits[0]["text"], "alpha");

        // 2. A keyed write asks the recovered store; committed short-circuits.
        assert_eq!(
            worker
                .resume_op("op-write", IdempotencyClass::IdempotentKeyedWrite, None)
                .unwrap(),
            ResumeAction::AlreadyCommitted(serde_json::json!({ "id": 7 }))
        );
        assert_eq!(
            worker
                .resume_op("op-pending", IdempotencyClass::IdempotentKeyedWrite, None)
                .unwrap(),
            ResumeAction::Replay
        );

        // 3. A non-idempotent side effect is refused without an RPC.
        match worker
            .resume_op(
                "op-charge",
                IdempotencyClass::NonIdempotentSideEffect,
                Some("ckpt-42"),
            )
            .unwrap_err()
        {
            ResumeError::Interrupted(refusal) => {
                assert_eq!(
                    refusal.code,
                    crate::rt::supervisor::E_WORKER_INTERRUPTED_MID_OP
                );
                assert_eq!(refusal.op_id, "op-charge");
                assert_eq!(refusal.checkpoint_id.as_deref(), Some("ckpt-42"));
            }
            other => panic!("expected an interrupted refusal, got {other:?}"),
        }

        drop(worker);
        let served = server.join().expect("fake server thread");
        assert_eq!(
            served,
            vec!["brain_recall", "brain_check_committed", "brain_check_committed"],
            "the refused side effect must never reach the worker"
        );
    }

    #[test]
    fn warm_context_is_adopted_only_for_the_same_store_and_dimension() {
        let (client, _server) = UnixStream::pair().unwrap();
        let child = Command::new("/bin/sleep")
            .arg("30")
            .spawn()
            .expect("dummy child for the client handle");
        let mut worker = BrainWorker {
            child,
            stream: Some(client),
            socket_path: std::env::temp_dir().join("sofuu-warm-test.sock"),
            store_path: "/tmp/warm-brain".to_string(),
            dim: 2,
            warm: None,
            pid: 0,
            start_time: 0,
            instance_uuid: "warm-instance".to_string(),
            protocol: PROTOCOL_VERSION,
            next_id: 1,
        };
        let envelope = Envelope::new(
            EnvelopeKind::Brain,
            "/tmp/warm-brain",
            9,
            true,
            serde_json::json!({
                "brain_path": "/tmp/warm-brain",
                "dim": 2,
                "count": 3,
                "snippets": ["alpha", "beta"],
            }),
        );
        assert!(worker.adopt_warm(&envelope));
        assert_eq!(worker.warm_snippets().len(), 2);
        assert_eq!(worker.warm_snippets()[0], "alpha");
        assert_eq!(worker.warm_snippets()[1], "beta");
        assert_eq!(worker.warm_context_state().unwrap().manifest_epoch, 9);
        assert_eq!(worker.warm_context_state().unwrap().count, Some(3));

        let mut foreign = envelope.clone();
        foreign.payload["brain_path"] = serde_json::json!("/tmp/other-brain");
        assert!(!worker.adopt_warm(&foreign));
        let mut wrong_dim = envelope.clone();
        wrong_dim.payload["dim"] = serde_json::json!(3);
        assert!(!worker.adopt_warm(&wrong_dim));
        let mut wrong_kind = envelope.clone();
        wrong_kind.kind = EnvelopeKind::Ui;
        assert!(!worker.adopt_warm(&wrong_kind));
        // A refused envelope never replaces the accepted one.
        assert_eq!(worker.warm_snippets().len(), 2);
        assert_eq!(worker.warm_snippets()[0], "alpha");
        assert_eq!(worker.warm_context_state().unwrap().dim, 2);
    }

    #[test]
    fn content_addressed_remember_ids_are_stable_and_distinct() {
        let a = remember_op_id(&[1.0, 0.0], "alpha", "memory");
        assert_eq!(a, remember_op_id(&[1.0, 0.0], "alpha", "memory"));
        assert_ne!(a, remember_op_id(&[0.0, 1.0], "alpha", "memory"));
        assert_ne!(a, remember_op_id(&[1.0, 0.0], "beta", "memory"));
        assert!(a.starts_with("remember-"));
    }

    #[cfg(has_sqlite)]
    #[test]
    fn sqlite_worker_flushes_reopens_and_persists_ops() {
        let dir = std::env::temp_dir().join(format!(
            "sofuu-brain-sqlite-{}-{}",
            std::process::id(),
            now_ms()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let db_path = dir.join("brain.db");
        let db_str = db_path.display().to_string();

        let mut store = BrainStore::open(&db_str, 4).unwrap();
        assert_eq!(store.stats()["backend"], "sqlite-wal");
        let (id, replayed) = store
            .remember_keyed(
                vec![1.0, 0.0, 0.0, 0.0],
                "durable sqlite fact".to_string(),
                "memory".to_string(),
                0,
                "op-sq-1",
            )
            .unwrap();
        assert_eq!((id, replayed), (0, false));
        assert!(store.flush_sync(Duration::from_secs(5)));
        assert!(db_path.exists(), "SQLite DB should exist at {db_path:?}");
        assert!(
            !PathBuf::from(format!("{db_str}.worker/manifest.json")).exists(),
            "SQLite worker must not write legacy manifest.json"
        );
        store.shutdown_flusher();
        drop(store);

        let mut reopened = BrainStore::open(&db_str, 4).unwrap();
        assert_eq!(reopened.stats()["backend"], "sqlite-wal");
        assert_eq!(reopened.stats()["count"], 1);
        assert!(reopened.check_committed("op-sq-1")["committed"].as_bool().unwrap());
        let hits = reopened.recall(&[1.0, 0.0, 0.0, 0.0], 1, None).unwrap();
        assert_eq!(hits[0]["text"], "durable sqlite fact");
        reopened.shutdown_flusher();
        let _ = std::fs::remove_dir_all(&dir);
    }
}
