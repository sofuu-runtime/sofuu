// rt/memory.rs — Memory subsystem (PLAN-RUST-MIGRATION M9).
//
// Port of the deleted `src/memory/{mod_memory.c, mod_kv.c, mod_agent.c,
// qtsq_adapter.c}` (506 + 585 + 159 + 292 lines), semantics verbatim:
//   sofuu.memory.open(path, vec_dim) → CMA (JS shell over the Rust Cma —
//   the same object ffi_exports.rs's sofuu_cma_* hand to C; here the shell
//   calls crate::memory::cma::Cma directly, no FFI round-trip)
//   cma.remember/rememberEntity/recall/kvHints/forget/flush/decayTick/
//   consolidate/count/markPositive
//   sofuu.kv.open(path, cfg) → KVStore (QTSQ-backed page store, 2-page RAM
//   LRU, streams kv_%08u_K / kv_%08u_V, index.json with %g-formatted 64-dim
//   k_summary signatures — cross-restart search ranks real pages)
//   sofuu.agent.create(name, cma, kv) → agent.prefetch(query, topK)
//
// C symbols replaced: `mod_memory_register`, `mod_kv_register`,
// `mod_agent_register` (engine.c calls them unchanged under its
// SOFUU_QTSQ_PRESENT guard). The exports exist UNCONDITIONALLY; only the
// QTSQ-backed bodies are `#[cfg(has_qtsq)]` (sofuu-core/build.rs mirrors
// the sofuu-ffi probe). Without QTSQ they are no-ops, matching the C build
// where engine.c simply never calls them — JS sees no sofuu.memory/kv/agent.
//
// The brain-file format (two QTSQ streams: "memories" f32 tensor + "metadata"
// JSON) and the KV page format (quantized K/V tensors, stream names
// kv_%08u_{K,V}) are unchanged — files written by the retired C adapter load
// as before, and vice versa. The deterministic local vault password
// ("sofuu-kv-local-v1", qtsq_adapter.c:23) avoids macOS Keychain prompts on
// every launch; encryption is an at-rest obfuscation layer.
//
// Safety notes (deviations from the C, all crash-avoidance only):
//   - C segfaulted (strncpy/memcpy from NULL) on non-string args; here they
//     fail gracefully (init errors / -1 results).
//   - C read vec_dim floats from caller buffers that could be shorter
//     (recall/kvHints/prefetch); here a short vector is a TypeError/empty
//     result instead of an out-of-bounds read.
//   - C's kv_page_save memcpy'd `count` floats from JS arrays without
//     checking their length; here a short K/V array refuses the save.

use sofuu_ffi::qjs::JSContext;

/// W2.1/W2.2: cross-process arbitration on a brain — the `flock` a writable
/// open takes on `<brain>.lock` (exclusive) and a readonly open takes shared
/// (on the lock file, or on the store directory when there is none). The
/// declaration lives HERE rather than in rt/mod.rs so the module ships with
/// the memory surface it serves; `#[path]` resolves beside this file.
#[path = "brain_lock.rs"]
pub mod brain_lock;

#[cfg(has_qtsq)]
mod impl_qtsq {
    use std::ffi::{CStr, CString, c_char, c_int, c_void};
    use std::ptr;
    use std::sync::atomic::{AtomicU32, Ordering};


    use super::brain_lock;
    use sofuu_ffi::qjs::{self, JSContext, JSValue, JSValueConst};
    use sofuu_ffi::qtsq::{self, QtsqContext};

    // SIMD kernels stay C (src/simd/{neon,avx}.c) — called over FFI, same
    // as rt/ai.rs does.
    extern "C" {
        fn sofuu_cosine_f32(a: *const f32, b: *const f32, n: usize) -> f32;
    }

    const KV_SUMMARY_DIM: usize = 64; // formats.h KV_SUMMARY_DIM
    const QTSQ_OK: c_int = qtsq::QTSQ_OK;

    /// Deterministic local vault password — deliberately no OS keystore
    /// (qtsq_adapter.c:23-41: an unsigned binary would trigger a macOS
    /// Keychain prompt on EVERY launch; brain files are machine-local
    /// at-rest obfuscation, so a fixed password avoids all prompts).
    /// B4: the vault password is the machine-local key (rt/brain_key.rs).
    /// The legacy fixed password is read-only, for migrating pre-B4 files.
    fn sofuu_qtsq_password() -> String {
        crate::rt::brain_store::vault_password()
    }
    const SOFUU_QTSQ_LEGACY_PASSWORD: &str = crate::rt::brain_store::LEGACY_PASSWORD;

    /// B0 (AUDIT-2026-10-13): the codec's tensor-compression level.
    /// 0 = full contest — the best ratio and the behaviour every brain/KV
    /// file was written with before the parameter existed (the codec's
    /// 2.1.0 API added it; the FFI used to omit it, leaving the callee to
    /// read an undefined register). Levels 1 (fast) and 2 (store) are
    /// available for future tuning; nothing uses them yet.
    const QTSQ_LEVEL_FULL: std::os::raw::c_int = crate::rt::brain_store::QTSQ_LEVEL_FULL;

    unsafe fn cstr_opt(p: *const c_char) -> Option<String> {
        if p.is_null() {
            None
        } else {
            std::ffi::CStr::from_ptr(p).to_str().ok().map(|s| s.to_string())
        }
    }

    include!("memory_qtsq_adapter.rs");

    /* ══════════════════════════════════════════════════════════════
     * CMA shell (port of src/memory/mod_memory.c)
     * ══════════════════════════════════════════════════════════════ */

    // All memory state lives in crate::memory::cma::Cma; this shell owns the
    // mind-file path and the vector dim (i.e. the C cma_t minus its vestigial
    // ctx/obj fields, which the retired C shell never read back).
    struct CmaShell {
        mind_path: String,
        vec_dim: usize,
        /// Identity of the vector space stored in this brain.  A dimension
        /// alone is not enough: two 64-dimensional models are not
        /// interchangeable, so the manifest is checked on every open.
        embedding_id: String,
        cma: crate::memory::cma::Cma,
        /// B3: segmented-store state. `None` until the first segmented
        /// load/flush — a fresh brain, or a legacy single-file brain that
        /// has not been migrated yet.
        layout: Option<BrainLayout>,
        /// B4: this brain was opened with the LEGACY fixed password — the
        /// next write backs it up and re-encrypts under the machine key.
        legacy_encryption: bool,
        /// W6.1 (AUDIT-2026-10-29): what the LAST flush actually wrote.
        /// `flush()` used to answer a bare bool, so a host could not tell an
        /// empty flush from a full one, and had no record count at all.
        last_flush: Option<FlushStats>,
        /// W6.1/W1.7: why the last flush failed (code + message), when it did.
        flush_error: Option<(&'static str, String)>,
        /// Lifetime failed flushes on this handle — reported in stats().recovery.
        flush_errors: usize,
        /// W5.2: the verdict of the most recent `remember` — `remember()`
        /// keeps returning the numeric id (hosts do `forget(remember(..))`),
        /// and the `{id, merged, into}` record is read back through
        /// `lastRememberOutcome()`. Set on every remember, insert or merge.
        last_outcome: Option<crate::memory::cma::RememberOutcome>,
        /// W2.1/W2.2: the `flock` this handle holds for its whole lifetime
        /// (exclusive for a writable open, shared for a readonly one). Held
        /// here so Drop releases it — and so `close()` can release it early.
        lock: Option<brain_lock::BrainLock>,
        /// W2.2: this handle may NOT write anything. Every repair/heal/
        /// backup/manifest-publish path checks it, and `flush` refuses.
        readonly: bool,
        /// Stabilization Freeze Pass 2.2: every container this handle writes
        /// (segments, manifest, legacy single-file saves) uses the
        /// zero-KDF plaintext mode. Adopted from the manifest on reopen.
        plaintext: bool,
        /// W3.3: whether the payloads have been read yet. A normal open
        /// reads the MANIFEST only and leaves `pending` set; the first row
        /// access (see `materialize`) replays the exact loader an eager
        /// open runs.
        loaded: bool,
        /// MS2.7: `verify_full` keeps the pre-paging contract — every
        /// segment tensor is decoded and checked, not just its metadata.
        /// Normal opens page the coordinates from the graph snapshot.
        verify_full: bool,
        /// W3.3: the manifest a lazy open deferred (`None` for a fresh or
        /// legacy single-file brain, which have no segments to read).
        pending: Option<crate::rt::brain_store::Manifest>,
        /// W3.1: which generation the on-disk graph snapshot describes, and
        /// how many records it held, so a flush can tell whether rewriting it
        /// is worth ~30 ms of I/O.
        graph_snapshot_epoch: u64,
        graph_snapshot_records: Option<usize>,
        /// MS2.5: the graph outgrew its snapshot during this flush. Writing
        /// the whole graph (28.8 MB at 100k records) inside the flush turned
        /// the measured P99 into an O(store) operation; the snapshot is
        /// written by `close()` / the idle hook instead.
        graph_snapshot_pending: bool,
        /// W3.4 perf: the last epoch whose superseded generations were swept,
        /// and how many flushes since the last sweep. A flush that only
        /// appends a segment cannot create an orphan or a superseded
        /// generation, so sweeping every flush was two full directory scans
        /// (plus a filename parse per segment) for nothing.
        last_sweep_epoch: Option<u64>,
        flushes_since_sweep: u32,
        /// W2.1 perf: (len, mtime) of the manifest this handle last
        /// published. The anti-concurrent-writer check used to decrypt and
        /// parse the whole manifest on EVERY flush; while this handle holds
        /// LOCK_EX and the bytes on disk are still the ones it wrote, that
        /// read cannot find a new writer, so a stat decides it instead.
        published_manifest_stamp: Option<(u64, Option<std::time::SystemTime>)>,
        /// W3.3: segment payloads this handle has actually read — 0 for a
        /// normal open until the first row access, N for `verify_full`.
        /// Reported as `stats().segments_read`.
        segments_read: usize,
        /// W3.3/W1.8: the recovery a lazy load discovered, delivered as
        /// events on the access that triggered it (the open had no ctx to
        /// emit them from).
        recovery_pending: bool,
        /// W2.1: `close()` released the lock — a further flush from this
        /// handle must not resurrect a store it no longer owns.
        closed: bool,
    }

    /// W6.1: the real numbers a flush produced.
    #[derive(Clone, Copy, Default, PartialEq, Eq, Debug)]
    struct FlushStats {
        /// Record VERSIONS appended/rewritten by this flush.
        records_written: usize,
        /// NEW segment files sealed (published) by this flush.
        segments_sealed: usize,
    }

    impl CmaShell {
        /// Record a failed flush: the code a host branches on, the message it
        /// reads, and the counter stats() reports. Called at every failure
        /// return of brain_flush_segmented, so no failure path can answer
        /// "ok" or an uncoded error.
        fn note_flush_failure(&mut self, code: &'static str, msg: impl Into<String>) {
            self.last_flush = None;
            self.flush_error = Some((code, msg.into()));
            self.flush_errors += 1;
        }

        fn note_flush_success(&mut self, stats: FlushStats) {
            self.last_flush = Some(stats);
            self.flush_error = None;
        }
    }

    /// W1.8 (AUDIT-2026-10-29): what this store's load had to GIVE UP.
    ///
    /// The damage was only ever visible as stderr ("[sofuu/cma] SEGMENT
    /// DAMAGE: …"). Every field here is a number the loader really computes
    /// in `SegScan` — nothing is invented; `index_rebuilt` counts opens that
    /// had to rebuild the vector index from SURVIVORS of a damaged store
    /// (a pristine open always re-derives the HNSW from the segment log, so
    /// counting that would make every healthy open look like a recovery).
    #[derive(Clone, Default, Debug)]
    struct Recovery {
        /// Record versions lost with missing/unreadable segments (an upper
        /// bound on lost memories: a later version of the same id may live).
        records_dropped: usize,
        /// Segment files moved aside as `<file>.torn`.
        quarantined: Vec<String>,
        /// Segment files the manifest lists that are not on disk.
        missing: Vec<String>,
        /// Segments whose digest did not match but whose bytes read cleanly
        /// (crash window between segment and manifest publish) — adopted.
        adopted: Vec<String>,
        /// W2.3: damaged files a READONLY load would not touch — it took
        /// neither their records nor any repair action, so no `.torn` copy
        /// and no rewritten manifest exist because of this handle.
        left_in_place: Vec<String>,
        /// Survivor records renumbered to keep ids dense (0 = no gap).
        ids_renumbered: usize,
        /// Opens that rebuilt the index from the survivors of a damaged store.
        index_rebuilt: usize,
        /// Loads that also HEALED the store on disk (manifest/generation).
        repaired: usize,
        /// W3.3: segment payloads this load actually read.
        segments_read: usize,
    }

    impl Recovery {
        fn damaged(&self) -> bool {
            self.records_dropped > 0
                || !self.quarantined.is_empty()
                || !self.missing.is_empty()
                || !self.adopted.is_empty()
                || !self.left_in_place.is_empty()
                || self.ids_renumbered > 0
        }

        fn to_json(&self) -> serde_json::Value {
            serde_json::json!({
                "records_dropped": self.records_dropped,
                "segments_quarantined": self.quarantined.len(),
                "segments_missing": self.missing.len(),
                "segments_adopted": self.adopted.len(),
                "segments_left_in_place": self.left_in_place.len(),
                "ids_renumbered": self.ids_renumbered,
                "index_rebuilt": self.index_rebuilt,
                "repairs": self.repaired,
                "segments_read": self.segments_read,
                "quarantined_files": self.quarantined,
                "left_in_place_files": self.left_in_place,
                "damaged": self.damaged(),
            })
        }
    }

    /// B3.1: the on-disk layout of a segmented brain.
    struct BrainLayout {
        /// `<path>.d` — where the segments live.
        dir: String,
        segments: Vec<crate::rt::brain_store::SegmentMeta>,
        /// Generation counter; segment names carry it so a compaction never
        /// collides with the files it replaces.
        epoch: u64,
        /// Records the store has already persisted (ids below this are on
        /// disk; ids at or above it are new).
        persisted: usize,
        /// Unix seconds the persisted strengths were current as of — a load
        /// replays the decay that happened while the process was down.
        last_decay_at: u64,
        /// W5.3: the decay policy the manifest carried, if any. Kept on the
        /// layout so a lazy open can inherit it at materialise time (the
        /// handle is not loaded when the manifest is first read).
        decay_tag: Option<u8>,
        decay_seconds: Option<f64>,
        /// Lifetime capacity evictions (reported, never silent).
        evicted_total: u64,
        /// The incremental path cannot express the current state (a legacy
        /// file that has not been migrated, or retain() renumbered ids):
        /// the next flush rewrites every live record into fresh segments.
        needs_compaction: bool,
        /// W1.8: what THIS store's load recovered/dropped. Carried on the
        /// layout because the loader is the only place that knows.
        recovery: Recovery,
        /// MS2.7: the in-memory graph came from this generation's snapshot.
        /// The flush path uses it to avoid rewriting an O(store) snapshot it
        /// just loaded; an index rebuilt from vectors leaves this false.
        graph_adopted: bool,
    }

    impl BrainLayout {
        /// Placeholder used while the real layout is carried alongside the
        /// loaded data (the loader returns them together). Nothing calls it any
        /// more: every caller passes the real layout. Kept because it documents
        /// what a valid empty layout looks like (epoch 1, no segments).
        #[allow(dead_code)]
        fn empty() -> Self {
            Self {
                dir: String::new(),
                segments: Vec::new(),
                epoch: 1,
                persisted: 0,
                last_decay_at: 0,
                decay_tag: None,
                decay_seconds: None,
                evicted_total: 0,
                needs_compaction: false,
                recovery: Recovery::default(),
                graph_adopted: false,
            }
        }
    }

    /// Default record cap for a segmented brain. Overridable with
    /// SOFUU_BRAIN_MAX_RECORDS; 0 disables the cap. 100k × 768 dims is
    /// already ~300 MB of resident vectors, so this is a safety net, not a
    /// working limit.
    const BRAIN_MAX_RECORDS_DEFAULT: usize = 100_000;

    fn brain_max_records() -> usize {
        /* Tests override per-thread: the env is process-global and cargo
         * runs tests in parallel, so an env-based override would leak into
         * every other brain test in flight. */
        #[cfg(test)]
        if let Some(v) = BRAIN_CAP_OVERRIDE.with(|c| c.get()) {
            return v;
        }
        match std::env::var("SOFUU_BRAIN_MAX_RECORDS") {
            Ok(v) => v.trim().parse::<usize>().unwrap_or(BRAIN_MAX_RECORDS_DEFAULT),
            Err(_) => BRAIN_MAX_RECORDS_DEFAULT,
        }
    }

    #[cfg(test)]
    thread_local! {
        static BRAIN_CAP_OVERRIDE: std::cell::Cell<Option<usize>> =
            const { std::cell::Cell::new(None) };
    }

    #[cfg(test)]
    fn set_brain_cap_override(v: Option<usize>) {
        BRAIN_CAP_OVERRIDE.with(|c| c.set(v));
    }

    /// The embedding block the manifest carries (same shape as a legacy
    /// brain's metadata `embedding` object).
    fn embedding_block(shell: &CmaShell) -> serde_json::Value {
        let (input, artifact) = if shell.embedding_id == crate::embedding::MODEL_ID {
            (
                crate::embedding::INPUT_EMBEDDER_ID,
                crate::embedding::model_artifact_id(),
            )
        } else if shell.embedding_id == crate::embedding::semantic_v2::MODEL_ID_V2 {
            (
                crate::embedding::semantic_v2::INPUT_EMBEDDER_ID_V2,
                crate::embedding::semantic_v2::model_artifact_id_v2(),
            )
        } else {
            ("", String::new())
        };
        serde_json::json!({
            "id": shell.embedding_id,
            "input": input,
            "dimension": shell.vec_dim,
            "artifact": artifact,
        })
    }

    /// One record's metadata as the store writes it (the RecordJson shape,
    /// minus vector_index — a segment carries the id explicitly).
    fn record_meta(shell: &CmaShell, id: u32) -> serde_json::Value {
        let r = &shell.cma.records[id as usize];
        serde_json::json!({
            "kv_page_id": r.kv_page_id,
            "strength": r.strength,
            "age_seconds": r.age_seconds,
            "half_life": r.half_life,
            "tier": r.tier,
            "text": r.text,
            "role": r.role,
            "entity_name": r.entity_name,
            "entity_type": r.entity_type,
            "corecall_ids": r.corecall_ids,
            "total_recalls": r.total_recalls,
            "positive_recalls": r.positive_recalls,
            "created_at": r.created_at,
            "last_recalled_at": r.last_recalled_at,
            "source": r.source,
        })
    }

    unsafe fn seg_record(shell: &CmaShell, id: u32) -> crate::rt::brain_store::SegRecord {
        crate::rt::brain_store::SegRecord {
            id,
            vec: shell.cma.index.vector(id).to_vec(),
            meta: record_meta(shell, id),
        }
    }

    static CMA_CLASS_ID: AtomicU32 = AtomicU32::new(0);
    type CmaCell = std::cell::RefCell<CmaShell>;

    unsafe extern "C" fn cma_finalizer(_rt: *mut qjs::JSRuntime, val: JSValue) {
        // SAFETY: this class installs a Box<CmaCell> once, and the finalizer
        // runs only when there are no live references to the JS receiver.
        let cma = qjs::JS_GetOpaque(val, CMA_CLASS_ID.load(Ordering::Relaxed)).cast::<CmaCell>();
        if !cma.is_null() {
            let mut cma = Box::from_raw(cma);
            let shell = cma.get_mut();
            if std::env::var_os("SOFUU_MEM_TRACE").is_some() {
                eprintln!("[memtrace] cma finalizer: records={} resident={} B", shell.cma.len(), shell.cma.resident_bytes());
            }
            /* Do NOT call cma.flush here — the JS context may already be
             * freed. JS code must call cma.flush() explicitly. (C comment,
             * kept verbatim.)
             *
             * MS2.5: a flush may have deferred the O(store) graph snapshot.
             * Writing those bytes touches no JSValue and no context, so it
             * is safe here and keeps the reopen without the snapshot from
             * rebuilding an entire 100k-node graph. */
            write_pending_graph_snapshot(shell);
        }
    }

    const CMA_CLASS_DEF: qjs::JSClassDef = qjs::JSClassDef {
        class_name: c"CMA".as_ptr(),
        finalizer: Some(cma_finalizer),
        gc_mark: ptr::null_mut(),
        call: ptr::null_mut(),
        exotic: ptr::null_mut(),
    };

    fn inferred_legacy_embedding_id(dim: usize) -> Option<&'static str> {
        /* The retired local brain used the 768-dimensional hash embedder and
         * wrote no model manifest.  That one legacy space is safe to infer;
         * an unmanifested 64-dimensional file is deliberately ambiguous and
         * is refused rather than mixed with the learned model. */
        if dim == crate::embedding::HASH_DIM {
            Some(crate::embedding::INPUT_EMBEDDER_ID)
        } else {
            None
        }
    }

    #[derive(Clone, Debug)]
    struct EmbeddingManifest {
        id: String,
        input: String,
        dimension: usize,
        artifact: String,
    }

    fn embedding_manifest(meta: &str) -> Option<EmbeddingManifest> {
        let root: serde_json::Value = serde_json::from_str(meta).ok()?;
        let embedding = root.get("embedding")?;
        Some(EmbeddingManifest {
            id: embedding.get("id")?.as_str()?.to_string(),
            input: embedding
                .get("input")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_string(),
            dimension: embedding.get("dimension")?.as_u64()? as usize,
            artifact: embedding
                .get("artifact")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_string(),
        })
    }

    fn manifest_matches(meta: &str, expected_id: &str, expected_dim: usize) -> bool {        let Some(manifest) = embedding_manifest(meta) else {
            return false;
        };
        if manifest.id != expected_id || manifest.dimension != expected_dim {
            return false;
        }
        if expected_id == crate::embedding::MODEL_ID {
            manifest.input == crate::embedding::INPUT_EMBEDDER_ID
                && manifest.artifact == crate::embedding::model_artifact_id()
        } else if expected_id == crate::embedding::semantic_v2::MODEL_ID_V2 {
            // SEM2 is its own space: same input embedder (hash-v1 features),
            // different table + artifact — verified identically strict.
            manifest.input == crate::embedding::semantic_v2::INPUT_EMBEDDER_ID_V2
                && manifest.artifact == crate::embedding::semantic_v2::model_artifact_id_v2()
        } else {
            true
        }
    }

    fn metadata_with_embedding(shell: &CmaShell) -> String {
        // P3 (AUDIT-2026-09-07): take the Value directly — the old
        // records_json → from_str round trip serialized and re-parsed the
        // whole record table on every metadata write.
        let mut root: serde_json::Value = shell.cma.records_value();
        if let Some(object) = root.as_object_mut() {
            let (input, artifact) = if shell.embedding_id == crate::embedding::MODEL_ID {
                (
                    crate::embedding::INPUT_EMBEDDER_ID,
                    crate::embedding::model_artifact_id(),
                )
            } else if shell.embedding_id == crate::embedding::semantic_v2::MODEL_ID_V2 {
                (
                    crate::embedding::semantic_v2::INPUT_EMBEDDER_ID_V2,
                    crate::embedding::semantic_v2::model_artifact_id_v2(),
                )
            } else {
                ("", String::new())
            };
            object.insert("schema".into(), serde_json::json!("sofuu-cma@2"));
            object.insert(
                "embedding".into(),
                serde_json::json!({
                    "id": shell.embedding_id,
                    "input": input,
                    "dimension": shell.vec_dim,
                    "artifact": artifact,
                }),
            );
        }
        serde_json::to_string(&root).unwrap_or_else(|_| shell.cma.records_json())
    }

    fn unique_sidecar(path: &str, suffix: &str) -> String {
        let base = format!("{path}.{suffix}");
        // P3 (AUDIT-2026-09-07): pick-by-exists()-then-act was a TOCTOU race —
        // two processes (desktop + CLI on one project) could both claim the
        // same name and the second would clobber the first (a lost backup).
        // create_new claims the name atomically; callers overwrite their own
        // reservation immediately after, and a losing claimant just retries
        // with the next candidate.
        let mut candidate = base.clone();
        if std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&candidate)
            .is_ok()
        {
            return candidate;
        }
        for i in 1..10_000u32 {
            candidate = format!("{base}.{i}");
            if std::fs::OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&candidate)
                .is_ok()
            {
                return candidate;
            }
        }
        // Last resort: the pid-scoped name can only collide with ourselves.
        candidate = format!("{base}.{}.overflow", std::process::id());
        let _ = std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&candidate);
        candidate
    }

    /// P3 (AUDIT-2026-09-07): atomic writes stage through `{file}.tmp`
    /// siblings, and a crash between write and rename left them behind
    /// forever. Remove one at open time — but only when clearly stale
    /// (10 minutes old): a concurrent desktop/CLI process on the same
    /// project legitimately holds a fresh tmp mid-write, and deleting that
    /// would turn its rename into a failed save. An unreadable mtime can
    /// never prove liveness, so such files are left alone.
    const STALE_TMP_SECS: u64 = 600;

    fn sweep_stale_tmp_file(file_tmp: &str) {
        let Ok(md) = std::fs::metadata(file_tmp) else {
            return;
        };
        if let Ok(modified) = md.modified() {
            if let Ok(age) = std::time::SystemTime::now().duration_since(modified) {
                if age.as_secs() >= STALE_TMP_SECS {
                    let _ = std::fs::remove_file(file_tmp);
                }
            }
        }
    }

    /// Same sweep for a directory of page containers (`*.qtsq.tmp` etc.).
    fn sweep_stale_tmp_dir(dir: &str) {
        let Ok(entries) = std::fs::read_dir(dir) else {
            return;
        };
        for entry in entries.flatten() {
            let p = entry.path();
            if p.extension().is_some_and(|e| e == "tmp") {
                sweep_stale_tmp_file(&p.to_string_lossy());
            }
        }
    }

    /// Re-embed a legacy 768-dimensional hash brain into the current
    /// semantic space.  The old file is copied to a unique backup first; the
    /// new QTSQ is staged, read back and manifest-verified before it replaces
    /// the canonical path. Ok((records, backup)) on success; Err(reason)
    /// leaves the original file untouched in every case.
    unsafe fn migrate_legacy_hash_brain(
        path: &str,
        brain: &BrainData,
        shell: &mut CmaShell,
    ) -> Result<(usize, String), String> {
        let refuse = |msg: &str| {
            eprintln!("[sofuu/cma] {msg}; migration refused");
            Err(msg.to_string())
        };
        let Some(meta) = brain.meta.as_deref() else {
            return refuse("legacy brain has no metadata");
        };
        let Ok(root) = serde_json::from_str::<serde_json::Value>(meta) else {
            return refuse("legacy brain metadata is not JSON");
        };
        let Some(records) = root.get("records").and_then(|v| v.as_array()) else {
            return refuse("legacy brain has no records array");
        };
        if records.len() != brain.n || brain.vecs.len() != brain.n * brain.dim {
            return refuse("legacy brain record/vector count mismatch");
        }

        let mut flat = Vec::with_capacity(brain.n * crate::embedding::SEMANTIC_DIM);
        for record in records {
            let Some(text) = record.get("text").and_then(|v| v.as_str()) else {
                return refuse("legacy record has no text");
            };
            let Some(vector) = crate::embedding::semantic_v1(text) else {
                return refuse("semantic model unavailable");
            };
            if vector.len() != crate::embedding::SEMANTIC_DIM
                || vector.iter().any(|v| !v.is_finite())
            {
                return refuse("semantic re-embedding returned invalid data");
            }
            flat.extend_from_slice(&vector);
        }
        if !shell.cma.hydrate(&flat, brain.n, crate::embedding::SEMANTIC_DIM, meta) {
            return refuse("re-embedded brain failed CMA validation");
        }

        let staging = unique_sidecar(path, "semantic-migration.tmp");
        if cma_flush_to(shell, &staging) != 0 {
            let _ = std::fs::remove_file(&staging);
            return refuse("staged semantic brain write failed; old brain kept");
        }
        let staged = match cma_qtsq_load(&staging) {
            Ok(value)
                if value.n == brain.n
                    && value.dim == crate::embedding::SEMANTIC_DIM
                    && value.vecs.len() == brain.n * crate::embedding::SEMANTIC_DIM
                    && value
                        .meta
                        .as_deref()
                        .map(|m| {
                            manifest_matches(
                                m,
                                crate::embedding::MODEL_ID,
                                crate::embedding::SEMANTIC_DIM,
                            )
                        })
                        .unwrap_or(false) => value,
            _ => {
                let _ = std::fs::remove_file(&staging);
                return refuse("staged semantic brain verification failed; old brain kept");
            }
        };
        let _ = staged;

        let backup = unique_sidecar(path, "hash-v1.bak");
        if std::fs::copy(path, &backup).is_err() {
            let _ = std::fs::remove_file(&staging);
            return refuse("could not preserve legacy brain backup");
        }
        /* C2: the migration's final rename is the commit — make it durable
         * (fsync staged file, rename, fsync directory). */
        if !crate::rt::wal::publish(&staging, path) {
            let _ = std::fs::remove_file(&staging);
            return refuse("could not publish semantic brain; old brain kept");
        }
        eprintln!(
            "[sofuu/cma] migrated legacy hash brain to {} (backup: {})",
            crate::embedding::MODEL_ID,
            backup
        );
        Ok((brain.n, backup))
    }

    /// W2.2/W3.3: how an open was asked to behave.
    #[derive(Clone, Copy, Debug, Default)]
    struct OpenOpts {
        /// W2.2: take a SHARED lock and write NOTHING — no journal replay,
        /// no backup, no quarantine, no heal, no manifest publish, and no
        /// lock file created when there is none.
        readonly: bool,
        /// W3.3: read + digest every segment payload at open (the pre-W3.3
        /// paranoid behaviour) instead of on first row access.
        verify_full: bool,
        /// Stabilization Freeze Pass 2.2: write this store through the
        /// codec's plaintext writer and never enter the password vault. Intended
        /// for edge/IoT devices whose storage already has hardware-level
        /// protection and where the 64 MiB Argon2id allocation is an OOM
        /// risk. Reads are unaffected (the codec reports plaintext files as
        /// unencrypted). Persisted in the manifest, so a later open without
        /// this option keeps the store plaintext rather than half-rekeying it.
        plaintext: bool,
    }

    /// Why an open was refused. `Corrupt` is exactly what the old
    /// `Option<Box<CmaShell>>` `None` meant; `Locked` is W2.1's writer
    /// conflict and maps to the crate's E_LOCKED.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum OpenError {
        Corrupt,
        Locked,
    }

    /// cma_open — the pre-W2 shape every in-tree caller (and the C ABI)
    /// uses: a writable open with the lazy loader and `None` on failure.
    // Retained deliberately: the writable-open shape the C ABI and the in-tree loaders use; a future
    // caller outside this module is expected (W2 keeps only the _ex variant wired).
    #[allow(dead_code)]
    unsafe fn cma_open(
        path: &str,
        vec_dim: usize,
        requested_embedding_id: Option<&str>,
    ) -> Option<Box<CmaShell>> {
        cma_open_ex(path, vec_dim, requested_embedding_id, OpenOpts::default()).ok()
    }

    /// cma_open_ex — validate dims, take the W2.1 lock, build the Rust CMA,
    /// and hand back a shell that has either loaded the brain or (W3.3) is
    /// ready to load its payloads on first access.
    unsafe fn cma_open_ex(
        path: &str,
        vec_dim: usize,
        requested_embedding_id: Option<&str>,
        opts: OpenOpts,
    ) -> Result<Box<CmaShell>, OpenError> {
        if vec_dim == 0 || vec_dim > 8192 {
            eprintln!("[sofuu/cma] invalid vector dim {}", vec_dim);
            return Err(OpenError::Corrupt);
        }
        let embedding_id = requested_embedding_id
            .filter(|id| !id.is_empty())
            .map(ToOwned::to_owned)
            .or_else(|| {
                if vec_dim == crate::embedding::SEMANTIC_DIM {
                    Some(crate::embedding::MODEL_ID.to_string())
                } else if vec_dim == crate::embedding::HASH_DIM {
                    Some(crate::embedding::INPUT_EMBEDDER_ID.to_string())
                } else {
                    Some(format!("legacy-dim-{vec_dim}"))
                }
            })
            .unwrap();
        if embedding_id == crate::embedding::MODEL_ID && crate::embedding::baked_model().is_err() {
            eprintln!("[sofuu/cma] semantic embedding model is unavailable");
            return Err(OpenError::Corrupt);
        }
        if embedding_id == crate::embedding::semantic_v2::MODEL_ID_V2
            && crate::embedding::semantic_v2::baked_model_v2().is_err()
        {
            eprintln!("[sofuu/cma] SEM2 embedding model is unavailable");
            return Err(OpenError::Corrupt);
        }
        // M1: image space (img1-64, joint with sem2-64 text geometry).
        if embedding_id == crate::embedding::image::MODEL_ID_IMG
            && crate::embedding::image::baked_model_img().is_err()
        {
            eprintln!("[sofuu/cma] IMG1 embedding model is unavailable");
            return Err(OpenError::Corrupt);
        }

        /* W2.1/W2.2: arbitration starts BEFORE a single byte is read, so two
         * writers can never both open the same store — the loser gets no
         * handle at all, not a handle whose flush later fails. A readonly
         * open takes the SHARED lock instead (and never creates the file). */
        let lock_mode = if opts.readonly {
            brain_lock::Mode::Shared
        } else {
            brain_lock::Mode::Exclusive
        };
        let lock = match brain_lock::acquire(path, lock_mode) {
            Ok(l) => l,
            Err(e) => {
                eprintln!("[sofuu/cma] {e}");
                return Err(match e {
                    brain_lock::LockError::Busy { .. } => OpenError::Locked,
                });
            }
        };

        let mut shell = Box::new(CmaShell {
            mind_path: path.to_string(),
            vec_dim,
            embedding_id: embedding_id.clone(),
            cma: crate::memory::cma::Cma::new(vec_dim),
            layout: None,
            legacy_encryption: false,
            last_flush: None,
            flush_error: None,
            flush_errors: 0,
            last_outcome: None,
            lock: Some(lock),
            readonly: opts.readonly,
            plaintext: opts.plaintext,
            loaded: false,
            verify_full: opts.verify_full,
            pending: None,
            graph_snapshot_epoch: 0,
            graph_snapshot_records: None,
            graph_snapshot_pending: false,
            last_sweep_epoch: None,
            flushes_since_sweep: 0,
            published_manifest_stamp: None,
            segments_read: 0,
            recovery_pending: false,
            closed: false,
        });
        /* B5.3: SOFUU_BRAIN_EF_SEARCH widens the recall search; unset keeps
         * the built-in default. */
        shell.cma.set_ef_search(crate::memory::cma::ef_search_from_env());

        /* C2: replay any write-ahead journal a crashed commit left behind
         * BEFORE the load — a staged brain that was fully written but never
         * renamed is rolled forward here, so the open sees the newest
         * committed state instead of the stale one. W2.2: a readonly open
         * must not write, so it neither replays nor clears the journal; it
         * reads the store exactly as it stands on disk. */
        if !opts.readonly {
            if let Some(dir) = std::path::Path::new(path).parent() {
                let report = crate::rt::wal::recover(&dir.to_string_lossy());
                if report.journal_found {
                    eprintln!(
                        "[sofuu/cma] recovered interrupted brain commit ({} rolled forward, {} rolled back)",
                        report.rolled_forward, report.rolled_back
                    );
                }
            }
        }

        /* B3: a segmented brain is a MANIFEST at <path> plus segments in
         * <path>.d — load it through the segment log (later entries win).
         * Anything else (or no file yet) falls through to the legacy
         * single-file reader below. */
        /* B4: whether the LEGACY password opened whatever we load. */
        let mut legacy_encryption = false;
        /* Three outcomes, and the difference matters: a manifest we can
         * read (segmented), a file that is NOT a manifest (legacy
         * single-file brain), and a container we cannot open (wrong key,
         * torn file). Only the middle one may fall through — treating the
         * third as absent would open a wrong-key brain as EMPTY. */
        let manifest = if !std::path::Path::new(path).exists() {
            None /* no file yet → a fresh brain */
        } else {
            match crate::rt::brain_store::read_manifest_ex(path) {
                Ok(m) => m,
                Err(rc) => {
                    eprintln!(
                        "[sofuu/cma] {path} is a container this key cannot open (rc {rc}) — refusing to open"
                    );
                    return Err(OpenError::Corrupt);
                }
            }
        };
        /* W3.3 (BRAIN-LAZY-OPEN): a segmented store's MANIFEST is the whole
         * verdict. It carries the vector space (`embedding`), the segment
         * list and the stamped live row count, so every decision an open
         * must make is made without touching a payload. The payloads are
         * read by `materialize` — now for `verify_full`, otherwise on the
         * first row access — through the SAME loader the eager open used, so
         * a lazy store and a verify_full store can never disagree. */
        if let Some((m, manifest_legacy)) = manifest {
            let dim = m
                .embedding
                .get("dimension")
                .and_then(|d| d.as_u64())
                .unwrap_or(vec_dim as u64) as usize;
            /* The manifest's own embedding block, in the exact shape the
             * legacy loader hands the vector-space check, so a segmented
             * store is judged by the same rule a single-file brain is. */
            let space_meta = serde_json::json!({
                "schema": "sofuu-cma@2",
                "embedding": m.embedding,
                "records": [],
            })
            .to_string();
            let source_manifest = embedding_manifest(&space_meta);
            let source_id = source_manifest
                .as_ref()
                .map(|mm| mm.id.as_str())
                .or_else(|| inferred_legacy_embedding_id(dim));
            let same_space = dim == vec_dim
                && source_id == Some(embedding_id.as_str())
                && match source_manifest.as_ref() {
                    Some(_) => manifest_matches(&space_meta, &embedding_id, vec_dim),
                    None => embedding_id == crate::embedding::INPUT_EMBEDDER_ID,
                };
            /* An EMPTY store has no record whose space could be violated —
             * it is adopted, exactly as an empty single-file brain is. */
            if !m.segments.is_empty() && !same_space {
                eprintln!(
                    "[sofuu/cma] incompatible brain vector space (file: {} / {:?}, requested: {} / {}) — open refused",
                    dim, source_id, vec_dim, embedding_id
                );
                return Err(OpenError::Corrupt);
            }
            shell.legacy_encryption = manifest_legacy;
            /* Pass 2.2: a store that says it is plaintext stays plaintext on
             * a silent reopen. An explicit `plaintext: true` on an encrypted
             * store is a one-way rekey: the next flush rewrites every live
             * record through the zero-KDF writer, and the manifest records
             * the mode so the choice survives. The old generation remains on
             * disk until the age-guarded sweep, which is the rollback copy. */
            let rekey_to_plaintext = opts.plaintext && !m.plaintext;
            shell.plaintext = opts.plaintext || m.plaintext;
            shell.layout = Some(BrainLayout {
                dir: crate::rt::brain_store::segments_dir(path),
                segments: m.segments.clone(),
                epoch: m.epoch.max(1),
                /* The stamped live row count IS what is persisted (ids are
                 * dense), and it is the same number a full scan produces.
                 * Manifests predating the field carry 0 → versions. */
                persisted: if m.records > 0 {
                    m.records as usize
                } else {
                    m.total_versions()
                },
                last_decay_at: m.last_decay_at,
                decay_tag: m.decay_tag,
                decay_seconds: m.decay_seconds,
                evicted_total: m.evicted_total,
                needs_compaction: manifest_legacy || rekey_to_plaintext,
                recovery: Recovery::default(),
                graph_adopted: false,
            });
            shell.loaded = false;
            shell.pending = Some(m);
            if opts.verify_full {
                materialize(&mut shell).map_err(|rc| {
                    eprintln!(
                        "[sofuu/cma] segmented brain at {path} failed to load (rc {rc}) — refusing to open"
                    );
                    OpenError::Corrupt
                })?;
            }
            return Ok(shell);
        }

        /* Hydrate from the QTSQ brain file (vectors + metadata JSON).
         * W2.2: a readonly open does not even sweep the stale `{path}.tmp`
         * a crashed writer left behind (`cma_qtsq_load_opts`). */
        let loaded = cma_qtsq_load_opts(path, !opts.readonly);
        if let Ok(b) = &loaded {
            legacy_encryption |= b.legacy_encryption;
        }
        match loaded {
            Ok(brain) => {
                if !brain.vecs.is_empty() && brain.n > 0 {
                    let manifest = brain.meta.as_deref().and_then(embedding_manifest);
                    let source_id = manifest
                        .as_ref()
                        .map(|m| m.id.as_str())
                        .or_else(|| inferred_legacy_embedding_id(brain.dim));
                    let same_space = brain.dim == vec_dim
                        && source_id == Some(embedding_id.as_str())
                        && brain.meta.as_deref().map(|m| {
                            if manifest.is_some() {
                                manifest_matches(m, &embedding_id, vec_dim)
                            } else {
                                embedding_id == crate::embedding::INPUT_EMBEDDER_ID
                            }
                        }).unwrap_or(false);
                    if same_space {
                        if let Some(meta) = &brain.meta {
                            if !shell.cma.hydrate(&brain.vecs, brain.n, brain.dim, meta) {
                                eprintln!("[sofuu/cma] brain file metadata unreadable — open refused");
                                return Err(OpenError::Corrupt);
                            }
                        } else {
                            eprintln!("[sofuu/cma] brain has no metadata — open refused");
                            return Err(OpenError::Corrupt);
                        }
                        /* B3: a segmented brain's decay replay and layout are
                         * handled by `materialize` (W3.3) — a segmented store
                         * never reaches this legacy branch. */
                    } else if embedding_id == crate::embedding::MODEL_ID
                        && brain.dim == crate::embedding::HASH_DIM
                        && source_id == Some(crate::embedding::INPUT_EMBEDDER_ID)
                    {
                        /* W2.2: migration is a full rewrite + a backup. A
                         * readonly handle may not do either, so it refuses
                         * instead of half-doing it. */
                        if opts.readonly {
                            eprintln!(
                                "[sofuu/cma] {path} is a legacy hash brain and a readonly open cannot migrate it — open refused (reopen writable once to migrate)"
                            );
                            return Err(OpenError::Corrupt);
                        }
                        if migrate_legacy_hash_brain(path, &brain, &mut shell).is_err() {
                            return Err(OpenError::Corrupt);
                        }
                    } else {
                        eprintln!(
                            "[sofuu/cma] incompatible brain vector space (file: {} / {:?}, requested: {} / {}) — open refused",
                            brain.dim,
                            source_id,
                            vec_dim,
                            embedding_id
                        );
                        return Err(OpenError::Corrupt);
                    }
                } else if std::path::Path::new(path).exists() && !brain.found_memories {
                    /* No vectors AND no "memories" stream. That is EITHER a
                     * provably EMPTY brain (metadata says zero records) or
                     * a container we cannot read. A brain with no records
                     * has nothing to protect: the old code called it
                     * "empty/corrupt", copied it to a fixed .bak on EVERY
                     * open and printed a false alarm in every fresh
                     * project. Adopt it silently — a legacy manifest id is
                     * refreshed on the next write, and a file that cannot
                     * be parsed at all still takes the backup path. */
                    let provably_empty = brain
                        .meta
                        .as_deref()
                        .and_then(|meta| serde_json::from_str::<serde_json::Value>(meta).ok())
                        .and_then(|root| root.get("records").cloned())
                        .map(|records| records.as_array().map(|a| a.is_empty()).unwrap_or(false))
                        .unwrap_or(false);
                    if !provably_empty {
                        /* Unusable (no memories stream, and we cannot prove
                         * it is empty). Back it up BEFORE the next flush
                         * could silently overwrite it — never wipe a brain
                         * silently, and never clobber an existing .bak.
                         * W2.2: a readonly open writes NOTHING, so it warns
                         * and leaves the file exactly where it is. */
                        if opts.readonly {
                            eprintln!(
                                "[sofuu/cma] brain file {} is unreadable (no memories stream) — readonly open: left untouched, no backup taken",
                                path
                            );
                        } else {
                            let bak = backup_brain(path);
                            eprintln!(
                                "[sofuu/cma] brain file {} is unreadable (no memories stream) — \
                                 backed up to {} and starting fresh",
                                path, bak
                            );
                        }
                    }
                }
            }
            Err(code) => {
                /* A load that FAILED outright (garbage container, wrong
                 * magic, structurally invalid) used to fall through to a
                 * silent fresh shell — the next flush would then overwrite
                 * the user's brain file with no trace. Same rule as the
                 * empty-container branch above: back up, warn, start
                 * fresh — never wipe silently, never break chat. W2.2: a
                 * readonly open takes no backup and leaves the bytes alone. */
                if std::path::Path::new(path).exists() {
                    /* AG-105 (AUDIT-2026-11-08, MEM-013): a file that does not
                     * even carry the QTSQ magic is not a brain. Opening a
                     * fresh store over it (backup or not) told the caller its
                     * brain had loaded and invited a later flush to replace
                     * it; refuse the open instead. */
                    let foreign_magic = std::fs::File::open(path)
                        .and_then(|mut f| {
                            use std::io::Read;
                            let mut m = [0u8; 4];
                            f.read_exact(&mut m).map(|_| m)
                        })
                        .map(|m| m != *b"QTS\x01")
                        .unwrap_or(false);
                    if foreign_magic {
                        eprintln!(
                            "[sofuu/cma] brain file {} is not a QTSQ container (bad magic) — refusing to open it",
                            path
                        );
                        return Err(OpenError::Corrupt);
                    }
                    if opts.readonly {
                        eprintln!(
                            "[sofuu/cma] brain file {} failed to load (qtsq error {}) — readonly open: left untouched, no backup taken",
                            path, code
                        );
                    } else {
                        let bak = backup_brain(path);
                        eprintln!(
                            "[sofuu/cma] brain file {} failed to load (qtsq error {}) — \
                             backed up to {} and starting fresh",
                            path, code, bak
                        );
                    }
                }
            }
        }
        /* B4: a brain the LEGACY password opened is re-encrypted on its
         * next write (backup first) — see brain_flush_segmented. */
        shell.legacy_encryption = legacy_encryption;
        /* Nothing to defer: a fresh or legacy single-file brain has no
         * segment payloads to read later (W3.3). */
        shell.loaded = true;
        Ok(shell)
    }

    /// cma_flush — dump vectors + records JSON (with the embedding
    /// manifest, so the next open can verify the vector space), write via
    /// the QTSQ adapter (same stream layout as before — brain files stay
    /// compatible).
    unsafe fn cma_flush_to(shell: &mut CmaShell, path: &str) -> c_int {
        let n = shell.cma.index.len();
        let dim = shell.cma.vec_dim;
        let mut flat: Vec<f32> = Vec::with_capacity(n * dim);
        for i in 0..n {
            flat.extend_from_slice(&shell.cma.index.vector(i as u32));
        }
        let vecs = if n == 0 { None } else { Some(flat.as_slice()) };
        let meta = metadata_with_embedding(shell);
        let r = cma_qtsq_save_mode(path, vecs, n, dim, &meta, shell.plaintext);
        if r == QTSQ_OK {
            0
        } else {
            -1
        }
    }

    /* ══════════════════════════════════════════════════════════════
     * B3 (ROADMAP-BRAIN-CMA): segmented brain store
     * ══════════════════════════════════════════════════════════════ */

    /// R-25 (AUDIT-2026-10-29): what one segment store's load had to give
    /// up. A torn segment used to abort the WHOLE brain — `segment …
    /// failed its digest check — refusing to open` → `Failed to initialize
    /// CMA` — losing every previously flushed record along with the one
    /// file in flight. The scan recovers the maximum consistent set
    /// instead, and reports exactly what it dropped.
    #[derive(Default)]
    struct SegScan {
        /// Surviving records, in dense id order (ids remapped on a gap).
        recs: Vec<crate::rt::brain_store::SegRecord>,
        /// Manifest entries for the files that survived, carrying the
        /// digest of the bytes that were actually read.
        segments: Vec<crate::rt::brain_store::SegmentMeta>,
        /// Files moved aside as `<file>.torn` (bytes preserved for salvage).
        quarantined: Vec<String>,
        /// Segments whose published digest did not match but whose bytes
        /// read cleanly — the crash window between a segment publish and the
        /// manifest publish. Adopted, not dropped.
        adopted: Vec<String>,
        /// Files the manifest lists that are not on disk at all.
        missing: Vec<String>,
        /// W2.2/W2.3: files this scan found UNUSABLE but could not QUARANTINE
        /// because the handle is readonly (renaming them would be a write).
        /// The records are still dropped for this view; the bytes stay put so
        /// a writable open (or `repair()`) can heal them properly.
        left_in_place: Vec<String>,
        /// Record VERSIONS lost with those files. An upper bound on lost
        /// memories: a later version of the same id may have survived.
        dropped_versions: usize,
        /// W3.5 per-record CRC failures inside otherwise valid segments.
        /// Those records are dropped by `read_segment_report`; unlike a
        /// missing/torn segment the file itself still verifies, so this is
        /// tracked separately to trigger a clean rewrite and manifest heal.
        per_record_dropped: usize,
        any_legacy: bool,
        /// A gap in the survivor ids forced a renumbering.
        renumbered: bool,
        /// W3.3: segment PAYLOADS this scan actually read (the number a lazy
        /// open defers and `verify_full` pays up front).
        segments_read: usize,
    }

    impl SegScan {
        fn damaged(&self) -> bool {
            !self.quarantined.is_empty()
                || !self.adopted.is_empty()
                || !self.missing.is_empty()
                || !self.left_in_place.is_empty()
                || self.renumbered
                || self.per_record_dropped > 0
        }
    }

    /// R-25: verify and read every segment the manifest lists, quarantining
    /// what cannot be trusted. This never fails on a per-segment problem —
    /// that is the whole point: the caller opens whatever survived.
    unsafe fn scan_segments(path: &str, m: &crate::rt::brain_store::Manifest) -> SegScan {
        scan_segments_opts(path, m, false)
    }

    /// `scan_segments`, told whether this handle may write. W2.3: a readonly
    /// scan REPORTS damage but never quarantines (no rename, no fsync) — the
    /// difference between "the reader lost these rows" and "the store was
    /// changed by a reader".
    unsafe fn scan_segments_opts(
        path: &str,
        m: &crate::rt::brain_store::Manifest,
        readonly: bool,
    ) -> SegScan {
        let dir = crate::rt::brain_store::segments_dir(path);
        let mut scan = SegScan::default();
        let mut by_id: std::collections::BTreeMap<u32, crate::rt::brain_store::SegRecord> =
            std::collections::BTreeMap::new();
        let prof = std::env::var_os("SOFUU_PROFILE").is_some();
        let mut t_digest = 0f64;
        let mut t_decode = 0f64;
        let mut t_nonfinite = 0f64;
        let mut t_byid = 0f64;

        /* Parallel digest+decode pass (W3.3 perf).
         *
         * Segments are independent immutable files and the C container
         * decoder is thread-safe (verified: 8 threads over 89 real segments
         * return byte-identical results, 9.2x faster), so the sequential read
         * was leaving every core but one idle — measured at 205 of 233 ms of
         * scan time at 20k records, i.e. ~1.0 s of a 100k open.
         *
         * SAFETY VALVE: parallelism must never change a verdict. If any
         * segment in the pass reported an error, or needed the legacy
         * password, the pass is DISCARDED and the loop below reads
         * sequentially exactly as it always did. A damaged or legacy store
         * therefore takes the old path, byte for byte; only the plain
         * all-machine-key store gets the parallel one.
         */
        let mut preloaded: std::collections::HashMap<
            String,
            (
                Option<String>,
                Result<(crate::rt::brain_store::SegmentRead, bool), c_int>,
            ),
        > = {
            let files: Vec<(String, String)> = m
                .segments
                .iter()
                .map(|sg| (sg.file.clone(), format!("{dir}/{}", sg.file)))
                .filter(|(_, p)| std::path::Path::new(p).is_file())
                .collect();
            let threads = std::thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(4)
                .clamp(1, 8);
            if files.len() < 8 || threads < 2 {
                std::collections::HashMap::new()
            } else {
                let chunk = files.len().div_ceil(threads).max(1);
                let collected = std::sync::Mutex::new(Vec::with_capacity(files.len()));
                std::thread::scope(|sc| {
                    for part in files.chunks(chunk) {
                        let collected = &collected;
                        sc.spawn(move || {
                            let mut local = Vec::with_capacity(part.len());
                            for (name, path) in part {
                                let digest = crate::rt::brain_store::file_digest(path);
                                let read = crate::rt::brain_store::read_segment_report(path);
                                local.push((name.clone(), (digest, read)));
                            }
                            if let Ok(mut results) = collected.lock() {
                                results.extend(local);
                            }
                        });
                    }
                });
                let map: std::collections::HashMap<_, _> = collected.into_inner()
                    .map(|results| results.into_iter().collect())
                    .unwrap_or_default();
                let suspicious = map.values().any(|(_, r)| match r {
                    Err(_) => true,
                    Ok((_, legacy)) => *legacy,
                });
                if suspicious {
                    std::collections::HashMap::new()
                } else {
                    map
                }
            }
        };

        for seg in &m.segments {
            let file = format!("{dir}/{}", seg.file);
            if !std::path::Path::new(&file).exists() {
                eprintln!(
                    "[sofuu/cma] SEGMENT DAMAGE: {} is MISSING from {dir} — dropping the {} record(s) it carried, opening the rest",
                    seg.file, seg.records
                );
                scan.missing.push(seg.file.clone());
                scan.dropped_versions = scan.dropped_versions.saturating_add(seg.records);
                continue;
            }
            /* Verify the published digest BEFORE reading: the codec accepts
             * a truncated container as a valid, silently-shortened one, so
             * without this a torn segment would read as a brain that
             * quietly lost records. */
            let pre = preloaded.remove(&seg.file);
            let t0 = std::time::Instant::now();
            let digest = match &pre {
                Some((d, _)) => d.clone(),
                None => crate::rt::brain_store::file_digest(&file),
            };
            t_digest += t0.elapsed().as_secs_f64() * 1000.0;
            let verified =
                seg.sha256.is_empty() || digest.as_deref() == Some(seg.sha256.as_str());
            /* W3.3: the counter a lazy open proves itself with. Counted
             * BEFORE the read so a segment that fails still counts (it was
             * touched). */
            scan.segments_read += 1;
            let t0 = std::time::Instant::now();
            let decode = match pre {
                Some((_, r)) => r,
                None => crate::rt::brain_store::read_segment_report(&file),
            };
            t_decode += t0.elapsed().as_secs_f64() * 1000.0;
            let (read, legacy) = match decode {
                Ok(v) => v,
                Err(_) => {
                    if readonly {
                        /* W2.3: the reader reports the loss but leaves the
                         * bytes untouched — no rename, no fsync, nothing a
                         * writable open (or repair) would have created. */
                        eprintln!(
                            "[sofuu/cma] SEGMENT DAMAGE: {} {} — a readonly open keeps it in place ({} record(s) unavailable to this reader)",
                            seg.file,
                            if seg.sha256.is_empty() || verified {
                                "cannot be read"
                            } else {
                                "failed its digest check and cannot be read"
                            },
                            seg.records
                        );
                        scan.left_in_place.push(seg.file.clone());
                        scan.dropped_versions = scan.dropped_versions.saturating_add(seg.records);
                        continue;
                    }
                    eprintln!(
                        "[sofuu/cma] SEGMENT DAMAGE: {} {} — quarantining it ({} record(s) dropped) and opening the rest",
                        seg.file,
                        if seg.sha256.is_empty() || verified {
                            "cannot be read"
                        } else {
                            "failed its digest check and cannot be read"
                        },
                        seg.records
                    );
                    match crate::rt::wal::quarantine(&file) {
                        Some(q) => {
                            eprintln!("[sofuu/cma]   torn segment preserved as {q}");
                            scan.quarantined.push(seg.file.clone());
                        }
                        None => {
                            eprintln!(
                                "[sofuu/cma]   could not quarantine {file} — leaving it in place"
                            );
                            scan.missing.push(seg.file.clone());
                        }
                    }
                    scan.dropped_versions = scan.dropped_versions.saturating_add(seg.records);
                    continue;
                }
            };
            let dropped = read.dropped;
            let recs = read.records;
            if dropped > 0 {
                scan.per_record_dropped += dropped;
                scan.dropped_versions += dropped;
            }
            /* W1.1 (+W1.8): a segment is a TRUST boundary as much as the JS
             * argument is. A NaN/Inf component — written by an older build, a
             * hostile file, or a codec bug — would poison every distance in
             * the graph (cosine of NaN is NaN, and the ordering comparisons
             * all fall back to Equal), so recall would silently misbehave
             * forever. Treat such a segment exactly like an unreadable one:
             * quarantine it, account for its records, and open the rest. */
            let t0 = std::time::Instant::now();
            let nonfinite = recs.iter().position(|r| r.vec.iter().any(|x| !x.is_finite()));
            t_nonfinite += t0.elapsed().as_secs_f64() * 1000.0;
            if let Some(at) = nonfinite {
                if readonly {
                    eprintln!(
                        "[sofuu/cma] SEGMENT DAMAGE: {} carries a non-finite vector (record {}/{}) — a readonly open keeps it in place ({} record(s) unavailable to this reader)",
                        seg.file,
                        at,
                        recs.len(),
                        seg.records
                    );
                    scan.left_in_place.push(seg.file.clone());
                    scan.dropped_versions = scan.dropped_versions.saturating_add(seg.records);
                    continue;
                }
                eprintln!(
                    "[sofuu/cma] SEGMENT DAMAGE: {} carries a non-finite vector (record {}/{}) — quarantining it ({} record(s) dropped) and opening the rest",
                    seg.file,
                    at,
                    recs.len(),
                    seg.records
                );
                match crate::rt::wal::quarantine(&file) {
                    Some(q) => {
                        eprintln!("[sofuu/cma]   poisoned segment preserved as {q}");
                        scan.quarantined.push(seg.file.clone());
                    }
                    None => {
                        eprintln!("[sofuu/cma]   could not quarantine {file} — leaving it in place");
                        scan.missing.push(seg.file.clone());
                    }
                }
                scan.dropped_versions = scan.dropped_versions.saturating_add(seg.records);
                continue;
            }
            if !verified {
                /* The bytes are a VALID segment, just not the ones the
                 * manifest describes: the writer crashed between publishing
                 * the segment and publishing the manifest. Adopt the newer
                 * bytes — dropping them would throw away the very flush that
                 * was in flight. */
                eprintln!(
                    "[sofuu/cma] SEGMENT DAMAGE: {} does not match its manifest digest but reads cleanly — the manifest was STALE (crash between segment and manifest publish); adopting the {} record(s) it carries",
                    seg.file,
                    recs.len()
                );
                scan.adopted.push(seg.file.clone());
            }
            scan.any_legacy |= legacy;
            scan.segments.push(crate::rt::brain_store::SegmentMeta {
                file: seg.file.clone(),
                records: recs.len(),
                /* A legacy (digest-less) entry stays shape-verified; an
                 * adopted one is re-pinned to the bytes we just read. */
                sha256: if seg.sha256.is_empty() {
                    String::new()
                } else {
                    digest.clone().unwrap_or_else(|| seg.sha256.clone())
                },
            });
            let t0 = std::time::Instant::now();
            for r in recs {
                by_id.insert(r.id, r);
            }
            t_byid += t0.elapsed().as_secs_f64() * 1000.0;
        }
        if prof {
            eprintln!(
                "[prof] scan: digest {t_digest:.1} decode {t_decode:.1} nonfinite {t_nonfinite:.1} by_id {t_byid:.1} ms"
            );
        }

        /* Ids must be dense: the HNSW store indexes vectors by position and
         * hydrate assigns ids by position. A dropped segment can leave a
         * gap, so survivors are renumbered (co-recall partners remapped with
         * them) instead of refusing the brain. */
        let renumbered = by_id
            .keys()
            .enumerate()
            .any(|(i, id)| *id as usize != i);
        scan.renumbered = renumbered;
        let mut remap: std::collections::HashMap<u32, u32> =
            std::collections::HashMap::with_capacity(by_id.len());
        for (i, (id, mut r)) in by_id.into_iter().enumerate() {
            if renumbered {
                remap.insert(id, i as u32);
                r.id = i as u32;
            }
            scan.recs.push(r);
        }
        if renumbered {
            eprintln!(
                "[sofuu/cma] {} record id(s) were renumbered to keep the store dense after the damage",
                scan.recs.len()
            );
            for (i, r) in scan.recs.iter_mut().enumerate() {
                if let Some(o) = r.meta.as_object_mut() {
                    if let Some(arr) = o.get("corecall_ids").and_then(|v| v.as_array()) {
                        let mapped: Vec<serde_json::Value> = arr
                            .iter()
                            .filter_map(|v| v.as_u64())
                            .filter_map(|old| remap.get(&(old as u32)).copied())
                            .map(|new| serde_json::json!(new))
                            .collect();
                        o.insert("corecall_ids".into(), serde_json::Value::Array(mapped));
                    }
                    o.insert("vector_index".into(), serde_json::json!(i));
                }
            }
        } else {
            /* Pristine path: identical to the pre-R-25 loader. */
            for (i, r) in scan.recs.iter_mut().enumerate() {
                if let Some(o) = r.meta.as_object_mut() {
                    o.insert("vector_index".into(), serde_json::json!(i));
                }
            }
        }
        scan
    }

    /// R-25: make the on-disk store describe the bytes that survived.
    ///
    /// A renumbered store is rewritten into a FRESH generation (ids must be
    /// dense, which no append can express); otherwise the surviving segment
    /// files stay and only the manifest is re-published, with digests taken
    /// from the files themselves. Both writes use the same
    /// stage → fsync → rename → fsync-dir sequence (and the intent journal)
    /// the flush path uses: a crash here leaves either the old manifest or
    /// the new one, never a half-written pair.
    ///
    /// Returns `(segments, epoch, healed)`.
    unsafe fn heal_store(
        path: &str,
        m: &crate::rt::brain_store::Manifest,
        scan: &SegScan,
        plaintext: bool,
    ) -> (Vec<crate::rt::brain_store::SegmentMeta>, u64, bool) {
        let dir = crate::rt::brain_store::segments_dir(path);
        let mut segments = scan.segments.clone();
        let mut epoch = m.epoch.max(1);
        if (scan.renumbered || scan.per_record_dropped > 0) && !scan.recs.is_empty() {
            let dim = scan.recs[0].vec.len();
            epoch += 1;
            match write_segment_chunks(&dir, epoch, 1, dim, &scan.recs, plaintext) {
                Ok(segs) => segments = segs,
                Err(_) => {
                    eprintln!(
                        "[sofuu/cma] could not write the repaired generation for {path} — the next flush will retry"
                    );
                    return (m.segments.clone(), m.epoch.max(1), false);
                }
            }
        }
        let manifest = crate::rt::brain_store::Manifest {
            schema: crate::rt::brain_store::SEGMENT_SCHEMA.to_string(),
            embedding: m.embedding.clone(),
            segments: segments.clone(),
            epoch,
            last_decay_at: m.last_decay_at,
            evicted_total: m.evicted_total,
            records: scan.recs.len() as u64,
            decay_tag: m.decay_tag,
            decay_seconds: m.decay_seconds,
            plaintext,
        };
        let tmp = format!("{path}.tmp");
        if crate::rt::brain_store::write_manifest_mode(&tmp, &manifest, plaintext).is_err() {
            let _ = std::fs::remove_file(&tmp);
            return (m.segments.clone(), m.epoch.max(1), false);
        }
        let parent = std::path::Path::new(path)
            .parent()
            .map(|d| d.to_string_lossy().to_string())
            .unwrap_or_else(|| ".".to_string());
        let mut journal = crate::rt::wal::Journal::begin(&parent);
        let recorded = journal
            .as_mut()
            .map(|j| j.record(&tmp, path))
            .unwrap_or(false);
        if !crate::rt::wal::publish(&tmp, path) {
            let _ = std::fs::remove_file(&tmp);
            return (m.segments.clone(), m.epoch.max(1), false);
        }
        if recorded {
            if let Some(j) = journal {
                j.commit();
            }
        }
        /* Superseded generations are swept only AFTER the new manifest is
         * durable (age-guarded, exactly like the flush path). */
        let keep: Vec<String> = segments.iter().map(|s| s.file.clone()).collect();
        crate::rt::brain_store::remove_orphan_segments(&dir, &keep, 600);
        eprintln!(
            "[sofuu/cma] repaired the store at {path}: {} segment(s), {} record(s) — dropped {} record version(s)",
            segments.len(),
            scan.recs.len(),
            scan.dropped_versions
        );
        (segments, epoch, true)
    }

    /// MS2.7: read every segment's METADATA only. This is the paged open's
    /// record table: each stream is digest-verified and parsed, but its
    /// tensor is left on disk. `None` means "anything not perfectly healthy
    /// — use the full loader", so damage detection, quarantine and legacy
    /// migration keep their existing single implementation.
    ///
    /// Duplicate ids are also a refusal, and that is what makes the mapped
    /// coordinates safe: a flush that updates or deletes a record appends a
    /// NEW version beside the old one, so any post-snapshot mutation leaves
    /// two segments naming the same id. The paged path then falls back to the
    /// full loader, which hydrates fresh coordinates from the segments. A
    /// paged adoption therefore only ever describes an append-only store
    /// whose snapshot rows are still current.
    unsafe fn scan_segments_meta(
        path: &str,
        m: &crate::rt::brain_store::Manifest,
        expected: usize,
    ) -> Option<SegScan> {
        let dir = crate::rt::brain_store::segments_dir(path);
        let mut by_id: std::collections::BTreeMap<u32, crate::rt::brain_store::SegRecord> =
            std::collections::BTreeMap::new();
        let mut out = SegScan::default();
        for seg in &m.segments {
            let file = format!("{dir}/{}", seg.file);
            if !std::path::Path::new(&file).exists() || seg.sha256.is_empty() {
                return None;
            }
            let digest = crate::rt::brain_store::file_digest(&file)?;
            if digest != seg.sha256 {
                return None;
            }
            let (recs, legacy) = crate::rt::brain_store::read_segment_meta_ex(&file).ok()?;
            if legacy || recs.len() != seg.records {
                return None;
            }
            for r in recs {
                if by_id.insert(r.id, r).is_some() {
                    return None;
                }
            }
            out.segments.push(crate::rt::brain_store::SegmentMeta {
                file: seg.file.clone(),
                records: seg.records,
                sha256: seg.sha256.clone(),
            });
            out.segments_read += 1;
        }
        if by_id.len() != expected
            || by_id.keys().enumerate().any(|(i, id)| *id as usize != i)
        {
            return None;
        }
        /* Same derived field the full loader writes (see the pristine path in
         * `scan_segments_opts`): the segment meta stream drops the transport
         * `id`, and `RecordJson::vector_index` is the row position — which is
         * the id here because density is a precondition of this path. */
        out.recs = by_id
            .into_values()
            .enumerate()
            .map(|(i, mut r)| {
                if let Some(o) = r.meta.as_object_mut() {
                    o.insert("vector_index".into(), serde_json::json!(i));
                }
                r
            })
            .collect();
        Some(out)
    }

    /// Load a segmented brain: every segment in manifest order, later
    /// entries overriding earlier ones by id (the append-only update log).
    ///
    /// R-25 (AUDIT-2026-10-29): a segment that fails verification no longer
    /// takes the brain with it. The maximum consistent set is loaded, the
    /// bad file is quarantined as `<file>.torn`, and the store is repaired on
    /// disk before it is handed back — so `Err` now means only "not a brain
    /// this build can read at all" (no manifest / wrong key).
    // Retained deliberately: the torn-write recovery entry; tests exercise the _opts variant.
    #[allow(dead_code)]
    unsafe fn load_segmented(
        path: &str,
        m: &crate::rt::brain_store::Manifest,
    ) -> Result<(BrainData, BrainLayout), c_int> {
        load_segmented_opts(path, m, false, m.plaintext)
    }

    /// `load_segmented`, told whether this handle may write. W2.3: in
    /// readonly mode NOTHING is repaired — no quarantine, no healed
    /// generation, no manifest re-publish — the handle opens with exactly
    /// what the bytes give it and `healed` stays false.
    unsafe fn load_segmented_opts(
        path: &str,
        m: &crate::rt::brain_store::Manifest,
        readonly: bool,
        plaintext: bool,
    ) -> Result<(BrainData, BrainLayout), c_int> {
        let dir = crate::rt::brain_store::segments_dir(path);
        let mut scan = scan_segments_opts(path, m, readonly);
        let (segments, epoch, healed) = if scan.damaged() {
            if readonly {
                /* Survivors only: the manifest still names the unreadable
                 * file, and this handle must not pretend it owns the store. */
                (scan.segments.clone(), m.epoch.max(1), false)
            } else {
                heal_store(path, m, &scan, plaintext)
            }
        } else {
            (m.segments.clone(), m.epoch.max(1), true)
        };
        if !healed {
            eprintln!(
                "[sofuu/cma] opening {path} from a DAMAGED store in memory — {}",
                if readonly {
                    "a readonly handle repairs NOTHING (reopen writable to heal it)"
                } else {
                    "the next flush rewrites it"
                }
            );
        }
        let n = scan.recs.len();
        let renumbered_n = if scan.renumbered { n } else { 0 };
        /* MOVE the records into the flat vector + metadata arrays instead of
         * borrowing them and deep-cloning each `meta` Value. That clone copied
         * 100k JSON objects — every key and every text — and was the largest
         * single cost of a 100k open (~1.0 s of a 1.37 s load, against 191 ms
         * for every other phase put together). `flat` is also pre-sized: it
         * used to grow to 25 MB by repeated reallocation. Nothing here needs
         * `scan.recs` afterwards; only its length and the renumber flag, both
         * captured above. */
        let dim_hint = scan.recs.first().map(|r| r.vec.len()).unwrap_or(0);
        let mut flat: Vec<f32> = Vec::with_capacity(n.saturating_mul(dim_hint));
        let mut metas: Vec<serde_json::Value> = Vec::with_capacity(n);
        for r in std::mem::take(&mut scan.recs) {
            flat.extend_from_slice(&r.vec);
            metas.push(r.meta);
        }
        if !scan.quarantined.is_empty() || !scan.missing.is_empty() || !scan.left_in_place.is_empty()
        {
            eprintln!(
                "[sofuu/cma] RECOVERY: {path} opens with {n} record(s); {} torn segment(s) quarantined, {} missing, {} left in place (readonly), {} record version(s) dropped (see the .torn files beside the store)",
                scan.quarantined.len(),
                scan.missing.len(),
                scan.left_in_place.len(),
                scan.dropped_versions
            );
        }
        /* The records are NOT serialised into this document: they are already
         * parsed values and hydrate takes them directly. Only the two fields
         * that live beside them stay. */
        let meta_json = serde_json::json!({
            "schema": "sofuu-cma@2",
            "embedding": m.embedding,
        })
        .to_string();
        let layout = BrainLayout {
            dir,
            segments,
            epoch,
            persisted: n,
            last_decay_at: m.last_decay_at,
            decay_tag: m.decay_tag,
            decay_seconds: m.decay_seconds,
            evicted_total: m.evicted_total,
            /* B4: a legacy-encrypted store rewrites under the machine key on
             * its next flush — the same full-rewrite path a compaction uses,
             * so the re-encryption needs no separate machinery. A store that
             * could not be healed on disk also rides that rewrite. */
            needs_compaction: scan.any_legacy || !healed,
            graph_adopted: false,
            /* W1.8: the damage this load found (and, when healed, repaired).
             * Counters come straight from SegScan — see Recovery's docs. */
            recovery: {
                let mut rec = Recovery::default();
                rec.quarantined = scan.quarantined.clone();
                rec.missing = scan.missing.clone();
                rec.adopted = scan.adopted.clone();
                rec.left_in_place = scan.left_in_place.clone();
                rec.records_dropped = scan.dropped_versions;
                rec.ids_renumbered = renumbered_n;
                rec.index_rebuilt = usize::from(scan.damaged());
                rec.repaired = usize::from(scan.damaged() && healed);
                rec.segments_read = scan.segments_read;
                rec
            },
        };
        Ok((
            BrainData {
                vecs: flat,
                n,
                dim: 0, /* filled by the caller from the manifest */
                meta: Some(meta_json),
                record_values: Some(metas),
                found_memories: n > 0,
                legacy_encryption: scan.any_legacy,
            },
            layout,
        ))
    }

    /// W3.3 (BRAIN-LAZY-OPEN): read the payloads a lazy open deferred.
    ///
    /// A normal `open()` reads the manifest only (`segments_read == 0`); the
    /// first ROW access — recall, remember, list, count, stats, decay, flush,
    /// compact, export … every one of them goes through `shell_from_this` or
    /// `brain_flush_segmented`, both of which call this — replays the exact
    /// loader an eager open used, so a lazy handle and a `verify_full` handle
    /// can never disagree about what the bytes say.
    ///
    /// Idempotent: the second call is a no-op. On failure `pending` is left
    /// in place so the next access retries (and reports) instead of silently
    /// degrading to an empty brain.
    unsafe fn materialize(shell: &mut CmaShell) -> Result<(), c_int> {
        if shell.loaded {
            return Ok(());
        }
        let Some(m) = shell.pending.clone() else {
            shell.loaded = true;
            return Ok(());
        };
        let path = shell.mind_path.clone();
        let readonly = shell.readonly;
        /* MS2.7 paged open: when this generation has a V2 graph snapshot
         * (topology + Q12 coordinates), read only the segment METADATA and
         * adopt the mapped graph. No tensor is decoded and no flat f32 table
         * is built, so a 50k brain opens without the 4.5 MB/s QTSQ decode.
         * Anything less than a perfect metadata scan falls through to the
         * full loader, so damage handling, quarantine and legacy migration
         * keep one implementation. `verify_full` always takes the full path
         * because its contract is to verify every payload byte. */
        if !shell.verify_full {
            let gp = crate::rt::brain_store::graph_path(&path, m.epoch.max(1));
            let expected = shell.layout.as_ref().map(|l| l.persisted).unwrap_or(0);
            let prof = std::env::var_os("SOFUU_PROFILE").is_some();
            let t_paged = std::time::Instant::now();
            match crate::memory::hnsw::Hnsw::load_paged(&gp) {
                Ok(snapshot)
                    if snapshot.len() == expected
                        && snapshot.dim() == shell.vec_dim
                        && snapshot.has_embedded_vectors() =>
                {
                    if let Some(scan) = scan_segments_meta(&path, &m, expected) {
                        let n = scan.recs.len();
                        let values: Vec<serde_json::Value> =
                            scan.recs.into_iter().map(|r| r.meta).collect();
                        if shell
                            .cma
                            .hydrate_from_values_paged(n, shell.vec_dim, values, snapshot)
                        {
                            if prof {
                                eprintln!(
                                    "[prof] paged open: {n} records from {} segment(s) in {:.1} ms",
                                    scan.segments_read,
                                    t_paged.elapsed().as_secs_f64() * 1000.0
                                );
                            }
                            let base = shell.layout.as_ref().expect("segmented layout");
                            let mut recovery = Recovery::default();
                            recovery.segments_read = scan.segments_read;
                            let layout = BrainLayout {
                                dir: base.dir.clone(),
                                segments: scan.segments,
                                epoch: base.epoch,
                                persisted: n,
                                last_decay_at: base.last_decay_at,
                                decay_tag: base.decay_tag,
                                decay_seconds: base.decay_seconds,
                                evicted_total: base.evicted_total,
                                needs_compaction: base.needs_compaction,
                                recovery,
                                graph_adopted: true,
                            };
                            return finish_materialize(shell, layout);
                        } else if prof {
                            eprintln!("[prof] paged open rejected: hydrate");
                        }
                    } else if prof {
                        eprintln!("[prof] paged open rejected: metadata scan");
                    }
                }
                Ok(snapshot) => {
                    if prof {
                        eprintln!(
                            "[prof] paged open rejected: shape len={} expected={} dim={}/{} embedded={}",
                            snapshot.len(),
                            expected,
                            snapshot.dim(),
                            shell.vec_dim,
                            snapshot.has_embedded_vectors()
                        );
                    }
                }
                Err(e) => {
                    if prof {
                        eprintln!("[prof] paged open rejected: {e:?}");
                    }
                }
            }
        }
        let (mut brain, mut layout) =
            load_segmented_opts(&path, &m, readonly, shell.plaintext)?;
        /* The manifest's dimension is the one the space check already
         * agreed with; `hydrate` needs it and the segment reader leaves
         * it at 0 for the caller to fill. */
        brain.dim = shell.vec_dim;
        if !brain.vecs.is_empty() && brain.n > 0 {
            let Some(meta) = brain.meta.as_deref() else {
                eprintln!("[sofuu/cma] brain file metadata unreadable — refusing the load");
                return Err(qtsq::QTSQ_ERR_FORMAT);
            };
            /* W3.1: adopt this generation's graph snapshot when there is one.
             * The topology is the expensive part of a load (one HNSW search
             * per record to rebuild), so reusing it is what makes a large
             * brain's first access cheap instead of minutes. A snapshot that
             * does not prove it matches (count/dim are checked inside) is
             * ignored and the index is rebuilt exactly as before. */
            let snapshot = match crate::rt::brain_store::graph_path(&path, layout.epoch) {
                gp => {
                    let per_record: Vec<Vec<f32>> = (0..brain.n)
                        .map(|i| brain.vecs[i * brain.dim..(i + 1) * brain.dim].to_vec())
                        .collect();
                    crate::memory::hnsw::Hnsw::load_with_vectors(&gp, per_record).ok()
                }
            };
            /* MS2.7: the same predicate `hydrate_records_inner` uses to
             * adopt. Recording it lets the first flush skip an O(store)
             * snapshot rewrite the open just paid for. */
            layout.graph_adopted = snapshot.as_ref().is_some_and(|snap| {
                snap.len() == brain.n && snap.is_hydrated() && snap.dim() == brain.dim
            });
            let hydrated = match brain.record_values {
                Some(values) => shell
                    .cma
                    .hydrate_from_values(&brain.vecs, brain.n, brain.dim, values, snapshot),
                None => shell
                    .cma
                    .hydrate_with_snapshot(&brain.vecs, brain.n, brain.dim, meta, snapshot),
            };
            if !hydrated {
                eprintln!("[sofuu/cma] brain file metadata unreadable — refusing the load");
                return Err(qtsq::QTSQ_ERR_FORMAT);
            }
        }
        finish_materialize(shell, layout)
    }

    /// The policy/replay/bookkeeping half every load path shares. Keeping it
    /// in one place is what lets the paged and full materializers disagree
    /// only about where the coordinates came from.
    fn finish_materialize(shell: &mut CmaShell, layout: BrainLayout) -> Result<(), c_int> {
        /* MS2.7: remember that the snapshot on disk describes this graph, so
         * the first flush does not rewrite it just because `open` did not
         * set the bookkeeping. A stale/absent snapshot leaves the fields at
         * zero and the existing staleness rule rewrites it. */
        if layout.graph_adopted {
            shell.graph_snapshot_epoch = layout.epoch;
            shell.graph_snapshot_records = Some(layout.persisted);
        }
        /* W5.3: inherit the decay POLICY the brain was last flushed under.
         * Without this a brain configured for exponential half-life (or a
         * TTL) reopened on the default curve and silently stopped forgetting
         * on schedule — the exact failure W5.3 names. An explicit config
         * from the caller still wins: this only fills in what the open did
         * not say, which is why it runs before the replay below (so the
         * replay uses the owner's curve, not the default one). */
        if let Some(tag) = layout.decay_tag {
            let seconds = layout.decay_seconds.unwrap_or(0.0);
            shell.cma.set_decay_params(tag, seconds);
        }
        /* B3: a segmented brain persists strengths as of the last flush and
         * replays the decay that happened while the process was down —
         * capped at 7 days, the same bound the turn-boundary tick uses.
         * In-RAM only, so a readonly handle replays it identically. */
        if layout.last_decay_at > 0 {
            let now = now_u32() as u64;
            let dt = now.saturating_sub(layout.last_decay_at);
            if dt > 0 {
                shell.cma.decay_tick(dt.min(7 * 86400) as u32);
            }
        }
        shell.segments_read = layout.recovery.segments_read;
        shell.recovery_pending = true;
        shell.pending = None;
        shell.loaded = true;
        shell.layout = Some(layout);
        Ok(())
    }

    /// W1.8 + W3.3: deliver the events a load produced. A lazy open has no
    /// ctx to report from at open time, so the access that triggered the
    /// load flushes them through here.
    unsafe fn flush_pending_recovery(ctx: *mut JSContext, shell: &mut CmaShell) {
        if !shell.recovery_pending {
            return;
        }
        shell.recovery_pending = false;
        let rec = shell
            .layout
            .as_ref()
            .map(|l| l.recovery.clone())
            .unwrap_or_default();
        let path = shell.mind_path.clone();
        let records = shell.cma.len();
        emit_recovery_events(ctx, &rec, &path, records);
    }

    /// R-25 (AUDIT-2026-10-29): the repair pass behind
    /// `rt::memory::repair(path)`. It runs the SAME scan + heal the open
    /// path runs — one implementation, so a CLI repair and a resilient open
    /// can never disagree about what "recoverable" means — and reports what
    /// it found instead of only logging it.
    pub fn repair_brain(path: &str) -> super::RepairReport {
        let mut report = super::RepairReport::default();
        unsafe {
            let manifest = match crate::rt::brain_store::read_manifest_ex(path) {
                Ok(Some((m, _))) => m,
                Ok(None) => {
                    report.message = format!(
                        "{path}: not a segmented brain (absent, legacy single-file, or a foreign file) — nothing to repair"
                    );
                    return report;
                }
                Err(rc) => {
                    report.message = format!(
                        "{path}: a container this key cannot open (rc {rc}) — the bytes are unreadable, so there is nothing to repair and the file is left untouched"
                    );
                    return report;
                }
            };
            report.found = true;
            let scan = scan_segments(path, &manifest);
            report.records = scan.recs.len();
            report.quarantined = scan.quarantined.clone();
            report.adopted = scan.adopted.clone();
            report.missing = scan.missing.clone();
            report.records_dropped = scan.dropped_versions;
            let (segments, _epoch, healed) = if scan.damaged() {
                heal_store(path, &manifest, &scan, manifest.plaintext)
            } else {
                (manifest.segments.clone(), manifest.epoch.max(1), true)
            };
            report.segments = segments.len();
            report.rewritten = scan.damaged() && healed;
            report.ok = healed;
            report.message = if !scan.damaged() {
                format!(
                    "{path}: healthy — {} segment(s), {} record(s)",
                    segments.len(),
                    scan.recs.len()
                )
            } else if healed {
                format!(
                    "{path}: repaired — {} segment(s), {} record(s) kept, {} quarantined, {} record version(s) dropped",
                    segments.len(),
                    scan.recs.len(),
                    scan.quarantined.len(),
                    scan.dropped_versions
                )
            } else {
                format!(
                    "{path}: damaged and NOT repaired on disk (see the warnings above) — opening still recovers {} record(s) in memory",
                    scan.recs.len()
                )
            };
        }
        report
    }

    /// Write `recs` as one or more bounded segments, each published
    /// atomically (tmp → fsync → rename → fsync dir).
    unsafe fn write_segment_chunks(
        dir: &str,
        epoch: u64,
        start_seq: u64,
        dim: usize,
        recs: &[crate::rt::brain_store::SegRecord],
        plaintext: bool,
    ) -> Result<Vec<crate::rt::brain_store::SegmentMeta>, c_int> {
        let mut out = Vec::new();
        for (i, chunk) in recs.chunks(crate::rt::brain_store::SEGMENT_CAP).enumerate() {
            let name = crate::rt::brain_store::segment_file(epoch, start_seq + i as u64);
            let final_path = format!("{dir}/{name}");
            let tmp = format!("{final_path}.tmp");
            let p_on = std::env::var_os("SOFUU_PROFILE").is_some();
            let p_t = std::time::Instant::now();
            crate::rt::brain_store::write_segment_mode(&tmp, dim, chunk, plaintext)?;
            let p_write = p_t.elapsed().as_secs_f64() * 1000.0;
            /* Digest the staged file (the bytes that will be renamed in). */
            let p_t = std::time::Instant::now();
            let sha256 = crate::rt::brain_store::file_digest(&tmp).unwrap_or_default();
            let p_digest = p_t.elapsed().as_secs_f64() * 1000.0;
            /* MS2.5: fsync each segment file + rename, but sync the directory
             * ONCE after the loop. The caller publishes the manifest after
             * this returns, so the commit order (segment bytes + names before
             * the manifest that references them) is unchanged. The segment's
             * own trailer already called `sync_all`, so this is a rename of
             * an already-durable inode — not a second flush of the same
             * bytes. */
            let p_t = std::time::Instant::now();
            if !crate::rt::wal::rename_durable(
                std::path::Path::new(&tmp),
                std::path::Path::new(&final_path),
            ) {
                let _ = std::fs::remove_file(&tmp);
                return Err(qtsq::QTSQ_ERR_FORMAT);
            }
            if p_on {
                eprintln!(
                    "[prof] seg: write={p_write:.1} digest={p_digest:.1} publish={:.1}",
                    p_t.elapsed().as_secs_f64() * 1000.0
                );
            }
            out.push(crate::rt::brain_store::SegmentMeta {
                file: name,
                records: chunk.len(),
                sha256,
            });
        }
        if !out.is_empty() {
            crate::rt::wal::fsync_dir(dir);
        }
        Ok(out)
    }

    /// B3.3: capacity policy. Over the cap, the WEAKEST live records are
    /// tombstoned (never pins, never entities) — oldest first among equals.
    /// Tombstoning rather than removing keeps ids stable, so a caller
    /// holding recall ids across the flush cannot be handed a wrong record;
    /// retain() physically drops them at the next turn boundary.
    unsafe fn enforce_brain_capacity(shell: &mut CmaShell, layout: &mut BrainLayout) -> usize {
        let cap = brain_max_records();
        if cap == 0 {
            return 0;
        }
        let live = shell
            .cma
            .records
            .iter()
            .filter(|r| r.tier != crate::memory::cma::TIER_FORGOTTEN)
            .count();
        if live <= cap {
            return 0;
        }
        let over = live - cap;
        let mut candidates: Vec<(u32, f32, u32)> = shell
            .cma
            .records
            .iter()
            .filter(|r| {
                r.tier != crate::memory::cma::TIER_FORGOTTEN
                    && r.role != crate::memory::cma::PIN_ROLE
                    && r.tier != crate::memory::cma::TIER_ENTITY
            })
            .map(|r| (r.id, r.strength, r.created_at))
            .collect();
        /* Weakest first; among equals the oldest (smallest created_at, with
         * 0 = unknown sorting first). */
        candidates.sort_by(|a, b| {
            a.1.partial_cmp(&b.1)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then(a.2.cmp(&b.2))
        });
        let mut evicted = 0usize;
        for (id, _, _) in candidates.into_iter().take(over) {
            if shell.cma.forget(id) {
                evicted += 1;
            }
        }
        if evicted > 0 {
            layout.evicted_total += evicted as u64;
            eprintln!(
                "[sofuu/cma] capacity: tombstoned {evicted} weak record(s) over the {cap}-record cap"
            );
        }
        evicted
    }

    /// Rewrite every live record into fresh segments (B3.4). Ids are
    /// preserved (records are written in id order, one version each), so
    /// recall and any outstanding id references stay valid.
    unsafe fn compact_segments(
        shell: &mut CmaShell,
        layout: &mut BrainLayout,
    ) -> (c_int, FlushStats) {
        let dim = shell.vec_dim;
        let recs: Vec<crate::rt::brain_store::SegRecord> = (0..shell.cma.len() as u32)
            .map(|id| seg_record(shell, id))
            .collect();
        layout.epoch += 1;
        match write_segment_chunks(&layout.dir, layout.epoch, 1, dim, &recs, shell.plaintext) {
            Ok(segs) => {
                let stats = FlushStats {
                    records_written: recs.len(),
                    segments_sealed: segs.len(),
                };
                layout.segments = segs;
                layout.persisted = recs.len();
                layout.needs_compaction = false;
                (0, stats)
            }
            Err(_) => (-1, FlushStats::default()),
        }
    }

    /// R-25: the next free segment sequence for the current generation —
    /// one past the highest the manifest lists AND one past anything the
    /// directory already holds, so a crashed writer's orphan segment is
    /// swept later instead of being silently overwritten.
    fn next_segment_seq(
        dir: &str,
        segments: &[crate::rt::brain_store::SegmentMeta],
    ) -> u64 {
        fn seq_of(name: &str) -> Option<u64> {
            let body = name.strip_prefix("seg-")?.strip_suffix(".qtsq")?;
            let (_epoch, seq) = body.split_once('-')?;
            seq.parse::<u64>().ok()
        }
        let mut max = segments
            .iter()
            .filter_map(|s| seq_of(&s.file))
            .max()
            .unwrap_or(0);
        for name in crate::rt::brain_store::list_segment_files(dir) {
            if let Some(n) = seq_of(&name) {
                max = max.max(n);
            }
        }
        max + 1
    }

    /// MS2.5: write the graph snapshot a flush deferred.
    ///
    /// Called from `close()` (and therefore from process teardown paths that
    /// close the handle), where paying the O(store) cost is fine: the flush
    /// gate measures `flush()`, and a crash between the flush and this call
    /// only costs the next open a rebuild, which is exactly the pre-snapshot
    /// behaviour. The manifest is already durable, so the snapshot can never
    /// describe a generation the manifest does not reference.
    unsafe fn write_pending_graph_snapshot(shell: &mut CmaShell) {
        if !shell.graph_snapshot_pending {
            return;
        }
        let Some(layout) = shell.layout.as_ref() else {
            return;
        };
        let epoch = layout.epoch;
        let path = shell.mind_path.clone();
        let records_now = shell.cma.len();
        let graph = crate::rt::brain_store::graph_path(&path, epoch);
        match shell.cma.index.save_to(&graph) {
            Ok(()) => {
                shell.graph_snapshot_epoch = epoch;
                shell.graph_snapshot_records = Some(records_now);
                shell.graph_snapshot_pending = false;
            }
            Err(e) => eprintln!(
                "[sofuu/cma] graph snapshot not written ({e:?}) — the next open rebuilds it"
            ),
        }
    }

    /// B3.2: append only what changed — new records plus the dirty set — to
    /// a NEW segment. Everything else on disk is untouched.
    ///
    /// R-25 (AUDIT-2026-10-29): a published segment file is IMMUTABLE. The
    /// old path rewrote the active segment in place, which left the manifest
    /// carrying a stale digest for the whole window between the segment
    /// rename and the manifest rename — a crash there produced a manifest
    /// that could never verify its own segment, and (before this audit) a
    /// brain that refused to open AT ALL: every previously flushed record
    /// gone with the one file in flight (5 of 21 SIGKILL reps on the Pi).
    /// Appending a new file instead means a crash mid-flush leaves at worst
    /// an unreferenced orphan segment for the age-guarded sweep, and the
    /// committed manifest keeps describing bytes that still exist — so a
    /// committed manifest can never reference a torn segment.
    unsafe fn append_segments(
        shell: &mut CmaShell,
        layout: &mut BrainLayout,
    ) -> (c_int, FlushStats) {
        let dim = shell.vec_dim;
        let mut ids: Vec<u32> = (layout.persisted..shell.cma.len())
            .map(|i| i as u32)
            .collect();
        for id in shell.cma.take_dirty() {
            if (id as usize) >= layout.persisted {
                continue; /* already covered as new */
            }
            ids.push(id);
        }
        ids.sort_unstable();
        ids.dedup();
        if ids.is_empty() {
            /* Nothing changed: a successful flush that wrote nothing. */
            return (0, FlushStats::default());
        }
        let p_on = std::env::var_os("SOFUU_PROFILE").is_some();
        let p_all = std::time::Instant::now();
        let fresh: Vec<crate::rt::brain_store::SegRecord> =
            ids.iter().map(|id| seg_record(shell, *id)).collect();
        let p_recs = p_all.elapsed().as_secs_f64() * 1000.0;
        let p_t = std::time::Instant::now();
        let seq = next_segment_seq(&layout.dir, &layout.segments);
        let p_seq = p_t.elapsed().as_secs_f64() * 1000.0;
        let p_t = std::time::Instant::now();
        let wrote = write_segment_chunks(&layout.dir, layout.epoch, seq, dim, &fresh, shell.plaintext);
        if p_on {
            eprintln!(
                "[prof] append: recs={p_recs:.1} seq={p_seq:.1} write={:.1}",
                p_t.elapsed().as_secs_f64() * 1000.0
            );
        }
        match wrote {
            Ok(segs) => {
                let stats = FlushStats {
                    records_written: fresh.len(),
                    segments_sealed: segs.len(),
                };
                layout.segments.extend(segs);
                (0, stats)
            }
            Err(_) => (-1, FlushStats::default()),
        }
    }

    /// B3: the canonical flush — segmented store at `<path>`.
    unsafe fn brain_flush_segmented(shell: &mut CmaShell) -> c_int {
        /* W2.2: a readonly handle holds a SHARED lock and writes nothing. */
        if shell.readonly {
            let path = shell.mind_path.clone();
            shell.note_flush_failure(
                E_LOCKED,
                format!(
                    "the brain at {path} is open readonly (shared lock) — flush refused, nothing was written"
                ),
            );
            return -1;
        }
        if shell.closed {
            let path = shell.mind_path.clone();
            shell.note_flush_failure(
                E_LOCKED,
                format!("the brain at {path} was closed — its lock is released, so this handle cannot write it"),
            );
            return -1;
        }
        let prof_t0 = std::time::Instant::now();
        /* W3.3: a LAZY handle must materialise BEFORE it rewrites anything —
         * flushing a not-yet-loaded shell would publish an empty store over
         * the real one. */
        if let Err(rc) = materialize(shell) {
            let path = shell.mind_path.clone();
            shell.note_flush_failure(
                E_CORRUPT,
                format!("the brain store at {path} could not be read (qtsq error {rc}) — flush refused"),
            );
            return -1;
        }
        /* MS2.4: a flush is a turn boundary. If tombstones crossed 15% of a
         * non-trivial store, physically drop them (and their HNSW rows)
         * before any segment is written, so RAM and the new segments agree. */
        let prof_mat = prof_t0.elapsed().as_secs_f64() * 1000.0;
        let auto_compacted = shell.cma.maybe_auto_compact();
        let prof_compact = prof_t0.elapsed().as_secs_f64() * 1000.0 - prof_mat;
        let path = shell.mind_path.clone();
        let dir = crate::rt::brain_store::segments_dir(&path);
        if std::fs::create_dir_all(&dir).is_err() {
            shell.note_flush_failure(
                E_ENOSPC,
                format!("could not create the segment directory {dir} (disk full or unwritable)"),
            );
            return -1;
        }
        let mut layout = match shell.layout.take() {
            Some(l) => l,
            None => {
                /* First segmented flush. A legacy single-file brain is
                 * preserved as a backup before the store moves on. */
                if std::path::Path::new(&path).exists() {
                    let bak = unique_sidecar(&path, "segmented.bak");
                    if std::fs::copy(&path, &bak).is_ok() {
                        eprintln!("[sofuu/cma] migrating to segmented storage (backup: {bak})");
                    } else {
                        eprintln!("[sofuu/cma] refusing to migrate: could not back up {path}");
                        shell.note_flush_failure(
                            E_ENOSPC,
                            format!("could not back {path} up before the segmented migration (disk full or unwritable)"),
                        );
                        return -1;
                    }
                }
                BrainLayout {
                    dir: dir.clone(),
                    segments: Vec::new(),
                    epoch: 1,
                    persisted: 0,
                    last_decay_at: 0,
                    decay_tag: None,
                    decay_seconds: None,
                    evicted_total: 0,
                    needs_compaction: true,
                    recovery: Recovery::default(),
                    graph_adopted: false,
                }
            }
        };
        layout.dir = dir.clone();
        if auto_compacted > 0 {
            /* Survivors were renumbered and their vectors rebuilt — only a
             * full compaction can express that in the store. */
            layout.needs_compaction = true;
        }

        /* P1 (audit 2026-10-14): writer arbitration. The manifest is the
         * only serialization point between processes. Two writers, each
         * appending their own segment and publishing their own manifest,
         * would strand the loser's records as unreferenced files — which
         * the age-guarded orphan sweep then DELETES (silent record loss).
         * The store is single-writer by contract; a manifest that moved
         * under this shell (any epoch bump, or a segment it has never
         * seen) means another live writer: refuse, keep this shell's
         * state in memory, and let the operator reopen to adopt. */
        let prof_setup = prof_t0.elapsed().as_secs_f64() * 1000.0;
        let stamp = std::fs::metadata(&path)
            .ok()
            .map(|md| (md.len(), md.modified().ok()));
        let unchanged = stamp.is_some() && stamp == shell.published_manifest_stamp;
        /* Only re-read the manifest when the file actually changed under us.
         * The tuple form evaluated `read_manifest_ex` unconditionally: a ~30 KB
         * container open+decrypt+JSON parse on every flush, measured at 5.6 ms
         * even when the stamp already proved nothing had moved. */
        if !unchanged {
            if let Ok(Some(disk)) = crate::rt::brain_store::read_manifest_ex(&path) {
                let moved = disk.0.epoch != layout.epoch
                    || disk
                        .0
                        .segments
                        .iter()
                        .any(|s| !layout.segments.iter().any(|mine| mine.file == s.file));
                shell.published_manifest_stamp = stamp;
                if moved {
                    eprintln!(
                        "[sofuu/cma] brain store at {path} moved under this process (another writer?) — \
                         flush refused to avoid dropping its records; reopen to adopt them"
                    );
                    shell.note_flush_failure(
                        E_LOCKED,
                        format!(
                            "the brain store at {path} moved under this process (another writer?) —                          flush refused to avoid dropping its records; reopen to adopt them"
                        ),
                    );
                    shell.layout = Some(layout);
                    return -1;
                }
            }
        }

        /* B4: a brain the LEGACY password opened is re-encrypted under the
         * machine key. That is a full rewrite (every segment), so it rides
         * the compaction path; the old generation stays on disk as the
         * rollback copy until the age-guarded orphan sweep, and the
         * manifest itself is preserved beside it. */
        if shell.legacy_encryption {
            let bak = unique_sidecar(&path, "legacy-key.bak");
            if std::fs::copy(&path, &bak).is_ok() {
                eprintln!(
                    "[sofuu/cma] re-encrypting a legacy-key brain under the machine key (backup: {bak})"
                );
            } else {
                eprintln!("[sofuu/cma] refusing to re-encrypt: could not back up {path}");
                shell.note_flush_failure(
                    E_ENOSPC,
                    format!("could not back {path} up before re-encrypting it (disk full or unwritable)"),
                );
                shell.layout = Some(layout);
                return -1;
            }
            layout.needs_compaction = true;
        }

        /* A structural change the incremental path cannot express (retain()
         * renumbered ids, an explicit cma.compact(), an eviction) forces a
         * full rewrite — the Cma flag is the source of truth, the layout
         * mirrors it. */
        if shell.cma.layout_dirty {
            layout.needs_compaction = true;
        }
        if enforce_brain_capacity(shell, &mut layout) > 0 {
            shell.cma.layout_dirty = true;
            layout.needs_compaction = true;
        }

        let prof_arb = prof_t0.elapsed().as_secs_f64() * 1000.0 - prof_setup;
        let live = shell.cma.len();
        let versions: usize = layout.segments.iter().map(|s| s.records).sum();
        let dead_ratio = versions > live.saturating_mul(2).saturating_add(64);
        /* R-25: append-only publishing trades segment count for crash
         * safety (a published file is never rewritten), so bound what an
         * open has to read: compact once the store carries more than twice
         * the segments a dense layout needs, plus slack for a small brain
         * that flushes every turn. */
        let minimal = live / crate::rt::brain_store::SEGMENT_CAP + 1;
        let too_many_segments = layout.segments.len() > minimal * 2 + 8;
        let p_on = std::env::var_os("SOFUU_PROFILE").is_some();
        let prof_cap = prof_t0.elapsed().as_secs_f64() * 1000.0 - prof_setup - prof_arb;
        let p_t = std::time::Instant::now();
        let (rc, stats) = if layout.needs_compaction || dead_ratio || too_many_segments {
            compact_segments(shell, &mut layout)
        } else {
            append_segments(shell, &mut layout)
        };
        if rc != 0 {
            shell.note_flush_failure(
                E_ENOSPC,
                format!(
                    "could not write the segments for {path} (codec error {rc}: disk full or an                      unwritable segment directory)"
                ),
            );
            shell.layout = Some(layout);
            return rc;
        }

        let p_write = p_t.elapsed().as_secs_f64() * 1000.0;
        let p_t = std::time::Instant::now();
        let p_build_t = std::time::Instant::now();
        layout.last_decay_at = now_u32() as u64;
        let manifest = crate::rt::brain_store::Manifest {
            schema: crate::rt::brain_store::SEGMENT_SCHEMA.to_string(),
            embedding: embedding_block(shell),
            segments: layout.segments.clone(),
            epoch: layout.epoch,
            last_decay_at: layout.last_decay_at,
            /* W5.3: the policy this flush is being written under, so a
             * reopen with a silent config inherits it instead of reverting
             * to the default curve. */
            decay_tag: Some(shell.cma.decay_params().0),
            decay_seconds: Some(shell.cma.decay_params().1),
            evicted_total: layout.evicted_total,
            /* The live row count (tombstones included) — the number a
             * fresh open's count() reports, not total_versions(). */
            records: live as u64,
            /* Pass 2.2: persist the at-rest mode so the next open (which may
             * not repeat the option) keeps writing the same way. */
            plaintext: shell.plaintext,
        };
        let tmp = format!("{path}.tmp");
        let p_stage_t = std::time::Instant::now();
        if crate::rt::brain_store::write_manifest_mode(&tmp, &manifest, shell.plaintext).is_err() {
            let _ = std::fs::remove_file(&tmp);
            shell.note_flush_failure(
                E_ENOSPC,
                format!("could not stage the manifest for {path} (disk full or unwritable)"),
            );
            shell.layout = Some(layout);
            return -1;
        }
        if p_on {
            eprintln!(
                "[prof] manifest: build={:.1} stage={:.1}",
                p_build_t.elapsed().as_secs_f64() * 1000.0 - p_stage_t.elapsed().as_secs_f64() * 1000.0,
                p_stage_t.elapsed().as_secs_f64() * 1000.0
            );
        }
        let parent = std::path::Path::new(&path)
            .parent()
            .map(|d| d.to_string_lossy().to_string())
            .unwrap_or_else(|| ".".to_string());
        /* C2/MS2.5: one journal write (not begin+record), then fsync+rename
         * and let `commit` be the single directory barrier. The durability
         * order is unchanged: the intent record and the staged bytes are
         * durable before the rename, and the rename is made durable by
         * commit(). */
        let p_pub_t = std::time::Instant::now();
        let journal = crate::rt::wal::Journal::begin_with(&parent, &tmp, &path);
        let recorded = journal.is_some();
        if crate::rt::wal::publish_no_dir_sync(
            std::path::Path::new(&tmp),
            std::path::Path::new(&path),
        ) {
            if recorded {
                if let Some(j) = journal {
                    j.commit();
                }
            } else {
                crate::rt::wal::fsync_dir(&parent);
            }
            if p_on {
                eprintln!(
                    "[prof] manifest publish: {:.1} (journal={recorded})",
                    p_pub_t.elapsed().as_secs_f64() * 1000.0
                );
            }
            shell.published_manifest_stamp = std::fs::metadata(&path)
                .ok()
                .map(|md| (md.len(), md.modified().ok()));
        } else {
            let _ = std::fs::remove_file(&tmp);
            shell.note_flush_failure(
                E_ENOSPC,
                format!("could not publish the manifest for {path} (the rename failed)"),
            );
            shell.layout = Some(layout);
            return -1;
        }

        /* W3.1: persist the graph for THIS generation, beside the segments.
         * Written after the manifest is durable, so a snapshot can never
         * describe a generation the manifest does not reference; a failure
         * here is not fatal (the load simply rebuilds).
         *
         * NOT on every flush: the snapshot is the whole graph (28.8 MB at
         * 100k records), so rewriting it for each 256-record append turns an
         * O(append) flush into O(store). It is written when the generation
         * changed (a compaction invalidates the topology anyway) or when the
         * graph has grown enough that the stale snapshot stopped being a good
         * approximation — which keeps the write count logarithmic in the
         * store's growth instead of linear in the flush count. */
        let records_now = shell.cma.len();
        let stale = match shell.graph_snapshot_records {
            None => true,
            Some(n) => layout.epoch != shell.graph_snapshot_epoch
                || n == 0
                || records_now >= n.saturating_mul(4),
        };
        let p_manifest = p_t.elapsed().as_secs_f64() * 1000.0;
        let p_t = std::time::Instant::now();
        if stale {
            if shell.graph_snapshot_records.is_none() {
                /* W3.1: the FIRST committed generation must already have a
                 * snapshot when the flush returns. Deferring this one would
                 * leave a freshly flushed store with no graph beside its
                 * segments, and a crash before close() would pay a full
                 * rebuild — the exact contract W3.1 pins. Subsequent stale
                 * snapshots are still deferred (MS2.5), where a crash only
                 * costs the next open a rebuild, never correctness. */
                let graph = crate::rt::brain_store::graph_path(&path, layout.epoch);
                match shell.cma.index.save_to(&graph) {
                    Ok(()) => {
                        shell.graph_snapshot_epoch = layout.epoch;
                        shell.graph_snapshot_records = Some(records_now);
                        shell.graph_snapshot_pending = false;
                    }
                    Err(e) => {
                        eprintln!(
                            "[sofuu/cma] graph snapshot not written ({e:?}) — the next open rebuilds it"
                        );
                        shell.graph_snapshot_pending = true;
                    }
                }
            } else {
                /* MS2.5: defer the O(store) snapshot write out of the flush
                 * and pay it when the handle is finalized/closed. The open
                 * gate drops the runtime after the last flush, so
                 * finalization is the point where the reopen needs the
                 * snapshot on disk. */
                shell.graph_snapshot_pending = true;
            }
        }

        let p_snapshot = p_t.elapsed().as_secs_f64() * 1000.0;
        let p_t = std::time::Instant::now();
        /* Sweep segments a crashed compaction left behind (age-guarded), and
         * reclaim superseded generations (W3.4), but only when the store could
         * actually hold garbage: a new epoch (compaction or re-seal) is the
         * only thing that supersedes a file, and a crash leftover is caught by
         * the periodic sweep below. Doing both sweeps on every append-only
         * flush cost two directory scans and a parse of every segment name.
         */
        shell.flushes_since_sweep = shell.flushes_since_sweep.saturating_add(1);
        let sweep = shell.last_sweep_epoch != Some(layout.epoch) || shell.flushes_since_sweep >= 64;
        let mut reclaimed = 0usize;
        if sweep {
            shell.last_sweep_epoch = Some(layout.epoch);
            shell.flushes_since_sweep = 0;
            let keep: Vec<String> = layout.segments.iter().map(|s| s.file.clone()).collect();
            crate::rt::brain_store::remove_orphan_segments(&dir, &keep, 600);
        }

        /* W3.4: reclaim SUPERSEDED generations, so the store does not grow
         * with every flush. Without this, compaction and re-sealing leave
         * each old generation on disk forever (the 600 s orphan cliff the
         * plan measured): amplification climbs without bound until someone
         * runs a manual repair.
         *
         * `keep` is every generation still reachable — the manifest's own
         * epoch plus the generation of each listed segment.
         *
         * This reclaims IMMEDIATELY (min_age 0) rather than behind the 600 s
         * orphan guard, and that is safe for a precise reason: we get here
         * holding LOCK_EX on the brain. flock is exclusive against shared
         * readers too, so no other process can be reading an old generation
         * or publishing a new one — the guard exists for the crashed-writer
         * case, which the manifest we just published has already resolved. */
        if sweep {
            let mut keep_gens: Vec<u64> = Vec::with_capacity(layout.segments.len() + 1);
            keep_gens.push(layout.epoch);
            for st in &layout.segments {
                if let Some(g) = crate::rt::brain_store::generation_of(&st.file) {
                    if !keep_gens.contains(&g) {
                        keep_gens.push(g);
                    }
                }
            }
            reclaimed = crate::rt::brain_store::reclaim_unreferenced_now(&dir, &keep_gens, 0);
        }
        if reclaimed > 0 {
            eprintln!(
                "[sofuu/cma] reclaimed {reclaimed} superseded store file(s) (W3.4)"
            );
        }

        if p_on {
            eprintln!(
                "[prof] flush: mat={prof_mat:.1} compact={prof_compact:.1} setup={prof_setup:.1} arb={prof_arb:.1} cap={prof_cap:.1} segments={p_write:.1} manifest={p_manifest:.1} snapshot={p_snapshot:.1} tail={:.1}",
                p_t.elapsed().as_secs_f64() * 1000.0
            );
        }
        shell.cma.mark_persisted();
        layout.persisted = live;
        shell.layout = Some(layout);
        /* The rewrite above used the machine key — the flag's job is done. */
        shell.legacy_encryption = false;
        /* W6.1: the numbers flush() reports. */
        shell.note_flush_success(stats);
        0
    }

    unsafe fn cma_flush(shell: &mut CmaShell) -> c_int {
        brain_flush_segmented(shell)
    }

    unsafe fn cma_remember(
        shell: &mut CmaShell,
        vec: &[f32],
        text: Option<&str>,
        role: Option<&str>,
        kv_page_id: u32,
        source: Option<&str>,
    ) -> c_int {
        let Some(text) = text else {
            return -1;
        };
        shell
            .cma
            .remember_with_source(vec, text, role.unwrap_or("unknown"), kv_page_id, source.unwrap_or(""))
    }


    /// W5.2: the same ingest path as `cma_remember`, but returning the
    /// merge/insert verdict the plan asks callers to be told about —
    /// `{ id, merged, into }`. Nothing about the write changes.
    unsafe fn cma_remember_outcome(
        shell: &mut CmaShell,
        vec: &[f32],
        text: Option<&str>,
        role: Option<&str>,
        kv_page_id: u32,
        source: Option<&str>,
    ) -> Option<crate::memory::cma::RememberOutcome> {
        let text = text?;
        Some(shell.cma.remember_with_source_outcome(
            vec,
            text,
            role.unwrap_or("unknown"),
            kv_page_id,
            source.unwrap_or(""),
        ))
    }

    /// Turn a `RememberOutcome` into the JS object W5.2 specifies. `into` is
    /// absent on an insert (not `null`-valued-but-present) so `"into" in r`
    /// is the test a caller wants.
    unsafe fn remember_outcome_value(
        ctx: *mut JSContext,
        outcome: Option<crate::memory::cma::RememberOutcome>,
    ) -> qjs::JSValue {
        let obj = qjs::sofuu_js_new_object(ctx);
        let (id, merged, into) = match outcome {
            Some(o) => (o.id, o.merged, o.into),
            None => (u32::MAX, false, None),
        };
        qjs::sofuu_js_set_property_str(
            ctx,
            obj,
            c"id".as_ptr(),
            qjs::sofuu_js_new_int32(ctx, id as i32),
        );
        qjs::sofuu_js_set_property_str(
            ctx,
            obj,
            c"merged".as_ptr(),
            qjs::sofuu_js_new_bool(ctx, merged as i32),
        );
        if let Some(into) = into {
            qjs::sofuu_js_set_property_str(
                ctx,
                obj,
                c"into".as_ptr(),
                qjs::sofuu_js_new_int32(ctx, into as i32),
            );
        }
        obj
    }

    /// recall → JSON array string (same shape ffi_exports.rs documents:
    /// [{id, distance, score, role, text, tier, strength, entity}] —
    /// `entity` is the namespace for TIER_ENTITY records (agent memory
    /// scopes), null for ordinary memories).
    unsafe fn cma_recall_json(shell: &mut CmaShell, query: &[f32], top_k: usize) -> String {
        let hits = shell.cma.recall(query, top_k);
        cma_hits_json(&hits)
    }

    /// M1.3: recall with the query-token re-rank — same JSON shape, the
    /// order (and scores) carry the rarity boost.
    unsafe fn cma_recall_text_json(
        shell: &mut CmaShell,
        query: &[f32],
        top_k: usize,
        text: &str,
    ) -> String {
        let hits = shell.cma.recall_tokens(query, top_k, text);
        cma_hits_json(&hits)
    }

    unsafe fn cma_hits_json(hits: &[crate::memory::cma::RecallHit]) -> String {
        let arr: Vec<serde_json::Value> = hits
            .iter()
            .map(|h| {
                /* AUDIT-2026-10-31 P1-5: score is a RANKING score — relevance
                 * times the engagement/recency/tier boosts, so it is neither a
                 * cosine nor bounded by 1 (an exact hit settles around 0.92 and a
                 * boosted text-mode hit has been seen at 1.242). Callers that want
                 * a threshold on a fixed scale get two calibrated numbers instead:
                 * distance (the index's own metric — 0 on an exact match, sqrt(2)
                 * between orthogonal unit vectors) and similarity = 1/(1+distance),
                 * which is 1.0 exactly on an exact match, strictly inside (0, 1],
                 * and monotone in the distance for any metric. Ordering callers
                 * keep using score. */
                let similarity = 1.0 / (1.0 + h.distance as f64);
                serde_json::json!({
                    "id": h.id,
                    "distance": h.distance,
                    "similarity": similarity,
                    "score": h.score,
                    "role": h.role,
                    "text": h.text,
                    "tier": h.tier,
                    "strength": h.strength,
                    "entity": h.entity,
                })
            })
            .collect();
        serde_json::to_string(&arr).unwrap_or_else(|_| "[]".into())
    }

    unsafe fn cma_remember_entity(
        shell: &mut CmaShell,
        vec: &[f32],
        text: Option<&str>,
        entity_name: Option<&str>,
        entity_type: Option<&str>,
    ) -> c_int {
        let (Some(text), Some(name)) = (text, entity_name) else {
            return -1;
        };
        shell
            .cma
            .remember_entity(vec, text, name, entity_type.unwrap_or("unknown"))
    }

    /* ══════════════════════════════════════════════════════════════
     * W1.7 (AUDIT-2026-10-29): coded errors on the JS memory surface.
     *
     * Every refusal this surface can produce carries `.code` from one fixed
     * set, so a host can branch on the reason instead of parsing English out
     * of a message (the C-ABI used to flatten them all to `js_exception`).
     * The thrown objects are REAL JS error instances (TypeError / RangeError
     * / Error) with `.code` added, so `instanceof` keeps working; memory_api.js
     * uses the same {ctor, code} pairing in its own `refuse()` helper.
     * ══════════════════════════════════════════════════════════════ */
    pub(crate) const E_TYPE: &str = "E_TYPE";
    pub(crate) const E_NONFINITE: &str = "E_NONFINITE";
    pub(crate) const E_DIM: &str = "E_DIM";
    pub(crate) const E_LOCKED: &str = "E_LOCKED";
    pub(crate) const E_CORRUPT: &str = "E_CORRUPT";
    pub(crate) const E_ENOSPC: &str = "E_ENOSPC";
    /// The store itself could not be opened: the directory is not there and
    /// cannot be made, or it cannot be listed, or its index cannot be read.
    /// A store that cannot be reached is not an empty store.
    pub(crate) const E_STORE: &str = "E_STORE";

    /// A CString that never silently empties: an interior NUL is escaped
    /// (the C API cannot carry one, and an empty message would be a lie).
    fn cstr_lossy(s: &str) -> CString {
        CString::new(s.replace('\0', "\\0")).unwrap_or_default()
    }

    /// The JS error class a code maps to.
    fn error_ctor_for_code(code: &str) -> &'static std::ffi::CStr {
        match code {
            E_TYPE | E_DIM => c"TypeError",
            E_NONFINITE => c"RangeError",
            _ => c"Error",
        }
    }

    /// Throw a real JS error of the mapped class carrying `.code` (and an
    /// explicit `.message`, which the plain-Error fallback would lack).
    unsafe fn throw_coded(ctx: *mut JSContext, code: &str, msg: &str) -> JSValue {
        let ctor_name = error_ctor_for_code(code);
        let global = qjs::sofuu_js_get_global_object(ctx);
        let ctor = if qjs::is_exception(global) {
            qjs::sofuu_js_exception()
        } else {
            qjs::sofuu_js_get_property_str(ctx, global, ctor_name.as_ptr())
        };
        if !qjs::is_exception(global) {
            qjs::sofuu_js_free_value(ctx, global);
        }
        let msg_c = cstr_lossy(msg);
        let msg_v = qjs::sofuu_js_new_string(ctx, msg_c.as_ptr());
        let err = if !qjs::is_exception(ctor) && qjs::JS_IsFunction(ctx, ctor) != 0 {
            let e = qjs::JS_CallConstructor(ctx, ctor, 1, &msg_v);
            if qjs::is_exception(e) {
                /* Constructing the error threw (hostile global): drop that
                 * exception and fall back — the .code still lands. */
                let exc = qjs::sofuu_js_get_exception(ctx);
                qjs::sofuu_js_free_value(ctx, exc);
                qjs::JS_NewError(ctx)
            } else {
                e
            }
        } else {
            qjs::JS_NewError(ctx)
        };
        if !qjs::is_exception(ctor) {
            qjs::sofuu_js_free_value(ctx, ctor);
        }
        if qjs::is_exception(err) {
            qjs::sofuu_js_free_value(ctx, msg_v);
            return err;
        }
        let code_v = qjs::sofuu_js_new_string(ctx, cstr_lossy(code).as_ptr());
        qjs::sofuu_js_set_property_str(ctx, err, c"code".as_ptr(), code_v);
        qjs::sofuu_js_set_property_str(
            ctx,
            err,
            c"message".as_ptr(),
            qjs::sofuu_js_new_string(ctx, msg_c.as_ptr()),
        );
        qjs::sofuu_js_free_value(ctx, msg_v);
        qjs::JS_Throw(ctx, err)
    }

    fn dim_mismatch_message(op: &str, got: usize, want: usize) -> String {
        format!(
            "memory.{op}: vector has {got} dimensions but this brain stores {want} — the \
             dimension is exact (a truncated or padded vector would silently score garbage)"
        )
    }

    /// W1.1: first non-finite element (NaN / ±Infinity), if any — ONE linear
    /// pass per vector at the boundary every ingest and query crosses.
    fn first_non_finite(v: &[f32]) -> Option<(usize, f32)> {
        v.iter()
            .enumerate()
            .find(|(_, x)| !x.is_finite())
            .map(|(i, x)| (i, *x))
    }

    fn non_finite_message(at: usize, val: f32) -> String {
        format!(
            "memory: vector element {at} is not finite ({val}) — NaN/Infinity must never reach \
             the graph or the persisted store; replace or drop the element"
        )
    }

    /// W1.8 (AUDIT-2026-10-29): deliver a damage event to
    /// `sofuu.memory.onEvent(cb)` handlers.
    ///
    /// The registry and the dispatch loop live in JS (src/js/memory_api.js
    /// installs `globalThis.__sofuu_memory_event`), so callbacks are ordinary
    /// JS values owned by the GC — the Rust side never holds a JSValue across
    /// a context teardown. A build/host without the flat API simply gets no
    /// event (the hook is absent), and a handler that throws cannot break the
    /// store: the exception is swallowed here.
    unsafe fn emit_memory_event(ctx: *mut JSContext, event: serde_json::Value) {
        let payload = cstr_lossy(&event.to_string());
        let global = qjs::sofuu_js_get_global_object(ctx);
        if qjs::is_exception(global) {
            let exc = qjs::sofuu_js_get_exception(ctx);
            qjs::sofuu_js_free_value(ctx, exc);
            return;
        }
        let hook = qjs::sofuu_js_get_property_str(ctx, global, c"__sofuu_memory_event".as_ptr());
        qjs::sofuu_js_free_value(ctx, global);
        if qjs::is_exception(hook) {
            let exc = qjs::sofuu_js_get_exception(ctx);
            qjs::sofuu_js_free_value(ctx, exc);
            return;
        }
        if qjs::JS_IsFunction(ctx, hook) != 0 {
            let arg = qjs::sofuu_js_new_string(ctx, payload.as_ptr());
            let ret = qjs::JS_Call(ctx, hook, qjs::sofuu_js_undefined(), 1, &arg);
            if qjs::is_exception(ret) {
                /* A handler throwing must never break the store. */
                let exc = qjs::sofuu_js_get_exception(ctx);
                qjs::sofuu_js_free_value(ctx, exc);
            } else {
                qjs::sofuu_js_free_value(ctx, ret);
            }
            qjs::sofuu_js_free_value(ctx, arg);
        }
        qjs::sofuu_js_free_value(ctx, hook);
    }

    /// W1.8: one event per REAL damage fact a load found (nothing invented —
    /// every field comes from the loader's own SegScan), then the rebuild.
    unsafe fn emit_recovery_events(
        ctx: *mut JSContext,
        rec: &Recovery,
        path: &str,
        records: usize,
    ) {
        for file in &rec.quarantined {
            emit_memory_event(
                ctx,
                serde_json::json!({"type": "segment_quarantined", "file": file, "path": path}),
            );
        }
        for file in &rec.missing {
            emit_memory_event(
                ctx,
                serde_json::json!({"type": "segment_missing", "file": file, "path": path}),
            );
        }
        for file in &rec.adopted {
            emit_memory_event(
                ctx,
                serde_json::json!({"type": "segment_adopted", "file": file, "path": path}),
            );
        }
        if rec.records_dropped > 0 {
            emit_memory_event(
                ctx,
                serde_json::json!({"type": "record_dropped", "count": rec.records_dropped, "path": path}),
            );
        }
        if rec.ids_renumbered > 0 {
            emit_memory_event(
                ctx,
                serde_json::json!({"type": "ids_renumbered", "count": rec.ids_renumbered, "path": path}),
            );
        }
        if rec.index_rebuilt > 0 {
            emit_memory_event(
                ctx,
                serde_json::json!({"type": "index_rebuilt", "records": records, "path": path}),
            );
        }
        if rec.repaired > 0 {
            emit_memory_event(
                ctx,
                serde_json::json!({"type": "store_repaired", "records": records, "path": path}),
            );
        }
    }

    /// The offending value's constructor name, for an E_TYPE message that
    /// names what the caller actually passed ("Float64Array", "Int32Array", …).
    unsafe fn view_ctor_name(ctx: *mut JSContext, v: JSValueConst) -> String {
        const FALLBACK: &str = "non-Float32Array value";
        let ctor = qjs::sofuu_js_get_property_str(ctx, v, c"constructor".as_ptr());
        if qjs::is_exception(ctor) {
            let exc = qjs::sofuu_js_get_exception(ctx);
            qjs::sofuu_js_free_value(ctx, exc);
            return FALLBACK.to_string();
        }
        let name = qjs::sofuu_js_get_property_str(ctx, ctor, c"name".as_ptr());
        qjs::sofuu_js_free_value(ctx, ctor);
        if qjs::is_exception(name) {
            let exc = qjs::sofuu_js_get_exception(ctx);
            qjs::sofuu_js_free_value(ctx, exc);
            return FALLBACK.to_string();
        }
        let c = qjs::sofuu_js_to_cstring(ctx, name);
        qjs::sofuu_js_free_value(ctx, name);
        if c.is_null() {
            return FALLBACK.to_string();
        }
        let s = CStr::from_ptr(c).to_string_lossy().into_owned();
        qjs::sofuu_js_free_cstring(ctx, c);
        if s.is_empty() {
            FALLBACK.to_string()
        } else {
            s
        }
    }

    /// W1.3: the bridge is the actual boundary — Float32Array only. The plain
    /// Array path stays (it is documented ergonomics: `new Float32Array(final)`
    /// callers still work), but a WRONG TypedArray is never converted.
    ///
    /// Throws (with a code) and returns None on any refusal, so every caller
    /// just returns `sofuu_js_exception()`.
    unsafe fn cma_vector(ctx: *mut JSContext, v: JSValueConst, allow_array: bool) -> Option<Vec<f32>> {
        let mut byte_length: usize = 0;
        let mut byte_offset: usize = 0;
        let ab = qjs::JS_GetTypedArrayBuffer(ctx, v, &mut byte_offset, &mut byte_length, ptr::null_mut());
        if !qjs::is_exception(ab) {
            /* It IS an ArrayBuffer view — that is NOT enough (W1.3). */
            if qjs::sofuu_qjs_is_float32_array(v) == 0 {
                qjs::sofuu_js_free_value(ctx, ab);
                let name = view_ctor_name(ctx, v);
                throw_coded(
                    ctx,
                    E_TYPE,
                    &format!(
                        "memory: expected a Float32Array but received a {name} — a {name}'s \
                         bytes cannot be re-interpreted as float32; pass a Float32Array (or a \
                         plain Array of numbers)"
                    ),
                );
                return None;
            }
            let mut ab_size: usize = 0;
            let buf = qjs::JS_GetArrayBuffer(ctx, &mut ab_size, ab);
            qjs::sofuu_js_free_value(ctx, ab);
            if !buf.is_null() {
                /* R7.P2: the window is re-derived against the buffer before
                 * the pointer escapes (bounds, lane alignment, overflow). */
                let window = match crate::rt::view_guard::check_f32_view(
                    ab_size,
                    byte_offset,
                    byte_length,
                    None,
                ) {
                    Ok(w) => w,
                    Err(e) => {
                        throw_view_refusal(ctx, e);
                        return None;
                    }
                };
                let p = buf.add(window.offset).cast::<f32>();
                if !p.is_aligned() {
                    throw_coded(ctx, E_TYPE, "memory: Float32Array backing address is not aligned");
                    return None;
                }
                if !allow_array && window.count == 0 {
                    throw_coded(ctx, E_TYPE, "memory: expected a non-empty Float32Array");
                    return None;
                }
                // SAFETY: the live array argument pins the backing store,
                // check_f32_view bounds its window, and no JS runs during
                // the copy. Callers may then coerce other JS arguments.
                let values = std::slice::from_raw_parts(p, window.count);
                if let Some((at, val)) = first_non_finite(values) {
                    throw_coded(ctx, E_NONFINITE, &non_finite_message(at, val));
                    return None;
                }
                let mut owned = Vec::new();
                if owned.try_reserve_exact(values.len()).is_err() {
                    throw_coded(ctx, E_TYPE, "memory: could not allocate the Float32Array snapshot");
                    return None;
                }
                owned.extend_from_slice(values);
                return Some(owned);
            }
            throw_coded(
                ctx,
                E_TYPE,
                "memory: the Float32Array's buffer is detached — pass a live Float32Array",
            );
            return None;
        }
        let exc = qjs::JS_GetException(ctx);
        qjs::sofuu_js_free_value(ctx, exc);

        // Plain JavaScript Array fallback: [0.1, 0.2, ...]
        if allow_array && qjs::JS_IsArray(ctx, v) == 1 {
            let len_v = qjs::sofuu_js_get_property_str(ctx, v, c"length".as_ptr());
            if qjs::is_exception(len_v) {
                return None;
            }
            let mut len32: u32 = 0;
            let rc = qjs::sofuu_js_to_uint32(ctx, &mut len32, len_v);
            qjs::sofuu_js_free_value(ctx, len_v);
            if rc != 0 {
                return None;
            }
            let mut out = Vec::new();
            if out.try_reserve_exact(len32 as usize).is_err() {
                throw_coded(ctx, E_TYPE, "memory: could not allocate the Array snapshot");
                return None;
            }
            for i in 0..len32 {
                let el = qjs::JS_GetPropertyUint32(ctx, v, i);
                let mut d: f64 = 0.0;
                if qjs::is_exception(el) {
                    return None;
                }
                let rc = qjs::JS_ToFloat64(ctx, &mut d, el);
                qjs::sofuu_js_free_value(ctx, el);
                if rc != 0 {
                    return None;
                }
                out.push(d as f32);
            }
            /* W1.1, folded into the conversion pass: `d as f32` overflows a
             * finite f64 (1e300) to +Inf, so the CHECK is on the f32. */
            if let Some((at, val)) = first_non_finite(&out) {
                throw_coded(ctx, E_NONFINITE, &non_finite_message(at, val));
                return None;
            }
            return Some(out);
        }

        /* A Float32Array whose buffer could not be fetched (detached). */
        if qjs::sofuu_qjs_is_float32_array(v) != 0 {
            throw_coded(
                ctx,
                E_TYPE,
                "memory: the Float32Array's buffer is detached — pass a live Float32Array",
            );
            return None;
        }
        let got = view_ctor_name(ctx, v);
        throw_coded(
            ctx,
            E_TYPE,
            &format!(
                "memory: expected a Float32Array or a plain Array of numbers, got a {got}"
            ),
        );
        None
    }

    /// R7.P2: a view_guard refusal as a coded memory error (`E_TYPE`).
    /// Fail-closed: the caller returns the pending exception.
    unsafe fn throw_view_refusal(ctx: *mut JSContext, e: crate::rt::view_guard::ViewError) {
        throw_coded(ctx, E_TYPE, &format!("memory: {}", e.describe()));
    }

    /// W2.2/W3.3: `!!opts[name]` for an options object. Missing, null and
    /// undefined are all "false"; a hostile getter that throws is swallowed
    /// (the flag defaults to off, which is the safe direction for BOTH flags:
    /// no readonly lock downgrade, no eager full read).
    unsafe fn js_object_flag(
        ctx: *mut JSContext,
        obj: JSValueConst,
        name: &std::ffi::CStr,
    ) -> bool {
        let v = qjs::sofuu_js_get_property_str(ctx, obj, name.as_ptr());
        if qjs::is_exception(v) {
            let exc = qjs::sofuu_js_get_exception(ctx);
            qjs::sofuu_js_free_value(ctx, exc);
            return false;
        }
        if qjs::is_undefined(v) || qjs::is_null(v) {
            qjs::sofuu_js_free_value(ctx, v);
            return false;
        }
        let rc = qjs::JS_ToBool(ctx, v);
        if rc < 0 {
            let exc = qjs::sofuu_js_get_exception(ctx);
            qjs::sofuu_js_free_value(ctx, exc);
        }
        qjs::sofuu_js_free_value(ctx, v);
        rc > 0
    }

    unsafe extern "C" fn js_cma_open(
        ctx: *mut JSContext,
        _this_val: JSValueConst,
        argc: c_int,
        argv: *const JSValueConst,
    ) -> JSValue {
        if argc < 2 {
            return throw_coded(ctx, E_TYPE, "Expected path and vector dimension");
        }
        let path = qjs::sofuu_js_to_cstring(ctx, *argv);
        let mut dim: u32 = 0;
        qjs::sofuu_js_to_uint32(ctx, &mut dim, *argv.add(1));
        // Optional 3rd arg: embedding space id ("hash-v1" |
        // "semantic-projector-v1" | "provider:model@rev" for remote).
        // Absent → inferred from the dimension (legacy behavior).
        let embed_id: Option<String> = if argc >= 3 && qjs::sofuu_js_is_string(*argv.add(2)) != 0 {
            let eptr = qjs::sofuu_js_to_cstring(ctx, *argv.add(2));
            let id = cstr_opt(eptr);
            if !eptr.is_null() {
                qjs::sofuu_js_free_cstring(ctx, eptr);
            }
            id.filter(|s| !s.is_empty())
        } else {
            None
        };
        /* W2.2/W3.3: optional 4th arg — an options object
         * `{readonly, verify_full|verifyFull}` (memory_api.js forwards the
         * object form's flags here). Anything else, or nothing, keeps the
         * pre-W2/W3 behaviour exactly.
         *
         * Pass 2.2 adds `plaintext` (aliases `directKey`/`direct_key`, the
         * wording the stabilization freeze uses): write with the zero-KDF
         * codec path. It is spelled three ways because the plan, the JS
         * docs and existing option naming each say it differently; all three
         * mean the same single flag. */
        let mut open_opts = OpenOpts::default();
        if argc >= 4 && qjs::is_object(*argv.add(3)) {
            let obj = *argv.add(3);
            open_opts.readonly = js_object_flag(ctx, obj, c"readonly");
            open_opts.verify_full = js_object_flag(ctx, obj, c"verify_full")
                || js_object_flag(ctx, obj, c"verifyFull");
            open_opts.plaintext = js_object_flag(ctx, obj, c"plaintext")
                || js_object_flag(ctx, obj, c"directKey")
                || js_object_flag(ctx, obj, c"direct_key");
        }

        let path_owned = cstr_opt(path);
        /* MEM-003/MEM-057 (AUDIT-2026-11-08): memory.open('') and
         * memory.open(<directory>) used to answer a usable-looking handle that
         * then failed at flush time, and an unreadable file reported a
         * "foreign format". Both are refusals at the entry point now. */
        if let Some(p) = path_owned.clone() {
            if p.trim().is_empty() || std::path::Path::new(&p).is_dir() {
                return throw_coded(
                    ctx,
                    "E_INVALID_PATH",
                    "memory.open: the path must name a brain file (an empty path or a directory is refused)",
                );
            }
            if let Err(e) = std::fs::File::open(&p) {
                if e.kind() == std::io::ErrorKind::PermissionDenied {
                    return throw_coded(
                        ctx,
                        "E_ACCES",
                        &format!("memory.open: {p}: permission denied (the file is not readable by this process)"),
                    );
                }
            }
        }
        let shell = match path_owned.as_deref() {
            Some(p) => cma_open_ex(p, dim as usize, embed_id.as_deref(), open_opts),
            None => Err(OpenError::Corrupt),
        };
        if !path.is_null() {
            qjs::sofuu_js_free_cstring(ctx, path);
        }
        let shell = match shell {
            Ok(s) => s,
            /* W2.1: a second writer (or a reader arriving while a writer
             * holds the brain) is a LOCKED refusal with the crate's own
             * code — not the generic corrupt-open message, which would send
             * the host looking for a damaged file that does not exist. */
            Err(OpenError::Locked) => {
                return throw_coded(
                    ctx,
                    E_LOCKED,
                    &format!(
                        "memory.open: the brain could not be locked — another handle or process holds a conflicting lock on {} (see the sofuu/cma warning for the holder's pid); nothing was opened",
                        path_owned.unwrap_or_default()
                    ),
                );
            }
            /* W1.7: an unopenable brain is E_CORRUPT (a bare InternalError
             * without a code made every failure indistinguishable). The
             * concrete reason is on stderr, where it always was. */
            Err(OpenError::Corrupt) => {
                return throw_coded(
                    ctx,
                    E_CORRUPT,
                    "memory.open: the brain could not be opened (unreadable container, wrong key, or an                  incompatible vector space — see the sofuu/cma warnings for the reason)",
                );
            }
        };
        /* W1.8 (+W3.3): report the damage this load found BEFORE the handle
         * is handed back — an EAGER (verify_full or legacy) open only. A
         * lazy open has read no payload yet, so it reports its recovery on
         * the access that triggers the load (`shell_from_this`). */
        let mut shell = shell;
        flush_pending_recovery(ctx, &mut shell);
        let obj = qjs::JS_NewObjectClass(ctx, CMA_CLASS_ID.load(Ordering::Relaxed) as c_int);
        if !qjs::is_exception(obj) {
            qjs::JS_SetOpaque(obj, Box::into_raw(Box::new(CmaCell::new(*shell))).cast());
        }
        obj
    }

    /// B1.5: read a brain file's manifest — `{ok, id, input, dimension,
    /// artifact, records}` — WITHOUT opening it. A host picks its embedder
    /// from this before `open`; the brain server used to hardcode dim 768
    /// and could therefore only ever serve hash brains.
    unsafe extern "C" fn js_memory_inspect(
        ctx: *mut JSContext,
        _this_val: JSValueConst,
        argc: c_int,
        argv: *const JSValueConst,
    ) -> JSValue {
        if argc < 1 {
            return throw_coded(ctx, E_TYPE, "Expected path");
        }
        let path = qjs::sofuu_js_to_cstring(ctx, *argv);
        let path_s = cstr_opt(path);
        if !path.is_null() {
            qjs::sofuu_js_free_cstring(ctx, path);
        }
        let Some(path_s) = path_s else {
            return throw_coded(ctx, E_TYPE, "Expected path string");
        };
        /* B3 (audit 2026-10-14): a segmented brain's MANIFEST is the true,
         * cheap answer. The legacy single-file reader below sees only a
         * metadata-only container there, and reported {dimension:0, id:""}
         * for every post-B3 brain — and the brain server picks its
         * embedder from this, so a 64-dim semantic brain got opened as
         * hash-768, was refused, and every memory route answered 503.
         * `Ok(None)` = not segmented (missing file, foreign bytes, legacy
         * single-file brain) — fall through to the legacy reader. `Err` =
         * a container we cannot open (wrong key, torn file): fail loudly,
         * never as ok:true. */
        match crate::rt::brain_store::read_manifest_ex(&path_s) {
            Err(rc) => {
                let c = CString::new(
                    serde_json::json!({ "ok": false, "error": rc }).to_string(),
                )
                .unwrap_or_default();
                return qjs::sofuu_js_new_string(ctx, c.as_ptr());
            }
            Ok(Some((m, _legacy))) => {
                let emb = &m.embedding;
                let s = |k: &str| {
                    emb.get(k)
                        .and_then(|v| v.as_str())
                        .unwrap_or("")
                        .to_string()
                };
                let records = if m.records > 0 {
                    m.records
                } else {
                    m.total_versions() as u64
                };
                let out = serde_json::json!({
                    "ok": true,
                    "id": s("id"),
                    "input": s("input"),
                    "dimension": emb.get("dimension").and_then(|v| v.as_u64()).unwrap_or(0),
                    "artifact": s("artifact"),
                    /* Append segments carry superseded VERSIONS of one
                     * record; prefer the live count the flush stamped. */
                    "records": records,
                });
                let c = CString::new(out.to_string()).unwrap_or_default();
                return qjs::sofuu_js_new_string(ctx, c.as_ptr());
            }
            Ok(None) => { /* legacy or absent — the reader below owns it */ }
        }
        let out = match cma_qtsq_load(&path_s) {
            Ok(brain) => {
                let manifest = brain.meta.as_deref().and_then(embedding_manifest);
                let (id, input, dimension, artifact) = match manifest {
                    Some(m) => (m.id, m.input, m.dimension, m.artifact),
                    None => (
                        inferred_legacy_embedding_id(brain.dim)
                            .unwrap_or("")
                            .to_string(),
                        String::new(),
                        brain.dim,
                        String::new(),
                    ),
                };
                serde_json::json!({
                    "ok": true,
                    "id": id,
                    "input": input,
                    "dimension": dimension,
                    "artifact": artifact,
                    "records": brain.n,
                })
            }
            Err(rc) => serde_json::json!({"ok": false, "error": rc}),
        };
        let c = CString::new(out.to_string()).unwrap_or_default();
        qjs::sofuu_js_new_string(ctx, c.as_ptr())
    }

    /// Mirrors the C's JS_GetOpaque2 + null check → JS_EXCEPTION.
    ///
    /// W3.3: this is also where a LAZY open's payloads are read. Every CMA
    /// instance method (recall, remember, list, count, stats, decayTick,
    /// flush, compact, export, …) resolves its shell through here, so the
    /// first row access is exactly the moment the deferred load runs — once
    /// per handle, never per query.
    unsafe fn shell_from_this<'a>(
        ctx: *mut JSContext,
        this_val: JSValueConst,
    ) -> Option<std::cell::RefMut<'a, CmaShell>> {
        // SAFETY: the JS callback's rooted this_val keeps the opaque alive
        // through the borrow. The guard refuses re-entry from JS callbacks.
        let cell = qjs::JS_GetOpaque2(ctx, this_val, CMA_CLASS_ID.load(Ordering::Relaxed))
            .cast::<CmaCell>().as_ref()?;
        let Ok(mut shell) = cell.try_borrow_mut() else {
            throw_coded(ctx, E_LOCKED, "the brain handle is already in use");
            return None;
        };
        if let Err(rc) = materialize(&mut shell) {
            throw_coded(
                ctx,
                E_CORRUPT,
                &format!(
                    "memory: the brain store at {} could not be read (qtsq error {rc}) — see the sofuu/cma warnings for the reason",
                    shell.mind_path
                ),
            );
            return None;
        }
        flush_pending_recovery(ctx, &mut shell);
        Some(shell)
    }


    /// AG-103 (AUDIT-2026-11-08, MEM-024): a closed handle is dead. Before
    /// this guard, remember() after close() returned a success id for a row
    /// that could never be flushed — the lock had already been released, so
    /// the write was silently lost and the caller was told it succeeded.
    unsafe fn closed_refusal(ctx: *mut JSContext, cma: &CmaShell) -> bool {
        if !cma.closed {
            return false;
        }
        let _ = throw_coded(
            ctx,
            E_LOCKED,
            "this brain handle is closed — reopen the brain before reading or writing",
        );
        true
    }

    unsafe extern "C" fn js_cma_remember(
        ctx: *mut JSContext,
        this_val: JSValueConst,
        argc: c_int,
        argv: *const JSValueConst,
    ) -> JSValue {
        if argc < 1 {
            return throw_coded(ctx, E_TYPE, "Expected text or (vec, text[, role, kv_page_id, source])");
        }
        let Some(mut shell) = shell_from_this(ctx, this_val) else {
            return qjs::sofuu_js_exception();
        };
        let cma = &mut *shell;
        if closed_refusal(ctx, cma) {
            return qjs::sofuu_js_exception();
        }
        /* W2.2: a readonly handle holds a SHARED lock. Buffering a write it
         * can never flush would be silent data loss, so refuse at the entry
         * point instead of at flush time. */
        if cma.readonly {
            return throw_coded(ctx, E_LOCKED, "this brain is open readonly (shared lock) — write refused");
        }

        /* MEM-022 (AUDIT-2026-11-08): the segment row format stores the text
         * length in 16 bits, so a longer payload was silently truncated on
         * disk. Refuse it, with the size, before anything is embedded.
         * Both shapes carry text: remember(text, ...) and
         * remember(vec, text, ...) — the second word is the text there. */
        for i in 0..argc.min(2) {
            let probe = *argv.add(i as usize);
            if qjs::sofuu_js_is_string(probe) == 0 {
                continue;
            }
            let cstr = qjs::sofuu_js_to_cstring(ctx, probe);
            if cstr.is_null() {
                continue;
            }
            let n = std::ffi::CStr::from_ptr(cstr).to_bytes().len();
            qjs::sofuu_js_free_cstring(ctx, cstr);
            if n > 65535 {
                return throw_coded(
                    ctx,
                    "E_RECORD_TOO_LARGE",
                    &format!("payload size {n} exceeds 65535 byte limit"),
                );
            }
        }

        // B8.1: If first argument is a string, auto-embed via local TF-IDF
        if qjs::sofuu_js_is_string(*argv) != 0 {
            let text = qjs::sofuu_js_to_cstring(ctx, *argv);
            let role = if argc >= 2 && qjs::sofuu_js_is_string(*argv.add(1)) != 0 {
                qjs::sofuu_js_to_cstring(ctx, *argv.add(1))
            } else {
                std::ptr::null_mut()
            };
            let mut page_id: u32 = 0;
            let mut source_idx: usize = 2;
            if argc >= 3 && qjs::sofuu_js_is_number(*argv.add(2)) != 0 {
                qjs::sofuu_js_to_uint32(ctx, &mut page_id, *argv.add(2));
                source_idx = 3;
            }
            let source = if (argc as usize) > source_idx && qjs::sofuu_js_is_string(*argv.add(source_idx)) != 0 {
                qjs::sofuu_js_to_cstring(ctx, *argv.add(source_idx))
            } else {
                std::ptr::null_mut()
            };

            let text_opt = cstr_opt(text);
            let role_opt = cstr_opt(role);
            let source_opt = cstr_opt(source);

            let mut emb = vec![0.0f32; cma.vec_dim];
            if let Some(ref t) = text_opt {
                crate::rt::ai::sofuu_tfidf_embed(t.as_bytes(), &mut emb, cma.vec_dim);
            }

            let outcome = cma_remember_outcome(
                cma,
                &emb,
                text_opt.as_deref(),
                role_opt.as_deref(),
                page_id,
                source_opt.as_deref(),
            );

            if !text.is_null() {
                qjs::sofuu_js_free_cstring(ctx, text);
            }
            if !role.is_null() {
                qjs::sofuu_js_free_cstring(ctx, role);
            }
            if !source.is_null() {
                qjs::sofuu_js_free_cstring(ctx, source);
            }
            cma.last_outcome = outcome;
            return qjs::sofuu_js_new_int32(ctx, outcome.map(|o| o.id as i32).unwrap_or(-1));
        }

        let Some(vec_view) = cma_vector(ctx, *argv, true) else {
            /* W1.3/W1.1/W1.7: cma_vector already threw a CODED refusal. */
            return qjs::sofuu_js_exception();
        };
        let vec_slice = vec_view.as_slice();
        if vec_slice.len() != cma.vec_dim {
            return throw_coded(
                ctx,
                E_DIM,
                &dim_mismatch_message("remember", vec_slice.len(), cma.vec_dim),
            );
        }

        /* AUDIT-2026-10-31 P2-3: the caption used to be REQUIRED, so a
         * vector-only insert (an embedding with nothing to caption — the
         * shape the findings call out as "not a function"/E_TYPE) was
         * rejected by an argument-count check that never said why. The store
         * takes an empty caption and keeps such records distinct (two
         * different vectors stored with "" stay two rows), so a missing
         * caption is stored as "" and recall returns the hit with text "".
         * A null/undefined caption means the same thing; a number is still
         * stringified the way it always was. */
        let has_text = argc >= 2
            && !qjs::is_undefined(*argv.add(1))
            && !qjs::is_null(*argv.add(1));
        let text = if has_text {
            qjs::sofuu_js_to_cstring(ctx, *argv.add(1))
        } else {
            std::ptr::null_mut()
        };
        let role = if argc >= 3 && qjs::sofuu_js_is_string(*argv.add(2)) != 0 {
            qjs::sofuu_js_to_cstring(ctx, *argv.add(2))
        } else {
            std::ptr::null_mut()
        };
        let mut page_id: u32 = 0;
        if argc >= 4 && qjs::sofuu_js_is_number(*argv.add(3)) != 0 {
            qjs::sofuu_js_to_uint32(ctx, &mut page_id, *argv.add(3));
        }
        /* B1.2 provenance: optional 5th arg = where this memory came from
         * ("chat", "agent:researcher", "pin", …). Absent → unknown. */
        let source = if argc >= 5 && qjs::sofuu_js_is_string(*argv.add(4)) != 0 {
            qjs::sofuu_js_to_cstring(ctx, *argv.add(4))
        } else {
            std::ptr::null_mut()
        };

        let caption = cstr_opt(text).unwrap_or_default();
        let outcome = cma_remember_outcome(
            cma,
            vec_slice,
            Some(caption.as_str()),
            cstr_opt(role).as_deref(),
            page_id,
            cstr_opt(source).as_deref(),
        );

        if !text.is_null() {
            qjs::sofuu_js_free_cstring(ctx, text);
        }
        if !role.is_null() {
            qjs::sofuu_js_free_cstring(ctx, role);
        }
        if !source.is_null() {
            qjs::sofuu_js_free_cstring(ctx, source);
        }
        cma.last_outcome = outcome;
        qjs::sofuu_js_new_int32(ctx, outcome.map(|o| o.id as i32).unwrap_or(-1))
    }

    /// W5.2: `cma.lastRememberOutcome()` → `{id, merged, into?}` for the
    /// most recent `remember`/`learn`/`rememberEntity`-style write on this
    /// handle. A separate method keeps `remember()`'s numeric id intact.
    unsafe extern "C" fn js_cma_last_remember_outcome(
        ctx: *mut JSContext,
        this_val: JSValueConst,
        _argc: c_int,
        _argv: *const JSValueConst,
    ) -> JSValue {
        let Some(mut shell) = shell_from_this(ctx, this_val) else {
            return qjs::sofuu_js_exception();
        };
        let cma = &mut *shell;
        remember_outcome_value(ctx, cma.last_outcome)
    }

    /// B8.1: `cma.learn(text[, role, source])` or `cma.learn(text, { role, source, pageId })`
    /// Dedicated 1-line high-level memory ingestion with automatic subword TF-IDF embedding.
    unsafe extern "C" fn js_cma_learn(
        ctx: *mut JSContext,
        this_val: JSValueConst,
        argc: c_int,
        argv: *const JSValueConst,
    ) -> JSValue {
        if argc < 1 || qjs::sofuu_js_is_string(*argv) == 0 {
            return throw_coded(ctx, E_TYPE, "Expected text (string)");
        }
        let Some(mut shell) = shell_from_this(ctx, this_val) else {
            return qjs::sofuu_js_exception();
        };
        let cma = &mut *shell;

        let text_c = qjs::sofuu_js_to_cstring(ctx, *argv);
        let text_opt = cstr_opt(text_c);

        let mut role_str = String::from("user");
        let mut source_str = String::new();
        let mut page_id: u32 = 0;

        if argc >= 2 {
            let arg1 = *argv.add(1);
            if qjs::sofuu_js_is_string(arg1) != 0 {
                let r = qjs::sofuu_js_to_cstring(ctx, arg1);
                if let Some(rs) = cstr_opt(r) {
                    role_str = rs;
                }
                if !r.is_null() {
                    qjs::sofuu_js_free_cstring(ctx, r);
                }
                if argc >= 3 && qjs::sofuu_js_is_string(*argv.add(2)) != 0 {
                    let s = qjs::sofuu_js_to_cstring(ctx, *argv.add(2));
                    if let Some(ss) = cstr_opt(s) {
                        source_str = ss;
                    }
                    if !s.is_null() {
                        qjs::sofuu_js_free_cstring(ctx, s);
                    }
                }
            } else if qjs::sofuu_js_is_object(arg1) != 0 {
                let r_val = qjs::sofuu_js_get_property_str(ctx, arg1, c"role".as_ptr());
                if qjs::sofuu_js_is_string(r_val) != 0 {
                    let r = qjs::sofuu_js_to_cstring(ctx, r_val);
                    if let Some(rs) = cstr_opt(r) {
                        role_str = rs;
                    }
                    if !r.is_null() {
                        qjs::sofuu_js_free_cstring(ctx, r);
                    }
                }
                qjs::sofuu_js_free_value(ctx, r_val);

                let s_val = qjs::sofuu_js_get_property_str(ctx, arg1, c"source".as_ptr());
                if qjs::sofuu_js_is_string(s_val) != 0 {
                    let s = qjs::sofuu_js_to_cstring(ctx, s_val);
                    if let Some(ss) = cstr_opt(s) {
                        source_str = ss;
                    }
                    if !s.is_null() {
                        qjs::sofuu_js_free_cstring(ctx, s);
                    }
                }
                qjs::sofuu_js_free_value(ctx, s_val);

                let pid_val = qjs::sofuu_js_get_property_str(ctx, arg1, c"pageId".as_ptr());
                if qjs::sofuu_js_is_number(pid_val) != 0 {
                    qjs::sofuu_js_to_uint32(ctx, &mut page_id, pid_val);
                } else {
                    let kpid_val = qjs::sofuu_js_get_property_str(ctx, arg1, c"kv_page_id".as_ptr());
                    if qjs::sofuu_js_is_number(kpid_val) != 0 {
                        qjs::sofuu_js_to_uint32(ctx, &mut page_id, kpid_val);
                    }
                    qjs::sofuu_js_free_value(ctx, kpid_val);
                }
                qjs::sofuu_js_free_value(ctx, pid_val);
            }
        }

        let mut emb = vec![0.0f32; cma.vec_dim];
        if let Some(ref t) = text_opt {
            crate::rt::ai::sofuu_tfidf_embed(t.as_bytes(), &mut emb, cma.vec_dim);
        }

        let idx = cma_remember(
            cma,
            &emb,
            text_opt.as_deref(),
            Some(&role_str),
            page_id,
            Some(&source_str),
        );

        if !text_c.is_null() {
            qjs::sofuu_js_free_cstring(ctx, text_c);
        }
        qjs::sofuu_js_new_int32(ctx, idx)
    }

    unsafe extern "C" fn js_cma_remember_entity(
        ctx: *mut JSContext,
        this_val: JSValueConst,
        argc: c_int,
        argv: *const JSValueConst,
    ) -> JSValue {
        if argc < 4 {
            return throw_coded(ctx, E_TYPE, "Expected vec, text, entityName, entityType");
        }
        let Some(mut shell) = shell_from_this(ctx, this_val) else {
            return qjs::sofuu_js_exception();
        };
        let cma = &mut *shell;
        if closed_refusal(ctx, cma) {
            return qjs::sofuu_js_exception();
        }
        /* W2.2: a readonly handle holds a SHARED lock. Buffering a write it
         * can never flush would be silent data loss, so refuse at the entry
         * point instead of at flush time. */
        if cma.readonly {
            return throw_coded(ctx, E_LOCKED, "this brain is open readonly (shared lock) — write refused");
        }


        let Some(vec_view) = cma_vector(ctx, *argv, true) else {
            return qjs::sofuu_js_exception();
        };
        let vec_slice = vec_view.as_slice();
        if vec_slice.len() != cma.vec_dim {
            return throw_coded(
                ctx,
                E_DIM,
                &dim_mismatch_message("rememberEntity", vec_slice.len(), cma.vec_dim),
            );
        }

        let text = qjs::sofuu_js_to_cstring(ctx, *argv.add(1));
        let entity_name = qjs::sofuu_js_to_cstring(ctx, *argv.add(2));
        let entity_type = qjs::sofuu_js_to_cstring(ctx, *argv.add(3));

        let idx = cma_remember_entity(
            cma,
            vec_slice,
            cstr_opt(text).as_deref(),
            cstr_opt(entity_name).as_deref(),
            cstr_opt(entity_type).as_deref(),
        );

        if !text.is_null() {
            qjs::sofuu_js_free_cstring(ctx, text);
        }
        if !entity_name.is_null() {
            qjs::sofuu_js_free_cstring(ctx, entity_name);
        }
        if !entity_type.is_null() {
            qjs::sofuu_js_free_cstring(ctx, entity_type);
        }
        qjs::sofuu_js_new_int32(ctx, idx)
    }

    unsafe extern "C" fn js_cma_recall(
        ctx: *mut JSContext,
        this_val: JSValueConst,
        argc: c_int,
        argv: *const JSValueConst,
    ) -> JSValue {
        if argc < 1 {
            return throw_coded(ctx, E_TYPE, "Expected queryText or (queryVec, topK[, text])");
        }
        let Some(mut shell) = shell_from_this(ctx, this_val) else {
            return qjs::sofuu_js_exception();
        };
        let cma = &mut *shell;
        if closed_refusal(ctx, cma) {
            return qjs::sofuu_js_exception();
        }

        /* MEM-020 (AUDIT-2026-11-08): recall also accepts the documented
         * options object, recall({query|text, topK|k, diversity}), so the
         * native handle and the memory_api wrapper agree on one shape. */
        let mut obj_query: Option<String> = None;
        let mut obj_top_k: Option<u32> = None;
        let mut obj_diversity_off = false;
        if qjs::is_object(*argv) {
            for key in [c"query", c"text"] {
                if obj_query.is_some() {
                    break;
                }
                let v = qjs::sofuu_js_get_property_str(ctx, *argv, key.as_ptr());
                if qjs::sofuu_js_is_string(v) != 0 {
                    let cptr = qjs::sofuu_js_to_cstring(ctx, v);
                    obj_query = cstr_opt(cptr);
                    if !cptr.is_null() {
                        qjs::sofuu_js_free_cstring(ctx, cptr);
                    }
                }
                qjs::sofuu_js_free_value(ctx, v);
            }
            for key in [c"topK", c"top_k", c"k"] {
                if obj_top_k.is_some() {
                    break;
                }
                let v = qjs::sofuu_js_get_property_str(ctx, *argv, key.as_ptr());
                if qjs::sofuu_js_is_number(v) != 0 {
                    let mut n: u32 = 0;
                    qjs::sofuu_js_to_uint32(ctx, &mut n, v);
                    obj_top_k = Some(n);
                }
                qjs::sofuu_js_free_value(ctx, v);
            }
            let d = qjs::sofuu_js_get_property_str(ctx, *argv, c"diversity".as_ptr());
            obj_diversity_off = qjs::is_bool(d) && qjs::JS_ToBool(ctx, d) == 0;
            qjs::sofuu_js_free_value(ctx, d);
        }

        // B8.2: If first argument is a string, auto-embed query text + token re-rank
        if let Some(query) = obj_query.or_else(|| {
            if qjs::sofuu_js_is_string(*argv) != 0 {
                let text_c = qjs::sofuu_js_to_cstring(ctx, *argv);
                let s = cstr_opt(text_c);
                if !text_c.is_null() {
                    qjs::sofuu_js_free_cstring(ctx, text_c);
                }
                s
            } else {
                None
            }
        }) {
            let text = query;
            let mut top_k: u32 = obj_top_k.unwrap_or(5);
            if argc >= 2 && qjs::sofuu_js_is_number(*argv.add(1)) != 0 {
                qjs::sofuu_js_to_uint32(ctx, &mut top_k, *argv.add(1));
            }
            if top_k > 1024 {
                top_k = 1024;
            }
            let mut query_vec = vec![0.0f32; cma.vec_dim];
            crate::rt::ai::sofuu_tfidf_embed(text.as_bytes(), &mut query_vec, cma.vec_dim);

            /* MEM-020 (AUDIT-2026-11-08): the third argument may ask for a
             * strictly monotone ranking. The diversity floor is store state,
             * so it is saved and restored around THIS call only. */
            let saved_floor = cma.cma.diversity_floor;
            let mut floor_off = obj_diversity_off;
            if argc >= 3 && !floor_off {
                let opt = *argv.add(2);
                let off = if qjs::is_bool(opt) {
                    qjs::JS_ToBool(ctx, opt) == 0
                } else if qjs::is_object(opt) {
                    let d = qjs::sofuu_js_get_property_str(ctx, opt, c"diversity".as_ptr());
                    let is_off = qjs::is_bool(d) && qjs::JS_ToBool(ctx, d) == 0;
                    qjs::sofuu_js_free_value(ctx, d);
                    is_off
                } else {
                    false
                };
                if off {
                    floor_off = true;
                }
            }
            if floor_off {
                cma.cma.set_diversity_floor(None);
            }

            let json = cma_recall_text_json(cma, &query_vec, top_k as usize, &text);
            let cj = CString::new(json).unwrap_or_default();
            let mut arr = qjs::JS_ParseJSON(ctx, cj.as_ptr(), cj.as_bytes().len(), c"<cma-recall>".as_ptr());
            if qjs::is_exception(arr) {
                qjs::sofuu_js_get_exception(ctx);
                arr = qjs::JS_NewArray(ctx);
            }
            if floor_off {
                cma.cma.set_diversity_floor(saved_floor);
            }
            return arr;
        }

        if argc < 2 {
            return throw_coded(ctx, E_TYPE, "Expected queryVec and topK");
        }

        let Some(vec_view) = cma_vector(ctx, *argv, true) else {
            return qjs::sofuu_js_exception();
        };
        let vec_slice = vec_view.as_slice();
        /* W6.5 (AUDIT-2026-10-29): EXACT dimension. `<` silently truncated a
         * longer query (`&vec_slice[..cma.vec_dim]` below) — a 1024d query on
         * a 768d brain scored 768 of its 1024 dimensions and returned a hit
         * with no error. A short query was a codeless TypeError. Both are
         * E_DIM now, and neither can reach the scorer. */
        if vec_slice.len() != cma.vec_dim {
            return throw_coded(
                ctx,
                E_DIM,
                &dim_mismatch_message("recall", vec_slice.len(), cma.vec_dim),
            );
        }

        let mut top_k: u32 = 0;
        qjs::sofuu_js_to_uint32(ctx, &mut top_k, *argv.add(1));
        /* Clamp: an unbounded top_k would size the HNSW candidate heap
         * (ef = top_k*3) and OOM on a hostile/accidental huge value. */
        if top_k > 1024 {
            top_k = 1024;
        }

        let json = if argc >= 3 && qjs::sofuu_js_is_string(*argv.add(2)) != 0 {
            /* M1.3: optional query text — recall WITH the token re-rank. */
            let text = qjs::sofuu_js_to_cstring(ctx, *argv.add(2));
            if text.is_null() {
                return qjs::sofuu_js_exception();
            }
            // SAFETY: the non-null QuickJS string is live across recall,
            // and is released in the context that allocated it.
            let query_text = std::ffi::CStr::from_ptr(text).to_string_lossy();
            let result = cma_recall_text_json(cma, vec_slice, top_k as usize, &query_text);
            qjs::sofuu_js_free_cstring(ctx, text);
            result
        } else {
            cma_recall_json(cma, vec_slice, top_k as usize)
        };
        let cj = CString::new(json).unwrap_or_default();
        let mut arr = qjs::JS_ParseJSON(ctx, cj.as_ptr(), cj.as_bytes().len(), c"<cma-recall>".as_ptr());
        if qjs::is_exception(arr) {
            qjs::sofuu_js_get_exception(ctx);
            arr = qjs::JS_NewArray(ctx);
        }
        arr
    }

    /// B8.2: `cma.search(queryText[, topK])`
    /// Dedicated 1-line high-level semantic recall with automatic subword TF-IDF embedding + BM25 re-ranking.
    unsafe extern "C" fn js_cma_search(
        ctx: *mut JSContext,
        this_val: JSValueConst,
        argc: c_int,
        argv: *const JSValueConst,
    ) -> JSValue {
        if argc < 1 || qjs::sofuu_js_is_string(*argv) == 0 {
            return throw_coded(ctx, E_TYPE, "Expected queryText (string)");
        }
        let Some(mut shell) = shell_from_this(ctx, this_val) else {
            return qjs::sofuu_js_exception();
        };
        let cma = &mut *shell;

        let text_c = qjs::sofuu_js_to_cstring(ctx, *argv);
        let text = if !text_c.is_null() {
            let s = std::ffi::CStr::from_ptr(text_c).to_string_lossy().into_owned();
            qjs::sofuu_js_free_cstring(ctx, text_c);
            s
        } else {
            String::new()
        };

        let mut top_k: u32 = 5;
        if argc >= 2 && qjs::sofuu_js_is_number(*argv.add(1)) != 0 {
            qjs::sofuu_js_to_uint32(ctx, &mut top_k, *argv.add(1));
        }
        if top_k > 1024 {
            top_k = 1024;
        }

        let mut query_vec = vec![0.0f32; cma.vec_dim];
        crate::rt::ai::sofuu_tfidf_embed(text.as_bytes(), &mut query_vec, cma.vec_dim);

        let json = cma_recall_text_json(cma, &query_vec, top_k as usize, &text);
        let cj = CString::new(json).unwrap_or_default();
        let mut arr = qjs::JS_ParseJSON(ctx, cj.as_ptr(), cj.as_bytes().len(), c"<cma-search>".as_ptr());
        if qjs::is_exception(arr) {
            qjs::sofuu_js_get_exception(ctx);
            arr = qjs::JS_NewArray(ctx);
        }
        arr
    }

    unsafe extern "C" fn js_cma_kv_hints(
        ctx: *mut JSContext,
        this_val: JSValueConst,
        argc: c_int,
        argv: *const JSValueConst,
    ) -> JSValue {
        if argc < 2 {
            return throw_coded(ctx, E_TYPE, "Expected queryVec and n_hints");
        }
        let Some(mut shell) = shell_from_this(ctx, this_val) else {
            return qjs::sofuu_js_exception();
        };
        let cma = &mut *shell;

        let Some(vec_view) = cma_vector(ctx, *argv, true) else {
            return qjs::sofuu_js_exception();
        };
        let vec_slice = vec_view.as_slice();
        /* Exact dimension, same rule as recall (a long vector used to be
         * silently truncated, a short one was a codeless TypeError). */
        if vec_slice.len() != cma.vec_dim {
            return throw_coded(
                ctx,
                E_DIM,
                &dim_mismatch_message("kvHints", vec_slice.len(), cma.vec_dim),
            );
        }

        let mut n_hints: u32 = 0;
        qjs::sofuu_js_to_uint32(ctx, &mut n_hints, *argv.add(1));
        if n_hints > 1024 {
            n_hints = 1024;
        }

        let ids = cma.cma.kv_hints(&vec_slice[..cma.vec_dim], n_hints as usize);
        let arr = qjs::JS_NewArray(ctx);
        for (i, id) in ids.iter().enumerate() {
            qjs::JS_SetPropertyUint32(ctx, arr, i as u32, qjs::sofuu_js_new_uint32(ctx, *id));
        }
        arr
    }

    unsafe extern "C" fn js_cma_mark_positive(
        ctx: *mut JSContext,
        this_val: JSValueConst,
        argc: c_int,
        argv: *const JSValueConst,
    ) -> JSValue {
        if argc < 1 {
            return throw_coded(ctx, E_TYPE, "Expected id or Array of ids");
        }
        let Some(mut shell) = shell_from_this(ctx, this_val) else {
            return qjs::sofuu_js_exception();
        };
        let cma = &mut *shell;
        let mut ids: Vec<u32> = Vec::new();
        if qjs::JS_IsArray(ctx, *argv) != 0 {
            let len_val = qjs::sofuu_js_get_property_str(ctx, *argv, c"length".as_ptr());
            let mut len: u32 = 0;
            qjs::sofuu_js_to_uint32(ctx, &mut len, len_val);
            qjs::sofuu_js_free_value(ctx, len_val);

            ids.reserve(len as usize);
            for i in 0..len {
                let id_val = qjs::JS_GetPropertyUint32(ctx, *argv, i);
                let mut id: u32 = 0;
                qjs::sofuu_js_to_uint32(ctx, &mut id, id_val);
                qjs::sofuu_js_free_value(ctx, id_val);
                ids.push(id);
            }
        } else if qjs::sofuu_js_is_number(*argv) != 0 {
            let mut id: u32 = 0;
            qjs::sofuu_js_to_uint32(ctx, &mut id, *argv);
            ids.push(id);
        } else {
            return throw_coded(ctx, E_TYPE, "Argument must be an id (number) or Array of ids");
        }
        let marked = cma.cma.mark_positive(&ids);
        qjs::sofuu_js_new_uint32(ctx, marked)
    }

    unsafe extern "C" fn js_cma_decay_tick(
        ctx: *mut JSContext,
        this_val: JSValueConst,
        argc: c_int,
        argv: *const JSValueConst,
    ) -> JSValue {
        if argc < 1 {
            return throw_coded(ctx, E_TYPE, "Expected dt_seconds");
        }
        let Some(mut shell) = shell_from_this(ctx, this_val) else {
            return qjs::sofuu_js_exception();
        };
        let cma = &mut *shell;
        /* W2.2: a readonly handle holds a SHARED lock. Buffering a write it
         * can never flush would be silent data loss, so refuse at the entry
         * point instead of at flush time. */
        if cma.readonly {
            return throw_coded(ctx, E_LOCKED, "this brain is open readonly (shared lock) — write refused");
        }

        // P3 (AUDIT-2026-09-07): parse via float64, not ToUint32 — ToUint32
        // wraps negatives (ToUint32(-1) = 4294967295 "seconds" ≈ 136 years),
        // turning a caller bug into an instant permanent erase of every weak
        // record. Negative / non-finite dt is a no-op; huge positive dt
        // clamps to u32::MAX (full decay) instead of wrapping.
        let mut dt_f: f64 = 0.0;
        // SAFETY: argv[0] is a valid JSValueConst; JS_ToFloat64 writes dt_f
        // on success (non-numeric input throws and leaves dt_f at 0).
        unsafe { qjs::JS_ToFloat64(ctx, &mut dt_f, *argv) };
        let dt = if dt_f.is_finite() && dt_f > 0.0 {
            dt_f.min(u32::MAX as f64) as u32
        } else {
            0
        };
        cma.cma.decay_tick(dt);
        qjs::sofuu_js_undefined()
    }

    /// M3 (PLAN-MEMORY-TOKENS): physical prune of dead records. Returns the
    /// number dropped. Turn-boundary contract documented on Cma::retain.
    unsafe extern "C" fn js_cma_retain(
        ctx: *mut JSContext,
        this_val: JSValueConst,
        _argc: c_int,
        _argv: *const JSValueConst,
    ) -> JSValue {
        let Some(mut shell) = shell_from_this(ctx, this_val) else {
            return qjs::sofuu_js_exception();
        };
        let cma = &mut *shell;
        /* W2.2: a readonly handle holds a SHARED lock. Buffering a write it
         * can never flush would be silent data loss, so refuse at the entry
         * point instead of at flush time. */
        if cma.readonly {
            return throw_coded(ctx, E_LOCKED, "this brain is open readonly (shared lock) — write refused");
        }

        let dropped = cma.cma.retain();
        qjs::sofuu_js_new_uint32(ctx, dropped as u32)
    }

    /// B1.1 read-out: `cma.list({tier?, role?, entity?, minStrength?,
    /// offset?, limit?})` → JSON `{total, offset, limit, records:[…]}`.
    /// The same shape every surface (chat browser, brain server, C ABI)
    /// renders — one contract, four callers.
    unsafe extern "C" fn js_cma_list(
        ctx: *mut JSContext,
        this_val: JSValueConst,
        argc: c_int,
        argv: *const JSValueConst,
    ) -> JSValue {
        let Some(mut shell) = shell_from_this(ctx, this_val) else {
            return qjs::sofuu_js_exception();
        };
        let cma = &mut *shell;
        let mut filter = crate::memory::cma::ListFilter::default();
        if argc >= 1 && qjs::is_object(*argv) {
            let opts = *argv;

            let v = qjs::sofuu_js_get_property_str(ctx, opts, c"tier".as_ptr());
            if qjs::sofuu_js_is_number(v) != 0 {
                let mut t: u32 = 0;
                qjs::sofuu_js_to_uint32(ctx, &mut t, v);
                filter.tier = Some(t.min(u8::MAX as u32) as u8);
            }
            qjs::sofuu_js_free_value(ctx, v);

            let v = qjs::sofuu_js_get_property_str(ctx, opts, c"role".as_ptr());
            if qjs::sofuu_js_is_string(v) != 0 {
                let s = qjs::sofuu_js_to_cstring(ctx, v);
                filter.role = cstr_opt(s);
                if !s.is_null() {
                    qjs::sofuu_js_free_cstring(ctx, s);
                }
            }
            qjs::sofuu_js_free_value(ctx, v);

            let v = qjs::sofuu_js_get_property_str(ctx, opts, c"entity".as_ptr());
            if qjs::sofuu_js_is_string(v) != 0 {
                let s = qjs::sofuu_js_to_cstring(ctx, v);
                filter.entity = cstr_opt(s);
                if !s.is_null() {
                    qjs::sofuu_js_free_cstring(ctx, s);
                }
            }
            qjs::sofuu_js_free_value(ctx, v);

            let v = qjs::sofuu_js_get_property_str(ctx, opts, c"text".as_ptr());
            if qjs::sofuu_js_is_string(v) != 0 {
                let s = qjs::sofuu_js_to_cstring(ctx, v);
                filter.text = cstr_opt(s);
                if !s.is_null() {
                    qjs::sofuu_js_free_cstring(ctx, s);
                }
            }
            qjs::sofuu_js_free_value(ctx, v);

            let v = qjs::sofuu_js_get_property_str(ctx, opts, c"minStrength".as_ptr());
            if qjs::sofuu_js_is_number(v) != 0 {
                let mut m: f64 = 0.0;
                qjs::JS_ToFloat64(ctx, &mut m, v);
                filter.min_strength = Some(m as f32);
            }
            qjs::sofuu_js_free_value(ctx, v);

            let v = qjs::sofuu_js_get_property_str(ctx, opts, c"offset".as_ptr());
            if qjs::sofuu_js_is_number(v) != 0 {
                let mut o: u32 = 0;
                qjs::sofuu_js_to_uint32(ctx, &mut o, v);
                filter.offset = o as usize;
            }
            qjs::sofuu_js_free_value(ctx, v);

            let v = qjs::sofuu_js_get_property_str(ctx, opts, c"limit".as_ptr());
            if qjs::sofuu_js_is_number(v) != 0 {
                let mut l: u32 = 0;
                qjs::sofuu_js_to_uint32(ctx, &mut l, v);
                /* Clamp: an unbounded page would serialize the whole brain
                 * into one JSON string (an accidental 100 MB reply). */
                filter.limit = (l as usize).min(10_000);
            }
            qjs::sofuu_js_free_value(ctx, v);
        }
        let json = cma.cma.list_json(&filter);
        let c = CString::new(json).unwrap_or_default();
        qjs::sofuu_js_new_string(ctx, c.as_ptr())
    }

    /// B2.2: `cma.importRecords(vecsFloat32, recordsJson)` → JSON
    /// `{added, merged, skipped}`. `vecs` must already be in THIS store's
    /// space (the caller re-embeds when a card came from another space).
    ///
    /// W6.3 — the serialization contract, stated once: `recordsJson` is a JSON
    /// OBJECT of the form `{"records":[...]}`, one record object per vector,
    /// which is what `Cma::import_records` reads (`root["records"]`). A bare
    /// JSON array matches nothing there and used to answer
    /// `{added:0,merged:0,skipped:0}` — a silent no-op the flat JS bridge hit
    /// on every call. The shape is now asserted before the import, so a
    /// mismatch is a TypeError instead of an empty success.
    unsafe extern "C" fn js_cma_import(
        ctx: *mut JSContext,
        this_val: JSValueConst,
        argc: c_int,
        argv: *const JSValueConst,
    ) -> JSValue {
        if argc < 2 {
            return throw_coded(ctx, E_TYPE, "Expected vecs(Float32Array) and recordsJson");
        }
        let Some(mut shell) = shell_from_this(ctx, this_val) else {
            return qjs::sofuu_js_exception();
        };
        let cma = &mut *shell;
        /* W2.2: a readonly handle holds a SHARED lock. Buffering a write it
         * can never flush would be silent data loss, so refuse at the entry
         * point instead of at flush time. */
        if cma.readonly {
            return throw_coded(ctx, E_LOCKED, "this brain is open readonly (shared lock) — write refused");
        }

        let Some(vec_view) = cma_vector(ctx, *argv, true) else {
            return qjs::sofuu_js_exception();
        };
        let vec_slice = vec_view.as_slice();
        let json = qjs::sofuu_js_to_cstring(ctx, *argv.add(1));
        let json_s = cstr_opt(json);
        if !json.is_null() {
            qjs::sofuu_js_free_cstring(ctx, json);
        }
        let Some(json_s) = json_s else {
            return throw_coded(ctx, E_TYPE, "Argument 2 must be a JSON string");
        };
        /* W6.3: refuse the wrong envelope loudly (see the contract above). */
        if !serde_json::from_str::<serde_json::Value>(&json_s)
            .ok()
            .and_then(|v| v.get("records").map(|r| r.is_array()))
            .unwrap_or(false)
        {
            return throw_coded(ctx, E_TYPE, "Argument 2 must be JSON of the form {\"records\":[...]}");
        }
        let dim = cma.vec_dim;
        /* The vecs buffer is records*stride — a partial trailing vector used
         * to be dropped by integer division. Refuse it instead. */
        if dim == 0 || vec_slice.len() % dim != 0 {
            return throw_coded(
                ctx,
                E_DIM,
                &format!(
                    "memory.importRecords: vecs has {} float(s), which is not a whole number of                      {dim}-dimensional records",
                    vec_slice.len()
                ),
            );
        }
        let n = vec_slice.len() / dim;
        let stats = cma.cma.import_records(
            vec_slice,
            n,
            dim,
            &json_s,
        );
        let out = serde_json::json!({
            "added": stats.added,
            "merged": stats.merged,
            "skipped": stats.skipped,
        });
        let c = CString::new(out.to_string()).unwrap_or_default();
        qjs::sofuu_js_new_string(ctx, c.as_ptr())
    }

    /// B3.5 (ROADMAP-BRAIN-CMA): `cma.retainAgainst(canonical)` — keep only
    /// records whose text appears in `canonical`'s live set, renumbering
    /// survivors exactly like `retain()`. The SEM2 sibling channel is a
    /// DERIVED index over the canonical store, so its lifecycle follows the
    /// canonical one instead of decaying on its own: this ends the double
    /// decay and the drift where one channel kept a memory the other had
    /// pruned. Returns the number of records removed.
    unsafe extern "C" fn js_cma_retain_against(
        ctx: *mut JSContext,
        this_val: JSValueConst,
        argc: c_int,
        argv: *const JSValueConst,
    ) -> JSValue {
        if argc < 1 {
            return throw_coded(ctx, E_TYPE, "Expected the canonical sofuu.memory handle");
        }
        let Some(mut this_shell) = shell_from_this(ctx, this_val) else {
            return qjs::sofuu_js_exception();
        };
        let other = qjs::JS_GetOpaque2(ctx, *argv, CMA_CLASS_ID.load(Ordering::Relaxed))
            .cast::<CmaCell>();
        let Some(other) = other.as_ref() else {
            return throw_coded(ctx, E_TYPE, "Argument 1 must be a sofuu.memory handle");
        };
        if std::ptr::eq(other.as_ptr(), &*this_shell) {
            return qjs::sofuu_js_new_int32(ctx, 0);
        }
        // SAFETY: argv keeps the peer object alive and the RefCell disallows
        // reading it while a re-entrant native call holds its mutable borrow.
        let Ok(other_shell) = other.try_borrow() else {
            return throw_coded(ctx, E_LOCKED, "the peer brain handle is already in use");
        };
        let keep: std::collections::HashSet<&str> = other_shell
            .cma
            .records
            .iter()
            .filter(|r| r.tier != crate::memory::cma::TIER_FORGOTTEN)
            .map(|r| r.text.as_str())
            .collect();
        let dropped = this_shell.cma.retain_matching(&keep);
        qjs::sofuu_js_new_int32(ctx, dropped as i32)
    }

    /// B3: `cma.stats()` → JSON diagnostics for the store — records,
    /// segments, versions on disk, bytes, evictions, decay stamp. The
    /// capacity policy reports here instead of silently shrinking a brain.
    /// B6.1: `cma.rememberWorking(vec, text, role, kvPageId, source)` →
    /// working id (high bit set). Session-scoped: recallable immediately,
    /// never serialized, gone on reload unless promoted.
    unsafe extern "C" fn js_cma_remember_working(
        ctx: *mut JSContext,
        this_val: JSValueConst,
        argc: c_int,
        argv: *const JSValueConst,
    ) -> JSValue {
        if argc < 2 {
            return throw_coded(ctx, E_TYPE, "Expected vec and text[, role, kv_page_id, source]");
        }
        let Some(mut shell) = shell_from_this(ctx, this_val) else {
            return qjs::sofuu_js_exception();
        };
        let cma = &mut *shell;
        if closed_refusal(ctx, cma) {
            return qjs::sofuu_js_exception();
        }
        /* W2.2: a readonly handle holds a SHARED lock. Buffering a write it
         * can never flush would be silent data loss, so refuse at the entry
         * point instead of at flush time. */
        if cma.readonly {
            return throw_coded(ctx, E_LOCKED, "this brain is open readonly (shared lock) — write refused");
        }

        let Some(vec_view) = cma_vector(ctx, *argv, true) else {
            return qjs::sofuu_js_exception();
        };
        let vec_slice = vec_view.as_slice();
        if vec_slice.len() != cma.vec_dim {
            return throw_coded(
                ctx,
                E_DIM,
                &dim_mismatch_message("rememberWorking", vec_slice.len(), cma.vec_dim),
            );
        }
        let text = qjs::sofuu_js_to_cstring(ctx, *argv.add(1));
        let role = if argc >= 3 && qjs::sofuu_js_is_string(*argv.add(2)) != 0 {
            qjs::sofuu_js_to_cstring(ctx, *argv.add(2))
        } else {
            std::ptr::null_mut()
        };
        let mut page_id: u32 = 0;
        if argc >= 4 && qjs::sofuu_js_is_number(*argv.add(3)) != 0 {
            qjs::sofuu_js_to_uint32(ctx, &mut page_id, *argv.add(3));
        }
        let source = if argc >= 5 && qjs::sofuu_js_is_string(*argv.add(4)) != 0 {
            qjs::sofuu_js_to_cstring(ctx, *argv.add(4))
        } else {
            std::ptr::null_mut()
        };
        let id = cma.cma.remember_working(
            vec_slice,
            cstr_opt(text).as_deref().unwrap_or(""),
            cstr_opt(role).as_deref().unwrap_or("user"),
            page_id,
            cstr_opt(source).as_deref().unwrap_or(""),
        );
        if !text.is_null() {
            qjs::sofuu_js_free_cstring(ctx, text);
        }
        if !role.is_null() {
            qjs::sofuu_js_free_cstring(ctx, role);
        }
        if !source.is_null() {
            qjs::sofuu_js_free_cstring(ctx, source);
        }
        qjs::sofuu_js_new_int32(ctx, id as i32)
    }

    /// B6.2: `cma.promoteWorking(idsJson)` — promote the session working
    /// records with these ids (a JSON array of recall-hit ids, a JS array,
    /// or a single id) into the persistent store as episodic. Persistent
    /// ids are ignored. Returns `{promoted, merged}`.
    unsafe extern "C" fn js_cma_promote_working(
        ctx: *mut JSContext,
        this_val: JSValueConst,
        argc: c_int,
        argv: *const JSValueConst,
    ) -> JSValue {
        if argc < 1 {
            return throw_coded(ctx, E_TYPE, "Expected ids (Array of numbers, number, or JSON string)");
        }
        let Some(mut shell) = shell_from_this(ctx, this_val) else {
            return qjs::sofuu_js_exception();
        };
        let cma = &mut *shell;
        let mut ids: Vec<u32> = Vec::new();
        if qjs::JS_IsArray(ctx, *argv) != 0 {
            let len_val = qjs::sofuu_js_get_property_str(ctx, *argv, c"length".as_ptr());
            let mut len: u32 = 0;
            qjs::sofuu_js_to_uint32(ctx, &mut len, len_val);
            qjs::sofuu_js_free_value(ctx, len_val);

            ids.reserve(len as usize);
            for i in 0..len {
                let id_val = qjs::JS_GetPropertyUint32(ctx, *argv, i);
                let mut id: u32 = 0;
                qjs::sofuu_js_to_uint32(ctx, &mut id, id_val);
                qjs::sofuu_js_free_value(ctx, id_val);
                ids.push(id);
            }
        } else if qjs::sofuu_js_is_number(*argv) != 0 {
            let mut id: u32 = 0;
            qjs::sofuu_js_to_uint32(ctx, &mut id, *argv);
            ids.push(id);
        } else if qjs::sofuu_js_is_string(*argv) != 0 {
            let json_ptr = qjs::sofuu_js_to_cstring(ctx, *argv);
            if let Some(json) = cstr_opt(json_ptr) {
                if let Ok(v) = serde_json::from_str::<serde_json::Value>(&json) {
                    if let Some(arr) = v.as_array() {
                        for item in arr {
                            if let Some(n) = item.as_u64() {
                                ids.push(n as u32);
                            }
                        }
                    } else if let Some(n) = v.as_u64() {
                        ids.push(n as u32);
                    }
                }
            }
            if !json_ptr.is_null() {
                qjs::sofuu_js_free_cstring(ctx, json_ptr);
            }
        } else {
            return throw_coded(ctx, E_TYPE, "Argument 1 must be an Array of ids, number, or JSON string");
        }
        let (promoted, merged) = cma.cma.promote_working_by_ids(&ids);
        let out = serde_json::json!({ "promoted": promoted, "merged": merged });
        let c = CString::new(out.to_string()).unwrap_or_default();
        qjs::sofuu_js_new_string(ctx, c.as_ptr())
    }

    /// B6: `cma.clearWorking()` — drop the session working set (session
    /// end). Returns how many records were dropped.
    unsafe extern "C" fn js_cma_clear_working(
        ctx: *mut JSContext,
        this_val: JSValueConst,
        _argc: c_int,
        _argv: *const JSValueConst,
    ) -> JSValue {
        let Some(mut shell) = shell_from_this(ctx, this_val) else {
            return qjs::sofuu_js_exception();
        };
        let cma = &mut *shell;
        qjs::sofuu_js_new_int32(ctx, cma.cma.clear_working() as i32)
    }

    unsafe extern "C" fn js_cma_stats(
        ctx: *mut JSContext,
        this_val: JSValueConst,
        _argc: c_int,
        _argv: *const JSValueConst,
    ) -> JSValue {
        let Some(mut shell) = shell_from_this(ctx, this_val) else {
            return qjs::sofuu_js_exception();
        };
        let cma = &mut *shell;
        let layout = cma.layout.as_ref();
        let segments = layout.map(|l| l.segments.len()).unwrap_or(0);
        let versions: usize = layout
            .map(|l| l.segments.iter().map(|s| s.records).sum())
            .unwrap_or(0);
        /* Referenced segments only: a compaction leaves the previous
         * generation on disk until the age-guarded orphan sweep can prove
         * no concurrent reader holds it, and counting that would report a
         * store twice its real size. */
        let bytes: u64 = layout
            .map(|l| {
                l.segments
                    .iter()
                    .map(|s| {
                        std::fs::metadata(format!("{}/{}", l.dir, s.file))
                            .map(|md| md.len())
                            .unwrap_or(0)
                    })
                    .sum()
            })
            .unwrap_or(0);
        /* W1.8: what this store's LOAD had to give up — the damage that used
         * to be visible only as stderr. Every counter is measured by the
         * loader (SegScan); `flush_errors` is this handle's own tally. */
        let recovery = {
            let mut v = layout
                .map(|l| l.recovery.to_json())
                .unwrap_or_else(|| Recovery::default().to_json());
            if let Some(o) = v.as_object_mut() {
                o.insert("flush_errors".to_string(), serde_json::json!(cma.flush_errors));
                o.insert(
                    "last_flush_error".to_string(),
                    match &cma.flush_error {
                        Some((code, msg)) => serde_json::json!({"code": code, "message": msg}),
                        None => serde_json::Value::Null,
                    },
                );
            }
            v
        };
        let out = serde_json::json!({
            "records": cma.cma.len(),
            "segmented": layout.is_some(),
            "segments": segments,
            "versions": versions,
            "bytes": bytes,
            /* MS2.1/MS2.3: the resident heap receipt the stability plan's
             * heavy gate measures. `legacy` re-derives the pre-flattening
             * layout (vec-of-vecs + per-node links + duplicated text). */
            "resident_bytes": cma.cma.resident_bytes(),
            "legacy_bytes": cma.cma.legacy_resident_estimate(),
            /* W3.3: how many segment PAYLOADS this handle has read. 0 right
             * after a normal open (and until the first row access) — the
             * cheap, checkable proof that open is O(manifest) now. NOTE:
             * stats() is itself a row access, so by the time this object is
             * returned the load has run; `loadState()` reads the same
             * counter WITHOUT triggering it. */
            "segments_read": cma.segments_read,
            "loaded": cma.loaded,
            /* W2.2: this handle holds a SHARED lock and may not write. */
            "readonly": cma.readonly,
            /* W2.1: who holds the brain. `mode` is "exclusive" for a
             * writable handle, "shared" for a readonly one. */
            "lock": match &cma.lock {
                Some(l) => serde_json::json!({
                    "mode": match l.mode() {
                        brain_lock::Mode::Exclusive => "exclusive",
                        brain_lock::Mode::Shared => "shared",
                    },
                    "path": l.path(),
                    /* false = no lock could be taken on this path (a broken
                     * or read-only location); the handle says so instead of
                     * pretending it arbitrates. */
                    "arbitrated": l.degraded().is_none(),
                }),
                None => serde_json::Value::Null,
            },
            "evicted_total": layout.map(|l| l.evicted_total).unwrap_or(0),
            "last_decay_at": layout.map(|l| l.last_decay_at).unwrap_or(0),
            "needs_compaction": cma.cma.layout_dirty,
            "dirty": cma.cma.dirty_count(),
            /* B5: ranking knobs, so a brain can report how it ranks. */
            "ef_search": cma.cma.ef_search.unwrap_or(0),
            "diversity_floor": cma.cma.diversity_floor,
            /* B6: session working set (never serialized). */
            "working": cma.cma.working_len(),
            /* B7.2: compaction generation (bumped on every rewrite). */
            "epoch": layout.map(|l| l.epoch).unwrap_or(0),
            /* M2 (Brain Core II): the DeathLedger — the most recent
             * physical deaths in this store (text clipped by the CMA's
             * own cap; at = unix seconds). */
            "recentDeaths": cma.cma.deaths.iter().rev().take(16).collect::<Vec<_>>(),
            /* W1.8: the damage-visibility block (present on EVERY stats()). */
            "recovery": recovery,
        });
        let c = CString::new(out.to_string()).unwrap_or_default();
        qjs::sofuu_js_new_string(ctx, c.as_ptr())
    }

    /// B3.4: `cma.compact()` — force a rewrite of the live records into
    /// fresh segments (drops superseded versions and tombstones the store
    /// no longer needs). Returns 0 on success.
    unsafe extern "C" fn js_cma_compact(
        ctx: *mut JSContext,
        this_val: JSValueConst,
        _argc: c_int,
        _argv: *const JSValueConst,
    ) -> JSValue {
        let Some(mut shell) = shell_from_this(ctx, this_val) else {
            return qjs::sofuu_js_exception();
        };
        let cma = &mut *shell;
        /* W2.2: a readonly handle holds a SHARED lock. Buffering a write it
         * can never flush would be silent data loss, so refuse at the entry
         * point instead of at flush time. */
        if cma.readonly {
            return throw_coded(ctx, E_LOCKED, "this brain is open readonly (shared lock) — write refused");
        }

        cma.cma.layout_dirty = true;
        qjs::sofuu_js_new_int32(ctx, cma_flush(cma))
    }

    /// B1.1 export: the full record view plus the flat vector table and the
    /// embedding manifest — the portable payload B2's brain cards build on.
    /// `{schema, exported_at, embedding:{id,dimension,artifact}, total,
    /// records:[…], vectors:[…]}`.
    unsafe extern "C" fn js_cma_export(
        ctx: *mut JSContext,
        this_val: JSValueConst,
        _argc: c_int,
        _argv: *const JSValueConst,
    ) -> JSValue {
        let Some(mut shell) = shell_from_this(ctx, this_val) else {
            return qjs::sofuu_js_exception();
        };
        let cma = &mut *shell;
        let filter = crate::memory::cma::ListFilter::default();
        let records: serde_json::Value =
            serde_json::from_str(&cma.cma.list_json(&filter))
                .unwrap_or_else(|_| serde_json::json!({"records":[]}));
        /* The SAME view's vectors — records[i] pairs with vectors[i*dim..]
         * (the unfiltered table would misalign any store with tombstones). */
        let vectors = cma.cma.flat_vectors_for(&filter);
        let (input, artifact) = if cma.embedding_id == crate::embedding::MODEL_ID {
            (
                crate::embedding::INPUT_EMBEDDER_ID,
                crate::embedding::model_artifact_id(),
            )
        } else if cma.embedding_id == crate::embedding::semantic_v2::MODEL_ID_V2 {
            (
                crate::embedding::semantic_v2::INPUT_EMBEDDER_ID_V2,
                crate::embedding::semantic_v2::model_artifact_id_v2(),
            )
        } else {
            ("", String::new())
        };
        let out = serde_json::json!({
            "schema": "sofuu-brain-card@2",
            "exported_at": std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_secs())
                .unwrap_or(0),
            "embedding": {
                "id": cma.embedding_id,
                "input": input,
                "dimension": cma.vec_dim,
                "artifact": artifact,
            },
            /* The view's count — the card must describe what it carries,
             * not the store's raw record count (tombstones excluded). */
            "total": vectors.len() / cma.vec_dim.max(1),
            "records": records.get("records").cloned().unwrap_or_else(|| serde_json::json!([])),
            "vectors": vectors,
        });
        let c = CString::new(out.to_string()).unwrap_or_default();
        qjs::sofuu_js_new_string(ctx, c.as_ptr())
    }

    unsafe extern "C" fn js_cma_forget(
        ctx: *mut JSContext,
        this_val: JSValueConst,
        argc: c_int,
        argv: *const JSValueConst,
    ) -> JSValue {
        if argc < 1 {
            return throw_coded(ctx, E_TYPE, "Expected vector_index");
        }
        let Some(mut shell) = shell_from_this(ctx, this_val) else {
            return qjs::sofuu_js_exception();
        };
        let cma = &mut *shell;
        /* W2.2: a readonly handle holds a SHARED lock. Buffering a write it
         * can never flush would be silent data loss, so refuse at the entry
         * point instead of at flush time. */
        if cma.readonly {
            return throw_coded(ctx, E_LOCKED, "this brain is open readonly (shared lock) — write refused");
        }

        let mut v_idx: u32 = 0;
        qjs::sofuu_js_to_uint32(ctx, &mut v_idx, *argv);
        let ok = cma.cma.forget(v_idx);
        qjs::sofuu_js_new_bool(ctx, if ok { 1 } else { 0 })
    }

    unsafe extern "C" fn js_cma_consolidate(
        ctx: *mut JSContext,
        this_val: JSValueConst,
        _argc: c_int,
        _argv: *const JSValueConst,
    ) -> JSValue {
        let Some(mut shell) = shell_from_this(ctx, this_val) else {
            return qjs::sofuu_js_exception();
        };
        let cma = &mut *shell;
        /* W2.2: a readonly handle holds a SHARED lock. Buffering a write it
         * can never flush would be silent data loss, so refuse at the entry
         * point instead of at flush time. */
        if cma.readonly {
            return throw_coded(ctx, E_LOCKED, "this brain is open readonly (shared lock) — write refused");
        }

        let n = cma.cma.consolidate() as c_int;
        qjs::sofuu_js_new_int32(ctx, n)
    }

    unsafe extern "C" fn js_cma_count(
        ctx: *mut JSContext,
        this_val: JSValueConst,
        _argc: c_int,
        _argv: *const JSValueConst,
    ) -> JSValue {
        let Some(mut shell) = shell_from_this(ctx, this_val) else {
            return qjs::sofuu_js_exception();
        };
        let cma = &mut *shell;
        /* MEM-003 (AUDIT-2026-11-08): count() answered the physical row count,
         * so forget() never moved it. Tombstones are not live records. */
        qjs::sofuu_js_new_uint32(ctx, cma.cma.live_len() as u32)
    }

    /// W6.1 (AUDIT-2026-10-29): `cma.flush()` → `{ok:true, recordsWritten:N,
    /// segmentsSealed:N}` and a CODED throw when the flush fails.
    ///
    /// Before this, flush answered a bare bool: a failed flush never threw
    /// (the caller had to notice `false`), and nothing reported how many
    /// records or segments the write actually produced. The object is still
    /// truthy, so `if (b.flush())` / `local = b.flush()` callers (e.g.
    /// plugins.js's storage facade) keep behaving exactly as before.
    unsafe extern "C" fn js_cma_flush(
        ctx: *mut JSContext,
        this_val: JSValueConst,
        _argc: c_int,
        _argv: *const JSValueConst,
    ) -> JSValue {
        let Some(mut shell) = shell_from_this(ctx, this_val) else {
            return qjs::sofuu_js_exception();
        };
        let cma = &mut *shell;
        if closed_refusal(ctx, cma) {
            return qjs::sofuu_js_exception();
        }
        let r = cma_flush(cma);
        if r != 0 {
            /* The failure path already recorded WHY (code + message). */
            let (code, msg) = cma
                .flush_error
                .clone()
                .unwrap_or((E_ENOSPC, "flush failed".to_string()));
            let path = cma.mind_path.clone();
            emit_memory_event(
                ctx,
                serde_json::json!({
                    "type": "flush_error",
                    "code": code,
                    "message": msg,
                    "path": path,
                }),
            );
            return throw_coded(ctx, code, &format!("memory.flush: {msg}"));
        }
        let stats = cma.last_flush.unwrap_or_default();
        let obj = qjs::sofuu_js_new_object(ctx);
        qjs::sofuu_js_set_property_str(
            ctx,
            obj,
            c"ok".as_ptr(),
            qjs::sofuu_js_new_bool(ctx, 1),
        );
        qjs::sofuu_js_set_property_str(
            ctx,
            obj,
            c"recordsWritten".as_ptr(),
            qjs::sofuu_js_new_uint32(ctx, stats.records_written as u32),
        );
        qjs::sofuu_js_set_property_str(
            ctx,
            obj,
            c"segmentsSealed".as_ptr(),
            qjs::sofuu_js_new_uint32(ctx, stats.segments_sealed as u32),
        );
        obj
    }

    /// W3.3: the lazy-open counter, read WITHOUT triggering the load — the
    /// accessor that lets a test (or `sofuu doctor`) prove a normal open read
    /// 0 segment payloads and a `verify_full` open read them all.
    unsafe extern "C" fn js_cma_load_state(
        ctx: *mut JSContext,
        this_val: JSValueConst,
        _argc: c_int,
        _argv: *const JSValueConst,
    ) -> JSValue {
        /* Deliberately NOT shell_from_this: that materialises. */
        let p = qjs::JS_GetOpaque2(ctx, this_val, CMA_CLASS_ID.load(Ordering::Relaxed))
            .cast::<CmaCell>();
        let Some(cell) = p.as_ref() else {
            return qjs::sofuu_js_exception();
        };
        let Ok(cma) = cell.try_borrow() else {
            return throw_coded(ctx, E_LOCKED, "the brain handle is already in use");
        };
        let obj = qjs::sofuu_js_new_object(ctx);
        qjs::sofuu_js_set_property_str(
            ctx,
            obj,
            c"loaded".as_ptr(),
            qjs::sofuu_js_new_bool(ctx, cma.loaded as i32),
        );
        qjs::sofuu_js_set_property_str(
            ctx,
            obj,
            c"segments_read".as_ptr(),
            qjs::sofuu_js_new_uint32(ctx, cma.segments_read as u32),
        );
        qjs::sofuu_js_set_property_str(
            ctx,
            obj,
            c"pending".as_ptr(),
            qjs::sofuu_js_new_bool(ctx, cma.pending.is_some() as i32),
        );
        qjs::sofuu_js_set_property_str(
            ctx,
            obj,
            c"readonly".as_ptr(),
            qjs::sofuu_js_new_bool(ctx, cma.readonly as i32),
        );
        qjs::sofuu_js_set_property_str(
            ctx,
            obj,
            c"closed".as_ptr(),
            qjs::sofuu_js_new_bool(ctx, cma.closed as i32),
        );
        obj
    }

    /// W2.1/W2.2: `cma.close()` — flush a writable handle, then RELEASE the
    /// lock so the next process (or the next handle here) can open the brain
    /// without waiting for the GC to collect this object.
    ///
    /// A readonly handle never flushes: closing it is nothing but releasing
    /// the shared lock, so an open→read→close cycle leaves the store
    /// byte-identical. The flush failure of a writable handle is thrown as
    /// the same CODED error `flush()` throws, after the lock is released.
    unsafe extern "C" fn js_cma_close(
        ctx: *mut JSContext,
        this_val: JSValueConst,
        _argc: c_int,
        _argv: *const JSValueConst,
    ) -> JSValue {
        let Some(mut shell) = shell_from_this(ctx, this_val) else {
            return qjs::sofuu_js_exception();
        };
        let cma = &mut *shell;
        if cma.closed {
            return qjs::sofuu_js_new_bool(ctx, 1); /* idempotent */
        }
        let mut failure: Option<(&'static str, String)> = None;
        if !cma.readonly {
            if cma_flush(cma) != 0 {
                failure = cma
                    .flush_error
                    .clone()
                    .or(Some((E_ENOSPC, "flush failed".to_string())));
            } else {
                /* MS2.5: the flush deferred an O(store) graph snapshot; this
                 * is the natural point to pay it (still under the writer
                 * lock, so the generation cannot move underneath us). */
                write_pending_graph_snapshot(cma);
            }
        }
        cma.closed = true;
        if let Some(l) = cma.lock.as_mut() {
            /* Released BEFORE the error is thrown: a failed flush must not
             * also wedge the brain for the next opener. */
            l.release();
        }
        if let Some((code, msg)) = failure {
            let path = cma.mind_path.clone();
            emit_memory_event(
                ctx,
                serde_json::json!({
                    "type": "flush_error",
                    "code": code,
                    "message": msg,
                    "path": path,
                }),
            );
            return throw_coded(ctx, code, &format!("memory.close: {msg}"));
        }
        /* AUDIT-2026-10-31 P2-4: closing a handle makes a whole loaded brain
         * (its vectors and HNSW node array, allocated Rust-side) unreachable,
         * but the only collection trigger is the 64 MB JS-HEAP budget in
         * engine.rs, which a reopen loop never approaches — so the brains piled
         * up until something unrelated forced a sweep. The handle being closed
         * is still referenced by the caller, so this sweep collects the
         * PREVIOUS cycles; that is exactly what caps the live set at ~1 brain
         * instead of N. Measured at ~0.5 MB/cycle retained before, flat after. */
        let rt = qjs::JS_GetRuntime(ctx);
        if !rt.is_null() {
            qjs::JS_RunGC(rt);
        }
        qjs::sofuu_js_new_bool(ctx, 1)
    }

    /// sofuu.memory.migrate(path) → JSON string.
    /// Explicit hash→semantic migration (§9.3): reports source/target,
    /// record count, backup path and outcome. Never deletes or blanks the
    /// original on any failure path.
    unsafe extern "C" fn js_memory_migrate(
        ctx: *mut JSContext,
        _this_val: JSValueConst,
        argc: c_int,
        argv: *const JSValueConst,
    ) -> JSValue {
        fn report(ok: bool, migrated: bool, records: usize, backup: &str, message: &str) -> String {
            serde_json::json!({
                "ok": ok, "migrated": migrated, "records": records,
                "backup": backup, "message": message,
                "source": crate::embedding::INPUT_EMBEDDER_ID,
                "target": crate::embedding::MODEL_ID,
            })
            .to_string()
        }
        if argc < 1 || qjs::sofuu_js_is_string(*argv) == 0 {
            return throw_coded(ctx, E_TYPE, "memory.migrate(path) expected a string");
        }
        let path_ptr = qjs::sofuu_js_to_cstring(ctx, *argv);
        let Some(path) = cstr_opt(path_ptr) else {
            if !path_ptr.is_null() {
                qjs::sofuu_js_free_cstring(ctx, path_ptr);
            }
            return qjs::sofuu_js_exception();
        };
        if !path_ptr.is_null() {
            qjs::sofuu_js_free_cstring(ctx, path_ptr);
        }
        if crate::embedding::baked_model().is_err() {
            let s = report(false, false, 0, "", "semantic model unavailable");
            return qjs::sofuu_js_new_string(ctx, CString::new(s).unwrap_or_default().as_ptr());
        }
        let brain = match cma_qtsq_load(&path) {
            Ok(b) => b,
            Err(_) => {
                let s = report(false, false, 0, "", "brain file unreadable");
                return qjs::sofuu_js_new_string(ctx, CString::new(s).unwrap_or_default().as_ptr());
            }
        };
        if !brain.found_memories || brain.n == 0 {
            let s = report(false, false, 0, "", "brain has no memories to migrate");
            return qjs::sofuu_js_new_string(ctx, CString::new(s).unwrap_or_default().as_ptr());
        }
        let manifest = brain.meta.as_deref().and_then(embedding_manifest);
        let source_id = manifest
            .as_ref()
            .map(|m| m.id.as_str())
            .or_else(|| inferred_legacy_embedding_id(brain.dim));
        if source_id == Some(crate::embedding::MODEL_ID)
            && brain.dim == crate::embedding::SEMANTIC_DIM
            && brain.meta.as_deref().map(|m| manifest_matches(m, crate::embedding::MODEL_ID, crate::embedding::SEMANTIC_DIM)).unwrap_or(false)
        {
            let s = report(true, false, brain.n, "", "already semantic-projector-v1");
            return qjs::sofuu_js_new_string(ctx, CString::new(s).unwrap_or_default().as_ptr());
        }
        if !(brain.dim == crate::embedding::HASH_DIM
            && source_id == Some(crate::embedding::INPUT_EMBEDDER_ID))
        {
            let s = report(false, false, brain.n, "", "unknown or incompatible vector space; preserved untouched");
            return qjs::sofuu_js_new_string(ctx, CString::new(s).unwrap_or_default().as_ptr());
        }
        // Open a scratch shell (NOT the canonical path) so a failed
        // migration can never disturb the live brain handle.
        let mut shell = Box::new(CmaShell {
            mind_path: path.clone(),
            vec_dim: crate::embedding::SEMANTIC_DIM,
            embedding_id: crate::embedding::MODEL_ID.to_string(),
            cma: crate::memory::cma::Cma::new(crate::embedding::SEMANTIC_DIM),
            layout: None,
            legacy_encryption: false,
            last_flush: None,
            flush_error: None,
            flush_errors: 0,
            last_outcome: None,
            /* A scratch shell owns no store yet, so it takes no lock and may
             * write (it is the migration writer); nothing reads lazily. */
            lock: None,
            readonly: false,
            plaintext: false,
            loaded: true,
            verify_full: false,
            pending: None,
            graph_snapshot_epoch: 0,
            graph_snapshot_records: None,
            graph_snapshot_pending: false,
            last_sweep_epoch: None,
            flushes_since_sweep: 0,
            published_manifest_stamp: None,
            segments_read: 0,
            recovery_pending: false,
            closed: false,
        });
        match migrate_legacy_hash_brain(&path, &brain, &mut shell) {
            Ok((records, backup)) => {
                let s = report(true, true, records, &backup, "migrated; original preserved at backup path");
                qjs::sofuu_js_new_string(ctx, CString::new(s).unwrap_or_default().as_ptr())
            }
            Err(reason) => {
                let s = report(false, false, brain.n, "", &reason);
                qjs::sofuu_js_new_string(ctx, CString::new(s).unwrap_or_default().as_ptr())
            }
        }
    }

    /// sofuu.memory.embeddingInfo() → JSON string describing the compiled
    /// memory backends (ids, dims, artifact). Selection reads this, never
    /// literals.
    unsafe extern "C" fn js_memory_embedding_info(
        ctx: *mut JSContext,
        _this_val: JSValueConst,
        _argc: c_int,
        _argv: *const JSValueConst,
    ) -> JSValue {
        let json = format!(
            "{{\"hash\":{{\"id\":\"{}\",\"dimension\":{}}},\"semantic\":{}}}",
            crate::embedding::INPUT_EMBEDDER_ID,
            crate::embedding::HASH_DIM,
            crate::embedding::model_info_json(),
        );
        qjs::sofuu_js_new_string(ctx, CString::new(json).unwrap_or_default().as_ptr())
    }

    /// M0 (Brain Core II): entity-namespaced TURN record — the agent
    /// scope's private memory accumulates: same namespace join
    /// (entity_name) as rememberEntity, but episodic decay/capacity
    /// treatment (the bare-name rememberEntity upsert collapsed every
    /// turn into one overwritten row).
    unsafe extern "C" fn js_cma_remember_entity_turn(
        ctx: *mut JSContext,
        this_val: JSValueConst,
        argc: c_int,
        argv: *const JSValueConst,
    ) -> JSValue {
        if argc < 4 {
            return throw_coded(ctx, E_TYPE, "Expected vec, text, entityName, entityType");
        }
        let Some(mut shell) = shell_from_this(ctx, this_val) else {
            return qjs::sofuu_js_exception();
        };
        let cma = &mut *shell;
        if closed_refusal(ctx, cma) {
            return qjs::sofuu_js_exception();
        }
        /* W2.2: a readonly handle holds a SHARED lock. Buffering a write it
         * can never flush would be silent data loss, so refuse at the entry
         * point instead of at flush time. */
        if cma.readonly {
            return throw_coded(ctx, E_LOCKED, "this brain is open readonly (shared lock) — write refused");
        }

        let Some(vec_view) = cma_vector(ctx, *argv, true) else {
            return qjs::sofuu_js_exception();
        };
        let vec_slice = vec_view.as_slice();
        if vec_slice.len() != cma.vec_dim {
            return throw_coded(
                ctx,
                E_DIM,
                &dim_mismatch_message("rememberEntityTurn", vec_slice.len(), cma.vec_dim),
            );
        }
        let text = qjs::sofuu_js_to_cstring(ctx, *argv.add(1));
        let entity_name = qjs::sofuu_js_to_cstring(ctx, *argv.add(2));
        let entity_type = qjs::sofuu_js_to_cstring(ctx, *argv.add(3));
        let idx = cma.cma.remember_entity_scoped(
            vec_slice,
            cstr_opt(text).as_deref().unwrap_or(""),
            cstr_opt(entity_name).as_deref().unwrap_or(""),
            cstr_opt(entity_type).as_deref().unwrap_or("unknown"),
        );
        if !text.is_null() {
            qjs::sofuu_js_free_cstring(ctx, text);
        }
        if !entity_name.is_null() {
            qjs::sofuu_js_free_cstring(ctx, entity_name);
        }
        if !entity_type.is_null() {
            qjs::sofuu_js_free_cstring(ctx, entity_type);
        }
        qjs::sofuu_js_new_int32(ctx, idx)
    }

    thread_local! {
        static CMA_PROTO_FUNCS: [qjs::JSCFunctionListEntry; 26] = [
            cfunc_entry(c"remember", 4, js_cma_remember),
                cfunc_entry(c"lastRememberOutcome", 0, js_cma_last_remember_outcome),
            cfunc_entry(c"learn", 3, js_cma_learn),
            cfunc_entry(c"list", 1, js_cma_list),
            cfunc_entry(c"export", 0, js_cma_export),
            cfunc_entry(c"importRecords", 2, js_cma_import),
            cfunc_entry(c"stats", 0, js_cma_stats),
            /* W2.1/W2.2: flush + release the lock (the JS close() path). */
            cfunc_entry(c"close", 0, js_cma_close),
            /* W3.3: the lazy-open counter, without triggering the load. */
            cfunc_entry(c"loadState", 0, js_cma_load_state),
            cfunc_entry(c"compact", 0, js_cma_compact),
            cfunc_entry(c"retainAgainst", 1, js_cma_retain_against),
            cfunc_entry(c"rememberEntity", 4, js_cma_remember_entity),
            cfunc_entry(c"recall", 2, js_cma_recall),
            cfunc_entry(c"search", 2, js_cma_search),
            cfunc_entry(c"kvHints", 2, js_cma_kv_hints),
            cfunc_entry(c"forget", 1, js_cma_forget),
            cfunc_entry(c"flush", 0, js_cma_flush),
            cfunc_entry(c"decayTick", 1, js_cma_decay_tick),
            cfunc_entry(c"retain", 0, js_cma_retain),
            cfunc_entry(c"consolidate", 0, js_cma_consolidate),
            cfunc_entry(c"count", 0, js_cma_count),
            cfunc_entry(c"markPositive", 1, js_cma_mark_positive),
            cfunc_entry(c"rememberWorking", 5, js_cma_remember_working),
            cfunc_entry(c"rememberEntityTurn", 4, js_cma_remember_entity_turn),
            cfunc_entry(c"promoteWorking", 1, js_cma_promote_working),
            cfunc_entry(c"clearWorking", 0, js_cma_clear_working),
        ];
        static CMA_MODULE_FUNCS: [qjs::JSCFunctionListEntry; 4] = [
            cfunc_entry(c"open", 2, js_cma_open),
            cfunc_entry(c"migrate", 1, js_memory_migrate),
            cfunc_entry(c"embeddingInfo", 0, js_memory_embedding_info),
            cfunc_entry(c"inspect", 1, js_memory_inspect),
        ];
    }

    include!("memory_kv.rs");

    /* ══════════════════════════════════════════════════════════════
     * Agent façade (port of src/memory/mod_agent.c)
     * ══════════════════════════════════════════════════════════════ */

    struct Agent {
        cma: JSValue,
        kv: JSValue,
    }

    static AGENT_CLASS_ID: AtomicU32 = AtomicU32::new(0);

    unsafe extern "C" fn agent_finalizer(rt: *mut qjs::JSRuntime, val: JSValue) {
        let agent = qjs::JS_GetOpaque(val, AGENT_CLASS_ID.load(Ordering::Relaxed)) as *mut Agent;
        if !agent.is_null() {
            // SAFETY: the class installs exactly one box. Each field owns a
            // duplicate JS reference on this runtime, independent of properties.
            let agent = Box::from_raw(agent);
            qjs::sofuu_js_free_value_rt(rt, agent.cma);
            qjs::sofuu_js_free_value_rt(rt, agent.kv);
        }
    }

    unsafe extern "C" fn agent_mark(rt: *mut qjs::JSRuntime, val: JSValueConst, mark: qjs::JSMarkFunc) {
        // SAFETY: QuickJS is traversing a live Agent, and both fields are
        // owned references in the same runtime. Report them for cycle GC.
        if let Some(agent) = qjs::JS_GetOpaque(val, AGENT_CLASS_ID.load(Ordering::Relaxed)).cast::<Agent>().as_ref() {
            qjs::JS_MarkValue(rt, agent.cma, mark);
            qjs::JS_MarkValue(rt, agent.kv, mark);
        }
    }

    const AGENT_CLASS_DEF: qjs::JSClassDef = qjs::JSClassDef {
        class_name: c"Agent".as_ptr(),
        finalizer: Some(agent_finalizer),
        gc_mark: agent_mark as *mut c_void,
        call: ptr::null_mut(),
        exotic: ptr::null_mut(),
    };

    /// agent_prefetch_context — the CMA finds the top-n nearest memories,
    /// returns their distinct kv_page_ids; each page is pulled into the KV
    /// RAM LRU cache. Returns the number of pages prefetched.
    unsafe fn agent_prefetch_context(ctx: *mut JSContext, agent: &Agent, query: &[f32], n_memories: usize) -> Option<c_int> {
        let mut cma = shell_from_this(ctx, agent.cma)?;
        if closed_refusal(ctx, &cma) {
            return None;
        }
        let Some(query) = query.get(..cma.vec_dim) else {
            return Some(0);
        };
        let hints = cma.cma.kv_hints(query, n_memories);
        drop(cma);
        let kv = kv_from_this(ctx, agent.kv)?;
        let mut prefetched: u32 = 0;
        for &id in &hints {
            if kv_get_page(kv, id) {
                prefetched += 1;
            }
        }
        Some(prefetched as c_int)
    }

    unsafe extern "C" fn js_agent_create(
        ctx: *mut JSContext,
        _this_val: JSValueConst,
        argc: c_int,
        argv: *const JSValueConst,
    ) -> JSValue {
        if argc < 3 {
            return qjs::JS_ThrowTypeError(ctx, c"Expected name, cma_obj, kv_obj".as_ptr());
        }
        let cma = *argv.add(1);
        let kv = *argv.add(2);
        if qjs::JS_GetOpaque2(ctx, cma, CMA_CLASS_ID.load(Ordering::Relaxed)).is_null()
            || qjs::JS_GetOpaque2(ctx, kv, KV_CLASS_ID.load(Ordering::Relaxed)).is_null()
        {
            return qjs::sofuu_js_exception();
        }
        let obj = qjs::JS_NewObjectClass(ctx, AGENT_CLASS_ID.load(Ordering::Relaxed) as c_int);
        if qjs::is_exception(obj) {
            return obj;
        }
        let agent = Box::new(Agent {
            cma: qjs::sofuu_js_dup_value(ctx, cma),
            kv: qjs::sofuu_js_dup_value(ctx, kv),
        });
        qjs::JS_SetOpaque(obj, Box::into_raw(agent).cast());

        let prop_cma = qjs::sofuu_js_dup_value(ctx, cma);
        let prop_kv = qjs::sofuu_js_dup_value(ctx, kv);
        qjs::sofuu_js_set_property_str(ctx, obj, c"memory".as_ptr(), prop_cma);
        qjs::sofuu_js_set_property_str(ctx, obj, c"kv".as_ptr(), prop_kv);

        obj
    }

    unsafe extern "C" fn js_agent_prefetch(
        ctx: *mut JSContext,
        this_val: JSValueConst,
        argc: c_int,
        argv: *const JSValueConst,
    ) -> JSValue {
        if argc < 2 {
            return qjs::JS_ThrowTypeError(ctx, c"Expected query(Float32Array), topK".as_ptr());
        }
        let agent = qjs::JS_GetOpaque2(ctx, this_val, AGENT_CLASS_ID.load(Ordering::Relaxed))
            as *mut Agent;
        if agent.is_null() {
            return qjs::sofuu_js_exception();
        }

        let Some(query) = cma_vector(ctx, *argv, false) else {
            return qjs::sofuu_js_exception();
        };

        let mut top_k: u32 = 0;
        qjs::sofuu_js_to_uint32(ctx, &mut top_k, *argv.add(1));
        if top_k > 1024 {
            top_k = 1024;
        }

        match agent_prefetch_context(ctx, &*agent, &query, top_k as usize) {
            Some(n) => qjs::sofuu_js_new_int32(ctx, n),
            None => qjs::sofuu_js_exception(),
        }
    }

    thread_local! {
        static AGENT_PROTO_FUNCS: [qjs::JSCFunctionListEntry; 1] =
            [cfunc_entry(c"prefetch", 2, js_agent_prefetch)];
        static AGENT_MODULE_FUNCS: [qjs::JSCFunctionListEntry; 1] =
            [cfunc_entry(c"create", 3, js_agent_create)];
    }

    /* ══════════════════════════════════════════════════════════════
     * Registration (port of the three mod_*_register functions)
     * ══════════════════════════════════════════════════════════════ */

    /// JS_CFUNC_DEF(name, length, func) entry — magic=0, cproto=0
    /// (JSCFunctionListEntry is 32 bytes: name, prop_flags, def_type,
    /// magic, u:{length, cproto, _pad[6], cfunc}).
    const fn cfunc_entry(
        name: &'static std::ffi::CStr,
        length: u8,
        cfunc: qjs::JSCFunction,
    ) -> qjs::JSCFunctionListEntry {
        qjs::JSCFunctionListEntry {
            name: name.as_ptr(),
            prop_flags: qjs::JS_PROP_WRITABLE | qjs::JS_PROP_CONFIGURABLE | qjs::JS_PROP_ENUMERABLE,
            def_type: qjs::JS_DEF_CFUNC,
            magic: 0,
            u: qjs::JSCFunctionListEntryFunc {
                length,
                cproto: 0,
                _pad: [0; 6],
                cfunc,
            },
        }
    }

    /// Get (or create) the global `sofuu` namespace object (the C register
    /// functions each repeat this dance inline).
    unsafe fn sofuu_namespace(ctx: *mut JSContext) -> JSValue {
        let global_obj = qjs::sofuu_js_get_global_object(ctx);
        let mut sofuu_obj = qjs::sofuu_js_get_property_str(ctx, global_obj, c"sofuu".as_ptr());
        if qjs::is_undefined(sofuu_obj) {
            qjs::sofuu_js_free_value(ctx, sofuu_obj); /* undefined — no-op (C leaked it) */
            let fresh = qjs::sofuu_js_new_object(ctx);
            qjs::sofuu_js_set_property_str(ctx, global_obj, c"sofuu".as_ptr(), fresh);
            sofuu_obj = qjs::sofuu_js_get_property_str(ctx, global_obj, c"sofuu".as_ptr());
        }
        qjs::sofuu_js_free_value(ctx, global_obj);
        sofuu_obj
    }

    unsafe fn register_class(
        ctx: *mut JSContext,
        class_def: &'static qjs::JSClassDef,
        class_id: &AtomicU32,
        proto_funcs: *const qjs::JSCFunctionListEntry,
        proto_len: c_int,
    ) {
        /* JS_NewClassID allocates only when *pclass_id == 0 — pass a fresh
         * zero local and store the assigned id (C kept a zeroed global). */
        let mut id: u32 = 0;
        qjs::JS_NewClassID(&mut id);
        class_id.store(id, Ordering::Relaxed);
        let rt = qjs::JS_GetRuntime(ctx);
        qjs::JS_NewClass(rt, id, class_def);
        let proto = qjs::sofuu_js_new_object(ctx);
        qjs::JS_SetPropertyFunctionList(ctx, proto, proto_funcs, proto_len);
        qjs::JS_SetClassProto(ctx, id, proto);
    }

    /// mod_memory_register — sofuu.memory.open + the CMA class.
    pub(crate) unsafe fn memory_register(ctx: *mut JSContext) {
        register_class(
            ctx,
            &CMA_CLASS_DEF,
            &CMA_CLASS_ID,
            CMA_PROTO_FUNCS.with(|t| t.as_ptr()),
            CMA_PROTO_FUNCS.with(|t| t.len() as c_int),
        );
        let sofuu_obj = sofuu_namespace(ctx);
        let mem_obj = qjs::sofuu_js_new_object(ctx);
        qjs::JS_SetPropertyFunctionList(
            ctx,
            mem_obj,
            CMA_MODULE_FUNCS.with(|t| t.as_ptr()),
            CMA_MODULE_FUNCS.with(|t| t.len() as c_int),
        );
        qjs::sofuu_js_set_property_str(ctx, sofuu_obj, c"memory".as_ptr(), qjs::sofuu_js_dup_value(ctx, mem_obj));
        qjs::sofuu_js_set_property_str(ctx, sofuu_obj, c"brain".as_ptr(), mem_obj);
        qjs::sofuu_js_free_value(ctx, sofuu_obj);

        super::install_flat_api(ctx);
        /* PLAN-PLUGGABLE-MEMORY-ADAPTERS: the router's remote/custom
         * backends live in src/js/memory_adapters.js and are compiled on
         * first use — this only installs the loader, it evals nothing. */
        crate::rt::memory_adapters::mod_memory_adapters_register(ctx);
    }

    /// mod_kv_register — sofuu.kv.open + the KVStore class.
    pub(crate) unsafe fn kv_register(ctx: *mut JSContext) {
        register_class(
            ctx,
            &KV_CLASS_DEF,
            &KV_CLASS_ID,
            KV_PROTO_FUNCS.with(|t| t.as_ptr()),
            KV_PROTO_FUNCS.with(|t| t.len() as c_int),
        );
        let sofuu_obj = sofuu_namespace(ctx);
        let kv_mod = qjs::sofuu_js_new_object(ctx);
        qjs::JS_SetPropertyFunctionList(
            ctx,
            kv_mod,
            KV_MODULE_FUNCS.with(|t| t.as_ptr()),
            KV_MODULE_FUNCS.with(|t| t.len() as c_int),
        );
        qjs::sofuu_js_set_property_str(ctx, sofuu_obj, c"kv".as_ptr(), kv_mod);
        qjs::sofuu_js_free_value(ctx, sofuu_obj);
    }

    /// mod_agent_register — sofuu.agent.create + the Agent class.
    pub(crate) unsafe fn agent_register(ctx: *mut JSContext) {
        register_class(
            ctx,
            &AGENT_CLASS_DEF,
            &AGENT_CLASS_ID,
            AGENT_PROTO_FUNCS.with(|t| t.as_ptr()),
            AGENT_PROTO_FUNCS.with(|t| t.len() as c_int),
        );
        let sofuu_obj = sofuu_namespace(ctx);
        let agent_mod = qjs::sofuu_js_new_object(ctx);
        qjs::JS_SetPropertyFunctionList(
            ctx,
            agent_mod,
            AGENT_MODULE_FUNCS.with(|t| t.as_ptr()),
            AGENT_MODULE_FUNCS.with(|t| t.len() as c_int),
        );
        qjs::sofuu_js_set_property_str(ctx, sofuu_obj, c"agent".as_ptr(), agent_mod);
        qjs::sofuu_js_free_value(ctx, sofuu_obj);
    }

    include!("memory_tests.rs");

}

/* ═══════════════════════════════════════════════════════════════
 * R-25 (AUDIT-2026-10-29): segment-store repair
 * ═══════════════════════════════════════════════════════════════ */

/// What `repair(path)` found and did. A brain whose segment store was
/// damaged by a crash is recoverable *without* refusing to open, and this
/// report is what a CLI (`sofuu brain repair <path>`) should print.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct RepairReport {
    /// `path` holds a segmented brain (a readable manifest).
    pub found: bool,
    /// The store on disk now verifies (nothing was left damaged).
    pub ok: bool,
    /// Records the repaired store holds.
    pub records: usize,
    /// Segments the repaired manifest references.
    pub segments: usize,
    /// Segment files moved aside as `<name>.torn` — their bytes are kept
    /// beside the store for salvage.
    pub quarantined: Vec<String>,
    /// Segments whose published digest was stale but whose bytes read
    /// cleanly (a crash between the segment and manifest publishes). These
    /// were adopted, and the manifest digest was corrected.
    pub adopted: Vec<String>,
    /// Segment files the manifest referenced that are not on disk.
    pub missing: Vec<String>,
    /// Record VERSIONS lost with those files — an upper bound on lost
    /// memories, since a later version of the same id may have survived.
    pub records_dropped: usize,
    /// This call rewrote the store (a fresh generation and/or the manifest).
    pub rewritten: bool,
    /// Human-readable summary.
    pub message: String,
}

/// R-25: verify and repair the segmented brain at `path`, in place.
///
/// A crash can leave one segment torn (or a manifest whose digest is stale
/// for the segment that was being rewritten). Opening such a brain used to
/// refuse outright — `Failed to initialize CMA` — which turned one bad
/// segment into the loss of every fact ever flushed. This pass recovers the
/// maximum consistent prefix: it verifies each segment, quarantines (as
/// `<file>.torn`) whatever cannot be trusted, adopts what reads cleanly, and
/// rewrites the manifest so the next open is quiet. The same logic runs
/// automatically on open, so calling `repair` is never required to get a
/// brain back — it exists so an operator can inspect and drive it.
///
/// Safe to call on a healthy brain (it is a no-op beyond verification), and
/// safe on a legacy single-file brain (it reports "not a segmented brain").
/// The store is single-writer by contract: do NOT call it while another
/// process has the brain open.
pub fn repair(path: &str) -> RepairReport {
    #[cfg(has_qtsq)]
    {
        impl_qtsq::repair_brain(path)
    }
    #[cfg(not(has_qtsq))]
    {
        let _ = path;
        RepairReport {
            message: "this build has no QTSQ codec — nothing could be read".to_string(),
            ..Default::default()
        }
    }
}

// ── unconditional exports (linker contract with engine.c) ──────────
// engine.c declares these externs and calls them under
// `#if SOFUU_MEMORY && defined(SOFUU_QTSQ_PRESENT)` — the C compile sets
// that define exactly when sofuu-ffi's build.rs finds libqtsq.a, which is
// the same condition has_qtsq mirrors for this crate.

/// Attach the flat memory API to the namespace installed by the backend.
#[cfg(any(unix, has_qtsq))]
pub(crate) unsafe fn install_flat_api(ctx: *mut JSContext) {
    const MEMORY_FLAT_API_GZ: &[u8] =
        include_bytes!(concat!(env!("OUT_DIR"), "/memory_api.js.gz"));
    static MEMORY_FLAT_API_JS: std::sync::LazyLock<String> = std::sync::LazyLock::new(|| {
        crate::shipped::inflate_gz(MEMORY_FLAT_API_GZ, "src/js/memory_api.js").unwrap_or_else(
            || {
                /* Loud, not silent: without this file there is no flat
                 * sofuu.memory surface at all, so the install itself says
                 * why instead of leaving a half-built namespace. */
                String::from(
                    "throw new Error(\"sofuu.memory unavailable: embedded memory_api.js failed to inflate\");\n",
                )
            },
        )
    });
    crate::shipped::eval_shipped(
        ctx as *mut std::ffi::c_void,
        &MEMORY_FLAT_API_JS,
        "<memory-api>",
    );
}

/// Register the sofuu.memory.* JS surface (C symbol mod_memory_register).
///
/// # Safety
/// `ctx` must be a live QuickJS context (engine.c passes its engine ctx).
#[no_mangle]
pub unsafe extern "C" fn mod_memory_register(ctx: *mut JSContext) {
    #[cfg(has_qtsq)]
    unsafe {
        impl_qtsq::memory_register(ctx)
    }
    #[cfg(not(has_qtsq))]
    let _ = ctx; /* QTSQ absent: engine.c's guard never calls us — JS sees
                  * no sofuu.memory, the same observable absence as the C */
}

/// Register the sofuu.kv.* JS surface (C symbol mod_kv_register).
///
/// # Safety
/// `ctx` must be a live QuickJS context.
#[no_mangle]
pub unsafe extern "C" fn mod_kv_register(ctx: *mut JSContext) {
    #[cfg(has_qtsq)]
    unsafe {
        impl_qtsq::kv_register(ctx)
    }
    #[cfg(not(has_qtsq))]
    let _ = ctx;
}

/// Register the sofuu.agent.* JS surface (C symbol mod_agent_register).
///
/// # Safety
/// `ctx` must be a live QuickJS context.
#[no_mangle]
pub unsafe extern "C" fn mod_agent_register(ctx: *mut JSContext) {
    #[cfg(has_qtsq)]
    unsafe {
        impl_qtsq::agent_register(ctx)
    }
    #[cfg(not(has_qtsq))]
    let _ = ctx;
}
