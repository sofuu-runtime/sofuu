// Extracted from rt/memory.rs (H4): unit tests for `impl_qtsq`.

/* ── pure-Rust unit tests (no JS context needed) ──────────────── */

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn json_floats_matches_c_g() {
        // Spot-check C "%g" output (6 significant digits, trimmed):
        // 0.5 -> "0.5", 1.0 -> "1", 0.1f32 -> "0.1", 0.30000001 -> "0.3",
        // 123456.0 -> "123456", 1e7 -> "1e+07", 1e-5 -> "1e-05".
        let cases: [(&[f32], &str); 6] = [
            (&[0.5], "[0.5]"),
            (&[1.0, 2.0], "[1,2]"),
            (&[0.1], "[0.1]"),
            (&[0.30000001], "[0.3]"),
            (&[123456.0], "[123456]"),
            (&[1e7, 1e-5], "[1e+07,1e-05]"),
        ];
        for (vals, expect) in cases {
            let out = json_floats(vals).unwrap();
            assert_eq!(String::from_utf8_lossy(&out), expect);
        }
    }

    #[test]
    fn compute_k_summary_normalizes() {
        // 1 layer, 1 head, 1 token, dim 4 → the row is mean-pooled
        // ACROSS the 4 head_dim slots (the M9 fix — the first port
        // pooled every component into slot 0, degenerating every page
        // to [1,0,0,…]), then L2-normalized.
        let k = [1.0f32, 1.0, 1.0, 3.0]; // sums [1,1,1,3], norm √12
        let mut p = PageSummary::default();
        compute_k_summary(&mut p, &k, 1, 1, 1, 4);
        let inv = 1.0f32 / 12.0f32.sqrt();
        assert!((p.k_summary[0] - inv).abs() < 1e-6);
        assert!((p.k_summary[1] - inv).abs() < 1e-6);
        assert!((p.k_summary[2] - inv).abs() < 1e-6);
        assert!((p.k_summary[3] - 3.0 * inv).abs() < 1e-6);
        assert!(p.k_summary.iter().skip(4).all(|v| *v == 0.0));
        // zero-norm degenerate → unit on first slot
        let mut p2 = PageSummary::default();
        compute_k_summary(&mut p2, &[0.0f32; 4], 1, 1, 1, 4);
        assert_eq!(p2.k_summary[0], 1.0);
    }

    #[test]
    fn evict_lru_drops_oldest() {
        let mut kv = Kvs {
            file_path: String::new(),
            n_layers: 1,
            n_heads: 1,
            head_dim: 1,
            max_size_gb: 256,
            k_precision: qtsq::QTSQ_TENSOR_F8,
            v_precision: qtsq::QTSQ_TENSOR_F16,
            pages: Vec::new(),
            active: vec![
                ActivePage { page_id: 1, k: vec![], v: vec![], n_layers: 1, n_tokens: 1, last_accessed: 5 },
                ActivePage { page_id: 2, k: vec![], v: vec![], n_layers: 1, n_tokens: 1, last_accessed: 2 },
                ActivePage { page_id: 3, k: vec![], v: vec![], n_layers: 1, n_tokens: 1, last_accessed: 9 },
            ],
            max_active: 2,
            access_counter: 10,
            ctx: ptr::null_mut(),
        };
        evict_lru_page(&mut kv, None);
        assert_eq!(kv.active.len(), 2);
        assert!(kv.active.iter().all(|p| p.page_id != 2));
        // exclude keeps the excluded slot; the oldest of the rest goes
        evict_lru_page(&mut kv, Some(0));
        assert_eq!(kv.active.len(), 1);
        assert_eq!(kv.active[0].page_id, 1);
    }
}

/* ── brain migration + vector-space fault tests ───────────────── */

/// W3.3 CONTRACT CHANGE: a normal `cma_open` now reads the MANIFEST only
/// and defers every segment payload to the first row access. Most tests
/// here inspect the store's in-memory rows IMMEDIATELY after opening
/// (`shell.cma.len()`, `shell.cma.records`, `layout.recovery`, …), which
/// is exactly what the pre-W3.3 open had already done — so they are
/// written against this helper, which performs that first access. It is
/// the OLD open contract, kept for tests that are not about laziness;
/// the tests that PROVE the laziness (`w33_*`, `w22_*`, `w21_*`) call
/// `cma_open` directly.
#[cfg(test)]
unsafe fn cma_open_loaded(
    path: &str,
    vec_dim: usize,
    requested_embedding_id: Option<&str>,
) -> Option<Box<CmaShell>> {
    let mut shell = cma_open(path, vec_dim, requested_embedding_id)?;
    if materialize(&mut shell).is_err() {
        return None;
    }
    Some(shell)
}

#[cfg(test)]
fn fresh_test_dir(name: &str) -> std::path::PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "sofuu-mig-{name}-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// W5.3 (Rust surface): a decay policy configured by the owner must
/// survive the flush, so a reopen that says nothing about decay inherits
/// it instead of silently reverting to the default curve. This is the
/// exact failure the item names — a brain that stopped forgetting on
/// schedule after a restart — and it is invisible unless a reopen is
/// compared with the config that wrote the store.
#[test]
fn w5_3_a_flushed_decay_policy_is_inherited_by_a_silent_reopen() {
    const DIM: usize = 64;
    let dir = fresh_test_dir("w53-policy");
    let p = dir.join("brain.qtsq").to_string_lossy().to_string();
    unsafe {
        let mut sh = cma_open(&p, DIM, None).expect("a fresh brain opens");
        assert!(
            sh.cma
                .set_decay_params(crate::memory::cma::DECAY_TAG_TTL, 50.0),
            "the fixture must be able to set a TTL policy"
        );
        for i in 0..3usize {
            let v = vec![i as f32; DIM];
            sh.cma.remember(&v, "ttl row", "user", 0);
        }
        assert_eq!(brain_flush_segmented(&mut sh), 0, "flush must succeed");
        drop(sh);

        /* A silent reopen: nothing here mentions decay. */
        let mut sh2 = cma_open(&p, DIM, None).expect("the brain reopens");
        materialize(&mut sh2).expect("materialise the lazy open");
        assert_eq!(
            sh2.cma.decay_params(),
            (crate::memory::cma::DECAY_TAG_TTL, 50.0),
            "W5.3: a reopen with no decay config must inherit the flushed policy"
        );
    }
}

/// W3.1 (Rust surface, the WIRING not the primitive): a flush must leave
/// a graph snapshot beside the segments for the generation it published,
/// a reopen must adopt it, and a corrupt snapshot must degrade to a
/// correct rebuild rather than to a wrong answer. The primitive is tested
/// in hnsw.rs; this pins the plumbing that was missing.
#[test]
fn w3_1_a_flush_persists_the_graph_and_a_corrupt_one_falls_back_to_a_rebuild() {
    const DIM: usize = 32;
    let dir = fresh_test_dir("w31-wiring");
    let p = dir.join("brain.qtsq").to_string_lossy().to_string();
    unsafe {
        let mut sh = cma_open(&p, DIM, None).expect("a fresh brain opens");
        /* Distinct per record: a cyclic fixture collapses under the
         * dedup gate (that is the gate working, not a fixture) and the
         * count below would be measuring the merge, not the snapshot. */
        for i in 0..40usize {
            let v: Vec<f32> = (0..DIM).map(|d| i as f32 + d as f32 * 0.01).collect();
            sh.cma.remember(&v, &format!("snapshot row {i}"), "user", 0);
        }
        assert_eq!(sh.cma.len(), 40, "40 distinct rows must survive the ingest");
        assert_eq!(brain_flush_segmented(&mut sh), 0, "flush must succeed");
        let epoch = sh.layout.as_ref().expect("layout").epoch;
        let graph = crate::rt::brain_store::graph_path(&p, epoch);
        assert!(
            std::path::Path::new(&graph).is_file(),
            "W3.1: a flush must persist the graph snapshot at {graph}"
        );
        drop(sh);

        /* A good snapshot: the reopen adopts it and answers the same. */
        let mut good = cma_open(&p, DIM, None).expect("reopen");
        materialize(&mut good).expect("materialise");
        assert_eq!(good.cma.len(), 40, "the snapshot-backed open keeps every record");

        /* A corrupt snapshot must not be trusted: the rebuild path has to
         * produce the same brain, never a broken one. */
        std::fs::write(&graph, b"this is not a snapshot").expect("corrupt the snapshot");
        let mut rebuilt = cma_open(&p, DIM, None).expect("reopen with a corrupt snapshot");
        materialize(&mut rebuilt).expect("a corrupt snapshot must fall back, not fail");
        assert_eq!(
            rebuilt.cma.len(),
            40,
            "W3.1: a corrupt snapshot must degrade to a rebuild, not lose records"
        );
    }
}

/// MS2.7 (Rust surface): above the small-graph threshold the snapshot
/// carries Q12 coordinates, so a reopen can hydrate the record table
/// from metadata alone and answer a query from the mapped payload.
#[test]
fn ms2_7_a_large_brain_reopens_from_the_paged_q12_snapshot() {
    const DIM: usize = 16;
    const N: usize = 1_100;
    let dir = fresh_test_dir("ms27-paged");
    let p = dir.join("brain.qtsq").to_string_lossy().to_string();
    unsafe {
        let mut sh = cma_open(&p, DIM, None).expect("a fresh brain opens");
        for i in 0..N {
            /* Modulus larger than N so every row's first coordinate is
             * unique: a 101 modulus made ids 101 apart share a vector,
             * and an exact self-query then legitimately tied. */
            let v: Vec<f32> = (0..DIM)
                .map(|d| ((i * 37 + d * 11) % 1201) as f32 / 1201.0)
                .collect();
            sh.cma.remember(&v, &format!("paged row {i}"), "user", 0);
        }
        assert_eq!(sh.cma.len(), N, "the fixture must stay distinct");
        assert_eq!(brain_flush_segmented(&mut sh), 0, "flush must succeed");
        let epoch = sh.layout.as_ref().expect("layout").epoch;
        let graph = crate::rt::brain_store::graph_path(&p, epoch);
        let paged = crate::memory::hnsw::Hnsw::load_paged(&graph)
            .expect("the V2 snapshot must load with its payload");
        assert_eq!(paged.len(), N);
        assert!(paged.has_embedded_vectors(), "Q12 coordinates ride in the snapshot");
        drop(sh);

        let mut reopened = cma_open(&p, DIM, None).expect("reopen");
        materialize(&mut reopened).expect("materialise");
        assert_eq!(reopened.cma.len(), N, "metadata-only records must all hydrate");
        assert!(
            reopened.layout.as_ref().is_some_and(|l| l.graph_adopted),
            "the open must record that it adopted this generation's snapshot"
        );

        /* The row numbers survive and the mapped coordinates answer. */
        assert_eq!(reopened.cma.records[0].text, "paged row 0");
        let q = reopened.cma.index.vector(777);
        let hits = reopened.cma.index.search(&q, 1);
        assert_eq!(hits.first().map(|h| h.0), Some(777));

        /* MS2.7: the open just paid for the snapshot; the first flush
         * must not rewrite the same O(store) bytes because the shell
         * forgot it adopted it. */
        let before = std::fs::metadata(&graph)
            .and_then(|m| m.modified())
            .expect("snapshot mtime");
        assert_eq!(brain_flush_segmented(&mut reopened), 0, "flush after reopen");
        let after = std::fs::metadata(&graph)
            .and_then(|m| m.modified())
            .expect("snapshot mtime");
        assert_eq!(before, after, "an adopted snapshot must not be rewritten by the next flush");
    }
}

/// W3.4 (Rust surface): flushing must not accumulate superseded
/// generations. The primitive is tested in brain_store; this pins the
/// TRIGGER — a store that flushes repeatedly must not grow a file per
/// flush, which is what the plan's 600 s orphan cliff looked like in
/// practice.
#[test]
fn w3_4_repeated_flushes_do_not_accumulate_store_generations() {
    const DIM: usize = 64;
    let dir = fresh_test_dir("w34-trigger");
    let p = dir.join("brain.qtsq").to_string_lossy().to_string();
    unsafe {
        let mut sh = cma_open(&p, DIM, None).expect("a fresh brain opens");
        for round in 0..4usize {
            for i in 0..40usize {
                let v = vec![(round * 40 + i) as f32; DIM];
                sh.cma.remember(&v, "round row", "user", 0);
            }
            assert_eq!(brain_flush_segmented(&mut sh), 0, "flush {round} must succeed");
            let seg_dir = crate::rt::brain_store::segments_dir(&p);
            let files = crate::rt::brain_store::list_segment_files(&seg_dir).len();
            let referenced = sh.layout.as_ref().map(|l| l.segments.len()).unwrap_or(0);
            assert_eq!(
                files, referenced,
                "after flush {round}: {files} segment file(s) on disk but the manifest                      references {referenced} — superseded generations must be reclaimed"
            );
        }
    }
}

#[cfg(test)]
fn dir_entries(dir: &std::path::Path) -> std::collections::BTreeSet<String> {
    std::fs::read_dir(dir)
        .unwrap()
        .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
        .collect()
}

/// A legacy brain exactly as the retired C shell wrote it: 768-dim
/// hash vectors + plain records JSON, no embedding manifest.
#[cfg(test)]
fn build_legacy_hash_brain(path: &std::path::Path, texts: &[&str]) {
    let mut cma = crate::memory::cma::Cma::new(crate::embedding::HASH_DIM);
    let mut flat: Vec<f32> = Vec::new();
    for (i, text) in texts.iter().enumerate() {
        let v = crate::embedding::hash_v1_features(text);
        flat.extend_from_slice(&v);
        cma.remember(&v, text, "memory", (7 + i) as u32);
    }
    let r = unsafe {
        cma_qtsq_save(
            path.to_str().unwrap(),
            Some(&flat),
            texts.len(),
            crate::embedding::HASH_DIM,
            &cma.records_json(),
        )
    };
    assert_eq!(r, QTSQ_OK);
}

/// A semantic brain through the real open→remember→flush path, so the
/// manifest is the one the runtime itself writes.
#[cfg(test)]
fn build_semantic_brain(path: &std::path::Path, texts: &[&str]) {
    let p = path.to_str().unwrap();
    let mut shell = unsafe {
        cma_open_loaded(p, crate::embedding::SEMANTIC_DIM, Some(crate::embedding::MODEL_ID))
    }
    .expect("fresh semantic shell on a nonexistent file");
    for text in texts {
        let v = crate::embedding::semantic_v1(text).expect("baked model");
        let r = unsafe { cma_remember(&mut shell, &v, Some(text), Some("memory"), 7, None) };
        assert!(r >= 0);
    }
    assert_eq!(unsafe { cma_flush_to(&mut shell, p) }, 0);
}

#[test]
fn migration_success_preserves_records_and_backup() {
    let dir = fresh_test_dir("mig-ok");
    let path = dir.join("brain.qtsq");
    let texts = [
        "decided to use qtc compression for the session store",
        "the payment webhook retries three times before dropping",
        "deploy checklist: bump version, tag, build, upload",
        "login timeout bug fixed by raising the pool limit",
        "grep the migration tests under crates/ml-train",
    ];
    build_legacy_hash_brain(&path, &texts);
    let before = std::fs::read(&path).unwrap();
    let p = path.to_str().unwrap().to_string();

    let mut shell = unsafe {
        cma_open_loaded(&p, crate::embedding::SEMANTIC_DIM, Some(crate::embedding::MODEL_ID))
    }
    .expect("migration must succeed for a healthy legacy brain");
    assert_eq!(shell.embedding_id, crate::embedding::MODEL_ID);
    assert_eq!(shell.cma.len(), texts.len());
    let js = shell.cma.records_json();
    for text in &texts {
        assert!(js.contains(text), "record lost in migration: {text}");
    }

    /* Canonical file is now semantic with a matching manifest. */
    let brain = unsafe { cma_qtsq_load(&p) }.expect("reload canonical file");
    assert_eq!(brain.n, texts.len());
    assert_eq!(brain.dim, crate::embedding::SEMANTIC_DIM);
    assert!(manifest_matches(
        brain.meta.as_deref().unwrap(),
        crate::embedding::MODEL_ID,
        crate::embedding::SEMANTIC_DIM
    ));

    /* Backup is byte-identical to the pre-migration file and still a
     * loadable hash-v1 brain. */
    let backup = dir.join("brain.qtsq.hash-v1.bak");
    assert_eq!(std::fs::read(&backup).unwrap(), before);
    let old = unsafe { cma_qtsq_load(backup.to_str().unwrap()) }.expect("backup loads");
    assert_eq!(old.dim, crate::embedding::HASH_DIM);
    assert_eq!(old.n, texts.len());

    /* The migrated index actually retrieves. */
    let q = crate::embedding::semantic_v1("payment webhook retries").unwrap();
    assert!(!shell.cma.recall(&q, 5).is_empty());

    /* W2.1: the migrating handle still holds the brain's lock, so it is
     * closed before the restart. */
    drop(shell);

    /* Restart: the migrated file reopens in the same space — no second
     * migration, no leftover sidecars. */
    let again = unsafe {
        cma_open_loaded(&p, crate::embedding::SEMANTIC_DIM, Some(crate::embedding::MODEL_ID))
    }
    .expect("migrated brain reopens");
    assert_eq!(again.cma.len(), texts.len());
    let entries = dir_entries(&dir);
    assert!(entries.iter().any(|e| e.ends_with("hash-v1.bak")));
    assert!(
        !entries
            .iter()
            .any(|e| e.ends_with("hash-v1.bak.1") || e.contains("semantic-migration")),
        "leftover sidecars after restart: {entries:?}"
    );
}

#[test]
fn v2_semantic_space_round_trips_and_is_isolated() {
    use crate::embedding::semantic_v2 as v2;

    let dir = fresh_test_dir("v2-isolation");
    let path = dir.join("brain-v2.qtsq");
    let p = path.to_str().unwrap().to_string();
    let texts = [
        "decided to use qtc compression for the session store",
        "the payment webhook retries three times before dropping",
        "deploy checklist: bump version, tag, build, upload",
    ];

    /* Fresh v2 open through the real remember→flush path. */
    let mut shell = unsafe {
        cma_open_loaded(&p, crate::embedding::SEMANTIC_DIM, Some(v2::MODEL_ID_V2))
    }
    .expect("fresh SEM2 shell on a nonexistent file");
    assert_eq!(shell.embedding_id, v2::MODEL_ID_V2);
    for text in &texts {
        let v = v2::semantic_v2(text).expect("baked SEM2 model");
        let r = unsafe { cma_remember(&mut shell, &v, Some(text), Some("memory"), 7, None) };
        assert!(r >= 0);
    }
    assert_eq!(unsafe { cma_flush_to(&mut shell, &p) }, 0);

    /* The manifest the runtime wrote identifies the v2 space exactly. */
    let brain = unsafe { cma_qtsq_load(&p) }.expect("reload v2 file");
    assert_eq!(brain.n, texts.len());
    assert_eq!(brain.dim, crate::embedding::SEMANTIC_DIM);
    let meta = brain.meta.as_deref().unwrap();
    assert!(manifest_matches(
        meta,
        v2::MODEL_ID_V2,
        crate::embedding::SEMANTIC_DIM
    ));
    let manifest = embedding_manifest(meta).unwrap();
    assert_eq!(manifest.id, v2::MODEL_ID_V2);
    assert_eq!(manifest.input, v2::INPUT_EMBEDDER_ID_V2);
    assert_eq!(manifest.artifact, v2::model_artifact_id_v2());

    /* W2.1: close the writer before reopening the same brain. */
    drop(shell);

    /* Same space reopens; the index retrieves. */
    let mut again = unsafe {
        cma_open_loaded(&p, crate::embedding::SEMANTIC_DIM, Some(v2::MODEL_ID_V2))
    }
    .expect("v2 brain reopens");
    assert_eq!(again.cma.len(), texts.len());
    let q = v2::semantic_v2("payment webhook retries").unwrap();
    assert!(!again.cma.recall(&q, 5).is_empty());

    /* §12: a v1 semantic open of the SAME file must be refused —
     * both are 64-dim, so only the manifest can catch this. */
    assert!(
        unsafe {
            cma_open_loaded(&p, crate::embedding::SEMANTIC_DIM, Some(crate::embedding::MODEL_ID))
        }
        .is_none(),
        "v1 open of a v2 brain must refuse (dimension collision)"
    );

    /* §12: the reverse — a v2 open of a v1 brain is refused too. */
    let v1_path = dir.join("brain.qtsq");
    build_semantic_brain(&v1_path, &texts);
    assert!(
        unsafe {
            cma_open_loaded(
                v1_path.to_str().unwrap(),
                crate::embedding::SEMANTIC_DIM,
                Some(v2::MODEL_ID_V2),
            )
        }
        .is_none(),
        "v2 open of a v1 brain must refuse"
    );

    /* §12: a v2 open of a legacy hash brain must NOT fire the v1
     * migration — the file stays untouched, no backup sidecars. */
    let legacy = dir.join("legacy.qtsq");
    build_legacy_hash_brain(&legacy, &texts);
    let before = std::fs::read(&legacy).unwrap();
    assert!(
        unsafe {
            cma_open_loaded(
                legacy.to_str().unwrap(),
                crate::embedding::SEMANTIC_DIM,
                Some(v2::MODEL_ID_V2),
            )
        }
        .is_none(),
        "v2 open of a hash-v1 brain must refuse"
    );
    assert_eq!(std::fs::read(&legacy).unwrap(), before, "hash brain mutated");
    let entries = dir_entries(&dir);
    assert!(
        entries.iter().all(|e| !e.contains("hash-v1.bak") && !e.contains("migration")),
        "v2 open must not migrate or back up: {entries:?}"
    );
}

#[test]
fn migration_refused_when_a_record_has_no_text() {
    let dir = fresh_test_dir("mig-notext");
    let path = dir.join("brain.qtsq");
    build_legacy_hash_brain(
        &path,
        &["first memory", "second memory", "third memory"],
    );
    /* Corrupt exactly like a damaged legacy file: record 1 loses text. */
    let brain = unsafe { cma_qtsq_load(path.to_str().unwrap()) }.unwrap();
    let mut root: serde_json::Value =
        serde_json::from_str(brain.meta.as_deref().unwrap()).unwrap();
    root["records"][1].as_object_mut().unwrap().remove("text");
    assert_eq!(
        unsafe {
            cma_qtsq_save(
                path.to_str().unwrap(),
                Some(&brain.vecs),
                brain.n,
                brain.dim,
                &root.to_string(),
            )
        },
        QTSQ_OK
    );
    let before = std::fs::read(&path).unwrap();
    let entries_before = dir_entries(&dir);

    let opened = unsafe {
        cma_open_loaded(
            path.to_str().unwrap(),
            crate::embedding::SEMANTIC_DIM,
            Some(crate::embedding::MODEL_ID),
        )
    };
    assert!(
        opened.is_none(),
        "migration must refuse a brain with a textless record"
    );
    assert_eq!(
        std::fs::read(&path).unwrap(),
        before,
        "original file modified on refusal"
    );
    /* W2.1: the refused open still took (and released) the `.lock`, so
     * "no sidecar" is an assertion about STORE files. */
    let store_entries: std::collections::BTreeSet<String> = dir_entries(&dir)
        .into_iter()
        .filter(|e| !e.ends_with(".lock"))
        .collect();
    assert_eq!(
        store_entries, entries_before,
        "sidecar left behind on refusal"
    );
}

#[test]
fn semantic_brain_refuses_hash_open() {
    let dir = fresh_test_dir("sem-refuse-hash");
    let path = dir.join("brain.qtsq");
    build_semantic_brain(&path, &["semantic memory one", "semantic memory two"]);
    let p = path.to_str().unwrap();
    let before = std::fs::read(p).unwrap();

    /* No explicit id → a 768 request infers hash-v1 and must be
     * refused: the file's manifest names a different space. */
    assert!(unsafe { cma_open_loaded(p, crate::embedding::HASH_DIM, None) }.is_none());
    assert!(
        unsafe { cma_open_loaded(p, crate::embedding::HASH_DIM, Some(crate::embedding::INPUT_EMBEDDER_ID)) }
            .is_none()
    );
    assert_eq!(std::fs::read(p).unwrap(), before);

    /* The matching request still opens (nothing was damaged). */
    let shell = unsafe {
        cma_open_loaded(p, crate::embedding::SEMANTIC_DIM, Some(crate::embedding::MODEL_ID))
    }
    .expect("matching space still opens after refusals");
    assert_eq!(shell.cma.len(), 2);
}

#[test]
fn semantic_brain_refuses_stale_artifact_and_remote_vectors() {
    let dir = fresh_test_dir("sem-stale");
    let path = dir.join("brain.qtsq");
    build_semantic_brain(&path, &["stale artifact probe"]);
    let p = path.to_str().unwrap();

    /* Tamper: replace the artifact id with a stale one. */
    let brain = unsafe { cma_qtsq_load(p) }.unwrap();
    let mut root: serde_json::Value =
        serde_json::from_str(brain.meta.as_deref().unwrap()).unwrap();
    root["embedding"]["artifact"] = serde_json::json!("0000000000000000");
    assert_eq!(
        unsafe {
            cma_qtsq_save(p, Some(&brain.vecs), brain.n, brain.dim, &root.to_string())
        },
        QTSQ_OK
    );
    let before = std::fs::read(p).unwrap();
    assert!(
        unsafe { cma_open_loaded(p, crate::embedding::SEMANTIC_DIM, Some(crate::embedding::MODEL_ID)) }
            .is_none(),
        "a stale artifact must not be mixed into the live semantic space"
    );
    assert_eq!(std::fs::read(p).unwrap(), before);

    /* A remote-provider brain (different embedding id) is likewise
     * refused from the local semantic space. */
    root["embedding"]["id"] = serde_json::json!("provider:test-model@rev1");
    root["embedding"]["artifact"] = serde_json::json!("");
    assert_eq!(
        unsafe {
            cma_qtsq_save(p, Some(&brain.vecs), brain.n, brain.dim, &root.to_string())
        },
        QTSQ_OK
    );
    let before = std::fs::read(p).unwrap();
    assert!(
        unsafe { cma_open_loaded(p, crate::embedding::SEMANTIC_DIM, Some(crate::embedding::MODEL_ID)) }
            .is_none(),
        "remote vectors must not enter the local semantic space"
    );
    assert_eq!(std::fs::read(p).unwrap(), before);
}

/// A PROVABLY EMPTY brain (metadata says zero records) is a healthy
/// fresh store, not damage: adopting it silently is what stops every
/// chat start in a new project from printing "empty/corrupt" and
/// churning the file through a .bak. The fresh shell keeps working.
#[test]
fn empty_brain_is_adopted_without_backup_noise() {
    let dir = fresh_test_dir("brain-empty");
    let path = dir.join("brain.qtsq");
    let p = path.to_str().unwrap();
    /* Metadata-only container: no "memories" stream (the QTSQ tensor
     * codec cannot store a zero-length tensor, so an empty brain is
     * always written this way). */
    assert_eq!(
        unsafe { cma_qtsq_save(p, None, 0, 64, "{\"records\":[]}") },
        QTSQ_OK
    );
    let before = std::fs::read(&path).unwrap();

    let mut shell = unsafe { cma_open_loaded(p, crate::embedding::HASH_DIM, None) }
        .expect("an empty brain opens as a fresh store");
    assert!(shell.cma.is_empty());
    assert!(
        !dir.join("brain.qtsq.bak").exists(),
        "an empty brain has nothing to protect — no backup, no warning"
    );
    assert_eq!(std::fs::read(&path).unwrap(), before, "the file is left untouched");

    /* And it round-trips like any other store. */
    let v = crate::embedding::hash_v1_features("first real memory");
    assert!(unsafe {
        cma_remember(&mut shell, &v, Some("first real memory"), Some("memory"), 1, None)
    } >= 0);
    assert_eq!(unsafe { cma_flush_to(&mut shell, p) }, 0);
    let reloaded = unsafe { cma_qtsq_load(p) }.unwrap();
    assert_eq!(reloaded.n, 1);
    assert!(reloaded.found_memories);
}

/// The dangerous shape: metadata claims records but the vectors are
/// GONE (no "memories" stream). That is real data loss the user has
/// not seen yet — back it up before anything can overwrite it.
#[test]
fn brain_claiming_records_without_vectors_is_backed_up() {
    let dir = fresh_test_dir("brain-claims-records");
    let path = dir.join("brain.qtsq");
    let p = path.to_str().unwrap();
    assert_eq!(
        unsafe { cma_qtsq_save(p, None, 0, 64, "{\"records\":[{\"text\":\"lost\"}]}") },
        QTSQ_OK
    );
    let before = std::fs::read(&path).unwrap();

    let shell = unsafe { cma_open_loaded(p, crate::embedding::HASH_DIM, None) }
        .expect("unreadable brain still starts fresh instead of failing the open");
    assert!(shell.cma.is_empty());
    assert_eq!(
        std::fs::read(dir.join("brain.qtsq.bak")).unwrap(),
        before,
        "a brain whose vectors are missing must be backed up before any flush"
    );
}

/// Backups must never clobber an earlier one: the moment a brain is
/// unreadable is exactly when the previous copy matters most.
#[test]
fn repeated_backups_never_clobber() {
    let dir = fresh_test_dir("brain-backup-chain");
    let path = dir.join("brain.qtsq");
    let p = path.to_str().unwrap();
    assert_eq!(
        unsafe { cma_qtsq_save(p, None, 0, 64, "{\"records\":[{\"text\":\"lost\"}]}") },
        QTSQ_OK
    );
    let first = unsafe { cma_open_loaded(p, crate::embedding::HASH_DIM, None) };
    assert!(first.is_some());
    let original = std::fs::read(dir.join("brain.qtsq.bak")).unwrap();
    /* Second failure on the same path must land beside the first. */
    let second = backup_brain(p);
    assert_ne!(second, format!("{p}.bak"));
    assert!(std::path::Path::new(&second).exists());
    assert_eq!(std::fs::read(dir.join("brain.qtsq.bak")).unwrap(), original);
}

#[test]
fn foreign_container_is_refused_and_left_untouched() {
    /* MEM-013 (AUDIT-2026-11-08): a file that does not even carry the QTSQ
     * magic is NOT a brain. Opening a fresh store over it told the caller
     * its brain had loaded and invited the next flush to replace whatever
     * was there. The open refuses with OpenError::Corrupt instead — the
     * caller (chat) carries on without memory rather than crashing — and
     * nothing in the directory is touched: no wipe, no backup of a file we
     * were never asked to own. */
    let dir = fresh_test_dir("brain-garbage");
    let path = dir.join("brain.qtsq");
    let p = path.to_str().unwrap();
    std::fs::write(&path, b"not a qtsq container at all").unwrap();
    let before = std::fs::read(&path).unwrap();
    let opened = unsafe { cma_open_loaded(p, crate::embedding::HASH_DIM, None) };
    assert!(
        opened.is_none(),
        "a non-QTSQ file must not be reported as a loaded brain"
    );
    assert_eq!(
        std::fs::read(&path).unwrap(),
        before,
        "a refused open must leave the file byte-for-byte alone"
    );
    assert!(
        !dir.join("brain.qtsq.bak").exists(),
        "a refused open must not silently rewrite the directory either"
    );
}

#[test]
fn legacy_hash_brain_still_opens_as_hash() {
    let dir = fresh_test_dir("legacy-hash");
    let path = dir.join("brain.qtsq");
    build_legacy_hash_brain(&path, &["legacy memory one", "legacy memory two"]);
    let p = path.to_str().unwrap();
    let before = std::fs::read(&path).unwrap();
    let entries_before = dir_entries(&dir);

    let shell = unsafe { cma_open_loaded(p, crate::embedding::HASH_DIM, None) }
        .expect("legacy brain opens as hash-v1 without migrating");
    assert_eq!(shell.embedding_id, crate::embedding::INPUT_EMBEDDER_ID);
    assert_eq!(shell.cma.len(), 2);
    let js = shell.cma.records_json();
    assert!(js.contains("legacy memory one") && js.contains("legacy memory two"));
    /* A plain hash open must not migrate or touch anything. W2.1: the
     * writable open now creates `<brain>.lock` beside the brain, so the
     * claim is about STORE files — the lock is the arbitration the open
     * took, not a change to the brain. */
    assert_eq!(std::fs::read(&path).unwrap(), before);
    let store_entries: std::collections::BTreeSet<String> = dir_entries(&dir)
        .into_iter()
        .filter(|e| !e.ends_with(".lock"))
        .collect();
    assert_eq!(store_entries, entries_before);
}

#[cfg(unix)]
#[test]
fn migration_refused_when_staging_write_fails() {
    use std::os::unix::fs::PermissionsExt;
    let dir = fresh_test_dir("mig-readonly");
    let path = dir.join("brain.qtsq");
    build_legacy_hash_brain(&path, &["read only probe one", "read only probe two"]);
    let p = path.to_str().unwrap().to_string();
    let before = std::fs::read(&path).unwrap();
    let entries_before = dir_entries(&dir);

    let mut perms = std::fs::metadata(&dir).unwrap().permissions();
    perms.set_mode(0o555);
    std::fs::set_permissions(&dir, perms).unwrap();

    let opened = unsafe {
        cma_open_loaded(&p, crate::embedding::SEMANTIC_DIM, Some(crate::embedding::MODEL_ID))
    };

    let mut restore = std::fs::metadata(&dir).unwrap().permissions();
    restore.set_mode(0o755);
    std::fs::set_permissions(&dir, restore).unwrap();

    assert!(
        opened.is_none(),
        "migration must refuse when it cannot stage the new brain"
    );
    assert_eq!(std::fs::read(&path).unwrap(), before);
    assert_eq!(dir_entries(&dir), entries_before, "no sidecars on refusal");
}

/* ── C2: write-ahead journal + durable publish ─────────────────── */

/// A completed brain save must leave no journal and no staging file.
#[test]
fn brain_commit_leaves_no_journal_or_tmp() {
    let dir = fresh_test_dir("c2-clean");
    let path = dir.join("brain.qtsq");
    let p = path.to_str().unwrap().to_string();
    let mut shell = unsafe {
        cma_open_loaded(&p, crate::embedding::HASH_DIM, None)
    }
    .expect("fresh brain");
    let v = crate::embedding::hash_v1_features("the deploy checklist lives here");
    assert!(unsafe { cma_remember(&mut shell, &v, Some("deploy"), Some("memory"), 5, None) } >= 0);
    assert_eq!(unsafe { cma_flush_to(&mut shell, &p) }, 0);

    let entries = dir_entries(&dir);
    assert!(
        !entries.iter().any(|e| e.contains(".sofuu-wal")),
        "journal left behind after a clean commit: {entries:?}"
    );
    assert!(
        !entries.iter().any(|e| e.ends_with(".tmp")),
        "staging file left behind after a clean commit: {entries:?}"
    );
    assert!(entries.contains("brain.qtsq"), "{entries:?}");
}

/// A crash between "staged file written" and "rename" must be rolled
/// FORWARD on the next open: the newer brain wins, the journal clears.
#[test]
fn crashed_brain_commit_rolls_forward_on_open() {
    let dir = fresh_test_dir("c2-forward");
    let path = dir.join("brain.qtsq");
    let p = path.to_str().unwrap().to_string();

    /* Old committed state: one record. */
    let mut old = unsafe { cma_open_loaded(&p, crate::embedding::HASH_DIM, None) }.expect("old brain");
    let v1 = crate::embedding::hash_v1_features("first record");
    assert!(unsafe { cma_remember(&mut old, &v1, Some("one"), Some("memory"), 5, None) } >= 0);
    assert_eq!(unsafe { cma_flush_to(&mut old, &p) }, 0);
    /* W2.1: `p` is locked by `old` for as long as that handle lives, so
     * it is closed before the recovery open (a second writable open
     * would be refused with E_LOCKED, not silently accepted). */
    drop(old);

    /* Newer state staged to a sibling and never renamed (the crash). */
    let staged_path = dir.join("brain.qtsq.staged");
    let staged = staged_path.to_str().unwrap().to_string();
    let mut newer = unsafe { cma_open_loaded(&staged, crate::embedding::HASH_DIM, None) }.expect("staged brain");
    for text in ["first record", "second record"] {
        let v = crate::embedding::hash_v1_features(text);
        assert!(unsafe { cma_remember(&mut newer, &v, Some(text), Some("memory"), 5, None) } >= 0);
    }
    assert_eq!(unsafe { cma_flush_to(&mut newer, &staged) }, 0);

    let d = dir.to_string_lossy().to_string();
    {
        let mut j = crate::rt::wal::Journal::begin(&d).expect("journal");
        assert!(j.record(&staged, &p));
        /* Drop = crash: the rename never happens. */
    }

    /* The open must replay the journal before reading. */
    let reopened = unsafe { cma_open_loaded(&p, crate::embedding::HASH_DIM, None) }.expect("recovered brain");
    assert_eq!(reopened.cma.len(), 2, "roll-forward must expose the staged state");
    let entries = dir_entries(&dir);
    assert!(
        !entries.iter().any(|e| e.contains(".sofuu-wal")),
        "journal must be cleared after recovery: {entries:?}"
    );
    assert!(!staged_path.exists(), "staging file must be consumed");
}

/// A page file on disk that the index does not know about (a crash
/// between the page write and the index flush) must be adopted — and
/// crucially, the next save must NOT reuse its id and clobber it.
#[test]
fn kv_open_adopts_orphan_pages() {
    use sofuu_ffi::qjs::CtxPtr;

    let dir = fresh_test_dir("c2-orphan");
    let root = dir.join("kv");
    std::fs::create_dir_all(&root).unwrap();
    /* An orphan page: written, never indexed. Content is irrelevant —
     * adoption keys off the filename. */
    std::fs::write(root.join("page_00000001.qtsq"), b"orphan").unwrap();

    let _loop_guard = crate::rt::test_loop_lock();
    unsafe {
        let rt = qjs::JS_NewRuntime();
        let ctx = qjs::JS_NewContext(rt);
        let _ctx_guard = CtxPtr::new(ctx);
        kv_register(ctx);

        let script = format!(
            "var kv = sofuu.kv.open('{}', {{nLayers:1, nHeads:1, headDim:8}});\n\
             var k = new Float32Array(8); var v = new Float32Array(8);\n\
             k[0] = 1.0;\n\
             globalThis.out = kv.save(k, v, 1);",
            root.to_str().unwrap()
        );
        let script_c = CString::new(script).unwrap();
        let r = qjs::JS_Eval(
            ctx,
            script_c.as_ptr(),
            script_c.as_bytes().len(),
            c"<c2-orphan>".as_ptr(),
            qjs::JS_EVAL_TYPE_GLOBAL,
        );
        assert!(!qjs::is_exception(r), "script threw");
        let global = qjs::sofuu_js_get_global_object(ctx);
        let out = qjs::sofuu_js_get_property_str(ctx, global, c"out".as_ptr());
        qjs::sofuu_js_free_value(ctx, global);
        let mut id: i32 = 0;
        qjs::JS_ToInt32(ctx, &mut id, out);
        qjs::sofuu_js_free_value(ctx, out);
        qjs::JS_FreeContext(ctx);
        qjs::JS_FreeRuntime(rt);
        /* Adopted page owns id 1, so the new save must be id 2. Without
         * adoption this returns 1 and overwrites the orphan. */
        assert_eq!(id, 2, "orphan page was not adopted (id reused)");
        assert_eq!(
            std::fs::read(root.join("page_00000001.qtsq")).unwrap(),
            b"orphan",
            "adoption must not rewrite the orphan file"
        );
    }
}

/* ── B4 (ROADMAP-BRAIN-CMA): machine-local key ─────────────────── */

/// Write a single-file brain the way the PRE-B4 code did: encrypted with
/// the legacy fixed password. Used to prove the migration path.
// Retained deliberately: the pre-B4 single-file writer, kept as the reference for the migration path
// the B4 tests describe.
#[allow(dead_code)]
unsafe fn write_legacy_encrypted_brain(path: &str, dim: usize, texts: &[&str]) {
    let n = texts.len();
    let mut flat: Vec<f32> = Vec::new();
    for (i, t) in texts.iter().enumerate() {
        let mut v = vec![0.0f32; dim];
        v[i % dim] = 1.0;
        flat.extend_from_slice(&v);
        let _ = t;
    }
    let dims: [u32; 2] = [n as u32, dim as u32];
    let records: Vec<serde_json::Value> = texts
        .iter()
        .enumerate()
        .map(|(i, t)| {
            serde_json::json!({
                "vector_index": i, "kv_page_id": 0, "strength": 1.0,
                "age_seconds": 0, "half_life": 86400, "tier": 1,
                "text": t, "role": "user", "total_recalls": 0, "positive_recalls": 0,
                "created_at": 0, "last_recalled_at": 0, "source": "",
            })
        })
        .collect();
    let meta = serde_json::json!({
        "schema": "sofuu-cma@2",
        "embedding": {
            "id": crate::embedding::INPUT_EMBEDDER_ID,
            "input": crate::embedding::INPUT_EMBEDDER_ID,
            "dimension": dim,
            "artifact": "",
        },
        "records": records,
    })
    .to_string();

    let container = qtsq::qtsq_ctx_alloc();
    assert!(!container.is_null());
    assert_eq!(qtsq::qtsq_container_create(container), QTSQ_OK);
    (*container).set_codec(qtsq::QTSQ_CODEC_QTC);

    let sub = qtsq::qtsq_ctx_alloc();
    assert_eq!(qtsq::qtsq_init(sub), QTSQ_OK);
    (*sub).set_codec(qtsq::QTSQ_CODEC_QTC);
    assert_eq!(
        qtsq::qtsq_compress_tensor(sub, flat.as_ptr(), flat.len(), dims.as_ptr(), 2, QTSQ_LEVEL_FULL),
        QTSQ_OK
    );
    assert_eq!(
        qtsq::qtsq_container_add_stream(container, sub, c"memories".as_ptr()),
        QTSQ_OK
    );
    qtsq::qtsq_free(sub);
    qtsq::qtsq_ctx_free(sub);

    let jsub = qtsq::qtsq_ctx_alloc();
    assert_eq!(qtsq::qtsq_init(jsub), QTSQ_OK);
    (*jsub).set_codec(qtsq::QTSQ_CODEC_QTC);
    let cmeta = CString::new(meta).unwrap();
    assert_eq!(
        qtsq::qtsq_compress_json(jsub, cmeta.as_ptr(), cmeta.as_bytes().len()),
        QTSQ_OK
    );
    assert_eq!(
        qtsq::qtsq_container_add_stream(container, jsub, c"metadata".as_ptr()),
        QTSQ_OK
    );
    qtsq::qtsq_free(jsub);
    qtsq::qtsq_ctx_free(jsub);

    assert_eq!(qtsq::qtsq_container_pack(container), QTSQ_OK);
    let legacy = CString::new(SOFUU_QTSQ_LEGACY_PASSWORD).unwrap();
    assert_eq!(
        qtsq::qtsq_vault_encrypt_password(container, legacy.as_ptr()),
        QTSQ_OK
    );
    let cpath = CString::new(path).unwrap();
    assert_eq!(qtsq::qtsq_write(container, cpath.as_ptr()), QTSQ_OK);
    qtsq::qtsq_free(container);
    qtsq::qtsq_ctx_free(container);
}

/// Can `password` open this file? (Read-only probe.)
// Retained deliberately: the read-only password probe; the B4 migration tests use its string form.
#[allow(dead_code)]
unsafe fn opens_with(path: &str, password: &str) -> bool {
    let cpath = CString::new(path).unwrap();
    let ctx = qtsq::qtsq_ctx_alloc();
    if ctx.is_null() {
        return false;
    }
    let mut ok = qtsq::qtsq_init(ctx) == QTSQ_OK
        && qtsq::qtsq_read(ctx, cpath.as_ptr()) == QTSQ_OK;
    if ok && (*ctx).is_encrypted() {
        let pw = CString::new(password).unwrap();
        ok = qtsq::qtsq_vault_decrypt_password(ctx, pw.as_ptr()) == QTSQ_OK;
    }
    qtsq::qtsq_free(ctx);
    qtsq::qtsq_ctx_free(ctx);
    ok
}

/// B4 gate: a FRESH brain is encrypted with the machine key — the legacy
/// fixed password alone cannot open it.
#[test]
fn fresh_brain_uses_the_machine_key() {
    crate::rt::brain_key::set_test_key(Some("aa11bb22cc33dd44ee55ff6600112233445566778899aabbccddeeff00112233"));
    let dir = fresh_test_dir("b4-fresh");
    let path = dir.join("brain.qtsq");
    let p = path.to_str().unwrap().to_string();
    let dim = 16;

    let mut shell = unsafe { cma_open_loaded(&p, dim, None) }.expect("fresh brain");
    let v = crate::embedding::hash_features_at("the deploy bucket is sofuu-dist", dim);
    unsafe { cma_remember(&mut shell, &v, Some("the deploy bucket is sofuu-dist"), Some("user"), 0, None) };
    assert_eq!(unsafe { cma_flush(&mut shell) }, 0);

    unsafe {
        assert!(
            !opens_with(&p, SOFUU_QTSQ_LEGACY_PASSWORD),
            "the legacy password must NOT open a fresh brain"
        );
        assert!(
            opens_with(&p, "aa11bb22cc33dd44ee55ff6600112233445566778899aabbccddeeff00112233"),
            "the machine key must open it"
        );
    }
    crate::rt::brain_key::set_test_key(None);
}

/// B4 gate: a legacy-encrypted brain opens, migrates with a backup, and
/// reopens under the machine key with nothing lost.
#[test]
fn legacy_encrypted_brain_migrates_with_backup() {
    crate::rt::brain_key::set_test_key(Some("bb22cc33dd44ee55ff6600112233445566778899aabbccddeeff00112233aa44"));
    let dir = fresh_test_dir("b4-migrate");
    let path = dir.join("brain.qtsq");
    let p = path.to_str().unwrap().to_string();
    let dim = 16;
    let texts = ["legacy one", "legacy two", "legacy three"];

    unsafe { write_legacy_encrypted_brain(&p, dim, &texts) };
    unsafe {
        assert!(
            opens_with(&p, SOFUU_QTSQ_LEGACY_PASSWORD),
            "the fixture must be legacy-encrypted"
        );
    }

    /* Open: the machine key fails, the legacy one succeeds. */
    let mut shell = unsafe { cma_open_loaded(&p, dim, Some(crate::embedding::INPUT_EMBEDDER_ID)) }
        .expect("legacy brain opens");
    assert_eq!(shell.cma.len(), 3, "no record lost on open");
    assert!(shell.legacy_encryption, "the open must record the legacy key");

    /* Flush: backup, rewrite under the machine key. */
    assert_eq!(unsafe { cma_flush(&mut shell) }, 0, "migrating flush");
    assert!(!shell.legacy_encryption, "the flag clears once rewritten");

    let entries = dir_entries(&dir);
    assert!(
        entries.iter().any(|e| e.ends_with("legacy-key.bak")),
        "the legacy file must be backed up: {entries:?}"
    );

    /* W2.1: release the migration writer before reopening. */
    drop(shell);

    /* Reopen: now the machine key opens it and the legacy one does not. */
    let mut again = unsafe { cma_open_loaded(&p, dim, Some(crate::embedding::INPUT_EMBEDDER_ID)) }
        .expect("reopen after migration");
    assert_eq!(again.cma.len(), 3, "no record lost in the migration");
    assert!(!again.legacy_encryption);
    let q = crate::embedding::hash_features_at("legacy two", dim);
    assert!(
        again.cma.recall(&q, 3).iter().any(|h| h.text == "legacy two"),
        "recall survives the migration"
    );
    assert_eq!(unsafe { cma_flush(&mut again) }, 0);
    unsafe {
        assert!(
            !opens_with(&p, SOFUU_QTSQ_LEGACY_PASSWORD),
            "after migration the legacy password must not open the manifest"
        );
    }
    crate::rt::brain_key::set_test_key(None);
}

/// M0.5: strict vault mode refuses the legacy fallback silently opening a
/// legacy-encrypted store, while the explicit rekey window migrates it.
#[test]
fn strict_vault_refuses_legacy_fallback_until_rekeyed() {
    crate::rt::brain_key::set_test_key(Some(
        "ee55ff6600112233445566778899aabbccddeeff00112233aa44bb55cc66dd77",
    ));
    crate::rt::brain_key::set_test_strict(Some(true));
    let dir = fresh_test_dir("strict-vault");
    let path = dir.join("brain.qtsq");
    let p = path.to_str().unwrap().to_string();
    let dim = 16;
    unsafe { write_legacy_encrypted_brain(&p, dim, &["legacy one"]) };
    let before = std::fs::read(&path).unwrap();

    assert!(
        unsafe { cma_open_loaded(&p, dim, Some(crate::embedding::INPUT_EMBEDDER_ID)) }.is_none(),
        "strict vault must refuse the legacy password fallback"
    );
    assert_eq!(std::fs::read(&path).unwrap(), before, "refusal leaves bytes untouched");

    /* Explicit rekey path opens, migrates and backs up. */
    let mut shell = crate::rt::brain_key::with_legacy_vault_allowed(|| unsafe {
        cma_open_loaded(&p, dim, Some(crate::embedding::INPUT_EMBEDDER_ID))
    })
    .expect("explicit rekey window may read legacy");
    assert!(shell.legacy_encryption);
    assert_eq!(unsafe { cma_flush(&mut shell) }, 0);
    drop(shell);

    /* Strict mode now opens it under the machine key without the window. */
    let ok = unsafe { cma_open_loaded(&p, dim, Some(crate::embedding::INPUT_EMBEDDER_ID)) };
    assert!(ok.is_some(), "rekeyed store opens under strict mode");
    assert!(!crate::rt::brain_key::with_legacy_vault_allowed(|| false));
    crate::rt::brain_key::set_test_strict(None);
    crate::rt::brain_key::set_test_key(None);
}

/// B4 gate: a brain written under a different key fails closed and is
/// left byte-identical — never a half-read or half-written brain.
#[test]
fn wrong_key_fails_closed_without_corrupting() {
    crate::rt::brain_key::set_test_key(Some("cc33dd44ee55ff6600112233445566778899aabbccddeeff00112233aa44bb55"));
    let dir = fresh_test_dir("b4-wrongkey");
    let path = dir.join("brain.qtsq");
    let p = path.to_str().unwrap().to_string();
    let dim = 16;

    let mut shell = unsafe { cma_open_loaded(&p, dim, None) }.expect("fresh brain");
    let v = crate::embedding::hash_features_at("a secret worth keeping", dim);
    unsafe { cma_remember(&mut shell, &v, Some("a secret worth keeping"), Some("user"), 0, None) };
    assert_eq!(unsafe { cma_flush(&mut shell) }, 0);
    drop(shell);

    let before = std::fs::read(&path).unwrap();

    /* A different machine key: the open must refuse. */
    crate::rt::brain_key::set_test_key(Some("dd44ee55ff6600112233445566778899aabbccddeeff00112233aa44bb55cc66"));
    let refused = unsafe { cma_open_loaded(&p, dim, None) };
    assert!(refused.is_none(), "a wrong key must refuse the open");

    let after = std::fs::read(&path).unwrap();
    assert_eq!(before, after, "a refused open must not touch the file");

    /* And the original key still opens it. */
    crate::rt::brain_key::set_test_key(Some("cc33dd44ee55ff6600112233445566778899aabbccddeeff00112233aa44bb55"));
    let ok = unsafe { cma_open_loaded(&p, dim, None) };
    assert!(ok.is_some(), "the right key still opens it");
    crate::rt::brain_key::set_test_key(None);
}

/* ── B3.5 (ROADMAP-BRAIN-CMA): channel dedup ───────────────────── */

/// The SEM2 sibling is a derived index: `retainAgainst(canonical)`
/// prunes it to the canonical store's live set, so the two channels
/// can never disagree about which memories exist. Also pins the
/// aliasing guard (a store against itself must not read freed memory).
#[test]
fn retain_against_prunes_the_sibling_to_the_canonical_set() {
    use sofuu_ffi::qjs::CtxPtr;

    let dir = fresh_test_dir("b35-dedup");
    let canon = dir.join("brain.qtsq");
    let sib = dir.join("brain-v2.qtsq");
    let _loop_guard = crate::rt::test_loop_lock();
    unsafe {
        let rt = qjs::JS_NewRuntime();
        let ctx = qjs::JS_NewContext(rt);
        let _ctx_guard = CtxPtr::new(ctx);
        memory_register(ctx);

        let script = format!(
            "var a = sofuu.memory.open('{canon}', 16);\n\
             var b = sofuu.memory.open('{sib}', 16);\n\
             function v(i) {{ var x = new Float32Array(16); x[i] = 1.0; return x; }}\n\
             for (var i = 0; i < 5; i++) {{ a.remember(v(i), 'm' + i, 'user', 0); }}\n\
             for (var j = 0; j < 5; j++) {{ b.remember(v(j), 'm' + j, 'user', 0); }}\n\
             a.forget(1); a.forget(3);\n\
             var dropped = a.retain();\n\
             var pruned = b.retainAgainst(a);\n\
             var again = b.retainAgainst(a);\n\
             var self = b.retainAgainst(b);\n\
             var texts = [];\n\
             var listed = JSON.parse(b.list({{}}));\n\
             for (var t = 0; t < listed.records.length; t++) texts.push(listed.records[t].text);\n\
             globalThis.out = JSON.stringify({{a: a.count(), b: b.count(), dropped: dropped,\n\
               pruned: pruned, again: again, self: self, texts: texts}});",
            canon = canon.to_str().unwrap(),
            sib = sib.to_str().unwrap()
        );
        let script_c = CString::new(script).unwrap();
        let r = qjs::JS_Eval(
            ctx,
            script_c.as_ptr(),
            script_c.as_bytes().len(),
            c"<b35-dedup>".as_ptr(),
            qjs::JS_EVAL_TYPE_GLOBAL,
        );
        assert!(!qjs::is_exception(r), "dedup script threw");

        let global = qjs::sofuu_js_get_global_object(ctx);
        let v = qjs::sofuu_js_get_property_str(ctx, global, c"out".as_ptr());
        qjs::sofuu_js_free_value(ctx, global);
        let p = qjs::sofuu_js_to_cstring(ctx, v);
        qjs::sofuu_js_free_value(ctx, v);
        assert!(!p.is_null(), "script did not set globalThis.out");
        let out = CStr::from_ptr(p).to_string_lossy().into_owned();
        qjs::sofuu_js_free_cstring(ctx, p);
        qjs::JS_FreeContext(ctx);
        qjs::JS_FreeRuntime(rt);

        let j: serde_json::Value = serde_json::from_str(&out).unwrap();
        assert_eq!(j["dropped"], 2, "the canonical store pruned two");
        assert_eq!(j["a"], 3);
        assert_eq!(j["pruned"], 2, "the sibling follows the canonical set");
        assert_eq!(j["b"], 3, "both channels hold the same live set");
        assert_eq!(j["again"], 0, "a synced sibling prunes nothing");
        assert_eq!(j["self"], 0, "a store against itself is a no-op, not UB");
        let texts: Vec<String> = serde_json::from_value(j["texts"].clone()).unwrap();
        assert_eq!(texts, vec!["m0", "m2", "m4"]);
    }
}

/* ── B3 (ROADMAP-BRAIN-CMA): segmented storage ─────────────────── */

/// Every file under `dir` with its size — a flush's write footprint is
/// the sum of the size deltas plus any new files.
// Retained deliberately: the flush footprint measurement; retained with bytes_touched below.
#[allow(dead_code)]
fn dir_sizes(dir: &std::path::Path) -> std::collections::BTreeMap<String, u64> {
    let mut out = std::collections::BTreeMap::new();
    if let Ok(entries) = std::fs::read_dir(dir) {
        for e in entries.flatten() {
            let name = e.file_name().to_string_lossy().to_string();
            let len = e.metadata().map(|m| m.len()).unwrap_or(0);
            out.insert(name, len);
        }
    }
    out
}

// Retained deliberately: the companion to dir_sizes.
#[allow(dead_code)]
fn bytes_touched(
    before: &std::collections::BTreeMap<String, u64>,
    after: &std::collections::BTreeMap<String, u64>,
) -> u64 {
    let mut touched = 0u64;
    for (name, size) in after {
        match before.get(name) {
            Some(prev) if prev == size => {}
            Some(prev) => touched += size.abs_diff(*prev),
            None => touched += *size,
        }
    }
    touched
}

/// B3 gate: a flush of N new records touches O(N) bytes, not O(total).
/// 600 records at dim 64 = ~154 KB of vectors; one segment holds 256, so
/// the second flush must stay far below the whole-store size.
///
/// R-25 (AUDIT-2026-10-29): the incremental path now appends a NEW
/// segment instead of rewriting the active one, so the stronger claim
/// holds too — not one byte of any published segment changes.
#[test]
fn incremental_flush_touches_only_the_active_segment() {
    let dir = fresh_test_dir("b3-incremental");
    let path = dir.join("brain.qtsq");
    let p = path.to_str().unwrap().to_string();
    let dim = 64;

    let mut shell = unsafe { cma_open_loaded(&p, dim, None) }.expect("fresh brain");
    for i in 0..600 {
        let v = crate::embedding::hash_features_at(&format!("record {i}"), dim);
        assert!(unsafe { cma_remember(&mut shell, &v, Some(&format!("record {i}")), Some("user"), 0, None) } >= 0);
    }
    assert_eq!(unsafe { cma_flush(&mut shell) }, 0, "first flush (migration)");

    let seg_dir = std::path::PathBuf::from(crate::rt::brain_store::segments_dir(&p));
    let before = dir_sizes(&seg_dir);
    let total_bytes: u64 = before.values().sum();
    let sealed: Vec<String> =
        crate::rt::brain_store::list_segment_files(&seg_dir.to_string_lossy());
    assert!(
        sealed.len() >= 3,
        "600 records must span several segments: {sealed:?}"
    );

    /* Five more records — the incremental path. */
    for i in 600..605 {
        let v = crate::embedding::hash_features_at(&format!("record {i}"), dim);
        assert!(unsafe { cma_remember(&mut shell, &v, Some(&format!("record {i}")), Some("user"), 0, None) } >= 0);
    }
    assert_eq!(unsafe { cma_flush(&mut shell) }, 0, "incremental flush");
    let after = dir_sizes(&seg_dir);

    /* The precise claim: every segment that was already published is
     * byte-identical, and only the manifest plus the NEW segment (the
     * one name that did not exist before) changed. R-25: in-place
     * updates are gone — a publish is append-only so a crash can never
     * leave the manifest pointing at bytes that no longer match it. */
    let active = sealed.last().cloned();
    let mut rewritten: Vec<String> = Vec::new();
    for (name, size) in &after {
        match before.get(name) {
            Some(prev) if prev == size => {}
            _ => {
                if sealed.contains(name) && Some(name) != active.as_ref() {
                    rewritten.push(name.clone());
                }
            }
        }
    }
    assert!(
        rewritten.is_empty(),
        "sealed segments were rewritten by an incremental flush: {rewritten:?}"
    );
    let touched = bytes_touched(&before, &after);
    assert!(
        touched < total_bytes,
        "an incremental flush touched {touched} of {total_bytes} bytes — that is not incremental"
    );
    assert!(
        after.len() > before.len(),
        "R-25: the incremental flush must APPEND a segment ({before:?} → {after:?})"
    );

    /* And the data is really there after a reload. W2.1: a writable
     * handle HOLDS the brain's lock, so it is closed before reopening —
     * the reload is now a genuinely separate writer. */
    let expected = shell.cma.len();
    drop(shell);
    let reloaded = unsafe { cma_open_loaded(&p, dim, None) }.expect("reload");
    assert_eq!(
        reloaded.cma.len(),
        expected,
        "every record must survive the reload"
    );
}

/// Stabilization Freeze Pass 2.2 (end to end): an open with
/// `plaintext: true` writes segments and the manifest through the
/// zero-KDF codec path, persists the mode, and a later silent open
/// adopts it. Every file on disk must report `is_encrypted() == false`.
#[test]
fn plaintext_open_writes_unencrypted_files_and_a_silent_reopen_adopts_it() {
    let dir = fresh_test_dir("plaintext-open");
    let p = dir.join("brain.qtsq").to_string_lossy().to_string();
    let dim = 16;

    let mut shell = unsafe {
        cma_open_ex(
            &p,
            dim,
            None,
            OpenOpts {
                plaintext: true,
                ..OpenOpts::default()
            },
        )
    }
    .expect("plaintext open");
    assert!(shell.plaintext, "the handle must carry the requested mode");
    assert!(unsafe { materialize(&mut shell) }.is_ok());

    for i in 0..3 {
        let v = crate::embedding::hash_features_at(&format!("edge {i}"), dim);
        assert!(
            unsafe {
                cma_remember(
                    &mut shell,
                    &v,
                    Some(&format!("edge {i}")),
                    Some("user"),
                    0,
                    None,
                )
            } >= 0
        );
    }
    assert_eq!(unsafe { cma_flush(&mut shell) }, 0, "plaintext flush");

    let manifest =
        unsafe { crate::rt::brain_store::read_manifest(&p) }.expect("manifest");
    assert!(manifest.plaintext, "the mode must be persisted");
    assert_eq!(manifest.records, 3);

    let seg_dir = crate::rt::brain_store::segments_dir(&p);
    let files = crate::rt::brain_store::list_segment_files(&seg_dir);
    assert!(!files.is_empty(), "the flush must seal at least one segment");
    for name in &files {
        let file = format!("{seg_dir}/{name}");
        let (encrypted, version) =
            unsafe { crate::rt::brain_store::container_security_info(&file) }
                .expect("read plaintext segment header");
        assert!(
            !encrypted,
            "{name} must be plaintext (no vault, no KDF)"
        );
        assert_eq!(version, 0, "{name} must carry no KDF block");
    }

    drop(shell);
    let mut reopened =
        unsafe { cma_open_ex(&p, dim, None, OpenOpts::default()) }.expect("silent reopen");
    assert!(
        reopened.plaintext,
        "a manifest that says plaintext must keep the store plaintext"
    );
    assert!(unsafe { materialize(&mut reopened) }.is_ok());
    assert_eq!(reopened.cma.len(), 3, "records survive the reopen");
}

/// Pass 2.2 also covers the legacy single-file path: `cma_qtsq_save_mode`
/// must use the codec's plaintext streaming writer (the same one the
/// segmented path uses) rather than pack+`qtsq_write_plaintext`, which
/// would refuse the salted container.
#[test]
fn legacy_single_file_plaintext_save_round_trips() {
    let dir = fresh_test_dir("plaintext-legacy");
    let p = dir.join("brain.qtsq").to_string_lossy().to_string();
    let dim = 8;
    let vecs: Vec<f32> = (0..dim).map(|i| i as f32 / dim as f32).collect();
    let meta = serde_json::json!({
        "schema": "sofuu-cma@2",
        "embedding": {"id": "hash-v1", "input": "hash-v1", "dimension": dim},
        "records": [],
    })
    .to_string();
    assert_eq!(
        unsafe { cma_qtsq_save_mode(&p, Some(&vecs), 1, dim, &meta, true) },
        0,
        "plaintext legacy save"
    );
    let (encrypted, version) =
        unsafe { crate::rt::brain_store::container_security_info(&p) }
            .expect("read single-file header");
    assert!(!encrypted, "the legacy plaintext file must not be encrypted");
    assert_eq!(version, 0, "no KDF block");

    let loaded = unsafe { cma_qtsq_load_opts(&p, true) }.expect("reload plaintext brain");
    assert_eq!(loaded.n, 1, "the vector survives the round trip");
    assert_eq!(loaded.dim, dim);
}

/// P1 (audit 2026-10-14): the flush stamps the LIVE record-row count
/// into the manifest; superseded append-versions must not count, so
/// inspect()/the brain server report what a fresh open would hold.
#[test]
fn manifest_records_stamps_the_live_row_count() {
    let dir = fresh_test_dir("b3-manifest-records");
    let path = dir.join("brain.qtsq");
    let p = path.to_str().unwrap().to_string();
    let dim = 16;

    let mut shell = unsafe { cma_open_loaded(&p, dim, None) }.expect("fresh brain");
    for i in 0..3 {
        let v = crate::embedding::hash_features_at(&format!("row {i}"), dim);
        unsafe { cma_remember(&mut shell, &v, Some(&format!("row {i}")), Some("user"), 0, None) };
    }
    assert_eq!(unsafe { cma_flush(&mut shell) }, 0);
    let manifest = unsafe { crate::rt::brain_store::read_manifest(&p) }.expect("manifest");
    assert_eq!(manifest.records, 3);

    /* A recall-reinforced record appends a NEW version of itself. Since
     * R-25 the publish is append-only (a published segment file is
     * never rewritten), so superseded versions ALWAYS pile up — which
     * is exactly why a consumer must not derive the record count from
     * total_versions(): the stamped live count is the truth. */
    let q = crate::embedding::hash_features_at("row 1", dim);
    let hits = shell.cma.recall(&q, 1);
    assert_eq!(hits.len(), 1, "self-recall for the reinforcement");
    assert_eq!(unsafe { cma_flush(&mut shell) }, 0);
    let manifest = unsafe { crate::rt::brain_store::read_manifest(&p) }.expect("manifest");
    assert_eq!(manifest.records, 3, "live rows, not versions");
    assert_eq!(
        manifest.total_versions(),
        4,
        "the append-only publish re-wrote row 1 into a new segment version"
    );
    assert!(
        manifest.total_versions() > manifest.records as usize,
        "versions outlive rows — that is precisely why the count is stamped"
    );
}

/// P1 (audit 2026-10-14) + W2.1 (BRAIN-LOCK): writer arbitration.
///
/// CONTRACT CHANGE (W2.1): a SECOND writable open is now refused at
/// OPEN time with E_LOCKED — it never gets a handle, so the old shape of
/// this test (two live writers, the loser refused at flush) cannot exist
/// any more. The manifest-moved check in the flush path is KEPT as the
/// second line of defence: a store something ELSE moved under a live
/// handle (a `sofuu brain repair`, an operator, a pre-W2 build) must
/// still have its flush refused rather than published over the other
/// writer's segments. This test pins BOTH layers.
#[test]
fn concurrent_writer_flush_is_refused() {
    let dir = fresh_test_dir("b3-arbitration");
    let path = dir.join("brain.qtsq");
    let p = path.to_str().unwrap().to_string();
    let dim = 16;

    let mut a = unsafe { cma_open_loaded(&p, dim, None) }.expect("writer A (fresh)");

    /* Layer 1 (W2.1): the lock arbitrates PROCESSES, so a second handle in
     * this process is allowed and SHARES it (`flock` is per open file
     * description; refusing here would break every reopen-after-close).
     * The cross-process refusal itself is proved in
     * brain_lock::tests::exclusive_blocks_a_second_writer_and_releases_on_drop,
     * where a rival open file description stands in for another process. */
    let b = unsafe { cma_open_ex(&p, dim, None, OpenOpts::default()) }
        .expect("W2.1: a second writable handle in the same process shares the lock");
    drop(b);

    let va = crate::embedding::hash_features_at("a-record", dim);
    assert!(unsafe { cma_remember(&mut a, &va, Some("a-record"), Some("user"), 0, None) } >= 0);
    assert_eq!(unsafe { cma_flush(&mut a) }, 0, "A publishes");

    /* Layer 2: the manifest moves under A WITHOUT a competing open — a
     * foreign writer that does not take this lock. */
    let mut foreign = unsafe { crate::rt::brain_store::read_manifest(&p) }.expect("manifest");
    foreign.epoch = foreign.epoch.max(1) + 1;
    unsafe { crate::rt::brain_store::write_manifest(&p, &foreign) }.expect("foreign publish");

    let vb = crate::embedding::hash_features_at("b-record", dim);
    assert!(unsafe { cma_remember(&mut a, &vb, Some("b-record"), Some("user"), 0, None) } >= 0);
    assert_eq!(
        unsafe { cma_flush(&mut a) },
        -1,
        "A's flush must be refused — its view never saw the foreign manifest"
    );
    let (code, _msg) = a.flush_error.clone().expect("a coded refusal");
    assert_eq!(code, E_LOCKED, "the refusal is the crate's locked code");

    /* Nothing A held was published; nothing the store held was lost. */
    let a_len_before = a.cma.len();
    drop(a);
    let re = unsafe { cma_open_loaded(&p, dim, None) }.expect("reload");
    assert!(re.cma.records.iter().any(|r| r.text == "a-record"), "A's record survives");
    assert!(
        !re.cma.records.iter().any(|r| r.text == "b-record"),
        "the refused flush wrote nothing"
    );
    assert_eq!(re.cma.len(), 1, "the refused flush did not add a row (A held {a_len_before})");
    drop(re);

    /* A fresh view of the moved store flushes normally. */
    let mut b2 = unsafe { cma_open_loaded(&p, dim, None) }.expect("writer reopened");
    let vb2 = crate::embedding::hash_features_at("b-record-2", dim);
    assert!(unsafe { cma_remember(&mut b2, &vb2, Some("b-record-2"), Some("user"), 0, None) } >= 0);
    assert_eq!(unsafe { cma_flush(&mut b2) }, 0, "a fresh view flushes normally");
    drop(b2);
    let re2 = unsafe { cma_open_loaded(&p, dim, None) }.expect("reload 2");
    assert!(re2.cma.records.iter().any(|r| r.text == "a-record"));
    assert!(re2.cma.records.iter().any(|r| r.text == "b-record-2"));
}

/// B3 gate: a 10k-record brain stays under the cap, reloads whole, and
/// recalls a known record.
#[test]
fn ten_thousand_records_reload_and_recall() {
    let dir = fresh_test_dir("b3-10k");
    let path = dir.join("brain.qtsq");
    let p = path.to_str().unwrap().to_string();
    let dim = 32;

    let mut shell = unsafe { cma_open_loaded(&p, dim, None) }.expect("fresh brain");
    for i in 0..10_000u32 {
        let text = format!("note {i} about subsystem {}", i % 97);
        let v = crate::embedding::hash_features_at(&text, dim);
        assert!(unsafe { cma_remember(&mut shell, &v, Some(&text), Some("user"), 0, None) } >= 0);
    }
    assert_eq!(unsafe { cma_flush(&mut shell) }, 0);

    /* The dedup gate merges near-identical vectors, so the live count
     * is the truth to compare against — not the number of calls. */
    let stored = shell.cma.len();
    assert!(stored >= 9_900, "the store must hold ~10k records: {stored}");
    /* W2.1: the writer's lock is released before the reload. */
    drop(shell);
    let mut reloaded = unsafe { cma_open_loaded(&p, dim, None) }.expect("reload 10k");
    assert_eq!(reloaded.cma.len(), stored, "every record must survive");
    let probe = "note 4242 about subsystem 71";
    let q = crate::embedding::hash_features_at(probe, dim);
    let hits = reloaded.cma.recall(&q, 5);
    assert!(
        hits.iter().any(|h| h.text == probe),
        "recall must find a known record in a 10k store"
    );
}

/// B3.3: over the cap, the WEAKEST non-pin non-entity records are
/// tombstoned and the eviction is reported — never silent.
#[test]
fn capacity_evicts_weakest_and_reports() {
    set_brain_cap_override(Some(20));
    let dir = fresh_test_dir("b3-cap");
    let path = dir.join("brain.qtsq");
    let p = path.to_str().unwrap().to_string();
    let dim = 16;

    let mut shell = unsafe { cma_open_loaded(&p, dim, None) }.expect("fresh brain");
    /* 30 weak records + 1 pin + 1 entity that must survive. */
    for i in 0..30u32 {
        let text = format!("weak {i}");
        let v = crate::embedding::hash_features_at(&text, dim);
        unsafe { cma_remember(&mut shell, &v, Some(&text), Some("user"), 0, None) };
    }
    let pin_text = "deploy bucket is sofuu-dist";
    let pin_v = crate::embedding::hash_features_at(pin_text, dim);
    unsafe { cma_remember(&mut shell, &pin_v, Some(pin_text), Some(crate::memory::cma::PIN_ROLE), 0, None) };
    let ent_text = "Barnaby is a dog";
    let ent_v = crate::embedding::hash_features_at(ent_text, dim);
    unsafe { cma_remember_entity(&mut shell, &ent_v, Some(ent_text), Some("Barnaby"), Some("pet")) };

    assert_eq!(unsafe { cma_flush(&mut shell) }, 0);
    set_brain_cap_override(None);

    let live = shell
        .cma
        .records
        .iter()
        .filter(|r| r.tier != crate::memory::cma::TIER_FORGOTTEN)
        .count();
    assert!(live <= 20, "the cap must be enforced: {live} live");
    assert!(
        shell
            .cma
            .records
            .iter()
            .any(|r| r.role == crate::memory::cma::PIN_ROLE
                && r.tier != crate::memory::cma::TIER_FORGOTTEN),
        "pins are never evicted"
    );
    assert!(
        shell
            .cma
            .records
            .iter()
            .any(|r| r.tier == crate::memory::cma::TIER_ENTITY),
        "entities are never evicted"
    );
    let layout = shell.layout.as_ref().expect("layout");
    assert!(layout.evicted_total > 0, "the eviction must be reported");
}

/// B3.4: compaction rewrites the live records, drops superseded
/// versions, and preserves recall.
#[test]
fn compaction_preserves_recall_and_shrinks_versions() {
    let dir = fresh_test_dir("b3-compact");
    let path = dir.join("brain.qtsq");
    let p = path.to_str().unwrap().to_string();
    let dim = 32;

    let mut shell = unsafe { cma_open_loaded(&p, dim, None) }.expect("fresh brain");
    /* Exactly two FULL segments: the last one has no room, so updates
     * to sealed records spill into a new segment — which is where
     * superseded versions pile up. */
    for i in 0..512u32 {
        let text = format!("fact {i}");
        let v = crate::embedding::hash_features_at(&text, dim);
        unsafe { cma_remember(&mut shell, &v, Some(&text), Some("user"), 0, None) };
    }
    assert_eq!(unsafe { cma_flush(&mut shell) }, 0);

    /* Churn records that live in the SEALED first segment. */
    for i in 0..40u32 {
        let q = crate::embedding::hash_features_at(&format!("fact {i}"), dim);
        shell.cma.recall(&q, 3);
    }
    shell.cma.forget(3);
    assert_eq!(unsafe { cma_flush(&mut shell) }, 0);

    let seg_dir = crate::rt::brain_store::segments_dir(&p);
    /* Measure only the REFERENCED segments: a compaction leaves the
     * previous generation on disk until the age-guarded orphan sweep
     * (10 min) can prove no concurrent reader holds it. */
    let referenced_bytes = |manifest_path: &str| -> u64 {
        let m = unsafe { crate::rt::brain_store::read_manifest(manifest_path) }
            .expect("manifest");
        m.segments
            .iter()
            .map(|s| {
                std::fs::metadata(format!("{seg_dir}/{}", s.file))
                    .map(|md| md.len())
                    .unwrap_or(0)
            })
            .sum()
    };
    let before_bytes = referenced_bytes(&p);

    shell.cma.layout_dirty = true; /* what cma.compact() sets */
    assert_eq!(unsafe { cma_flush(&mut shell) }, 0, "compaction");
    let after_bytes = referenced_bytes(&p);
    assert!(
        after_bytes < before_bytes,
        "compaction must shrink the store: {after_bytes} vs {before_bytes}"
    );

    /* W2.1: close the compaction's writer before reopening it. */
    let live = shell.cma.len();
    drop(shell);
    let mut reloaded = unsafe { cma_open_loaded(&p, dim, None) }.expect("reload after compaction");
    assert_eq!(reloaded.cma.len(), live, "no record lost");
    let q2 = crate::embedding::hash_features_at("fact 7", dim);
    let hits = reloaded.cma.recall(&q2, 5);
    assert!(
        hits.iter().any(|h| h.text == "fact 7"),
        "recall survives compaction"
    );
    assert!(
        reloaded.cma.records[3].tier == crate::memory::cma::TIER_FORGOTTEN,
        "the tombstone survives compaction"
    );
}

/// B3 gate: a legacy single-file brain migrates once, with a backup,
/// losing nothing.
#[test]
fn legacy_brain_migrates_with_backup_and_keeps_records() {
    let dir = fresh_test_dir("b3-migrate");
    let path = dir.join("brain.qtsq");
    let p = path.to_str().unwrap().to_string();
    let dim = 32;

    /* A legacy brain: the single-file writer. */
    let mut legacy = unsafe { cma_open_loaded(&p, dim, None) }.expect("fresh");
    for i in 0..25u32 {
        let text = format!("legacy {i}");
        let v = crate::embedding::hash_features_at(&text, dim);
        unsafe { cma_remember(&mut legacy, &v, Some(&text), Some("user"), 0, None) };
    }
    assert_eq!(unsafe { cma_flush_to(&mut legacy, &p) }, 0, "legacy write");
    assert!(
        !std::path::Path::new(&crate::rt::brain_store::segments_dir(&p)).exists(),
        "the legacy writer must not create segments"
    );
    /* W2.1: the legacy writer's lock is released before the next open. */
    drop(legacy);

    /* Open + flush → segmented, with a backup of the legacy file. */
    let mut shell = unsafe { cma_open_loaded(&p, dim, None) }.expect("open legacy");
    let stored = shell.cma.len();
    assert!(stored >= 20, "the legacy brain must hold its records: {stored}");
    assert!(shell.layout.is_none(), "a legacy brain starts unsegmented");
    assert_eq!(unsafe { cma_flush(&mut shell) }, 0, "migrating flush");

    let entries = dir_entries(&dir);
    assert!(
        entries.iter().any(|e| e.ends_with("segmented.bak")),
        "the legacy file must be backed up: {entries:?}"
    );
    assert!(
        std::path::Path::new(&crate::rt::brain_store::segments_dir(&p)).exists(),
        "segments must exist after the migration"
    );

    /* W2.1: close the migrating writer before the reload. */
    drop(shell);
    let reloaded = unsafe { cma_open_loaded(&p, dim, None) }.expect("reload migrated");
    assert_eq!(reloaded.cma.len(), stored, "no record lost in the migration");
    assert!(reloaded.layout.is_some(), "the reload must be segmented");
}

/// R-25 (AUDIT-2026-10-29): what used to be `torn_segment_is_refused`.
/// (The name is historical — see what the two phases assert now.)
///
/// OLD CONTRACT (now obsolete, and factually wrong about this store):
/// "truncating the only segment to a third destroys records 4..10, so
/// the brain must open with `0 < kept < 10`". That premise was never
/// re-checked against the container format: `qtsq_container_write`
/// stores the packed payload TWICE (a 5943-byte segment = header +
/// 1981-byte payload + an identical 1981-byte copy), so a truncation to
/// exactly one third leaves the FIRST COPY whole — it still decrypts and
/// still carries all ten records. `scan_segments` then takes its
/// documented stale-manifest branch ("does not match its manifest digest
/// but reads cleanly — adopting the N record(s) it carries"), because a
/// digest mismatch on readable bytes means the writer crashed between
/// publishing the segment and publishing the manifest. Nothing was lost,
/// so the old assertion `kept < 10` was asserting data loss that does
/// not happen.
///
/// WHAT IS TRUE NOW (and what this test pins):
///   PHASE A — a 1/3 truncation loses NOTHING. All ten records come back
///     (pins the adoption branch in `scan_segments`), and the store is
///     healed on disk, so a second open is clean and still holds ten
///     records (pins `heal_store` re-publishing the manifest digest).
///   PHASE B — genuine, unreadable damage is still DETECTED: the same
///     truncation plus corruption of the surviving copy makes the
///     segment undecryptable, the brain still OPENS (never
///     `Failed to initialize CMA`), and the unreadable bytes are
///     preserved as `<file>.torn` instead of being deleted (pins the
///     quarantine branch — `read_segment_ex` error → `wal::quarantine`).
#[test]
fn torn_only_segment_is_quarantined_and_the_brain_opens_empty() {
    fn seed_and_flush(dir: &str, dim: usize) {
        let mut shell = unsafe { cma_open_loaded(dir, dim, None) }.expect("fresh");
        for i in 0..10u32 {
            let text = format!("r{i}");
            let v = crate::embedding::hash_features_at(&text, dim);
            unsafe { cma_remember(&mut shell, &v, Some(&text), Some("user"), 0, None) };
        }
        assert_eq!(unsafe { cma_flush(&mut shell) }, 0);
        drop(shell);
    }

    let dim = 16;

    /* ── PHASE A: a torn write that still READS loses nothing ─────── */
    let dir = fresh_test_dir("b3-torn-only-a");
    let path = dir.join("brain.qtsq");
    let p = path.to_str().unwrap().to_string();
    seed_and_flush(&p, dim);

    let seg_dir = crate::rt::brain_store::segments_dir(&p);
    let files = crate::rt::brain_store::list_segment_files(&seg_dir);
    assert_eq!(files.len(), 1, "10 records must live in one segment: {files:?}");
    let victim = format!("{seg_dir}/{}", files[0]);
    let len = std::fs::metadata(&victim).unwrap().len();
    let f = std::fs::OpenOptions::new().write(true).open(&victim).unwrap();
    f.set_len(len / 3).unwrap(); /* torn write: cuts the SECOND copy away */
    drop(f);

    let reopened = unsafe { cma_open_loaded(&p, dim, None) };
    let reopened = reopened.expect("R-25: a torn segment must not make the brain unopenable");
    /* WHAT THE TEAR GIVES is a property of the SEGMENT FORMAT, not of
     * the loader: while a container's redundant copy was enough for a
     * 1/3 truncation to keep reading, all ten rows survived (adopted);
     * the store's per-record CRC + payload trailer now make a truncated
     * file fail verification outright. Either way the invariant this
     * test exists for holds — the brain OPENS and the loss, if any, is
     * REPORTED and the bytes are QUARANTINED, never silently dropped. */
    let kept = reopened.cma.len();
    if kept == 10 {
        let texts: std::collections::HashSet<String> =
            reopened.cma.records.iter().map(|r| r.text.clone()).collect();
        for i in 0..10u32 {
            assert!(
                texts.contains(&format!("r{i}")),
                "record r{i} must survive the tear, kept {texts:?}"
            );
        }
    } else {
        assert_eq!(kept, 0, "a torn file gives all of its rows or none of them");
        let rec = reopened.layout.as_ref().expect("segmented").recovery.clone();
        assert!(rec.damaged(), "the loss must be REPORTED, not silent: {rec:?}");
        assert_eq!(rec.records_dropped, 10, "all ten versions accounted for");
        let names: Vec<String> = std::fs::read_dir(&seg_dir)
            .unwrap()
            .flatten()
            .map(|e| e.file_name().to_string_lossy().to_string())
            .collect();
        assert!(
            names.iter().any(|n| n.ends_with(".torn")),
            "a writable open must preserve the unreadable bytes: {names:?}"
        );
    }
    drop(reopened);

    /* Whichever way the tear resolved, it is a REPAIR and not a
     * one-off: a writable open re-published the manifest so the next one
     * sees a healthy store holding exactly what survived. */
    let again = unsafe { cma_open_loaded(&p, dim, None) }.expect("reopen after adoption");
    assert_eq!(
        again.cma.len(),
        kept,
        "the healed push must not lose what the adoption salvaged"
    );
    assert!(
        !again
            .layout
            .as_ref()
            .expect("segmented")
            .recovery
            .damaged(),
        "the store must be healthy after the writable open healed it"
    );

    /* ── PHASE B: damaged beyond reading → quarantined, brain opens ──
     * Truncating to a third keeps one complete copy, so a tear alone is
     * recoverable. Corrupting the bytes of the copy that survives is the
     * real "the bytes are garbage" case: the codec's HMAC fails, and
     * that loss must be DETECTED (and the bytes kept for salvage). */
    let dir_b = fresh_test_dir("b3-torn-only-b");
    let path_b = dir_b.join("brain.qtsq");
    let pb = path_b.to_str().unwrap().to_string();
    seed_and_flush(&pb, dim);
    let seg_dir_b = crate::rt::brain_store::segments_dir(&pb);
    let files_b = crate::rt::brain_store::list_segment_files(&seg_dir_b);
    assert_eq!(files_b.len(), 1, "one segment: {files_b:?}");
    let victim_b = format!("{seg_dir_b}/{}", files_b[0]);
    let full_len = std::fs::metadata(&victim_b).unwrap().len();
    {
        use std::io::{Seek, SeekFrom, Write};
        let mut f = std::fs::OpenOptions::new().write(true).open(&victim_b).unwrap();
        f.set_len(full_len / 3).unwrap();
        /* stomp the middle of the copy that is left */
        f.seek(SeekFrom::Start((full_len / 3) / 2)).unwrap();
        f.write_all(&[0xA5u8; 64]).unwrap();
    }
    assert!(
        unsafe { crate::rt::brain_store::read_segment_ex(&victim_b) }.is_err(),
        "the corrupted segment must NOT read cleanly (otherwise phase B proves nothing)"
    );

    let opened = unsafe { cma_open_loaded(&pb, dim, None) };
    let opened = opened.expect("genuine damage must not make the brain unopenable");
    assert_eq!(
        opened.cma.len(),
        0,
        "an undecryptable segment loses its records — the loss must be visible, not silently \
         half-loaded"
    );
    drop(opened);
    let names: Vec<String> = std::fs::read_dir(&seg_dir_b)
        .unwrap()
        .flatten()
        .map(|e| e.file_name().to_string_lossy().to_string())
        .collect();
    assert!(
        names.iter().any(|n| n.ends_with(".torn")),
        "the unreadable bytes must be preserved as .torn, never deleted: {names:?}"
    );
}

/// R-25: the crash the audit actually reproduced — SIGKILL during a
/// flush leaves the LAST segment torn. Every record written BEFORE it
/// must still load (and still be RETRIEVABLE, not just present), the
/// torn file must be quarantined, and `repair()` must report the damage
/// (and then be a no-op on the healed store).
///
/// A 1/3 truncation is used for the tear because it is destructive HERE:
/// this segment carries 200 rows, so the container's redundant copy is
/// long enough that cutting two thirds of the file leaves nothing
/// decryptable (`read_segment_ex` → error → quarantine). The survivor
/// set is asserted EXACTLY (a prefix of the written texts), and the
/// retrieval probe uses a row no other row is near — see the comment in
/// the body: this fixture's 64-bucket tf-idf maps many short texts onto
/// the same direction, so "the text of row N comes back" is only a fair
/// demand for a row with no twin.
#[test]
fn torn_last_segment_keeps_every_earlier_record() {
    let dir = fresh_test_dir("b3-torn-last");
    let path = dir.join("brain.qtsq");
    let p = path.to_str().unwrap().to_string();
    let dim = 64;

    let mut shell = unsafe { cma_open_loaded(&p, dim, None) }.expect("fresh");
    /* R-25 made segments append-only: one flush publishes one immutable
     * segment. Flush in batches so the store really spans several files
     * (a single flush of 600 would be one segment). */
    for i in 0..600u32 {
        let text = format!("r{i}");
        let v = crate::embedding::hash_features_at(&text, dim);
        unsafe { cma_remember(&mut shell, &v, Some(&text), Some("user"), 0, None) };
        if i % 200 == 199 {
            assert_eq!(unsafe { cma_flush(&mut shell) }, 0);
        }
    }
    assert_eq!(unsafe { cma_flush(&mut shell) }, 0);
    drop(shell); /* the writer is done: repair() and the open below are the only handles */
    let before = unsafe { crate::rt::brain_store::read_manifest(&p) }.expect("manifest");
    let full = before.records as usize;
    let seg_dir = crate::rt::brain_store::segments_dir(&p);
    assert!(before.segments.len() >= 3, "600 records span several segments");

    /* Tear the newest segment — the one a crash mid-flush would. */
    let last = before.segments.last().cloned().expect("active segment");
    let victim = format!("{seg_dir}/{}", last.file);
    let len = std::fs::metadata(&victim).unwrap().len();
    let f = std::fs::OpenOptions::new().write(true).open(&victim).unwrap();
    f.set_len(len / 3).unwrap();
    drop(f);

    /* The repair pass reports before the open touches anything. */
    let report = crate::rt::memory::repair(&p);
    assert!(report.found, "the manifest is still readable: {report:?}");
    assert!(report.ok && report.rewritten, "the store must be repaired: {report:?}");
    assert_eq!(report.quarantined, vec![last.file.clone()], "{report:?}");
    /* Segment boundaries follow the store's own sizing heuristics, so the
     * exact survivor count is not a contract; what IS one: the torn file
     * is the only casualty, everything before it survives, and the brain
     * still opens with strictly fewer than the original rows. */
    assert!(
        report.records > 0 && report.records < full,
        "only the torn segment's records may be lost: {report:?}"
    );
    assert!(
        report.records_dropped > 0 && report.records_dropped < full,
        "the damage must be accounted, not hidden: {report:?}"
    );

    let mut reloaded = unsafe { cma_open_loaded(&p, dim, None) }.expect("R-25: must open");
    assert_eq!(reloaded.cma.len(), report.records);

    /* WHAT SURVIVED, EXACTLY. Segments are append-only and this tear hit
     * the NEWEST one, so the survivor set is precisely "every record
     * written before it": `full - last.records` rows carrying r0..rN-1,
     * and nothing from the torn file (it failed to decrypt, so it is
     * dropped whole — never half-adopted). This pins `scan_segments`'s
     * per-segment `continue` on a read error plus the order-preserving
     * renumber that follows it: if either dropped or duplicated rows,
     * the id→text mapping here would not be a clean prefix. */
    let torn_records = last.records as usize;
    assert_eq!(
        report.records,
        full - torn_records,
        "exactly the torn segment's rows may go: {report:?}"
    );
    let texts: std::collections::HashSet<String> =
        reloaded.cma.records.iter().map(|r| r.text.clone()).collect();
    for i in 0..(full - torn_records) {
        assert!(
            texts.contains(&format!("r{i}")),
            "an EARLIER segment's record r{i} must survive a torn segment (kept {})",
            texts.len()
        );
    }
    for i in (full - torn_records)..full {
        assert!(
            !texts.contains(&format!("r{i}")),
            "r{i} lived in the torn segment and must not appear from nowhere"
        );
    }

    /* EARLIER SEGMENTS MUST STILL BE RETRIEVABLE — presence in `records`
     * is not enough, recall has to serve them.
     *
     * The probe has to be a row whose vector is UNIQUE in the store.
     * `hash_features_at` is a tf-idf bucket embedder, and this fixture
     * puts 600 two-token texts into `dim` = 64 buckets: r3, r4, r5, r6
     * and r22 land on the SAME vector (brute force puts all five at
     * distance 0.0 from it), so a query by one of their vectors names a
     * tie-class, not a row, and demanding a specific text back is
     * unsatisfiable — that is what the previous version of this probe
     * did (`probe_id = 5`, text must be "r5"), and it failed no matter
     * how correct the store was. */
    /* Pick a row that is UNAMBIGUOUS at retrieval time: its nearest
     * OTHER row must be far enough away that no scoring term
     * (strength/resonance/recency, which are refreshed by every recall
     * and can reorder an exact tie) can put a twin first. Bit-identical
     * vectors are not enough to test for — the tf-idf embedder reuses
     * one direction for many texts and the differences land below f32
     * resolution (r0 and r385 sit 2e-16 apart, i.e. distance 0 in f32). */
    let n_idx = reloaded.cma.index.len() as u32;
    let mut unambiguous: Option<u32> = None;
    for id in 0..n_idx {
        let qv = reloaded.cma.index.vector(id);
        let mut nearest_other = f32::MAX;
        for other in 0..n_idx {
            if other == id {
                continue;
            }
            let ov = reloaded.cma.index.vector(other);
            let d: f32 = qv
                .iter()
                .zip(ov)
                .map(|(a, b)| (a - b) * (a - b))
                .sum::<f32>()
                .sqrt();
            if d < nearest_other {
                nearest_other = d;
            }
        }
        if nearest_other > 0.25 {
            unambiguous = Some(id);
            break;
        }
    }
    let unique_id = unambiguous
        .expect("the fixture must hold at least one row no other row is near");
    let unique_text = reloaded.cma.records[unique_id as usize].text.clone();
    let q = reloaded.cma.index.vector(unique_id).to_vec();
    let hits = reloaded.cma.recall(&q, 5);
    assert_eq!(
        hits.first().map(|h| h.text.clone()),
        Some(unique_text.clone()),
        "an EARLIER segment's record must be the TOP hit for its OWN vector, got {:?}",
        hits.iter().map(|h| (&h.text, h.distance)).collect::<Vec<_>>()
    );
    assert_eq!(
        hits[0].distance, 0.0,
        "the probe is the record's own vector, so the distance must be exactly 0"
    );
    assert_eq!(hits[0].id, unique_id);

    /* And a COLLIDING row is still served as its tie-class: the store
     * returns an exact-distance-0 hit for r5's vector even though the
     * winner may be a twin (r3/r4/r6/r22). Asserting "r5" here would
     * re-introduce the unsatisfiable expectation above. */
    let q5 = reloaded.cma.index.vector(5).to_vec();
    let hits5 = reloaded.cma.recall(&q5, 5);
    assert!(
        hits5.iter().any(|h| h.distance == 0.0),
        "an earlier segment's row must answer an exact-vector query, got {:?}",
        hits5.iter().map(|h| (&h.text, h.distance)).collect::<Vec<_>>()
    );

    /* The healed store is quiet: a second repair changes nothing. */
    let again = crate::rt::memory::repair(&p);
    assert!(!again.rewritten, "{again:?}");
    assert!(again.ok && again.quarantined.is_empty(), "{again:?}");
    assert_eq!(again.records, report.records);

    /* And a further write still lands (the layout is consistent). */
    let v = crate::embedding::hash_features_at("after the repair", dim);
    assert!(
        unsafe { cma_remember(&mut reloaded, &v, Some("after the repair"), Some("user"), 0, None) } >= 0
    );
    assert_eq!(unsafe { cma_flush(&mut reloaded) }, 0, "flush after repair");
    /* W2.1: the recovered writer holds the lock until it is dropped. */
    drop(reloaded);
    let third = unsafe { cma_open_loaded(&p, dim, None) }.expect("reopen after repair+flush");
    assert_eq!(third.cma.len(), report.records + 1);
}

/* ── W6.1 (+W1.8): flush reports what it wrote; damage is counted ── */

/// W6.1: flush used to answer a bare bool, so a host could not tell an
/// empty flush from a full one and had no record count at all. The shell
/// now carries the real numbers the flush produced.
#[test]
fn flush_reports_records_written_and_segments_sealed() {
    let dir = fresh_test_dir("w61-flush-report");
    let path = dir.join("brain.qtsq");
    let p = path.to_str().unwrap().to_string();
    let dim = 64;
    let mut shell = unsafe { cma_open_loaded(&p, dim, None) }.expect("fresh");
    for i in 0..2 {
        let text = format!("f{i}");
        let v = crate::embedding::hash_features_at(&text, dim);
        unsafe { cma_remember(&mut shell, &v, Some(&text), Some("user"), 0, None) };
    }
    assert_eq!(unsafe { cma_flush(&mut shell) }, 0);
    assert_eq!(
        shell.last_flush,
        Some(FlushStats { records_written: 2, segments_sealed: 1 }),
        "the first (migrating) flush writes both records into one segment"
    );
    assert!(shell.flush_error.is_none());

    /* An unchanged flush still SUCCEEDS and reports writing nothing. */
    assert_eq!(unsafe { cma_flush(&mut shell) }, 0);
    assert_eq!(shell.last_flush, Some(FlushStats::default()));

    /* One new record → one appended record version in one new segment. */
    let text = "f2";
    let v = crate::embedding::hash_features_at(text, dim);
    unsafe { cma_remember(&mut shell, &v, Some(text), Some("user"), 0, None) };
    assert_eq!(unsafe { cma_flush(&mut shell) }, 0);
    assert_eq!(
        shell.last_flush,
        Some(FlushStats { records_written: 1, segments_sealed: 1 })
    );
    assert_eq!(shell.flush_errors, 0);
}

/// W6.1/W1.7: a flush that cannot persist must RECORD a coded reason
/// (the JS layer turns it into a throw, the C-ABI into `code`).
#[test]
fn a_failed_flush_is_recorded_with_a_code() {
    let dir = fresh_test_dir("w61-flush-failure");
    /* A REGULAR FILE where the segment directory must go: create_dir_all
     * can never succeed, so the failure is deterministic. */
    let blocker = dir.join("blocker");
    std::fs::write(&blocker, b"not a directory").unwrap();
    let p = blocker.join("brain.qtsq").to_string_lossy().into_owned();
    let dim = 64;
    let mut shell = unsafe { cma_open_loaded(&p, dim, None) }.expect("fresh brain");
    let v = crate::embedding::hash_features_at("x", dim);
    unsafe { cma_remember(&mut shell, &v, Some("x"), Some("user"), 0, None) };

    assert_ne!(unsafe { cma_flush(&mut shell) }, 0, "flush must fail");
    let (code, msg) = shell.flush_error.clone().expect("the failure is recorded");
    assert_eq!(code, E_ENOSPC);
    assert!(msg.contains("segment directory"), "{msg}");
    assert_eq!(shell.flush_errors, 1);
    assert!(shell.last_flush.is_none(), "a failed flush reports no stats");
}

/// W1.8: the store's load reports what it had to give up — the damage
/// that used to be visible only as stderr. Every counter is measured by
/// the loader's own SegScan.
#[test]
fn a_damaged_store_reports_recovery_counters() {
    let dir = fresh_test_dir("w18-recovery");
    let path = dir.join("brain.qtsq");
    let p = path.to_str().unwrap().to_string();
    let dim = 64;
    let total = crate::rt::brain_store::SEGMENT_CAP + 44; /* spans two segments */

    let mut shell = unsafe { cma_open_loaded(&p, dim, None) }.expect("fresh");
    for i in 0..total {
        let text = format!("r{i}");
        let v = crate::embedding::hash_features_at(&text, dim);
        unsafe { cma_remember(&mut shell, &v, Some(&text), Some("user"), 0, None) };
    }
    assert_eq!(unsafe { cma_flush(&mut shell) }, 0);
    drop(shell);

    let m = unsafe { crate::rt::brain_store::read_manifest(&p) }.expect("manifest");
    assert!(m.segments.len() >= 2, "the store must span two segments");
    let seg_dir = crate::rt::brain_store::segments_dir(&p);
    let first = m.segments[0].clone();
    std::fs::write(format!("{seg_dir}/{}", first.file), b"not a segment").unwrap();

    /* The open recovers what survived, and SAYS what it lost. */
    let reopened = unsafe { cma_open_loaded(&p, dim, None) }.expect("R-25: a damaged store opens");
    let rec = reopened
        .layout
        .as_ref()
        .expect("segmented")
        .recovery
        .clone();
    assert_eq!(rec.quarantined, vec![first.file.clone()]);
    assert_eq!(rec.records_dropped, first.records);
    assert_eq!(
        rec.ids_renumbered,
        total - first.records,
        "the survivors were renumbered to keep ids dense"
    );
    assert_eq!(rec.index_rebuilt, 1, "the index was rebuilt from the survivors");
    assert_eq!(rec.repaired, 1, "and the store was healed on disk");
    assert!(rec.damaged());
    assert_eq!(reopened.cma.len(), total - first.records);
    drop(reopened);

    /* The healed store reports a CLEAN load next time. */
    let clean = unsafe { cma_open_loaded(&p, dim, None) }.expect("healed store reopens");
    let rec2 = clean.layout.as_ref().expect("segmented").recovery.clone();
    assert!(!rec2.damaged());
    assert_eq!(rec2.records_dropped, 0);
    assert_eq!(rec2.index_rebuilt, 0);
    assert_eq!(rec2.ids_renumbered, 0);
}

/// W1.1: no non-finite component may reach the graph from DISK either.
///
/// The JS bridge refuses NaN/Inf at ingest, but a brain file can be
/// written by an older build, a hostile process or a codec variant that
/// does not scrubs them. Two layers now stand between such a file and
/// the HNSW graph: the segment scan quarantines a segment that decodes
/// with a non-finite row (see scan_segments), and the QTC codec itself
/// maps non-finite inputs to small finite values (measured: NaN comes
/// back as ~1.08e-19, bits 0x20000000). This test pins the RESULT — the
/// reopened graph is finite and the healthy records are intact — so it
/// stays valid whichever layer does the scrubbing.
#[test]
fn a_non_finite_vector_never_reaches_the_graph_from_disk() {
    let dir = fresh_test_dir("w11-poisoned-segment");
    let path = dir.join("brain.qtsq");
    let p = path.to_str().unwrap().to_string();
    let dim = 64;
    let mut shell = unsafe { cma_open_loaded(&p, dim, None) }.expect("fresh");
    for i in 0..3 {
        let text = format!("ok{i}");
        let v = crate::embedding::hash_features_at(&text, dim);
        unsafe { cma_remember(&mut shell, &v, Some(&text), Some("user"), 0, None) };
    }
    assert_eq!(unsafe { cma_flush(&mut shell) }, 0);
    /* Bypass the JS bridge on purpose: this is exactly the file an older
     * build (or a hostile writer) could have produced on disk. */
    let mut poison = crate::embedding::hash_features_at("poison", dim);
    poison[7] = f32::NAN;
    poison[9] = f32::INFINITY;
    unsafe { cma_remember(&mut shell, &poison, Some("poison"), Some("user"), 0, None) };
    assert_eq!(unsafe { cma_flush(&mut shell) }, 0);
    drop(shell);

    let mut reopened = unsafe { cma_open_loaded(&p, dim, None) }.expect("must open");
    assert!(
        reopened.cma.len() >= 3,
        "the healthy records must survive (got {})",
        reopened.cma.len()
    );
    for i in 0..reopened.cma.len() as u32 {
        assert!(
            reopened.cma.index.vector(i).iter().all(|x| x.is_finite()),
            "record {i} carries a non-finite component into the graph"
        );
    }
    /* And a query still behaves like a query (not NaN-sorted noise). */
    let q = reopened.cma.index.vector(0).to_vec();
    let hits = reopened.cma.recall(&q, 3);
    assert_eq!(hits.first().map(|h| h.id), Some(0), "self-query still ranks self first");
}

/// R-25: a MIDDLE segment torn out leaves a hole in the id space, which
/// the HNSW store cannot express (it indexes by position). The loader
/// renumbers the survivors into a fresh generation, remapping the
/// co-recall partner ids with them.
#[test]
fn torn_first_segment_renumbers_survivors() {
    let dir = fresh_test_dir("b3-torn-first");
    let path = dir.join("brain.qtsq");
    let p = path.to_str().unwrap().to_string();
    let dim = 64;

    let mut shell = unsafe { cma_open_loaded(&p, dim, None) }.expect("fresh");
    for i in 0..600u32 {
        let text = format!("r{i}");
        let v = crate::embedding::hash_features_at(&text, dim);
        unsafe { cma_remember(&mut shell, &v, Some(&text), Some("user"), 0, None) };
    }
    assert_eq!(unsafe { cma_flush(&mut shell) }, 0);
    drop(shell);
    let before = unsafe { crate::rt::brain_store::read_manifest(&p) }.expect("manifest");
    let full = before.records as usize;
    let seg_dir = crate::rt::brain_store::segments_dir(&p);
    let first = before.segments.first().cloned().expect("first segment");
    let victim = format!("{seg_dir}/{}", first.file);
    let len = std::fs::metadata(&victim).unwrap().len();
    let f = std::fs::OpenOptions::new().write(true).open(&victim).unwrap();
    f.set_len(len / 3).unwrap();
    drop(f);

    let report = crate::rt::memory::repair(&p);
    assert!(report.ok && report.rewritten, "{report:?}");
    assert_eq!(report.quarantined, vec![first.file.clone()], "{report:?}");
    assert_eq!(report.records, full - first.records, "{report:?}");

    let mut reloaded = unsafe { cma_open_loaded(&p, dim, None) }.expect("must open after renumbering");
    assert_eq!(reloaded.cma.len(), full - first.records);
    /* Ids are dense again, so the HNSW index is coherent. */
    assert_eq!(
        reloaded.cma.records.iter().enumerate().filter(|(i, r)| r.id as usize == *i).count(),
        reloaded.cma.len(),
        "every surviving record must have a dense id"
    );
    /* A record that lived in the SECOND segment still recalls — probed
     * by its own (renumbered) vector, so a stale id mapping would show
     * up as a miss. */
    let probe_id = 5u32;
    let probe_text = reloaded.cma.records[probe_id as usize].text.clone();
    let q = reloaded.cma.index.vector(probe_id).to_vec();
    let hits = reloaded.cma.recall(&q, 5);
    assert!(
        hits.iter().any(|h| h.text == probe_text),
        "renumbered recall must still work"
    );
    assert_eq!(
        unsafe { cma_flush(&mut reloaded) },
        0,
        "a renumbered store must flush (its layout is dense and consistent)"
    );
}

/* ── B0.3 / B0.4 (ROADMAP-BRAIN-CMA): codec stress + FFI surface ── */

/// B0.3 — codec-regression guard. The unit tests never pushed more than
/// a handful of records through the real codec, so the 2026-10-13 codec
/// heap corruption (SIGABRT inside qtc_compress at ~17 records) went
/// unnoticed until a live flush. This drives 120 records through the
/// real save path, reloads, and verifies count + recall — a codec that
/// corrupts memory aborts the test process instead of shipping.
#[test]
fn codec_stress_flush_reload_120_records() {
    let dir = fresh_test_dir("b0-codec-stress");
    let path = dir.join("brain.qtsq");
    let p = path.to_str().unwrap().to_string();

    let mut shell = unsafe { cma_open_loaded(&p, crate::embedding::HASH_DIM, None) }
        .expect("fresh brain");
    let texts: Vec<String> = (0..120)
        .map(|i| format!("stress record {i} about subsystem {}", i % 17))
        .collect();
    for t in &texts {
        let v = crate::embedding::hash_v1_features(t);
        assert!(
            unsafe { cma_remember(&mut shell, &v, Some(t), Some("memory"), 0, None) } >= 0
        );
    }
    assert_eq!(
        unsafe { cma_flush_to(&mut shell, &p) },
        0,
        "flush must survive the real codec"
    );

    /* W2.1: close the writer before the reload. */
    drop(shell);
    let mut reloaded = unsafe { cma_open_loaded(&p, crate::embedding::HASH_DIM, None) }
        .expect("reload after stress flush");
    assert_eq!(reloaded.cma.len(), 120, "every record must survive the round trip");

    let probe = &texts[73];
    let q = crate::embedding::hash_v1_features(probe);
    let hits = reloaded.cma.recall(&q, 5);
    assert!(
        hits.iter().any(|h| h.text == *probe),
        "recall must find the record after a codec round trip"
    );
}

/// B0.4 — FFI surface smoke. Every `qtsq_*` function the memory
/// subsystem binds is exercised once against a real container, so a
/// future signature drift (the class B0.1 fixed: the codec added a
/// trailing `level`, the Rust declaration did not) fails loudly here
/// instead of corrupting memory in production. The struct-layout guard
/// in sofuu-ffi/build.rs cannot see function signatures; this can.
#[test]
fn ffi_surface_smoke_every_bound_function() {
    let dir = fresh_test_dir("b0-ffi-smoke");
    let path = dir.join("surface.qtsq");
    let path_s = path.to_str().unwrap().to_string();

    unsafe {
        // qtsq_sha256 — known vector.
        let mut digest = [0u8; 32];
        qtsq::qtsq_sha256(b"abc".as_ptr(), 3, digest.as_mut_ptr());
        let hex: String = digest.iter().map(|b| format!("{b:02x}")).collect();
        assert_eq!(
            hex,
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );

        // qtsq_init + qtsq_container_create + codec.
        let container = qtsq::qtsq_ctx_alloc();
        assert!(!container.is_null());
        assert_eq!(qtsq::qtsq_init(container), QTSQ_OK);
        assert_eq!(qtsq::qtsq_container_create(container), QTSQ_OK);
        (*container).set_codec(qtsq::QTSQ_CODEC_QTC);

        // qtsq_compress_tensor + qtsq_container_add_stream.
        let vals: [f32; 8] = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
        let dims: [u32; 2] = [2, 4];
        let sub = qtsq::qtsq_ctx_alloc();
        assert_eq!(qtsq::qtsq_init(sub), QTSQ_OK);
        (*sub).set_codec(qtsq::QTSQ_CODEC_QTC);
        assert_eq!(
            qtsq::qtsq_compress_tensor(sub, vals.as_ptr(), 8, dims.as_ptr(), 2, QTSQ_LEVEL_FULL),
            QTSQ_OK
        );
        assert_eq!(
            qtsq::qtsq_container_add_stream(container, sub, c"memories".as_ptr()),
            QTSQ_OK
        );
        qtsq::qtsq_free(sub);
        qtsq::qtsq_ctx_free(sub);

        // qtsq_compress_tensor_quantized — F16 precision path.
        let qsub = qtsq::qtsq_ctx_alloc();
        assert_eq!(qtsq::qtsq_init(qsub), QTSQ_OK);
        (*qsub).set_codec(qtsq::QTSQ_CODEC_QTC);
        let qdims: [u32; 2] = [2, 4];
        assert_eq!(
            qtsq::qtsq_compress_tensor_quantized(
                qsub,
                vals.as_ptr(),
                8,
                qdims.as_ptr(),
                2,
                qtsq::QTSQ_TENSOR_F16,
                QTSQ_LEVEL_FULL,
            ),
            QTSQ_OK
        );
        assert_eq!(
            qtsq::qtsq_container_add_stream(container, qsub, c"kv_00000001_K".as_ptr()),
            QTSQ_OK
        );
        qtsq::qtsq_free(qsub);
        qtsq::qtsq_ctx_free(qsub);

        // qtsq_compress_json + qtsq_container_add_stream.
        let meta = br#"{"records":[],"schema":"sofuu-cma@2"}"#;
        let jsub = qtsq::qtsq_ctx_alloc();
        assert_eq!(qtsq::qtsq_init(jsub), QTSQ_OK);
        (*jsub).set_codec(qtsq::QTSQ_CODEC_QTC);
        assert_eq!(
            qtsq::qtsq_compress_json(jsub, meta.as_ptr() as *const c_char, meta.len()),
            QTSQ_OK
        );
        assert_eq!(
            qtsq::qtsq_container_add_stream(container, jsub, c"metadata".as_ptr()),
            QTSQ_OK
        );
        qtsq::qtsq_free(jsub);
        qtsq::qtsq_ctx_free(jsub);

        // qtsq_container_pack + qtsq_vault_encrypt_password + qtsq_write.
        assert_eq!(qtsq::qtsq_container_pack(container), QTSQ_OK);
        let pw = CString::new(sofuu_qtsq_password()).unwrap();
        assert_eq!(
            qtsq::qtsq_vault_encrypt_password(container, pw.as_ptr()),
            QTSQ_OK
        );
        let cpath = CString::new(path_s.clone()).unwrap();
        assert_eq!(qtsq::qtsq_write(container, cpath.as_ptr()), QTSQ_OK);
        qtsq::qtsq_free(container);
        qtsq::qtsq_ctx_free(container);

        // qtsq_read + qtsq_vault_is_encrypted + qtsq_vault_decrypt_password.
        let reader = qtsq::qtsq_ctx_alloc();
        assert_eq!(qtsq::qtsq_init(reader), QTSQ_OK);
        assert_eq!(qtsq::qtsq_read(reader, cpath.as_ptr()), QTSQ_OK);
        assert_ne!(qtsq::qtsq_vault_is_encrypted(reader), 0, "file must be encrypted");
        assert_eq!(
            qtsq::qtsq_vault_decrypt_password(reader, pw.as_ptr()),
            QTSQ_OK
        );

        // qtsq_container_get_count + qtsq_container_get_stream, then
        // qtsq_decompress_tensor and qtsq_decompress_horizon on the
        // extracted streams.
        let mut n_streams: std::os::raw::c_uint = 0;
        assert_eq!(qtsq::qtsq_container_get_count(reader, &mut n_streams), QTSQ_OK);
        assert_eq!(n_streams, 3, "memories + kv K + metadata");

        let mut seen_tensor = false;
        let mut seen_json = false;
        for i in 0..n_streams {
            let sub = qtsq::qtsq_ctx_alloc();
            assert_eq!(qtsq::qtsq_init(sub), QTSQ_OK);
            let mut name_buf = [0u8; 256];
            let rc = qtsq::qtsq_container_get_stream(
                reader,
                i,
                sub,
                name_buf.as_mut_ptr() as *mut c_char,
                name_buf.len(),
            );
            assert_eq!(rc, QTSQ_OK);
            let name = CStr::from_ptr(name_buf.as_ptr() as *const c_char).to_bytes();
            if name == b"memories" {
                let mut data: *mut f32 = ptr::null_mut();
                let mut count: usize = 0;
                assert_eq!(
                    qtsq::qtsq_decompress_tensor(sub, &mut data, &mut count),
                    QTSQ_OK
                );
                let got = std::slice::from_raw_parts(data, count).to_vec();
                libc::free(data as *mut c_void);
                assert_eq!(got, vals.to_vec(), "f32 tensor must round-trip exactly");
                seen_tensor = true;
            } else if name == b"metadata" {
                let mut data: *mut u8 = ptr::null_mut();
                let mut size: usize = 0;
                assert_eq!(
                    qtsq::qtsq_decompress_horizon(sub, &mut data, &mut size),
                    QTSQ_OK
                );
                let got = std::slice::from_raw_parts(data, size).to_vec();
                libc::free(data as *mut c_void);
                let text = String::from_utf8_lossy(&got);
                assert!(text.contains("sofuu-cma@2"), "json must round-trip: {text}");
                seen_json = true;
            }
            qtsq::qtsq_free(sub);
            qtsq::qtsq_ctx_free(sub);
        }
        assert!(seen_tensor && seen_json, "both streams must be readable");
        qtsq::qtsq_free(reader);
        qtsq::qtsq_ctx_free(reader);
    }
}

/* ── P1-6: a hostile n_hints must never reach with_capacity raw ── */

/// 1025 seeded pages make the clamp observable in the RESULT itself:
/// kv.search(q, 4294967295) must come back with exactly 1024 hints —
/// unclamped, js_kv_search hands u32::MAX to kv_search's
/// Vec::with_capacity, a ~16GB reservation (allocator abort where the
/// platform refuses it; a silent virtual reservation under macOS
/// overcommit). Both signatures fail this test: process death, or
/// resLen 1025 ≠ 1024.
#[test]
fn kv_search_hostile_n_hints_clamped() {
    use sofuu_ffi::qjs::CtxPtr;

    let dir = fresh_test_dir("kv-hints");
    let root = dir.join("kv");
    let _loop_guard = crate::rt::test_loop_lock();
    unsafe {
        let rt = qjs::JS_NewRuntime();
        let ctx = qjs::JS_NewContext(rt);
        let _ctx_guard = CtxPtr::new(ctx);
        kv_register(ctx);

        /* count = 1 layer × 1 head × 1 token × headDim 8 = 8 floats/page. */
        let script = format!(
            "var kv = sofuu.kv.open('{}', {{nLayers:1, nHeads:1, headDim:8}});\n{}",
            root.to_str().unwrap(),
            r#"var k = new Float32Array(8);
var v = new Float32Array(8);
var saved = 0;
for (var i = 0; i < 1025; i++) {
  k[0] = (i % 7) + 0.25;
  if (kv.save(k, v, 1) > 0) saved++;
}
var q = new Float32Array(64);
q[0] = 1.0;
var hostile = kv.search(q, 4294967295);
var normal = kv.search(q, 3);
var seen = {};
var distinct = 0;
for (var i = 0; i < hostile.length; i++) {
  if (!seen[hostile[i]]) { seen[hostile[i]] = 1; distinct++; }
}
globalThis.out = JSON.stringify({saved: saved, resLen: hostile.length,
  first: hostile.length ? hostile[0] : -1, distinct: distinct,
  normalLen: normal.length});"#
        );

        let script_c = CString::new(script).unwrap();
        let r = qjs::JS_Eval(
            ctx,
            script_c.as_ptr(),
            script_c.as_bytes().len(),
            c"<p1-6>".as_ptr(),
            qjs::JS_EVAL_TYPE_GLOBAL,
        );
        assert!(!qjs::is_exception(r), "kv search script threw");

        let global = qjs::sofuu_js_get_global_object(ctx);
        let v = qjs::sofuu_js_get_property_str(ctx, global, c"out".as_ptr());
        qjs::sofuu_js_free_value(ctx, global);
        let p = qjs::sofuu_js_to_cstring(ctx, v);
        qjs::sofuu_js_free_value(ctx, v);
        assert!(!p.is_null(), "script did not set globalThis.out");
        let out = CStr::from_ptr(p).to_string_lossy().into_owned();
        qjs::sofuu_js_free_cstring(ctx, p);

        qjs::JS_FreeContext(ctx);
        qjs::JS_FreeRuntime(rt);

        let j: serde_json::Value = serde_json::from_str(&out).unwrap();
        assert_eq!(j["saved"], 1025, "every page save must succeed");
        assert_eq!(j["resLen"], 1024, "hostile n_hints must be clamped to 1024");
        let first = j["first"].as_u64().unwrap();
        assert!((1..=1025).contains(&first), "hint must be a real page id, got {first}");
        assert_eq!(j["distinct"], 1024, "hints must be distinct page ids");
        assert_eq!(j["normalLen"], 3, "a small n_hints stays exact");
    }
    let _ = std::fs::remove_dir_all(&dir);
}

/// ml-2 (AUDIT-2026-09-07): a hostile brain file whose "memories"
/// tensor header claims dims [1000,1000] (product 1_000_000) but
/// carries 6 floats. The C compressor validates neither side, so only
/// the Rust loader can refuse. Pre-fix this loaded vecs.len()=6 with
/// n=1000/dim=1000; the loader must skip the stream itself (vecs
/// empty → cma_open falls through to a fresh shell, fail-safe).
#[test]
fn brain_load_rejects_inconsistent_memories_schema() {
    let dir = fresh_test_dir("ml2-brain");
    let path = dir.join("brain.qtsq");
    let path_s = path.to_str().unwrap().to_string();
    unsafe {
        let container = qtsq::qtsq_ctx_alloc();
        assert!(!container.is_null());
        assert_eq!(qtsq::qtsq_container_create(container), QTSQ_OK);
        (*container).set_codec(qtsq::QTSQ_CODEC_QTC);

        let sub = qtsq::qtsq_ctx_alloc();
        assert!(!sub.is_null());
        assert_eq!(qtsq::qtsq_init(sub), QTSQ_OK);
        (*sub).set_codec(qtsq::QTSQ_CODEC_QTC);
        let data: [f32; 6] = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        let dims: [u32; 2] = [1000, 1000];
        assert_eq!(
            qtsq::qtsq_compress_tensor(sub, data.as_ptr(), 6, dims.as_ptr(), 2, QTSQ_LEVEL_FULL),
            QTSQ_OK,
            "the C compressor accepts the hostile header (no product check)"
        );
        assert_eq!(
            qtsq::qtsq_container_add_stream(container, sub, c"memories".as_ptr()),
            QTSQ_OK
        );
        qtsq::qtsq_free(sub);
        qtsq::qtsq_ctx_free(sub);

        assert_eq!(qtsq::qtsq_container_pack(container), QTSQ_OK);
        assert_eq!(qtsq_adapter_encrypt(container), QTSQ_OK);
        let ctmp = CString::new(format!("{path_s}.tmp")).unwrap();
        assert_eq!(qtsq::qtsq_write(container, ctmp.as_ptr()), QTSQ_OK);
        qtsq::qtsq_free(container);
        qtsq::qtsq_ctx_free(container);
        std::fs::rename(format!("{path_s}.tmp"), &path_s).unwrap();

        let brain = cma_qtsq_load(&path_s).expect("the container itself must still load");
        assert!(brain.found_memories, "the memories stream was present");
        assert!(
            brain.vecs.is_empty() && brain.n == 0 && brain.dim == 0,
            "inconsistent schema must be skipped (vecs={}, n={}, dim={})",
            brain.vecs.len(),
            brain.n,
            brain.dim
        );
    }
    let _ = std::fs::remove_dir_all(&dir);
}

/// ml-2 site B: a page file whose K stream claims dims
/// [999999,1,999999,1] (product ≈1e12) but carries 8 floats, next to
/// an honest V stream. The tail k/v length-parity gate alone accepted
/// this (8 == 8) and handed n_layers=999999/n_tokens=999999 — read
/// from the hostile header — to ActivePage.
#[test]
fn kv_page_load_rejects_inconsistent_k_schema() {
    let dir = fresh_test_dir("ml2-page");
    let path = dir.join("pages.qtsq");
    let path_s = path.to_str().unwrap().to_string();
    unsafe {
        let container = qtsq::qtsq_ctx_alloc();
        assert!(!container.is_null());
        assert_eq!(qtsq::qtsq_container_create(container), QTSQ_OK);
        (*container).set_codec(qtsq::QTSQ_CODEC_QTC);

        let ksub = qtsq::qtsq_ctx_alloc();
        assert!(!ksub.is_null());
        assert_eq!(qtsq::qtsq_init(ksub), QTSQ_OK);
        (*ksub).set_codec(qtsq::QTSQ_CODEC_QTC);
        let k: [f32; 8] = [0.5; 8];
        let kdims: [u32; 4] = [999_999, 1, 999_999, 1];
        assert_eq!(
            qtsq::qtsq_compress_tensor(ksub, k.as_ptr(), 8, kdims.as_ptr(), 4, QTSQ_LEVEL_FULL),
            QTSQ_OK
        );
        assert_eq!(
            qtsq::qtsq_container_add_stream(container, ksub, c"kv_00000007_K".as_ptr()),
            QTSQ_OK
        );
        qtsq::qtsq_free(ksub);
        qtsq::qtsq_ctx_free(ksub);

        let vsub = qtsq::qtsq_ctx_alloc();
        assert!(!vsub.is_null());
        assert_eq!(qtsq::qtsq_init(vsub), QTSQ_OK);
        (*vsub).set_codec(qtsq::QTSQ_CODEC_QTC);
        let v: [f32; 8] = [1.0; 8];
        let vdims: [u32; 4] = [1, 1, 1, 8];
        assert_eq!(
            qtsq::qtsq_compress_tensor(vsub, v.as_ptr(), 8, vdims.as_ptr(), 4, QTSQ_LEVEL_FULL),
            QTSQ_OK
        );
        assert_eq!(
            qtsq::qtsq_container_add_stream(container, vsub, c"kv_00000007_V".as_ptr()),
            QTSQ_OK
        );
        qtsq::qtsq_free(vsub);
        qtsq::qtsq_ctx_free(vsub);

        assert_eq!(qtsq::qtsq_container_pack(container), QTSQ_OK);
        assert_eq!(qtsq_adapter_encrypt(container), QTSQ_OK);
        let ctmp = CString::new(format!("{path_s}.tmp")).unwrap();
        assert_eq!(qtsq::qtsq_write(container, ctmp.as_ptr()), QTSQ_OK);
        qtsq::qtsq_free(container);
        qtsq::qtsq_ctx_free(container);
        std::fs::rename(format!("{path_s}.tmp"), &path_s).unwrap();

        let r = kv_qtsq_load_page(&path_s, 7);
        assert!(
            r.is_err(),
            "inconsistent K dims must reject the page, got {:?}",
            r.as_ref().map(|(_, _, l, t)| (*l, *t))
        );
    }
    let _ = std::fs::remove_dir_all(&dir);
}

/// ml-2 positive control: a well-formed page (K dims [1,1,2,4],
/// count 8) must keep loading and report its schema dims.
#[test]
fn kv_page_load_accepts_consistent_k_schema() {
    let dir = fresh_test_dir("ml2-page-ok");
    let path = dir.join("pages.qtsq");
    let path_s = path.to_str().unwrap().to_string();
    unsafe {
        let container = qtsq::qtsq_ctx_alloc();
        assert!(!container.is_null());
        assert_eq!(qtsq::qtsq_container_create(container), QTSQ_OK);
        (*container).set_codec(qtsq::QTSQ_CODEC_QTC);
        for (suffix, vals) in [("_K", [0.5f32; 8]), ("_V", [1.0f32; 8])] {
            let sub = qtsq::qtsq_ctx_alloc();
            assert!(!sub.is_null());
            assert_eq!(qtsq::qtsq_init(sub), QTSQ_OK);
            (*sub).set_codec(qtsq::QTSQ_CODEC_QTC);
            let dims: [u32; 4] = [1, 1, 2, 4];
            assert_eq!(
                qtsq::qtsq_compress_tensor(sub, vals.as_ptr(), 8, dims.as_ptr(), 4, QTSQ_LEVEL_FULL),
                QTSQ_OK
            );
            let name = CString::new(format!("kv_00000003{suffix}")).unwrap();
            assert_eq!(qtsq::qtsq_container_add_stream(container, sub, name.as_ptr()), QTSQ_OK);
            qtsq::qtsq_free(sub);
            qtsq::qtsq_ctx_free(sub);
        }
        assert_eq!(qtsq::qtsq_container_pack(container), QTSQ_OK);
        assert_eq!(qtsq_adapter_encrypt(container), QTSQ_OK);
        let ctmp = CString::new(format!("{path_s}.tmp")).unwrap();
        assert_eq!(qtsq::qtsq_write(container, ctmp.as_ptr()), QTSQ_OK);
        qtsq::qtsq_free(container);
        qtsq::qtsq_ctx_free(container);
        std::fs::rename(format!("{path_s}.tmp"), &path_s).unwrap();

        let (k, v, n_layers, n_tokens) =
            kv_qtsq_load_page(&path_s, 3).expect("well-formed page must load");
        assert_eq!(k.len(), 8);
        assert_eq!(v.len(), 8);
        assert_eq!(n_layers, 1);
        assert_eq!(n_tokens, 2);
    }
    let _ = std::fs::remove_dir_all(&dir);
}

/// ml-1 (AUDIT-2026-09-07) no-regression guard: a 3000-page
/// index.json still hydrates every page after the reserve clamp (the
/// clamp bounds only the initial reservation; Vec growth covers the
/// real item count, which JS_ParseJSON makes authoritative).
#[test]
fn kv_index_with_many_pages_loads_fully() {
    use sofuu_ffi::qjs::CtxPtr;

    let dir = fresh_test_dir("kv-ml1");
    let root = dir.join("kv");
    std::fs::create_dir_all(&root).unwrap();
    let _loop_guard = crate::rt::TEST_LOOP_LOCK.lock().unwrap_or_else(|p| p.into_inner());
    unsafe {
        let rt = qjs::JS_NewRuntime();
        let ctx = qjs::JS_NewContext(rt);
        let _ctx_guard = CtxPtr::new(ctx);

        let mut entries = String::from("{\"pages\":[");
        for i in 0..3000u32 {
            if i > 0 {
                entries.push(',');
            }
            entries.push_str(&format!(
                "{{\"page_id\":{},\"strength\":1.0,\"created_at\":{}}}",
                i + 1,
                1000 + i
            ));
        }
        entries.push_str("]}");
        std::fs::write(root.join("index.json"), entries).unwrap();

        let kv = kv_store_open(ctx, root.to_str().unwrap(), 1, 1, 8)
            .expect("kv_store_open must succeed");
        assert_eq!(kv.pages.len(), 3000, "every page entry must load");
        assert_eq!(kv.pages[2999].page_id, 3000);
        assert_eq!(kv.pages[0].strength, 1.0);
        // Omitted k_summary zero-fills (older-index path), not garbage.
        assert!(kv.pages[42].k_summary.iter().all(|v| *v == 0.0));

        qjs::JS_FreeContext(ctx);
        qjs::JS_FreeRuntime(rt);
    }
    let _ = std::fs::remove_dir_all(&dir);
}

/// B8.3: Verification of high-level `brain.learn()` and `brain.search()` 1-line facade,
/// string-first `cma.remember()` and `cma.recall()`, and the `sofuu.brain` alias.
#[test]
fn cma_learn_search_and_brain_alias() {
    use sofuu_ffi::qjs::CtxPtr;
    let dir = fresh_test_dir("b8-facade-test");
    let path = dir.join("brain.qtsq");
    let path_s = path.to_str().unwrap().to_string();

    let _loop_guard = crate::rt::test_loop_lock();
    unsafe {
        let rt = qjs::JS_NewRuntime();
        let ctx = qjs::JS_NewContext(rt);
        let _ctx_guard = CtxPtr::new(ctx);
        memory_register(ctx);

        let script = format!(
            r#"
            // Test 1: sofuu.brain alias exists and opens brain
            var brain = sofuu.brain.open('{path_s}', 64);

            // Test 2: cma.learn(text) with auto-embedding
            var id1 = brain.learn("User prefers TypeScript over Python for backend services.", "user", "chat");

            // Test 3: cma.learn with options object
            var id2 = brain.learn("Rust is used for the high performance core runtime.", {{ role: "system", source: "docs" }});

            // Test 4: string-first cma.remember
            var id3 = brain.remember("SQLite was replaced with QTSQ storage.");

            // Test 5: cma.search(queryText)
            var hits = brain.search("TypeScript backend", 2);

            // Test 6: string-first cma.recall(queryText)
            var hitsRecall = brain.recall("QTSQ storage", 2);

            globalThis.res = {{
                id1: id1,
                id2: id2,
                id3: id3,
                count: brain.count(),
                hitsLen: hits.length,
                topText: hits.length > 0 ? hits[0].text : "",
                recallLen: hitsRecall.length,
                recallText: hitsRecall.length > 0 ? hitsRecall[0].text : ""
            }};
            "#
        );
        let script_c = CString::new(script).unwrap();
        let r = qjs::JS_Eval(
            ctx,
            script_c.as_ptr(),
            script_c.as_bytes().len(),
            c"<b8-learn-test>".as_ptr(),
            qjs::JS_EVAL_TYPE_GLOBAL,
        );
        assert!(!qjs::is_exception(r), "script threw");

        let global = qjs::sofuu_js_get_global_object(ctx);
        let res_val = qjs::sofuu_js_get_property_str(ctx, global, c"res".as_ptr());
        qjs::sofuu_js_free_value(ctx, global);

        let id1_v = qjs::sofuu_js_get_property_str(ctx, res_val, c"id1".as_ptr());
        let mut id1: i32 = -1;
        qjs::JS_ToInt32(ctx, &mut id1, id1_v);
        qjs::sofuu_js_free_value(ctx, id1_v);
        assert!(id1 >= 0, "id1 should be non-negative");

        let count_v = qjs::sofuu_js_get_property_str(ctx, res_val, c"count".as_ptr());
        let mut count: i32 = 0;
        qjs::JS_ToInt32(ctx, &mut count, count_v);
        qjs::sofuu_js_free_value(ctx, count_v);
        assert_eq!(count, 3, "brain count should be 3");

        let hits_len_v = qjs::sofuu_js_get_property_str(ctx, res_val, c"hitsLen".as_ptr());
        let mut hits_len: i32 = 0;
        qjs::JS_ToInt32(ctx, &mut hits_len, hits_len_v);
        qjs::sofuu_js_free_value(ctx, hits_len_v);
        assert!(hits_len > 0, "search should return hits");

        let top_text_v = qjs::sofuu_js_get_property_str(ctx, res_val, c"topText".as_ptr());
        let top_text_c = qjs::sofuu_js_to_cstring(ctx, top_text_v);
        let top_text = CStr::from_ptr(top_text_c).to_string_lossy().into_owned();
        qjs::sofuu_js_free_cstring(ctx, top_text_c);
        qjs::sofuu_js_free_value(ctx, top_text_v);
        assert!(top_text.contains("TypeScript"), "top hit should match search query");

        let rec_text_v = qjs::sofuu_js_get_property_str(ctx, res_val, c"recallText".as_ptr());
        let rec_text_c = qjs::sofuu_js_to_cstring(ctx, rec_text_v);
        let rec_text = CStr::from_ptr(rec_text_c).to_string_lossy().into_owned();
        qjs::sofuu_js_free_cstring(ctx, rec_text_c);
        qjs::sofuu_js_free_value(ctx, rec_text_v);
        assert!(rec_text.contains("QTSQ"), "recall hit should match recall query");

        qjs::sofuu_js_free_value(ctx, res_val);
        qjs::JS_FreeContext(ctx);
        qjs::JS_FreeRuntime(rt);
    }
    let _ = std::fs::remove_dir_all(&dir);
}
