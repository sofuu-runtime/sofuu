// rt/qtsq_store.rs — Opt-in/experimental `StorageBackend` adapter over
// segmented QTSQ (`rt/brain_store.rs`) (PLAN-FIX-QTSQ-AND-SQLITE-FALLBACK Q1).
//
// Keeps QTSQ cleanly behind the exact same `StorageBackend` contract as
// `SqliteStore` so callers switch formats explicitly without silent fallback
// or split-brain. SQLite WAL remains the mature default backend.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use crate::rt::brain_store as bs;
use crate::rt::storage_backend::{
    BackendKind, FlushStats, KvTableRow, MemoryMeta, MemoryRecord, StorageBackend, StorageError,
    StorageVerifyReport,
};

pub struct QtsqStore {
    path: PathBuf,
    dim: usize,
    space: String,
    epoch: u64,
    plaintext: bool,
    records: BTreeMap<u64, MemoryRecord>,
    dirty: usize,
}

impl QtsqStore {
    /// Open an existing segmented `.qtsq` store or initialize an empty in-memory
    /// handle targeting `path` (written on `flush()`). Refuses corrupt stores.
    pub fn open(path: &Path, dim: usize, space: &str, plaintext: bool) -> Result<Self, StorageError> {
        let path_s = path.to_string_lossy().to_string();
        if !path.exists() {
            return Ok(Self {
                path: path.to_path_buf(),
                dim,
                space: space.to_string(),
                epoch: 0,
                plaintext,
                records: BTreeMap::new(),
                dirty: 0,
            });
        }
        let manifest_opt = unsafe { bs::read_manifest_ex(&path_s) }
            .map_err(|rc| StorageError::corrupt(format!("qtsq manifest unreadable (rc {rc})")))?;
        let Some((m, _legacy)) = manifest_opt else {
            return Err(StorageError::corrupt(format!(
                "{}: not a segmented QTSQ store (run `sofuu brain migrate --from qtsq --to sqlite`)",
                path.display()
            )));
        };
        let store_dim = m
            .embedding
            .get("dimension")
            .and_then(|v| v.as_u64())
            .unwrap_or(0) as usize;
        if store_dim > 0 && dim > 0 && store_dim != dim {
            return Err(StorageError::invalid(format!(
                "vector dim mismatch on {}: store is {store_dim}, requested {dim}",
                path.display()
            )));
        }
        let store_space = m
            .embedding
            .get("id")
            .and_then(|v| v.as_str())
            .unwrap_or(space)
            .to_string();
        let dir = bs::segments_dir(&path_s);
        let mut records = BTreeMap::new();
        for (idx, seg) in m.segments.iter().enumerate() {
            let seg_path = format!("{dir}/{}", seg.file);
            if !seg.sha256.is_empty() {
                match bs::file_digest(&seg_path) {
                    Some(actual) if actual == seg.sha256 => {}
                    Some(actual) => {
                        return Err(StorageError::corrupt(format!(
                            "segment {} sha256 mismatch (stored {}, found {actual})",
                            seg.file, seg.sha256
                        )));
                    }
                    None => {
                        return Err(StorageError::corrupt(format!(
                            "segment {} missing or unreadable",
                            seg.file
                        )));
                    }
                }
            }
            let (intact, damaged, _leg) = unsafe { bs::read_segment_detailed(&seg_path) }
                .map_err(|rc| StorageError::corrupt(format!("segment {} decode failed (rc {rc})", seg.file)))?;
            if let Some(first) = damaged.first() {
                return Err(StorageError::corrupt(format!(
                    "segment {} record id {} CRC mismatch (stored {:08x}, found {:08x})",
                    seg.file, first.id, first.stored_crc, first.actual_crc
                )));
            }
            for rec in intact {
                let text = rec
                    .meta
                    .get("text")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .to_string();
                let tombstone = rec
                    .meta
                    .get("tier")
                    .and_then(|v| v.as_u64())
                    .map(|t| t as u8 == crate::memory::cma::TIER_FORGOTTEN)
                    .unwrap_or(false);
                let updated_ms = rec.meta.get("ts").and_then(|v| v.as_i64()).unwrap_or(0);
                records.insert(
                    rec.id as u64,
                    MemoryRecord {
                        id: rec.id as u64,
                        epoch: idx as u64,
                        text,
                        metadata: rec.meta.to_string(),
                        vec: rec.vec,
                        tombstone,
                        updated_ms,
                    },
                );
            }
        }
        Ok(Self {
            path: path.to_path_buf(),
            dim: if store_dim > 0 { store_dim } else { dim },
            space: store_space,
            epoch: m.epoch,
            plaintext: m.plaintext,
            records,
            dirty: 0,
        })
    }

    pub fn path(&self) -> &Path {
        &self.path
    }
}

impl StorageBackend for QtsqStore {
    fn backend_kind(&self) -> BackendKind {
        BackendKind::Qtsq
    }

    fn verify(&self) -> Result<StorageVerifyReport, StorageError> {
        let mut live = 0usize;
        let mut tombstones = 0usize;
        let mut corrupt_records = Vec::new();
        let mut errors = Vec::new();
        for rec in self.records.values() {
            if self.dim > 0 && rec.vec.len() != self.dim {
                corrupt_records.push(rec.id);
                errors.push(format!(
                    "record id {} dim mismatch (got {}, store {})",
                    rec.id,
                    rec.vec.len(),
                    self.dim
                ));
            }
            if rec.tombstone {
                tombstones += 1;
            } else {
                live += 1;
            }
        }
        Ok(StorageVerifyReport {
            ok: corrupt_records.is_empty(),
            backend: "qtsq",
            records: self.records.len(),
            live,
            tombstones,
            corrupt_records,
            errors,
            dim: self.dim,
        })
    }

    fn put_record(&mut self, rec: &MemoryRecord) -> Result<(), StorageError> {
        if self.dim > 0 && rec.vec.len() != self.dim {
            return Err(StorageError::invalid(format!(
                "vector dim mismatch: got {}, store {}",
                rec.vec.len(),
                self.dim
            )));
        }
        if self.dim == 0 && !rec.vec.is_empty() {
            self.dim = rec.vec.len();
        }
        self.records.insert(rec.id, rec.clone());
        self.dirty += 1;
        Ok(())
    }

    fn put_batch(&mut self, recs: &[MemoryRecord]) -> Result<(), StorageError> {
        for rec in recs {
            self.put_record(rec)?;
        }
        Ok(())
    }

    fn delete_record(&mut self, id: u64, updated_ms: i64) -> Result<(), StorageError> {
        if let Some(rec) = self.records.get_mut(&id) {
            rec.tombstone = true;
            rec.updated_ms = updated_ms;
            self.dirty += 1;
        }
        Ok(())
    }

    fn load_all_meta(&self) -> Result<Vec<MemoryMeta>, StorageError> {
        Ok(self
            .records
            .values()
            .map(|r| MemoryMeta {
                id: r.id,
                epoch: r.epoch,
                text: r.text.clone(),
                metadata: r.metadata.clone(),
                vec_dim: r.vec.len(),
                tombstone: r.tombstone,
                updated_ms: r.updated_ms,
            })
            .collect())
    }

    fn scan_vectors(&self, f: &mut dyn FnMut(u64, &[f32])) -> Result<(), StorageError> {
        for rec in self.records.values() {
            if !rec.tombstone {
                f(rec.id, &rec.vec);
            }
        }
        Ok(())
    }

    fn flush(&mut self) -> Result<FlushStats, StorageError> {
        if self.dirty == 0 && self.path.exists() {
            return Ok(FlushStats {
                written: 0,
                backend: "qtsq",
            });
        }
        let path_s = self.path.to_string_lossy().to_string();
        let dir = bs::segments_dir(&path_s);
        std::fs::create_dir_all(&dir)
            .map_err(|e| StorageError::io(format!("create {dir}: {e}")))?;
        let next_epoch = self.epoch.saturating_add(1);
        let seg_recs: Vec<bs::SegRecord> = self
            .records
            .values()
            .map(|r| {
                let mut meta: serde_json::Value = serde_json::from_str(&r.metadata)
                    .unwrap_or_else(|_| serde_json::json!({ "text": r.text }));
                if !meta.is_object() {
                    meta = serde_json::json!({ "text": r.text });
                }
                if r.tombstone {
                    meta["tier"] = serde_json::json!(crate::memory::cma::TIER_FORGOTTEN);
                }
                meta["text"] = serde_json::json!(r.text);
                meta["ts"] = serde_json::json!(r.updated_ms);
                meta["vector_index"] = serde_json::json!(r.id);
                bs::SegRecord {
                    id: r.id as u32,
                    vec: r.vec.clone(),
                    meta,
                }
            })
            .collect();
        let mut m = bs::Manifest::new(serde_json::json!({
            "id": self.space,
            "input": self.space,
            "dimension": self.dim,
            "artifact": "",
        }));
        m.epoch = next_epoch;
        m.plaintext = self.plaintext;
        if !seg_recs.is_empty() {
            let seg_name = bs::segment_file(next_epoch, 1);
            let seg_file = format!("{dir}/{seg_name}");
            unsafe { bs::write_segment_mode(&seg_file, self.dim, &seg_recs, self.plaintext) }
                .map_err(|rc| StorageError::io(format!("qtsq write_segment rc {rc}")))?;
            let sha = bs::file_digest(&seg_file)
                .ok_or_else(|| StorageError::io(format!("digest {seg_file} failed")))?;
            m.segments.push(bs::SegmentMeta {
                file: seg_name,
                records: seg_recs.len(),
                sha256: sha,
            });
        }
        m.records = seg_recs.len() as u64;
        let tmp_manifest = format!("{path_s}.tmp.{}", std::process::id());
        unsafe { bs::write_manifest_mode(&tmp_manifest, &m, self.plaintext) }
            .map_err(|rc| StorageError::io(format!("qtsq write_manifest rc {rc}")))?;
        std::fs::rename(&tmp_manifest, &self.path)
            .map_err(|e| StorageError::io(format!("publish manifest: {e}")))?;
        self.epoch = next_epoch;
        let written = self.dirty;
        self.dirty = 0;
        Ok(FlushStats {
            written,
            backend: "qtsq",
        })
    }

    fn table_upsert(&mut self, _row: &KvTableRow) -> Result<(), StorageError> {
        Err(StorageError::capability(
            "QtsqStore does not expose KV tables directly; use SqliteStore or rt::storage",
        ))
    }

    fn table_get(&self, _table: &str, _key: &str) -> Result<Option<KvTableRow>, StorageError> {
        Err(StorageError::capability(
            "QtsqStore does not expose KV tables directly; use SqliteStore or rt::storage",
        ))
    }

    fn table_delete(&mut self, _table: &str, _key: &str) -> Result<bool, StorageError> {
        Err(StorageError::capability(
            "QtsqStore does not expose KV tables directly; use SqliteStore or rt::storage",
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn qtsq_store_adapter_round_trips_and_verifies() {
        let dir = std::env::temp_dir().join(format!("sofuu_qtsq_adapter_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("brain.qtsq");

        let mut st = QtsqStore::open(&path, 4, "hash-v1", true).unwrap();
        assert_eq!(st.backend_kind(), BackendKind::Qtsq);
        st.put_batch(&[
            MemoryRecord {
                id: 0,
                epoch: 1,
                text: "alpha".into(),
                metadata: r#"{"role":"memory"}"#.into(),
                vec: vec![1.0, 0.0, 0.0, 0.0],
                tombstone: false,
                updated_ms: 10,
            },
            MemoryRecord {
                id: 1,
                epoch: 1,
                text: "beta".into(),
                metadata: r#"{"role":"memory"}"#.into(),
                vec: vec![0.0, 1.0, 0.0, 0.0],
                tombstone: false,
                updated_ms: 11,
            },
        ])
        .unwrap();
        st.delete_record(1, 12).unwrap();
        let fl = st.flush().unwrap();
        assert_eq!(fl.backend, "qtsq");
        assert_eq!(fl.written, 3);
        drop(st);

        let reopened = QtsqStore::open(&path, 4, "hash-v1", true).unwrap();
        let rep = reopened.verify().unwrap();
        assert!(rep.ok, "verify errors: {:?}", rep.errors);
        assert_eq!(rep.records, 2);
        assert_eq!(rep.live, 1);
        assert_eq!(rep.tombstones, 1);
        let err = reopened.table_get("t", "k").unwrap_err();
        assert_eq!(err.code, "E_CAPABILITY");
        let _ = std::fs::remove_dir_all(&dir);
    }
}
