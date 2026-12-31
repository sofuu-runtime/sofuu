// rt/sqlite_store.rs — Mature SQLite WAL implementation of `StorageBackend`
// (PLAN-FIX-QTSQ-AND-SQLITE-FALLBACK Q1/Q2).
//
// Guarantees:
// - Single-file ACID persistence in WAL mode (`busy_timeout = 5000`).
// - Per-record independent `vec_crc32` checked on verify/scan.
// - Corrupt files fail closed (`E_CORRUPT`); never wiped or silently replaced.
// - Zero panics / unwraps in production paths.

use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use sofuu_ffi::sqlite::{SqliteDb, SqliteError};

use crate::rt::fault_inject;
use crate::rt::storage_backend::{
    decode_vec_le, encode_vec_le, record_vec_crc32, BackendKind, FlushStats, KvTableRow,
    MemoryMeta, MemoryRecord, StorageBackend, StorageError, StorageVerifyReport,
};

pub const SQLITE_SCHEMA_VERSION: &str = "sofuu.sqlite.store/1";

const SCHEMA_SQL: &str = "
CREATE TABLE IF NOT EXISTS meta (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS memories (
    id          INTEGER PRIMARY KEY,
    epoch       INTEGER NOT NULL DEFAULT 1,
    text        TEXT NOT NULL,
    metadata    TEXT NOT NULL,
    vec_blob    BLOB NOT NULL,
    vec_dim     INTEGER NOT NULL,
    vec_crc32   INTEGER NOT NULL,
    tombstone   INTEGER NOT NULL DEFAULT 0,
    updated_ms  INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_memories_live ON memories(tombstone, updated_ms);

CREATE TABLE IF NOT EXISTS hnsw_snapshots (
    epoch       INTEGER PRIMARY KEY,
    graph_blob  BLOB NOT NULL,
    node_count  INTEGER NOT NULL,
    checksum    BLOB NOT NULL
);

CREATE TABLE IF NOT EXISTS kv_tables (
    table_name  TEXT NOT NULL,
    row_key     TEXT NOT NULL,
    row_json    TEXT NOT NULL,
    week_bucket TEXT NOT NULL,
    updated_ms  INTEGER NOT NULL,
    PRIMARY KEY (table_name, row_key)
);
CREATE INDEX IF NOT EXISTS idx_kv_week ON kv_tables(table_name, week_bucket);
";

fn now_ms() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as i64)
        .unwrap_or(0)
}

fn map_err(e: SqliteError) -> StorageError {
    if e.is_corrupt() {
        StorageError::corrupt(e.to_string())
    } else if e.is_busy() {
        StorageError::busy(e.to_string())
    } else if e.is_full() {
        StorageError::full(e.to_string())
    } else {
        StorageError::io(e.to_string())
    }
}

fn check_fault(point: &str) -> Result<(), StorageError> {
    if let Some(fault) = fault_inject::take_boundary(point) {
        return match fault.code.as_str() {
            "ENOSPC" | "E_ENOSPC" => Err(StorageError::full(fault.message)),
            "E_CORRUPT" => Err(StorageError::corrupt(fault.message)),
            _ => Err(StorageError::io(fault.message)),
        };
    }
    Ok(())
}

fn check_wal_fault(point: &str) -> Result<(), SqliteError> {
    if let Some(fault) = fault_inject::take_boundary(point) {
        use sofuu_ffi::sqlite::{SQLITE_FULL, SQLITE_IOERR};
        let code = if fault.code == "E_ENOSPC" || fault.message.starts_with("ENOSPC:") {
            SQLITE_FULL
        } else {
            SQLITE_IOERR
        };
        return Err(SqliteError::new(code, code, fault.message));
    }
    Ok(())
}

/// Refuse a torn or unrecognized WAL header before SQLite can interpret it
/// as an empty WAL. A zero-byte WAL is SQLite's valid truncated state.
fn validate_wal_header(path: &Path) -> Result<(), StorageError> {
    use std::io::{ErrorKind, Read};
    let mut name = path.as_os_str().to_os_string();
    name.push("-wal");
    let mut options = std::fs::OpenOptions::new();
    options.read(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.custom_flags(libc::O_NONBLOCK);
    }
    let mut file = match options.open(&name) {
        Ok(file) => file,
        Err(e) if e.kind() == ErrorKind::NotFound => return Ok(()),
        Err(e) => return Err(StorageError::io(format!("open WAL {name:?}: {e}"))),
    };
    let metadata = file.metadata().map_err(|e| StorageError::io(e.to_string()))?;
    if !metadata.is_file() {
        return Err(StorageError::corrupt(format!("SQLite WAL is not a regular file: {name:?}")));
    }
    let mut header = [0; 32];
    if file.read(&mut header[..1]).map_err(|e| StorageError::io(e.to_string()))? == 0 {
        return Ok(());
    }
    let corrupt = || StorageError::corrupt(format!("invalid SQLite WAL header in {name:?}"));
    file.read_exact(&mut header[1..]).map_err(|e| {
        if e.kind() == ErrorKind::UnexpectedEof { corrupt() } else { StorageError::io(e.to_string()) }
    })?;
    if valid_wal_header(&header) {
        Ok(())
    } else {
        Err(corrupt())
    }
}

pub(crate) fn valid_wal_header(header: &[u8]) -> bool {
    let Ok(header) = <&[u8; 32]>::try_from(header) else {
        return false;
    };
    let magic = u32::from_be_bytes([header[0], header[1], header[2], header[3]]);
    let version = u32::from_be_bytes([header[4], header[5], header[6], header[7]]);
    let page_size = u32::from_be_bytes([header[8], header[9], header[10], header[11]]);
    matches!(magic, 0x377f_0682 | 0x377f_0683)
        && version == 3_007_000
        && page_size.is_power_of_two()
        && (512..=65536).contains(&page_size)
}

#[derive(Clone, Debug)]
pub struct SqliteStoreConfig {
    pub dim: usize,
    pub space: String,
    pub strict_durability: bool,
    pub busy_timeout_ms: i32,
    /// When true, refuse opening/creating a plaintext SQLite store until an
    /// audited AEAD backend is linked (never silently downgrade to plaintext).
    pub require_encrypted: bool,
}

impl Default for SqliteStoreConfig {
    fn default() -> Self {
        Self {
            dim: 0,
            space: String::new(),
            strict_durability: false,
            busy_timeout_ms: 5000,
            require_encrypted: false,
        }
    }
}

/// Summary statistics returned by `sofuu brain stats <path.db>`.
#[derive(Clone, Debug, Default)]
pub struct SqliteStats {
    pub path: String,
    pub schema: String,
    pub dim: usize,
    pub space: String,
    pub records: usize,
    pub live: usize,
    pub tombstones: usize,
    pub kv_rows: usize,
    pub bytes: u64,
}

pub struct SqliteStore {
    path: PathBuf,
    db: SqliteDb,
    dim: usize,
    space: String,
    read_only: bool,
    pending_writes: usize,
}

impl SqliteStore {
    /// Open or create a read-write SQLite WAL store.
    pub fn open_rw(path: &Path, cfg: &SqliteStoreConfig) -> Result<Self, StorageError> {
        if cfg.require_encrypted {
            return Err(StorageError::capability(
                "encrypted SQLite WAL requires an audited AEAD backend (enterprise/pqc profile); refusing silent plaintext downgrade",
            ));
        }
        check_fault("fs.write")?;
        check_fault("wal.recover")?;
        validate_wal_header(path)?;
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)
                    .map_err(|e| StorageError::io(format!("create parent dir: {e}")))?;
            }
        }
        let db = SqliteDb::open_rw(path).map_err(map_err)?;
        db.set_busy_timeout(cfg.busy_timeout_ms.max(0))
            .map_err(map_err)?;
        let sync_mode = if cfg.strict_durability {
            "FULL"
        } else {
            "NORMAL"
        };
        db.exec_batch(&format!(
            "PRAGMA journal_mode = WAL;\
             PRAGMA synchronous = {sync_mode};\
             PRAGMA foreign_keys = ON;\
             PRAGMA wal_autocheckpoint = 1000;"
        ))
        .map_err(map_err)?;
        db.exec_batch(SCHEMA_SQL).map_err(map_err)?;
        db.exec_batch(super::operational_store::OP_LEDGER_SCHEMA).map_err(map_err)?;

        let existing_schema = get_meta_raw(&db, "schema_version")?;
        if let Some(ver) = &existing_schema {
            if ver != SQLITE_SCHEMA_VERSION {
                return Err(StorageError::corrupt(format!(
                    "unsupported SQLite store schema '{ver}' (expected '{SQLITE_SCHEMA_VERSION}')"
                )));
            }
        } else {
            db.transaction(|db| {
                set_meta_raw(db, "schema_version", SQLITE_SCHEMA_VERSION)?;
                set_meta_raw(db, "created_ms", &now_ms().to_string())?;
                if cfg.dim > 0 {
                    set_meta_raw(db, "dim", &cfg.dim.to_string())?;
                }
                if !cfg.space.is_empty() {
                    set_meta_raw(db, "space", &cfg.space)?;
                }
                Ok(())
            })
            .map_err(map_err)?;
        }

        let stored_dim = get_meta_raw(&db, "dim")?
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(0);
        if stored_dim > 0 && cfg.dim > 0 && stored_dim != cfg.dim {
            return Err(StorageError::invalid(format!(
                "vector dim mismatch on {}: store is {stored_dim}, requested {}",
                path.display(),
                cfg.dim
            )));
        }
        let dim = if stored_dim > 0 { stored_dim } else { cfg.dim };
        let stored_space = get_meta_raw(&db, "space")?.unwrap_or_default();
        let space = if stored_space.is_empty() {
            cfg.space.clone()
        } else {
            stored_space
        };

        Ok(Self {
            path: path.to_path_buf(),
            db,
            dim,
            space,
            read_only: false,
            pending_writes: 0,
        })
    }

    /// Open an existing SQLite WAL store strictly read-only (never creates it).
    pub fn open_ro(path: &Path) -> Result<Self, StorageError> {
        check_fault("fs.read")?;
        check_fault("wal.recover")?;
        validate_wal_header(path)?;
        let mut db = SqliteDb::open_ro(path).map_err(map_err)?;
        db.set_busy_timeout(5000).map_err(map_err)?;
        let schema_res = get_meta_raw(&db, "schema_version");
        let schema = match schema_res {
            Ok(s) => s,
            Err(e) if e.code == "E_IO" && e.message.contains("sqlite(14/") => {
                // Cleanly-closed WAL files have no `-shm` sidecar; macOS
                // libsqlite3 rejects plain `SQLITE_OPEN_READONLY` with 14
                // unless no non-empty `-wal` exists and we read immutably.
                let wal_path = PathBuf::from(format!("{}-wal", path.display()));
                let wal_non_empty = std::fs::metadata(&wal_path)
                    .map(|m| m.len() > 0)
                    .unwrap_or(false);
                if wal_non_empty {
                    return Err(e);
                }
                db = SqliteDb::open_ro_immutable(path).map_err(map_err)?;
                get_meta_raw(&db, "schema_version")?
            }
            Err(e) => return Err(e),
        }
        .ok_or_else(|| StorageError::corrupt("missing schema_version in meta table"))?;
        if schema != SQLITE_SCHEMA_VERSION {
            return Err(StorageError::corrupt(format!(
                "unsupported SQLite store schema '{schema}' (expected '{SQLITE_SCHEMA_VERSION}')"
            )));
        }
        let dim = get_meta_raw(&db, "dim")?
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(0);
        let space = get_meta_raw(&db, "space")?.unwrap_or_default();
        Ok(Self {
            path: path.to_path_buf(),
            db,
            dim,
            space,
            read_only: true,
            pending_writes: 0,
        })
    }

    pub fn dim(&self) -> usize {
        self.dim
    }

    pub fn space(&self) -> &str {
        &self.space
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn set_meta(&self, key: &str, value: &str) -> Result<(), StorageError> {
        if self.read_only {
            return Err(StorageError::io("store is opened read-only"));
        }
        set_meta_raw(&self.db, key, value).map_err(map_err)
    }

    pub fn get_meta(&self, key: &str) -> Result<Option<String>, StorageError> {
        get_meta_raw(&self.db, key)
    }

    /// Load every stored record (including vectors), verifying per-record CRCs.
    pub fn load_all_records(&self) -> Result<Vec<MemoryRecord>, StorageError> {
        check_fault("fs.read")?;
        let mut stmt = self
            .db
            .prepare(
                "SELECT id, epoch, text, metadata, vec_blob, vec_dim, vec_crc32, tombstone, updated_ms \
                 FROM memories ORDER BY id ASC;",
            )
            .map_err(map_err)?;
        let mut out = Vec::new();
        while stmt.step().map_err(map_err)? {
            let id = stmt.column_int64(0) as u64;
            let epoch = stmt.column_int64(1) as u64;
            let text = stmt.column_text(2);
            let metadata = stmt.column_text(3);
            let blob = stmt.column_blob(4);
            let vec_dim = stmt.column_int64(5).max(0) as usize;
            let stored_crc = stmt.column_int64(6) as u32;
            let tombstone = stmt.column_int64(7) != 0;
            let updated_ms = stmt.column_int64(8);
            let got_crc = record_vec_crc32(id, &text, &metadata, &blob);
            if got_crc != stored_crc {
                return Err(StorageError::corrupt(format!(
                    "record id {id} failed vec_crc32 (stored {stored_crc:08x}, found {got_crc:08x})"
                )));
            }
            let vec = decode_vec_le(&blob, vec_dim)?;
            out.push(MemoryRecord {
                id,
                epoch,
                text,
                metadata,
                vec,
                tombstone,
                updated_ms,
            });
        }
        Ok(out)
    }

    /// Collect honest store statistics (records, live, tombstones, kv rows, bytes).
    pub fn stats(&self) -> Result<SqliteStats, StorageError> {
        let mut s = self
            .db
            .prepare(
                "SELECT COUNT(*), COALESCE(SUM(CASE WHEN tombstone = 0 THEN 1 ELSE 0 END), 0), \
                 COALESCE(SUM(CASE WHEN tombstone != 0 THEN 1 ELSE 0 END), 0) FROM memories;",
            )
            .map_err(map_err)?;
        let (records, live, tombstones) = if s.step().map_err(map_err)? {
            (
                s.column_int64(0).max(0) as usize,
                s.column_int64(1).max(0) as usize,
                s.column_int64(2).max(0) as usize,
            )
        } else {
            (0, 0, 0)
        };
        drop(s);
        let mut kv = self
            .db
            .prepare("SELECT COUNT(*) FROM kv_tables;")
            .map_err(map_err)?;
        let kv_rows = if kv.step().map_err(map_err)? {
            kv.column_int64(0).max(0) as usize
        } else {
            0
        };
        drop(kv);
        let main_bytes = std::fs::metadata(&self.path).map(|m| m.len()).unwrap_or(0);
        let wal_path = PathBuf::from(format!("{}-wal", self.path.display()));
        let wal_bytes = std::fs::metadata(&wal_path).map(|m| m.len()).unwrap_or(0);
        Ok(SqliteStats {
            path: self.path.display().to_string(),
            schema: SQLITE_SCHEMA_VERSION.to_string(),
            dim: self.dim,
            space: self.space.clone(),
            records,
            live,
            tombstones,
            kv_rows,
            bytes: main_bytes.saturating_add(wal_bytes),
        })
    }

    /// Scan all rows belonging to a single logical table (used by `W_BRAIN` to
    /// restore committed idempotent operations without a sidecar `ops.json`).
    pub fn table_scan(&self, table: &str) -> Result<Vec<KvTableRow>, StorageError> {
        let mut stmt = self
            .db
            .prepare(
                "SELECT table_name, row_key, row_json, week_bucket, updated_ms \
                 FROM kv_tables WHERE table_name = ?1 ORDER BY row_key ASC;",
            )
            .map_err(map_err)?;
        stmt.bind_text(1, table).map_err(map_err)?;
        let mut out = Vec::new();
        while stmt.step().map_err(map_err)? {
            out.push(KvTableRow {
                table_name: stmt.column_text(0),
                row_key: stmt.column_text(1),
                row_json: stmt.column_text(2),
                week_bucket: stmt.column_text(3),
                updated_ms: stmt.column_int64(4),
            });
        }
        Ok(out)
    }

    /// Record an explicit migration/lineage key-value pair in `meta`.
    pub fn checkpoint_truncate(&self) -> Result<(), StorageError> {
        if self.read_only {
            return Ok(());
        }
        self.db
            .exec_batch("PRAGMA wal_checkpoint(TRUNCATE);")
            .map_err(map_err)
    }

    fn upsert_one(db: &SqliteDb, dim: usize, rec: &MemoryRecord) -> Result<(), SqliteError> {
        let _ = dim;
        let blob = encode_vec_le(&rec.vec);
        let crc = record_vec_crc32(rec.id, &rec.text, &rec.metadata, &blob);
        let mut stmt = db.prepare(
            "INSERT INTO memories (id, epoch, text, metadata, vec_blob, vec_dim, vec_crc32, tombstone, updated_ms) \
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9) \
             ON CONFLICT(id) DO UPDATE SET \
               epoch = excluded.epoch, \
               text = excluded.text, \
               metadata = excluded.metadata, \
               vec_blob = excluded.vec_blob, \
               vec_dim = excluded.vec_dim, \
               vec_crc32 = excluded.vec_crc32, \
               tombstone = excluded.tombstone, \
               updated_ms = excluded.updated_ms;",
        )?;
        stmt.bind_int64(1, rec.id as i64)?;
        stmt.bind_int64(2, rec.epoch as i64)?;
        stmt.bind_text(3, &rec.text)?;
        stmt.bind_text(4, &rec.metadata)?;
        stmt.bind_blob(5, &blob)?;
        stmt.bind_int64(6, rec.vec.len() as i64)?;
        stmt.bind_int64(7, crc as i64)?;
        stmt.bind_int64(8, if rec.tombstone { 1 } else { 0 })?;
        stmt.bind_int64(9, rec.updated_ms)?;
        stmt.step()?;
        Ok(())
    }
}

fn get_meta_raw(db: &SqliteDb, key: &str) -> Result<Option<String>, StorageError> {
    let mut stmt = db
        .prepare("SELECT value FROM meta WHERE key = ?1;")
        .map_err(map_err)?;
    stmt.bind_text(1, key).map_err(map_err)?;
    if stmt.step().map_err(map_err)? {
        Ok(Some(stmt.column_text(0)))
    } else {
        Ok(None)
    }
}

fn set_meta_raw(db: &SqliteDb, key: &str, value: &str) -> Result<(), SqliteError> {
    let mut stmt = db.prepare(
        "INSERT INTO meta (key, value) VALUES (?1, ?2) \
         ON CONFLICT(key) DO UPDATE SET value = excluded.value;",
    )?;
    stmt.bind_text(1, key)?;
    stmt.bind_text(2, value)?;
    stmt.step()?;
    Ok(())
}

impl SqliteStore {
    pub(crate) fn load_brain_ops(&self) -> Result<Vec<(String, String)>, StorageError> {
        let mut stmt = self.db.prepare(
            "SELECT op_id, body FROM op_ledger WHERE scope=?1 ORDER BY op_id",
        ).map_err(map_err)?;
        stmt.bind_text(1, super::operational_store::BRAIN_SCOPE).map_err(map_err)?;
        let mut ops = Vec::new();
        while stmt.step().map_err(map_err)? {
            ops.push((stmt.column_text(0), stmt.column_text(1)));
        }
        Ok(ops)
    }

    pub(crate) fn put_batch_with_ops(&mut self, recs: &[MemoryRecord], ops: &[(String, String)]) -> Result<(), StorageError> {
        if self.read_only {
            return Err(StorageError::io("store is opened read-only"));
        }
        if recs.is_empty() {
            return Ok(());
        }
        for rec in recs {
            if self.dim > 0 && rec.vec.len() != self.dim {
                return Err(StorageError::invalid(format!(
                    "vector dim mismatch on id {}: got {}, store {}",
                    rec.id,
                    rec.vec.len(),
                    self.dim
                )));
            }
        }
        let dim = self.dim;
        self.db
            .transaction(|db| {
                for rec in recs {
                    check_wal_fault("wal.record")?;
                    Self::upsert_one(db, dim, rec)?;
                }
                for (id, body) in ops {
                    super::operational_store::op_insert(
                        db, super::operational_store::BRAIN_SCOPE, id, body,
                    )?;
                }
                if dim == 0 {
                    if let Some(first) = recs.iter().find(|r| !r.vec.is_empty()) {
                        set_meta_raw(db, "dim", &first.vec.len().to_string())?;
                    }
                }
                check_wal_fault("wal.publish")?;
                check_wal_fault("wal.commit")
            })
            .map_err(map_err)?;
        if self.dim == 0 {
            if let Some(first) = recs.iter().find(|r| !r.vec.is_empty()) {
                self.dim = first.vec.len();
            }
        }
        self.pending_writes += recs.len();
        Ok(())
    }

}

impl StorageBackend for SqliteStore {
    fn backend_kind(&self) -> BackendKind {
        BackendKind::Sqlite
    }

    fn verify(&self) -> Result<StorageVerifyReport, StorageError> {
        let mut report = StorageVerifyReport {
            ok: true,
            backend: "sqlite",
            dim: self.dim,
            ..Default::default()
        };

        let mut chk = self
            .db
            .prepare("PRAGMA integrity_check;")
            .map_err(map_err)?;
        while chk.step().map_err(map_err)? {
            let line = chk.column_text(0);
            if line != "ok" {
                report.ok = false;
                report.errors.push(format!("integrity_check: {line}"));
            }
        }
        drop(chk);

        let mut stmt = self
            .db
            .prepare("SELECT id, text, metadata, vec_blob, vec_dim, vec_crc32, tombstone FROM memories ORDER BY id ASC;")
            .map_err(map_err)?;
        while stmt.step().map_err(map_err)? {
            let id = stmt.column_int64(0) as u64;
            let text = stmt.column_text(1);
            let metadata = stmt.column_text(2);
            let blob = stmt.column_blob(3);
            let vec_dim = stmt.column_int64(4).max(0) as usize;
            let stored_crc = stmt.column_int64(5) as u32;
            let tombstone = stmt.column_int64(6) != 0;
            report.records += 1;
            if tombstone {
                report.tombstones += 1;
            } else {
                report.live += 1;
            }
            let got_crc = record_vec_crc32(id, &text, &metadata, &blob);
            if got_crc != stored_crc {
                report.ok = false;
                report.corrupt_records.push(id);
                report.errors.push(format!(
                    "record id {id} vec_crc32 mismatch (stored {stored_crc:08x}, found {got_crc:08x})"
                ));
            }
            if let Err(e) = decode_vec_le(&blob, vec_dim) {
                report.ok = false;
                if !report.corrupt_records.contains(&id) {
                    report.corrupt_records.push(id);
                }
                report.errors.push(format!("record id {id}: {}", e.message));
            }
            if self.dim > 0 && vec_dim != self.dim {
                report.ok = false;
                report.errors.push(format!(
                    "record id {id} dim mismatch (got {vec_dim}, store {})",
                    self.dim
                ));
            }
        }
        Ok(report)
    }

    fn put_record(&mut self, rec: &MemoryRecord) -> Result<(), StorageError> {
        if self.read_only {
            return Err(StorageError::io("store is opened read-only"));
        }
        check_fault("wal.commit")?;
        if self.dim > 0 && rec.vec.len() != self.dim {
            return Err(StorageError::invalid(format!(
                "vector dim mismatch: got {}, store {}",
                rec.vec.len(),
                self.dim
            )));
        }
        Self::upsert_one(&self.db, self.dim, rec).map_err(map_err)?;
        if self.dim == 0 && !rec.vec.is_empty() {
            self.dim = rec.vec.len();
            let _ = set_meta_raw(&self.db, "dim", &self.dim.to_string());
        }
        self.pending_writes += 1;
        Ok(())
    }

    fn put_batch(&mut self, recs: &[MemoryRecord]) -> Result<(), StorageError> {
        self.put_batch_with_ops(recs, &[])
    }

    fn delete_record(&mut self, id: u64, updated_ms: i64) -> Result<(), StorageError> {
        if self.read_only {
            return Err(StorageError::io("store is opened read-only"));
        }
        check_fault("wal.commit")?;
        let mut stmt = self
            .db
            .prepare("UPDATE memories SET tombstone = 1, updated_ms = ?2 WHERE id = ?1;")
            .map_err(map_err)?;
        stmt.bind_int64(1, id as i64).map_err(map_err)?;
        stmt.bind_int64(2, updated_ms).map_err(map_err)?;
        stmt.step().map_err(map_err)?;
        self.pending_writes += 1;
        Ok(())
    }

    fn load_all_meta(&self) -> Result<Vec<MemoryMeta>, StorageError> {
        let mut stmt = self
            .db
            .prepare("SELECT id, epoch, text, metadata, vec_dim, tombstone, updated_ms FROM memories ORDER BY id ASC;")
            .map_err(map_err)?;
        let mut out = Vec::new();
        while stmt.step().map_err(map_err)? {
            out.push(MemoryMeta {
                id: stmt.column_int64(0) as u64,
                epoch: stmt.column_int64(1) as u64,
                text: stmt.column_text(2),
                metadata: stmt.column_text(3),
                vec_dim: stmt.column_int64(4).max(0) as usize,
                tombstone: stmt.column_int64(5) != 0,
                updated_ms: stmt.column_int64(6),
            });
        }
        Ok(out)
    }

    fn scan_vectors(&self, f: &mut dyn FnMut(u64, &[f32])) -> Result<(), StorageError> {
        let mut stmt = self
            .db
            .prepare("SELECT id, text, metadata, vec_blob, vec_dim, vec_crc32 FROM memories WHERE tombstone = 0 ORDER BY id ASC;")
            .map_err(map_err)?;
        while stmt.step().map_err(map_err)? {
            let id = stmt.column_int64(0) as u64;
            let text = stmt.column_text(1);
            let metadata = stmt.column_text(2);
            let blob = stmt.column_blob(3);
            let vec_dim = stmt.column_int64(4).max(0) as usize;
            let stored_crc = stmt.column_int64(5) as u32;
            let got_crc = record_vec_crc32(id, &text, &metadata, &blob);
            if got_crc != stored_crc {
                return Err(StorageError::corrupt(format!(
                    "record id {id} failed vec_crc32 (stored {stored_crc:08x}, found {got_crc:08x})"
                )));
            }
            let vec = decode_vec_le(&blob, vec_dim)?;
            f(id, &vec);
        }
        Ok(())
    }

    fn flush(&mut self) -> Result<FlushStats, StorageError> {
        if self.read_only {
            return Ok(FlushStats {
                written: 0,
                backend: "sqlite",
            });
        }
        check_fault("wal.commit")?;
        self.db
            .exec_batch("PRAGMA wal_checkpoint(PASSIVE);")
            .map_err(map_err)?;
        let written = self.pending_writes;
        self.pending_writes = 0;
        Ok(FlushStats {
            written,
            backend: "sqlite",
        })
    }

    fn table_upsert(&mut self, row: &KvTableRow) -> Result<(), StorageError> {
        if self.read_only {
            return Err(StorageError::io("store is opened read-only"));
        }
        check_fault("wal.commit")?;
        let mut stmt = self
            .db
            .prepare(
                "INSERT INTO kv_tables (table_name, row_key, row_json, week_bucket, updated_ms) \
                 VALUES (?1, ?2, ?3, ?4, ?5) \
                 ON CONFLICT(table_name, row_key) DO UPDATE SET \
                   row_json = excluded.row_json, \
                   week_bucket = excluded.week_bucket, \
                   updated_ms = excluded.updated_ms;",
            )
            .map_err(map_err)?;
        stmt.bind_text(1, &row.table_name).map_err(map_err)?;
        stmt.bind_text(2, &row.row_key).map_err(map_err)?;
        stmt.bind_text(3, &row.row_json).map_err(map_err)?;
        stmt.bind_text(4, &row.week_bucket).map_err(map_err)?;
        stmt.bind_int64(5, row.updated_ms).map_err(map_err)?;
        stmt.step().map_err(map_err)?;
        self.pending_writes += 1;
        Ok(())
    }

    fn table_get(&self, table: &str, key: &str) -> Result<Option<KvTableRow>, StorageError> {
        let mut stmt = self
            .db
            .prepare(
                "SELECT table_name, row_key, row_json, week_bucket, updated_ms \
                 FROM kv_tables WHERE table_name = ?1 AND row_key = ?2;",
            )
            .map_err(map_err)?;
        stmt.bind_text(1, table).map_err(map_err)?;
        stmt.bind_text(2, key).map_err(map_err)?;
        if stmt.step().map_err(map_err)? {
            Ok(Some(KvTableRow {
                table_name: stmt.column_text(0),
                row_key: stmt.column_text(1),
                row_json: stmt.column_text(2),
                week_bucket: stmt.column_text(3),
                updated_ms: stmt.column_int64(4),
            }))
        } else {
            Ok(None)
        }
    }

    fn table_delete(&mut self, table: &str, key: &str) -> Result<bool, StorageError> {
        if self.read_only {
            return Err(StorageError::io("store is opened read-only"));
        }
        check_fault("wal.commit")?;
        let mut stmt = self
            .db
            .prepare("DELETE FROM kv_tables WHERE table_name = ?1 AND row_key = ?2;")
            .map_err(map_err)?;
        stmt.bind_text(1, table).map_err(map_err)?;
        stmt.bind_text(2, key).map_err(map_err)?;
        stmt.step().map_err(map_err)?;
        Ok(self.db.changes() > 0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    fn tmp_dir(tag: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let dir = std::env::temp_dir().join(format!("sofuu_sqstore_{tag}_{nanos}_{}", std::process::id()));
        let _ = fs::create_dir_all(&dir);
        dir
    }

    #[test]
    fn crud_batch_verify_and_tombstone_round_trip() {
        let dir = tmp_dir("crud");
        let path = dir.join("brain.db");
        let cfg = SqliteStoreConfig {
            dim: 4,
            space: "hash-4".into(),
            strict_durability: true,
            busy_timeout_ms: 5000,
            require_encrypted: false,
        };
        let mut store = SqliteStore::open_rw(&path, &cfg).unwrap();
        let batch = vec![
            MemoryRecord {
                id: 0,
                epoch: 1,
                text: "alpha".into(),
                metadata: r#"{"role":"user"}"#.into(),
                vec: vec![1.0, 0.0, 0.0, 0.0],
                tombstone: false,
                updated_ms: 100,
            },
            MemoryRecord {
                id: 1,
                epoch: 1,
                text: "beta".into(),
                metadata: r#"{"role":"assistant"}"#.into(),
                vec: vec![0.0, 1.0, 0.0, 0.0],
                tombstone: false,
                updated_ms: 101,
            },
        ];
        store.put_batch(&batch).unwrap();
        store.delete_record(1, 102).unwrap();
        store
            .table_upsert(&KvTableRow {
                table_name: "notes".into(),
                row_key: "k1".into(),
                row_json: r#"{"v":1}"#.into(),
                week_bucket: "2026_w52".into(),
                updated_ms: 103,
            })
            .unwrap();
        let stats = store.flush().unwrap();
        assert_eq!(stats.backend, "sqlite");
        assert_eq!(stats.written, 4);
        drop(store);

        let ro = SqliteStore::open_ro(&path).unwrap();
        let rep = ro.verify().unwrap();
        assert!(rep.ok, "verify errors: {:?}", rep.errors);
        assert_eq!(rep.records, 2);
        assert_eq!(rep.live, 1);
        assert_eq!(rep.tombstones, 1);

        let mut seen = Vec::new();
        ro.scan_vectors(&mut |id, v| seen.push((id, v.to_vec()))).unwrap();
        assert_eq!(seen.len(), 1);
        assert_eq!(seen[0].0, 0);

        let row = ro.table_get("notes", "k1").unwrap().unwrap();
        assert_eq!(row.row_json, r#"{"v":1}"#);
        let st = ro.stats().unwrap();
        assert_eq!(st.kv_rows, 1);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn vec_crc32_catches_silent_blob_corruption() {
        let dir = tmp_dir("bitrot");
        let path = dir.join("brain.db");
        let cfg = SqliteStoreConfig {
            dim: 3,
            space: "hash-3".into(),
            ..Default::default()
        };
        let mut store = SqliteStore::open_rw(&path, &cfg).unwrap();
        store
            .put_record(&MemoryRecord {
                id: 0,
                epoch: 1,
                text: "secret".into(),
                metadata: "{}".into(),
                vec: vec![1.0, 2.0, 3.0],
                tombstone: false,
                updated_ms: 1,
            })
            .unwrap();
        store.flush().unwrap();
        drop(store);

        // Tamper directly in SQLite (simulating silent corruption outside page CRC).
        let raw = SqliteDb::open_rw(&path).unwrap();
        raw.exec_batch("UPDATE memories SET text = 'tampered' WHERE id = 0;").unwrap();
        drop(raw);

        let ro = SqliteStore::open_ro(&path).unwrap();
        let rep = ro.verify().unwrap();
        assert!(!rep.ok);
        assert_eq!(rep.corrupt_records, vec![0]);
        let err = ro.load_all_records().unwrap_err();
        assert!(err.is_corrupt);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn corrupt_non_sqlite_file_fails_closed() {
        let dir = tmp_dir("corruptfile");
        let path = dir.join("bad.db");
        fs::write(&path, b"garbage bytes that are definitely not sqlite").unwrap();
        let err = SqliteStore::open_ro(&path).err().expect("must fail");
        assert!(err.is_corrupt, "got {err}");
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn dim_mismatch_is_rejected_without_clobbering() {
        let dir = tmp_dir("dim");
        let path = dir.join("brain.db");
        let mut store = SqliteStore::open_rw(
            &path,
            &SqliteStoreConfig {
                dim: 4,
                space: "hash-4".into(),
                ..Default::default()
            },
        )
        .unwrap();
        let err = store
            .put_record(&MemoryRecord {
                id: 0,
                epoch: 1,
                text: "bad".into(),
                metadata: "{}".into(),
                vec: vec![1.0, 2.0],
                tombstone: false,
                updated_ms: 1,
            })
            .unwrap_err();
        assert_eq!(err.code, "E_INVALID");
        assert_eq!(store.verify().unwrap().records, 0);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn concurrent_wal_writer_and_reader_stay_consistent() {
        let dir = tmp_dir("walconc");
        let path = dir.join("brain.db");
        let cfg = SqliteStoreConfig {
            dim: 2,
            space: "hash-2".into(),
            strict_durability: false,
            busy_timeout_ms: 5000,
            require_encrypted: false,
        };
        let mut init = SqliteStore::open_rw(&path, &cfg).unwrap();
        init.put_record(&MemoryRecord {
            id: 0,
            epoch: 1,
            text: "seed".into(),
            metadata: "{}".into(),
            vec: vec![1.0, 0.0],
            tombstone: false,
            updated_ms: 1,
        })
        .unwrap();
        init.flush().unwrap();
        drop(init);

        let p_w = path.clone();
        let p_r = path.clone();
        let writer = std::thread::spawn(move || {
            let mut st = SqliteStore::open_rw(&p_w, &cfg).unwrap();
            for i in 1u64..=40 {
                st.put_batch(&[MemoryRecord {
                    id: i,
                    epoch: i + 1,
                    text: format!("rec-{i}"),
                    metadata: "{}".into(),
                    vec: vec![i as f32, 1.0],
                    tombstone: false,
                    updated_ms: i as i64,
                }])
                .unwrap();
            }
            st.flush().unwrap();
        });
        let reader = std::thread::spawn(move || {
            let st = SqliteStore::open_ro(&p_r).unwrap();
            let mut prev = 0usize;
            for _ in 0..40 {
                let recs = st.load_all_records().unwrap();
                assert!(recs.len() >= prev, "record count went backwards");
                prev = recs.len();
            }
            prev
        });
        writer.join().unwrap();
        let _seen = reader.join().unwrap();

        let ro = SqliteStore::open_ro(&path).unwrap();
        let rep = ro.verify().unwrap();
        assert!(rep.ok, "verify failed: {:?}", rep.errors);
        assert_eq!(rep.records, 41);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn fault_inject_wal_commit_enospc_fails_closed() {
        // Subprocess so SOFUU_FAULT_INJECT's OnceLock is isolated from sibling tests.
        if std::env::var("SOFUU_SQLITE_FAULT_CHILD").as_deref() == Ok("1") {
            let dir = tmp_dir("enospc");
            let path = dir.join("brain.db");
            let mut st = SqliteStore::open_rw(
                &path,
                &SqliteStoreConfig {
                    dim: 2,
                    space: "hash-2".into(),
                    ..Default::default()
                },
            )
            .unwrap();
            let err = st
                .put_batch(&[MemoryRecord {
                    id: 0,
                    epoch: 1,
                    text: "must-fail".into(),
                    metadata: "{}".into(),
                    vec: vec![1.0, 2.0],
                    tombstone: false,
                    updated_ms: 1,
                }])
                .unwrap_err();
            assert_eq!(err.code, "E_ENOSPC", "got {err}");
            assert_eq!(st.verify().unwrap().records, 0);
            let _ = fs::remove_dir_all(&dir);
            return;
        }
        let exe = std::env::current_exe().unwrap();
        let status = std::process::Command::new(exe)
            .args([
                "--exact",
                "rt::sqlite_store::tests::fault_inject_wal_commit_enospc_fails_closed",
                "--nocapture",
            ])
            .env("SOFUU_SQLITE_FAULT_CHILD", "1")
            .env("SOFUU_FAULT_INJECT", "wal.commit=ENOSPC")
            .status()
            .unwrap();
        assert!(status.success(), "child fault-injection test failed");
    }

    #[test]
    fn require_encrypted_fails_closed_instead_of_plaintext() {
        let dir = tmp_dir("reqenc");
        let path = dir.join("secret.db");
        let err = SqliteStore::open_rw(
            &path,
            &SqliteStoreConfig {
                dim: 2,
                space: "hash-2".into(),
                strict_durability: false,
                busy_timeout_ms: 5000,
                require_encrypted: true,
            },
        )
        .err()
        .expect("must refuse plaintext downgrade");
        assert_eq!(err.code, "E_CAPABILITY");
        assert!(!path.exists(), "must not create unencrypted file on refusal");
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn fault_inject_wal_commit_eio_fails_closed() {
        if std::env::var("SOFUU_SQLITE_EIO_CHILD").as_deref() == Ok("1") {
            let dir = tmp_dir("eio");
            let path = dir.join("brain.db");
            let mut st = SqliteStore::open_rw(
                &path,
                &SqliteStoreConfig {
                    dim: 2,
                    space: "hash-2".into(),
                    ..Default::default()
                },
            )
            .unwrap();
            let err = st
                .put_batch(&[MemoryRecord {
                    id: 0,
                    epoch: 1,
                    text: "must-fail-eio".into(),
                    metadata: "{}".into(),
                    vec: vec![1.0, 2.0],
                    tombstone: false,
                    updated_ms: 1,
                }])
                .unwrap_err();
            assert_eq!(err.code, "E_IO", "got {err}");
            assert_eq!(st.verify().unwrap().records, 0);
            let _ = fs::remove_dir_all(&dir);
            return;
        }
        let exe = std::env::current_exe().unwrap();
        let status = std::process::Command::new(exe)
            .args([
                "--exact",
                "rt::sqlite_store::tests::fault_inject_wal_commit_eio_fails_closed",
                "--nocapture",
            ])
            .env("SOFUU_SQLITE_EIO_CHILD", "1")
            .env("SOFUU_FAULT_INJECT", "wal.commit=EIO")
            .status()
            .unwrap();
        assert!(status.success(), "child EIO fault-injection test failed");
    }

    #[cfg(unix)]
    #[test]
    fn sigkill_mid_batch_recovers_consistent_wal() {
        if std::env::var("SOFUU_SQLITE_KILL_CHILD").as_deref() == Ok("1") {
            let path = PathBuf::from(std::env::var("SOFUU_SQLITE_KILL_PATH").unwrap());
            let mut st = SqliteStore::open_rw(
                &path,
                &SqliteStoreConfig {
                    dim: 4,
                    space: "hash-4".into(),
                    strict_durability: false,
                    busy_timeout_ms: 5000,
                    require_encrypted: false,
                },
            )
            .unwrap();
            for ep in 1u64..=5000 {
                let recs: Vec<MemoryRecord> = (0..10u64)
                    .map(|j| MemoryRecord {
                        id: (ep - 1) * 10 + j,
                        epoch: ep,
                        text: format!("batch-{ep}-{j}"),
                        metadata: "{}".into(),
                        vec: vec![ep as f32, j as f32, 1.0, 0.0],
                        tombstone: false,
                        updated_ms: ep as i64,
                    })
                    .collect();
                let _ = st.put_batch(&recs);
                if ep == 1 {
                    println!("READY");
                    use std::io::Write;
                    let _ = std::io::stdout().flush();
                }
            }
            return;
        }
        let dir = tmp_dir("sigkill");
        let path = dir.join("brain.db");
        let exe = std::env::current_exe().unwrap();
        let mut child = std::process::Command::new(exe)
            .args([
                "--exact",
                "rt::sqlite_store::tests::sigkill_mid_batch_recovers_consistent_wal",
                "--nocapture",
            ])
            .env("SOFUU_SQLITE_KILL_CHILD", "1")
            .env("SOFUU_SQLITE_KILL_PATH", &path)
            .stdout(std::process::Stdio::piped())
            .spawn()
            .unwrap();
        // Wait for at least batch 1, then SIGKILL mid-flight.
        if let Some(stdout) = child.stdout.take() {
            use std::io::{BufRead, BufReader};
            for line in BufReader::new(stdout).lines().map_while(Result::ok) {
                if line.contains("READY") {
                    break;
                }
            }
        }
        std::thread::sleep(std::time::Duration::from_millis(25));
        unsafe { libc::kill(child.id() as libc::pid_t, libc::SIGKILL) };
        let _ = child.wait();

        let ro = SqliteStore::open_rw(
            &path,
            &SqliteStoreConfig {
                dim: 4,
                space: "hash-4".into(),
                ..Default::default()
            },
        )
        .unwrap();
        let rep = ro.verify().unwrap();
        assert!(rep.ok, "WAL verify after SIGKILL failed: {:?}", rep.errors);
        assert!(rep.records >= 10, "expected >=10 committed records, got {}", rep.records);
        assert_eq!(rep.records % 10, 0, "atomic batch boundary violated: {}", rep.records);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn two_process_concurrent_wal_read_write_stays_consistent() {
        let mode = std::env::var("SOFUU_SQLITE_MP_ROLE").unwrap_or_default();
        if mode == "writer" || mode == "reader" {
            let path = PathBuf::from(std::env::var("SOFUU_SQLITE_MP_PATH").unwrap());
            if mode == "writer" {
                let mut st = SqliteStore::open_rw(
                    &path,
                    &SqliteStoreConfig {
                        dim: 2,
                        space: "hash-2".into(),
                        strict_durability: false,
                        busy_timeout_ms: 5000,
                        require_encrypted: false,
                    },
                )
                .unwrap();
                for i in 1u64..=60 {
                    st.put_batch(&[MemoryRecord {
                        id: i,
                        epoch: i + 1,
                        text: format!("mp-{i}"),
                        metadata: "{}".into(),
                        vec: vec![i as f32, 2.0],
                        tombstone: false,
                        updated_ms: i as i64,
                    }])
                    .unwrap();
                }
                st.flush().unwrap();
            } else {
                let st = SqliteStore::open_ro(&path).unwrap();
                let mut prev = 0usize;
                for _ in 0..80 {
                    let recs = st.load_all_records().unwrap();
                    assert!(recs.len() >= prev, "record count went backwards across processes");
                    prev = recs.len();
                    std::thread::sleep(std::time::Duration::from_millis(1));
                }
            }
            return;
        }
        let dir = tmp_dir("mp");
        let path = dir.join("brain.db");
        let mut init = SqliteStore::open_rw(
            &path,
            &SqliteStoreConfig {
                dim: 2,
                space: "hash-2".into(),
                ..Default::default()
            },
        )
        .unwrap();
        init.put_record(&MemoryRecord {
            id: 0,
            epoch: 1,
            text: "seed".into(),
            metadata: "{}".into(),
            vec: vec![1.0, 0.0],
            tombstone: false,
            updated_ms: 1,
        })
        .unwrap();
        init.flush().unwrap();
        drop(init);

        let exe = std::env::current_exe().unwrap();
        let mut w = std::process::Command::new(&exe)
            .args(["--exact", "rt::sqlite_store::tests::two_process_concurrent_wal_read_write_stays_consistent"])
            .env("SOFUU_SQLITE_MP_ROLE", "writer")
            .env("SOFUU_SQLITE_MP_PATH", &path)
            .spawn()
            .unwrap();
        let mut r = std::process::Command::new(&exe)
            .args(["--exact", "rt::sqlite_store::tests::two_process_concurrent_wal_read_write_stays_consistent"])
            .env("SOFUU_SQLITE_MP_ROLE", "reader")
            .env("SOFUU_SQLITE_MP_PATH", &path)
            .spawn()
            .unwrap();
        assert!(w.wait().unwrap().success(), "writer subprocess failed");
        assert!(r.wait().unwrap().success(), "reader subprocess failed");

        let ro = SqliteStore::open_ro(&path).unwrap();
        let rep = ro.verify().unwrap();
        assert!(rep.ok, "verify failed: {:?}", rep.errors);
        assert_eq!(rep.records, 61);
        let _ = fs::remove_dir_all(&dir);
    }

    #[ignore]
    #[test]
    fn bench_sqlite_and_qtsq_flush_2k_10k_50k() {
        use std::time::Instant;
        fn pct(xs: &[f64], p: f64) -> f64 {
            let mut s = xs.to_vec();
            s.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
            let idx = ((s.len().saturating_sub(1)) as f64 * p).round() as usize;
            s[idx.min(s.len().saturating_sub(1))]
        }
        let dim = 64usize;
        for n in [2_000usize, 10_000, 50_000] {
            let batch = 250usize;
            for strict in [false, true] {
                let dir = tmp_dir(&format!("bench_sq_{n}_{strict}"));
                let path = dir.join("brain.db");
                let mut st = SqliteStore::open_rw(
                    &path,
                    &SqliteStoreConfig {
                        dim,
                        space: "bench".into(),
                        strict_durability: strict,
                        busy_timeout_ms: 5000,
                        require_encrypted: false,
                    },
                )
                .unwrap();
                let mut lats = Vec::new();
                for start in (0..n).step_by(batch) {
                    let end = (start + batch).min(n);
                    let recs: Vec<MemoryRecord> = (start..end)
                        .map(|i| MemoryRecord {
                            id: i as u64,
                            epoch: (start / batch + 1) as u64,
                            text: format!("fact-{i}"),
                            metadata: r#"{"role":"memory"}"#.into(),
                            vec: (0..dim).map(|d| ((i + d) as f32) * 0.001).collect(),
                            tombstone: false,
                            updated_ms: i as i64,
                        })
                        .collect();
                    let t0 = Instant::now();
                    st.put_batch(&recs).unwrap();
                    lats.push(t0.elapsed().as_secs_f64() * 1000.0);
                }
                let t_chk = Instant::now();
                st.checkpoint_truncate().unwrap();
                let chk_ms = t_chk.elapsed().as_secs_f64() * 1000.0;
                drop(st);
                let bytes = fs::metadata(&path).map(|m| m.len()).unwrap_or(0);
                let t_open = Instant::now();
                let ro = SqliteStore::open_ro(&path).unwrap();
                let _ = ro.verify().unwrap();
                let open_ms = t_open.elapsed().as_secs_f64() * 1000.0;
                println!(
                    "BENCH sqlite sync={} n={n} dim={dim} p50={:.2}ms p99={:.2}ms chk={:.2}ms open+verify={:.2}ms bytes={bytes}",
                    if strict { "FULL" } else { "NORMAL" },
                    pct(&lats, 0.50),
                    pct(&lats, 0.99),
                    chk_ms,
                    open_ms,
                );
                let _ = fs::remove_dir_all(&dir);
            }
            #[cfg(has_qtsq)]
            if n <= 10_000 {
                use crate::rt::qtsq_store::QtsqStore;
                let dir = tmp_dir(&format!("bench_qtsq_{n}"));
                let path = dir.join("brain.qtsq");
                let mut st = QtsqStore::open(&path, dim, "bench", true).unwrap();
                let recs: Vec<MemoryRecord> = (0..n)
                    .map(|i| MemoryRecord {
                        id: i as u64,
                        epoch: 1,
                        text: format!("fact-{i}"),
                        metadata: r#"{"role":"memory"}"#.into(),
                        vec: (0..dim).map(|d| ((i + d) as f32) * 0.001).collect(),
                        tombstone: false,
                        updated_ms: i as i64,
                    })
                    .collect();
                st.put_batch(&recs).unwrap();
                let t0 = Instant::now();
                st.flush().unwrap();
                let flush_ms = t0.elapsed().as_secs_f64() * 1000.0;
                drop(st);
                let t_open = Instant::now();
                let ro = QtsqStore::open(&path, dim, "bench", true).unwrap();
                let _ = ro.verify().unwrap();
                let open_ms = t_open.elapsed().as_secs_f64() * 1000.0;
                println!(
                    "BENCH qtsq n={n} dim={dim} flush={flush_ms:.2}ms open+verify={open_ms:.2}ms"
                );
                let _ = fs::remove_dir_all(&dir);
            }
        }
    }
}
