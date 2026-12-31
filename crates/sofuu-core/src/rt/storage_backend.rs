// rt/storage_backend.rs — Unified storage backend contract & zero-split-brain
// selection (PLAN-FIX-QTSQ-AND-SQLITE-FALLBACK Q1).
//
// Keeps Sofuu's storage layers behind one clean trait with explicit backend
// selection (`sqlite` WAL default/fallback vs `qtsq` opt-in/experimental).
// Zero silent fallback over corrupt files; zero silent format switching when
// an explicit backend is requested.

use std::fmt;
use std::fs::File;
use std::io::Read;
use std::path::Path;

/// SQLite 3 file magic header (first 16 bytes of every valid SQLite DB).
pub const SQLITE_MAGIC: &[u8; 16] = b"SQLite format 3\0";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BackendKind {
    Sqlite,
    Qtsq,
}

impl BackendKind {
    pub fn as_str(self) -> &'static str {
        match self {
            BackendKind::Sqlite => "sqlite",
            BackendKind::Qtsq => "qtsq",
        }
    }

    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "sqlite" | "sqlite3" | "sqlite-wal" => Some(BackendKind::Sqlite),
            "qtsq" => Some(BackendKind::Qtsq),
            _ => None,
        }
    }
}

/// Structured storage error mapped cleanly onto Sofuu's error taxonomy.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StorageError {
    pub code: &'static str,
    pub message: String,
    pub is_corrupt: bool,
    pub is_busy: bool,
}

impl StorageError {
    pub fn new(code: &'static str, message: impl Into<String>) -> Self {
        Self {
            code,
            message: message.into(),
            is_corrupt: false,
            is_busy: false,
        }
    }

    pub fn corrupt(message: impl Into<String>) -> Self {
        Self {
            code: "E_CORRUPT",
            message: message.into(),
            is_corrupt: true,
            is_busy: false,
        }
    }

    pub fn busy(message: impl Into<String>) -> Self {
        Self {
            code: "E_LOCKED",
            message: message.into(),
            is_corrupt: false,
            is_busy: true,
        }
    }

    pub fn full(message: impl Into<String>) -> Self {
        Self {
            code: "E_ENOSPC",
            message: message.into(),
            is_corrupt: false,
            is_busy: false,
        }
    }

    pub fn capability(message: impl Into<String>) -> Self {
        Self {
            code: "E_CAPABILITY",
            message: message.into(),
            is_corrupt: false,
            is_busy: false,
        }
    }

    pub fn invalid(message: impl Into<String>) -> Self {
        Self {
            code: "E_INVALID",
            message: message.into(),
            is_corrupt: false,
            is_busy: false,
        }
    }

    pub fn io(message: impl Into<String>) -> Self {
        Self {
            code: "E_IO",
            message: message.into(),
            is_corrupt: false,
            is_busy: false,
        }
    }
}

impl fmt::Display for StorageError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "[{}] {}", self.code, self.message)
    }
}

impl std::error::Error for StorageError {}

#[derive(Clone, Debug)]
pub struct MemoryRecord {
    pub id: u64,
    pub epoch: u64,
    pub text: String,
    pub metadata: String,
    pub vec: Vec<f32>,
    pub tombstone: bool,
    pub updated_ms: i64,
}

#[derive(Clone, Debug)]
pub struct MemoryMeta {
    pub id: u64,
    pub epoch: u64,
    pub text: String,
    pub metadata: String,
    pub vec_dim: usize,
    pub tombstone: bool,
    pub updated_ms: i64,
}

#[derive(Clone, Debug, Default)]
pub struct FlushStats {
    pub written: usize,
    pub backend: &'static str,
}

#[derive(Clone, Debug, Default)]
pub struct StorageVerifyReport {
    pub ok: bool,
    pub backend: &'static str,
    pub records: usize,
    pub live: usize,
    pub tombstones: usize,
    pub corrupt_records: Vec<u64>,
    pub errors: Vec<String>,
    pub dim: usize,
}

#[derive(Clone, Debug)]
pub struct KvTableRow {
    pub table_name: String,
    pub row_key: String,
    pub row_json: String,
    pub week_bucket: String,
    pub updated_ms: i64,
}

/// Result of deterministic backend selection.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BackendSelection {
    pub kind: BackendKind,
    /// True when opening an existing legacy `.qtsq` file under default config
    /// (caller should surface a one-line migration hint).
    pub legacy_qtsq_notice: bool,
}

/// Core storage contract shared across mature SQLite WAL and opt-in QTSQ.
pub trait StorageBackend: Send {
    fn backend_kind(&self) -> BackendKind;
    fn verify(&self) -> Result<StorageVerifyReport, StorageError>;
    fn put_record(&mut self, rec: &MemoryRecord) -> Result<(), StorageError>;
    fn put_batch(&mut self, recs: &[MemoryRecord]) -> Result<(), StorageError>;
    fn delete_record(&mut self, id: u64, updated_ms: i64) -> Result<(), StorageError>;
    fn load_all_meta(&self) -> Result<Vec<MemoryMeta>, StorageError>;
    fn scan_vectors(&self, f: &mut dyn FnMut(u64, &[f32])) -> Result<(), StorageError>;
    fn flush(&mut self) -> Result<FlushStats, StorageError>;
    fn table_upsert(&mut self, row: &KvTableRow) -> Result<(), StorageError>;
    fn table_get(&self, table: &str, key: &str) -> Result<Option<KvTableRow>, StorageError>;
    fn table_delete(&mut self, table: &str, key: &str) -> Result<bool, StorageError>;
}

/// Read-only magic check for SQLite 3 database files.
pub fn is_sqlite_file(path: &Path) -> bool {
    let Ok(mut f) = File::open(path) else {
        return false;
    };
    let mut head = [0u8; 16];
    if f.read_exact(&mut head).is_err() {
        return false;
    }
    &head == SQLITE_MAGIC
}

/// Read-only check for QTSQ magic header (`"QTSQ"` or `"QTS\x01"`).
pub fn is_qtsq_file(path: &Path) -> bool {
    let Ok(mut f) = File::open(path) else {
        return false;
    };
    let mut head = [0u8; 4];
    if f.read_exact(&mut head).is_err() {
        return false;
    }
    &head == b"QTSQ" || &head == b"QTS\x01"
}

pub(crate) fn classify_brain_header(header: &[u8], file_len: u64) -> Option<BackendKind> {
    if header.len() < SQLITE_MAGIC.len() || file_len < SQLITE_MAGIC.len() as u64 {
        return None;
    }
    if header.starts_with(SQLITE_MAGIC) {
        return (file_len >= 100).then_some(BackendKind::Sqlite);
    }
    if header.starts_with(b"QTSQ") || header.starts_with(b"QTS\x01") {
        return Some(BackendKind::Qtsq);
    }
    None
}

/// Identify an existing brain file before an opener can create a sidecar or
/// choose a different format. A missing file may still be a new store.
pub(crate) fn existing_brain_file(path: &Path) -> Result<Option<BackendKind>, StorageError> {
    let mut options = std::fs::OpenOptions::new();
    options.read(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        // Validate the opened descriptor even if the path changes type.
        options.custom_flags(libc::O_NONBLOCK);
    }
    let mut file = match options.open(path) {
        Ok(meta) => meta,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(StorageError::io(format!("{}: {e}", path.display()))),
    };
    let unrecognized = || {
        StorageError::corrupt(format!("{}: unrecognized or truncated brain header", path.display()))
    };
    let meta = file.metadata().map_err(|e| StorageError::io(format!("{}: {e}", path.display())))?;
    if !meta.is_file() || meta.len() < SQLITE_MAGIC.len() as u64 {
        return Err(unrecognized());
    }
    let mut header = [0; SQLITE_MAGIC.len()];
    file.read_exact(&mut header)
        .map_err(|e| StorageError::io(format!("{}: read brain header: {e}", path.display())))?;
    classify_brain_header(&header, meta.len()).map(Some).ok_or_else(unrecognized)
}

/// True when `path` is an existing legacy QTSQ brain store (container magic
/// or `<path>.d/` segmented directory).
pub fn is_existing_qtsq_store(path: &Path) -> bool {
    if is_qtsq_file(path) {
        return true;
    }
    let mut seg_dir = path.as_os_str().to_os_string();
    seg_dir.push(".d");
    Path::new(&seg_dir).is_dir()
}

fn has_ext(path: &Path, exts: &[&str]) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .map(|e| exts.iter().any(|x| e.eq_ignore_ascii_case(x)))
        .unwrap_or(false)
}

/// Read the optional `SOFUU_STORAGE_BACKEND` env knob.
pub fn env_backend_pref() -> Result<Option<BackendKind>, StorageError> {
    let Ok(raw) = std::env::var("SOFUU_STORAGE_BACKEND") else {
        return Ok(None);
    };
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Ok(None);
    }
    BackendKind::parse(trimmed).map(Some).ok_or_else(|| {
        StorageError::invalid(format!(
            "unknown SOFUU_STORAGE_BACKEND={trimmed:?} (expected 'sqlite' or 'qtsq')"
        ))
    })
}

/// Deterministic zero-split-brain backend selection (§2.4):
/// - Explicit preference (`sqlite` or `qtsq`) is honored strictly or fails
///   closed with `E_CAPABILITY`.
/// - Existing `.qtsq` files stay on `qtsq` read-compat with a migration notice
///   (never opens a blank SQLite DB over existing `.qtsq` data).
/// - Existing `.db`/`.sqlite` or SQLite-magic files select `sqlite`.
/// - New paths default to `sqlite` when linked, else `qtsq` when linked.
pub fn select_backend(
    path: &Path,
    explicit: Option<BackendKind>,
) -> Result<BackendSelection, StorageError> {
    let sqlite_ok = cfg!(has_sqlite);
    let qtsq_ok = cfg!(has_qtsq);

    if let Some(pref) = explicit {
        return match pref {
            BackendKind::Sqlite if sqlite_ok => Ok(BackendSelection {
                kind: BackendKind::Sqlite,
                legacy_qtsq_notice: false,
            }),
            BackendKind::Sqlite => Err(StorageError::capability(
                "SQLite backend requested, but this binary was built without libsqlite3",
            )),
            BackendKind::Qtsq if qtsq_ok => Ok(BackendSelection {
                kind: BackendKind::Qtsq,
                legacy_qtsq_notice: false,
            }),
            BackendKind::Qtsq => Err(StorageError::capability(
                "QTSQ backend requested, but this binary was built without SOFUU_QTSQ_DIR (pass --backend sqlite)",
            )),
        };
    }

    if path.exists() {
        if is_sqlite_file(path) || has_ext(path, &["db", "sqlite", "sqlite3"]) {
            return if sqlite_ok {
                Ok(BackendSelection {
                    kind: BackendKind::Sqlite,
                    legacy_qtsq_notice: false,
                })
            } else {
                Err(StorageError::capability(
                    "existing SQLite store cannot be opened: binary built without libsqlite3",
                ))
            };
        }
        if is_qtsq_file(path) || has_ext(path, &["qtsq"]) {
            return if qtsq_ok {
                Ok(BackendSelection {
                    kind: BackendKind::Qtsq,
                    legacy_qtsq_notice: true,
                })
            } else {
                Err(StorageError::capability(
                    "existing QTSQ store cannot be opened: binary built without SOFUU_QTSQ_DIR (refusing to overwrite with SQLite)",
                ))
            };
        }
    }

    // Explicit extension hint for new files.
    if has_ext(path, &["qtsq"]) && qtsq_ok {
        return Ok(BackendSelection {
            kind: BackendKind::Qtsq,
            legacy_qtsq_notice: false,
        });
    }
    if sqlite_ok {
        return Ok(BackendSelection {
            kind: BackendKind::Sqlite,
            legacy_qtsq_notice: false,
        });
    }
    if qtsq_ok {
        return Ok(BackendSelection {
            kind: BackendKind::Qtsq,
            legacy_qtsq_notice: false,
        });
    }
    Err(StorageError::capability(
        "no storage backend linked (neither libsqlite3 nor QTSQ)",
    ))
}

/// Active default backend string reported by `sofuu doctor` / `runtime status`.
pub const fn default_backend_name() -> &'static str {
    if cfg!(has_sqlite) {
        "sqlite"
    } else if cfg!(has_qtsq) {
        "qtsq"
    } else {
        "none"
    }
}

/// IEEE CRC-32 (polynomial `0xEDB88320`), compact zero-dep bit-rot check.
pub fn crc32_update(mut crc: u32, data: &[u8]) -> u32 {
    crc = !crc;
    for &b in data {
        crc ^= b as u32;
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xedb8_8320 & mask);
        }
    }
    !crc
}

/// Independent per-record integrity CRC covering id, text, metadata, and raw
/// vector bytes (catches silent corruption independently of page checksums).
pub fn record_vec_crc32(id: u64, text: &str, metadata: &str, vec_bytes: &[u8]) -> u32 {
    let mut crc = 0u32;
    crc = crc32_update(crc, &id.to_le_bytes());
    crc = crc32_update(crc, &(text.len() as u64).to_le_bytes());
    crc = crc32_update(crc, text.as_bytes());
    crc = crc32_update(crc, &(metadata.len() as u64).to_le_bytes());
    crc = crc32_update(crc, metadata.as_bytes());
    crc = crc32_update(crc, &(vec_bytes.len() as u64).to_le_bytes());
    crc32_update(crc, vec_bytes)
}

/// Encode f32 slice to deterministic little-endian bytes.
pub fn encode_vec_le(vec: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vec.len() * 4);
    for &x in vec {
        out.extend_from_slice(&x.to_le_bytes());
    }
    out
}

/// Decode little-endian bytes back into f32 slice. Fails closed on short/misaligned length.
pub fn decode_vec_le(bytes: &[u8], expected_dim: usize) -> Result<Vec<f32>, StorageError> {
    if !bytes.len().is_multiple_of(4) {
        return Err(StorageError::corrupt(format!(
            "vector blob length {} is not a multiple of 4",
            bytes.len()
        )));
    }
    let got_dim = bytes.len() / 4;
    if expected_dim > 0 && got_dim != expected_dim {
        return Err(StorageError::corrupt(format!(
            "vector dim mismatch: got {got_dim}, expected {expected_dim}"
        )));
    }
    let mut out = Vec::with_capacity(got_dim);
    for chunk in bytes.chunks_exact(4) {
        out.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn tmp_dir(tag: &str) -> std::path::PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let dir = std::env::temp_dir().join(format!("sofuu_sb_{tag}_{nanos}_{}", std::process::id()));
        let _ = fs::create_dir_all(&dir);
        dir
    }

    #[test]
    fn vec_encode_decode_and_crc_detect_single_bit_flip() {
        let v = vec![1.0f32, -2.5, 0.25, 42.0];
        let mut bytes = encode_vec_le(&v);
        let crc_ok = record_vec_crc32(7, "note", r#"{"role":"user"}"#, &bytes);
        assert_eq!(decode_vec_le(&bytes, 4).unwrap(), v);
        bytes[3] ^= 0x01;
        let crc_bad = record_vec_crc32(7, "note", r#"{"role":"user"}"#, &bytes);
        assert_ne!(crc_ok, crc_bad);
    }

    #[test]
    fn select_backend_never_switches_existing_qtsq_to_sqlite() {
        let dir = tmp_dir("nosplit");
        let qtsq_path = dir.join("brain.qtsq");
        fs::write(&qtsq_path, b"QTSQ\x01\x00\x00\x00dummy").unwrap();
        let res = select_backend(&qtsq_path, None);
        if cfg!(has_qtsq) {
            let sel = res.unwrap();
            assert_eq!(sel.kind, BackendKind::Qtsq);
            assert!(sel.legacy_qtsq_notice);
        } else {
            let err = res.unwrap_err();
            assert_eq!(err.code, "E_CAPABILITY");
        }
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn select_backend_defaults_new_path_to_sqlite_when_linked() {
        let dir = tmp_dir("default");
        let path = dir.join("brain.db");
        let res = select_backend(&path, None);
        if cfg!(has_sqlite) {
            let sel = res.unwrap();
            assert_eq!(sel.kind, BackendKind::Sqlite);
            assert!(!sel.legacy_qtsq_notice);
        }
        let _ = fs::remove_dir_all(&dir);
    }
}
