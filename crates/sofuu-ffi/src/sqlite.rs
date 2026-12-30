// sofuu-ffi — Thin, zero-panic safe bindings to system `libsqlite3`
// (PLAN-FIX-QTSQ-AND-SQLITE-FALLBACK Q1).
//
// Deliberately minimal: links the OS `libsqlite3` library (0 extra bytes in
// `./sofuu` on macOS/iOS; dynamic link on Linux) with zero ORM or external
// crate dependencies. Every `unsafe` FFI call stays isolated here; shipped
// code obeys `clippy::unwrap_used` deny and produces typed `SqliteError`.

#![allow(clippy::missing_safety_doc)]

use std::ffi::{CStr, CString};
use std::fmt;
use std::os::raw::{c_char, c_int, c_void};
use std::path::Path;
use std::ptr;

#[repr(C)]
pub struct sqlite3 {
    _opaque: [u8; 0],
}

#[repr(C)]
pub struct sqlite3_stmt {
    _opaque: [u8; 0],
}

type SqliteDestructor = Option<unsafe extern "C" fn(*mut c_void)>;

// SQLite result codes (sqlite3.h).
pub const SQLITE_OK: c_int = 0;
pub const SQLITE_BUSY: c_int = 5;
pub const SQLITE_LOCKED: c_int = 6;
pub const SQLITE_NOMEM: c_int = 7;
pub const SQLITE_READONLY: c_int = 8;
pub const SQLITE_IOERR: c_int = 10;
pub const SQLITE_CORRUPT: c_int = 11;
pub const SQLITE_NOTFOUND: c_int = 12;
pub const SQLITE_FULL: c_int = 13;
pub const SQLITE_CANTOPEN: c_int = 14;
pub const SQLITE_CONSTRAINT: c_int = 19;
pub const SQLITE_NOTADB: c_int = 26;
pub const SQLITE_ROW: c_int = 100;
pub const SQLITE_DONE: c_int = 101;

// Open flags (sqlite3.h).
pub const SQLITE_OPEN_READONLY: c_int = 0x0000_0001;
pub const SQLITE_OPEN_READWRITE: c_int = 0x0000_0002;
pub const SQLITE_OPEN_CREATE: c_int = 0x0000_0004;
pub const SQLITE_OPEN_URI: c_int = 0x0000_0040;
pub const SQLITE_OPEN_FULLMUTEX: c_int = 0x0001_0000;

// Fundamental column types (sqlite3.h).
pub const SQLITE_INTEGER: c_int = 1;
pub const SQLITE_FLOAT: c_int = 2;
pub const SQLITE_TEXT: c_int = 3;
pub const SQLITE_BLOB: c_int = 4;
pub const SQLITE_NULL: c_int = 5;

extern "C" {
    fn sqlite3_open_v2(
        filename: *const c_char,
        pp_db: *mut *mut sqlite3,
        flags: c_int,
        z_vfs: *const c_char,
    ) -> c_int;
    fn sqlite3_close_v2(db: *mut sqlite3) -> c_int;
    fn sqlite3_busy_timeout(db: *mut sqlite3, ms: c_int) -> c_int;
    fn sqlite3_exec(
        db: *mut sqlite3,
        sql: *const c_char,
        callback: Option<
            unsafe extern "C" fn(*mut c_void, c_int, *mut *mut c_char, *mut *mut c_char) -> c_int,
        >,
        arg: *mut c_void,
        errmsg: *mut *mut c_char,
    ) -> c_int;
    fn sqlite3_free(ptr: *mut c_void);
    fn sqlite3_prepare_v2(
        db: *mut sqlite3,
        z_sql: *const c_char,
        n_byte: c_int,
        pp_stmt: *mut *mut sqlite3_stmt,
        pz_tail: *mut *const c_char,
    ) -> c_int;
    fn sqlite3_finalize(stmt: *mut sqlite3_stmt) -> c_int;
    fn sqlite3_step(stmt: *mut sqlite3_stmt) -> c_int;
    fn sqlite3_reset(stmt: *mut sqlite3_stmt) -> c_int;
    fn sqlite3_clear_bindings(stmt: *mut sqlite3_stmt) -> c_int;
    fn sqlite3_bind_int64(stmt: *mut sqlite3_stmt, idx: c_int, val: i64) -> c_int;
    fn sqlite3_bind_text(
        stmt: *mut sqlite3_stmt,
        idx: c_int,
        val: *const c_char,
        n_bytes: c_int,
        destructor: SqliteDestructor,
    ) -> c_int;
    fn sqlite3_bind_blob(
        stmt: *mut sqlite3_stmt,
        idx: c_int,
        val: *const c_void,
        n_bytes: c_int,
        destructor: SqliteDestructor,
    ) -> c_int;
    fn sqlite3_bind_null(stmt: *mut sqlite3_stmt, idx: c_int) -> c_int;
    fn sqlite3_column_type(stmt: *mut sqlite3_stmt, col: c_int) -> c_int;
    fn sqlite3_column_int64(stmt: *mut sqlite3_stmt, col: c_int) -> i64;
    fn sqlite3_column_text(stmt: *mut sqlite3_stmt, col: c_int) -> *const u8;
    fn sqlite3_column_blob(stmt: *mut sqlite3_stmt, col: c_int) -> *const c_void;
    fn sqlite3_column_bytes(stmt: *mut sqlite3_stmt, col: c_int) -> c_int;
    fn sqlite3_errcode(db: *mut sqlite3) -> c_int;
    fn sqlite3_extended_errcode(db: *mut sqlite3) -> c_int;
    fn sqlite3_errmsg(db: *mut sqlite3) -> *const c_char;
    fn sqlite3_changes(db: *mut sqlite3) -> c_int;
}

/// `SQLITE_TRANSIENT` = `((sqlite3_destructor_type)-1)`: tells SQLite to copy
/// bound text/blob bytes immediately before returning from `bind_*`.
#[inline]
fn sqlite_transient() -> SqliteDestructor {
    // SAFETY: SQLite explicitly specifies the sentinel pointer value `-1` for
    // SQLITE_TRANSIENT; it is never dereferenced by SQLite.
    unsafe { std::mem::transmute::<isize, SqliteDestructor>(-1isize) }
}

/// Structured SQLite failure preserving primary + extended error codes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SqliteError {
    pub code: c_int,
    pub extended_code: c_int,
    pub message: String,
}

impl SqliteError {
    pub fn new(code: c_int, extended_code: c_int, message: impl Into<String>) -> Self {
        Self {
            code,
            extended_code,
            message: message.into(),
        }
    }

    /// True for lock contention (`SQLITE_BUSY` / `SQLITE_LOCKED`).
    pub fn is_busy(&self) -> bool {
        let base = self.code & 0xff;
        base == SQLITE_BUSY || base == SQLITE_LOCKED
    }

    /// True for database corruption or non-SQLite bytes.
    pub fn is_corrupt(&self) -> bool {
        let base = self.code & 0xff;
        base == SQLITE_CORRUPT || base == SQLITE_NOTADB
    }

    /// True for disk-full / quota failures.
    pub fn is_full(&self) -> bool {
        (self.code & 0xff) == SQLITE_FULL
    }

    /// True for I/O or cannot-open failures.
    pub fn is_io(&self) -> bool {
        let base = self.code & 0xff;
        base == SQLITE_IOERR || base == SQLITE_CANTOPEN || base == SQLITE_READONLY
    }
}

impl fmt::Display for SqliteError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "sqlite({}/{}): {}", self.code, self.extended_code, self.message)
    }
}

impl std::error::Error for SqliteError {}

unsafe fn db_error(db: *mut sqlite3, fallback_code: c_int) -> SqliteError {
    if db.is_null() {
        return SqliteError::new(fallback_code, fallback_code, "sqlite handle is null");
    }
    let code = sqlite3_errcode(db);
    let ext = sqlite3_extended_errcode(db);
    let msg_ptr = sqlite3_errmsg(db);
    let msg = if msg_ptr.is_null() {
        "sqlite error".to_string()
    } else {
        CStr::from_ptr(msg_ptr).to_string_lossy().into_owned()
    };
    SqliteError::new(if code != 0 { code } else { fallback_code }, ext, msg)
}

fn c_path(path: &Path) -> Result<CString, SqliteError> {
    let s = path
        .to_str()
        .ok_or_else(|| SqliteError::new(SQLITE_CANTOPEN, SQLITE_CANTOPEN, "non-UTF-8 path"))?;
    CString::new(s)
        .map_err(|_| SqliteError::new(SQLITE_CANTOPEN, SQLITE_CANTOPEN, "path contains NUL byte"))
}

/// Owned handle to a `sqlite3*` connection. Closed on `Drop`.
pub struct SqliteDb {
    raw: *mut sqlite3,
}

// SAFETY: Connections are opened with `SQLITE_OPEN_FULLMUTEX` (serialized mode),
// and `SqliteDb` has exclusive ownership (`&mut self` for operations).
unsafe impl Send for SqliteDb {}

fn encode_immutable_uri(raw_path: &str) -> String {
    let mut uri = String::with_capacity(raw_path.len() + 32);
    uri.push_str("file:");
    for ch in raw_path.chars() {
        match ch {
            '%' => uri.push_str("%25"),
            '?' => uri.push_str("%3F"),
            '#' => uri.push_str("%23"),
            ' ' => uri.push_str("%20"),
            _ => uri.push(ch),
        }
    }
    uri.push_str("?mode=ro&immutable=1");
    uri
}

impl SqliteDb {
    /// Open or create a read-write SQLite database with serialized threading.
    pub fn open_rw(path: &Path) -> Result<Self, SqliteError> {
        Self::open_flags(
            path,
            SQLITE_OPEN_READWRITE | SQLITE_OPEN_CREATE | SQLITE_OPEN_FULLMUTEX,
        )
    }

    /// Open an existing SQLite database strictly read-only (never creates it).
    pub fn open_ro(path: &Path) -> Result<Self, SqliteError> {
        Self::open_flags(path, SQLITE_OPEN_READONLY | SQLITE_OPEN_FULLMUTEX)
    }

    /// Open a cleanly-closed SQLite file as an immutable read-only snapshot
    /// (`?mode=ro&immutable=1`). Never creates `-wal`/`-shm` sidecars, so it
    /// works on macOS `libsqlite3` after atomic rename and on read-only dirs.
    pub fn open_ro_immutable(path: &Path) -> Result<Self, SqliteError> {
        if !path.exists() {
            return Err(SqliteError::new(
                SQLITE_CANTOPEN,
                SQLITE_CANTOPEN,
                "database file does not exist",
            ));
        }
        let raw_path = path.to_string_lossy();
        let uri = encode_immutable_uri(&raw_path);
        let cp = CString::new(uri)
            .map_err(|_| SqliteError::new(SQLITE_CANTOPEN, SQLITE_CANTOPEN, "path contains NUL"))?;
        let mut raw: *mut sqlite3 = ptr::null_mut();
        // SAFETY: valid C URI string and out-pointer.
        let rc = unsafe {
            sqlite3_open_v2(
                cp.as_ptr(),
                &mut raw,
                SQLITE_OPEN_READONLY | SQLITE_OPEN_URI | SQLITE_OPEN_FULLMUTEX,
                ptr::null(),
            )
        };
        if rc != SQLITE_OK {
            let err = unsafe { db_error(raw, rc) };
            if !raw.is_null() {
                unsafe { sqlite3_close_v2(raw) };
            }
            return Err(err);
        }
        Ok(Self { raw })
    }

    /// Open an isolated in-memory database (useful for tests/ephemeral stores).
    pub fn open_in_memory() -> Result<Self, SqliteError> {
        let name = CString::new(":memory:")
            .map_err(|_| SqliteError::new(SQLITE_CANTOPEN, SQLITE_CANTOPEN, "invalid name"))?;
        let mut raw: *mut sqlite3 = ptr::null_mut();
        // SAFETY: valid C string and out-pointer.
        let rc = unsafe {
            sqlite3_open_v2(
                name.as_ptr(),
                &mut raw,
                SQLITE_OPEN_READWRITE | SQLITE_OPEN_CREATE | SQLITE_OPEN_FULLMUTEX,
                ptr::null(),
            )
        };
        if rc != SQLITE_OK {
            let err = unsafe { db_error(raw, rc) };
            if !raw.is_null() {
                unsafe { sqlite3_close_v2(raw) };
            }
            return Err(err);
        }
        Ok(Self { raw })
    }

    fn open_flags(path: &Path, flags: c_int) -> Result<Self, SqliteError> {
        let cp = c_path(path)?;
        let mut raw: *mut sqlite3 = ptr::null_mut();
        // SAFETY: valid C string and out-pointer.
        let rc = unsafe { sqlite3_open_v2(cp.as_ptr(), &mut raw, flags, ptr::null()) };
        if rc != SQLITE_OK {
            let err = unsafe { db_error(raw, rc) };
            if !raw.is_null() {
                unsafe { sqlite3_close_v2(raw) };
            }
            return Err(err);
        }
        Ok(Self { raw })
    }

    /// Configure busy timeout in milliseconds for multi-process contention.
    pub fn set_busy_timeout(&self, ms: c_int) -> Result<(), SqliteError> {
        // SAFETY: self.raw is a live SQLite connection.
        let rc = unsafe { sqlite3_busy_timeout(self.raw, ms.max(0)) };
        if rc != SQLITE_OK {
            return Err(unsafe { db_error(self.raw, rc) });
        }
        Ok(())
    }

    /// Execute one or more SQL statements without bound parameters.
    pub fn exec_batch(&self, sql: &str) -> Result<(), SqliteError> {
        let csql = CString::new(sql)
            .map_err(|_| SqliteError::new(SQLITE_CONSTRAINT, SQLITE_CONSTRAINT, "SQL contains NUL"))?;
        let mut errmsg: *mut c_char = ptr::null_mut();
        // SAFETY: live db, NUL-terminated SQL, optional errmsg freed via sqlite3_free.
        let rc = unsafe { sqlite3_exec(self.raw, csql.as_ptr(), None, ptr::null_mut(), &mut errmsg) };
        if rc != SQLITE_OK {
            let msg = if !errmsg.is_null() {
                let s = unsafe { CStr::from_ptr(errmsg).to_string_lossy().into_owned() };
                unsafe { sqlite3_free(errmsg as *mut c_void) };
                s
            } else {
                return Err(unsafe { db_error(self.raw, rc) });
            };
            let ext = unsafe { sqlite3_extended_errcode(self.raw) };
            return Err(SqliteError::new(rc, ext, msg));
        }
        if !errmsg.is_null() {
            unsafe { sqlite3_free(errmsg as *mut c_void) };
        }
        Ok(())
    }

    /// Prepare a single SQL statement bound to this connection's lifetime.
    pub fn prepare<'a>(&'a self, sql: &str) -> Result<SqliteStmt<'a>, SqliteError> {
        let bytes = sql.as_bytes();
        let n_byte = c_int::try_from(bytes.len())
            .map_err(|_| SqliteError::new(SQLITE_CONSTRAINT, SQLITE_CONSTRAINT, "SQL too long"))?;
        let mut stmt: *mut sqlite3_stmt = ptr::null_mut();
        // SAFETY: live db, valid pointer+byte length, SQLite reads exactly n_byte bytes.
        let rc = unsafe {
            sqlite3_prepare_v2(
                self.raw,
                bytes.as_ptr() as *const c_char,
                n_byte,
                &mut stmt,
                ptr::null_mut(),
            )
        };
        if rc != SQLITE_OK || stmt.is_null() {
            return Err(unsafe { db_error(self.raw, rc) });
        }
        Ok(SqliteStmt { db: self, raw: stmt })
    }

    /// Number of rows modified by the most recent INSERT/UPDATE/DELETE.
    pub fn changes(&self) -> c_int {
        // SAFETY: live db handle.
        unsafe { sqlite3_changes(self.raw) }
    }

    /// Run a closure inside `BEGIN IMMEDIATE ... COMMIT` (rolling back on error).
    pub fn transaction<T, F>(&self, f: F) -> Result<T, SqliteError>
    where
        F: FnOnce(&Self) -> Result<T, SqliteError>,
    {
        self.exec_batch("BEGIN IMMEDIATE;")?;
        match f(self) {
            Ok(v) => {
                if let Err(e) = self.exec_batch("COMMIT;") {
                    let _ = self.exec_batch("ROLLBACK;");
                    return Err(e);
                }
                Ok(v)
            }
            Err(e) => {
                let _ = self.exec_batch("ROLLBACK;");
                Err(e)
            }
        }
    }
}

impl Drop for SqliteDb {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            // SAFETY: sole owner; close_v2 safely handles pending cleanup.
            unsafe { sqlite3_close_v2(self.raw) };
            self.raw = ptr::null_mut();
        }
    }
}

/// Prepared SQLite statement tied to its parent `SqliteDb` lifetime.
pub struct SqliteStmt<'a> {
    db: &'a SqliteDb,
    raw: *mut sqlite3_stmt,
}

impl<'a> SqliteStmt<'a> {
    pub fn reset(&mut self) -> Result<(), SqliteError> {
        // SAFETY: live statement handle.
        let rc = unsafe { sqlite3_reset(self.raw) };
        if rc != SQLITE_OK {
            return Err(unsafe { db_error(self.db.raw, rc) });
        }
        let rc = unsafe { sqlite3_clear_bindings(self.raw) };
        if rc != SQLITE_OK {
            return Err(unsafe { db_error(self.db.raw, rc) });
        }
        Ok(())
    }

    pub fn bind_int64(&mut self, idx: c_int, val: i64) -> Result<(), SqliteError> {
        // SAFETY: live statement handle.
        let rc = unsafe { sqlite3_bind_int64(self.raw, idx, val) };
        if rc != SQLITE_OK {
            return Err(unsafe { db_error(self.db.raw, rc) });
        }
        Ok(())
    }

    pub fn bind_text(&mut self, idx: c_int, val: &str) -> Result<(), SqliteError> {
        let len = c_int::try_from(val.len())
            .map_err(|_| SqliteError::new(SQLITE_CONSTRAINT, SQLITE_CONSTRAINT, "text too large"))?;
        let ptr = if val.is_empty() {
            b"".as_ptr() as *const c_char
        } else {
            val.as_ptr() as *const c_char
        };
        // SAFETY: SQLITE_TRANSIENT copies the bytes immediately before returning.
        let rc = unsafe { sqlite3_bind_text(self.raw, idx, ptr, len, sqlite_transient()) };
        if rc != SQLITE_OK {
            return Err(unsafe { db_error(self.db.raw, rc) });
        }
        Ok(())
    }

    pub fn bind_blob(&mut self, idx: c_int, val: &[u8]) -> Result<(), SqliteError> {
        let len = c_int::try_from(val.len())
            .map_err(|_| SqliteError::new(SQLITE_CONSTRAINT, SQLITE_CONSTRAINT, "blob too large"))?;
        let ptr = if val.is_empty() {
            ptr::null()
        } else {
            val.as_ptr() as *const c_void
        };
        // SAFETY: SQLITE_TRANSIENT copies bytes immediately; empty slice uses NULL/0.
        let rc = unsafe { sqlite3_bind_blob(self.raw, idx, ptr, len, sqlite_transient()) };
        if rc != SQLITE_OK {
            return Err(unsafe { db_error(self.db.raw, rc) });
        }
        Ok(())
    }

    pub fn bind_null(&mut self, idx: c_int) -> Result<(), SqliteError> {
        // SAFETY: live statement handle.
        let rc = unsafe { sqlite3_bind_null(self.raw, idx) };
        if rc != SQLITE_OK {
            return Err(unsafe { db_error(self.db.raw, rc) });
        }
        Ok(())
    }

    /// Advance the statement. Returns `Ok(true)` for `SQLITE_ROW`, `Ok(false)` for `SQLITE_DONE`.
    pub fn step(&mut self) -> Result<bool, SqliteError> {
        // SAFETY: live statement handle.
        let rc = unsafe { sqlite3_step(self.raw) };
        match rc {
            SQLITE_ROW => Ok(true),
            SQLITE_DONE => Ok(false),
            _ => Err(unsafe { db_error(self.db.raw, rc) }),
        }
    }

    pub fn column_is_null(&self, col: c_int) -> bool {
        // SAFETY: called after step() returned true.
        unsafe { sqlite3_column_type(self.raw, col) == SQLITE_NULL }
    }

    pub fn column_int64(&self, col: c_int) -> i64 {
        // SAFETY: called after step() returned true.
        unsafe { sqlite3_column_int64(self.raw, col) }
    }

    pub fn column_text(&self, col: c_int) -> String {
        // SAFETY: called after step() returned true; sqlite3_column_bytes returns byte len.
        unsafe {
            let ptr = sqlite3_column_text(self.raw, col);
            let len = sqlite3_column_bytes(self.raw, col);
            if ptr.is_null() || len <= 0 {
                return String::new();
            }
            let slice = std::slice::from_raw_parts(ptr, len as usize);
            String::from_utf8_lossy(slice).into_owned()
        }
    }

    pub fn column_blob(&self, col: c_int) -> Vec<u8> {
        // SAFETY: called after step() returned true; sqlite3_column_bytes returns byte len.
        unsafe {
            let ptr = sqlite3_column_blob(self.raw, col) as *const u8;
            let len = sqlite3_column_bytes(self.raw, col);
            if ptr.is_null() || len <= 0 {
                return Vec::new();
            }
            std::slice::from_raw_parts(ptr, len as usize).to_vec()
        }
    }
}

impl<'a> Drop for SqliteStmt<'a> {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            // SAFETY: sole owner of the prepared statement handle.
            unsafe { sqlite3_finalize(self.raw) };
            self.raw = ptr::null_mut();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn tmp_db(tag: &str) -> std::path::PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let dir = std::env::temp_dir().join(format!("sofuu_sqlite_ffi_{tag}_{nanos}_{}", std::process::id()));
        let _ = fs::create_dir_all(&dir);
        dir.join("test.db")
    }

    #[test]
    fn wal_round_trip_text_blob_int_and_null() {
        let path = tmp_db("roundtrip");
        let db = SqliteDb::open_rw(&path).expect("open_rw");
        db.set_busy_timeout(5000).expect("busy_timeout");
        db.exec_batch(
            "PRAGMA journal_mode=WAL;
             CREATE TABLE t (id INTEGER PRIMARY KEY, label TEXT, raw BLOB, note TEXT);",
        )
        .expect("schema");

        db.transaction(|db| {
            let mut ins = db.prepare("INSERT INTO t (id, label, raw, note) VALUES (?1, ?2, ?3, ?4);")?;
            ins.bind_int64(1, 42)?;
            ins.bind_text(2, "hello utf8 ✓")?;
            ins.bind_blob(3, &[0u8, 1, 2, 255])?;
            ins.bind_null(4)?;
            assert!(!ins.step()?);
            Ok(())
        })
        .expect("insert tx");

        drop(db);

        let ro = SqliteDb::open_ro(&path).expect("open_ro");
        let mut sel = ro.prepare("SELECT id, label, raw, note FROM t WHERE id = ?1;").expect("prepare");
        sel.bind_int64(1, 42).expect("bind");
        assert!(sel.step().expect("step row"));
        assert_eq!(sel.column_int64(0), 42);
        assert_eq!(sel.column_text(1), "hello utf8 ✓");
        assert_eq!(sel.column_blob(2), vec![0u8, 1, 2, 255]);
        assert!(sel.column_is_null(3));
        assert!(!sel.step().expect("step done"));

        let mut chk = ro.prepare("PRAGMA integrity_check;").expect("chk");
        assert!(chk.step().expect("chk step"));
        assert_eq!(chk.column_text(0), "ok");

        let _ = fs::remove_dir_all(path.parent().expect("parent"));
    }

    #[test]
    fn corrupt_bytes_fail_closed_with_is_corrupt() {
        let path = tmp_db("corrupt");
        fs::write(&path, b"definitely not a sqlite database header 1234567890").expect("write");
        let db = SqliteDb::open_ro(&path).expect("open_ro defers header read");
        let err = db.prepare("SELECT * FROM sqlite_master;").err().expect("must reject");
        assert!(err.is_corrupt(), "expected corrupt error, got {err}");
        let _ = fs::remove_dir_all(path.parent().expect("parent"));
    }

    #[test]
    fn open_ro_missing_file_fails_closed() {
        let path = tmp_db("missing");
        let err = SqliteDb::open_ro(&path).err().expect("missing file must fail");
        assert!(err.is_io(), "expected io/cantopen error, got {err}");
        let _ = fs::remove_dir_all(path.parent().expect("parent"));
    }

    #[test]
    fn open_ro_immutable_handles_utf8_path() {
        let dir = std::env::temp_dir().join(format!(
            "sofuu-sqlite-utf8-café-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("mkdir");
        let path = dir.join("日本語-test 100%#?.db");
        let rw = SqliteDb::open_rw(&path).expect("open_rw");
        rw.exec_batch("CREATE TABLE t (v TEXT); INSERT INTO t VALUES ('ok');")
            .expect("seed");
        drop(rw);
        let ro = SqliteDb::open_ro_immutable(&path).expect("open_ro_immutable utf8");
        let mut stmt = ro.prepare("SELECT v FROM t;").expect("prepare");
        assert!(stmt.step().expect("step"));
        assert_eq!(stmt.column_text(0), "ok");
        drop(stmt);
        drop(ro);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn encode_immutable_uri_preserves_utf8_and_escapes_delimiters() {
        assert_eq!(
            encode_immutable_uri("/tmp/café 日本語/a%b?c#d e.db"),
            "file:/tmp/café%20日本語/a%25b%3Fc%23d%20e.db?mode=ro&immutable=1"
        );
    }

    #[test]
    fn transaction_rolls_back_on_error() {
        let db = SqliteDb::open_in_memory().expect("mem");
        db.exec_batch("CREATE TABLE k (id INTEGER PRIMARY KEY);").expect("schema");
        let res: Result<(), SqliteError> = db.transaction(|db| {
            let mut ins = db.prepare("INSERT INTO k (id) VALUES (?1);")?;
            ins.bind_int64(1, 1)?;
            ins.step()?;
            Err(SqliteError::new(SQLITE_CONSTRAINT, SQLITE_CONSTRAINT, "abort"))
        });
        assert!(res.is_err());
        let mut cnt = db.prepare("SELECT COUNT(*) FROM k;").expect("cnt");
        assert!(cnt.step().expect("step"));
        assert_eq!(cnt.column_int64(0), 0);
    }
}
