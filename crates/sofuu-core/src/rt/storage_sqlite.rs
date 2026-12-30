// rt/storage_sqlite.rs — SQLite WAL backend for `sofuu.storage` when built
// without QTSQ (Option A, PLAN-FIX-QTSQ-AND-SQLITE-FALLBACK Q2).
//
// Exposes the exact same 7 global JS bindings (`__sofuu_storage_*`) over
// `SqliteStore::kv_tables`, so `sofuu.storage` works seamlessly with zero
// external QTSQ checkout while keeping QTSQ-linked builds completely unchanged.

#![allow(clippy::missing_safety_doc)]

use std::collections::HashMap;
#[cfg(not(has_qtsq))]
use std::ffi::CString;
#[cfg(not(has_qtsq))]
use std::os::raw::c_int;
use std::path::{Path, PathBuf};
#[cfg(not(has_qtsq))]
use std::sync::atomic::{AtomicU64, Ordering};
#[cfg(not(has_qtsq))]
use std::sync::{Mutex, OnceLock};

#[cfg(not(has_qtsq))]
use sofuu_ffi::bridge::{
    js_new_bool, js_new_string, js_to_string, register_global_fn, JSContext, JSValue, JSValueConst,
};
#[cfg(not(has_qtsq))]
use sofuu_ffi::qjs;

use crate::rt::sqlite_store::{SqliteStore, SqliteStoreConfig};
use crate::rt::storage_backend::{KvTableRow, StorageBackend};

#[cfg(not(has_qtsq))]
const ACTIVE_BACKEND_LABEL: &str = "sqlite-wal";
const DEFAULT_TABLES: [&str; 3] = ["messages", "traces", "_kv_store"];

pub struct SqliteStorageManager {
    db_path: PathBuf,
    store: SqliteStore,
    next_id: HashMap<String, i64>,
    dirty: bool,
}

impl SqliteStorageManager {
    pub fn open(base_path: &Path) -> Result<Self, String> {
        let db_path = if base_path
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| matches!(e.to_ascii_lowercase().as_str(), "db" | "sqlite" | "sqlite3"))
        {
            base_path.to_path_buf()
        } else {
            let dir = if base_path.extension().is_some() {
                base_path.parent().unwrap_or_else(|| Path::new("."))
            } else {
                base_path
            };
            std::fs::create_dir_all(dir)
                .map_err(|e| format!("E_STORAGE: cannot create {}: {e}", dir.display()))?;
            dir.join("storage.db")
        };
        if let Some(parent) = db_path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)
                    .map_err(|e| format!("E_STORAGE: cannot create {}: {e}", parent.display()))?;
            }
        }
        let cfg = SqliteStoreConfig {
            dim: 0,
            space: String::new(),
            strict_durability: false,
            busy_timeout_ms: 5000,
            require_encrypted: false,
        };
        let store = SqliteStore::open_rw(&db_path, &cfg)
            .map_err(|e| format!("E_STORAGE: open sqlite {}: {e}", db_path.display()))?;
        let mut next_id = HashMap::new();
        for t in DEFAULT_TABLES {
            let max_id = store
                .table_scan(t)
                .map_err(|e| format!("E_STORAGE: scan {t}: {e}"))?
                .into_iter()
                .filter_map(|r| r.row_key.parse::<i64>().ok())
                .max()
                .unwrap_or(0);
            next_id.insert(t.to_string(), max_id + 1);
        }
        Ok(Self {
            db_path,
            store,
            next_id,
            dirty: false,
        })
    }

    pub fn db_path(&self) -> &Path {
        &self.db_path
    }

    pub fn insert(&mut self, table_name: &str, obj: &serde_json::Value) -> Result<i64, String> {
        let now_ms = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_millis() as i64)
            .unwrap_or(0);
        let id = if let Some(explicit) = obj.get("id").and_then(|v| v.as_i64()) {
            let entry = self.next_id.entry(table_name.to_string()).or_insert(1);
            if explicit >= *entry {
                *entry = explicit + 1;
            }
            explicit
        } else {
            let entry = self.next_id.entry(table_name.to_string()).or_insert_with(|| {
                let max_id = self
                    .store
                    .table_scan(table_name)
                    .ok()
                    .and_then(|rows| rows.into_iter().filter_map(|r| r.row_key.parse::<i64>().ok()).max())
                    .unwrap_or(0);
                max_id + 1
            });
            let id = *entry;
            *entry += 1;
            id
        };
        let mut row_obj = obj.clone();
        if let Some(map) = row_obj.as_object_mut() {
            map.entry("id".to_string()).or_insert_with(|| serde_json::json!(id));
            map.entry("timestamp".to_string())
                .or_insert_with(|| serde_json::json!(now_ms));
        }
        let row_json = serde_json::to_string(&row_obj)
            .map_err(|e| format!("E_STORAGE: serialize row: {e}"))?;
        let key = format!("{id:016}");
        self.store
            .table_upsert(&KvTableRow {
                table_name: table_name.to_string(),
                row_key: key,
                row_json,
                week_bucket: "sqlite".to_string(),
                updated_ms: now_ms,
            })
            .map_err(|e| format!("E_STORAGE: insert into '{table_name}': {e}"))?;
        self.dirty = true;
        Ok(id)
    }

    pub fn query(&self, table_name: &str, q: &serde_json::Value) -> Result<Vec<serde_json::Value>, String> {
        let min_id = q.get("minId").or_else(|| q.get("min_id")).and_then(|v| v.as_i64());
        let max_id = q.get("maxId").or_else(|| q.get("max_id")).and_then(|v| v.as_i64());
        let min_t = q
            .get("minTimestamp")
            .or_else(|| q.get("min_timestamp"))
            .or_else(|| q.get("time_start"))
            .or_else(|| q.get("minTime"))
            .and_then(|v| v.as_i64());
        let max_t = q
            .get("maxTimestamp")
            .or_else(|| q.get("max_timestamp"))
            .or_else(|| q.get("time_end"))
            .or_else(|| q.get("maxTime"))
            .and_then(|v| v.as_i64());
        let limit = q.get("limit").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
        let offset = q.get("offset").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
        let desc = q
            .get("orderDesc")
            .or_else(|| q.get("order_desc"))
            .and_then(|v| v.as_bool())
            .or_else(|| {
                q.get("order")
                    .and_then(|v| v.as_str())
                    .map(|s| s.eq_ignore_ascii_case("desc"))
            })
            .unwrap_or(false);
        let filter = q
            .get("filterCol")
            .or_else(|| q.get("filter_col"))
            .and_then(|v| v.as_str())
            .zip(
                q.get("filterVal")
                    .or_else(|| q.get("filter_val"))
                    .and_then(|v| v.as_str()),
            );

        let raw_rows = self
            .store
            .table_scan(table_name)
            .map_err(|e| format!("E_STORAGE: scan '{table_name}': {e}"))?;
        if raw_rows.is_empty() && !self.next_id.contains_key(table_name) {
            return Err(format!("E_STORAGE: table '{table_name}' not found"));
        }
        let mut rows = Vec::new();
        for r in raw_rows {
            let val: serde_json::Value = serde_json::from_str(&r.row_json)
                .map_err(|e| format!("E_STORAGE: corrupt row in '{table_name}': {e}"))?;
            let id = val.get("id").and_then(|v| v.as_i64()).unwrap_or(0);
            let ts = val.get("timestamp").and_then(|v| v.as_i64()).unwrap_or(r.updated_ms);
            if min_id.is_some_and(|m| id < m) || max_id.is_some_and(|m| id > m) {
                continue;
            }
            if min_t.is_some_and(|m| ts < m) || max_t.is_some_and(|m| ts > m) {
                continue;
            }
            if let Some((col, expected)) = filter {
                let got = match val.get(col) {
                    Some(serde_json::Value::String(s)) => s.as_str() == expected,
                    Some(other) => other.to_string() == expected,
                    None => false,
                };
                if !got {
                    continue;
                }
            }
            rows.push(val);
        }
        if desc {
            rows.reverse();
        }
        let iter = rows.into_iter().skip(offset);
        let out: Vec<serde_json::Value> = if limit > 0 {
            iter.take(limit).collect()
        } else {
            iter.collect()
        };
        Ok(out)
    }

    pub fn count(&self, table_name: &str) -> Result<usize, String> {
        let rows = self
            .store
            .table_scan(table_name)
            .map_err(|e| format!("E_STORAGE: count '{table_name}': {e}"))?;
        if rows.is_empty() && !self.next_id.contains_key(table_name) {
            return Err(format!("E_STORAGE: table '{table_name}' not found"));
        }
        Ok(rows.len())
    }

    pub fn flush(&mut self) -> Result<(), String> {
        if !self.dirty {
            return Ok(());
        }
        self.store
            .flush()
            .map_err(|e| format!("E_STORAGE: sqlite flush failed: {e}"))?;
        self.dirty = false;
        Ok(())
    }
}

impl Drop for SqliteStorageManager {
    fn drop(&mut self) {
        if let Err(e) = self.flush() {
            eprintln!("[sofuu/storage] final sqlite flush failed: {e}");
        }
    }
}

#[cfg(not(has_qtsq))]
static REGISTRY: OnceLock<Mutex<HashMap<u64, SqliteStorageManager>>> = OnceLock::new();
#[cfg(not(has_qtsq))]
static NEXT_HANDLE: AtomicU64 = AtomicU64::new(1);

#[cfg(not(has_qtsq))]
fn registry() -> &'static Mutex<HashMap<u64, SqliteStorageManager>> {
    REGISTRY.get_or_init(|| Mutex::new(HashMap::new()))
}

#[cfg(not(has_qtsq))]
unsafe extern "C" fn js_storage_open(
    ctx: *mut JSContext,
    _this: JSValueConst,
    argc: c_int,
    argv: *const JSValueConst,
) -> JSValue {
    if argc < 1 {
        return qjs::JS_ThrowTypeError(ctx, c"storage.open requires base_path".as_ptr());
    }
    let Some(path_str) = js_to_string(ctx, *argv) else {
        return qjs::JS_ThrowTypeError(ctx, c"Invalid path string".as_ptr());
    };
    match SqliteStorageManager::open(Path::new(&path_str)) {
        Ok(mgr) => {
            let handle = NEXT_HANDLE.fetch_add(1, Ordering::Relaxed);
            let Ok(mut reg) = registry().lock() else {
                return qjs::JS_ThrowTypeError(ctx, c"storage registry is unavailable".as_ptr());
            };
            reg.insert(handle, mgr);
            qjs::sofuu_js_new_int64(ctx, handle as i64)
        }
        Err(e) => {
            let err_msg = CString::new(format!("storage open error: {e}")).unwrap_or_default();
            qjs::JS_ThrowTypeError(ctx, c"%s".as_ptr(), err_msg.as_ptr())
        }
    }
}

#[cfg(not(has_qtsq))]
unsafe extern "C" fn js_storage_insert(
    ctx: *mut JSContext,
    _this: JSValueConst,
    argc: c_int,
    argv: *const JSValueConst,
) -> JSValue {
    if argc < 3 {
        return qjs::JS_ThrowTypeError(ctx, c"storage.insert requires (handle, table, row)".as_ptr());
    }
    let mut handle: i64 = 0;
    qjs::JS_ToInt64(ctx, &mut handle, *argv);
    let Some(table_name) = js_to_string(ctx, *argv.add(1)) else {
        return qjs::JS_ThrowTypeError(ctx, c"Invalid table name".as_ptr());
    };
    let Some(row_json) = js_to_string(ctx, *argv.add(2)) else {
        return qjs::JS_ThrowTypeError(ctx, c"Invalid row json".as_ptr());
    };
    let obj: serde_json::Value = match serde_json::from_str(&row_json) {
        Ok(v) => v,
        Err(e) => {
            let err_c = CString::new(format!("Invalid JSON row: {e}")).unwrap_or_default();
            return qjs::JS_ThrowTypeError(ctx, c"%s".as_ptr(), err_c.as_ptr());
        }
    };
    let Ok(mut reg) = registry().lock() else {
        return qjs::JS_ThrowTypeError(ctx, c"Lock poison".as_ptr());
    };
    let Some(mgr) = reg.get_mut(&(handle as u64)) else {
        return qjs::JS_ThrowTypeError(ctx, c"Invalid storage handle".as_ptr());
    };
    match mgr.insert(&table_name, &obj) {
        Ok(id) => qjs::sofuu_js_new_int64(ctx, id),
        Err(e) => {
            let err_c = CString::new(format!("Insert failed: {e}")).unwrap_or_default();
            qjs::JS_ThrowTypeError(ctx, c"%s".as_ptr(), err_c.as_ptr())
        }
    }
}

#[cfg(not(has_qtsq))]
unsafe extern "C" fn js_storage_query(
    ctx: *mut JSContext,
    _this: JSValueConst,
    argc: c_int,
    argv: *const JSValueConst,
) -> JSValue {
    if argc < 3 {
        return qjs::JS_ThrowTypeError(ctx, c"storage.query requires (handle, table, queryJson)".as_ptr());
    }
    let mut handle: i64 = 0;
    qjs::JS_ToInt64(ctx, &mut handle, *argv);
    let Some(table_name) = js_to_string(ctx, *argv.add(1)) else {
        return qjs::JS_ThrowTypeError(ctx, c"Invalid table name".as_ptr());
    };
    let Some(query_json) = js_to_string(ctx, *argv.add(2)) else {
        return qjs::JS_ThrowTypeError(ctx, c"Invalid query json".as_ptr());
    };
    let q_obj: serde_json::Value = match serde_json::from_str::<serde_json::Value>(&query_json) {
        Ok(v) if v.is_object() => v,
        Ok(_) => return qjs::JS_ThrowTypeError(ctx, c"E_STORAGE: the query must be a JSON object".as_ptr()),
        Err(e) => {
            let err_c = CString::new(format!("E_STORAGE: the query is not valid JSON: {e}")).unwrap_or_default();
            return qjs::JS_ThrowTypeError(ctx, c"%s".as_ptr(), err_c.as_ptr());
        }
    };
    let Ok(reg) = registry().lock() else {
        return qjs::JS_ThrowTypeError(ctx, c"Lock poison".as_ptr());
    };
    let Some(mgr) = reg.get(&(handle as u64)) else {
        return qjs::JS_ThrowTypeError(ctx, c"Invalid storage handle".as_ptr());
    };
    match mgr.query(&table_name, &q_obj) {
        Ok(rows) => {
            let Ok(json_str) = serde_json::to_string(&rows) else {
                return qjs::JS_ThrowTypeError(ctx, c"E_STORAGE: cannot serialize the query result".as_ptr());
            };
            let c_json = CString::new(json_str).unwrap_or_default();
            qjs::JS_ParseJSON(ctx, c_json.as_ptr(), c_json.as_bytes().len(), c"<query>".as_ptr())
        }
        Err(e) => {
            let err_c = CString::new(format!("Query failed: {e}")).unwrap_or_default();
            qjs::JS_ThrowTypeError(ctx, c"%s".as_ptr(), err_c.as_ptr())
        }
    }
}

#[cfg(not(has_qtsq))]
unsafe extern "C" fn js_storage_count(
    ctx: *mut JSContext,
    _this: JSValueConst,
    argc: c_int,
    argv: *const JSValueConst,
) -> JSValue {
    if argc < 2 {
        return qjs::JS_ThrowTypeError(ctx, c"storage.count requires (handle, table)".as_ptr());
    }
    let mut handle: i64 = 0;
    qjs::JS_ToInt64(ctx, &mut handle, *argv);
    let Some(table_name) = js_to_string(ctx, *argv.add(1)) else {
        return qjs::JS_ThrowTypeError(ctx, c"Invalid table name".as_ptr());
    };
    let Ok(reg) = registry().lock() else {
        return qjs::JS_ThrowTypeError(ctx, c"Lock poison".as_ptr());
    };
    let Some(mgr) = reg.get(&(handle as u64)) else {
        return qjs::JS_ThrowTypeError(ctx, c"Invalid storage handle".as_ptr());
    };
    match mgr.count(&table_name) {
        Ok(count) => qjs::sofuu_js_new_int64(ctx, count as i64),
        Err(e) => {
            let err_c = CString::new(e).unwrap_or_default();
            qjs::JS_ThrowTypeError(ctx, c"%s".as_ptr(), err_c.as_ptr())
        }
    }
}

#[cfg(not(has_qtsq))]
unsafe extern "C" fn js_storage_flush(
    ctx: *mut JSContext,
    _this: JSValueConst,
    argc: c_int,
    argv: *const JSValueConst,
) -> JSValue {
    if argc < 1 {
        return js_new_bool(ctx, false);
    }
    let mut handle: i64 = 0;
    qjs::JS_ToInt64(ctx, &mut handle, *argv);
    let Ok(mut reg) = registry().lock() else {
        return js_new_bool(ctx, false);
    };
    match reg.get_mut(&(handle as u64)) {
        Some(mgr) => match mgr.flush() {
            Ok(()) => js_new_bool(ctx, true),
            Err(e) => {
                eprintln!("[sofuu/storage] flush failed: {e}");
                js_new_bool(ctx, false)
            }
        },
        None => js_new_bool(ctx, false),
    }
}

#[cfg(not(has_qtsq))]
unsafe extern "C" fn js_storage_close(
    ctx: *mut JSContext,
    _this: JSValueConst,
    argc: c_int,
    argv: *const JSValueConst,
) -> JSValue {
    if argc < 1 {
        return js_new_bool(ctx, false);
    }
    let mut handle: i64 = 0;
    qjs::JS_ToInt64(ctx, &mut handle, *argv);
    if let Ok(mut reg) = registry().lock() {
        if let Some(mut mgr) = reg.remove(&(handle as u64)) {
            return match mgr.flush() {
                Ok(()) => js_new_bool(ctx, true),
                Err(e) => {
                    eprintln!("[sofuu/storage] close flush failed: {e}");
                    js_new_bool(ctx, false)
                }
            };
        }
    }
    js_new_bool(ctx, false)
}

#[cfg(not(has_qtsq))]
unsafe extern "C" fn js_storage_active_segment(
    ctx: *mut JSContext,
    _this: JSValueConst,
    argc: c_int,
    argv: *const JSValueConst,
) -> JSValue {
    if argc < 1 {
        return qjs::sofuu_js_undefined();
    }
    let mut handle: i64 = 0;
    qjs::JS_ToInt64(ctx, &mut handle, *argv);
    let Ok(reg) = registry().lock() else {
        return qjs::sofuu_js_undefined();
    };
    if reg.contains_key(&(handle as u64)) {
        js_new_string(ctx, ACTIVE_BACKEND_LABEL)
    } else {
        qjs::sofuu_js_undefined()
    }
}

#[cfg(not(has_qtsq))]
pub unsafe fn mod_storage_register(ctx: *mut JSContext) {
    register_global_fn(ctx, "__sofuu_storage_open", js_storage_open);
    register_global_fn(ctx, "__sofuu_storage_insert", js_storage_insert);
    register_global_fn(ctx, "__sofuu_storage_query", js_storage_query);
    register_global_fn(ctx, "__sofuu_storage_count", js_storage_count);
    register_global_fn(ctx, "__sofuu_storage_flush", js_storage_flush);
    register_global_fn(ctx, "__sofuu_storage_close", js_storage_close);
    register_global_fn(ctx, "__sofuu_storage_active_segment", js_storage_active_segment);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sqlite_storage_round_trip_query_and_count() {
        let dir = std::env::temp_dir().join(format!("sofuu_sq_storage_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let mut mgr = SqliteStorageManager::open(&dir).unwrap();
        let id1 = mgr
            .insert("messages", &serde_json::json!({"session_id": "s1", "role": "user", "content": "hi"}))
            .unwrap();
        let id2 = mgr
            .insert("messages", &serde_json::json!({"session_id": "s2", "role": "assistant", "content": "hello"}))
            .unwrap();
        assert_eq!((id1, id2), (1, 2));
        mgr.flush().unwrap();
        drop(mgr);

        let reopened = SqliteStorageManager::open(&dir).unwrap();
        assert_eq!(reopened.count("messages").unwrap(), 2);
        let got = reopened
            .query("messages", &serde_json::json!({"filterCol": "session_id", "filterVal": "s2"}))
            .unwrap();
        assert_eq!(got.len(), 1);
        assert_eq!(got[0]["content"], "hello");
        let _ = std::fs::remove_dir_all(&dir);
    }
}
