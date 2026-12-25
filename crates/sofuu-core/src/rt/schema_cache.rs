// rt/schema_cache.rs — bounded native schema cache with RAII lease guards.
//
// M4.6 (D04): the JS wire-schema cache (`minifyToolSchema` in agent.js) is
// backed by this native store so its memory is bounded outside the QuickJS
// heap and entries in active use cannot be evicted underneath a caller.
//
// JS surface (JSON in, JSON/string out):
//   sofuu.schemaCache.get(key)        cached JSON string or null
//   sofuu.schemaCache.put(key, json)  insert/update, returns bool
//   sofuu.schemaCache.acquire(key)    {"ok":true,"value":"...","lease":N} | {"ok":false}
//   sofuu.schemaCache.release(lease)  drop a lease, returns bool
//   sofuu.schemaCache.stats()         {"entries":N,"bytes":N,"hits":N,...}
//   sofuu.schemaCache.clear()         drop every unleased entry, returns count

use serde_json::json;
use sofuu_ffi::qjs::{self, JSContext, JSValue, JSValueConst};
use std::collections::{HashMap, VecDeque};
use std::ffi::CString;
use std::os::raw::c_int;
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

pub const MAX_ENTRIES: usize = 4096;
/// A single minified tool schema is small; cap entries at 2 MiB so a giant
/// blob cannot pin the process.
pub const MAX_ENTRY_BYTES: usize = 2 * 1024 * 1024;
pub const MAX_TOTAL_BYTES: usize = 16 * 1024 * 1024;
pub const ENTRY_TTL: Duration = Duration::from_secs(300);
const MAX_KEY_BYTES: usize = 512;

#[derive(Default)]
struct Stats {
    hits: u64,
    misses: u64,
    puts: u64,
    evictions: u64,
    leased: u64,
    expired: u64,
    rejected: u64,
}

struct Entry {
    value: String,
    leases: u32,
    last_used: Instant,
}

#[derive(Default)]
pub struct SchemaCache {
    entries: HashMap<String, Entry>,
    order: VecDeque<String>,
    bytes: usize,
    next_lease: u64,
    stats: Stats,
}

/// Held lease on one cached schema entry. While any lease guard for a key is
/// alive, eviction skips that entry (evicting it would invalidate a caller's
/// in-flight reference). Dropping the guard releases one lease.
pub struct LeaseGuard {
    key: String,
    lease_id: u64,
    released: bool,
}

static CACHE: OnceLock<Mutex<SchemaCache>> = OnceLock::new();

fn global_cache() -> &'static Mutex<SchemaCache> {
    CACHE.get_or_init(|| Mutex::new(SchemaCache::default()))
}

impl SchemaCache {
    fn touch(&mut self, key: &str) {
        if let Some(pos) = self.order.iter().position(|k| k == key) {
            self.order.remove(pos);
        }
        self.order.push_back(key.to_string());
    }

    pub fn get(&mut self, key: &str, now: Instant) -> Option<String> {
        self.purge_expired(now);
        let hit = match self.entries.get_mut(key) {
            Some(e) if now.duration_since(e.last_used) <= ENTRY_TTL => {
                e.last_used = now;
                Some(e.value.clone())
            }
            Some(_) => None,
            None => None,
        };
        match &hit {
            Some(_) => {
                self.stats.hits += 1;
                self.touch(key);
            }
            None => self.stats.misses += 1,
        }
        hit
    }

    pub fn put(&mut self, key: &str, value: String, now: Instant) -> bool {
        if key.is_empty() || key.len() > MAX_KEY_BYTES || value.len() > MAX_ENTRY_BYTES {
            self.stats.rejected += 1;
            return false;
        }
        self.stats.puts += 1;
        self.purge_expired(now);
        if let Some(old) = self.entries.remove(key) {
            self.bytes = self.bytes.saturating_sub(old.value.len());
        }
        self.bytes += value.len();
        self.entries.insert(
            key.to_string(),
            Entry { value, leases: 0, last_used: now },
        );
        self.touch(key);
        self.enforce_bounds(now);
        self.entries.contains_key(key)
    }

    fn purge_expired(&mut self, now: Instant) {
        let stale: Vec<String> = self
            .entries
            .iter()
            .filter(|(_, e)| e.leases == 0 && now.duration_since(e.last_used) > ENTRY_TTL)
            .map(|(k, _)| k.clone())
            .collect();
        for k in stale {
            if let Some(e) = self.entries.remove(&k) {
                self.bytes = self.bytes.saturating_sub(e.value.len());
                self.stats.expired += 1;
                if let Some(pos) = self.order.iter().position(|x| x == &k) {
                    self.order.remove(pos);
                }
            }
        }
    }

    fn enforce_bounds(&mut self, now: Instant) {
        while self.entries.len() > MAX_ENTRIES || self.bytes > MAX_TOTAL_BYTES {
            let mut victim: Option<String> = None;
            /* Oldest (least recently used) UNLEASED entry first. */
            for k in self.order.iter() {
                if let Some(e) = self.entries.get(k) {
                    if e.leases == 0 && now.duration_since(e.last_used) >= Duration::ZERO {
                        victim = Some(k.clone());
                        break;
                    }
                }
            }
            let Some(vk) = victim else { break }; /* every entry is leased */
            if let Some(e) = self.entries.remove(&vk) {
                self.bytes = self.bytes.saturating_sub(e.value.len());
                self.stats.evictions += 1;
            }
            if let Some(pos) = self.order.iter().position(|x| x == &vk) {
                self.order.remove(pos);
            }
        }
    }

    pub fn acquire(&mut self, key: &str) -> Option<(String, u64)> {
        let value = self.get(key, Instant::now())?;
        self.next_lease += 1;
        let lease_id = self.next_lease;
        if let Some(e) = self.entries.get_mut(key) {
            e.leases = e.leases.saturating_add(1);
        }
        self.stats.leased += 1;
        Some((value, lease_id))
    }

    fn release_by_key(&mut self, key: &str, lease_id: u64) -> bool {
        /* lease_id 0 means "release any"; used through LeaseGuard drop. */
        let mut ok = false;
        if let Some(e) = self.entries.get_mut(key) {
            if e.leases > 0 && (lease_id == 0 || lease_id <= self.next_lease) {
                e.leases -= 1;
                ok = true;
            }
        }
        ok
    }

    pub fn stats_json(&self) -> String {
        let leased: usize = self.entries.values().filter(|e| e.leases > 0).count();
        json!({
            "entries": self.entries.len(),
            "bytes": self.bytes,
            "hits": self.stats.hits,
            "misses": self.stats.misses,
            "puts": self.stats.puts,
            "evictions": self.stats.evictions,
            "leased": self.stats.leased,
            "leasedEntries": leased,
            "expired": self.stats.expired,
            "rejected": self.stats.rejected,
            "maxEntries": MAX_ENTRIES,
            "maxTotalBytes": MAX_TOTAL_BYTES,
        })
        .to_string()
    }

    pub fn clear(&mut self) -> usize {
        let before = self.entries.len();
        self.entries.retain(|_, e| e.leases > 0);
        let kept_bytes: usize = self.entries.values().map(|e| e.value.len()).sum();
        self.bytes = kept_bytes;
        self.order.retain(|k| self.entries.contains_key(k));
        before - self.entries.len()
    }
}

impl LeaseGuard {
    pub fn new(key: &str, lease_id: u64) -> Self {
        Self { key: key.to_string(), lease_id, released: false }
    }
}

impl Drop for LeaseGuard {
    fn drop(&mut self) {
        if self.released {
            return;
        }
        self.released = true;
        let mut c = global_cache().lock().unwrap_or_else(|e| e.into_inner());
        c.release_by_key(&self.key, self.lease_id);
    }
}

/// Acquire a lease on `key` from the process-wide cache. The returned guard
/// releases the lease on drop; the value is a clone so the guard may outlive
/// any lock.
pub fn lease_global(key: &str) -> Option<(String, LeaseGuard)> {
    let (value, lease_id) = {
        let mut c = global_cache().lock().unwrap_or_else(|e| e.into_inner());
        c.acquire(key)?
    };
    Some((value, LeaseGuard::new(key, lease_id)))
}

// ── JS surface ──────────────────────────────────────────────────────────────

fn js_string(ctx: *mut JSContext, raw: &str) -> JSValue {
    let cs = CString::new(raw.replace('\0', "")).unwrap_or_default();
    unsafe { qjs::sofuu_js_new_string(ctx, cs.as_ptr()) }
}

unsafe fn cstr_arg(ctx: *mut JSContext, argv: *const JSValueConst, idx: usize, argc: c_int) -> Option<String> {
    if (idx as c_int) >= argc || argv.is_null() {
        return None;
    }
    let p = unsafe { qjs::sofuu_js_to_cstring(ctx, *argv.add(idx)) };
    if p.is_null() {
        return None;
    }
    let s = unsafe { std::ffi::CStr::from_ptr(p).to_string_lossy().into_owned() };
    unsafe { qjs::sofuu_js_free_cstring(ctx, p) };
    Some(s)
}

unsafe extern "C" fn js_sc_get(
    ctx: *mut JSContext,
    _this: JSValueConst,
    argc: c_int,
    argv: *const JSValueConst,
) -> JSValue {
    let Some(key) = (unsafe { cstr_arg(ctx, argv, 0, argc) }) else {
        return unsafe { qjs::sofuu_js_null() };
    };
    let mut c = global_cache().lock().unwrap_or_else(|e| e.into_inner());
    match c.get(&key, Instant::now()) {
        Some(v) => js_string(ctx, &v),
        None => unsafe { qjs::sofuu_js_null() },
    }
}

unsafe extern "C" fn js_sc_put(
    ctx: *mut JSContext,
    _this: JSValueConst,
    argc: c_int,
    argv: *const JSValueConst,
) -> JSValue {
    let (Some(key), Some(val)) = (
        unsafe { cstr_arg(ctx, argv, 0, argc) },
        unsafe { cstr_arg(ctx, argv, 1, argc) },
    ) else {
        return unsafe { qjs::sofuu_js_new_bool(ctx, 0) };
    };
    let mut c = global_cache().lock().unwrap_or_else(|e| e.into_inner());
    if c.put(&key, val, Instant::now()) {
        qjs::sofuu_js_new_bool(ctx, 1)
    } else {
        qjs::sofuu_js_new_bool(ctx, 0)
    }
}

unsafe extern "C" fn js_sc_acquire(
    ctx: *mut JSContext,
    _this: JSValueConst,
    argc: c_int,
    argv: *const JSValueConst,
) -> JSValue {
    let Some(key) = (unsafe { cstr_arg(ctx, argv, 0, argc) }) else {
        return js_string(ctx, r#"{"ok":false}"#);
    };
    let out = {
        let mut c = global_cache().lock().unwrap_or_else(|e| e.into_inner());
        match c.acquire(&key) {
            Some((value, lease)) => json!({"ok": true, "value": value, "lease": lease}).to_string(),
            None => json!({"ok": false}).to_string(),
        }
    };
    js_string(ctx, &out)
}

unsafe extern "C" fn js_sc_release(
    ctx: *mut JSContext,
    _this: JSValueConst,
    argc: c_int,
    argv: *const JSValueConst,
) -> JSValue {
    let Some(key) = (unsafe { cstr_arg(ctx, argv, 0, argc) }) else {
        return unsafe { qjs::sofuu_js_new_bool(ctx, 0) };
    };
    let lease_id = unsafe { cstr_arg(ctx, argv, 1, argc) }
        .and_then(|s| s.parse::<u64>().ok())
        .unwrap_or(0);
    let mut c = global_cache().lock().unwrap_or_else(|e| e.into_inner());
    if c.release_by_key(&key, lease_id) {
        qjs::sofuu_js_new_bool(ctx, 1)
    } else {
        qjs::sofuu_js_new_bool(ctx, 0)
    }
}

unsafe extern "C" fn js_sc_stats(
    ctx: *mut JSContext,
    _this: JSValueConst,
    _argc: c_int,
    _argv: *const JSValueConst,
) -> JSValue {
    let out = {
        let c = global_cache().lock().unwrap_or_else(|e| e.into_inner());
        c.stats_json()
    };
    js_string(ctx, &out)
}

unsafe extern "C" fn js_sc_clear(
    ctx: *mut JSContext,
    _this: JSValueConst,
    _argc: c_int,
    _argv: *const JSValueConst,
) -> JSValue {
    let n = {
        let mut c = global_cache().lock().unwrap_or_else(|e| e.into_inner());
        c.clear()
    };
    js_string(ctx, &n.to_string())
}

/// # Safety
/// `ctx` must be a live `JSContext` on this thread.
pub unsafe fn mod_schema_cache_register(ctx: *mut JSContext) {
    let global = unsafe { qjs::sofuu_js_get_global_object(ctx) };
    let mut sofuu_obj = unsafe { qjs::sofuu_js_get_property_str(ctx, global, c"sofuu".as_ptr()) };
    if unsafe { qjs::sofuu_js_is_undefined(sofuu_obj) } != 0 {
        sofuu_obj = unsafe { qjs::sofuu_js_new_object(ctx) };
        unsafe {
            qjs::sofuu_js_set_property_str(
                ctx,
                global,
                c"sofuu".as_ptr(),
                qjs::sofuu_js_dup_value(ctx, sofuu_obj),
            );
        }
    }
    let obj = unsafe { qjs::sofuu_js_new_object(ctx) };
    for (name, func, argc) in [
        (c"get".as_ptr(), js_sc_get as qjs::JSCFunction, 1),
        (c"put".as_ptr(), js_sc_put as qjs::JSCFunction, 2),
        (c"acquire".as_ptr(), js_sc_acquire as qjs::JSCFunction, 1),
        (c"release".as_ptr(), js_sc_release as qjs::JSCFunction, 2),
        (c"stats".as_ptr(), js_sc_stats as qjs::JSCFunction, 0),
        (c"clear".as_ptr(), js_sc_clear as qjs::JSCFunction, 0),
    ] {
        let f = unsafe { qjs::sofuu_js_new_cfunction(ctx, func, name, argc) };
        unsafe { qjs::sofuu_js_set_property_str(ctx, obj, name, f) };
    }
    unsafe { qjs::sofuu_js_set_property_str(ctx, sofuu_obj, c"schemaCache".as_ptr(), obj) };
    unsafe { qjs::sofuu_js_free_value(ctx, sofuu_obj) };
    unsafe { qjs::sofuu_js_free_value(ctx, global) };
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mk() -> SchemaCache {
        SchemaCache::default()
    }

    #[test]
    fn put_get_roundtrip_and_stats() {
        let mut c = mk();
        let now = Instant::now();
        assert!(c.put("k1", "{\"a\":1}".into(), now));
        assert_eq!(c.get("k1", now).as_deref(), Some("{\"a\":1}"));
        assert_eq!(c.get("missing", now), None);
        assert!(c.stats_json().contains("\"hits\":1"));
        assert!(c.stats_json().contains("\"misses\":1"));
    }

    #[test]
    fn oversized_entry_and_key_are_rejected() {
        let mut c = mk();
        let now = Instant::now();
        assert!(!c.put("big", "x".repeat(MAX_ENTRY_BYTES + 1), now));
        assert!(!c.put(&"k".repeat(MAX_KEY_BYTES + 1), "v".into(), now));
        assert!(!c.put("", "v".into(), now));
        assert_eq!(c.entries.len(), 0);
    }

    #[test]
    fn leased_entry_is_not_evicted() {
        let mut c = mk();
        let now = Instant::now();
        assert!(c.put("leased".into(), "L".into(), now));
        let (val, lease) = c.acquire("leased").expect("entry present");
        assert_eq!(val, "L");
        /* Saturate the entry bound; the leased entry must survive while the
         * unleased ones are evicted. */
        for i in 0..(MAX_ENTRIES + 16) {
            c.put(&format!("k{i}"), "v".into(), now);
        }
        assert!(c.entries.contains_key("leased"), "leased entry must survive eviction");
        assert!(c.entries.len() <= MAX_ENTRIES);
        assert!(c.release_by_key("leased", lease));
        assert_eq!(c.entries.get("leased").map(|e| e.leases), Some(0));
    }

    #[test]
    fn drop_releases_lease_guard() {
        let mut c = mk();
        let now = Instant::now();
        c.put("guarded", "G".into(), now);
        let (_, id) = c.acquire("guarded").unwrap();
        assert_eq!(c.entries.get("guarded").map(|e| e.leases), Some(1));
        {
            /* Exercise the RAII shape directly on the global cache. */
            let mut g = global_cache().lock().unwrap();
            assert!(g.put("rg_test_key", "RG".into(), now));
            let (_v, gid) = g.acquire("rg_test_key").unwrap();
            drop(g);
            let guard = LeaseGuard::new("rg_test_key", gid);
            assert_eq!(
                global_cache().lock().unwrap().entries.get("rg_test_key").map(|e| e.leases),
                Some(1)
            );
            drop(guard);
        }
        assert_eq!(
            global_cache().lock().unwrap().entries.get("rg_test_key").map(|e| e.leases),
            Some(0)
        );
        assert!(c.release_by_key("guarded", id));
    }

    #[test]
    fn clear_keeps_leased_entries() {
        let mut c = mk();
        let now = Instant::now();
        c.put("a", "1".into(), now);
        c.put("b", "2".into(), now);
        let _ = c.acquire("a").unwrap();
        assert_eq!(c.clear(), 1);
        assert!(c.entries.contains_key("a"));
        assert!(!c.entries.contains_key("b"));
    }

    #[test]
    fn ttl_expires_unleased_entries() {
        let mut c = mk();
        let now = Instant::now();
        c.put("old", "x".into(), now);
        let later = now + ENTRY_TTL + Duration::from_secs(1);
        assert_eq!(c.get("old", later), None);
        assert!(!c.entries.contains_key("old"));
    }
}
