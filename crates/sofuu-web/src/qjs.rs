//! QuickJS host for sofuu-web SSR and API-route execution.
//!
//! Workers are full `SofuuRuntime` engines (so API routes and SSR get
//! `fetch()`, `sofuu.ai`, `sofuu.memory`, `sofuu.tools`, `sofuu.mcp`, …
//! under the core's R7 policy gate) and are pooled per worker class
//! (`Web` for API routes, `Ssr` for page rendering). A worker is only
//! reused while its module graph is unchanged (the QuickJS module record
//! cache pins the compiled source), and is recycled after
//! `MAX_REUSES` requests or after a failed evaluation.

use std::cell::RefCell;
use std::collections::hash_map::DefaultHasher;
use std::collections::HashMap;
use std::ffi::{CStr, CString};
use std::hash::{Hash, Hasher};
use std::os::raw::{c_char, c_int, c_void};
use std::path::PathBuf;
use std::ptr;
use std::rc::Rc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

use sofuu_core::rt::budget_governor::BudgetGovernor;
use sofuu_core::rt::budget_governor::WorkerClass as BudgetClass;
use sofuu_ffi::{qjs, SofuuRuntime};

/// Boundary between browser-facing API work and SSR page rendering. Both
/// map onto the coordinator-sized QuickJS budget (`BudgetGovernor`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum WebWorkerClass {
    Web,
    Ssr,
}

impl WebWorkerClass {
    pub fn as_str(self) -> &'static str {
        match self {
            WebWorkerClass::Web => "web",
            WebWorkerClass::Ssr => "ssr",
        }
    }

    fn budget_class(self) -> BudgetClass {
        BudgetClass::Coordinator
    }
}

/// Hard cap on idle workers kept for reuse. Bounded so a dev server that
/// visits many routes does not accumulate full runtime engines forever.
const MAX_POOL_WORKERS: usize = 4;
/// Recycle a worker after this many requests so module-level state and
/// memory held by evaluated modules cannot grow without bound.
const MAX_REUSES: u32 = 64;

/// Module sources and/or AOT bytecode staged for one QuickJS module loader.
#[derive(Default)]
struct ModuleStore {
    sources: HashMap<String, String>,
    bytecodes: HashMap<String, Vec<u8>>,
}

struct WorkerInner {
    rt: *mut qjs::JSRuntime,
    ctx: *mut qjs::JSContext,
    /// Keeps the underlying QuickJS context/runtime alive. Drops with the
    /// worker when it is recycled (not returned to the pool).
    _owner: Option<SofuuRuntime>,
    /// Per-context module map; the module loader's opaque pointer points at
    /// this allocation (`Rc::as_ptr`), so nested evaluations (internal
    /// fetch → another API route) never share or clobber a thread-local map.
    modules: Rc<RefCell<ModuleStore>>,
    class: WebWorkerClass,
    fingerprint: u64,
    /// Policy fingerprint the worker was created under (0 = none).
    policy_fp: u64,
    /// Embedded-brain fingerprint (AOT `--embed-brain`), 0 = none.
    brain_fp: u64,
    /// Fail-closed startup error (invalid/unreadable policy file). Any eval
    /// on this worker returns it instead of running with default policy.
    init_error: Option<String>,
    /// A SofuuRuntime binds thread-local loop and module-loader state, so a
    /// worker may only be reset on the OS thread that created it.
    owner_thread: std::thread::ThreadId,
    uses: u32,
    poisoned: bool,
}

/// A pooled QuickJS worker backed by a `SofuuRuntime` engine.
pub struct Qjs {
    inner: Option<WorkerInner>,
}

// A worker is only ever checked out under the pool's mutex, and `can_reuse`
// requires the owning thread to match. The raw QuickJS pointers are never
// touched on another thread; `Send` is needed only to hold them in the pool.
unsafe impl Send for Qjs {}

thread_local! {
    static PENDING_MODULES: RefCell<Option<HashMap<String, String>>> = const { RefCell::new(None) };
    static PENDING_BYTECODES: RefCell<Option<HashMap<String, Vec<u8>>>> = const { RefCell::new(None) };
}

// QuickJS tags a module record value as JS_TAG_MODULE (-3). Such a value
// carries a JSModuleDef* pointer, which is what the module loader returns.
const JS_TAG_MODULE: i64 = -3;

extern "C" {
    /// Load and link the dependencies of a module record returned by
    /// JS_ReadObject (quickjs.h; not re-exported by sofuu-ffi).
    fn JS_ResolveModule(ctx: *mut qjs::JSContext, obj: qjs::JSValueConst) -> c_int;
}

static CREATED: AtomicU64 = AtomicU64::new(0);
static REUSED: AtomicU64 = AtomicU64::new(0);
static RECYCLED: AtomicU64 = AtomicU64::new(0);

static POOL: OnceLock<Mutex<Vec<Qjs>>> = OnceLock::new();

fn pool() -> &'static Mutex<Vec<Qjs>> {
    POOL.get_or_init(|| Mutex::new(Vec::new()))
}

/// Process-wide policy source for the QuickJS pool. Workers install it on
/// creation (`sofuu.core::rt::policy::install_file`); a changed policy
/// fingerprint prevents reuse of workers created under the previous policy.
#[derive(Clone)]
enum PolicySource {
    File(PathBuf),
    Document(serde_json::Value),
}

#[derive(Clone, Default)]
struct PolicyConfig {
    source: Option<PolicySource>,
    fp: u64,
}

fn policy_cell() -> &'static Mutex<PolicyConfig> {
    static CELL: OnceLock<Mutex<PolicyConfig>> = OnceLock::new();
    CELL.get_or_init(|| Mutex::new(PolicyConfig::default()))
}

fn hash_bytes(parts: &[&[u8]]) -> u64 {
    let mut h = DefaultHasher::new();
    for p in parts {
        p.hash(&mut h);
    }
    h.finish()
}

/// Configure the policy file every pooled worker installs before serving a
/// request. Validates eagerly so an unreadable or invalid file fails closed
/// at server start instead of letting workers run with default policy.
pub fn configure_policy_file(path: Option<PathBuf>) -> Result<(), String> {
    let mut cell = policy_cell().lock().unwrap_or_else(|e| e.into_inner());
    match path {
        None => {
            *cell = PolicyConfig::default();
            Ok(())
        }
        Some(p) => {
            let raw = std::fs::read_to_string(&p)
                .map_err(|e| format!("sofuu.web.json policyFile {}: {}", p.display(), e))?;
            let doc: serde_json::Value = serde_json::from_str(&raw)
                .map_err(|e| format!("sofuu.web.json policyFile {}: not valid JSON: {}", p.display(), e))?;
            sofuu_core::rt::policy::validate_policy_document(&doc)
                .map_err(|e| format!("sofuu.web.json policyFile {}: {}", p.display(), e))?;
            let fp = hash_bytes(&[b"file", p.to_string_lossy().as_bytes(), raw.as_bytes()]);
            *cell = PolicyConfig {
                source: Some(PolicySource::File(p)),
                fp,
            };
            Ok(())
        }
    }
}

/// Configure an in-memory policy document (used by the AOT launcher, which
/// carries the build-time policy in its manifest).
pub fn configure_policy_document(doc: Option<serde_json::Value>) -> Result<(), String> {
    let mut cell = policy_cell().lock().unwrap_or_else(|e| e.into_inner());
    match doc {
        None => {
            *cell = PolicyConfig::default();
            Ok(())
        }
        Some(v) => {
            sofuu_core::rt::policy::validate_policy_document(&v)
                .map_err(|e| format!("AOT policy document: {}", e))?;
            let text = serde_json::to_string(&v).map_err(|e| e.to_string())?;
            let fp = hash_bytes(&[b"doc", text.as_bytes()]);
            *cell = PolicyConfig {
                source: Some(PolicySource::Document(v)),
                fp,
            };
            Ok(())
        }
    }
}

fn current_policy() -> PolicyConfig {
    policy_cell().lock().unwrap_or_else(|e| e.into_inner()).clone()
}

/// Optional embedded `.qtsq` brain configured by the AOT launcher. Every
/// worker gets `globalThis.__SOFUU_EMBED_BRAIN__` pointing at the extracted
/// store path; a changed path invalidates pooled workers.
fn embed_brain_cell() -> &'static Mutex<Option<PathBuf>> {
    static CELL: OnceLock<Mutex<Option<PathBuf>>> = OnceLock::new();
    CELL.get_or_init(|| Mutex::new(None))
}

pub fn configure_embed_brain(path: Option<PathBuf>) {
    *embed_brain_cell().lock().unwrap_or_else(|e| e.into_inner()) = path;
}

fn current_embed_brain() -> Option<(PathBuf, u64)> {
    let p = embed_brain_cell().lock().unwrap_or_else(|e| e.into_inner()).clone()?;
    let fp = hash_bytes(&[b"brain", p.to_string_lossy().as_bytes()]);
    Some((p, fp))
}

/// Snapshot of the worker pool counters (used by tests and diagnostics).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PoolStats {
    pub created: u64,
    pub reused: u64,
    pub recycled: u64,
    pub idle: usize,
    pub max_workers: usize,
}

pub fn pool_stats() -> PoolStats {
    let idle = pool().lock().map(|p| p.len()).unwrap_or(0);
    PoolStats {
        created: CREATED.load(Ordering::Relaxed),
        reused: REUSED.load(Ordering::Relaxed),
        recycled: RECYCLED.load(Ordering::Relaxed),
        idle,
        max_workers: MAX_POOL_WORKERS,
    }
}

/// Stage the module graph for the next `Qjs::new()` on this thread. The map
/// is consumed by that constructor (so a nested evaluation can stage its
/// own graph without the outer one losing its per-context copy).
pub fn install_modules(map: HashMap<String, String>) {
    PENDING_MODULES.with(|m| *m.borrow_mut() = Some(map));
}

pub fn clear_modules() {
    PENDING_MODULES.with(|m| *m.borrow_mut() = None);
}

/// Stage the AOT bytecode module graph for the next `Qjs::new()` on this
/// thread. URL keys match the keys used at compile time; the module loader
/// reads each one with JS_ReadObject instead of compiling source.
pub fn install_bytecode_modules(map: HashMap<String, Vec<u8>>) {
    PENDING_BYTECODES.with(|m| *m.borrow_mut() = Some(map));
}

pub fn clear_bytecode_modules() {
    PENDING_BYTECODES.with(|m| *m.borrow_mut() = None);
}

fn fingerprint(store: &ModuleStore) -> u64 {
    let mut h = DefaultHasher::new();
    let mut sources: Vec<(&String, &String)> = store.sources.iter().collect();
    sources.sort_by(|a, b| a.0.cmp(b.0));
    for (k, v) in sources {
        k.hash(&mut h);
        v.hash(&mut h);
    }
    let mut bytecodes: Vec<(&String, &Vec<u8>)> = store.bytecodes.iter().collect();
    bytecodes.sort_by(|a, b| a.0.cmp(b.0));
    for (k, v) in bytecodes {
        k.hash(&mut h);
        v.hash(&mut h);
    }
    h.finish()
}

fn class_for_store(store: &ModuleStore) -> WebWorkerClass {
    if store.sources.keys().any(|k| k.contains("ssr"))
        || store.bytecodes.keys().any(|k| k.contains("ssr"))
    {
        WebWorkerClass::Ssr
    } else {
        WebWorkerClass::Web
    }
}

unsafe extern "C" fn module_loader(
    ctx: *mut qjs::JSContext,
    module_name: *const c_char,
    opaque: *mut c_void,
) -> *mut c_void {
    if module_name.is_null() || opaque.is_null() {
        return ptr::null_mut();
    }
    let name = unsafe { CStr::from_ptr(module_name) }
        .to_string_lossy()
        .into_owned();
    let store = unsafe { &*(opaque as *const RefCell<ModuleStore>) };
    let src = store.borrow().sources.get(&name).cloned();
    let Some(src) = src else {
        return unsafe { load_bytecode_module(ctx, store, &name) };
    };
    let cname = CString::new(name.clone()).unwrap_or_default();
    // QuickJS requires input[input_len] == '\0' for JS_Eval.
    let mut buf = src.into_bytes();
    buf.push(0);
    let func = unsafe {
        qjs::JS_Eval(
            ctx,
            buf.as_ptr() as *const c_char,
            buf.len() - 1,
            cname.as_ptr(),
            qjs::JS_EVAL_TYPE_MODULE | qjs::JS_EVAL_FLAG_COMPILE_ONLY,
        )
    };
    if unsafe { qjs::is_exception(func) } {
        unsafe { qjs::js_std_dump_error(ctx) };
        return ptr::null_mut();
    }
    unsafe { qjs::sofuu_js_value_get_ptr(func) }
}

/// Decode an AOT bytecode module for `name` and hand its module record to
/// QuickJS. The returned JSModuleDef* is owned by the module loader registry,
/// so the JSValue wrapper is not freed here (mirrors the source path).
unsafe fn load_bytecode_module(
    ctx: *mut qjs::JSContext,
    store: &RefCell<ModuleStore>,
    name: &str,
) -> *mut c_void {
    let bytes = store.borrow().bytecodes.get(name).cloned();
    let Some(bytes) = bytes else {
        return ptr::null_mut();
    };
    let v =
        unsafe { qjs::JS_ReadObject(ctx, bytes.as_ptr(), bytes.len(), qjs::JS_READ_OBJ_BYTECODE) };
    if unsafe { qjs::is_exception(v) } {
        unsafe { qjs::js_std_dump_error(ctx) };
        return ptr::null_mut();
    }
    if v.tag != JS_TAG_MODULE {
        unsafe { qjs::sofuu_js_free_value(ctx, v) };
        return ptr::null_mut();
    }
    unsafe { qjs::sofuu_js_value_get_ptr(v) }
}

impl Qjs {
    /// Check out a worker: reuse an idle `SofuuRuntime` with the same
    /// module graph when one is warm, otherwise spawn a fresh engine.
    pub fn new() -> Self {
        let sources = PENDING_MODULES
            .with(|m| m.borrow_mut().take())
            .unwrap_or_default();
        let bytecodes = PENDING_BYTECODES
            .with(|m| m.borrow_mut().take())
            .unwrap_or_default();
        let store = ModuleStore { sources, bytecodes };
        let class = class_for_store(&store);
        let fp = fingerprint(&store);
        let policy = current_policy();
        let brain = current_embed_brain();
        let brain_fp = brain.as_ref().map(|(_, fp)| *fp).unwrap_or(0);
        let mut maybe_reuse: Option<Qjs> = None;
        {
            let mut idle = pool().lock().unwrap_or_else(|e| e.into_inner());
            if let Some(pos) = idle
                .iter()
                .rposition(|w| w.can_reuse(class, fp, policy.fp, brain_fp))
            {
                maybe_reuse = Some(idle.swap_remove(pos));
            }
        }
        if let Some(mut w) = maybe_reuse {
            if w.reset_for_reuse(store) {
                REUSED.fetch_add(1, Ordering::Relaxed);
                return w;
            }
            RECYCLED.fetch_add(1, Ordering::Relaxed);
            drop(w);
            let w = Qjs::spawn(class, ModuleStore::default(), fp, policy, brain.map(|(p, _)| p));
            CREATED.fetch_add(1, Ordering::Relaxed);
            return w;
        }
        let w = Qjs::spawn(class, store, fp, policy, brain.map(|(p, _)| p));
        CREATED.fetch_add(1, Ordering::Relaxed);
        w
    }

    fn spawn(
        class: WebWorkerClass,
        store: ModuleStore,
        fp: u64,
        policy: PolicyConfig,
        embed_brain: Option<PathBuf>,
    ) -> Self {
        let runtime = SofuuRuntime::init().expect("sofuu-web: SofuuRuntime::init failed");
        let ctx = runtime.engine_ctx() as *mut qjs::JSContext;
        let rt = unsafe { qjs::JS_GetRuntime(ctx) };
        let gov = BudgetGovernor::global();
        let budget = class.budget_class();
        unsafe {
            qjs::JS_SetMemoryLimit(rt, gov.js_heap_limit(budget));
            qjs::JS_SetGCThreshold(rt, gov.js_gc_threshold(budget));
        }
        let mut init_error = None;
        match &policy.source {
            Some(PolicySource::File(path)) => {
                if let Err(e) = sofuu_core::rt::policy::install_file(
                    &runtime,
                    &path.to_string_lossy(),
                ) {
                    init_error = Some(format!("E_POLICY: {}", e));
                }
            }
            Some(PolicySource::Document(doc)) => {
                if let Err(e) = sofuu_core::rt::policy::install_document(&runtime, doc) {
                    init_error = Some(format!("E_POLICY: {}", e));
                }
            }
            None => {}
        }
        let brain_fp = if let Some(path) = &embed_brain {
            let code = format!(
                "globalThis.__SOFUU_EMBED_BRAIN__ = {};",
                crate::util::js_string_literal(&path.to_string_lossy())
            );
            let mut buf = code.into_bytes();
            buf.push(0);
            let v = unsafe {
                qjs::JS_Eval(
                    ctx,
                    buf.as_ptr() as *const c_char,
                    buf.len() - 1,
                    c"<embed-brain>".as_ptr(),
                    qjs::JS_EVAL_TYPE_GLOBAL,
                )
            };
            if unsafe { qjs::is_exception(v) } {
                unsafe { qjs::sofuu_js_free_value(ctx, v) };
                if init_error.is_none() {
                    init_error = Some(format!(
                        "E_BRAIN: could not expose embedded brain {}",
                        path.display()
                    ));
                }
            } else {
                unsafe { qjs::sofuu_js_free_value(ctx, v) };
            }
            hash_bytes(&[b"brain", path.to_string_lossy().as_bytes()])
        } else {
            0
        };
        let modules = Rc::new(RefCell::new(store));
        let opaque = Rc::as_ptr(&modules) as *const c_void as *mut c_void;
        unsafe { qjs::JS_SetModuleLoaderFunc(rt, None, Some(module_loader), opaque) };
        Qjs {
            inner: Some(WorkerInner {
                rt,
                ctx,
                _owner: Some(runtime),
                modules,
                class,
                fingerprint: fp,
                policy_fp: policy.fp,
                brain_fp,
                init_error,
                owner_thread: std::thread::current().id(),
                uses: 1,
                poisoned: false,
            }),
        }
    }

    fn inner(&self) -> &WorkerInner {
        self.inner
            .as_ref()
            .expect("sofuu-web: worker already released")
    }

    fn inner_mut(&mut self) -> &mut WorkerInner {
        self.inner
            .as_mut()
            .expect("sofuu-web: worker already released")
    }

    fn can_reuse(&self, class: WebWorkerClass, fp: u64, policy_fp: u64, brain_fp: u64) -> bool {
        match &self.inner {
            Some(i) => {
                i.class == class
                    && i.fingerprint == fp
                    && i.policy_fp == policy_fp
                    && i.brain_fp == brain_fp
                    && i.init_error.is_none()
                    && i.owner_thread == std::thread::current().id()
                    && i.uses < MAX_REUSES
                    && !i.poisoned
            }
            None => false,
        }
    }

    fn ensure_ready(&self) -> Result<(), String> {
        match &self.inner().init_error {
            Some(e) => Err(e.clone()),
            None => Ok(()),
        }
    }

    /// Prepare a pooled worker for its next request: drop request-scoped
    /// globals from the previous run and drain any leftover jobs.
    fn reset_for_reuse(&mut self, store: ModuleStore) -> bool {
        {
            let inner = self.inner_mut();
            *inner.modules.borrow_mut() = store;
            inner.uses += 1;
        }
        let reset = "for (var __sofuu_k in globalThis) { if (__sofuu_k.indexOf('__SOFUU_') === 0) { try { delete globalThis[__sofuu_k]; } catch (e) {} } }";
        self.eval_global(reset).is_ok()
            && self
                .drain_jobs(Instant::now() + Duration::from_millis(200))
                .is_ok()
    }

    pub fn ctx(&self) -> *mut qjs::JSContext {
        self.inner().ctx
    }

    fn value_to_string(&self, v: qjs::JSValueConst) -> String {
        let s = unsafe { qjs::sofuu_js_to_cstring(self.inner().ctx, v) };
        if s.is_null() {
            return String::new();
        }
        let out = unsafe { CStr::from_ptr(s) }.to_string_lossy().into_owned();
        unsafe { qjs::sofuu_js_free_cstring(self.inner().ctx, s) };
        out
    }

    pub fn take_exception(&self) -> String {
        let ctx = self.inner().ctx;
        let exc = unsafe { qjs::JS_GetException(ctx) };
        if unsafe { qjs::is_exception(exc) } || unsafe { qjs::is_undefined(exc) } {
            return "JS exception".to_string();
        }
        let mut msg = self.value_to_string(exc);
        let stack = unsafe { qjs::sofuu_js_get_property_str(ctx, exc, c"stack".as_ptr()) };
        if !unsafe { qjs::is_exception(stack) } && !unsafe { qjs::is_undefined(stack) } {
            let s = self.value_to_string(stack);
            if !s.is_empty() && s != "undefined" {
                if msg.is_empty() || msg == "Error" {
                    msg = s;
                } else if !s.starts_with(&msg) {
                    msg = format!("{}\n{}", msg, s);
                }
            }
        }
        unsafe { qjs::sofuu_js_free_value(ctx, stack) };
        unsafe { qjs::sofuu_js_free_value(ctx, exc) };
        msg
    }

    pub fn eval_global(&mut self, code: &str) -> Result<(), String> {
        self.ensure_ready()?;
        let ctx = self.inner().ctx;
        let cname = CString::new("sofuu-web-global").unwrap_or_default();
        let mut buf = code.as_bytes().to_vec();
        buf.push(0);
        let v = unsafe {
            qjs::JS_Eval(
                ctx,
                buf.as_ptr() as *const c_char,
                buf.len() - 1,
                cname.as_ptr(),
                qjs::JS_EVAL_TYPE_GLOBAL,
            )
        };
        if unsafe { qjs::is_exception(v) } {
            self.inner_mut().poisoned = true;
            unsafe { qjs::sofuu_js_free_value(ctx, v) };
            return Err(self.take_exception());
        }
        unsafe { qjs::sofuu_js_free_value(ctx, v) };
        Ok(())
    }

    pub fn eval_module(&mut self, code: &str, name: &str) -> Result<(), String> {
        self.ensure_ready()?;
        let ctx = self.inner().ctx;
        let cname = CString::new(name.replace('\0', " ")).unwrap_or_default();
        let mut buf = code.as_bytes().to_vec();
        buf.push(0);
        let v = unsafe {
            qjs::JS_Eval(
                ctx,
                buf.as_ptr() as *const c_char,
                buf.len() - 1,
                cname.as_ptr(),
                qjs::JS_EVAL_TYPE_MODULE,
            )
        };
        if unsafe { qjs::is_exception(v) } {
            self.inner_mut().poisoned = true;
            unsafe { qjs::sofuu_js_free_value(ctx, v) };
            return Err(self.take_exception());
        }
        unsafe { qjs::sofuu_js_free_value(ctx, v) };
        Ok(())
    }

    pub fn set_global_json(&mut self, name: &str, json_text: &str) -> Result<(), String> {
        let lit = crate::util::js_string_literal(json_text);
        let code = format!(
            "globalThis[{}] = JSON.parse({});",
            crate::util::js_string_literal(name),
            lit
        );
        self.eval_global(&code)
    }

    pub fn get_global_string(&mut self, name: &str) -> Option<String> {
        let ctx = self.inner().ctx;
        let global = unsafe { qjs::JS_GetGlobalObject(ctx) };
        let cname = CString::new(name).unwrap_or_default();
        let prop = unsafe { qjs::sofuu_js_get_property_str(ctx, global, cname.as_ptr()) };
        let mut out = None;
        if !unsafe { qjs::is_exception(prop) } && !unsafe { qjs::is_undefined(prop) } {
            if unsafe { qjs::sofuu_js_is_string(prop) } != 0 {
                out = Some(self.value_to_string(prop));
            } else if unsafe { qjs::sofuu_js_is_object(prop) } != 0 {
                let undef = unsafe { qjs::sofuu_js_undefined() };
                let j = unsafe { qjs::JS_JSONStringify(ctx, prop, undef, undef) };
                if !unsafe { qjs::is_exception(j) } && !unsafe { qjs::is_undefined(j) } {
                    out = Some(self.value_to_string(j));
                }
                unsafe { qjs::sofuu_js_free_value(ctx, j) };
            }
        } else if unsafe { qjs::is_exception(prop) } {
            let _ = self.take_exception();
        }
        unsafe { qjs::sofuu_js_free_value(ctx, prop) };
        unsafe { qjs::sofuu_js_free_value(ctx, global) };
        out
    }

    /// Read a global string and delete it in the same turn (used for
    /// streaming chunk slots so each chunk is delivered exactly once).
    pub fn take_global_string(&mut self, name: &str) -> Option<String> {
        let v = self.get_global_string(name);
        if v.is_some() {
            let lit = crate::util::js_string_literal(name);
            let _ = self.eval_global(&format!("delete globalThis[{}];", lit));
        }
        v
    }

    pub fn has_global(&mut self, name: &str) -> bool {
        let ctx = self.inner().ctx;
        let global = unsafe { qjs::JS_GetGlobalObject(ctx) };
        let cname = CString::new(name).unwrap_or_default();
        let prop = unsafe { qjs::sofuu_js_get_property_str(ctx, global, cname.as_ptr()) };
        let exists = !unsafe { qjs::is_exception(prop) } && !unsafe { qjs::is_undefined(prop) };
        unsafe { qjs::sofuu_js_free_value(ctx, prop) };
        unsafe { qjs::sofuu_js_free_value(ctx, global) };
        exists
    }

    /// Drain pending QuickJS jobs until the queue is empty or the deadline passes.
    pub fn drain_jobs(&mut self, deadline: Instant) -> Result<(), String> {
        self.ensure_ready()?;
        loop {
            let pending = unsafe { qjs::JS_IsJobPending(self.inner().rt) };
            if pending == 0 {
                return Ok(());
            }
            if Instant::now() > deadline {
                self.inner_mut().poisoned = true;
                return Err("sofuu-web: job queue did not settle before the timeout".to_string());
            }
            let mut pctx: *mut qjs::JSContext = ptr::null_mut();
            let r = unsafe { qjs::JS_ExecutePendingJob(self.inner().rt, &mut pctx) };
            if r < 0 {
                self.inner_mut().poisoned = true;
                return Err(self.take_exception());
            }
        }
    }

    pub fn deadline(ms: u64) -> Instant {
        Instant::now() + Duration::from_millis(ms)
    }

    /// Run jobs until a global string exists, pumping the engine's libuv loop
    /// while it still has outstanding work (fetch(), timers, ...).
    ///
    /// `JS_ExecutePendingJob` alone never drives libcurl: a pending `fetch()`
    /// promise only settles after a libuv turn. We therefore tick the engine
    /// loop with `sofuu_loop_tick_nb` and keep waiting while `sofuu_loop_alive`
    /// reports armed handles; once the loop is idle and no jobs remain, the
    /// evaluation is simply synchronous and we return `Ok(None)` as before.
    pub fn drain_until_global(
        &mut self,
        name: &str,
        timeout_ms: u64,
    ) -> Result<Option<String>, String> {
        self.ensure_ready()?;
        let deadline = Self::deadline(timeout_ms);
        // The TLS 'current loop' must point at this engine before we ask
        // whether its loop is alive (pooled workers reuse a thread).
        unsafe { sofuu_core::rt::event_loop::sofuu_loop_pin(self.inner().ctx) };
        loop {
            self.drain_jobs(deadline)?;
            if let Some(v) = self.get_global_string(name) {
                return Ok(Some(v));
            }
            if Instant::now() > deadline {
                self.inner_mut().poisoned = true;
                return Err(format!("sofuu-web: timed out waiting for {name}"));
            }
            if sofuu_core::rt::event_loop::sofuu_loop_alive() {
                // Pump one non-blocking libuv turn; completions queue JS jobs
                // that the next loop iteration drains.
                unsafe { sofuu_core::rt::event_loop::sofuu_loop_tick_nb(self.inner().ctx) };
                std::thread::sleep(Duration::from_millis(1));
                continue;
            }
            // The loop is idle: no async work outstanding. Give promise jobs
            // one more chance via a microtask tick, then settle as synchronous.
            let _ = self.eval_global("Promise.resolve().then(function(){});");
            let pending = unsafe { qjs::JS_IsJobPending(self.inner().rt) };
            if pending == 0 {
                return Ok(None);
            }
        }
    }

    /// AOT: compile a module (its dependency graph resolved through the
    /// installed module map) to portable QuickJS bytecode. Used by
    /// `compile --web` to emit `.bc` server artifacts.
    pub fn compile_module_bc(&mut self, code: &str, name: &str) -> Result<Vec<u8>, String> {
        self.ensure_ready()?;
        let ctx = self.inner().ctx;
        let cname = CString::new(name.replace('\0', " ")).unwrap_or_default();
        let mut buf = code.as_bytes().to_vec();
        buf.push(0);
        let v = unsafe {
            qjs::JS_Eval(
                ctx,
                buf.as_ptr() as *const c_char,
                buf.len() - 1,
                cname.as_ptr(),
                qjs::JS_EVAL_TYPE_MODULE | qjs::JS_EVAL_FLAG_COMPILE_ONLY,
            )
        };
        if unsafe { qjs::is_exception(v) } {
            unsafe { qjs::sofuu_js_free_value(ctx, v) };
            return Err(self.take_exception());
        }
        let mut n = 0usize;
        let p = unsafe { qjs::JS_WriteObject(ctx, &mut n, v, qjs::JS_WRITE_OBJ_BYTECODE) };
        unsafe { qjs::sofuu_js_free_value(ctx, v) };
        if p.is_null() || n == 0 {
            return Err(format!(
                "sofuu-web: could not serialize AOT bytecode for {name}"
            ));
        }
        let bytes = unsafe { std::slice::from_raw_parts(p, n) }.to_vec();
        unsafe { qjs::js_free(ctx, p as *mut c_void) };
        Ok(bytes)
    }

    /// AOT: evaluate a precompiled module record (output of
    /// `compile_module_bc`). Its imports resolve through the installed
    /// bytecode module map; JS_EvalFunction consumes the module value.
    pub fn eval_module_bc(&mut self, bytes: &[u8], name: &str) -> Result<(), String> {
        self.ensure_ready()?;
        let ctx = self.inner().ctx;
        let v = unsafe {
            qjs::JS_ReadObject(ctx, bytes.as_ptr(), bytes.len(), qjs::JS_READ_OBJ_BYTECODE)
        };
        if unsafe { qjs::is_exception(v) } {
            self.inner_mut().poisoned = true;
            unsafe { qjs::sofuu_js_free_value(ctx, v) };
            return Err(self.take_exception());
        }
        if v.tag != JS_TAG_MODULE {
            unsafe { qjs::sofuu_js_free_value(ctx, v) };
            self.inner_mut().poisoned = true;
            return Err(format!(
                "sofuu-web: AOT bytecode for {} is not a module record",
                name
            ));
        }
        if unsafe { JS_ResolveModule(ctx, v) } < 0 {
            self.inner_mut().poisoned = true;
            unsafe { qjs::sofuu_js_free_value(ctx, v) };
            return Err(self.take_exception());
        }
        let ret = unsafe { qjs::JS_EvalFunction(ctx, v) };
        if unsafe { qjs::is_exception(ret) } {
            self.inner_mut().poisoned = true;
            return Err(self.take_exception());
        }
        unsafe { qjs::sofuu_js_free_value(ctx, ret) };
        Ok(())
    }
    /// One non-blocking libuv turn for callers driving an async evaluation
    /// themselves (streaming SSR's chunk loop). Returns true while the engine
    /// loop still has armed handles/requests.
    pub fn pump_loop(&mut self) -> bool {
        unsafe { sofuu_core::rt::event_loop::sofuu_loop_pin(self.inner().ctx) };
        unsafe { sofuu_core::rt::event_loop::sofuu_loop_tick_nb(self.inner().ctx) };
        sofuu_core::rt::event_loop::sofuu_loop_alive()
    }
}

impl Drop for Qjs {
    fn drop(&mut self) {
        if let Some(inner) = self.inner.take() {
            if inner.poisoned || inner.uses >= MAX_REUSES {
                RECYCLED.fetch_add(1, Ordering::Relaxed);
                // `inner` (and its SofuuRuntime owner) drops here.
                return;
            }
            let mut idle = pool().lock().unwrap_or_else(|e| e.into_inner());
            if idle.len() < MAX_POOL_WORKERS {
                idle.push(Qjs { inner: Some(inner) });
            }
        }
    }
}
