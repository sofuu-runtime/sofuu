// rt — the Rust event-loop substrate (PLAN-RUST-MIGRATION M1).
//
// Port of the retired `src/io/loop.c` + `src/io/promises.c`, plus the
// deferred unhandled-rejection tracker that used to live in `engine.c`
// ("its semantics move verbatim" — plan §2 M1).
//
// The remaining C core stays the caller: the same `sofuu_loop_*`,
// `sofuu_promise_*` and `sofuu_flush_jobs` symbols are now provided by this
// module, so engine.c / mod_*.c / http/ / mcp/ link against the Rust
// implementations without any caller-side changes. The rejection tracker
// installs through `sofuu_rt_install_rejection_tracker` /
// `sofuu_rt_report_pending_rejections` under SOFUU_RUST_CORE (c-only keeps
// its own frozen C copy).

#[path = "loop.rs"]
pub mod event_loop; // `loop` is a Rust keyword; the file stays loop.rs per the plan.
pub mod promise;
pub mod budget_governor; // PLAN-ADAPTIVE-COORDINATOR L1: adaptive memory sizing
pub mod continuity; // PLAN-ADAPTIVE-COORDINATOR L3: two-tier warm context
pub mod supervisor; // PLAN-ADAPTIVE-COORDINATOR L2: leases, teardown, recovery
pub mod win_job; // U4: Windows Job Object containment (no-op elsewhere)
pub mod orphan_guard; // LC4: Unix parent-death pipe guard for uv_spawn children
#[cfg(unix)]
pub mod brain_worker; // PLAN-ADAPTIVE-COORDINATOR L3: Rust-only W_BRAIN process
#[cfg(unix)]
pub mod ui_worker; // PLAN-ADAPTIVE-COORDINATOR L4: isolated W_UI renderer process
#[cfg(unix)]
pub mod agent_worker; // PLAN-ADAPTIVE-COORDINATOR L5: task-scoped W_AGENT child
#[cfg(unix)]
pub mod runtime_control; // PLAN-ADAPTIVE-COORDINATOR: coordinator socket + `runtime` CLI
#[cfg(not(unix))]
pub mod runtime_control {
    use std::sync::Arc;
    use crate::rt::budget_governor::WorkerClass;
    use crate::rt::supervisor::Supervisor;

    pub struct CoordinatorRuntime {
        pub supervisor: Supervisor,
    }

    pub fn now_ms() -> u64 {
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_millis() as u64)
            .unwrap_or(0)
    }

    pub fn installed() -> Option<Arc<CoordinatorRuntime>> {
        None
    }

    pub fn admit_spawn(_class: WorkerClass) -> Result<(), String> {
        Ok(())
    }

    pub fn track_ephemeral(_class: WorkerClass, _label: &str, _pid: u32) -> Option<String> {
        None
    }

    pub fn untrack_ephemeral(_key: &str) {}

    pub fn untrack_ephemeral_opt(_key: Option<String>) {}

    pub fn cleanup_current_files() {}

    pub fn shutdown() {}
}
// A QTSQ release used to compile this out. The module now builds in both
// shapes: `SOFUU_BRAIN_WORKER=1` selects the worker-backed `sofuu.memory` in a
// QTSQ build too, which is the only way to exercise the seam without a
// separate build. The DEFAULT ownership is still decided in `install()`:
// a QTSQ release keeps the native in-process brain until the worker's store
// codec is the same `.qtsq` container (see the plan's U2 residual), because
// two writers over one brain path is a corruption bug, not a fallback.
#[cfg(unix)]
pub mod brain_binding; // PLAN-ADAPTIVE-COORDINATOR L3: worker-backed `sofuu.memory`
pub mod timer; // M2: setTimeout/setInterval/clearX/sofuu.sleep
pub mod fs; // M2: sofuu.fs.* (async libuv file I/O)
pub mod process_spawn; // M2: sofuu.spawn + sofuu.exec
pub mod http_client; // M4: fetch() over libcurl (multi ↔ libuv bridge)
pub mod http_sse; // M4: sofuu.SSEParser shell over the Rust parser
pub mod http_server; // M5: createServer/serve over uv_tcp + http-parser
pub mod mcp; // M6: sofuu.mcp (client + stdio server)
pub mod npm; // M7: npm_resolve + package installer (resolver.c)
pub mod cjs; // M7: CommonJS shim (cjs.c)
pub mod ai; // M8: sofuu.ai.* (mod_ai.c + tfidf_embed.c; SIMD kernels stay C)
pub mod local_tools; // C1: local-model tool calling (prompt protocol + stream parser)
pub mod wal; // C2: durable atomic publish + write-ahead journal (brain/KV persistence)
pub mod storage_backend; // PLAN-FIX-QTSQ-AND-SQLITE-FALLBACK Q1: unified StorageBackend trait
#[cfg(has_sqlite)]
pub mod sqlite_store; // PLAN-FIX-QTSQ-AND-SQLITE-FALLBACK Q1: mature SQLite WAL store
#[cfg(has_qtsq)]
pub mod storage; // Phase 3: Native QTSQ Structured Storage Driver (sofuu.storage)
#[cfg(has_sqlite)]
pub mod storage_sqlite; // SQLite WAL backend for `sofuu.storage` (default when linked)
#[cfg(has_qtsq)]
pub mod brain_store; // B3: segmented brain storage (manifest + bounded segments)
#[cfg(has_qtsq)]
pub mod qtsq_store; // PLAN-FIX-QTSQ-AND-SQLITE-FALLBACK Q1: BackendKind::Qtsq trait adapter
pub mod brain_key; // B4: the machine-local brain key (key file + legacy fallback)
pub mod model_caps; // per-model capability registry (ctx/max-output/thinking)
pub mod model_caps_discovered; // caps harvested from endpoint model listings (provider-agnostic)
pub mod memory; // M9: sofuu.memory/kv/agent (mod_memory.c + mod_kv.c + mod_agent.c + qtsq_adapter.c)
pub(crate) mod kaze_memory; // Explicit, per-run CMA adapter for Kaze
pub mod memory_adapters; // PLAN-PLUGGABLE-MEMORY-ADAPTERS: the lazily compiled adapter source
pub mod zerocopy; // Phase 3: Zero-Copy TypedArray & Native Memory Bridge
pub mod view_guard; // R7.P2: the validated JS-view → native-pointer window (bounds/alignment/dim)
pub mod diagnostics; // PLAN-MODERN-NPM: actionable failures (native addons, absent Node APIs, resolution)
pub mod diag_contract; // PLAN-UNIFIED-DIAGNOSTICS: one versioned diagnostic model + renderers
pub mod async_context; // Phase 4: Native AsyncLocalStorage & Agent Context Propagation
pub mod sandbox; // Phase 5: Deterministic Agent Sandboxing & Fuel Meters
pub mod policy; // S4 (R7): one policy evaluator for tools/shell/fs/net/MCP
pub mod fault_inject; // M2.8 RV2: SOFUU_FAULT_INJECT deterministic fault points
#[cfg(feature = "robotics")]
pub use crate::domains::robotics::{
    drone_ops, gpio, hardware, kaze_live, mavlink, mavlink_gate, mavlink_js, mavlink_link,
};
#[cfg(not(feature = "robotics"))]
pub mod hardware {
    //! Domain-agnostic Kaze/host capability gate when the preview robotics
    //! module (`--features robotics`) is excluded from the build. Enforces
    //! declarations, host policy (`tools.allow`/`tools.deny`/`approval`), and
    //! embedding runtime policy identically to the full build while refusing
    //! robotics-only families with `E_CAPABILITY`.
    #[derive(Clone, Debug)]
    pub struct Denial {
        pub code: &'static str,
        pub rule: &'static str,
        pub reason: String,
    }
    impl Denial {
        fn new(code: &'static str, rule: &'static str, reason: String) -> Self {
            Self { code, rule, reason }
        }
    }
    fn is_robotics_family(family: &str) -> bool {
        matches!(family.trim(), "drone" | "mavlink" | "gpio" | "device" | "robotics")
    }
    fn disabled(what: &str) -> Denial {
        Denial::new(
            "E_CAPABILITY",
            "feature/robotics",
            format!(
                "{what} requires the preview robotics module (rebuild with --features robotics)"
            ),
        )
    }
    fn evaluate_verdict(decision: &serde_json::Value, family: &str, op: &str) -> Result<(), Denial> {
        let verdict = decision.get("decision").and_then(|v| v.as_str()).unwrap_or("");
        match verdict {
            "allow" => Ok(()),
            "deny" => {
                let rule = decision.get("rule").and_then(|v| v.as_str()).unwrap_or("R7.6");
                let reason = decision
                    .get("reason")
                    .and_then(|v| v.as_str())
                    .unwrap_or("the host policy denies this capability");
                Err(Denial::new("E_CAP_DENIED", "H-3/policy", format!("{reason} ({rule})")))
            }
            "ask" => Err(Denial::new(
                "E_CAP_APPROVAL_REQUIRED",
                "H-3/approval",
                format!(
                    "the host policy requires approval for kaze.{family}.{op}; a control loop has no approver, so the call is refused"
                ),
            )),
            other => Err(Denial::new(
                "E_CAP_DENIED",
                "H-3/policy",
                format!(
                    "the policy returned an unreadable decision ({}); refusing rather than permitting",
                    if other.is_empty() { "<missing>" } else { other }
                ),
            )),
        }
    }
    pub fn validate_grant(family: &str, backend: &str) -> Result<(), Denial> {
        if is_robotics_family(family) {
            return Err(disabled(family.trim()));
        }
        let name = backend.trim();
        if name.is_empty() || crate::sfs::caps::supports_builtin_backend(crate::sfs::caps::family_of(family), name) {
            return Ok(());
        }
        Err(Denial::new("E_CAP_INVALID", "H-2/backend", format!(
            "'{name}' is not a supported backend for '{family}' in this build"
        )))
    }
    pub fn authorise(
        declared: &[String],
        _grants: &[String],
        policy: Option<&serde_json::Value>,
        family: &str,
        verb: &str,
    ) -> Result<(), Denial> {
        validate_grant(family, "")?;
        let is_declared = declared.iter().any(|d| {
            d == family
                || crate::sfs::caps::family_of(d) == family
                || d.strip_prefix("mcp(")
                    .or_else(|| d.strip_prefix("plugin("))
                    .is_some_and(|r| r.trim_end_matches(')').trim_matches('"') == family)
        });
        if !is_declared {
            return Err(Denial::new(
                "E_CAP_UNDECLARED",
                "H-1/needs",
                format!("'{family}' is not declared. Add it to the script's first line: needs: {family}"),
            ));
        }
        let p = policy.ok_or_else(|| {
            Denial::new("E_CAP_DENIED", "H-3/policy", format!("no policy is configured for {family}.{verb}"))
        })?;
        crate::rt::policy::validate_policy(p)
            .map_err(|e| Denial::new("E_CAP_DENIED", "H-3/policy", format!("invalid policy: {e}")))?;
        let has_tool_rules = p
            .get("tools")
            .and_then(serde_json::Value::as_object)
            .is_some_and(|t| t.contains_key("allow") || t.contains_key("deny"));
        if !has_tool_rules {
            return Err(Denial::new(
                "E_CAP_DENIED",
                "H-3/policy",
                format!("policy needs tools.allow or tools.deny to authorize {family}.{verb}"),
            ));
        }
        if p.pointer("/tools/allow")
            .and_then(serde_json::Value::as_array)
            .is_some_and(Vec::is_empty)
        {
            return Err(Denial::new(
                "E_CAP_DENIED",
                "H-3/policy",
                format!("tools.allow permits no capabilities, including {family}.{verb}"),
            ));
        }
        let req = serde_json::json!({ "op": "tool.run", "tool": format!("kaze.{family}.{verb}") });
        evaluate_verdict(&crate::rt::policy::evaluate(&req, p), family, verb)
    }
    pub fn authorise_runtime_policy(
        policy: &serde_json::Value,
        family: &str,
        verb: &str,
    ) -> Result<(), Denial> {
        validate_grant(family, "")?;
        crate::rt::policy::validate_policy(policy).map_err(|e| {
            Denial::new("E_CAP_DENIED", "H-3/policy", format!("invalid runtime policy: {e}"))
        })?;
        let req = serde_json::json!({ "op": "tool.run", "tool": format!("kaze.{family}.{verb}") });
        evaluate_verdict(&crate::rt::policy::evaluate(&req, policy), family, verb)
    }
    pub fn validate_arguments(
        family: &str,
        _verb: &str,
        _args: &[serde_json::Value],
    ) -> Result<(), Denial> {
        validate_grant(family, "")
    }
}
pub mod events; // P2 (R6): the unified event envelope + session event log
pub mod state; // PLAN-AUTONOMOUS-REACTIVE-RUNTIME P1: `sofuu.state` operational KV/cooldowns
pub mod observability; // OBSERVABILITY: run logs, checkpoints, crash cards (reads `events`)
pub mod async_contract; // P2 (R2): one error taxonomy, nested deadlines, queue bounds
pub mod boundary; // PLAN-UNIVERSAL-BOUNDARY-CONTRACT: canonical outcomes, recovery matrix, ExecContext
pub mod crypto; // sofuu.crypto: SHA-256/base64url + RS256 JWT verification
pub(crate) mod crypto_backend;
mod wasm_engine;
#[cfg(has_sqlite)]
mod operational_store;
#[cfg(feature = "pqc-lan")]
pub mod pqc_lan; // PQC3: hybrid PQC LAN tunnel native side (opt-in feature)
pub mod digest; // MD5/SHA-1/SHA-256/SHA-512 + RFC 2104 HMAC (JR-053)
pub mod session_doc; // P3 (R4): the §5.2 session document — one export/import format
pub mod syntax; // Phase 5 (agent plan): sofuu.parse - parse-only gate for file edits
pub mod bytecode; // Phase 6 (agent plan): sofuu.aotEval - AOT bytecode snapshots for agent scripts
pub mod engine; // M10: engine.c + sofuu.c + repl.c (boot, loader, Sofuu aliases, eval, destroy)
pub mod host_poke; // PLAN-DESKTOP A: thread-safe host→engine wakeup (uv_async poke)
pub mod deadline; // sofuu.host.armDeadline/disarmDeadline: JS-callable interrupt deadline
pub mod interrupt; // P1-14: the engine runtime's one interrupt slot + the regexp budget
pub(crate) mod runtime_state; // M0.3/M0.4: per-JSRuntime opaque state (scouter/regex/deadline)
pub mod session_js; // PLAN-DESKTOP C: sync session-mesh primitives for shipped chat.js
pub mod tui; // M10: io/tui.c — the chat alt-screen renderer (tui_* exports)
pub mod wasm_plugin; // PLAN-PLUGIN-MCP Pillar 5: Zero-trust WASM plugin sandbox
pub mod scouter; // PLAN-SCOUTER: Tamper-proof mathematical context & brain health monitor
pub mod schema_cache; // M4.6 (D04): bounded native schema cache under LeaseGuard

/// End the process the way a default SIGPIPE disposition would have: quietly,
/// with status 141 and no output.
///
/// Only for a BROKEN PIPE on our OWN output streams (`sofuu … | head`) — never
/// for a socket. SIGPIPE is ignored process-wide (see `main`), because a peer
/// hanging up mid-response is routine for `run`/`serve` and must not be able to
/// kill the process: libuv's writev() raises SIGPIPE, and with the default
/// disposition the first abandoned SSE response killed the server outright.
/// The EPIPE that libuv returns is handled there; this is the other half — an
/// EPIPE from our own stdout/stderr still ends the process, as it always has.
pub fn broken_pipe_exit() -> ! {
    #[cfg(unix)]
    unsafe {
        /* Restore the conventional disposition for THIS exit alone, so the
         * shell still sees a SIGPIPE death ($? = 141, WIFSIGNALED) rather
         * than an invented status. raise() cannot return. */
        libc::signal(libc::SIGPIPE, libc::SIG_DFL);
        libc::raise(libc::SIGPIPE);
    }
    std::process::exit(141)
}

/// Tests that drive the process-global libuv loop (m1/m2 proofs) must be
/// serialized: the loop is one process-wide instance (same as C), so two
/// tests pumping it from different threads would schedule each other's
/// timers on the wrong context. Acquire this lock around loop usage.
#[cfg(test)]
pub(crate) static TEST_LOOP_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// Acquire [`TEST_LOOP_LOCK`], tolerating poisoning.
///
/// A test that panics while holding this lock poisons it, and every LATER
/// test that takes it then dies with `PoisonError` — turning one real
/// failure into a cascade that hides the actual bug. That happened for real:
/// a single arch-dependent golden vector made ~28 unrelated http/mcp/
/// spawn tests report `PoisonError` in CI. The lock only serializes
/// execution; the data it guards (the libuv loop) carries nothing between
/// tests, so recovering the guard is safe and keeps the next failure
/// legible.
#[cfg(test)]
pub(crate) fn test_loop_lock() -> std::sync::MutexGuard<'static, ()> {
    TEST_LOOP_LOCK.lock().unwrap_or_else(|e| e.into_inner())
}
/// Backend selections visible to both doctor and the runtime control socket.
pub fn backend_posture() -> serde_json::Value {
    let wasm = wasm_engine::active_engine().ok();
    let alloc = sofuu_alloc::mode();
    let memory_request = storage_backend::env_backend_pref();
    serde_json::json!({
        "storage": {
            "memory_default": storage_backend::default_backend_name(),
            "memory_requested": memory_request.as_ref().ok().copied().flatten().map(|kind| kind.as_str()),
            "memory_request_error": memory_request.err().map(|error| error.to_string()),
            "operational": if cfg!(has_sqlite) { "sqlite-wal" } else { "unavailable" },
        },
        "crypto": crypto_backend::CryptoBackend::posture(),
        "tls": http_client::tls_posture(),
        "wasm": { "engine": wasm, "available": wasm.is_some() },
        "alloc": {
            "alloc_mode": alloc.as_str(),
            "os_vm_decommit": alloc.vm_decommit(),
            "selection": match std::env::var("SOFUU_ALLOC_MODE").as_deref() {
                Ok("metered" | "system") => "configured",
                Err(std::env::VarError::NotPresent) => "platform-default",
                _ => "invalid-setting-system-fallback",
            },
        },
        "transpiler": {
            "default": "builtin",
            "external_selection": "explicit-per-build",
        },
    })
}
